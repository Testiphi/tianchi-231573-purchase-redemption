"""Direct, cross-fitted residual forecasts for Tianchi 231573. Amounts are fen."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import product

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostRegressor, Pool

from ..calendar_cn import CALENDAR_COLUMNS
from ..cv import PREDICTIONS
from ..data import TARGETS
from ..metrics import score_lin
from .family_a_periodic import MATURE, _Calendar, _eb_shape
from .family_b_components import COMPONENTS, _forecast_yield
from .family_d_gbdt import _calendar_features


SEEDS = (17, 43, 71, 101, 139)
SCALES = np.array([0., 0.25, 0.5, 0.75])
FIRST_ORIGIN = pd.Timestamp("2013-11-01")
FIRST_VALIDATION = pd.Timestamp("2014-01-15")
HORIZON = 31
CAPS = ("purchase_cap_200k", "redeem_cap_200k")
KINDS = {
    "w2_d1_lgbm_resid_l1": "capped",
    "w2_d2_catboost_resid_mae": "raw",
    "w2_d3_xgb_resid_huber": "turnover",
    "w2_d4_catboost_comp_simshare": "components",
}


def _state(history):
    """Backward-only state; every row represents the close of that day."""
    purchase, redeem = (history[c] for c in TARGETS)
    rate, shibor = history["mfd_7daily_yield"], history["Interest_1_M"]
    def summed(s):
        return s.rolling(28, min_periods=1).sum()

    features = {
        "yield_level": rate, "yield_28d_change": rate.diff(28),
        "shibor_1m_level": shibor, "shibor_1m_14d_change": shibor.diff(14),
        "shibor_3m_level": history["Interest_3_M"], "yield_minus_shibor1m": rate - shibor,
        "aum_28d_growth": history["tBalance"].pct_change(28),
        "active_users_28d_growth": history["active_users"].pct_change(28),
        "consume_share_28d": summed(history["consume_amt"]) / summed(redeem),
        "tftocard_share_28d": summed(history["tftocard_amt"]) / summed(redeem),
        "purchase_bank_share_28d": summed(history["purchase_bank_amt"]) / summed(purchase),
        "net_flow_28d_ratio": summed(purchase - redeem) / summed(purchase + redeem),
        "mature": history["report_date"] >= MATURE,
    }
    for side, y in (("purchase", purchase), ("redeem", redeem)):
        features[side + "_whale_share_28d"] = summed(history["top5_" + side]) / summed(y)
        features[side + "_recent_14d_vs_49d_ratio"] = y.rolling(14).median() / y.rolling(49).median()
    return pd.DataFrame(features).to_numpy(np.float32)


def _quarter_premium(cal, normal_work, purchase, redeem):
    """Estimate a within-regime quarter contrast, using only months visible at origin."""
    total, mass = 0., 0.5
    n = len(redeem)
    for mature in (False, True):
        valid = normal_work & (cal.mature[:n] == mature)
        months = cal.month_id[:n][valid]
        y = (redeem if mature else redeem - purchase)[valid]
        levels = {m: np.median(y[months == m]) for m in np.unique(months) if (months == m).sum() >= 6}
        for m, level in levels.items():
            neighbors = [levels[j] for j in (m - 1, m + 1) if j in levels]
            if m % 3 == 2 and len(neighbors) >= (1 if mature else 2):
                w = 1. if mature else 0.5
                total += w * np.clip(level - np.mean(neighbors), -0.35, 0.35)
                mass += w
    return total / mass


@dataclass
class Ledger:
    opening_lags: tuple
    balance: float
    rate: np.ndarray
    factor: np.ndarray

    def project(self, flows):
        lag2, lag1 = self.opening_lags
        balance = self.balance
        path = []
        for f, rate, factor in zip(flows, self.rate, self.factor, strict=True):
            share = lag2 * rate * factor / 10000
            purchase, redeem = f[:2].sum() + share, f[2:].sum()
            closing = balance + purchase - redeem
            if not np.isfinite(closing) or min(closing, share) <= 0:
                raise ValueError("Invalid component ledger")
            path.append([*f, share, balance, closing, purchase, redeem])
            lag2, lag1, balance = lag1, balance, closing
        return np.array(path)

    @classmethod
    def fit(cls, past, future):
        lagged = past["yBalance"].shift(2) * past["mfd_daily_yield"] / 10000
        ratio = (past["share_amt"] / lagged).where(lagged > 0).dropna().tail(70)
        mature = ratio[past.loc[ratio.index, "report_date"] >= MATURE]
        if len(mature) >= 14:
            ratio = mature
        dow = past.loc[ratio.index, "dow"]
        median = ratio.median()
        factors = []
        for day in range(7):
            group = ratio[dow == day]
            factors.append((len(group) * group.median() + median) / (len(group) + 1)
                           if len(group) else median)
        return cls(tuple(past["yBalance"].iloc[-2:]), past["tBalance"].iloc[-1],
                   _forecast_yield(past, len(future)), np.take(factors, future["dow"]))


@dataclass
class Block:
    x: np.ndarray
    native: np.ndarray  # capped amounts for D1, turnover for D3, otherwise fen
    restore: np.ndarray  # known at the origin
    ledger: Ledger | None

    def totals(self, correction, scales):
        flows = self.native * self.restore * np.exp(correction * scales)
        return flows if self.ledger is None else self.ledger.project(flows)[:, -2:]


def _structural_block(past, future, kind, origin_state):
    """Fit from the prefix only. Even the EB smoother is refitted inside this prefix."""
    days = pd.concat([past.loc[:, CALENDAR_COLUMNS], future.loc[:, CALENDAR_COLUMNS]], ignore_index=True)
    cal = _Calendar(days)
    n, stop = len(past), len(days)
    cols = CAPS if kind == "capped" else COMPONENTS if kind == "components" else TARGETS
    y = past.loc[:, cols].to_numpy(float)
    opening = past["yBalance"].to_numpy()
    # Remove launch-period customer growth before pooling calendar effects.
    as_rate = ~cal.mature[:n] | (kind == "turnover")
    normalized = np.log(np.maximum(y, 1.)) - np.where(as_rate, np.log(opening), 0.)[:, None]
    # The existing EB periodic estimator operates on independent pairs of series.
    shapes = []
    for j in range(0, y.shape[1], 2):
        pair = normalized[:, [j, min(j + 1, y.shape[1] - 1)]]
        shapes.append(_eb_shape(cal, pair, stop, profile=0))
    shape = np.column_stack(shapes)[:, :y.shape[1]]
    adjusted = normalized - shape[:n]
    if kind == "components":
        p, r = (np.logaddexp.reduce(adjusted[:, sl], axis=1) for sl in (slice(0, 2), slice(2, 5)))
    else:
        p, r = adjusted.T
    work = days["is_workday"].to_numpy(bool)
    premium = _quarter_premium(cal, work[:n] & cal.normal[:n], p, r)
    gate = (work & cal.quarter_end)[:, None]
    exposure = np.array([0., 0., 0., 1., 1.]) if kind == "components" else np.array([0., 1.])
    shape += gate * premium * exposure
    adjusted = normalized - shape[:n]

    elasticity = np.array([0.5, 0.8, 0., 0., 0.]) if kind == "components" else np.array([0.7, 0.])
    yields = past["mfd_7daily_yield"].rolling(7, min_periods=1).median().to_numpy()
    adjusted += np.log(yields[-1] / yields)[:, None] * elasticity
    regime = cal.mature[:n] == cal.mature[n - 1]
    keep = cal.normal[:n] & regime
    if not keep.any():
        keep = regime
    normal_days = np.flatnonzero(keep)
    level = np.zeros(y.shape[1])
    for window, weight in ((14, 0.18), (28, 0.27), (49, 0.30), (n, 0.25)):
        ids = normal_days[normal_days >= n - window]
        if not len(ids):
            ids = normal_days[-1:]
        level += weight * np.quantile(adjusted[ids], 0.45, axis=0)
    horizon = np.arange(1, len(future) + 1)
    native = np.exp(level + shape[n:])
    balance = past["tBalance"].iat[-1]
    restore = np.ones_like(native)
    if kind == "turnover":
        restore *= balance
    if not cal.mature[n - 1]:
        # At launch a month of new balances could dwarf a weekday effect.
        # Forecast exposure from the last four weeks. The damped extrapolation
        # also prevents launch growth from contaminating mature residual labels.
        log_aum = np.log(past["tBalance"].to_numpy())
        growth = (np.median(log_aum[-7:]) - np.median(log_aum[-28:-21])) / 21
        exposure_growth = np.exp(np.clip(growth, -0.02, 0.02) * 20 * -np.expm1(-horizon / 20))
        if kind == "turnover":
            restore *= exposure_growth[:, None]
        else:
            native *= balance * exposure_growth[:, None]
    if kind == "components":
        # Consumption kept growing after AUM stabilized. Extrapolate only its
        # recent deseasonalized drift, with a bounded long-horizon displacement.
        recent = normal_days[normal_days >= n - 14]
        prior = normal_days[(normal_days < n - 14) & (normal_days >= n - 42)]
        if min(len(prior), len(recent)) >= 5:
            slope = (np.median(adjusted[recent, 2]) - np.median(adjusted[prior, 2])) / 21
            native[:, 2] *= np.exp(np.clip(slope, -0.006, 0.006) * 19 * -np.expm1(-horizon / 19))
    if kind == "capped":
        ratio = past.loc[:, TARGETS].to_numpy() / y
        ids = normal_days[normal_days >= n - 70]
        if not len(ids):
            ids = normal_days[-1:]
        pooled = np.median(ratio[ids], axis=0)
        for off in (False, True):
            group = ids[(~work[ids]) == off]
            scale = pooled
            if len(group):
                scale = (np.median(ratio[group], axis=0) * len(group) + 7 * pooled) / (len(group) + 7)
            restore[(~work[n:]) == off] = scale
    ledger = Ledger.fit(past, future) if kind == "components" else None
    # A dimensionless comparison lets the residual model recognize a high/low
    # structural forecast across both launch and mature absolute flow levels.
    fen = native * restore if kind == "turnover" else native
    ordinary = np.flatnonzero(work[:n] & cal.normal[:n])
    recent = ordinary[ordinary >= n - 28]
    ref = np.median(y[recent], axis=0) if len(recent) else np.median(y[-28:], axis=0)
    x = np.column_stack([_calendar_features(future), horizon, np.log(fen / np.maximum(1., ref)),
                         np.broadcast_to(origin_state, (len(future), len(origin_state))),
                         shape[n:], gate[n:]])
    return Block(np.ascontiguousarray(x, dtype=np.float32), native, restore, ledger)


def _tree_predict(kind, x, y, w, xf, seed):
    if kind == "capped":
        params = dict(objective="regression_l1", num_threads=1, verbosity=-1,
                      num_leaves=7, max_depth=3, min_data_in_leaf=18, lambda_l1=0.4,
                      lambda_l2=15, feature_fraction=0.8, bagging_fraction=0.82,
                      bagging_freq=1, learning_rate=0.045, max_bin=31, seed=seed,
                      deterministic=True, force_col_wise=True)
        model = lgb.train(params, lgb.Dataset(x, label=y, weight=w), num_boost_round=40)
        return model.predict(xf, num_threads=1)
    if kind == "turnover":
        data = xgb.DMatrix(x, label=y, weight=w, nthread=1)
        params = dict(objective="reg:pseudohubererror", huber_slope=0.18, max_depth=3,
                      reg_lambda=15, reg_alpha=0.15, min_child_weight=8, base_score=0.,
                      eta=0.05, subsample=0.82, colsample_bytree=0.8, tree_method="hist",
                      max_bin=32, seed=seed, nthread=1)
        model = xgb.train(params, data, num_boost_round=44)
        return model.predict(xgb.DMatrix(xf, nthread=1))
    pool = Pool(x, label=y, weight=w, thread_count=1)
    model = CatBoostRegressor(loss_function="MAE", depth=4, l2_leaf_reg=15,
                              iterations=36, learning_rate=0.055, random_seed=seed,
                              border_count=24, rsm=0.8, bootstrap_type="Bernoulli",
                              subsample=0.82, thread_count=1, verbose=False,
                              allow_writing_files=False)
    model.fit(pool)
    return model.predict(xf, thread_count=1)


class FoldDesign:
    """Any row consumed by a tree represents a strictly earlier forecast origin."""

    def __init__(self, train, future, cutoff, kind):
        history = train.loc[train["report_date"] <= cutoff].sort_values("report_date", ignore_index=True)
        if kind == "components":
            history = history.loc[history["report_date"] >= "2013-09-01"].reset_index(drop=True)
        dates = pd.DatetimeIndex(history["report_date"])
        expected = pd.date_range(cutoff + pd.Timedelta(days=1), periods=len(future))
        if (history.empty or dates[-1] != cutoff or not dates.equals(pd.date_range(dates[0], cutoff))
                or not 1 <= len(future) <= HORIZON or not pd.DatetimeIndex(future["report_date"]).equals(expected)):
            raise ValueError("Expected contiguous history through cutoff and the next 1..31 calendar dates")
        self.history = history
        self.kind = kind
        self.calendar = pd.concat([history.loc[:, CALENDAR_COLUMNS], future.loc[:, CALENDAR_COLUMNS]],
                                  ignore_index=True)
        self.dates = pd.DatetimeIndex(self.calendar["report_date"])
        self.state = _state(history)
        cols = CAPS if kind == "capped" else COMPONENTS if kind == "components" else TARGETS
        self.labels = history.loc[:, cols].to_numpy(float)

    def block(self, origin, size, cache):
        # The optional cache belongs to one model on one immutable evaluation
        # panel. Public model callbacks and leakage probes use fresh dictionaries.
        key = (self.dates[origin], size)
        if key not in cache:
            cache[key] = _structural_block(self.history.iloc[:origin + 1],
                                           self.calendar.iloc[origin + 1:origin + 1 + size],
                                           self.kind, self.state[origin])
        return cache[key]

    def training_rows(self, last, cache):
        xs, residuals, targets, origins = [], [], [], []
        for date in pd.date_range(FIRST_ORIGIN, self.dates[last - 1], freq="14D"):
            origin = self.dates.get_loc(date)
            size = min(HORIZON, last - origin)
            ids = origin + np.arange(1, size + 1)
            b = self.block(origin, size, cache)
            denominator = b.native * b.restore if self.kind == "turnover" else b.native
            xs.append(b.x)
            residuals.append(np.clip(np.log(np.maximum(self.labels[ids], 1.) / denominator), -0.35, 0.35))
            targets.extend(ids)
            origins.extend([origin] * size)
        return np.vstack(xs), np.vstack(residuals), np.array(targets), np.array(origins)


@dataclass
class Path:
    block: Block
    residual: np.ndarray

    def totals(self, scale):
        if self.block.ledger is not None:
            scale = np.repeat(scale, [2, 3])
        return self.block.totals(self.residual, scale)


def _raw_path(design, rows, origin, size, blocks, paths):
    key = (design.dates[origin], size)
    if key in paths:
        return paths[key]
    x, labels, ids, starts = rows
    # Both labels AND features for inner fits must be available on that date.
    keep = (ids <= origin) & ((design.dates[ids] < MATURE) == (design.dates[starts] < MATURE))
    ids = ids[keep]
    age = origin - ids
    mature = design.dates[ids] >= MATURE
    special = design.calendar["eval_slice"].isin(["statutory_holiday", "makeup_workday"]).to_numpy()[ids]
    w = np.exp2(-age / 105.) * np.where(mature, 1., np.where(special, 0.55, 0.16))
    w /= np.bincount(ids)[ids]
    w /= w.mean()
    x, labels = x[keep], labels[keep]
    block = design.block(origin, size, blocks)
    with ThreadPoolExecutor(max_workers=len(SEEDS)) as pool:
        columns = []
        for target in labels.T:
            jobs = [pool.submit(_tree_predict, design.kind, x, target, w, block.x, seed) for seed in SEEDS]
            columns.append(np.mean([job.result() for job in jobs], axis=0))
    path = Path(block, np.clip(np.column_stack(columns), -0.35, 0.35))
    paths[key] = path
    return path


def forecast(train, future, cutoff, kind, *, cache=None):
    """Tune two scales on completed, disjoint 28-day paths ending at this cutoff."""
    cutoff = pd.Timestamp(cutoff)
    design = FoldDesign(train, future, cutoff, kind)
    blocks, paths = ({}, {}) if cache is None else cache
    last = len(design.history) - 1
    rows = design.training_rows(last, blocks)
    inner = [cutoff - pd.Timedelta(days=lag) for lag in (84, 56, 28)]
    inner = pd.DatetimeIndex([day for day in inner if day >= FIRST_VALIDATION])
    if not len(inner):
        raise ValueError("Need at least one completed inner validation window")
    candidates = list(product(SCALES, repeat=2))
    paired = []
    truth = design.history.loc[:, TARGETS].to_numpy()
    for day in inner:
        i = design.dates.get_loc(day)
        path = _raw_path(design, rows, i, 28, blocks, paths)
        actual = truth[i + 1:i + 29]
        # Score the two scales jointly: D4 redemption changes feed back into
        # purchase through simulated interest. All validation outcomes are known.
        paired.append([30 * score_lin(np.abs(path.totals(s) / actual - 1.)).mean(axis=0) @ [0.45, 0.55]
                       for s in candidates])
    paired = np.array(paired)
    objective = paired.mean(axis=0)
    gain = paired - paired[:, :1]
    uncertainty = (gain.std(axis=0, ddof=1) / np.sqrt(len(inner)) if len(inner) > 1 else 0.)
    selected = int(np.argmax(gain.mean(axis=0) - uncertainty - 1.5 * np.mean(candidates, axis=1)))
    scale = candidates[selected]
    path = _raw_path(design, rows, last, len(future), blocks, paths)
    result = pd.DataFrame(path.totals(scale), columns=PREDICTIONS)
    result.insert(0, "report_date", future["report_date"].to_numpy())
    result.attrs["base"] = path.totals([0., 0.]).tolist()
    result.attrs["residual"] = path.residual.tolist()
    result.attrs["tuning"] = dict(cutoffs=inner.strftime("%Y-%m-%d").tolist(), scale=list(scale),
                                  candidates=candidates, inner_scores=objective.tolist(),
                                  per_window_scores=paired.tolist())
    if kind == "components":
        flows = path.block.native * np.exp(path.residual * np.repeat(scale, [2, 3]))
        result.attrs["ledger"] = path.block.ledger.project(flows).tolist()
    return result


def w2_d1_lgbm_resid_l1(train_df, future_df, cutoff_date):
    return forecast(train_df, future_df, cutoff_date, "capped")


def w2_d2_catboost_resid_mae(train_df, future_df, cutoff_date):
    return forecast(train_df, future_df, cutoff_date, "raw")


def w2_d3_xgb_resid_huber(train_df, future_df, cutoff_date):
    return forecast(train_df, future_df, cutoff_date, "turnover")


def w2_d4_catboost_comp_simshare(train_df, future_df, cutoff_date):
    return forecast(train_df, future_df, cutoff_date, "components")


MODELS = {fn.__name__: fn for fn in (
    w2_d1_lgbm_resid_l1, w2_d2_catboost_resid_mae, w2_d3_xgb_resid_huber,
    w2_d4_catboost_comp_simshare,
)}
