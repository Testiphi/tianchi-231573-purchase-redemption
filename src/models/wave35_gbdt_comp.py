"""Fixed-origin W18B forecasts. All cash amounts and user-day caps are in fen."""

from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostRegressor

from src.calendar_cn import CALENDAR_COLUMNS
from src.cv import PREDICTIONS
from src.data import ROOT, TARGETS, _table_source
from src.metrics import score_lin
from src.models import family_a_periodic as periodic
from src.models import wave2_super_components as comp
from src.models import wave2_super_gbdt as parent
from src.models import wave2_super_periodic as eb
from src.models import wave3_adaptive_dow as adaptive
from src.models.wave2_super_ts_micro import Origin

CAPS = ["purchase_cap_200k", "redeem_cap_500k"]
CAP_FIELDS = ["purchase_bal_amt", "purchase_bank_amt", "tftocard_amt"]
USER_LIMITS = np.array([20_000_000, 20_000_000, 50_000_000])
CAP_NAMES = ["purchase_bal_cap_200k", "purchase_bank_cap_200k", "tftocard_cap_500k"]
SEEDS = (17, 43, 71)
ALPHAS = np.array([.125, .35, .65, 1.])
MATURE = periodic.MATURE
DAY = pd.Timedelta(days=1)
FIRST_BLOCK = pd.Timestamp("2013-11-08")


class RawCaps:
    """Retain inert raw rows; aggregate only a caller's authorized date prefix."""

    def __init__(self, chunks):
        cols = ["report_date", "user_id", *CAP_FIELDS]
        self.rows = pd.concat((chunk[cols] for chunk in chunks), ignore_index=True)
        self.rows.sort_values("report_date", kind="stable", inplace=True, ignore_index=True)
        self.days = self.rows.report_date.to_numpy()
        self.daily = pd.DataFrame()
        self.prefixes = {}

    @classmethod
    def read(cls, transform=None):
        path = ROOT / "Purchase Redemption Data" / "user_balance_table.csv"
        cols = None if transform else ["report_date", "user_id", *CAP_FIELDS]
        def read(stream):
            chunks = pd.read_csv(stream, usecols=cols, chunksize=120_000)
            return cls(map(transform, chunks) if transform else chunks)
        if path.is_file():
            with path.open("rb") as stream:
                return read(stream)
        with _table_source() as open_table, open_table("user_balance_table.csv") as stream:
            return read(stream)

    def through(self, cutoff):
        key = int(pd.Timestamp(cutoff).strftime("%Y%m%d"))
        if key not in self.prefixes:
            last = int(self.daily.index[-1]) if len(self.daily) else 0
            if key > last:
                lo, hi = self.days.searchsorted([last, key], side="right")
                part = self.rows.iloc[lo:hi]
                if part.duplicated(["report_date", "user_id"]).any():
                    part = part.groupby(["report_date", "user_id"], as_index=False)[CAP_FIELDS].sum()
                amounts = part[CAP_FIELDS].to_numpy(dtype=np.int64)
                daily = pd.DataFrame(np.c_[amounts, np.minimum(amounts, USER_LIMITS)],
                                     columns=CAP_FIELDS + CAP_NAMES)
                daily = daily.groupby(part.report_date.to_numpy(), sort=True).sum()
                self.daily = pd.concat([self.daily, daily])
            self.prefixes[key] = self.daily.loc[:key].copy()
            if self.prefixes[key].index[-1] != key:
                raise ValueError("Missing raw ledger on the requested cutoff")
        return self.prefixes[key]


@dataclass
class Cache:
    """Scoped to one immutable panel/ledger binding. Public callbacks default to fresh."""
    unfed: dict = field(default_factory=dict)
    anchor_details: dict = field(default_factory=dict)
    blocks: dict = field(default_factory=dict)
    paths: dict = field(default_factory=dict)


def _gate(frame):
    return (frame.is_workday & frame.is_quarter_end_month & ~frame.is_statutory_holiday
            & ~frame.is_pre_long_holiday_1).to_numpy()


def _holiday_adjust(frame, cal, logs, shape):
    # Special days' existing calendar analogues (including makeup days) are kept.
    # Estimate only their remaining deviation from the local ordinary log level.
    n = len(logs)
    corrected = shape.copy()
    adjusted = logs - shape[:n]
    local = periodic._local_level(adjusted, cal, centered=True)
    evidence = {}
    for flag in ("is_pre_long_holiday_1", "is_pre_long_holiday_2"):
        mask = frame[flag].to_numpy(bool)
        rows = mask[:n] & np.isfinite(adjusted-local).all(axis=1)
        sample = (adjusted-local)[rows]
        change = np.zeros(logs.shape[1])
        if len(sample):
            change = np.clip(sample, -.85, .55).sum(axis=0) / (len(sample) + 2.)
            corrected[mask] += change
        evidence[flag] = dict(dates=cal.dates[:n][rows].strftime("%Y-%m-%d").tolist(),
                              multiplier=np.exp(change).tolist(), prior_days=2)
    return corrected, evidence


def _calendar_without_departure(frame):
    cal = periodic._Calendar(frame)
    # Leave cal.normal intact so departures never train ordinary-day effects.
    cal.event[np.isin(cal.event, [periodic._Event.PRE_LONG_1, periodic._Event.PRE_LONG_2])] = 0
    return cal


def _whales(frame, raw, capped):
    n = len(raw)
    role = np.where(frame.dow.to_numpy() >= 5, frame.dow.to_numpy(), 0)
    regime = frame.report_date.ge(MATURE).to_numpy()
    keep = (frame.eval_slice.isin(adaptive.ORDINARY).to_numpy()[:n]
            & (regime[:n] == regime[n-1]) & (np.arange(n) >= n-70))
    ratio = raw - capped
    pooled = np.median(ratio[keep], axis=0)
    out = np.empty((len(frame), raw.shape[1]))
    for k in (0, 5, 6):
        rows = keep & (role[:n] == k)
        count = rows.sum()
        local = np.median(ratio[rows], axis=0) if count else pooled
        out[role == k] = (count * local + 5 * pooled) / (count + 5)
    return out


def _unfed(o, cache):
    key = (o.train.report_date.iat[-1], len(o.future))
    if key in cache.unfed:
        return cache.unfed[key]
    cal = _calendar_without_departure(o.cal)
    logs = np.log(o.train[CAPS].to_numpy(float))
    raw = np.log(o.train[list(TARGETS)].to_numpy(float))
    shape = periodic._eb_shape(cal, logs, len(o.cal), profile=0)
    shape = eb._holiday_calendar(o.cal, cal, logs, shape)
    if o.mature[o.n-1]:
        shape += adaptive._weekday_update(o, logs - shape[:o.n], 56)
    premium, quarter = eb._quarter_profile(o.cal, cal, logs - shape[:o.n], "profile")
    shape[:, 1] += np.where(_gate(o.cal), premium, 0.)
    shape, holidays = _holiday_adjust(o.cal, cal, logs, shape)
    adjusted = logs - shape[:o.n]
    rate = np.log(o.train.mfd_7daily_yield).rolling(7, min_periods=1).median().to_numpy()
    adjusted[:, 0] -= .65 * (rate - rate[-1])
    mature = o.mature[o.n-1]
    use = o.ordinary[:o.n] & (o.mature[:o.n] == mature)
    h = np.arange(1, len(o.future) + 1)
    scale = _whales(o.cal, raw, logs)
    path = shape[o.n:].copy() + scale[o.n:]
    if not mature:
        # Warm-up residuals during rapid adoption use the origin's projected exposure.
        aum = np.log(o.train.tBalance.to_numpy())
        adjusted -= aum[:, None]
        slope = np.clip((np.median(aum[-7:]) - np.median(aum[-28:-21])) / 21, -.02, .02)
        path += (aum[-1] + slope * 20 * -np.expm1(-h/20))[:, None]
    near = .20 + .25 * np.exp(-h / 14.)
    for window, mass in ((21, near), (28, .25), (49, .25), (o.n, .50 - near)):
        sample = adjusted[-window:][use[-window:]]
        qs = (.5, .5) if window == o.n else (.51, .45)
        path += np.asarray(mass).reshape(-1, 1) * [np.quantile(v, q) for v, q in zip(sample.T, qs)]
    cache.unfed[key] = path
    cache.anchor_details[key] = dict(
        quarter_early_log=quarter["early_log_effect"], quarter_late_log=quarter["late_log_effect"],
        forecast_quarter_log=np.where(_gate(o.future), premium[o.n:], 0.).tolist(), holidays=holidays,
        whale_multipliers={label: np.exp(scale[np.flatnonzero(mask)[0]]).tolist()
                           for label,mask in (("weekday", o.dow<5), ("saturday", o.dow==5), ("sunday", o.dow==6))})
    return path


def _anchor(o, cache):
    path = _unfed(o, cache).copy()
    batches = []
    cfg = adaptive.DEFAULT
    for origin, n, known in adaptive._settled_blocks(o):
        inner = Origin(o.train.iloc[:n], known, origin)
        batches.append((origin, known, {cfg: np.exp(_unfed(inner, cache))}))
    if batches:
        path[:, 0] += .5 * adaptive._feedback(o, cfg, batches)
    return path


@dataclass
class Block:
    x: np.ndarray
    anchor: np.ndarray


def _block(train, future, cache):
    cutoff = train.report_date.iat[-1]
    key = (cutoff, len(future))
    if key not in cache.blocks:
        o = Origin(train, future, cutoff)
        logs = _anchor(o, cache)
        future = o.future
        state = parent._state(o.train)[-1]
        lag = future.interest_confirm_lag.to_numpy()
        x = np.column_stack([parent._calendar_features(future), lag, lag * future.is_statutory_holiday,
                             future.is_payday_shifted, future.dow * future.is_payday_shifted,
                             _gate(future), _gate(future) & (future.dom < 10),
                             np.arange(1, len(future) + 1),
                             np.tile(state, (len(future), 1))])
        cache.blocks[key] = Block(np.ascontiguousarray(x, dtype=np.float32), np.exp(logs))
    return cache.blocks[key]


def _training_rows(history, cache):
    xs, ys, dates = [], [], []
    cutoff = history.report_date.iat[-1]
    for start in pd.date_range(FIRST_BLOCK, cutoff - DAY, freq="14D"):
        # No labels whose origin and target straddle the March level break.
        end = min(start + 30 * DAY, cutoff, MATURE - DAY if start < MATURE else cutoff)
        n = history.report_date.searchsorted(start, side="right")
        known = history.iloc[n:n + (end-start).days]
        if known.empty:
            continue
        block = _block(history.iloc[:n], known, cache)
        xs.append(block.x)
        ys.append(np.clip(np.log(known[list(TARGETS)].to_numpy() / block.anchor), -.35, .35))
        dates.extend(known.report_date)
    return np.vstack(xs), np.vstack(ys), pd.DatetimeIndex(dates)


def _tree(kind, seed, x, y, w, xf, objective=None, device="cpu"):
    if kind == "lgbm":
        params = dict(objective="regression_l1", max_depth=3, num_leaves=5, min_child_samples=12,
                      feature_fraction=.7, bagging_fraction=.8, bagging_freq=1, lambda_l1=.7,
                      lambda_l2=14, learning_rate=.045, seed=seed, max_bin=32, num_threads=1,
                      deterministic=True, force_col_wise=True, verbosity=-1)
        model = lgb.train(params, lgb.Dataset(x, label=y, weight=w), num_boost_round=50)
        return model.predict(xf, num_threads=1)
    if kind == "catboost":
        model = CatBoostRegressor(loss_function="MAE", iterations=50, depth=3, l2_leaf_reg=18,
                                  learning_rate=.05, random_strength=1.5, random_seed=seed,
                                  bootstrap_type="Bernoulli", subsample=.8, border_count=32,
                                  task_type="GPU" if device == "cuda" else "CPU", thread_count=1,
                                  allow_writing_files=False, verbose=False)
        model.fit(x, y, sample_weight=w)
        return model.predict(xf, thread_count=1)
    params = dict(objective=objective, max_depth=3, min_child_weight=10, subsample=.8,
                  colsample_bytree=.7, reg_lambda=16, reg_alpha=.35, eta=.05, base_score=0.,
                  tree_method="hist", max_bin=32, seed=seed, device=device, nthread=1)
    if objective == "reg:pseudohubererror":
        params["huber_slope"] = .2
    model = xgb.train(params, xgb.DMatrix(x, label=y, weight=w, nthread=1), num_boost_round=50)
    return model.predict(xgb.DMatrix(xf, nthread=1))


def _path(kind, history, future, cache):
    origin = history.report_date.iat[-1]
    key = (kind, origin, len(future))
    if key not in cache.paths:
        x, y, dates = _training_rows(history, cache)
        age = (origin - dates).days.to_numpy()
        # Each labeled day has unit mass across its different forecast horizons.
        freq = pd.Series(dates).map(pd.Series(dates).value_counts()).to_numpy()
        w = np.exp2(-age / 100.) * np.where(dates >= MATURE, 1., .20) / freq
        w /= w.mean()
        block = _block(history, future, cache)
        objectives = ("reg:pseudohubererror", "reg:absoluteerror") if kind == "xgb" else (None,)
        cols = []
        for v in y.T:
            fits = [_tree(kind, seed, x, v, w, block.x, obj) for seed in SEEDS for obj in objectives]
            cols.append(np.mean(fits, axis=0))
        cache.paths[key] = block.anchor, np.clip(np.column_stack(cols), -.35, .35)
    return cache.paths[key]


def _forecast(kind, train_df, future_df, cutoff_date, cache=None):
    cache = Cache() if cache is None else cache
    o = Origin(train_df, future_df, cutoff_date)
    cutoff = o.train.report_date.iat[-1]
    # A disjoint, anchored grid lets early folds tune on fully settled warm-up
    # paths. At least 14 labeled days are required, even on the earliest CV10 fold.
    scores, spans = [], []
    for origin in pd.date_range("2014-01-03", cutoff - 14 * DAY, freq="28D")[-3:]:
        n = o.train.report_date.searchsorted(origin, side="right")
        known = o.train.iloc[n:n+min(28, (cutoff-origin).days)]
        if origin < MATURE:
            known = known[known.report_date < MATURE]
        if len(known) < 14:
            continue
        anchor, resid = _path(kind, o.train.iloc[:n], known, cache)
        truth = known[list(TARGETS)].to_numpy()
        scores.append([30 * score_lin(abs(anchor * np.exp(a*resid) / truth - 1)).mean(axis=0)
                       for a in ALPHAS])
        spans.append((str(origin.date()), str(known.report_date.iat[-1].date())))
    if not scores:
        raise ValueError("No settled rolling origins for positive residual scale selection")
    scores = np.asarray(scores)
    improvement = scores - scores[:, [0], :]
    uncertainty = improvement.std(axis=0) / np.sqrt(len(scores))
    alpha = ALPHAS[np.argmax(improvement.mean(axis=0) - uncertainty, axis=0)]
    anchor, resid = _path(kind, o.train, o.future, cache)
    out = pd.DataFrame(anchor * np.exp(alpha * resid), columns=PREDICTIONS)
    out.insert(0, "report_date", o.future.report_date)
    out.attrs.update(anchor=anchor.tolist(), anchor_details=cache.anchor_details[cutoff, len(o.future)],
                     alpha=alpha.tolist(), spans=spans,
                     scores=scores.tolist(), alphas=ALPHAS.tolist())
    return out


def _component_paths(o, ledger):
    train = o.train[o.train.report_date >= comp.CARD_START].reset_index(drop=True)
    frame = pd.concat([train[list(CALENDAR_COLUMNS)], o.future], ignore_index=True)
    cal = _calendar_without_departure(frame)
    n = len(train)
    caps = ledger.through(train.report_date.iat[-1]).loc[train.date_int]
    np.testing.assert_array_equal(caps[CAP_FIELDS], train[CAP_FIELDS])
    raw = np.log(train[list(comp.COMPONENTS)].to_numpy(float))
    capped = raw.copy()
    capped[:, [0, 1, 4]] = np.log(caps[CAP_NAMES].to_numpy(float))
    aum = np.log(train.yBalance.to_numpy())
    turnover = capped - aum[:, None]
    ratio = turnover - periodic._local_level(turnover, cal, centered=False)
    shape = comp._eb_shape(cal, ratio, np.arange(n-1, -1, -1))
    adjusted = capped - shape[:n]
    exposure = .5 * (aum + np.logaddexp(adjusted[:, 0], adjusted[:, 1]))
    complete = n if cal.dates[n-1].is_month_end else (cal.month_id[:n] < cal.month_id[n-1]).sum()
    pooled, _ = comp._quarter_premiums(cal, adjusted[:complete], aum[:complete], frame.is_workday.to_numpy())
    gate = _gate(frame)
    effects = {}
    for j in (3, 4):
        _, ev = eb._quarter_profile(frame, cal, np.c_[exposure, adjusted[:, j]], "profile")
        bins = pooled[j-3] + np.array([ev["early_log_effect"], ev["late_log_effect"]]) - ev["work_log_effect"]
        if j == 3:
            bins = .65 * bins if pooled[0] else np.zeros(2)
        shape[:, j] += gate * np.where(cal.dom < 10, *bins)
        effects[comp.COMPONENTS[j]] = bins.tolist()
    shape, holidays = _holiday_adjust(frame, cal, capped, shape)
    rate = np.log(train.mfd_7daily_yield.rolling(7, min_periods=1).median().to_numpy())
    users = np.log(train.nonzero_bal_users.rolling(7, min_periods=1).median().to_numpy())
    level = comp._anchor(cal, capped - shape[:n], capped, rate, users, "eb")
    projected = comp._forecast_yield(train, len(o.future))
    level += np.log(projected / projected[0])[:, None] * comp.ELASTICITY
    scale = _whales(frame, raw, capped)
    diagnostics = dict(quarter_log_effects=effects, holidays=holidays,
                       capped_user_excess_fen={key: int(caps[f].sum()-caps[key].sum())
                                               for key,f in zip(CAP_NAMES, CAP_FIELDS)})
    return np.exp(level + shape[n:] + scale[n:]), diagnostics


def _rate_candidates(history, horizon):
    """Short yield shocks compete with persistent asset repricing at each origin."""
    prior = comp._interest_path(history, horizon)
    log_rate = np.log(history.mfd_daily_yield.to_numpy())
    week = np.median(log_rate[-7:])
    recent = np.median(log_rate[-3:])
    mid = (np.median(log_rate[-15:-8]) - np.median(log_rate[-43:-36])) / 28.
    slope = (week - np.median(log_rate[-35:-28])) / 28.
    h = np.arange(1, horizon+1)
    # Commercial paper reprices more slowly than overnight cash. Translate the
    # trailing term rate to the fund's daily quote using only the known conversion.
    convert = np.median(history.mfd_daily_yield.tail(28) / history.mfd_7daily_yield.tail(28))
    term = np.log(convert * history.Interest_6_M.tail(21).median())
    term_path = week + (term-week) * -np.expm1(-h/65)
    return np.column_stack([prior, np.exp(.5*(week+recent) + np.clip(slope, -.009, .009)*30*-np.expm1(-h/30)),
                            np.exp(week + np.clip(mid, -.009, .009)*30*-np.expm1(-h/30)),
                            np.exp(recent) * np.ones(horizon), np.exp(term_path)])


def _project_rate(train, horizon):
    candidates = _rate_candidates(train, horizon)
    loss = []
    # Score genuine historical forecasts before choosing how rapidly yields revert.
    for end in range(len(train)-28, max(85, len(train)-112), -7):
        known = train.iloc[end:end+28]
        past = train.iloc[:end]
        forecasts = _rate_candidates(past, 28)
        loss.append(abs(forecasts / known.mfd_daily_yield.to_numpy()[:, None] - 1).mean(axis=0))
    errors = np.average(loss, axis=0, weights=np.exp2(-np.arange(len(loss))/5))
    weights = np.exp(-(errors-errors.min())/.012)
    return np.average(candidates, axis=1, weights=weights)


def _confirmation_factors(train):
    # A credit on Mon..Sun can include purchases made 4,4,2,2,2,2,3 days ago.
    # Unconfirmed purchases are removed from the preceding close. Netting within
    # individual accounts and per-user fen rounding are estimated on settled days.
    delays = np.array([4, 4, 2, 2, 2, 2, 3])[train.dow.to_numpy()]
    eligible = train.tBalance.shift().copy()
    for lag in (1, 2, 3):
        eligible -= train.direct_purchase_amt.shift(lag).where(delays > lag, 0.)
    ratio = (train.share_amt * 10_000 / (eligible * train.mfd_daily_yield))
    ratio = ratio[train.report_date.ge(MATURE) & eligible.gt(0)].dropna().tail(70)
    groups = ratio.groupby(train.loc[ratio.index, "dow"]).agg(["median", "size"]).reindex(range(7))
    center = ratio.median()
    return ((groups["median"]*groups["size"] + center)/(groups["size"]+1)).fillna(center)


def _simulate(o, flows, anchor):
    # Reconcile the two noisy bank channels with portfolio evidence. The retail
    # path and wallet transfer get no aggregate quarter-end effect. Interest
    # enters the bank reconciliation only after today's confirmed amount is known.
    train = o.train
    rates = _project_rate(train, len(flows))
    factors = _confirmation_factors(train)
    deposits = train.direct_purchase_amt.tail(3).astype("int64").tolist()
    closing = int(train.tBalance.iat[-1])
    rows = []
    for v, total, rate, dow in zip(flows, anchor, rates, o.future.dow, strict=True):
        opening = closing
        delay = (4, 4, 2, 2, 2, 2, 3)[dow]
        unconfirmed = sum(deposits[1-delay:])
        eligible, factor = opening-unconfirmed, factors.at[dow]
        share = round(eligible * rate * factor / 10_000)
        bal, bank, consume, tobal, card = v
        # Equal precision on the component and portfolio forecasts in log space.
        # Clamp the noisy implied channel to a symmetric factor-of-two range.
        bank *= np.sqrt(np.clip((total[0]-share-bal)/bank, .5, 2.))
        card *= np.sqrt(np.clip((total[1]-consume-tobal)/card, .5, 2.))
        bal, bank, consume, tobal, card = map(round, (bal, bank, consume, tobal, card))
        p, r = bal+bank+share, consume+tobal+card
        closing = opening+p-r
        if min(closing, share, bal, bank, consume, tobal, card) <= 0:
            raise ValueError("Nonpositive cash flow or simulated balance")
        rows.append([bal, bank, consume, tobal, card, share, opening, closing, rate,
                     delay, unconfirmed, eligible, factor, p, r])
        deposits.append(bal+bank)
    result = pd.DataFrame(rows, columns=[*comp.COMPONENTS, "share_amt", "yBalance", "tBalance",
                                         "mfd_daily_yield", "confirmation_delay", "pending_direct_purchase",
                                         "eligible_balance",
                                         "share_weekday_factor", *PREDICTIONS])
    result.insert(0, "report_date", o.future.report_date)
    return result


def w35_b1_comp_segqend_500k(train_df, future_df, cutoff_date, *, cache=None, ledger=None):
    o = Origin(train_df, future_df, cutoff_date)
    cache = Cache() if cache is None else cache
    ledger = RawCaps.read() if ledger is None else ledger
    flows, details = _component_paths(o, ledger)
    anchor = np.exp(_anchor(o, cache))
    out = _simulate(o, flows, anchor)
    out.attrs.update(anchor=anchor.tolist(), components=details,
                     anchor_details=cache.anchor_details[o.train.report_date.iat[-1], len(o.future)])
    return out


def w35_d1_lgbm_segqend_500k(train_df, future_df, cutoff_date, **kwargs):
    return _forecast("lgbm", train_df, future_df, cutoff_date, **kwargs)


def w35_d2_catboost_segqend_500k(train_df, future_df, cutoff_date, **kwargs):
    return _forecast("catboost", train_df, future_df, cutoff_date, **kwargs)


def w35_d3_xgb_segqend_500k(train_df, future_df, cutoff_date, **kwargs):
    return _forecast("xgb", train_df, future_df, cutoff_date, **kwargs)


MODELS = {f.__name__: f for f in (w35_d1_lgbm_segqend_500k, w35_d2_catboost_segqend_500k,
                                   w35_d3_xgb_segqend_500k, w35_b1_comp_segqend_500k)}
