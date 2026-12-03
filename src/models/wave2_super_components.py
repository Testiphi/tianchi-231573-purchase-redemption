"""Cutoff-fitted component forecasts and a recursive, integer-fen interest ledger."""

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.linear_model import QuantileRegressor

from src.calendar_cn import CALENDAR_COLUMNS
from src.models.family_a_periodic import _Calendar, _Event, _local_level, _workday_prior
from src.models.family_b_components import (
    CARD_START, COMPONENTS, MATURE, OUTPUT, _forecast_yield, _huber_predict,
    _origin_features, _tree_calendar,
)


# These elasticities refer to log flow per log change in quoted yield.
ELASTICITY = np.array([0.35, 0.95, 0., 0., 0.])
# Narrower log-influence bounds for bank deposits and bank-card withdrawals.
INFLUENCE = np.array([0.35, 0.23, 0.40, 0.35, 0.23])
L1_QUANTILES = (0.48, 0.48, 0.50, 0.50, 0.49)


def _factors(code, residual, weights, size, prior):
    """Shrink each component's winsorized factor toward one with prior day mass."""
    out = np.zeros((size, len(COMPONENTS)))
    for group in np.unique(code[weights > 0]):
        use = (code == group) & (weights > 0)
        vals = residual[use]
        center = np.median(vals, axis=0)
        delta = np.average(np.clip(vals - center, -INFLUENCE, INFLUENCE),
                           weights=weights[use], axis=0)
        mass = weights[use].sum()
        out[group] = np.log1p(mass / (mass + prior) * np.expm1(center + delta))
    return out


def _eb_shape(cal, ratio, age):
    n = len(ratio)
    mature, normal = cal.mature[:n], cal.normal[:n]
    decay = np.exp2(-age / 180)
    valid = np.isfinite(ratio).all(axis=1)
    shape = np.zeros((len(cal.dates), len(COMPONENTS)))
    for regime in (False, True):
        # Borrow the last two months of weekdays while the new regime is small.
        use = mature == regime
        if regime and mature.sum() < 45:
            use = age < 60
        dow = _factors(cal.dow[:n], ratio, decay * valid * normal * use, 7, 0.5)
        rows = cal.mature == regime
        shape[rows] = (dow[cal.dow[rows]] + dow[cal.role_dow[rows]]) / 2
    resid = ratio - shape[:n]
    for regime in (False, True):
        ref = (mature == regime) & valid & normal
        if ref.any():
            resid[mature == regime] -= np.median(resid[ref], axis=0)

    weights = valid * normal * decay * np.where(mature, 1., 0.28)
    phase = 2 * np.pi * (cal.dom - 1) / 31
    basis = np.column_stack([wave(k * phase) for k in (1, 2) for wave in (np.sin, np.cos)])
    idx = weights > 0
    x = basis[:n][idx]
    wx = x.T * weights[idx]
    shape_month = basis @ np.linalg.solve(wx @ x + 10 * np.eye(4),
                                          wx @ np.clip(resid[idx], -INFLUENCE, INFLUENCE))
    end = np.minimum(cal.end, 4)
    effect = _factors(end[:n], resid - shape_month[:n], weights, 5, 6.)
    shape_month += effect[end] - effect[4]
    exact = _factors(cal.dom[:n], resid - shape_month[:n], weights, 32, 5.)
    shape_month += exact[cal.dom]
    for mask in (cal.first_work, cal.last_work, cal.shift_pre, cal.shift_post):
        code = mask.astype(int)
        effect = _factors(code[:n], resid - shape_month[:n], weights, 2, 8.)
        shape_month += mask[:, None] * (effect[1] - effect[0])

    residual = resid - shape_month[:n]
    event = cal.event
    weights = valid * np.where(mature, 1., 0.8) * np.exp2(-age / 600)
    holiday = np.isin(event, (_Event.HOLIDAY_WEEKDAY, _Event.HOLIDAY_WEEKEND))
    common = _factors(event[:n], residual, weights * holiday[:n], len(_Event), 1.)
    length = _factors(cal.long[:n].astype(int), residual - common[event[:n]],
                      weights * holiday[:n], 2, 3.)
    closure = holiday[:, None] * length[cal.long.astype(int)]
    effects = _factors(event[:n], residual - closure[:n], weights, len(_Event), 1.)
    effects[_Event.NORMAL] = 0.
    return shape + shape_month + closure + effects[event]


def _linear_shape(cal, ratio, age, kind):
    n = len(ratio)
    normal = cal.normal[:n]
    weights = np.where(cal.mature[:n], 1., np.where(normal, 0.24, 0.8))
    weights *= np.exp2(-age / np.where(normal, 150., 550.))
    x = np.column_stack([_workday_prior(cal, n, len(cal.dates), weights),
                         0.48 * np.eye(31)[cal.dom - 1]])
    # Shrink the parametric calendar toward the empirical periodic shape. The
    # fixed offset retains sparse DOM/event information under the L1 penalty.
    offset = 0.5 * _eb_shape(cal, ratio, age)
    residual = ratio - offset[:n]
    ok = np.isfinite(ratio).all(axis=1)
    result = []
    for j, q in enumerate(L1_QUANTILES):
        if kind == "huber":
            seasonal = _huber_predict(x[:n][ok], residual[ok, j], weights[ok], x)
        else:
            model = QuantileRegressor(quantile=q, alpha=0.003, solver="highs")
            model.fit(x[:n][ok], residual[ok, j], sample_weight=weights[ok])
            seasonal = model.predict(x)
        result.append(seasonal)
    return offset + np.column_stack(result)


def _quarter_premiums(cal, adjusted, log_aum, work):
    """Compare normal workdays in adjacent months; early quarters need both neighbors."""
    n = len(adjusted)
    evidence, weights = [], []
    # During adoption, both the deposit base and customer balances were growing.
    exposure = 0.5 * (log_aum + np.logaddexp(adjusted[:, 0], adjusted[:, 1]))
    for regime in (False, True):
        ok = cal.normal[:n] & work[:n] & (cal.mature[:n] == regime)
        month = cal.month_id[:n][ok]
        vals = adjusted[ok, 3:].copy()
        if not regime:
            vals -= exposure[ok, None]
        levels = {}
        for m in np.unique(month):
            group = vals[month == m]
            if len(group) >= 6:
                levels[m] = (np.median(group, axis=0), min(1., len(group) / 16))
        for m, (value, mass) in levels.items():
            if m % 3 != 2:
                continue
            neighbors = [levels[k] for k in (m - 1, m + 1) if k in levels]
            if not neighbors and regime:
                # At the first mature March cutoff no April has closed. Borrow the
                # February workday contrast at equal exposure, with half support.
                prev = cal.normal[:n] & work[:n] & (cal.month_id[:n] == m - 1)
                curr = ok & (cal.month_id[:n] == m)
                if prev.sum() >= 6:
                    normalized = adjusted[:, 3:] - exposure[:, None]
                    evidence.append(np.median(normalized[curr], axis=0)
                                    - np.median(normalized[prev], axis=0))
                    weights.append(0.5 * mass)
            if not neighbors or (not regime and len(neighbors) != 2):
                continue
            evidence.append(value - np.mean([v for v, _ in neighbors], axis=0))
            weights.append(mass * min(w for _, w in neighbors) * (1. if regime else 0.5))
    if not evidence:
        return np.zeros(2), 0
    evidence = np.asarray(evidence)
    premium = np.asarray(weights) @ np.clip(evidence, -0.45, 0.45)
    premium /= (np.sum(weights) + np.array([2., 0.5]))
    # Balance transfers need corroboration from at least two independent quarters.
    if (evidence[:, 0] > 0).sum() < 2:
        premium[0] = 0.
    return np.maximum(0., premium), len(evidence)


def _anchor(cal, adjusted, logs, log_rate, log_users, kind):
    n = len(adjusted)
    horizon = np.arange(1, len(cal.dates) - n + 1)
    age = np.arange(n - 1, -1, -1)
    recent = cal.normal[:n] & (cal.mature[:n] == cal.mature[n - 1])
    adjusted = adjusted + (log_rate[-1] - log_rate)[:, None] * ELASTICITY
    # Remove the change in retail exposure before estimating per-customer growth.
    adjusted[:, 2] += log_users[-1] - log_users
    old, new = recent & (age >= 14) & (age < 42), recent & (age < 14)
    slopes = np.zeros(len(COMPONENTS))
    if min(old.sum(), new.sum()) >= 5:
        diff = np.median(adjusted[new], axis=0) - np.median(adjusted[old], axis=0)
        daily = diff / (age[old].mean() - age[new].mean())
        # Consumption's secular growth gets more support than noisy transfer trends.
        cap = np.array([0.002, 0.002, 0.006, 0.002, 0.002])
        slopes = cap * np.tanh(daily / cap) * [0.42, 0.42, 0.90, 0.35, 0.35]
    at_origin = adjusted + np.minimum(age, 42)[:, None] * slopes
    level = np.zeros(len(COMPONENTS))
    q = L1_QUANTILES if kind == "l1" else (0.46, 0.46, 0.50, 0.47, 0.47)
    # Four log-location estimates; keep the long window weak for growing consumption.
    for window, mass in ((21, .31), (28, .27), (49, .25), (n, .17)):
        keep = recent & (age < window)
        if not keep.any():
            keep = recent
        vals = at_origin[keep]
        center = np.array([np.quantile(vals[:, j], p) for j, p in enumerate(q)])
        if kind == "l1":
            # The volume and mean-relative-error scales differ under a skewed
            # ticket distribution. Calibrate their geometric midpoint on the
            # summed cash flows, preserving within-day component co-movement.
            fitted = np.exp(center + logs[keep] - vals)
            observed = np.exp(logs[keep])
            for side in (slice(0, 2), slice(2, 5)):
                pred, truth = fitted[:, side].sum(axis=1), observed[:, side].sum(axis=1)
                truth = np.clip(truth, pred * 0.45, pred / 0.45)
                scale = 0.5 * (np.log(truth.sum() / pred.sum()) - np.log((pred / truth).mean()))
                center[side] += len(vals) / (len(vals) + 14) * scale
        level += mass * center
    level = level + 20 * (-np.expm1(-horizon[:, None] / 20)) * slopes
    user_growth = np.clip((log_users[-1] - log_users[-29]) / 28, 0., 0.01)
    level[:, 2] += user_growth * 28 * (-np.expm1(-horizon / 28))
    return level


def _base(train, future, kind):
    frame = pd.concat([train[list(CALENDAR_COLUMNS)], future[list(CALENDAR_COLUMNS)]],
                      ignore_index=True)
    cal = _Calendar(frame)
    n = len(train)
    logs = np.log(train[list(COMPONENTS)].to_numpy(float))
    aum = np.log(train["yBalance"].to_numpy(float))
    # Denominators use earlier normal days only, resetting at the mature-regime break.
    turnover = logs - aum[:, None]
    ratio = turnover - _local_level(turnover, cal, centered=False)
    age = np.arange(n - 1, -1, -1)
    shape = _eb_shape(cal, ratio, age) if kind == "eb" else _linear_shape(cal, ratio, age, kind)
    work = frame["is_workday"].to_numpy(bool)
    premium, quarters = _quarter_premiums(cal, logs - shape[:n], aum, work)
    gate = work & cal.quarter_end
    shape[:, 3:] += gate[:, None] * premium
    rate = np.log(train["mfd_7daily_yield"].rolling(7, min_periods=1).median().to_numpy())
    log_users = np.log(train["nonzero_bal_users"].rolling(7, min_periods=1).median().to_numpy())
    level = _anchor(cal, logs - shape[:n], logs, rate, log_users, kind)
    # Feed only the change in the daily-rate projection into purchase elasticity.
    projected = _forecast_yield(train, len(future))
    level += np.log(projected / projected[0])[:, None] * ELASTICITY
    return level + shape[n:], dict(tftobal=float(premium[0]), tftocard=float(premium[1]),
                                   quarters=quarters)


def _tree_features(history, future, base):
    cal = _Calendar(future)
    state, macro = _origin_features(history)
    gate = future["is_workday"].to_numpy(bool) & cal.quarter_end
    # The raw Wave 1 tree calendar ends in the unconditional quarter-month flag.
    calendar = _tree_calendar(future)[:, :-1]
    common = np.column_stack([calendar, cal.role_dow, cal.event, cal.first_work, cal.last_work,
                              cal.shift_pre, cal.shift_post, np.arange(1, len(future) + 1),
                              np.tile(macro, (len(future), 1))])
    return [np.column_stack([common, gate if j >= 3 else np.zeros(len(future)),
                             base[:, j] - np.log(history[COMPONENTS[j]].tail(21).mean()),
                             np.tile(state[j], (len(future), 1))])
            for j in range(len(COMPONENTS))]


def _tree_paths(train, future, base):
    """Refit each historical EB denominator before exposing that origin's labels."""
    dates = pd.DatetimeIndex(train["report_date"])
    blocks, targets, date_ids = [], [], []
    for origin in range(48, len(train) - 1, 7):
        if MATURE <= dates[origin] < MATURE + pd.Timedelta(days=7):
            continue
        ids = np.arange(origin + 1, min(origin + 32, len(train)))
        if dates[origin] < MATURE:
            ids = ids[dates[ids] < MATURE]
        if not len(ids):
            continue
        history = train.iloc[:origin + 1]
        calendar = train.iloc[ids][list(CALENDAR_COLUMNS)]
        anchor, _ = _base(history, calendar, "eb")
        blocks.append(_tree_features(history, calendar, anchor))
        targets.append(np.log(train.iloc[ids][list(COMPONENTS)].to_numpy()) - anchor)
        date_ids.extend(ids)
    target = np.vstack(targets)
    ids = np.asarray(date_ids)
    age = (dates[-1] - dates[ids]).days.to_numpy()
    # Repeated forecasts for one target day share that day's training weight.
    weight = np.exp2(-age / 130) * np.where(dates[ids] >= MATURE, 1., 0.18)
    weight /= np.bincount(ids)[ids]
    weight /= weight.mean()
    xf = _tree_features(train, future, base)
    maturity = (dates >= MATURE).sum()
    strength = 0.65 * maturity / (maturity + 40)
    correction = np.empty_like(base)
    for j in range(len(COMPONENTS)):
        x = np.vstack([block[j] for block in blocks])
        bags = []
        for seed in (19, 73):
            model = LGBMRegressor(objective="regression_l1", n_estimators=75, learning_rate=0.035,
                                  max_depth=3, num_leaves=7, min_child_samples=35, reg_lambda=3.,
                                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                  random_state=seed, deterministic=True, force_col_wise=True,
                                  n_jobs=1, verbosity=-1)
            model.fit(x, target[:, j], sample_weight=weight)
            bags.append(model.booster_.predict(xf[j], num_threads=1))
        cat = CatBoostRegressor(loss_function="MAE", depth=3, iterations=85, learning_rate=0.045,
                                random_seed=41, thread_count=1, allow_writing_files=False,
                                verbose=False)
        cat.fit(x, target[:, j], sample_weight=weight)
        correction[:, j] = 0.5 * (np.mean(bags, axis=0) + cat.predict(xf[j]))
    return base + strength * np.clip(correction, -0.4, 0.4)


def _interest_path(train, horizon):
    """Correct the damped yield trend for the cutoff's one-month SHIBOR spread.

    Estimate pass-through using weekly-spaced, already settled historical quotes.
    The comparison path for every training origin uses quotes through that origin.
    """
    logs = np.log(train["mfd_daily_yield"])
    mid = logs.rolling(7).median()
    start = (logs.rolling(3).median() + logs.ewm(span=14, adjust=False).mean()) / 2
    fast = (mid - mid.shift(14)) / 14
    slow = (mid - logs.rolling(14).median().shift(28)) / 31.5
    slope = 0.0035 * np.tanh((0.4 * fast + 0.6 * slow) / 0.0035)
    gap = np.log(train["Interest_1_M"].rolling(7).median()
                 / train["mfd_7daily_yield"].rolling(3).median()).clip(-0.4, 0.4)
    numerator, denominator = 0.08 * 0.5, 0.08
    for h in (7, 14, 28):
        ix = np.arange(48, len(train) - h, 7)
        ref = start.iloc[ix].to_numpy() + slope.iloc[ix].to_numpy() * (1 - 0.94 ** h) / 0.06
        error = logs.iloc[ix + h].to_numpy() - ref
        x = gap.iloc[ix].to_numpy() * (-np.expm1(-h / 35))
        w = np.exp2(-(len(train) - 1 - ix - h) / 90)
        numerator += np.sum(w * x * np.clip(error, -0.10, 0.10))
        denominator += np.sum(w * x * x)
    beta = np.clip(numerator / denominator, 0., 1.)
    h = np.arange(1, horizon + 1)
    return _forecast_yield(train, horizon) * np.exp(beta * gap.iloc[-1] * (-np.expm1(-h / 35)))


def _ledger(train, future, flows):
    rates = _interest_path(train, len(future))
    eligible = train["yBalance"].shift(2) * train["mfd_daily_yield"] / 10_000
    ratio = (train["share_amt"] / eligible).loc[train["report_date"].ge(MATURE)].dropna().tail(70)
    center = ratio.median()
    groups = ratio.groupby(train.loc[ratio.index, "dow"]).agg(["median", "size"]).reindex(range(7))
    factors = ((groups["size"] * groups["median"] + center) / (groups["size"] + 1)).fillna(center)
    openings = train["yBalance"].iloc[-2:].astype("int64").tolist()
    closing = int(train["tBalance"].iloc[-1])
    rows = []
    for flow, rate, day in zip(flows, rates, future["dow"]):
        opening = closing
        factor = factors.at[day]
        lag = openings[-2]
        share = round(lag * rate * factor / 10_000)
        bal, bank, consume, tobal, tocard = map(int, np.rint(flow))
        purchase, redeem = bal + bank + share, consume + tobal + tocard
        closing = opening + purchase - redeem
        if min(closing, share, bal, bank, consume, tobal, tocard) <= 0:
            raise ValueError("Nonpositive forecast amount or closing balance")
        rows.append([bal, bank, consume, tobal, tocard, share, opening, closing, rate,
                     lag, factor, purchase, redeem])
        openings.append(opening)
    result = pd.DataFrame(rows, columns=[*COMPONENTS, "share_amt", "yBalance", "tBalance",
                                         "mfd_daily_yield", "share_lag2_opening",
                                         "share_weekday_factor", "pred_purchase", "pred_redeem"])
    result.insert(0, "report_date", future["report_date"].to_numpy())
    return result


def forecast_components(train_df, future_df, cutoff_date, model_id):
    cutoff = pd.Timestamp(cutoff_date)
    train = train_df.loc[train_df["report_date"].between(CARD_START, cutoff)].sort_values(
        "report_date", ignore_index=True)
    future = future_df.loc[:, list(CALENDAR_COLUMNS)].sort_values("report_date", ignore_index=True)
    if cutoff < MATURE or train.empty or train["report_date"].iloc[-1] != cutoff:
        raise ValueError("Need mature history including the cutoff closing balance")
    if not pd.DatetimeIndex(train["report_date"]).equals(pd.date_range(CARD_START, cutoff)):
        raise ValueError("Missing or duplicate historical ledger dates")
    expected = pd.date_range(cutoff + pd.Timedelta(days=1), periods=len(future))
    if future.empty or not pd.DatetimeIndex(future["report_date"]).equals(expected):
        raise ValueError("Need consecutive forecast dates beginning immediately after cutoff")
    kind = KINDS[model_id]
    base, premium = _base(train, future, "eb" if kind == "tree" else kind)
    if kind == "tree":
        base = _tree_paths(train, future, base)
    result = _ledger(train, future, np.exp(base))
    result.attrs["workday_quarter_end_log_premium"] = premium
    return result


def w2_b1_comp_eb_simshare(train_df, future_df, cutoff_date):
    return forecast_components(train_df, future_df, cutoff_date, "w2_b1_comp_eb_simshare")[OUTPUT]


def w2_b2_comp_huber_qend_simshare(train_df, future_df, cutoff_date):
    return forecast_components(train_df, future_df, cutoff_date, "w2_b2_comp_huber_qend_simshare")[OUTPUT]


def w2_b3_comp_l1_qend_simshare(train_df, future_df, cutoff_date):
    return forecast_components(train_df, future_df, cutoff_date, "w2_b3_comp_l1_qend_simshare")[OUTPUT]


def w2_b4_comp_lgbm_resid_simshare(train_df, future_df, cutoff_date):
    return forecast_components(train_df, future_df, cutoff_date, "w2_b4_comp_lgbm_resid_simshare")[OUTPUT]


MODELS = {fn.__name__: fn for fn in (w2_b1_comp_eb_simshare, w2_b2_comp_huber_qend_simshare,
                                      w2_b3_comp_l1_qend_simshare, w2_b4_comp_lgbm_resid_simshare)}
KINDS = dict(zip(MODELS, ("eb", "huber", "l1", "tree")))
