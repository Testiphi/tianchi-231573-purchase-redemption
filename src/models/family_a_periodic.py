"""Periodic flow models. All amounts and balances supplied to the callbacks are fen."""

from enum import IntEnum

import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor, QuantileRegressor

from src.calendar_cn import CALENDAR_COLUMNS
from src.data import TARGETS
from src.metrics import WEIGHTS, score_lin


MATURE = pd.Timestamp("2014-03-01")
RATIO_START = pd.Timestamp("2013-07-15")
FIRST_INNER_ORIGIN = pd.Timestamp("2014-03-15")
RAW = list(TARGETS)
PROFILES = {
    "eb": ("DOM prior 4 days", "DOM prior 9 days"),
    "huber": ("Huber alpha 8", "Huber alpha 24"),
    "quantile": ("q=.47/.45", "q=.50/.50"),
    "capped": ("200k/200k RMB", "200k/500k RMB"),
    "turnover": ("balanced rate anchor", "recent rate anchor"),
}


class _Event(IntEnum):
    NORMAL = 0
    HOLIDAY_WEEKDAY = 1
    HOLIDAY_WEEKEND = 2
    MAKEUP_POST_SUN = 3
    MAKEUP_PRE_SUN = 4
    MAKEUP_SAT = 5
    RETURN_TUE = 6
    PRE_LONG_1 = 7
    PRE_LONG_2 = 8
    PRE_SHORT_1 = 9
    OTHER_RETURN = 10


class _Calendar:
    """Unfitted, deterministic features shared by all origins within one callback."""

    def __init__(self, frame):
        self.dates = pd.DatetimeIndex(frame["report_date"])
        self.mature = self.dates >= MATURE
        self.dow = dow = frame["dow"].to_numpy(int)
        self.dom = dom = frame["dom"].to_numpy(int)
        self.end = end = frame["dom_from_end"].to_numpy(int)
        self.month_id = 12 * self.dates.year.to_numpy() + self.dates.month.to_numpy() - 1
        self.quarter_end = frame["is_quarter_end_month"].to_numpy(bool)

        def flag(name):
            return frame[name].to_numpy(bool)

        holiday, makeup = flag("is_statutory_holiday"), flag("is_makeup_workday")
        weekend, sun = flag("is_weekend"), flag("is_makeup_sun")
        pre, post = flag("is_pre_holiday_workday_1"), flag("is_post_holiday_workday_1")
        # On an exceptional date borrow an ordinary day with the same work/off role.
        # A first returning worker has Monday as an analogue. Keep the actual DOW too.
        self.role_dow = np.where(holiday & ~weekend, 6, dow)
        self.role_dow[makeup] = np.where(post[makeup], 0, 4)
        long1, long2 = flag("is_pre_long_holiday_1"), flag("is_pre_long_holiday_2")
        self.long = frame["holiday_len"].to_numpy() >= 7
        self.prev_off = frame["prev_offday_streak_len"].to_numpy()
        self.shift_pre = flag("payday_shift_pre")
        self.shift_post = flag("payday_shift_post")
        self.first_work = frame["workday_idx_in_month"].to_numpy() == 1
        self.last_work = frame["workday_idx_from_month_end"].to_numpy() == 0
        event_masks = {
            _Event.HOLIDAY_WEEKDAY: holiday & ~weekend, _Event.HOLIDAY_WEEKEND: holiday & weekend,
            _Event.MAKEUP_POST_SUN: sun & post, _Event.MAKEUP_PRE_SUN: sun & ~post,
            _Event.MAKEUP_SAT: flag("is_makeup_sat"), _Event.RETURN_TUE: post & (dow == 1),
            _Event.PRE_LONG_1: long1, _Event.PRE_LONG_2: long2,
            _Event.PRE_SHORT_1: pre & ~long1, _Event.OTHER_RETURN: post & ~makeup,
        }
        # Exclusive codes for EB avoid applying two full corrections to a makeup day.
        self.event = np.select(list(event_masks.values()), list(event_masks), default=_Event.NORMAL)
        self.normal = self.event == _Event.NORMAL
        phase = 2 * np.pi * (dom - 1) / frame["days_in_month"].to_numpy()
        fourier = [wave(k * phase) / np.sqrt(k) for k in range(1, 5)
                   for wave in (np.sin, np.cos)]
        early = ~self.mature
        first_after_break = flag("is_workday") & (frame["workday_streak_pos"].to_numpy() == 1)
        self.x = np.column_stack([
            0.8 * np.eye(7)[dow], np.eye(7)[self.role_dow], flag("is_workday"), first_after_break,
            *fourier, *(dom == d for d in (1, 2, 10, 15, 16)),
            (dom == 5) | (dom == 6), end <= 3, end == 0, dom >= 24,
            self.shift_pre, self.shift_post, self.first_work, self.last_work,
            holiday & ~weekend, holiday & weekend, flag("is_holiday_first_day"),
            self.long, 1.8 * (sun & post), 1.8 * (sun & ~post),
            1.5 * flag("is_makeup_sat"), post & ~makeup, post & (dow == 1),
            pre, 1.5 * long1, long2, self.prev_off >= 3, np.maximum(self.prev_off - 2, 0) / 3.,
            early, early & weekend,
        ])


def _local_level(log_y, cal, centered):
    """Reset at the break. The regression denominator at t uses only days before t."""
    levels = np.full_like(log_y, np.nan)
    mature = cal.mature[:len(log_y)]
    for group in (~mature, mature):
        if not group.any():
            continue
        values = log_y[group].copy()
        values[~cal.normal[:len(log_y)][group]] = np.nan
        values = pd.DataFrame(values)
        if not centered:
            values = values.shift(1)
        levels[group] = values.rolling(21, min_periods=3, center=centered).median().to_numpy()
    return levels


def _robust_mean(rows, weights):
    """A bounded-influence mean of log ratios, computed separately for each flow."""
    center = np.median(rows, axis=0)
    return np.average(center + np.clip(rows - center, -0.25, 0.25), weights=weights, axis=0)


def _group_factors(code, residual, weights, size, prior):
    """Posterior factor (n * observed factor + prior * 1) / (n + prior)."""
    factors = np.ones((size, 2))
    for key in range(size):
        keep = (code == key) & (weights > 0)
        if keep.any():
            mass = weights[keep].sum()
            observed = np.exp(_robust_mean(residual[keep], weights[keep]))
            factors[key] = (mass * observed + prior) / (mass + prior)
    return np.log(factors)


def _eb_shape(cal, log_y, stop, profile):
    n = len(log_y)
    train = slice(0, n)
    mature, normal = cal.mature[train], cal.normal[train]
    age = (cal.dates[n - 1] - cal.dates[train]).days.to_numpy()
    ratio = log_y - _local_level(log_y, cal, centered=True)
    valid = np.isfinite(ratio).all(axis=1)
    decay = np.exp2(-age / 180)
    dow_window = mature if mature.sum() >= 45 else (age < 60)
    dow_w = normal * valid * dow_window * decay
    dow = _group_factors(cal.dow[train], ratio, dow_w, 7, 0.35)
    shape = 0.5 * (dow[cal.dow[:stop]] + dow[cal.role_dow[:stop]])
    old_weights = normal * valid * ~mature
    if old_weights.any():
        old_dow = _group_factors(cal.dow[train], ratio, old_weights, 7, 0.35)
        old_days = np.flatnonzero(~mature)
        shape[old_days] = 0.5 * (old_dow[cal.dow[old_days]] + old_dow[cal.role_dow[old_days]])
    residual = ratio - shape[train]
    # Remove any historical regime offset before pooling dimensionless residuals.
    for group in (~mature, mature):
        reference = normal & valid & group
        if reference.any():
            residual[group] -= np.median(residual[reference], axis=0)

    month_w = normal * valid * decay * np.where(mature, 1., 0.28)
    # A smooth cyclic prior and a separate month-end effect precede exact DOM updates.
    phase = 2 * np.pi * (cal.dom[:stop] - 1) / 31
    basis = np.column_stack([wave(k * phase) for k in (1, 2) for wave in (np.sin, np.cos)])
    use = month_w > 0
    design = basis[train][use]
    weighted = design.T * month_w[use]
    coef = np.linalg.solve(weighted @ design + 10 * np.eye(4),
                           weighted @ np.clip(residual[use], -0.4, 0.4))
    smooth = basis @ coef
    end_code = np.minimum(cal.end[:stop], 4)
    end = _group_factors(end_code[train], residual - smooth[train], month_w, 5, 6.)
    end -= end[-1].copy()
    smooth += end[end_code]
    exact = _group_factors(cal.dom[train], residual - smooth[train], month_w, 32,
                           (4., 9.)[profile])
    month = smooth + exact[cal.dom[:stop]]
    for mask in (cal.first_work, cal.last_work, cal.shift_pre, cal.shift_post):
        shift = _group_factors(mask[train].astype(int), residual - month[train], month_w, 2, 8.)
        month += mask[:stop, None] * (shift[1] - shift[0])
    shape += month

    event = cal.event[:stop]
    event_w = valid * np.where(mature, 1., 0.8) * np.exp2(-age / 600)
    special = residual - month[train]
    # Estimate the additional long-closure effect jointly for weekday and weekend.
    is_holiday = np.isin(event, (_Event.HOLIDAY_WEEKDAY, _Event.HOLIDAY_WEEKEND))
    holiday_w = event_w * is_holiday[train]
    common = _group_factors(event[train], special, holiday_w, len(_Event), 1.)
    length = _group_factors(cal.long[train].astype(int), special - common[event[train]],
                            holiday_w, 2, 3.)
    length_effect = is_holiday[:, None] * length[cal.long[:stop].astype(int)]
    correction = _group_factors(event[train], special - length_effect[train],
                                event_w, len(_Event), 0.85)
    correction[_Event.NORMAL] = 0.
    return shape + length_effect + correction[event]


def _workday_prior(cal, n, stop, weights):
    """Partially pool rare returning/makeup dates toward an ordinary business day.

    The design is shrunk before fitting and transformed identically at prediction.
    Four workdays of prior support prevent a single unusual holiday/DOM combination
    from determining a full-strength regression contrast.
    """
    design = cal.x[:stop].copy()
    event = cal.event[:stop]
    for regime in (False, True):
        normal = cal.normal[:n] & (cal.dow[:n] < 5) & (cal.mature[:n] == regime)
        if not normal.any():
            continue
        reference = np.average(design[:n][normal], axis=0, weights=weights[normal])
        for code in (_Event.MAKEUP_POST_SUN, _Event.MAKEUP_PRE_SUN, _Event.MAKEUP_SAT,
                     _Event.RETURN_TUE, _Event.OTHER_RETURN):
            support = weights[event[:n] == code].sum()
            use = (event == code) & (cal.mature[:stop] == regime)
            design[use] = reference + (design[use] - reference) * support / (support + 4.)
    return design


def _joint_shape(cal, log_y, stop, kind, profile):
    n = len(log_y)
    ratio = log_y - _local_level(log_y, cal, centered=False)
    age = (cal.dates[n - 1] - cal.dates[:n]).days.to_numpy()
    eligible = (cal.dates[:n] >= RATIO_START) & np.isfinite(ratio).all(axis=1)
    mature, normal = cal.mature[:n], cal.normal[:n]
    weights = np.where(mature, 1., np.where(normal, 0.28, 0.85))
    weights *= np.exp2(-age / np.where(normal, 180., 600.))
    design = _workday_prior(cal, n, stop, weights)
    quantiles = ((0.47, 0.45), (0.50, 0.50))[profile] if kind == "quantile" else (0.45, 0.45)
    columns = []
    for side, q in enumerate(quantiles):
        if kind == "quantile":
            model = QuantileRegressor(quantile=q, alpha=0.005, solver="highs")
        else:
            alpha = (8., 24.)[profile] if kind == "huber" else 14.
            model = HuberRegressor(epsilon=1.35, alpha=alpha, max_iter=400, tol=2e-5)
        model.fit(design[:n][eligible], ratio[eligible, side], sample_weight=weights[eligible])
        columns.append(model.predict(design))
    return np.column_stack(columns), quantiles


def _anchor(adjusted, cal, yields, quantiles, recent):
    """Shrink recent deseasonalized levels toward the mature median at cutoff yield."""
    n = len(adjusted)
    normal = cal.normal[:n] & cal.mature[:n]
    # Mild positive yield elasticity for purchases. Use the last available yield only.
    adjusted = adjusted + (np.log(yields[n - 1]) - np.log(yields[:n]))[:, None] * [0.65, 0.]
    weights = (0.55, 0.25, 0.15, 0.05) if recent else (0.25, 0.25, 0.25, 0.25)
    anchor = np.zeros(2)
    for window, weight in zip((21, 28, 49, n), weights):
        data = adjusted[-window:][normal[-window:]]
        for side, q in enumerate(quantiles):
            anchor[side] += weight * np.quantile(data[:, side], 0.5 if window == n else q)
    return anchor


def _quarter_redemption(cal, adjusted):
    """Estimate a quarter-end liquidity premium from within-regime log contrasts."""
    n = len(adjusted)
    premium, support = 0., 0.5  # half a neutral quarter
    for regime in (False, True):
        keep = cal.normal[:n] & (cal.mature[:n] == regime)
        month_id = cal.month_id[:n][keep]
        values = adjusted[keep, 1].copy()
        if not regime:
            # Redemption/purchase is dimensionless even during customer-base growth.
            values -= adjusted[keep, 0]
        months = {}
        for month in np.unique(month_id):
            group = values[month_id == month]
            if len(group) >= 8:
                months[month] = (np.median(group), min(1., len(group) / 20))
        for month, (quarter, mass) in months.items():
            if month % 3 != 2:
                continue
            neighbors = [months[j] for j in (month - 1, month + 1) if j in months]
            # Interpolate across BOTH neighbors to remove pre-break log growth.
            if not neighbors or (not regime and len(neighbors) < 2):
                continue
            weight = mass * min(weight for _, weight in neighbors) * (1. if regime else 0.5)
            contrast = quarter - np.mean([value for value, _ in neighbors])
            premium += weight * np.clip(contrast, -0.35, 0.35)
            support += weight
    return premium / support


def _forecast(cal, train, yields, n, stop, kind, profile):
    history = train.iloc[:n]
    raw = history[RAW].to_numpy(float)
    target = raw
    if kind == "capped":
        redeem = ("redeem_cap_200k", "redeem_cap_500k")[profile]
        target = history[["purchase_cap_200k", redeem]].to_numpy(float)
    elif kind == "turnover":
        target = raw / history["yBalance"].to_numpy()[:, None]
    log_y = np.log(target)
    if kind == "eb":
        shape = _eb_shape(cal, log_y, stop, profile)
        quantiles = (0.45, 0.45)
    else:
        shape, quantiles = _joint_shape(cal, log_y, stop, kind, profile)
    premium = _quarter_redemption(cal, log_y - shape[:n])
    shape[:, 1] += premium * cal.quarter_end[:stop]
    adjusted = log_y - shape[:n]
    level = _anchor(adjusted, cal, yields, quantiles,
                    recent=(kind == "turnover" and profile == 1))
    forecast = np.exp(shape[n:] + level)
    # A purchase shock relaxes over a week and has a bounded long-horizon effect.
    normal = cal.mature[:n] & cal.normal[:n]
    recent = adjusted[-14:, 0][normal[-14:]]
    previous = adjusted[-28:-14, 0][normal[-28:-14]]
    if min(len(recent), len(previous)) >= 7:
        change = np.clip(0.35 * (np.median(recent) - np.median(previous)), -0.06, 0.06)
        horizon = (cal.dates[n:stop] - cal.dates[n - 1]).days.to_numpy()
        forecast[:, 0] *= np.exp(change * (1. - np.exp(-horizon / 7.)))
    if kind == "capped":
        # Normal mature days only. Pool each weekday/weekend median with 7 prior days.
        keep = cal.normal[:n] & cal.mature[:n] & (np.arange(n) >= n - 70)
        ratio = raw / target
        pooled = np.median(ratio[keep], axis=0)
        for weekend in (True, False):
            group = keep & ((cal.dow[:n] >= 5) == weekend)
            count = group.sum()
            scale = pooled
            if count:
                scale = (count * np.median(ratio[group], axis=0) + 7 * pooled) / (count + 7)
            forecast[(cal.dow[n:stop] >= 5) == weekend] *= scale
    elif kind == "turnover":
        balance = float(history["tBalance"].iloc[-1])
        for flows in forecast:
            flows[1] = min(flows[1], 1.)
            flows *= balance
            balance += flows[0] - flows[1]
    return forecast


def _inputs(train_df, future_df, cutoff_date):
    cutoff = pd.Timestamp(cutoff_date)
    train = train_df.loc[train_df["report_date"] <= cutoff].sort_values("report_date")
    future = future_df.sort_values("report_date")
    if train.empty or train["report_date"].iloc[-1] != cutoff or (future["report_date"] <= cutoff).any():
        raise ValueError("Need history through the cutoff and strictly subsequent forecast dates")
    calendar = _Calendar(pd.concat([train[list(CALENDAR_COLUMNS)], future[list(CALENDAR_COLUMNS)]],
                                   ignore_index=True))
    # Smooth the observed seven-day yield. Every entry is invariant to later observations.
    yields = train["mfd_7daily_yield"].rolling(7, min_periods=1).median().to_numpy()
    return train, future, calendar, yields


def _predict(train_df, future_df, cutoff_date, kind, compare_quantiles=False):
    train, future, cal, yields = _inputs(train_df, future_df, cutoff_date)
    n = len(train)
    # Up to three completed, disjoint 28-day validations at fixed calendar origins.
    # Both shape and level are re-estimated from scratch at each inner cutoff.
    latest = cal.dates[n - 1] - pd.Timedelta(days=28)
    origins = pd.date_range(FIRST_INNER_ORIGIN, latest, freq="28D")[-3:]
    scores = []
    for origin in origins:
        past = cal.dates.searchsorted(origin, side="right")
        stop = past + 28
        truth = train.iloc[past:stop][RAW].to_numpy()
        pair = []
        for profile in (0, 1):
            pred = _forecast(cal, train, yields, past, stop, kind, profile)
            error = np.abs(pred / truth - 1.)
            pair.append(float(30 * score_lin(error).mean(axis=0) @ WEIGHTS))
        scores.append(pair)
    # A weak prior on the default profile discourages switches on one noisy month.
    profile = int(bool(scores) and np.sum(np.diff(scores, axis=1)) > 3.)
    values = _forecast(cal, train, yields, n, len(cal.dates), kind, profile)
    out = pd.DataFrame(values, columns=["pred_purchase", "pred_redeem"])
    out.insert(0, "report_date", future["report_date"].to_numpy())
    out.attrs["tuning"] = {
        "profiles": PROFILES[kind], "selected": PROFILES[kind][profile],
        "inner_cutoffs": origins.strftime("%Y-%m-%d").tolist(), "inner_linear_scores": scores,
    }
    if compare_quantiles:
        alternative = _forecast(cal, train, yields, n, len(cal.dates), kind, 1 - profile)
        out.attrs["fixed_quantiles"] = {
            PROFILES[kind][profile]: values.tolist(),
            PROFILES[kind][1 - profile]: alternative.tolist(),
        }
    return out


def a1_eb_periodic_robust(train_df, future_df, cutoff_date):
    return _predict(train_df, future_df, cutoff_date, "eb")


def a2_joint_huber_glm(train_df, future_df, cutoff_date):
    return _predict(train_df, future_df, cutoff_date, "huber")


def a3_joint_l1_quantile(train_df, future_df, cutoff_date):
    return _predict(train_df, future_df, cutoff_date, "quantile")


def compare_fixed_quantiles(train_df, future_df, cutoff_date):
    """Return A3 with both fixed-q controls for paired scoring outside the model."""
    return _predict(train_df, future_df, cutoff_date, "quantile", compare_quantiles=True)


def a4_whale_capped_glm(train_df, future_df, cutoff_date):
    return _predict(train_df, future_df, cutoff_date, "capped")


def a5_turnover_anchor_glm(train_df, future_df, cutoff_date):
    return _predict(train_df, future_df, cutoff_date, "turnover")


MODELS = {model.__name__: model for model in (
    a1_eb_periodic_robust, a2_joint_huber_glm, a3_joint_l1_quantile,
    a4_whale_capped_glm, a5_turnover_anchor_glm,
)}
