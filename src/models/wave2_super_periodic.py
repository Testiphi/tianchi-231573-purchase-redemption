"""Cutoff-local structural forecasts for Tianchi 231573. All flows are in fen."""

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor, QuantileRegressor

from src.calendar_cn import CALENDAR_COLUMNS
from src.cv import PREDICTIONS
from src.data import TARGETS
from src.models import family_a_periodic as periodic
from src.models import family_c_stat_ts as statistical


@dataclass(frozen=True)
class Specification:
    engine: str = "eb"
    redeem_cap: str = "redeem_cap_200k"
    raw_weight: float = 0.0
    quarter: str = "workday"
    interaction: bool = False
    sharpen_holidays: bool = True
    user_yield: bool = False
    shibor: bool = False
    user_anchor: bool = False
    bias_control: bool = False


WHALE = Specification()
HOLIDAY = Specification(raw_weight=0.5, quarter="profile", interaction=True)
USER = Specification(redeem_cap="redeem_cap_500k", raw_weight=0.5, quarter="profile",
                     interaction=True, user_anchor=True, user_yield=True, shibor=True, bias_control=True)
GLM = Specification(engine="glm", quarter="profile")


def _event_columns(frame):
    base = statistical._events(frame)
    holiday = frame["is_statutory_holiday"].to_numpy()
    weekend = frame["is_weekend"].to_numpy()
    length = frame["holiday_len"].to_numpy()
    index = frame["holiday_day_idx"].to_numpy()
    # Partial pooling by closure phase permits generalization from seven to three days.
    # A one-day closure has no within-closure slope.
    phase = np.where(holiday & (length > 1), 2 * (index - 1) / np.maximum(1, length - 1) - 1, 0)
    phase_terms = np.column_stack([phase * ~weekend, phase * weekend])
    return np.column_stack([base, phase_terms])


def _holiday_calendar(frame, cal, logs, shape):
    """Replace exceptional EB dates with a C2-style cross-regime holiday estimate."""
    n = len(logs)
    event = _event_columns(frame)
    ordinary = ~event[:n].any(axis=1)
    age = np.arange(n - 1, -1, -1)
    weights = np.exp2(-age / 140)
    design = statistical._calendar_design(frame, "sarimax").astype(float)
    month_w = weights * np.where(cal.mature[:n], 1., 0.30)
    design -= np.average(design[:n], axis=0, weights=month_w)
    # Two extra prior days on the first return shrink the isolated rebound.
    penalties = [1.2, 1.2, 3., 1.5, 2., 3., 4., 3., 4., 4.]
    returns = frame["is_post_holiday_workday_1"] & ~frame["is_makeup_workday"]
    special = (frame["is_statutory_holiday"] | returns).to_numpy()
    for side in range(2):
        level, dow = statistical._local_reference(logs[:, side], cal.dow[:n], ordinary)
        detrended = logs[:, side] - level
        beta = statistical._ridge(event[:n], detrended - dow[cal.dow[:n]], weights, penalties)
        calendar_beta = statistical._ridge(design[:n], detrended - event[:n] @ beta, month_w,
                                            np.full(design.shape[1], 3.))
        projection = event @ beta + design @ calendar_beta
        # Align independent calendar parameterizations on the same ordinary dates.
        for mature in (False, True):
            ref = ordinary & (cal.mature[:n] == mature)
            if ref.any():
                center = np.median(shape[:n, side][ref] - projection[:n][ref])
                mask = special & (cal.mature == mature)
                shape[mask, side] = projection[mask] + center
    return shape


def _dow_month_interaction(frame, cal, logs, shape):
    """Learn DOW-specific payday, shifted-payday and month-edge deviations."""
    n = len(logs)
    phase = np.select([frame["is_month_end"], frame["is_payday_exact"],
                       frame["is_payday_shifted"]], [1, 2, 3], default=0)
    adjusted = logs - shape[:n]
    residual = adjusted - periodic._local_level(adjusted, cal, centered=True)
    valid = np.isfinite(residual).all(axis=1) & cal.normal[:n]
    weights = valid * np.exp2(-np.arange(n - 1, -1, -1) / 180) * np.where(cal.mature[:n], 1., .28)
    code = 4 * cal.dow + phase
    factors = periodic._group_factors(code[:n], residual, weights, 28, 8.)
    factors = factors.reshape(7, 4, 2)
    # Remove the additive DOW and phase components already fitted by the EB engine.
    factors -= factors[:, [0]].copy()
    support = np.bincount(code[:n], weights=weights, minlength=28).reshape(7, 4)
    factors -= (factors * (support + 1)[:, :, None]).sum(axis=0) / (support + 1).sum(axis=0)[:, None]
    return shape + cal.normal[:, None] * factors[cal.dow, phase]


def _hybrid_glm(frame, cal, logs):
    n = len(logs)
    age = np.arange(n - 1, -1, -1)
    weights = np.where(cal.mature[:n], 1., np.where(cal.normal[:n], .28, .85))
    weights *= np.exp2(-age / np.where(cal.normal[:n], 180., 600.))
    ratio = logs - periodic._local_level(logs, cal, centered=False)
    use = (cal.dates[:n] >= periodic.RATIO_START) & np.isfinite(ratio).all(axis=1)
    design = periodic._workday_prior(cal, n, len(frame), weights)
    holiday = _event_columns(frame)
    # Long-closure and makeup/pre contrasts already occur in the pooled design.
    # Distinguish short vs long weekday closures and second returning workdays as well.
    design = np.column_stack([design, holiday[:, -2:], holiday[:, 0] * cal.long,
                              frame["is_post_holiday_workday_2"],
                              frame["is_makeup_workday"] & frame["is_pre_holiday_workday_1"],
                              .65 * np.eye(31)[cal.dom - 1],
                              np.eye(7)[cal.dow] * (~cal.mature)[:, None]])
    result = []
    for side in range(2):
        huber = HuberRegressor(epsilon=1.35, alpha=14., max_iter=600, tol=2e-5)
        lad = QuantileRegressor(quantile=.5, alpha=.005, solver="highs")
        for model in (huber, lad):
            model.fit(design[:n][use], ratio[use, side], sample_weight=weights[use])
        # Huber supplies the regularized dense estimate; median/L1 limits tail influence.
        result.append((2 * huber.predict(design) + lad.predict(design)) / 3.)
    shape = np.column_stack(result)
    prior = _holiday_calendar(frame, cal, logs, shape.copy())
    # One holiday week's prior support bridges rare events until the mature design
    # has directly observed the same holiday weekday/weekend or return category.
    for mask in (holiday[:, 0] > 0, holiday[:, 1] > 0,
                 (frame["is_post_holiday_workday_1"] & ~frame["is_makeup_workday"]).to_numpy()):
        weight = 7 / (7 + (mask[:n] & cal.mature[:n]).sum())
        shape[mask] += weight * (prior[mask] - shape[mask])
    return shape


def _quarter_profile(frame, cal, adjusted, mode):
    """Contrast completed quarter months with completed same-regime neighbors only."""
    n = len(adjusted)
    month = cal.month_id[:n]
    cutoff = cal.dates[n - 1]
    complete = (month < month[-1]) | cutoff.is_month_end
    work = frame["is_workday"].to_numpy()
    early = cal.dom < 10
    masks = {"work": work, "work_dom_1_9": work & early, "work_dom_10_end": work & ~early,
             "off": ~work}
    rows = []
    totals = {key: np.zeros(2) for key in masks}
    for mature in (False, True):
        eligible = cal.normal[:n] & (cal.mature[:n] == mature) & complete
        # Ratios compensate for rapid joint growth before the mature regime.
        value = adjusted[:, 1] if mature else adjusted[:, 1] - adjusted[:, 0]
        for segment, mask in masks.items():
            keep = eligible & mask[:n]
            monthly = {}
            for m in np.unique(month[keep]):
                part = value[keep & (month == m)]
                if len(part) >= 3:
                    monthly[m] = (np.median(part), len(part))
            for m, (observed, count) in monthly.items():
                if m % 3 != 2:
                    continue
                neighbors = [j for j in (m - 1, m + 1) if j in monthly]
                if not neighbors or (not mature and len(neighbors) < 2):
                    continue
                contrast = float(observed - np.mean([monthly[j][0] for j in neighbors]))
                mass = (1. if mature else .5) * min(1., min(count, *(monthly[j][1] for j in neighbors)) / 6)
                totals[segment] += [mass * np.clip(contrast, -.35, .35), mass]
                rows.append(dict(month=f"{m // 12}-{m % 12 + 1:02d}", segment=segment,
                                 n=count, neighbors=[f"{j // 12}-{j % 12 + 1:02d}" for j in neighbors],
                                 log_contrast=contrast, weight=float(mass)))
    pooled = totals["work"][0] / (.5 + totals["work"][1])
    early_beta = late_beta = pooled
    if mode == "profile":
        # Each bin borrows the equivalent of two quarter months from workdays as a whole.
        early_beta, late_beta = [(v + 2 * pooled) / (mass + 2) for v, mass in
                                 (totals["work_dom_1_9"], totals["work_dom_10_end"])]
    elif mode == "late":
        early_beta = 0.
    gate = cal.quarter_end if mode == "uniform" else work & cal.quarter_end
    return gate * np.where(early, early_beta, late_beta), {
        "work_log_effect": float(pooled), "early_log_effect": float(early_beta),
        "late_log_effect": float(late_beta), "months": rows,
    }


def _reconstruction(raw, capped, frame, cal):
    """Partially pool median raw/capped ratios from mature ordinary days by day role."""
    n = len(raw)
    work = frame["is_workday"].to_numpy()
    keep = cal.normal[:n] & cal.mature[:n] & (np.arange(n) >= n - 70)
    ratio = raw - capped
    pooled = np.median(ratio[keep], axis=0)
    scale = np.empty((len(frame), 2))
    for role in (False, True):
        group = keep & (work[:n] == role)
        count = group.sum()
        local = np.median(ratio[group], axis=0) if count else pooled
        scale[work == role] = (count * local + 7 * pooled) / (count + 7)
    return scale


def _elasticity(x, y, prior, upper):
    """Monthly changes of weekly medians; four overlapping pairs count as one."""
    if len(x) < 5:
        return prior
    dx = x[4:] - x[:-4]
    dy = np.clip(y[4:] - y[:-4], -.35, .35)
    paired = np.isfinite(dx) & np.isfinite(dy)
    dx, dy = dx[paired], dy[paired]
    strength = .10 ** 2
    return float(np.clip((dx @ dy / 4 + strength * prior) / (dx @ dx / 4 + strength), 0., upper))


def _level_forecast(train, cal, adjusted, horizon, spec):
    n = len(train)
    offsets = np.zeros_like(adjusted)
    ahead = np.zeros((len(horizon), 2))
    diagnostics = {}
    # Small historical windows remove daily variations without using the forecast period.
    yield_history = np.log(train["mfd_7daily_yield"]).rolling(7, min_periods=1).median().to_numpy()
    offsets[:, 0] = .65 * (yield_history - yield_history[-1])
    normal = cal.mature[:n] & cal.normal[:n]
    if not (spec.user_yield or spec.shibor):
        return _anchor(adjusted - offsets, normal, horizon, spec.user_anchor), diagnostics
    user_rate = np.log(train[["active_users", "Interest_1_M"]]).rolling(7, min_periods=1).median()
    cov = np.column_stack([user_rate["active_users"], yield_history, user_rate["Interest_1_M"]])
    joint = np.column_stack([cov[normal], adjusted[normal]])
    # Disjoint weeks with at least four ordinary observations, anchored at the origin.
    week_index = (n - 1 - np.flatnonzero(normal)) // 7
    weekly = np.full((week_index.max() + 1, 5), np.nan)
    for w in np.unique(week_index):
        if np.sum(week_index == w) >= 4:
            weekly[-1 - w] = np.median(joint[week_index == w], axis=0)
    last = cov[-1]
    change = np.median(cov[-14:], axis=0) - np.median(cov[-28:-14], axis=0)
    damp = (1 - np.exp(-horizon / 14))[:, None]
    # Short-lived interbank spikes revert toward their trailing monthly median.
    forward = last + damp * np.r_[np.clip(change[:2], -.07, .07),
                                  np.median(cov[-28:, 2]) - last[2]]
    if spec.user_yield:
        # Stable participation and ticket sizes make flows proportional to users.
        # Pool this exposure model with the local anchor using the yield history below.
        gamma = 1.
        beta = _elasticity(weekly[:, 1], weekly[:, 3] - gamma * weekly[:, 0], .65, 1.5)
        past_exposure = gamma * (cov[:, 0] - last[0]) + beta * (cov[:, 1] - last[1])
        projected = gamma * (forward[:, 0] - last[0]) + beta * (forward[:, 1] - last[1])
        structural = np.median((adjusted[:, 0] - past_exposure)[normal]) + projected
        # Atypical yield movement makes constant flow per user less reliable.
        # Compare the latest change against two-week changes known at the origin.
        moves = np.abs(weekly[2:, 1] - weekly[:-2, 1])
        moves = moves[np.isfinite(moves)]
        weight = 0.
        if len(moves):
            typical = max(np.median(moves), np.finfo(float).eps)
            stability = 1 / (1 + (change[1] / typical) ** 2)
            weight = stability * len(moves) / (len(moves) + 4)
        diagnostics.update(active_elasticity=gamma, yield_elasticity=beta, exposure_weight=float(weight))
    if spec.shibor:
        beta = _elasticity(weekly[:, 2], weekly[:, 4], .10, .25)
        offsets[:, 1] = beta * (cov[:, 2] - last[2])
        ahead[:, 1] = beta * (forward[:, 2] - last[2])
        diagnostics["shibor_elasticity"] = beta
    level = _anchor(adjusted - offsets, normal, horizon, spec.user_anchor) + ahead
    if spec.user_yield:
        level[:, 0] += weight * (structural - level[:, 0])
    return level, diagnostics


def _anchor(adjusted, normal, horizon, user_anchor):
    # Near horizons borrow more from the last three weeks. Transfer that weight
    # to the mature history as the horizon increases.
    near = .20 + .25 * np.exp(-horizon / 14)
    result = np.zeros((len(horizon), 2))
    for window, mass in ((21, near), (28, .25), (49, .25), (len(adjusted), .50 - near)):
        recent = adjusted[-window:][normal[-window:]]
        q = .5 if window == len(adjusted) else .45
        level = [np.quantile(recent[:, 0], .50 if user_anchor else q), np.quantile(recent[:, 1], q)]
        result += np.asarray(mass).reshape(-1, 1) * level
    return result


def _component(frame, cal, train, logs, raw, horizon, spec):
    n = len(train)
    if spec.engine == "glm":
        shape = _hybrid_glm(frame, cal, logs)
    else:
        shape = periodic._eb_shape(cal, logs, len(frame), profile=0)
        if spec.sharpen_holidays:
            shape = _holiday_calendar(frame, cal, logs, shape)
        if spec.interaction:
            shape = _dow_month_interaction(frame, cal, logs, shape)
    premium, quarter = _quarter_profile(frame, cal, logs - shape[:n], spec.quarter)
    shape[:, 1] += premium
    adjusted = logs - shape[:n]
    level, macro = _level_forecast(train, cal, adjusted, horizon, spec)
    scale = _reconstruction(raw, logs, frame, cal)
    return shape[n:] + level + scale[n:], {"quarter": quarter, "macro": macro}


def _log_forecast(train, future, spec):
    cutoff = train["report_date"].iloc[-1]
    frame = pd.concat([train[list(CALENDAR_COLUMNS)], future], ignore_index=True)
    cal = periodic._Calendar(frame)
    horizon = (pd.DatetimeIndex(future["report_date"]) - cutoff).days.to_numpy()
    raw = np.log(train[list(TARGETS)].to_numpy(float))
    capped = np.log(train[["purchase_cap_200k", spec.redeem_cap]].to_numpy(float))
    result = np.zeros((len(future), 2))
    diagnostics = {}
    for label, logs, weight in (("capped", capped, 1 - spec.raw_weight), ("raw", raw, spec.raw_weight)):
        if weight:
            component, diagnostics[label] = _component(frame, cal, train, logs, raw, horizon, spec)
            result += weight * component
    return result, diagnostics


def _purchase_bias(train, spec, horizon):
    """Prior forecast errors, from fully observed fortnights at disjoint inner origins."""
    cutoff = train["report_date"].iloc[-1]
    origins = pd.date_range(periodic.FIRST_INNER_ORIGIN, cutoff - pd.Timedelta(days=14), freq="28D")[-3:]
    evidence = []
    numerator, mass = np.zeros(2), np.zeros(2)
    for origin in origins:
        n = train["report_date"].searchsorted(origin, side="right")
        blocks = min(2, (len(train) - n) // 14)
        history = train.iloc[n:n + 14 * blocks]
        pred, _ = _log_forecast(train.iloc[:n], history[list(CALENDAR_COLUMNS)], spec)
        err = np.log(history[TARGETS[0]].to_numpy()) - pred[:, 0]
        normal = history["eval_slice"].isin(["normal_workday", "normal_weekend"]).to_numpy()
        for k in range(blocks):
            group = slice(14 * k, 14 * (k + 1))
            use = err[group][normal[group]]
            if len(use) < 7:
                continue
            last = history["report_date"].iloc[group.stop - 1]
            weight = np.exp2(-(cutoff - last).days / 28)
            bias = np.clip(np.median(use), -.25, .25)
            numerator[k] += weight * bias
            mass[k] += weight
            evidence.append(dict(origin=str(origin.date()), observed_through=str(last.date()),
                                 fortnight=k + 1, n=len(use), log_error=float(bias), weight=float(weight)))
    pooled = numerator.sum() / (mass.sum() + 2)
    corrections = (numerator + 2 * pooled) / (mass + 2)
    return corrections[(horizon > 14).astype(int)], {"log_offsets": corrections.tolist(), "blocks": evidence}


def forecast(train_df, future_df, cutoff_date, spec):
    cutoff = pd.Timestamp(cutoff_date)
    train = train_df.loc[train_df["report_date"] <= cutoff].sort_values("report_date", ignore_index=True)
    future = future_df.loc[:, list(CALENDAR_COLUMNS)].sort_values("report_date", ignore_index=True)
    expected = pd.date_range(cutoff + pd.Timedelta(days=1), periods=len(future))
    if (train.empty or future.empty or train["report_date"].iloc[-1] != cutoff
            or not pd.DatetimeIndex(train["report_date"]).equals(pd.date_range(train["report_date"].iloc[0], cutoff))
            or not expected.equals(pd.DatetimeIndex(future["report_date"]))):
        raise ValueError("Expected daily training through the cutoff and the full subsequent calendar horizon")
    result, diagnostics = _log_forecast(train, future, spec)
    if spec.bias_control:
        offset, diagnostics["purchase_bias"] = _purchase_bias(train, spec, np.arange(1, len(future) + 1))
        result[:, 0] += offset
    values = np.exp(result)
    if not (np.isfinite(values) & (values > 0)).all():
        raise FloatingPointError(f"Invalid forecast for {cutoff.date()}")
    out = pd.DataFrame(values, columns=PREDICTIONS)
    out.insert(0, "report_date", future["report_date"])
    out.attrs["diagnostics"] = diagnostics
    return out


def w2_a1_whale_eb_periodic(train_df, future_df, cutoff_date):
    return forecast(train_df, future_df, cutoff_date, WHALE)


def w2_a2_holiday_qend_eb(train_df, future_df, cutoff_date):
    return forecast(train_df, future_df, cutoff_date, HOLIDAY)


def w2_a3_user_yield_eb(train_df, future_df, cutoff_date):
    return forecast(train_df, future_df, cutoff_date, USER)


def w2_a4_whale_huber_qend_glm(train_df, future_df, cutoff_date):
    return forecast(train_df, future_df, cutoff_date, GLM)


MODELS = {fn.__name__: fn for fn in (w2_a1_whale_eb_periodic, w2_a2_holiday_qend_eb,
                                     w2_a3_user_yield_eb, w2_a4_whale_huber_qend_glm)}
SPECS = dict(zip(MODELS, [WHALE, HOLIDAY, USER, GLM], strict=True))

# Paired controls are scored for interpretation only. They never select a forecast.
CONTROLS = {
    "a1_raw_only": replace(WHALE, raw_weight=1.),
    "a1_redeem_cap_500k": replace(WHALE, redeem_cap="redeem_cap_500k"),
    "a1_original_holiday_shape": replace(WHALE, sharpen_holidays=False),
    "a1_uniform_quarter": replace(WHALE, quarter="uniform"),
    "a2_cap_only": replace(HOLIDAY, raw_weight=0.),
    "a2_workday_only": replace(HOLIDAY, quarter="workday"),
    "a2_workday_dom_ge_10_only": replace(HOLIDAY, quarter="late"),
    "a2_no_dow_dom": replace(HOLIDAY, interaction=False),
    "a3_no_user_yield_or_shibor": replace(USER, user_yield=False, shibor=False),
    "a3_no_shibor": replace(USER, shibor=False),
    "a3_no_prequential_bias": replace(USER, bias_control=False),
}
