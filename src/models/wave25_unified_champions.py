"""Fixed-origin Wave 2.5 forecasts. Monetary values and ledger entries are in fen."""

from dataclasses import replace

import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor

from src.calendar_cn import CALENDAR_COLUMNS
from src.cv import PREDICTIONS
from src.data import TARGETS
from src.models import family_a_periodic as periodic
from src.models import family_c_stat_ts as ts
from src.models import family_e_linear_kernel as gam
from src.models import wave2_super_components as comp
from src.models import wave2_super_periodic as eb
from src.models import wave2_super_ts_micro as state


CAPS = ["purchase_cap_200k", "redeem_cap_500k"]
EB_SPEC = replace(eb.WHALE, redeem_cap=CAPS[1], quarter="profile", bias_control=True)


def w25_a_unified_eb_500k(train_df, future_df, cutoff_date):
    return eb.forecast(train_df, future_df, cutoff_date, EB_SPEC)


def _purchase_feedback(train, horizon, predict_log_purchase, truth, min_mature_days=0):
    """W8 fortnight shrinkage, using each engine's own unfed historical forecasts."""
    cutoff = train.report_date.iloc[-1]
    origins = pd.date_range(periodic.FIRST_INNER_ORIGIN, cutoff - pd.Timedelta(days=14), freq="28D")
    origins = origins[(origins - periodic.MATURE).days + 1 >= min_mature_days][-3:]
    numerator, mass = np.zeros(2), np.zeros(2)
    blocks = []
    for origin in origins:
        n = train.report_date.searchsorted(origin, side="right")
        count = min(2, (len(train) - n) // 14)
        settled = train.iloc[n:n + 14 * count]
        predicted = predict_log_purchase(train.iloc[:n], settled[list(CALENDAR_COLUMNS)], origin)
        errors = np.log(settled[truth].to_numpy()) - predicted
        ordinary = settled.eval_slice.isin(["normal_workday", "normal_weekend"]).to_numpy()
        for k in range(count):
            span = slice(14 * k, 14 * (k + 1))
            values = errors[span][ordinary[span]]
            if len(values) < 7:
                continue
            end = settled.report_date.iloc[span.stop - 1]
            weight = np.exp2(-(cutoff - end).days / 28)
            error = np.clip(np.median(values), -.25, .25)
            numerator[k] += weight * error
            mass[k] += weight
            blocks.append(dict(origin=str(origin.date()), observed_through=str(end.date()),
                               fortnight=k + 1, n=len(values), log_error=float(error), weight=float(weight)))
    pooled = numerator.sum() / (mass.sum() + 2)
    offsets = (numerator + 2 * pooled) / (mass + 2)
    fortnight = (np.arange(horizon) >= 14).astype(int)
    return offsets[fortnight], dict(log_offsets=offsets.tolist(), blocks=blocks)


def _winsor_component_logs(train, cal, aum):
    """One-sided Hampel limits on bank/card turnover, learned from preceding like weekdays."""
    raw = np.log(train[list(comp.COMPONENTS)].to_numpy(float))
    capped = raw.copy()
    n = len(raw)
    for j in (1, 4):
        turnover = pd.Series(raw[:, j] - aum)
        for day in range(7):
            # Event flows and the regime break have their own levels. Never turn a
            # regular Saturday or an early-adoption weekday into a makeup-day limit.
            for regime in (False, True):
                idx = np.flatnonzero(cal.normal[:n] & (cal.mature[:n] == regime) & (cal.dow[:n] == day))
                if len(idx) < 5:
                    continue
                prior = turnover.iloc[idx].shift().rolling(12, min_periods=4)
                center = prior.median()
                mad = prior.apply(lambda v: np.median(np.abs(v - np.median(v))), raw=True)
                bound = np.maximum(center + 3 * 1.4826 * mad, prior.quantile(.95)).to_numpy()
                capped[idx, j] = np.fmin(raw[idx, j], aum[idx] + bound)
    return raw, capped


def _component_uplift(raw, capped, cal, work):
    """Return historical clipped volume to the forecasts by official work/off role."""
    n = len(raw)
    use = cal.normal[:n] & cal.mature[:n] & (np.arange(n) >= n - 70)

    def uplift(rows):
        return np.log(np.exp(raw[rows]).sum(axis=0) / np.exp(capped[rows]).sum(axis=0))

    pooled = uplift(use)
    scale = np.tile(pooled, (len(work) - n, 1))
    for role in (True, False):
        rows = use & (work[:n] == role)
        count = rows.sum()
        if count:
            scale[work[n:] == role] = (count * uplift(rows) + 7 * pooled) / (count + 7)
    return scale


def _component_logs(train, future):
    if train.report_date.iloc[0] != comp.CARD_START:
        raise ValueError("Missing start of bank-card ledger history")
    frame = pd.concat([train[list(CALENDAR_COLUMNS)], future], ignore_index=True)
    cal = periodic._Calendar(frame)
    n = len(train)
    aum = np.log(train.yBalance.to_numpy(float))
    raw, capped = _winsor_component_logs(train, cal, aum)
    turnover = capped - aum[:, None]
    ratio = turnover - periodic._local_level(turnover, cal, centered=False)
    shape = comp._eb_shape(cal, ratio, np.arange(n - 1, -1, -1))
    adjusted = capped - shape[:n]
    exposure = .5 * (aum + np.logaddexp(adjusted[:, 0], adjusted[:, 1]))
    work = frame.is_workday.to_numpy(bool)
    gate = work & cal.quarter_end
    # Preserve B1's exposure-matched pooled effect at the adoption break. Its
    # balance estimate already requires corroboration in two independent quarters.
    complete = n if cal.dates[n - 1].is_month_end else np.sum(cal.month_id[:n] < cal.month_id[n - 1])
    pooled, quarters = comp._quarter_premiums(cal, adjusted[:complete], aum[:complete], work)
    details = {}
    for j in (3, 4):
        _, evidence = eb._quarter_profile(frame, cal, np.c_[exposure, adjusted[:, j]], "profile")
        base = pooled[j - 3]
        early = base + evidence["early_log_effect"] - evidence["work_log_effect"]
        late = base + evidence["late_log_effect"] - evidence["work_log_effect"]
        if j == 3 and base == 0.:
            early = late = 0.
        shape[:, j] += gate * np.where(cal.dom < 10, early, late)
        details[comp.COMPONENTS[j]] = dict(profile=evidence, pooled_quarters=quarters,
                                            applied_early=float(early), applied_late=float(late))
    rate = np.log(train.mfd_7daily_yield.rolling(7, min_periods=1).median().to_numpy())
    users = np.log(train.nonzero_bal_users.rolling(7, min_periods=1).median().to_numpy())
    level = comp._anchor(cal, capped - shape[:n], capped, rate, users, "eb")
    projected = comp._forecast_yield(train, len(future))
    level += np.log(projected / projected[0])[:, None] * comp.ELASTICITY
    scale = _component_uplift(raw, capped, cal, work)
    details["winsorized_days"] = dict(zip(comp.COMPONENTS, (capped < raw).sum(axis=0).tolist()))
    return level + shape[n:] + scale, details


def _log_direct_purchase(train, future, _origin):
    logs, _ = _component_logs(train, future)
    return np.logaddexp(logs[:, 0], logs[:, 1])


def w25_b_comp_segqend_simshare(train_df, future_df, cutoff_date):
    o = state.Origin(train_df.loc[train_df.report_date >= comp.CARD_START], future_df, cutoff_date)
    logs, details = _component_logs(o.train, o.future)
    # Only a fully observed 42-day post-break window identifies B1's two
    # level/trend windows. Cold-start errors would calibrate a different anchor.
    offset, details["purchase_bias"] = _purchase_feedback(
        o.train, len(o.future), _log_direct_purchase, "direct_purchase_amt", min_mature_days=42)
    logs[:, :2] += offset[:, None]
    result = comp._ledger(o.train, o.future, np.exp(logs))
    result.attrs["diagnostics"] = details
    return result


def _segmented_macro(o, cal, logs, shape):
    """C1 yield offsets plus a partially pooled W8 redemption contrast."""
    macro = o.log_yield[:, None] * np.array([.95, .08])
    premium, evidence = eb._quarter_profile(o.cal, cal, logs - macro[:o.n] - shape[:o.n], "profile")
    macro[:, 1] += premium
    return macro, evidence


def _cap_inputs(o):
    raw = np.log(o.train[list(TARGETS)].to_numpy(float))
    capped = np.log(o.train[CAPS].to_numpy(float))
    cal = periodic._Calendar(o.cal)
    # Use the same calendar contrasts for capped and raw scales in the paired rescale.
    prior = periodic._eb_shape(cal, capped, len(o.cal), profile=0)
    macro, evidence = _segmented_macro(o, cal, capped, prior)
    raw_macro, raw_evidence = _segmented_macro(o, cal, raw, prior)
    return raw, capped, prior, macro, raw_macro, dict(capped=evidence, raw=raw_evidence)


def _matched_scale(o, raw, capped, shape, raw_macro, macro):
    """E1 median-to-median reconstruction with the segmented profiles on both scales."""
    raw_resid = raw - shape[:o.n] - raw_macro[:o.n]
    cap_resid = capped - shape[:o.n] - macro[:o.n]
    pooled = o.anchor(raw_resid, .48) - o.anchor(cap_resid, .48)
    uplift = np.tile(pooled, (len(o.future), 1))
    use = o.ordinary[:o.n] & o.mature[:o.n] & (np.arange(o.n) >= o.n - 70)
    for role in (False, True):
        rows = use & (o.work[:o.n] == role)
        count = rows.sum()
        if count:
            contrast = np.median(raw_resid[rows], axis=0) - np.median(cap_resid[rows], axis=0)
            uplift[o.work[o.n:] == role] = (count * contrast + 7 * pooled) / (count + 7)
    return uplift + raw_macro[o.n:] - macro[o.n:]


def w25_c_sarimax_segqend_500k(train_df, future_df, cutoff_date):
    o = state.Origin(train_df, future_df, cutoff_date)
    raw, capped, _, macro, raw_macro, evidence = _cap_inputs(o)
    logs = capped - macro[:o.n]
    use = o.train.report_date.ge(ts.BREAK).to_numpy()
    shapes, paths = [], []
    for side in range(2):
        shape, _, level = state._state_calendar(o, logs[:, side])
        shapes.append(shape)
        calendar = shape[:o.n][use]
        reference = level[use] + calendar
        observed = logs[use, side]
        clean = ts._clean(observed, reference)
        ordinary = o.ordinary[:o.n][use]
        clean += np.median((observed - clean)[ordinary])
        local = pd.Series(clean - calendar).ewm(halflife=12).mean().to_numpy()
        lag = np.r_[local[0], local[:-1]]
        # A fixed coefficient on the fitted profile is explicit in the SARIMAX exog.
        historical = macro[:o.n, side][use]
        error = ts._sarimax(clean + historical - lag, calendar + historical,
                            shape[o.n:] + macro[o.n:, side], True, {})
        anchor = o.anchor(logs[:, side] - shape[:o.n], q=.48)
        paths.append(.72 * anchor + .28 * local[-1] + error)
    scale = _matched_scale(o, raw, capped, np.column_stack(shapes), raw_macro, macro)
    amounts = np.exp(np.column_stack(paths) + scale)
    # C1 delegates these sparse closures to the original raw-scale C2 state. Its
    # only macro change is entry into a quarter-end workday during the horizon.
    rare = o.future.eval_slice.isin(["statutory_holiday", "pre_holiday_workday"]).to_numpy()
    if rare.any():
        event = ts.c2_sarimax_log_exog(o.train, o.future, cutoff_date)[PREDICTIONS].to_numpy(copy=True)
        if not o.train.is_quarter_end_month.iloc[-1]:
            event[:, 1] *= np.exp(raw_macro[o.n:, 1])
        amounts[rare] = event[rare]
    result = o.result(amounts)
    result.attrs["diagnostics"] = evidence
    return result


def _gam_shape(o, logs):
    """E1's cyclic spline and robust loss with a pooled prior on sparse makeup days."""
    frame = o.cal
    makeup = frame.is_makeup_workday.to_numpy()
    returning = frame.is_post_holiday_workday_1.to_numpy()
    role = np.where(makeup, np.where(returning, 0, 4), o.dow)
    week = gam._spline(role, 7., 7)
    month = gam._spline(frame.dom_frac, 1., 7)
    weekend = frame.is_weekend.to_numpy() & ~makeup
    x = np.column_stack([week, week * ~o.mature[:, None], month, month * weekend[:, None],
                         frame.is_month_end, frame.is_payday_shifted, frame.dom == 1,
                         .45 * np.eye(31)[frame.dom.to_numpy() - 1]])
    levels = [ts._local_reference(y, o.dow[:o.n], o.ordinary[:o.n])[0] for y in logs.T]
    y = logs - np.column_stack(levels)
    events = ts._events(frame)
    ordinary = o.ordinary[:o.n] & ~events[:o.n].any(axis=1)
    weekly = np.zeros((len(frame), 2))
    for day in range(7):
        same_day = ordinary & (o.dow[:o.n] == day)
        pooled = np.median(y[same_day], axis=0)
        for regime in (False, True):
            rows = same_day & (o.mature[:o.n] == regime)
            count = rows.sum()
            typical = (count * np.median(y[rows], axis=0) + 4 * pooled) / (count + 4) if count else pooled
            weekly[(o.mature == regime) & (role == day)] = typical
    weights = np.where(o.mature[:o.n], 1., .30)[ordinary]
    design = x[:o.n][ordinary]
    residual = (y - weekly[:o.n])[ordinary]
    shape = weekly + .60 * gam._quantile_predict(design, residual, weights, x, alpha=.004)
    event_weights = np.exp2(-np.arange(o.n - 1, -1, -1) / 180)
    # Makeup dates have their own return/departure contrast and cannot also identify
    # a regular holiday departure/return coefficient.
    event_weights[makeup[:o.n]] = 0
    for side in range(2):
        fit = HuberRegressor(epsilon=1.35, alpha=8., max_iter=350)
        fit.fit(design, residual[:, side], sample_weight=weights)
        shape[:, side] += .40 * fit.predict(x)
        detrended = y[:, side] - shape[:o.n, side]
        for regime in (False, True):
            rows = o.mature[:o.n] == regime
            detrended[rows] -= np.median(detrended[rows & ordinary])
        beta = ts._ridge(events[:o.n], detrended, event_weights, [2, 2, 4, 5, 3, 4, 3, 4])
        shape[~makeup, side] += events[~makeup] @ beta
        # C1's four prior days shrink the observed deviation toward the
        # ordinary workday analogue. Returns and departures have separate evidence.
        for after in (False, True):
            group = makeup & (returning == after)
            history = detrended[group[:o.n]]
            if len(history):
                contrast = np.clip(np.median(history), -.35, .35)
                shape[group, side] += len(history) / (len(history) + 4) * contrast
    return shape


def _gam_log_forecast(o):
    raw = np.log(o.train[list(TARGETS)].to_numpy(float))
    capped = np.log(o.train[CAPS].to_numpy(float))
    cal = periodic._Calendar(o.cal)
    # Fit E1's spline after removing a pooled workday quarter effect. Estimate
    # the two bins on that spline's residuals and replace the preliminary effect.
    pooled, _ = eb._quarter_profile(o.cal, cal, capped, "workday")
    initial = o.macro((.95, .08), pooled)
    shape = _gam_shape(o, capped - initial[:o.n])
    premium, evidence = eb._quarter_profile(o.cal, cal, capped - shape[:o.n], "profile")
    macro = o.macro((.95, .08), premium)
    anchor = o.anchor(capped - macro[:o.n] - shape[:o.n], q=.48)
    # At the higher cap many days have zero excess. W8's paired daywise
    # reconstruction keeps the fitted capped premium intact across the two bins.
    scale = eb._reconstruction(raw, capped, o.cal, cal)
    return anchor + shape[o.n:] + macro[o.n:] + scale[o.n:], {"capped": evidence}


def _log_gam_purchase(train, future, origin):
    return _gam_log_forecast(state.Origin(train, future, origin))[0][:, 0]


def w25_e_gam_segqend_500k(train_df, future_df, cutoff_date):
    o = state.Origin(train_df, future_df, cutoff_date)
    logs, evidence = _gam_log_forecast(o)
    offset, evidence["purchase_bias"] = _purchase_feedback(
        o.train, len(o.future), _log_gam_purchase, TARGETS[0])
    logs[:, 0] += offset
    result = o.result(np.exp(logs))
    result.attrs["diagnostics"] = evidence
    return result


MODELS = {fn.__name__: fn for fn in (w25_a_unified_eb_500k, w25_b_comp_segqend_simshare,
                                     w25_c_sarimax_segqend_500k, w25_e_gam_segqend_500k)}
