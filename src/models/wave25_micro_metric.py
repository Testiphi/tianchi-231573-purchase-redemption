"""Wave 2.5 cutoff-local city, opening-tier and direct-score forecasts in fen."""

from functools import partial

import numpy as np
import pandas as pd

from src.calendar_cn import CALENDAR_COLUMNS, build_calendar_df
from src.data import TARGETS
from src.models import family_a_periodic as periodic
from src.models import family_c_stat_ts as ts
from src.models import wave2_super_metric_opt as metric
from src.models import wave2_super_periodic as structural
from src.models import wave2_super_ts_micro as micro


CAPS = ["purchase_cap_200k", "redeem_cap_500k"]
SIDES = micro.SIDES


def _premium(frame, cal, adjusted):
    profile, _ = structural._quarter_profile(frame, cal, adjusted, "profile")
    return profile


def _scale(o, raw, capped, offset):
    """Ratio of matched conditional medians removes log-level and calendar motion."""
    raw = raw - offset
    capped = capped - offset
    normal = o.ordinary[:o.n] & o.mature[:o.n]
    normal[:max(0, o.n - 70)] = False
    pooled = np.median(raw[normal], axis=0) - np.median(capped[normal], axis=0)
    result = np.empty((len(o.cal), 2))
    for role in (False, True):
        group = normal & (o.work[:o.n] == role)
        count = group.sum()
        local = np.median(raw[group], axis=0) - np.median(capped[group], axis=0) if count else pooled
        result[o.work == role] = (count * local + 7 * pooled) / (count + 7)
    return result


def _feedback(o, core, cache):
    """W8-style disjoint, fully observed fortnights from this model's own prior forecasts."""
    cutoff = o.train.report_date.iloc[-1]
    origins = pd.date_range(periodic.FIRST_INNER_ORIGIN, cutoff - pd.Timedelta(days=14), freq="28D")[-3:]
    numerator, mass = np.zeros(2), np.zeros(2)
    evidence = []
    for origin in origins:
        n = o.train.report_date.searchsorted(origin, side="right")
        blocks = min(2, (o.n - n) // 14)
        past = o.train.iloc[:n]
        known = o.train.iloc[n:n + 14 * blocks]
        key = (origin, blocks)
        if key in cache:
            predicted = cache[key]
        else:
            inner = micro.Origin(past, known[list(CALENDAR_COLUMNS)], origin)
            predicted = core(inner, np.zeros(len(known))).pred_purchase.to_numpy()
            cache[key] = predicted
        errors = np.log(known[TARGETS[0]].to_numpy() / predicted)
        ordinary = known.eval_slice.isin(["normal_workday", "normal_weekend"]).to_numpy()
        for k in range(blocks):
            block = slice(14 * k, 14 * (k + 1))
            valid = errors[block][ordinary[block]]
            if len(valid) < 7:
                continue
            last = known.report_date.iloc[block.stop - 1]
            weight = np.exp2(-(cutoff - last).days / 28)
            bias = np.clip(np.median(valid), -.25, .25)
            numerator[k] += weight * bias
            mass[k] += weight
            evidence.append(dict(origin=str(origin.date()), observed_through=str(last.date()),
                                 fortnight=k+1, days=len(valid), log_error=float(bias), weight=float(weight)))
    pooled = numerator.sum() / (mass.sum() + 2)
    offsets = (numerator + 2 * pooled) / (mass + 2)
    return offsets[(np.arange(len(o.future)) >= 14).astype(int)], dict(log_offsets=offsets.tolist(), blocks=evidence)


def _forecast(train, future, cutoff, core, feedback_cache):
    o = micro.Origin(train, future, cutoff)
    correction, evidence = _feedback(o, core, {} if feedback_cache is None else feedback_cache)
    result = core(o, correction)
    result.attrs["purchase_feedback"] = evidence
    return result


def _city(o, correction, *, ledger):
    grouped = ledger.through(o.train.report_date.iloc[-1]).cities
    fields = [*TARGETS, *CAPS, "yBalance", "tBalance"]
    totals = grouped.groupby(level="report_date").sum().reindex(o.train.date_int)
    if not np.array_equal(totals[fields].to_numpy(), o.train[fields].to_numpy()):
        raise ValueError("City raw/capped flows or balances do not reconcile to the daily panel")
    cal = periodic._Calendar(o.cal)
    logs = np.log(totals[CAPS].to_numpy(float))
    shared = np.column_stack([micro._state_calendar(o, side)[0] for side in logs.T])
    macro = o.macro((.95, .08), 0.)
    macro[:, 1] += _premium(o.cal, cal, logs - shared[:o.n] - macro[:o.n])
    shared = np.column_stack([micro._state_calendar(o, side)[0] for side in (logs - macro[:o.n]).T])
    pooled = _scale(o, np.log(totals[list(TARGETS)].to_numpy()), logs, (shared + macro)[:o.n])
    angle = 2 * np.pi * o.cal.dom_frac.to_numpy()
    x = np.column_stack([np.eye(7)[cal.role_dow], np.sin(angle), np.cos(angle),
                         np.sin(2*angle), np.cos(2*angle), o.cal.is_month_end])
    use = o.ordinary[:o.n]
    weight = np.where(o.mature[:o.n], 1., .25) * np.exp2(-np.arange(o.n-1, -1, -1)/120)
    paths, residuals, values, codes = [], [], [], []
    for city, group in grouped.groupby(level="city"):
        group = group.droplevel("city").reindex(o.train.date_int, fill_value=0)
        raw = group[list(TARGETS)].to_numpy(float)
        capped = np.log(np.maximum(group[CAPS].to_numpy(float), 1.))
        share = capped - logs
        local_share = pd.DataFrame(share).rolling(35, center=True, min_periods=1).median().to_numpy()
        beta = np.column_stack([ts._ridge(x[:o.n][use], y[use], weight[use], np.full(x.shape[1], 15.))
                                for y in (share-local_share).T])
        shape = shared + x @ beta + macro
        asset = np.log(np.maximum(group.yBalance, 1.) / max(group.tBalance.iloc[-1], 1.)).to_numpy()
        offset = shape[:o.n] + .45 * asset[:, None]
        raw_log = np.log(np.maximum(raw, 1.))
        local_scale = _scale(o, raw_log, capped, offset)
        # Sparse whale arrivals in one city borrow seven ordinary days from the portfolio.
        count = (np.any(raw > group[CAPS].to_numpy(), axis=1) & use & o.mature[:o.n]
                 & (np.arange(o.n) >= o.n-70)).sum()
        scale = (count * local_scale + 7 * pooled) / (count + 7)
        paths.append(np.exp(o.anchor(capped - offset, .49) + shape[o.n:] + scale[o.n:]))
        residuals.append(raw_log - offset - scale[:o.n])
        values.append(raw)
        codes.append(city)
    paths = np.stack(paths, axis=1) * micro._sum_calibration(o, residuals, values)
    paths[:, :, 0] *= np.exp(correction[:, None])
    details = {f"city_{city}_{side}": paths[:, k, j] for k, city in enumerate(codes)
               for j, side in enumerate(SIDES)}
    return o.result(paths.sum(axis=1), details)


def _winsor_tier3(o, logs):
    # Remove the local level and ordinary weekday before bounding daily innovations.
    clean = logs.copy()
    for j, series in enumerate(logs.T):
        level, weekday = ts._local_reference(series, o.dow[:o.n], o.ordinary[:o.n])
        ref = level + weekday[o.dow[:o.n]]
        error = series - ref
        for regime in (False, True):
            group = o.mature[:o.n] == regime
            ordinary = group & o.ordinary[:o.n]
            sample = error[ordinary]
            if len(sample):
                center = np.median(sample)
                radius = 3.5 * max(.045, 1.4826 * np.median(abs(sample-center)))
                clean[group, j] = ref[group] + np.clip(error[group], center-radius, center+radius)
    return clean


def _tier(o, correction, *, ledger):
    prefix = ledger.through(o.train.report_date.iloc[-1])
    transitions = prefix.transitions
    stock = transitions[-1].sum(axis=0)
    reference = np.maximum(stock, 1.)
    matrix = transitions[-42:].sum(axis=0)
    matrix = matrix / matrix.sum(axis=1, keepdims=True)
    if stock.sum() != o.train.tBalance.iloc[-1] or not np.isfinite(matrix).all():
        raise ValueError("Invalid balance-weighted migration or cutoff stock")
    cal = periodic._Calendar(o.cal)
    portfolio = np.log(o.train[CAPS].to_numpy(float))
    shared = np.column_stack([micro._state_calendar(o, y)[0] for y in portfolio.T])
    pooled = _premium(o.cal, cal, portfolio - shared[:o.n])
    ordinary = o.ordinary[:o.n] & o.mature[:o.n]
    powers = np.array([0., .30, .50, .60])
    values, residuals, paths = [], [], []
    for k, power in enumerate(powers):
        group = prefix.tiers.xs(k, level="tier").reindex(o.train.date_int, fill_value=0)
        raw = group[list(TARGETS)].to_numpy(float)
        if not np.array_equal(group[[*TARGETS, "yBalance"]].to_numpy(),
                              o.train[[f"tier{k}_{f}" for f in (*SIDES, "bal")]].to_numpy()):
            raise ValueError(f"Opening-tier {k} daily flows or balances do not reconcile")
        asset = power * np.log(np.maximum(group.yBalance.to_numpy(), 1.)/reference[k])[:, None]
        raw_log = np.log(np.maximum(raw, 1.)) - asset
        logs = raw_log
        if k == 3:
            capped = np.log(np.maximum(group[CAPS].to_numpy(float), 1.)) - asset
            logs = _winsor_tier3(o, capped)
        macro = np.zeros_like(shared)
        if k >= 2:
            macro = o.macro((.78 if k == 2 else 1.35, .08), 0.)
            local = _premium(o.cal, cal, logs - macro[:o.n] - shared[:o.n])
            macro[:, 1] += (.55 * pooled + .45 * local) * (.60 if k == 2 else 1.22)
        shape = periodic._eb_shape(cal, logs - macro[:o.n], len(o.cal), profile=1)
        diff = shape[:o.n] - shared[:o.n]
        by_day = np.array([np.median(diff[ordinary & (o.dow[:o.n] == d)], axis=0) for d in range(7)])
        prior = shared + by_day[o.dow]
        for event in np.unique(cal.event[~cal.normal]):
            mask = cal.event == event
            mass = np.sum(mask[:o.n] * np.where(o.mature[:o.n], 1., .35))
            shape[mask] += 5./(5.+mass) * (prior[mask] - shape[mask])
        shape += macro
        scale = _scale(o, raw_log, logs, shape[:o.n]) if k == 3 else np.zeros_like(shape)
        paths.append(np.exp(o.anchor(logs - shape[:o.n], .49) + shape[o.n:] + scale[o.n:]))
        residuals.append(raw_log - shape[:o.n] - scale[:o.n])
        values.append(raw)
    paths = np.stack(paths, axis=1) * micro._sum_calibration(o, residuals, values)
    paths[:, :, 0] *= np.exp(correction[:, None])
    openings = np.empty(paths.shape[:2])
    for h, daily in enumerate(paths):
        openings[h] = stock
        daily *= (np.maximum(stock, 1.) / reference)[:, None] ** powers[:, None]
        daily[:, 1] = np.minimum(daily[:, 1], stock + daily[:, 0])
        closing = stock + daily[:, 0] - daily[:, 1]
        stock = closing @ matrix
        if (stock < 0).any() or not np.isclose(stock.sum(), closing.sum()):
            raise FloatingPointError("Tier migration did not conserve closing balances")
    details = {f"tier{k}_{side}": paths[:, k, j] for k in range(4) for j, side in enumerate(SIDES)}
    details.update({f"tier{k}_opening": openings[:, k] for k in range(4)})
    return o.result(paths.sum(axis=1), details)


def w25_f1_city_segqend_whale(train_df, future_df, cutoff_date, *, ledger, feedback_cache=None):
    return _forecast(train_df, future_df, cutoff_date, partial(_city, ledger=ledger), feedback_cache)


def w25_f2_tier_segqend_whale(train_df, future_df, cutoff_date, *, ledger, feedback_cache=None):
    return _forecast(train_df, future_df, cutoff_date, partial(_tier, ledger=ledger), feedback_cache)


def _metric_record(frame, cal, history, yields, basis, event_start, end, span):
    """Fit an origin prior to capped observations and expose only known calendar features ahead."""
    stop = end + span
    logs = np.log(history[CAPS].iloc[:end].to_numpy(float))
    shape = periodic._eb_shape(cal, logs, stop, profile=0)
    work = frame.is_workday.to_numpy(bool)
    returns = (frame.is_post_holiday_workday_1 & ~frame.is_makeup_workday).to_numpy()
    x = basis[end:stop].copy()
    for mature in (False, True):
        normal = cal.normal[:end] & (cal.mature[:end] == mature) & work[:end]
        returning = returns[:stop] & (cal.mature[:stop] == mature)
        if not normal.any() or not returning.any():
            continue
        # Eight ordinary-day prior observations limit sparse post-closure rebounds.
        # Makeup workers retain the separately fitted weekend workday contrasts.
        support = np.sum(returns[:end] * np.where(cal.mature[:end] == mature, 1., .35))
        retain = support / (support + 8)
        for dow in np.unique(cal.dow[:stop][returning]):
            same_day = normal & (cal.dow[:end] == dow)
            reference = np.median(shape[:end][same_day if same_day.any() else normal], axis=0)
            mask = returning & (cal.dow[:stop] == dow)
            shape[mask] = reference + retain * (shape[mask] - reference)
        x[returning[end:], event_start:] *= retain
    shape[:, 1] += _premium(frame, cal, logs - shape[:end])[:stop]
    adjusted = logs - shape[:end]
    adjusted[:, 0] += .65 * np.log(yields[end-1] / yields[:end])
    mature = cal.mature[end-1]
    normal = cal.normal[:end] & (cal.mature[:end] == mature)
    if not mature:
        adjusted += np.log(history.tBalance.iloc[end-1] / history.yBalance.iloc[:end].to_numpy())[:, None]
    windows = [21, 28, 49, end] if mature else [14, 21, 28, 42]
    levels = [np.quantile(adjusted[-w:][normal[-w:]], q, axis=0)
              for w, q in zip(windows, [.45, .45, .45, .5]) if normal[-w:].any()]
    base = np.mean(levels, axis=0) + shape[end:]
    recent, previous = adjusted[-14:][normal[-14:]], adjusted[-28:-14][normal[-28:-14]]
    if mature and min(len(recent), len(previous)) >= 7:
        change = np.clip(.35 * (np.median(recent[:, 0]) - np.median(previous[:, 0])), -.06, .06)
        base[:, 0] += -np.expm1(-np.arange(1, span + 1) / 7.) * change
    # W2-G1 uses the complete next 30 calendar days to center its shape basis.
    # Keep the quarter columns exactly zero on all offdays and non-quarter dates.
    center = x[:30].mean(axis=0)
    center[event_start-2:event_start] = 0.
    x -= center
    x[:, 0] = .1
    return x, base


def _metric_data(o, record_cache):
    frame = o.cal
    if len(o.future) < 30:
        last = frame.report_date.iloc[-1]
        pad = build_calendar_df(last + pd.Timedelta(days=1), o.train.report_date.iloc[-1] + pd.Timedelta(days=30))
        frame = pd.concat([frame, pad], ignore_index=True)
    cal = periodic._Calendar(frame)
    (weekly, month, events), quarter = metric._basis(cal, frame)
    # A common quarter coefficient and a more regularized early/late deviation.
    gates = np.column_stack([quarter, quarter * np.where(cal.dom < 10, 1., -1.)])
    monthly = np.column_stack([month[:, :-1], gates])
    basis = np.column_stack([weekly, monthly, events])
    event_start = weekly.shape[1] + monthly.shape[1]
    quarter_cols = slice(event_start-2, event_start)
    penalty = np.repeat([2.5, 4.5, .28], [weekly.shape[1], monthly.shape[1], events.shape[1]])
    penalty[0], penalty[event_start-1] = 9., 12.
    yields = o.train.mfd_7daily_yield.rolling(7, min_periods=1).median().to_numpy()
    dates = cal.dates
    origins = pd.date_range("2013-09-16", dates[o.n-1], freq="10D")
    ends = dates[:o.n].searchsorted(origins, side="right")
    regime_start = dates.searchsorted(periodic.MATURE)
    records, labels = [], []
    for end in ends[ends < o.n]:
        if end < metric.LOOKBACK or regime_start <= end < regime_start + 10:
            continue
        stop = min(o.n, end+30) if end > regime_start else min(o.n, end+14, regime_start)
        if stop <= end:
            continue
        key = dates[end-1]
        if key not in record_cache:
            record_cache[key] = _metric_record(frame, cal, o.train, yields, basis, event_start, end, 30)
        x, base = record_cache[key]
        records.append((x[:stop-end], base[:stop-end]))
        labels.append(np.arange(end, stop))
    days = np.concatenate(labels)
    x, base = (np.vstack(parts) for parts in zip(*records))
    normal = cal.normal[days]
    age = (dates[o.n-1] - dates[days]).days.to_numpy()
    weight = np.where(cal.mature[days], 1., np.where(normal, .14, .70))
    weight *= np.exp2(-age / np.where(normal, 120., 360.)) * np.where(normal, 1., 1.6)
    weight /= np.bincount(days)[days]
    test_x, test_base = _metric_record(frame, cal, o.train, yields, basis, event_start, o.n, max(len(o.future), 30))
    offsets = base - np.log(o.train[CAPS].to_numpy(float)[days])
    return x, offsets, weight/weight.sum(), penalty, quarter_cols, test_x[:len(o.future)], test_base[:len(o.future)]


def _side_design(x, quarter_cols, side):
    if side == 1:
        return x
    purchase = x.copy()
    purchase[:, quarter_cols] = 0.
    return purchase


def _makeup_prior(o, forecast, cal, raw, capped):
    """Pool corrections to G1's makeup forecast by observed mature pre/return role."""
    makeup = o.cal.is_makeup_workday.to_numpy(bool)
    if not makeup[o.n:].any():
        return {}
    cutoff = o.train.report_date.iloc[-1]
    parent = metric.w2_g1_metric_loglinear_v2(o.train, o.future, cutoff)
    prior = np.log(parent[micro.PREDICTIONS].to_numpy())
    if (makeup[o.n:] & cal.quarter_end[o.n:]).any():
        # Preserve the new gated liquidity premium even for an unsupported makeup role.
        raw_shape = periodic._eb_shape(cal, raw, o.n, profile=0)
        capped_shape = periodic._eb_shape(cal, capped, o.n, profile=0)
        original = periodic._quarter_redemption(cal, raw - raw_shape) * o.quarter
        segmented = _premium(o.cal, cal, capped - capped_shape)
        prior[:, 1] += (segmented - original)[o.n:]
    returns = o.cal.is_post_holiday_workday_1.to_numpy(bool)
    support = {}
    for returning in (False, True):
        group = makeup & (returns == returning)
        count = int((group[:o.n] & o.mature[:o.n]).sum())
        mask = group[o.n:]
        if mask.any():
            # The feedback estimate comes from ordinary days. Transfer it along
            # with the capped fit only to the extent this makeup role has support.
            forecast[mask] = prior[mask] + count/(count+4.) * (forecast[mask] - prior[mask])
            support["return" if returning else "other"] = count
    return support


def _direct(o, correction, *, record_cache):
    x, offsets, weight, penalty, quarter_cols, test_x, base = _metric_data(o, record_cache)
    forecast = base.copy()
    for side, offset in enumerate(offsets.T):
        design = _side_design(x, quarter_cols, side)
        objective = partial(metric._linear_objective, x=design, offset=offset, weight=weight, penalty=penalty)
        fit = metric._fit(objective, np.zeros(len(penalty)))
        forecast[:, side] += _side_design(test_x, quarter_cols, side) @ fit
    raw = np.log(o.train[list(TARGETS)].to_numpy(float))
    capped = np.log(o.train[CAPS].to_numpy(float))
    cal = periodic._Calendar(o.cal)
    scale = structural._reconstruction(raw, capped, o.cal, cal)
    forecast += scale[o.n:]
    forecast[:, 0] += correction
    support = _makeup_prior(o, forecast, cal, raw, capped)
    result = o.result(np.exp(forecast))
    result.attrs["mature_makeup_support"] = support
    return result


def w25_g1_metric_segqend_500k(train_df, future_df, cutoff_date, *, feedback_cache=None, record_cache=None):
    core = partial(_direct, record_cache={} if record_cache is None else record_cache)
    return _forecast(train_df, future_df, cutoff_date, core, feedback_cache)


def check_gradients(train, future, cutoff):
    """Central-difference every production coefficient, on both actual capped objectives."""
    x, offsets, weight, penalty, quarter_cols, _, _ = _metric_data(micro.Origin(train, future, cutoff), {})
    rng = np.random.default_rng(231573)
    results = {}
    for side, offset in enumerate(offsets.T):
        design = _side_design(x, quarter_cols, side)
        par = rng.normal(0., .07, x.shape[1])
        objective = partial(metric._linear_objective, x=design, offset=offset, weight=weight, penalty=penalty)
        analytic = objective(par)[1]
        numeric = np.array([(objective(par + step)[0] - objective(par - step)[0]) / 2e-6
                            for step in 1e-6 * np.eye(len(par))])
        diff = float(np.max(abs(analytic - numeric)))
        if not diff < 1e-5:
            raise AssertionError(f"{SIDES[side]} gradient error {diff}")
        results[SIDES[side]] = dict(parameters=len(par), max_diff=diff)
    return results


MODELS = {fn.__name__: fn for fn in (w25_f1_city_segqend_whale, w25_f2_tier_segqend_whale,
                                     w25_g1_metric_segqend_500k)}
