"""W17 fixed-origin flow forecasts. Calendar effects and whale reconstruction are in log fen."""

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from src.calendar_cn import CALENDAR_COLUMNS
from src.cv import PREDICTIONS
from src.data import TARGETS
from src.metrics import WEIGHTS, score_lin
from src.models import family_a_periodic as periodic
from src.models import family_c_stat_ts as ts
from src.models import wave2_super_periodic as eb
from src.models import wave2_super_ts_micro as state
from src.models import wave25_micro_metric as cohort
from src.models import wave25_unified_champions as unified


@dataclass(frozen=True)
class Settings:
    half_life: int = 56
    split_whales: bool = True
    q_purchase: float = .51
    q_redeem: float = .45


DEFAULT = Settings()
# Prefer the prespecified middle candidate on exact ties and at cold start.
HALF_LIVES = (56, 45, 65)
ORDINARY = ("normal_workday", "normal_weekend")
PARENT_Q = {"tier": .49, "city": .49, "a1": .45, "sarimax": .48}
CAPS = cohort.CAPS


def _weekday_update(o, adjusted, half_life):
    """Update the parent's weekday shape using ordinary mature, local-level residuals."""
    change = np.zeros((len(o.cal), 2))
    if half_life == 0:  # paired control retaining the parent's native calendar
        return change
    eligible = o.ordinary & o.mature
    use = eligible[:o.n]
    history = pd.DataFrame(adjusted).where(use[:, None].repeat(2, axis=1))
    # This smoother only sees observations in this individual fit's training prefix.
    level = history.rolling(29, center=True, min_periods=3).median().to_numpy()
    innovations = adjusted - level
    valid = use & np.isfinite(innovations).all(axis=1)
    age = np.arange(o.n - 1, -1, -1)
    weights = np.exp2(-age / half_life)
    effects = np.zeros((7, 2))
    for day in range(7):
        rows = valid & (o.dow[:o.n] == day)
        count = int(rows.sum())
        if not count:
            continue
        sample, w = innovations[rows], weights[rows]
        # Long-run mature medians borrow one week's support from the parent's
        # shape. Four equivalent recent observations pull each fast fit to that prior.
        prior = np.median(sample, axis=0) * count / (count + 7)
        for side, values in enumerate(sample.T):
            order = np.argsort(values)
            cumulative = np.cumsum(w[order])
            recent = np.interp(.5 * cumulative[-1], cumulative - .5 * w[order], values[order])
            effects[day, side] = (w.sum() * recent + 4 * prior[side]) / (w.sum() + 4)
    effects -= effects.mean(axis=0)
    change[eligible] = effects[o.dow[eligible]]
    return change


def _scale(o, raw, capped, cfg, *, paired=False, pooled=None):
    """Nested portfolio -> work/off -> actual ordinary weekday matched reconstruction."""
    use = o.mature[:o.n] & o.ordinary[:o.n] & (np.arange(o.n) >= o.n - 70)

    def contrast(rows):
        if paired:
            return np.median((raw - capped)[rows], axis=0)
        return np.median(raw[rows], axis=0) - np.median(capped[rows], axis=0)

    if pooled is None:
        pooled = contrast(use)
    scale = np.empty((len(o.cal), 2))
    for work in (False, True):
        rows = use & (o.work[:o.n] == work)
        count = rows.sum()
        prior = (count * contrast(rows) + 7 * pooled) / (count + 7) if count else pooled
        scale[o.work == work] = prior
    if cfg.split_whales:
        for day in range(7):
            rows = use & (o.dow[:o.n] == day)
            count = rows.sum()
            if count:
                mask = o.ordinary & (o.dow == day)
                scale[mask] += count / (count + 5.) * (contrast(rows) - scale[mask])
    return scale


def _anchor(o, adjusted, cfg):
    return np.array([o.anchor(adjusted[:, side], q)
                     for side, q in enumerate((cfg.q_purchase, cfg.q_redeem))])


def _logs(frame, columns):
    return np.log(np.maximum(frame[columns].to_numpy(float), 1.))


@dataclass
class Group:
    key: int
    values: np.ndarray
    raw: np.ndarray       # log flows net of the historical balance exposure
    capped: np.ndarray
    shape: np.ndarray     # native weekday, event, DOM and macro path
    whale_mass: int = 0


def _city_groups(o, ledger):
    grouped = ledger.through(o.train.report_date.iloc[-1]).cities
    fields = [*TARGETS, *CAPS, "yBalance", "tBalance"]
    totals = grouped.groupby(level="report_date").sum().reindex(o.train.date_int)
    np.testing.assert_array_equal(totals[fields], o.train[fields])
    logs = _logs(totals, CAPS)
    cal = periodic._Calendar(o.cal)
    shared = np.column_stack([state._state_calendar(o, y)[0] for y in logs.T])
    macro, _ = unified._segmented_macro(o, cal, logs, shared)
    shared = np.column_stack([state._state_calendar(o, y)[0] for y in (logs - macro[:o.n]).T])
    shared += macro
    angle = 2 * np.pi * o.cal.dom_frac.to_numpy()
    x = np.column_stack([np.eye(7)[cal.role_dow], np.sin(angle), np.cos(angle),
                         np.sin(2 * angle), np.cos(2 * angle), o.cal.is_month_end])
    use = o.ordinary[:o.n]
    weight = np.where(o.mature[:o.n], 1., .25) * np.exp2(-np.arange(o.n-1, -1, -1)/120)
    recent = use & o.mature[:o.n] & (np.arange(o.n) >= o.n - 70)
    groups = []
    for city, frame in grouped.groupby(level="city"):
        frame = frame.droplevel("city").reindex(o.train.date_int, fill_value=0)
        raw = frame[list(TARGETS)].to_numpy(float)
        capped = _logs(frame, CAPS)
        share = capped - logs
        local = pd.DataFrame(share).rolling(35, center=True, min_periods=1).median().to_numpy()
        beta = np.column_stack([ts._ridge(x[:o.n][use], y[use], weight[use], np.full(x.shape[1], 15.))
                                for y in (share - local).T])
        asset = .45 * np.log(np.maximum(frame.yBalance.to_numpy(), 1.) / max(frame.tBalance.iloc[-1], 1.))
        mass = int((np.any(raw > frame[CAPS].to_numpy(), axis=1) & recent).sum())
        groups.append(Group(city, raw, _logs(frame, list(TARGETS)) - asset[:, None],
                            capped - asset[:, None], shared + x @ beta, mass))
    return groups, Group(-1, totals[list(TARGETS)].to_numpy(), _logs(totals, list(TARGETS)), logs, shared)


def _tier_groups(o, ledger):
    prefix = ledger.through(o.train.report_date.iloc[-1])
    stock = prefix.transitions[-1].sum(axis=0)
    matrix = prefix.transitions[-42:].sum(axis=0)
    matrix /= matrix.sum(axis=1, keepdims=True)
    if stock.sum() != o.train.tBalance.iloc[-1] or not np.isfinite(matrix).all():
        raise ValueError("Invalid opening stock or tier migration")
    powers = np.array([0., .30, .50, .60])
    cal = periodic._Calendar(o.cal)
    portfolio = _logs(o.train, CAPS)
    shared = np.column_stack([state._state_calendar(o, y)[0] for y in portfolio.T])
    premium = cohort._premium(o.cal, cal, portfolio - shared[:o.n])
    groups = []
    for tier, power in enumerate(powers):
        frame = prefix.tiers.xs(tier, level="tier").reindex(o.train.date_int, fill_value=0)
        np.testing.assert_array_equal(frame[[*TARGETS, "yBalance"]],
                                      o.train[[f"tier{tier}_{f}" for f in (*state.SIDES, "bal")]])
        asset = power * np.log(np.maximum(frame.yBalance.to_numpy(), 1.) / max(stock[tier], 1.))
        raw = _logs(frame, list(TARGETS)) - asset[:, None]
        logs = cohort._winsor_tier3(o, _logs(frame, CAPS) - asset[:, None]) if tier == 3 else raw
        macro = np.zeros_like(shared)
        if tier >= 2:
            macro = o.macro((.78 if tier == 2 else 1.35, .08), 0.)
            local = cohort._premium(o.cal, cal, logs - macro[:o.n] - shared[:o.n])
            macro[:, 1] += (.55 * premium + .45 * local) * (.60 if tier == 2 else 1.22)
        shape = periodic._eb_shape(cal, logs - macro[:o.n], len(o.cal), profile=1)
        diff = shape[:o.n] - shared[:o.n]
        ordinary = o.ordinary[:o.n] & o.mature[:o.n]
        by_day = np.array([np.median(diff[ordinary & (o.dow[:o.n] == d)], axis=0) for d in range(7)])
        prior = shared + by_day[o.dow]
        for event in np.unique(cal.event[~cal.normal]):
            mask = cal.event == event
            mass = np.sum(mask[:o.n] * np.where(o.mature[:o.n], 1., .35))
            shape[mask] += 5 / (5 + mass) * (prior[mask] - shape[mask])
        groups.append(Group(tier, frame[list(TARGETS)].to_numpy(float), raw, logs, shape + macro))
    return groups, (stock, matrix, powers)


def _migrate(paths, stock, matrix, powers):
    reference = np.maximum(stock, 1.)
    openings = np.empty(paths.shape[:2])
    for h, daily in enumerate(paths):
        openings[h] = stock
        daily *= (np.maximum(stock, 1.) / reference)[:, None] ** powers[:, None]
        daily[:, 1] = np.minimum(daily[:, 1], stock + daily[:, 0])
        closing = stock + daily[:, 0] - daily[:, 1]
        stock = closing @ matrix
        if (stock < 0).any() or not np.isclose(stock.sum(), closing.sum()):
            raise FloatingPointError("Tier migration failed to conserve closing balances")
    return openings


def _prepare_cohorts(o, ledger, city):
    if city:
        groups, portfolio = _city_groups(o, ledger)
    else:
        groups, migration = _tier_groups(o, ledger)

    def predict(cfg, feedback):
        paths, residuals = [], []
        if city:
            shape = portfolio.shape + _weekday_update(o, portfolio.capped - portfolio.shape[:o.n], cfg.half_life)
            pooled = _scale(o, portfolio.raw - shape[:o.n], portfolio.capped - shape[:o.n], cfg)
        for group in groups:
            shape = group.shape + _weekday_update(o, group.capped - group.shape[:o.n], cfg.half_life)
            adjusted = group.capped - shape[:o.n]
            raw = group.raw - shape[:o.n]
            scale = np.zeros_like(shape)
            if city or group.key == 3:
                scale = _scale(o, raw, adjusted, cfg)
                if city:
                    scale = (group.whale_mass * scale + 7 * pooled) / (group.whale_mass + 7)
            paths.append(np.exp(_anchor(o, adjusted, cfg) + shape[o.n:] + scale[o.n:]))
            residuals.append(raw - scale[:o.n])
        paths = np.stack(paths, axis=1) * state._sum_calibration(o, residuals, [g.values for g in groups])
        paths[:, :, 0] *= np.exp(feedback[:, None])
        details = {}
        if not city:
            openings = _migrate(paths, *migration)
            details = {f"tier{k}_opening": openings[:, k] for k in range(4)}
        for i, group in enumerate(groups):
            prefix = f"city_{group.key}" if city else f"tier{group.key}"
            details.update({f"{prefix}_{side}": paths[:, i, j] for j, side in enumerate(state.SIDES)})
        return o.result(paths.sum(axis=1), details)

    return predict


def _prepare_a1(o):
    cal = periodic._Calendar(o.cal)
    raw, logs = _logs(o.train, list(TARGETS)), _logs(o.train, CAPS)
    native = periodic._eb_shape(cal, logs, len(o.cal), profile=0)
    native = eb._holiday_calendar(o.cal, cal, logs, native)
    rate = np.log(o.train.mfd_7daily_yield).rolling(7, min_periods=1).median().to_numpy()
    use = o.mature[:o.n] & cal.normal[:o.n]
    h = np.arange(1, len(o.future) + 1)
    near = .20 + .25 * np.exp(-h / 14.)

    def predict(cfg, feedback):
        shape = native + _weekday_update(o, logs - native[:o.n], cfg.half_life)
        premium, _ = eb._quarter_profile(o.cal, cal, logs - shape[:o.n], "profile")
        shape[:, 1] += premium
        adjusted = logs - shape[:o.n]
        adjusted[:, 0] -= .65 * (rate - rate[-1])
        path = shape[o.n:].copy()
        for window, mass in ((21, near), (28, .25), (49, .25), (o.n, .50 - near)):
            values = adjusted[-window:][use[-window:]]
            qs = (.5, .5) if window == o.n else (cfg.q_purchase, cfg.q_redeem)
            level = [np.quantile(y, q) for y, q in zip(values.T, qs)]
            path += np.asarray(mass).reshape(-1, 1) * level
        path += _scale(o, raw, logs, cfg, paired=True)[o.n:]
        path[:, 0] += feedback
        return o.result(np.exp(path))

    return predict


def _prepare_sarimax(o):
    raw, capped, _, macro, raw_macro, _ = unified._cap_inputs(o)
    logs = capped - macro[:o.n]
    calendars = [state._state_calendar(o, y) for y in logs.T]
    native = np.column_stack([c[0] for c in calendars])
    use = o.train.report_date.ge(ts.BREAK).to_numpy()
    ordinary = o.ordinary[:o.n][use]
    rare = o.future.eval_slice.isin(["statutory_holiday", "pre_holiday_workday"]).to_numpy()
    if rare.any():
        cutoff = o.train.report_date.iloc[-1]
        event = ts.c2_sarimax_log_exog(o.train, o.future, cutoff)[PREDICTIONS].to_numpy(copy=True)
        if not o.train.is_quarter_end_month.iloc[-1]:
            event[:, 1] *= np.exp(raw_macro[o.n:, 1])

    def predict(cfg, _feedback):
        shape = native + _weekday_update(o, logs - native[:o.n], cfg.half_life)
        anchors = _anchor(o, logs - shape[:o.n], cfg)
        path = []
        for side in range(2):
            calendar = shape[:o.n, side][use]
            observed = logs[use, side]
            clean = ts._clean(observed, calendars[side][2][use] + calendar)
            clean += np.median((observed - clean)[ordinary])
            local = pd.Series(clean - calendar).ewm(halflife=12).mean().to_numpy()
            lag = np.r_[local[0], local[:-1]]
            historical = macro[:o.n, side][use]
            error = ts._sarimax(clean + historical - lag, calendar + historical,
                                shape[o.n:, side] + macro[o.n:, side], True, {})
            path.append(.72 * anchors[side] + .28 * local[-1] + error)
        raw_resid = raw - shape[:o.n] - raw_macro[:o.n]
        cap_resid = logs - shape[:o.n]
        pooled = o.anchor(raw_resid, .48) - o.anchor(cap_resid, .48)
        scale = _scale(o, raw_resid, cap_resid, cfg, pooled=pooled)[o.n:]
        amounts = np.exp(np.column_stack(path) + scale + (raw_macro - macro)[o.n:])
        if rare.any():
            amounts[rare] = event[rare]
        return o.result(amounts)

    return predict


def _prepare(kind, o, ledger):
    if kind in ("tier", "city"):
        return _prepare_cohorts(o, ledger, city=kind == "city")
    return _prepare_a1(o) if kind == "a1" else _prepare_sarimax(o)


def _settled_blocks(o):
    cutoff = o.train.report_date.iloc[-1]
    origins = pd.date_range(periodic.FIRST_INNER_ORIGIN, cutoff - pd.Timedelta(days=14), freq="28D")[-3:]
    for origin in origins:
        n = o.train.report_date.searchsorted(origin, side="right")
        span = 14 * min(2, (o.n - n) // 14)
        yield origin, n, o.train.iloc[n:n + span]


def _inner_paths(kind, o, ledger, cache, settings):
    """Cache only unfed predictions on disjoint, fully settled historical blocks.

    Each cache belongs to one evaluator binding and its immutable input dataset.
    The public entry points create fresh caches by default.
    """
    batches = []
    for origin, n, known in _settled_blocks(o):
        key = (kind, origin, len(known))
        saved = cache.setdefault(key, {})
        missing = [cfg for cfg in settings if cfg not in saved]
        if missing:
            inner = state.Origin(o.train.iloc[:n], known[list(CALENDAR_COLUMNS)], origin)
            predict = _prepare(kind, inner, ledger)
            for cfg in missing:
                saved[cfg] = predict(cfg, np.zeros(len(known)))[PREDICTIONS].to_numpy()
        batches.append((origin, known, saved))
    return batches


def _select(batches):
    scores = {}
    for half in HALF_LIVES:
        cfg = replace(DEFAULT, half_life=half)
        values = []
        for _, known, saved in batches:
            use = known.eval_slice.isin(ORDINARY).to_numpy()
            truth = known[list(TARGETS)].to_numpy()
            values.extend(score_lin(abs(saved[cfg][use] / truth[use] - 1.)) @ WEIGHTS)
        if values:
            scores[half] = float(30 * np.mean(values))
    return max(scores, key=scores.get) if scores else DEFAULT.half_life, scores


def _feedback(o, cfg, batches):
    cutoff = o.train.report_date.iloc[-1]
    numer, mass = np.zeros(2), np.zeros(2)
    for _, known, saved in batches:
        ordinary = known.eval_slice.isin(ORDINARY).to_numpy()
        error = np.log(known[TARGETS[0]].to_numpy() / saved[cfg][:, 0])
        for k in range(len(known) // 14):
            block = slice(k * 14, (k + 1) * 14)
            sample = error[block][ordinary[block]]
            if len(sample) >= 7:
                age = (cutoff - known.report_date.iloc[block.stop - 1]).days
                weight = np.exp2(-age / 28.)
                numer[k] += weight * np.clip(np.median(sample), -.25, .25)
                mass[k] += weight
    pooled = numer.sum() / (mass.sum() + 2)
    offset = (numer + 2 * pooled) / (mass + 2)
    return offset[(np.arange(len(o.future)) >= 14).astype(int)]


def _forecast(kind, train_df, future_df, cutoff_date, *, ledger=None, cache=None, controls=False):
    o = state.Origin(train_df, future_df, cutoff_date)
    cache = {} if cache is None else cache
    candidates = [replace(DEFAULT, half_life=h) for h in HALF_LIVES]
    batches = _inner_paths(kind, o, ledger, cache, candidates)
    half, scores = _select(batches)
    cfg = replace(DEFAULT, half_life=half)
    strength = {"tier": 1., "city": 1., "a1": .5, "sarimax": 0.}[kind]
    predict = _prepare(kind, o, ledger)
    offset = _feedback(o, cfg, batches) if strength else np.zeros(len(o.future))
    result = predict(cfg, strength * offset)
    result.attrs["selection"] = dict(half_life=half, scores=scores, blocks=[
        dict(origin=str(origin.date()), observed_through=str(known.report_date.iloc[-1].date()),
             days=len(known), ordinary_days=int(known.eval_slice.isin(ORDINARY).sum()))
        for origin, known, _ in batches])
    if controls:
        variants = {"native_dow": replace(cfg, half_life=0),
                    "same_eb_180d": replace(cfg, half_life=180),
                    "pooled_whales": replace(cfg, split_whales=False),
                    "parent_quantiles": replace(cfg, q_purchase=PARENT_Q[kind], q_redeem=PARENT_Q[kind])}
        evidence = _inner_paths(kind, o, ledger, cache, variants.values()) if strength else []
        paired = {key: predict(other, strength * _feedback(o, other, evidence) if strength else offset)
                  for key, other in variants.items()}
        if kind == "a1":
            paired.update(no_feedback=predict(cfg, np.zeros_like(offset)), full_feedback=predict(cfg, offset))
        return result, paired
    return result


def w3_f2_tier_fastdow_asymq(train_df, future_df, cutoff_date, *, ledger, **kwargs):
    return _forecast("tier", train_df, future_df, cutoff_date, ledger=ledger, **kwargs)


def w3_a1_eb_fastdow_500k(train_df, future_df, cutoff_date, **kwargs):
    return _forecast("a1", train_df, future_df, cutoff_date, **kwargs)


def w3_c1_sarimax_fastdow_asymq(train_df, future_df, cutoff_date, **kwargs):
    return _forecast("sarimax", train_df, future_df, cutoff_date, **kwargs)


def w3_f1_city_fastdow_asymq(train_df, future_df, cutoff_date, *, ledger, **kwargs):
    return _forecast("city", train_df, future_df, cutoff_date, ledger=ledger, **kwargs)


MODELS = {fn.__name__: fn for fn in (w3_f2_tier_fastdow_asymq, w3_a1_eb_fastdow_500k,
                                     w3_c1_sarimax_fastdow_asymq, w3_f1_city_fastdow_asymq)}
