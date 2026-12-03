"""Wave 3.5A fixed-origin forecasts. Model levels, component ledgers and outputs use fen."""

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from src.calendar_cn import CALENDAR_COLUMNS
from src.cv import PREDICTIONS
from src.data import TARGETS
from src.models import family_a_periodic as periodic
from src.models import family_c_stat_ts as ts
from src.models import wave2_super_periodic as eb
from src.models import wave2_super_ts_micro as state
from src.models import wave25_unified_champions as unified
from src.models import wave3_adaptive_dow as w17


@dataclass(frozen=True)
class Settings:
    half_life: int = 0       # -1 uses W17's settled-block selector
    dow_weight: float = 1.
    split_whales: bool = True
    q_purchase: float = .51
    q_redeem: float = .45
    weekend_only: bool = False
    select_native: bool = False
    weekend_dow_only: bool = False
    residual_dow: bool = False
    sunday_r_monday_p: bool = False


NATIVE = Settings()
MILD = Settings(65, .5)
SLOW = Settings(180)
FAST = Settings(-1)
POOLED = replace(FAST, split_whales=False)
SYMMETRIC = replace(NATIVE, q_purchase=.48, q_redeem=.48)
CANDIDATES = {
    "a1": {"native": NATIVE, "quarter_65": replace(MILD, dow_weight=.25), "half_65": MILD, "fast": FAST,
           "native_weekend_split": replace(NATIVE, weekend_only=True),
           "settled_native_or_quarter": replace(MILD, dow_weight=.25, select_native=True),
           "weekend_half_65": replace(MILD, weekend_dow_only=True),
           "residual_half_65": replace(MILD, residual_dow=True),
           "residual_quarter_65": replace(MILD, residual_dow=True, dow_weight=.25),
           "sun_r_mon_p_half_65": replace(MILD, residual_dow=True, sunday_r_monday_p=True)},
    "tier": {"native": NATIVE, "quarter_65": replace(MILD, dow_weight=.25), "half_65": MILD, "fast": FAST},
    "city": {"same_eb_180d": SLOW, "native": NATIVE, "half_65": MILD, "fast": FAST,
             "native_mild_q": replace(NATIVE, q_purchase=.50, q_redeem=.47),
             "slow_mild_q": replace(SLOW, q_purchase=.50, q_redeem=.47),
             "native_weekend_split": replace(NATIVE, weekend_only=True),
             "slow_weekend_split": replace(SLOW, weekend_only=True),
             "slow_weekend_mild_q": replace(SLOW, weekend_only=True, q_purchase=.50, q_redeem=.47)},
    "sarimax": {"w17_pooled": POOLED, "pooled_65": replace(POOLED, half_life=65),
                "pooled_half_65": replace(MILD, split_whales=False),
                "pooled_native": replace(NATIVE, split_whales=False), "fast_split": FAST,
                "pooled_fast_mild_q": replace(POOLED, q_purchase=.50, q_redeem=.47),
                "pooled_half_mild_q": replace(MILD, split_whales=False, q_purchase=.50, q_redeem=.47)},
    "gam": {"split_asym": NATIVE, "split_mild_q": replace(NATIVE, q_purchase=.50, q_redeem=.47),
            "split_parent_q": SYMMETRIC, "pooled_asym": replace(NATIVE, split_whales=False),
            "weekend_mild_q": replace(NATIVE, weekend_only=True, q_purchase=.50, q_redeem=.47),
            "split_parent_redeem_q": replace(NATIVE, q_redeem=.48),
            "split_near_median": replace(NATIVE, q_redeem=.49),
            "split_median_redeem": replace(NATIVE, q_redeem=.5)},
}
SELECTED = dict(a1="sun_r_mon_p_half_65", tier="quarter_65", city="slow_weekend_mild_q",
                sarimax="pooled_fast_mild_q", gam="split_median_redeem")


def holiday_evidence(train_panel, cutoff):
    """Ratios of raw flows to the median of ordinary workdays in [t-28d, t)."""
    train = train_panel.loc[train_panel.report_date <= pd.Timestamp(cutoff)].sort_values("report_date")
    ordinary = train.eval_slice.eq("normal_workday")
    groups = {"short1": [], "long1": [], "trading_long2": []}
    records, matched_short = [], []
    for row in train.loc[train.is_pre_holiday_workday_1 | train.is_pre_long_holiday_2].itertuples():
        if row.is_pre_long_holiday_2 and (row.is_makeup_workday or not row.is_workday):
            continue
        event = "long1" if row.is_pre_long_holiday_1 else (
            "trading_long2" if row.is_pre_long_holiday_2 else "short1")
        t = row.report_date
        prior = train.loc[ordinary & (train.report_date >= t - pd.Timedelta(days=28))
                          & (train.report_date < t)]
        if prior.empty:
            continue
        base = prior[list(TARGETS)].median().to_numpy()
        actual = np.array([getattr(row, target) for target in TARGETS])
        ratio = actual / base
        groups[event].append(np.log(ratio))
        matched = prior.loc[prior.dow == row.dow] if event == "short1" else prior.iloc[:0]
        if len(matched):
            matched_short.append(np.log(actual / matched[list(TARGETS)].median().to_numpy()))
        records.append(dict(event=event, date=str(t.date()), month_end=bool(row.is_month_end), actual_fen=actual.tolist(),
                            median_fen=base.tolist(), ratios=ratio.tolist(),
                            matched_dates=matched.report_date.dt.strftime("%Y-%m-%d").tolist(),
                            matched_short_log=matched_short[-1].tolist() if len(matched) else None,
                            reference_dates=prior.report_date.dt.strftime("%Y-%m-%d").tolist()))

    def mean(key):
        return np.mean(groups[key], axis=0) if groups[key] else np.zeros(2)

    n1, n2 = len(groups["long1"]), len(groups["trading_long2"])
    delta = np.clip(n1 / (n1 + 3.) * (mean("long1") - mean("short1")), -.35, 0.)
    bump = np.clip(n2 / (n2 + 8.) * mean("trading_long2")[0], 0., np.log(1.12))
    # The native counterfactual already contains Tuesday vs Friday seasonality.
    # Estimate its ordinary three-day departure multiplier on matched weekdays.
    # A within-month-end (or non-month-end) estimate borrows three short events
    # from all month positions. Keep the parent estimate without local support.
    short_base = np.sum(matched_short, axis=0) / (len(matched_short) + 1.) if matched_short else np.zeros(2)
    by_edge = {}
    for edge in (False, True):
        local = [r["matched_short_log"] for r in records if r["matched_short_log"] is not None and r["month_end"] == edge]
        if local:
            by_edge[str(edge)] = ((np.sum(local, axis=0) + 3 * short_base) / (len(local) + 3)).tolist()
    return dict(long1_log=delta.tolist(), long2_log=[float(bump), 0.], tau1=3., tau2=8.,
                ordinary_log=mean("short1").tolist(), matched_short_base_log=short_base.tolist(),
                short_base_by_edge=by_edge, n1=n1, n2=n2, events=records)


def _setup(train, future, cutoff):
    o = state.Origin(train, future, cutoff)
    evidence = holiday_evidence(o.train, cutoff)
    one = o.future.is_pre_long_holiday_1.to_numpy()
    two = (o.future.is_pre_long_holiday_2 & o.future.is_workday & ~o.future.is_makeup_workday).to_numpy()
    factors = np.ones((len(o.future), 2))
    factors[one] = np.exp(evidence["long1_log"])
    factors[two] = np.exp(evidence["long2_log"])

    # Gate the actual exogenous profile at its source, including historical offsets.
    # For a long departure, start at the native same-date workday prediction.
    # At h=1 the ordinary three-day effect above replaces the parent's mixed
    # short/long departure coefficient. At h=2 there is only the purchase bump.
    gate_off = o.cal.is_statutory_holiday | o.cal.is_pre_long_holiday_1
    o.cal.loc[gate_off, "is_quarter_end_month"] = False
    o.quarter[gate_off] = 0.
    is_long1 = o.cal.report_date.isin(o.future.report_date[one])
    o.cal.loc[is_long1, "is_pre_long_holiday_1"] = False
    # If no analogous short departure exists for this month position, retain
    # the native ordinary-short prediction and apply just the long increment.
    target1 = np.zeros(len(o.cal), dtype=bool)
    for edge in (False, True):
        base = evidence["short_base_by_edge"].get(str(edge))
        if base is not None:
            use = one & (o.future.is_month_end.to_numpy() == edge)
            factors[use] *= np.exp(base)
            target1[o.n:] |= use
    o.cal.loc[target1, "is_pre_holiday_workday_1"] = False
    dates2 = o.future.report_date[two]
    target2 = o.cal.report_date.isin(dates2)
    o.cal.loc[target2, ["is_pre_long_holiday_2", "is_pre_holiday_workday_2"]] = False
    o.cal.loc[target1 | target2, "eval_slice"] = "normal_workday"
    o.ordinary = o.ordinary | (target1 | target2).to_numpy()
    o.future = o.cal.iloc[o.n:].reset_index(drop=True)
    # Before the March break, the latest eight observed weeks supply the local level.
    # Native EB/GAM calendar regressions still have the full historical panel.
    if not (o.ordinary[:o.n] & o.mature[:o.n]).any():
        o.mature = (o.cal.report_date > pd.Timestamp(cutoff) - pd.Timedelta(days=56)).to_numpy()
        # Cold-start event regressions have no mature analogues. Identify their
        # ordinary departure term using only historical short holidays.
        historical_long = o.train.is_pre_long_holiday_1
        o.train.loc[historical_long, "is_pre_holiday_workday_1"] = False
        o.cal.loc[o.cal.report_date.isin(o.train.report_date[historical_long]), "is_pre_holiday_workday_1"] = False
    return o, factors, evidence


def _dow(o, values, cfg):
    update = cfg.dow_weight * w17._weekday_update(o, values, cfg.half_life)
    if cfg.weekend_dow_only:
        update[o.dow < 5] = 0.
    if cfg.sunday_r_monday_p:
        update[o.dow != 0, 0] = 0.
        update[o.dow != 6, 1] = 0.
    return update


def _scale(o, raw, capped, cfg, **kwargs):
    scale = w17._scale(o, raw, capped, cfg, **kwargs)
    if cfg.weekend_only:
        weekday = o.dow < 5
        pooled = w17._scale(o, raw, capped, replace(cfg, split_whales=False), **kwargs)
        scale[weekday] = pooled[weekday]
    return scale


def _eb(o):
    cal = periodic._Calendar(o.cal)
    raw, logs = w17._logs(o.train, list(TARGETS)), w17._logs(o.train, w17.CAPS)
    native = eb._holiday_calendar(o.cal, cal, logs, periodic._eb_shape(cal, logs, len(o.cal), 0))
    rate = np.log(o.train.mfd_7daily_yield).rolling(7, min_periods=1).median().to_numpy()
    use = o.mature[:o.n] & cal.normal[:o.n]
    near = .20 + .25 * np.exp(-np.arange(1, len(o.future) + 1) / 14.)

    def predict(cfg, feedback, factors):
        update = _dow(o, logs - native[:o.n], cfg)
        # Paired EB control: update only the weekday residual at forecast time,
        # preserving the native anchor and quarter premiums throughout the fit.
        shape = native.copy() if cfg.residual_dow else native + update
        premium, _ = eb._quarter_profile(o.cal, cal, logs - shape[:o.n], "profile")
        shape[:, 1] += premium
        adjusted = logs - shape[:o.n]
        adjusted[:, 0] -= .65 * (rate - rate[-1])
        path = shape[o.n:].copy()
        if cfg.residual_dow:
            path += update[o.n:]
        for window, mass in ((21, near), (28, .25), (49, .25), (o.n, .5 - near)):
            values = adjusted[-window:][use[-window:]]
            qs = (.5, .5) if window == o.n else (cfg.q_purchase, cfg.q_redeem)
            level = [np.quantile(y, q) for y, q in zip(values.T, qs)]
            path += np.asarray(mass).reshape(-1, 1) * level
        path += _scale(o, raw, logs, cfg, paired=True)[o.n:]
        path[:, 0] += feedback
        return o.result(np.exp(path) * factors)
    return predict


def _cohorts(o, ledger, city):
    groups, portfolio = w17._city_groups(o, ledger) if city else w17._tier_groups(o, ledger)
    def predict(cfg, feedback, factors):
        paths, residuals = [], []
        if city:
            shape = portfolio.shape + _dow(o, portfolio.capped - portfolio.shape[:o.n], cfg)
            pooled = _scale(o, portfolio.raw - shape[:o.n], portfolio.capped - shape[:o.n], cfg)
        for g in groups:
            shape = g.shape + _dow(o, g.capped - g.shape[:o.n], cfg)
            capped, raw = g.capped - shape[:o.n], g.raw - shape[:o.n]
            scale = np.zeros_like(shape)
            if city or g.key == 3:
                scale = _scale(o, raw, capped, cfg)
                if city:
                    scale = (g.whale_mass * scale + 7 * pooled) / (g.whale_mass + 7)
            paths.append(np.exp(w17._anchor(o, capped, cfg) + shape[o.n:] + scale[o.n:]))
            residuals.append(raw - scale[:o.n])
        paths = np.stack(paths, axis=1) * state._sum_calibration(o, residuals, [g.values for g in groups])
        paths[:, :, 0] *= np.exp(feedback[:, None])
        paths *= factors[:, None, :]
        details = {}
        if not city:
            openings = w17._migrate(paths, *portfolio)
            details = {f"tier{k}_opening": openings[:, k] for k in range(4)}
        for i, g in enumerate(groups):
            key = f"city_{g.key}" if city else f"tier{g.key}"
            details.update({f"{key}_{s}": paths[:, i, j] for j, s in enumerate(state.SIDES)})
        return o.result(paths.sum(axis=1), details)
    return predict


def _sarimax(o):
    raw, capped, _, macro, raw_macro, _ = unified._cap_inputs(o)
    logs = capped - macro[:o.n]
    calendars = [state._state_calendar(o, y) for y in logs.T]
    native = np.column_stack([c[0] for c in calendars])
    use = o.train.report_date.ge(ts.BREAK).to_numpy()
    mature = use.sum() >= 14
    if not mature:
        use = o.mature[:o.n]
    ordinary = o.ordinary[:o.n][use]
    rare = o.future.eval_slice.isin(["statutory_holiday", "pre_holiday_workday"]).to_numpy()
    # The C2 rare-day model requires two post-break weeks. The January origin
    # instead uses the same capped SARIMAX with its current-regime calendar.
    if rare.any() and mature:
        event = ts.c2_sarimax_log_exog(o.train, o.future, o.train.report_date.iloc[-1])[PREDICTIONS].to_numpy(copy=True)
        if not o.train.is_quarter_end_month.iloc[-1]:
            event[:, 1] *= np.exp(raw_macro[o.n:, 1])

    def predict(cfg, feedback, factors):
        shape = native + _dow(o, logs - native[:o.n], cfg)
        anchors = w17._anchor(o, logs - shape[:o.n], cfg)
        path = []
        for side in range(2):
            calendar = shape[:o.n, side][use]
            observed = logs[use, side]
            clean = ts._clean(observed, calendars[side][2][use] + calendar)
            clean += np.median((observed - clean)[ordinary])
            local = pd.Series(clean - calendar).ewm(halflife=12).mean().to_numpy()
            historical = macro[:o.n, side][use]
            err = ts._sarimax(clean + historical - np.r_[local[0], local[:-1]], calendar + historical,
                              shape[o.n:, side] + macro[o.n:, side], True, {})
            path.append(.72 * anchors[side] + .28 * local[-1] + err)
        resid = raw - shape[:o.n] - raw_macro[:o.n]
        cap = logs - shape[:o.n]
        pooled = o.anchor(resid, .48) - o.anchor(cap, .48)
        scale = w17._scale(o, resid, cap, cfg, pooled=pooled)[o.n:]
        amounts = np.exp(np.column_stack(path) + scale + (raw_macro - macro)[o.n:])
        if rare.any() and mature:
            amounts[rare] = event[rare]
        return o.result(amounts * factors)
    return predict


def _gam(o):
    raw, capped = w17._logs(o.train, list(TARGETS)), w17._logs(o.train, w17.CAPS)
    cal = periodic._Calendar(o.cal)
    pooled, _ = eb._quarter_profile(o.cal, cal, capped, "workday")
    initial = o.macro((.95, .08), pooled)
    shape = unified._gam_shape(o, capped - initial[:o.n])
    premium, _ = eb._quarter_profile(o.cal, cal, capped - shape[:o.n], "profile")
    macro = o.macro((.95, .08), premium)
    adjusted = capped - macro[:o.n] - shape[:o.n]
    def predict(cfg, feedback, factors):
        scale = _scale(o, raw, capped, cfg, paired=True)[o.n:]
        path = w17._anchor(o, adjusted, cfg) + shape[o.n:] + macro[o.n:] + scale
        path[:, 0] += feedback
        return o.result(np.exp(path) * factors)
    return predict


def _prepare(kind, o, ledger):
    if kind in ("city", "tier"):
        return _cohorts(o, ledger, kind == "city")
    return {"a1": _eb, "sarimax": _sarimax, "gam": _gam}[kind](o)


def forecasts(kind, train, future, cutoff, configs, *, ledger=None, cache=None,
              adjust_long1=True, adjust_long2=True):
    """An optional cache is private to one immutable data/ledger binding."""
    o, factors, evidence = _setup(train, future, cutoff)
    cache = {} if cache is None else cache
    if not adjust_long1:
        dates = future.loc[future.is_pre_long_holiday_1, "report_date"]
        factors[o.future.report_date.isin(dates)] /= np.exp(evidence["long1_log"])
    if not adjust_long2:
        dates = future.loc[future.is_pre_long_holiday_2 & ~future.is_makeup_workday, "report_date"]
        factors[o.future.report_date.isin(dates)] = 1.
    strength = {"tier": 1., "city": 1., "a1": .5, "sarimax": 0., "gam": 1.}[kind]
    select_fast = any(cfg.half_life == -1 for cfg in configs)
    selectors = [replace(NATIVE, half_life=h) for h in w17.HALF_LIVES] if select_fast else []
    needed = set(selectors)
    if strength:
        for cfg in configs:
            needed.update([replace(cfg, half_life=h) for h in w17.HALF_LIVES] if cfg.half_life == -1 else [cfg])
    if any(cfg.select_native for cfg in configs):
        needed.add(NATIVE)
    batches = []
    for origin, n, known in w17._settled_blocks(o):
        saved = cache.setdefault((kind, origin, len(known)), {})
        missing = needed - saved.keys()
        if missing:
            inner, adjust, _ = _setup(o.train.iloc[:n], known[list(CALENDAR_COLUMNS)], origin)
            predict = _prepare(kind, inner, ledger)
            for cfg in missing:
                saved[cfg] = predict(cfg, np.zeros(len(known)), adjust)[PREDICTIONS].to_numpy()
        batches.append((origin, known, saved))
    if select_fast:
        # W17 selected fast DOW under the split-whale specification, then ran
        # its pooled-whale control at that same half-life.
        half, _ = w17._select([(d, k, {replace(w17.DEFAULT, half_life=c.half_life): v[c]
                                       for c in selectors}) for d, k, v in batches])
    predict = _prepare(kind, o, ledger)
    results = {}
    for config in configs:
        cfg = replace(config, half_life=half) if config.half_life == -1 else config
        if cfg.select_native:
            advantage = 0.
            for _, known, saved in batches:
                use = known.eval_slice.isin(w17.ORDINARY).to_numpy()
                actual = known.loc[use, list(TARGETS)].to_numpy()
                score = lambda c: w17.score_lin(abs(saved[c][use] / actual - 1)) @ w17.WEIGHTS
                advantage += np.sum(score(cfg) - score(NATIVE))
            if advantage <= 0:
                cfg = NATIVE
        offset = strength * w17._feedback(o, cfg, batches) if strength else np.zeros(len(o.future))
        result = predict(cfg, offset, factors)
        result.attrs.update(holiday_evidence=evidence, half_life=cfg.half_life, dow_weight=cfg.dow_weight)
        results[config] = result
    return results


def _forecast(kind, train, future, cutoff, **kwargs):
    cfg = CANDIDATES[kind][SELECTED[kind]]
    return forecasts(kind, train, future, cutoff, [cfg], **kwargs)[cfg]


def w35_a1_eb_half_fb_500k(train_df, future_df, cutoff_date, **kwargs):
    return _forecast("a1", train_df, future_df, cutoff_date, **kwargs)


def w35_f2_tier_prelong_champ(train_df, future_df, cutoff_date, *, ledger, **kwargs):
    return _forecast("tier", train_df, future_df, cutoff_date, ledger=ledger, **kwargs)


def w35_f1_city_prelong_champ(train_df, future_df, cutoff_date, *, ledger, **kwargs):
    return _forecast("city", train_df, future_df, cutoff_date, ledger=ledger, **kwargs)


def w35_c1_sarimax_prelong_champ(train_df, future_df, cutoff_date, **kwargs):
    return _forecast("sarimax", train_df, future_df, cutoff_date, **kwargs)


def w35_e1_gam_prelong_champ(train_df, future_df, cutoff_date, **kwargs):
    return _forecast("gam", train_df, future_df, cutoff_date, **kwargs)


MODELS_BY_KIND = {"a1": w35_a1_eb_half_fb_500k, "tier": w35_f2_tier_prelong_champ,
                  "city": w35_f1_city_prelong_champ, "sarimax": w35_c1_sarimax_prelong_champ,
                  "gam": w35_e1_gam_prelong_champ}
MODELS = {fn.__name__: fn for fn in MODELS_BY_KIND.values()}
