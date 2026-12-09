"""Round 10 parsimonious, zero-overfit Kalman state-space models (r10_c1, r10_c2).

Combines the exact 60-line zero-overfit local-level + stochastic 7-day seasonal
UnobservedComponents filter from ``r6_statespace_clean`` directly with the clean
low-DOF decoupled periodic decompositions of ``r8_periodic_clean`` (``eb_huber``
and ``pf_log``).

Anti-overfitting invariants (Law of Parsimony):
  - ZERO new hyperparameters or CV-chased constants.
  - Strictly symmetric quantiles ``(0.46, 0.50, 0.54)`` and single 55-day DOW
    prior half-life (matching ``r6_c1_ucm_decoupled_cn``).
  - Full-history disjoint 14-day inner calibration (June NEVER excluded).
  - Strictly causal ``<= cutoff_date`` history and future quarter-end invariance.
"""

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.structural import UnobservedComponents
from threadpoolctl import threadpool_limits

from .r8_periodic_clean import (
    CAPS,
    DAY,
    INNER_START,
    MATURE,
    PRED,
    QUANTILES,
    TARGETS,
    calendar,
    channel_decompose_symmetric,
    destress,
    gate_signal,
    levels_log,
    seasonality,
    smooth_reward,
    stationary_macro_path,
    week_path,
    whale,
    with_witnesses,
)


def weekly_state(t, c, y, monthly_event, factors, ordinary):
    """Exact R6 local-level + stochastic sum-to-zero 7-day Kalman state filter."""
    n = len(t)
    use = t.index >= MATURE
    if use.sum() < 14:
        use = np.ones(n, bool)
    index = np.flatnonzero(use)
    dow = c.dow.to_numpy()
    path = week_path(c, factors)
    terminal = np.empty(2)
    for side in range(2):
        # Missing observations still advance both states. Closures and makeup
        # workdays therefore cannot train the normal Saturday or Sunday state.
        obs = np.log(y[use, side] / monthly_event[:n][use, side])
        obs[~ordinary[:n][use]] = np.nan
        weekly = np.log(factors[:, side])
        resid = obs - weekly[dow[index]]
        center = float(np.nanmedian(resid[:21]))
        diffs = np.diff(resid)
        scale = max(
            0.09,
            1.4826 * float(np.nanmedian(np.abs(diffs - np.nanmedian(diffs)))) / np.sqrt(2.0),
        )
        model = UnobservedComponents(
            obs - center,
            level="local level",
            seasonal=7,
            stochastic_seasonal=True,
        )
        initial = weekly[(dow[index[0]] - np.arange(6)) % 7]
        model.initialize_known(np.r_[0.0, initial], np.diag([0.35 ** 2] + [0.09 ** 2] * 6))
        model.loglikelihood_burn = 0
        grid = [
            scale ** 2 * np.array([1.0, lv, wk])
            for lv in (0.012, 0.06)
            for wk in (0.0007, 0.0025, 0.008)
        ]
        params = max(grid, key=model.loglike)
        fit = model.filter(params, cov_type="none")
        ahead = np.asarray(fit.forecast(7))
        terminal[side] = float(np.exp(center + ahead.mean()))
        last_week = np.empty(7)
        last_week[(dow[n] + np.arange(7)) % 7] = np.exp(ahead - ahead.mean())
        fc_path = week_path(c.iloc[n:], last_week[:, None])[:, 0]
        # Shrink noisy terminal weekday deviations toward their pooled weekly prior.
        w = np.exp2(-np.arange(len(obs) - 1, -1, -1) / 55.0) * ordinary[index]
        effective_days_per_weekday = (w.sum() ** 2) / (w @ w) / 7.0
        prior_variance = params[0] / max(float(effective_days_per_weekday), 1.0)
        variance = float(fit.predicted_state_cov[1, 1, -1])
        gain = prior_variance / (prior_variance + variance)
        path[n:, side] *= (fc_path / path[n:, side]) ** gain
        ok = ordinary[index]
        state_week = np.exp(fit.predicted_state[1, :len(obs)][ok])
        historical_gain = prior_variance / (
            prior_variance + fit.predicted_state_cov[1, 1, :len(obs)][ok]
        )
        path[index[ok], side] *= (state_week / path[index[ok], side]) ** historical_gain
    return path, terminal


def candidates_ucm(t, future, mode, half=55.0):
    """Decoupled R8 periodic backbone augmented with R6 stochastic Kalman state."""
    n, h = len(t), len(future)
    c = pd.concat([calendar(t.index), calendar(future, future=True)])
    cap = t[CAPS].to_numpy(float)
    y = destress(t, c.iloc[:n], cap)
    _, monthly_event, factors, ordinary = seasonality(t, c, cap, half, mode=mode)
    week, filtered = weekly_state(t, c, cap, monthly_event, factors, ordinary)
    filtered[1] *= float(np.median(y[-14:, 1] / cap[-14:, 1]))
    shape = week * monthly_event
    restore = whale(t, c, ordinary)
    age = (t.index[-1] - t.index).days.to_numpy()
    valid = ordinary[:n] & (t.index >= MATURE)
    if not valid.any():
        valid = ordinary[:n]
    raw = t[TARGETS].to_numpy(float)
    innovation = np.clip(raw / cap / restore[:n], 0.70, 1.35)
    adj = y / shape[:n] * innovation
    adj[:, 1] *= np.clip(t.tBalance.iat[-1] / t.yBalance.to_numpy(float).clip(1.0), 0.5, 2.0) ** 0.40
    lv = levels_log(np.log(adj), age, valid)
    lv = (lv ** 0.85) * (filtered[None, :] ** 0.15)
    projection = shape[n:] * restore[n:]
    pred = lv[:, None, :] * projection

    maturity = float(np.clip(((t.index[-1] - MATURE).days - 28.0) / 35.0, 0.0, 1.0))
    if mode == "eb_huber" and maturity > 0.0:
        p_ch, r_ch = channel_decompose_symmetric(t, c, cap, monthly_event, ordinary, age, valid, half)
        w_p, w_r = 0.40 * maturity, 0.50 * maturity
        pred[:, :, 0] = (pred[:, :, 0] ** (1.0 - w_p)) * (p_ch ** w_p)
        pred[:, :, 1] = (pred[:, :, 1] ** (1.0 - w_r)) * (r_ch ** w_r)

    # Reconcile direct funding with independently measured net subscriptions.
    net = t.total_purchase_amt.to_numpy(float) - t.total_redeem_amt.to_numpy(float) * y[:, 1] / cap[:, 1]
    net_est = np.average([net[-k:].mean() for k in (7, 21, 35)], weights=(0.50, 0.33, 0.17))
    net_est *= 14.0 * (-np.expm1(-h / 14.0)) / h
    recent = adj[valid & (age < 14), 0]
    previous = adj[valid & (age >= 14) & (age < 42), 0]
    if len(recent) >= 4 and len(previous) >= 4:
        trend = np.clip(np.median(recent) / np.median(previous), 0.72, 1.32)
        pred[:, :, 0] *= trend ** 0.50
    mean = pred.mean(axis=1)
    cash_days = (age >= 14) & (age < 60) & valid
    older = np.median(adj[cash_days, 1]) if cash_days.any() else lv[1, 1]
    cash_r = np.sqrt(mean[:, 1] * older * projection[:, 1].mean())
    p_cash = np.clip((cash_r + net_est) / mean[:, 0], 0.63, 1.45)
    pred[:, :, 0] *= p_cash[:, None] ** 0.48

    # Settled-balance acceleration impulse on ordinary workdays.
    stock = t.tBalance.to_numpy(float)
    last, mid, old = stock[-7:].mean(), stock[-21:-14].mean(), stock[-49:-42].mean()
    acceleration = np.log(last / mid) - 0.5 * np.log(mid / old)
    impulse = np.clip(acceleration, -0.09, 0.09) * maturity
    work = c.eval_slice.iloc[n:].eq("normal_workday").to_numpy()[:, None]
    pred *= np.exp(work * impulse * np.array([1.0, -0.55]))

    if mode == "pf_log":
        pred *= stationary_macro_path(t, h)[None, :, :]

    # Clean, continuity-audited incremental category4 Redeem lift (zero Purchase diff).
    retention = np.select([c.holiday, c.work], [0.73, 1.0], default=0.90)
    lift = np.zeros((len(QUANTILES), h))
    if gate_signal(t):
        retail_c4 = t.category4.to_numpy(float) / retention[:n]
        baseline = retail_c4[-98:-14].mean()
        gross = max(0.0, retail_c4[-7:].mean() - baseline)
        absorbed_days = np.maximum(0.0, retail_c4 - baseline) * (age < 14) * retention[:n]
        clean = adj.copy()
        clean[:, 1] *= np.clip(1.0 - absorbed_days / t.total_redeem_amt.to_numpy(float), 0.30, 1.0)
        embedded = (levels_log(np.log(adj), age, valid) - levels_log(np.log(clean), age, valid))[:, 1]
        embedded *= np.mean(projection[:, 1] / retention[n:])
        remainder = np.clip(0.80 * (gross - embedded), 0.0, 0.07 * t.total_redeem_amt.tail(56).mean())
        lift = remainder[:, None] * retention[n:]
    return pred, lift


def calibrated_ucm(t, dates, mode):
    """Full-history disjoint-fortnight inner calibration (June never excluded)."""
    halves = (55.0,)
    utility = np.zeros((len(halves), len(QUANTILES), 2))
    origins, residuals = [], []
    for end in pd.date_range(INNER_START, t.index[-1] - 14 * DAY, freq="14D"):
        val = t.loc[end + DAY:end + 14 * DAY]
        if len(val) != 14 or end not in t.index:
            continue
        origins.append(end.date().isoformat())
        for i, half in enumerate(halves):
            future = pd.date_range(end + DAY, periods=30)
            pred, lift = candidates_ucm(t.loc[:end], future, mode, half)
            pred[:, :, 1] += lift
            ratio = pred[:, :len(val)] / val[TARGETS].to_numpy(float)
            utility[i] += smooth_reward(ratio - 1.0).mean(axis=1)
            residuals.append(pd.DataFrame(ratio[1], index=val.index))

    prior = np.array([[0.22, 0.56, 0.22]])
    weight = prior[:, :, None] * np.exp((utility - utility.max(axis=(0, 1))) * 18.0 / (len(origins) + 2.0))
    weight /= weight.sum(axis=(0, 1))

    base, add = np.zeros((len(dates), 2)), np.zeros(len(dates))
    for w, half in zip(weight, halves, strict=True):
        pred, lift = candidates_ucm(t, dates, mode, half)
        base += np.sum(pred * w[:, None, :], axis=0)
        add += w[:, 1] @ lift

    adjustment = np.ones_like(base)
    if residuals:
        ratios = pd.concat(residuals)
        grid = np.linspace(-0.060, 0.060, 25)
        observed = ratios.to_numpy()

        def posterior(sample, prior_p):
            u = smooth_reward(np.exp(grid[:, None, None]) * sample - 1.0).sum(axis=1)
            u -= prior_p * (grid[:, None] / 0.06) ** 2
            prob = np.exp(2.0 * (u - u.max(axis=0)))
            return np.exp(grid @ prob / prob.sum(axis=0))

        global_scale = posterior(observed, 1.5)
        centered = np.concatenate([x.to_numpy() / x.median().to_numpy() for x in residuals])
        hc, fc = calendar(ratios.index), calendar(dates, future=True)
        offset = np.ones((7, 2))
        for dow in range(7):
            use = hc.dow.eq(dow) & hc.eval_slice.str.startswith("normal")
            if use.any():
                offset[dow] = posterior(centered[use], 0.65)
        offset /= np.exp(np.log(offset).mean(axis=0))
        adjustment *= global_scale ** 0.35
        normal = fc.eval_slice.str.startswith("normal")
        adjustment[normal] *= offset[fc.dow[normal]] ** 0.50
        base *= adjustment

    return base, add, dict(
        inner_origins=origins,
        dow_half_days=list(halves),
        quantiles=list(QUANTILES),
        weights=weight.tolist(),
        calibration_mean=adjustment.mean(axis=0).tolist(),
    )


@threadpool_limits.wrap(limits=1)
def forecast_ucm(train_df, future_df, cutoff_date, mode, *, gate=True):
    cutoff = pd.Timestamp(cutoff_date)
    date = pd.to_datetime(train_df.report_date)
    prefix = date <= cutoff
    t = train_df.loc[prefix].set_index(date[prefix]).sort_index()
    dates = pd.DatetimeIndex(pd.to_datetime(future_df.report_date))
    if (
        not len(t)
        or t.index[-1] != cutoff
        or not t.index.is_unique
        or not t.index.equals(pd.date_range(t.index[0], cutoff))
        or dates.empty
        or not dates.equals(pd.date_range(cutoff + DAY, periods=len(dates)))
    ):
        raise ValueError("Expected consecutive daily history and a fixed-origin future calendar")
    t = with_witnesses(t)
    base, add, audit = calibrated_ucm(t, dates, mode)
    if gate:
        base[:, 1] += add
    result = pd.DataFrame(base, columns=PRED)
    result.insert(0, "report_date", dates)
    result.attrs.update(audit, redeem_break_gate=gate_signal(t))
    return result


def r10_c1_ucm_clean_eb_cn(train_df, future_df, cutoff_date):
    return forecast_ucm(train_df, future_df, cutoff_date, "eb_huber")


MODELS = {
    r10_c1_ucm_clean_eb_cn.__name__: r10_c1_ucm_clean_eb_cn,
}
