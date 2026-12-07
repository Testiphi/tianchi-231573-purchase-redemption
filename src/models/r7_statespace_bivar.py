"""Kalman local-level + stochastic_seasonal=7 state space with bivariate VAR(1) dynamics."""

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.structural import UnobservedComponents

from .r7_decoupled_periodic_v2 import MATURE, forecast, week_path


def weekly_state(t, c, cap, monthly_event, factors, ordinary):
    """UnobservedComponents local-level + stochastic weekly state.

    Masks non-ordinary days on both targets and mature quarter-end bank-run days
    (dom >= 13) on Redeem so the stochastic seasonal state tracks smooth drift
    without June shock distortion.
    """
    n = len(t)
    use = t.index >= MATURE
    if use.sum() < 14:
        use = np.ones(n, bool)
    index = np.flatnonzero(use)
    dow = c.dow.to_numpy()
    path = week_path(c, factors, False)
    terminal = np.empty(2)
    q_shock = (t.index >= MATURE) & c.is_quarter_end_month.to_numpy()[:n] & (c.dom.to_numpy()[:n] >= 13)

    for side, g_scale in ((0, 0.20), (1, 1.00)):
        obs = np.log(cap[use, side] / monthly_event[:n][use, side])
        mask_out = ~ordinary[:n][use]
        if side == 1:
            mask_out = mask_out | q_shock[use]
        obs[mask_out] = np.nan
        if np.isfinite(obs).sum() < 10:
            obs = np.log(cap[use, side] / monthly_event[:n][use, side])
            mask_out = ~ordinary[:n][use]
            obs[mask_out] = np.nan

        weekly = np.log(factors[:, side])
        resid = obs - weekly[dow[index]]
        center = np.nanmedian(resid[:21]) if np.isfinite(resid[:21]).any() else np.nanmedian(resid)
        diffs = np.diff(resid)
        scale = max(0.09, 1.4826 * np.nanmedian(np.abs(diffs - np.nanmedian(diffs))) / np.sqrt(2.))

        model = UnobservedComponents(
            obs - center, level="local level", seasonal=7, stochastic_seasonal=True
        )
        initial = weekly[(dow[index[0]] - np.arange(6)) % 7]
        model.initialize_known(np.r_[0., initial], np.diag([0.35 ** 2] + [0.09 ** 2] * 6))
        model.loglikelihood_burn = 0
        grid = [
            scale ** 2 * np.array([1., lv, wk])
            for lv in (0.012, 0.06)
            for wk in (0.0007, 0.0025, 0.008)
        ]
        params = max(grid, key=model.loglike)
        fit = model.filter(params, cov_type="none")

        ahead = np.asarray(fit.forecast(7))
        terminal[side] = np.exp(center + ahead.mean())
        last_week = np.empty(7)
        last_week[(dow[n] + np.arange(7)) % 7] = np.exp(ahead - ahead.mean())
        fc_wk = week_path(c.iloc[n:], last_week[:, None], False)[:, 0]

        w = np.exp2(-np.arange(len(obs) - 1, -1, -1) / 55.) * (~mask_out)
        eff_days = w.sum() ** 2 / max(w @ w, 1.e-9) / 7.
        prior_var = params[0] / max(eff_days, 1.)
        var = fit.predicted_state_cov[1, 1, -1]
        gain = g_scale * prior_var / (prior_var + var)
        path[n:, side] *= (fc_wk / path[n:, side]) ** gain

        ok = ~mask_out
        state_week = np.exp(fit.predicted_state[1, :len(obs)][ok])
        h_gain = g_scale * prior_var / (prior_var + fit.predicted_state_cov[1, 1, :len(obs)][ok])
        path[index[ok], side] *= (state_week / path[index[ok], side]) ** h_gain
    return path, terminal


def bivariate_var1(t, adj, valid, ordinary, h):
    """Ridge-regularized 2x2 Bivariate VAR(1) on (log_P_resid, log_R_resid) over h=1..7.

    Captures P(t)->P(t+1), R(t)->R(t+1), and cross-flow P(t)->R(t+1) strictly on
    mature non-June consecutive ordinary days up to cutoff_date.
    """
    n = len(t)
    out = np.zeros((h, 2))
    if not (ordinary[n - 1] and t.index[-1].month != 6):
        return out
    log_adj = np.log(adj)
    ok = valid & (t.index.month != 6)
    base_loc = (
        pd.DataFrame(log_adj, index=t.index)
        .where(pd.Series(ok, index=t.index), axis=0)
        .rolling(28, min_periods=7)
        .median()
        .shift(1)
        .ffill()
        .bfill()
        .to_numpy()
    )
    res = np.clip(log_adj - base_loc, -0.35, 0.35)
    pair = ok[:-1] & ok[1:]
    if pair.sum() < 15:
        return out
    x = res[:-1][pair]
    y = res[1:][pair]
    x = x - x.mean(axis=0)
    y = y - y.mean(axis=0)
    a_mat = np.linalg.solve(x.T @ x + 0.40 * np.eye(2), x.T @ y)
    radius = float(np.max(np.abs(np.linalg.eigvals(a_mat))))
    if radius > 0.65:
        a_mat *= 0.65 / radius
    cur = np.clip(res[-1], -0.25, 0.25)
    scale = np.array([0.35, 0.90])
    for step in range(min(h, 7)):
        cur = cur @ a_mat
        out[step] = scale * cur
    return out


def r7_c1_bivariate_ucm_var_cn(train_df, future_df, cutoff_date):
    return forecast(train_df, future_df, cutoff_date, "ucm", weekly_state, bivariate_var1)


MODELS = {r7_c1_bivariate_ucm_var_cn.__name__: r7_c1_bivariate_ucm_var_cn}
