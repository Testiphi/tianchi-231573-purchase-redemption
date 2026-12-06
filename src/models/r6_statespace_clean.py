"""Local-level Kalman model with a stochastic, sum-to-zero seven-day state."""

import numpy as np
from statsmodels.tsa.statespace.structural import UnobservedComponents

from .r6_decoupled_periodic import MATURE, forecast, week_path


def weekly_state(t, c, y, monthly_event, factors, ordinary):
    n = len(t)
    use = t.index >= MATURE
    if use.sum() < 14:
        use = np.ones(n, bool)
    index = np.flatnonzero(use)
    dow = c.dow.to_numpy()
    path = week_path(c, factors, False)
    terminal = np.empty(2)
    for side in range(2):
        # Missing observations still advance both states. Closures and makeup
        # workdays therefore cannot train the normal Saturday or Sunday state.
        obs = np.log(y[use, side]/monthly_event[:n][use, side])
        obs[~ordinary[:n][use]] = np.nan
        weekly = np.log(factors[:, side])
        resid = obs-weekly[dow[index]]
        center = np.nanmedian(resid[:21])
        scale = max(.09, 1.4826*np.nanmedian(abs(np.diff(resid)-np.nanmedian(np.diff(resid))))/np.sqrt(2))
        model = UnobservedComponents(obs-center, level="local level", seasonal=7,
                                     stochastic_seasonal=True)
        initial = weekly[(dow[index[0]]-np.arange(6)) % 7]
        model.initialize_known(np.r_[0., initial], np.diag([.35**2]+[.09**2]*6))
        model.loglikelihood_burn = 0
        grid = [scale**2*np.array([1., lv, wk])
                for lv in (.012, .06) for wk in (.0007, .0025, .008)]
        params = max(grid, key=model.loglike)
        fit = model.filter(params, cov_type="none")
        ahead = np.asarray(fit.forecast(7))
        terminal[side] = np.exp(center+ahead.mean())
        last_week = np.empty(7)
        last_week[(dow[n]+np.arange(7)) % 7] = np.exp(ahead-ahead.mean())
        forecast = week_path(c.iloc[n:], last_week[:, None], False)[:, 0]
        # Shrink a noisy terminal weekday deviation toward its pooled weekly prior.
        # Compare the filter's predictive variance with the empirical prior variance.
        w = np.exp2(-np.arange(len(obs)-1, -1, -1)/55.)*ordinary[index]
        effective_days_per_weekday = w.sum()**2/(w@w)/7.
        prior_variance = params[0]/max(effective_days_per_weekday, 1.)
        variance = fit.predicted_state_cov[1, 1, -1]
        gain = prior_variance/(prior_variance+variance)
        path[n:, side] *= (forecast/path[n:, side])**gain
        ok = ordinary[index]
        state_week = np.exp(fit.predicted_state[1, :len(obs)][ok])
        historical_gain = prior_variance/(prior_variance+fit.predicted_state_cov[1, 1, :len(obs)][ok])
        path[index[ok], side] *= (state_week/path[index[ok], side])**historical_gain
    return path, terminal


def r6_c1_ucm_decoupled_cn(train_df, future_df, cutoff_date):
    return forecast(train_df, future_df, cutoff_date, "ucm", weekly_state)


MODELS = {r6_c1_ucm_decoupled_cn.__name__: r6_c1_ucm_decoupled_cn}
