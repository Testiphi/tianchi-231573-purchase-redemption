"""Cutoff-local statistical forecasts in fen. All exponentiated forecasts are medians."""

import warnings

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.statespace.structural import UnobservedComponents

from ..cv import PREDICTIONS
from ..data import TARGETS


BREAK = pd.Timestamp("2014-02-25")
TURNOVER_START = pd.Timestamp("2013-11-01")
NUMERICAL_ERRORS = (np.linalg.LinAlgError, FloatingPointError)


def _scale(x):
    return max(0.035, 1.4826 * np.median(np.abs(x - np.median(x))))


def _ridge(x, y, weights, penalty):
    """Huber ridge on detrended log observations. Zero is a neutral log effect."""
    robust = np.ones(len(y))
    for _ in range(4):
        xtw = x.T * (weights * robust)
        beta = np.linalg.solve(xtw @ x + np.diag(penalty), xtw @ y)
        residual = y - x @ beta
        robust = np.minimum(1.0, 1.5 * _scale(residual) / np.maximum(abs(residual), 1e-8))
    return beta


def _events(df):
    holiday = df["is_statutory_holiday"]
    weekend = df["is_weekend"]
    return np.column_stack([
        holiday & ~weekend, holiday & weekend, df["holiday_len"] >= 7,
        df["is_makeup_workday"], df["is_pre_holiday_workday_1"],
        df["is_pre_holiday_workday_2"], df["is_post_holiday_workday_1"],
        df["is_post_holiday_workday_2"],
    ]).astype(float)


def _harmonics(phase, order):
    return np.column_stack([func(k * phase) for k in range(1, order + 1)
                            for func in (np.sin, np.cos)])


def _calendar_design(df, variant):
    dom = df["dom"]
    if variant == "ucm":
        month = _harmonics(2 * np.pi * (dom - 1) / df["days_in_month"], 2)
        return np.column_stack([month, df["is_payday_exact"], df["is_payday_shifted"]])
    if variant == "sarimax":
        # Six centered weekday contrasts supplement the weekly autoregressive error.
        dow = np.eye(7)[df["dow"].to_numpy()]
        return np.column_stack([dow[:, :6] - dow[:, [6]], dom == 1, dom.isin([10, 15, 16]),
                                dom >= 24, df["is_month_end"]])
    days = (df["report_date"] - TURNOVER_START).dt.days.to_numpy()
    return np.column_stack([_harmonics(2 * np.pi * days / 7, 3),
                            _harmonics(2 * np.pi * days / 30.4375, 2)])


def _local_reference(y, dow, ordinary):
    """Estimate ordinary levels and weekday priors strictly inside one training split."""
    def level_of(values):
        return (pd.Series(values).where(ordinary).rolling(29, center=True, min_periods=3)
                .median().interpolate(limit_direction="both").to_numpy())

    level = level_of(y)
    by_day = np.array([np.median((y - level)[ordinary & (dow == day)]) for day in range(7)])
    by_day -= by_day.mean()
    return level_of(y - by_day[dow]), by_day


def _calendar_prior(train, future, y, variant):
    """Estimate holiday contrasts across regimes before fitting the mature dynamics."""
    events, future_events = _events(train), _events(future)
    ordinary = ~events.any(axis=1)
    dow = train["dow"].to_numpy()
    level, weekday = _local_reference(y, dow, ordinary)
    detrended = y - level
    weights = np.exp2(-np.arange(len(y) - 1, -1, -1) / 140)
    event_beta = _ridge(events, detrended - weekday[dow], weights,
                        [1.2, 1.2, 3, 1.5, 2, 3, 2, 3])
    history, ahead = events @ event_beta, future_events @ event_beta
    if variant != "stl":
        x, xf = _calendar_design(train, variant), _calendar_design(future, variant)
        # Centering leaves the overall level to the time-series model.
        weights *= np.where(train["report_date"] >= BREAK, 1.0, 0.30)
        if variant == "turnover":
            weights *= (train["report_date"] >= TURNOVER_START).to_numpy()
        center = np.average(x, axis=0, weights=weights)
        target = detrended - history
        if variant == "ucm":
            target -= weekday[dow]
        beta = _ridge(x - center, target, weights, np.full(x.shape[1], 3.0))
        history += (x - center) @ beta
        ahead += (xf - center) @ beta
    return history, ahead, weekday, level


def _clean(y, reference):
    residual = y - reference
    midpoint = np.median(residual)
    bound = 3.5 * _scale(residual)
    return reference + midpoint + np.clip(residual - midpoint, -bound, bound)


def _winsor_whales(y, reference, top5_share):
    """Limit positive residuals on concentrated days to the ordinary-day 95th percentile."""
    concentrated = top5_share > np.quantile(top5_share, 0.75)
    residual = y - reference
    upper = max(0., np.quantile(residual[~concentrated], 0.95))
    return np.where(concentrated, reference + np.minimum(residual, upper), y)


def _ucm(y, x, xf, dow, weekday, info):
    # Explicit fixed-coefficient exog retains the cross-regime holiday estimate
    # even if a holiday or makeup category is absent in the mature window.
    origin = np.median(y - x - weekday[dow])
    model = UnobservedComponents(y - origin, level="local level", seasonal=7,
                                 stochastic_seasonal=True, exog=x[:, None])
    noise = _scale(np.diff(y - x - weekday[dow])) ** 2 / 2
    state = np.r_[0.0, weekday[(dow[0] - np.arange(6)) % 7]]
    model.initialize_known(state, np.diag([0.35 ** 2] + [0.12 ** 2] * 6))
    model.loglikelihood_burn = 0
    if (model.param_names[:3] != ["sigma2.irregular", "sigma2.level", "sigma2.seasonal"]
            or len(model.param_names) != 4 or not model.param_names[3].startswith("beta.")):
        raise RuntimeError(f"Unexpected UCM parameterization: {model.param_names}")
    # A small likelihood grid avoids unidentified near-zero variances on 19 days.
    candidates = []
    for observation_ratio in (0.65, 1.25):
        for level_ratio in (0.004, 0.025, 0.12):
            for seasonal_ratio in (0.0, 0.002):
                params = [noise * observation_ratio, noise * level_ratio, noise * seasonal_ratio, 1.]
                try:
                    likelihood = model.loglike(params)
                except NUMERICAL_ERRORS:
                    continue
                if np.isfinite(likelihood):
                    candidates.append((likelihood, params))
    info["finite_grid_candidates"] = len(candidates)
    for rank, (_, params) in enumerate(sorted(candidates, key=lambda item: -item[0])):
        try:
            fitted = model.filter(params, cov_type="none")
            projected = fitted.forecast(len(xf), exog=xf[:, None]) + origin
        except NUMERICAL_ERRORS:
            continue
        if np.isfinite(projected).all():
            info["variances"] = params[:3]
            info["rejected_projections"] = rank
            return projected
    # Explicit same-family fallback with conservative fixed process variances.
    info["fallback"] = "fixed-variance local level plus fixed weekly seasonal"
    warnings.warn(info["fallback"], RuntimeWarning, stacklevel=2)
    fixed = model.filter([noise, 0.02 * noise, 0., 1.], cov_type="none")
    return fixed.forecast(len(xf), exog=xf[:, None]) + origin


def _sarimax(y, x, xf, compare_ma, info):
    """Conditional likelihood with fixed pre-estimated calendar coefficients.

    x is the sum of the individual regressor contributions. One fixed beta of
    one is algebraically identical to passing every column with its fixed beta.
    The innovation variance is profiled out by statsmodels.
    """
    candidates, failures = [], []
    for q in ([0, 1] if compare_ma and len(y) >= 49 else [0]):
        model = SARIMAX(y, exog=x[:, None], order=(1, 0, q), seasonal_order=(1, 0, 0, 7),
                        concentrate_scale=True, enforce_stationarity=True, enforce_invertibility=True)
        def objective(params):
            return -model.loglike(np.r_[1.0, params])

        # AR and MA polynomials each have one parameter; bounds keep their
        # roots outside the unit circle even on the shortest cutoff.
        start = np.array([0.15] + [0.0] * q + [0.12])
        try:
            fit = minimize(objective, start, method="L-BFGS-B", bounds=[(-0.92, 0.92)] * len(start),
                           options={"maxiter": 35, "ftol": 1e-8})
        except NUMERICAL_ERRORS as error:
            failures.append(f"MA({q}): {error}")
            continue
        if not fit.success or not np.isfinite(fit.fun) or not np.isfinite(fit.x).all():
            failures.append(f"MA({q}): {fit.message}")
            continue
        k = len(start) + 1  # innovation scale counts in conditional AICc
        aicc = 2 * fit.fun + 2 * k + 2 * k * (k + 1) / (len(y) - k - 1)
        candidates.append((aicc, model, np.r_[1.0, fit.x], q))
    for aicc, model, params, q in sorted(candidates, key=lambda item: item[0]):
        try:
            fitted = model.filter(params, cov_type="none")
            forecast = fitted.forecast(len(xf), exog=xf[:, None])
        except NUMERICAL_ERRORS as error:
            failures.append(f"MA({q}): {error}")
            continue
        if np.isfinite(forecast).all():
            info.update(ma_order=q, conditional_aicc=float(aicc), arma_params=params[1:].tolist())
            if failures:
                info["rejected"] = failures
                warnings.warn(" | ".join(failures), RuntimeWarning, stacklevel=2)
            return forecast
        failures.append(f"MA({q}): nonfinite forecast")
    info["fallback"] = "fixed stationary SAR(1) x AR(1): " + " | ".join(failures)
    warnings.warn(info["fallback"], RuntimeWarning, stacklevel=2)
    model = SARIMAX(y, exog=x[:, None], order=(1, 0, 0), seasonal_order=(1, 0, 0, 7),
                    concentrate_scale=True)
    return model.filter([1., 0.15, 0.12], cov_type="none").forecast(len(xf), exog=xf[:, None])


def _stl(y, train, future, weekday, info):
    result = STL(y, period=7, seasonal=13, robust=True).fit()
    trend = result.trend
    # Fixed, damped smoothing is well-defined even for the March 15 origin.
    ets = ExponentialSmoothing(trend, trend="add", damped_trend=True, initialization_method="known",
                               initial_level=trend[0], initial_trend=0.0)
    fit = ets.fit(smoothing_level=0.35, smoothing_trend=0.10, damping_trend=0.85, optimized=False)
    ewma = pd.Series(trend).ewm(halflife=8, adjust=False).mean().iloc[-1]
    projected = 0.55 * fit.forecast(len(future)) + 0.45 * ewma
    dow, dom = train["dow"].to_numpy(), train["dom"].to_numpy()
    recent = np.arange(len(y)) >= len(y) - 42
    seasonal = np.array([np.median(result.seasonal[recent & (dow == d)]) for d in range(7)])
    seasonal -= seasonal.mean()
    # Two prior weeks regularize STL's edge estimates on short samples.
    seasonal = (recent.sum() * seasonal + 14 * weekday) / (recent.sum() + 14)
    # Estimate between-DOM variance after subtracting median sampling noise.
    # Until a DOM repeats, use a prior as strong as four daily residuals.
    residual = result.resid - np.median(result.resid)
    groups = [residual[dom == d] for d in range(1, 32)]
    counts = np.array([len(g) for g in groups])
    medians = np.array([np.median(g) if len(g) else 0. for g in groups])
    noise = np.pi / 2 * _scale(residual) ** 2
    repeated = counts >= 2
    between = noise / 4
    if repeated.sum() >= 2:
        between = max(0., np.mean(medians[repeated] ** 2 - noise / counts[repeated]))
    dom_effect = medians * counts * between / (counts * between + noise)
    info["dom_between_variance"] = float(between)
    return projected + seasonal[future["dow"]] + dom_effect[future["dom"] - 1]


def _predict(train_df, future, cutoff_date, variant, diagnostics):
    cutoff = pd.Timestamp(cutoff_date)
    train = train_df.loc[train_df["report_date"] <= cutoff].sort_values("report_date").reset_index(drop=True)
    expected = pd.date_range(cutoff + pd.Timedelta(days=1), periods=len(future))
    if (train.empty or future.empty or train["report_date"].iloc[-1] != cutoff
            or not pd.DatetimeIndex(train["report_date"]).equals(pd.date_range(train["report_date"].iloc[0], cutoff))
            or not expected.equals(pd.DatetimeIndex(future["report_date"]))):
        raise ValueError("Expected consecutive training and forecast dates on opposite sides of the cutoff")
    use = train["report_date"] >= (TURNOVER_START if variant == "turnover" else BREAK)
    recent = train.loc[use]
    if len(recent) < 14:
        raise ValueError("Weekly models require at least two weeks in the fitting regime")
    dow = recent["dow"].to_numpy()
    values = []
    for target in TARGETS:
        flow = train[target].to_numpy(dtype=float)
        if variant == "turnover":
            flow = flow / train["yBalance"].to_numpy(dtype=float)
        if not (np.isfinite(flow) & (flow > 0)).all():
            raise ValueError(f"{target} needs finite positive training flows or turnover")
        logs = np.log(flow)
        x, xf, weekday, level = _calendar_prior(train, future, logs, variant)
        x = x[use]
        reference = level[use] + x
        if variant in ("ucm", "stl"):
            reference += weekday[dow]
        y = _clean(logs[use], reference)
        info = {"training_days": len(y)}
        if variant == "sarimax":
            top5_col = "top5_purchase" if target == TARGETS[0] else "top5_redeem"
            share = (recent[top5_col] / recent[target]).to_numpy()
            if not np.isfinite(share).all():
                raise ValueError(f"Nonfinite historical {top5_col} share")
            capped = _winsor_whales(y, reference, share)
            info["whale_clipped_days"] = int((y - capped > 1e-8).sum())
            y = capped
        info["clipped_days"] = int((np.abs(y - logs[use]) > 1e-8).sum())
        if variant == "ucm":
            projected = _ucm(y, x, xf, dow, weekday, info)
        elif variant == "stl":
            projected = _stl(y - x, recent, future, weekday, info) + xf
        else:
            # Predetermined one-day-lagged level offsets absorb slow changes
            # before the stationary ARMA fit. Future level stays at the cutoff EWMA.
            smooth = pd.Series(y - x).ewm(halflife=12, adjust=True).mean().to_numpy()
            lagged = np.r_[smooth[0], smooth[:-1]]
            projected = smooth[-1] + _sarimax(y - lagged, x, xf, variant == "sarimax", info)
        if diagnostics is not None:
            diagnostics[target] = info
        values.append(np.exp(projected))
    amounts = np.column_stack(values)
    if variant == "turnover":
        aum = float(train["tBalance"].iloc[-1])
        for flows in amounts:
            flows *= aum
            aum += flows[0] - flows[1]
            if not np.isfinite(aum) or aum <= 0:
                raise FloatingPointError("Invalid AUM in recursive turnover forecast")
    if not (np.isfinite(amounts) & (amounts > 0)).all():
        raise FloatingPointError(f"Invalid {variant} forecast at {cutoff.date()}")
    result = pd.DataFrame(amounts, columns=PREDICTIONS)
    result.insert(0, "report_date", future["report_date"].to_numpy())
    return result


def c1_ucm_kalman_cal(train_df, future_df, cutoff_date, *, diagnostics=None):
    return _predict(train_df, future_df, cutoff_date, "ucm", diagnostics)


def c2_sarimax_log_exog(train_df, future_df, cutoff_date, *, diagnostics=None):
    return _predict(train_df, future_df, cutoff_date, "sarimax", diagnostics)


def c3_stl_damped_ets_cal(train_df, future_df, cutoff_date, *, diagnostics=None):
    return _predict(train_df, future_df, cutoff_date, "stl", diagnostics)


def c4_harmonic_arma_turnover(train_df, future_df, cutoff_date, *, diagnostics=None):
    return _predict(train_df, future_df, cutoff_date, "turnover", diagnostics)


MODELS = {fn.__name__: fn for fn in (c1_ucm_kalman_cal, c2_sarimax_log_exog,
                                     c3_stl_damped_ets_cal, c4_harmonic_arma_turnover)}
