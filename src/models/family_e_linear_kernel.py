"""Calendar shape models on lagged turnover anchors, forecasting amounts in fen."""

import numpy as np
import pandas as pd
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import HuberRegressor, QuantileRegressor, Ridge
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.preprocessing import SplineTransformer, StandardScaler
from sklearn.svm import SVR

from ..calendar_cn import build_calendar_df
from ..cv import PREDICTIONS
from ..data import TARGETS


BREAK = pd.Timestamp("2014-02-25")
MATURE = pd.Timestamp("2014-03-01")
SVR_GRID = ((0.45, 0.055, 0.025), (0.75, 0.095, 0.045))
QUANTILE = 0.46
ALPHAS = (0.0025, 0.006)


def _history(train, cutoff):
    return train.loc[train["report_date"] <= pd.Timestamp(cutoff)].sort_values(
        "report_date", ignore_index=True
    )


def _ordinary(frame):
    return frame["eval_slice"].eq("normal_workday")


def _turnovers(train):
    # Opening balance is already known before today's flows.
    return train[list(TARGETS)].div(train["yBalance"], axis=0)


def _trailing(ordinary_rates, dates, window, statistic):
    # Once five post-break workdays are known, retire the ramp-era observations.
    rolling = ordinary_rates.rolling(window, min_periods=5)
    mature = ordinary_rates.where(dates >= BREAK, axis=0).rolling(window, min_periods=5)
    return getattr(mature, statistic)().combine_first(getattr(rolling, statistic)())


def _training_shapes(train, statistic="median"):
    rates = _turnovers(train)
    ordinary = rates.where(_ordinary(train), axis=0)
    fast = _trailing(ordinary, train["report_date"], 28, statistic)
    slow = _trailing(ordinary, train["report_date"], 56, statistic)
    level = 0.78 * fast + 0.22 * slow
    # Row t's reference rate ends on t-1. The last observed rate is for t+1.
    z = np.log(rates / level.shift(1))
    valid = z.notna().all(axis=1)
    return train.loc[valid], z.loc[valid].to_numpy(), level.iloc[-1].to_numpy()


def _weights(frame):
    mature = frame["report_date"].ge(MATURE)
    rare = frame["is_statutory_holiday"] | frame["is_makeup_workday"]
    return np.where(mature, 1.0, 0.36) * np.where(rare, 2.5, 1.0)


def _events(frame):
    holiday = frame["is_statutory_holiday"]
    weekend = frame["is_weekend"]
    payday = frame["is_payday_exact"]
    pre = frame["is_pre_holiday_workday_1"]
    post = frame["is_post_holiday_workday_1"]
    return np.column_stack([
        frame["is_workday"], holiday, frame["is_makeup_workday"], pre, post,
        frame["is_pre_holiday_workday_2"], frame["is_post_holiday_workday_2"],
        np.exp(-frame["days_to_next_holiday"] / 2),
        np.exp(-frame["days_since_prev_holiday"] / 2),
        frame["is_holiday_first_day"], frame["is_holiday_last_day"],
        payday, frame["is_payday_shifted"], payday & weekend, holiday & weekend,
        frame["is_makeup_workday"] & post, frame["is_month_start"], frame["is_month_end"],
    ]).astype(float)


def _phases(frame):
    return frame["dow"].to_numpy() / 7, frame["dom_frac"].to_numpy()


def _kernel_features(frame):
    week, month = _phases(frame)
    w, m = 2 * np.pi * week, 2 * np.pi * month
    return np.column_stack([
        np.sin(w), np.cos(w), np.sin(2 * w), np.cos(2 * w),
        np.sin(m), np.cos(m), np.sin(2 * m), np.cos(2 * m), _events(frame),
    ])


def _standardize(x, future):
    avg = x.mean(axis=0)
    # A rare flag should not erase the influence of all other kernel coordinates.
    scale = np.maximum(x.std(axis=0), 0.45)
    return (x - avg) / scale, (future - avg) / scale


def _prediction_frame(future, amounts):
    result = pd.DataFrame(amounts, columns=PREDICTIONS)
    result.insert(0, "report_date", future["report_date"].to_numpy())
    return result


def _kernel_data(train, future):
    rows, z, rate = _training_shapes(train)
    x, xf = _standardize(_kernel_features(rows), _kernel_features(future))
    return rows, z, rate * train["tBalance"].iloc[-1], x, xf


def e1_svr_rbf_logratio(train_df, future_df, cutoff_date):
    """Average two epsilon-tube SVRs per target in log space."""
    train = _history(train_df, cutoff_date)
    rows, z, anchor, x, xf = _kernel_data(train, future_df)
    weight = _weights(rows)
    log_shape = np.zeros((len(future_df), len(TARGETS)))
    for c, gamma, eps in SVR_GRID:
        for j, target in enumerate(z.T):
            model = SVR(kernel="rbf", C=c, gamma=gamma, epsilon=eps)
            model.fit(x, target, sample_weight=weight)
            log_shape[:, j] += model.predict(xf) / len(SVR_GRID)
    return _prediction_frame(future_df, anchor * np.exp(log_shape))


def _composite(left, right, x, y):
    week, month = _phases(left)
    other_week, other_month = _phases(right)
    kw = np.exp(-3 * np.sin(np.pi * (week[:, None] - other_week)) ** 2)
    km = np.exp(-4 * np.sin(np.pi * (month[:, None] - other_month)) ** 2)
    linear = 1.0 + 0.22 * (x[:, 8:] @ y[:, 8:].T)
    return linear + kw + 0.45 * km + 0.25 * kw * km + 0.65 * rbf_kernel(x, y, gamma=0.075)


def _winsorize(rows, z):
    # Remove each day's usual weekly/event shape before measuring a whale residual.
    groups = np.where(rows["eval_slice"].isin(["normal_workday", "normal_weekend"]),
                      rows["dow"].astype(str), rows["eval_slice"])
    centers = pd.DataFrame(z).groupby(groups).transform("median").to_numpy()
    residual = z - centers
    nonholiday = ~rows["is_statutory_holiday"].to_numpy()
    mad = np.median(np.abs(residual[nonholiday]), axis=0)
    result = z.copy()
    result[nonholiday] = centers[nonholiday] + np.clip(residual[nonholiday], -2.5 * mad, 2.5 * mad)
    return result


def e2_kernel_ridge_periodic(train_df, future_df, cutoff_date):
    """Periodic weekly/monthly kernels, event-linear effects and a joint RBF."""
    train = _history(train_df, cutoff_date)
    rows, z, anchor, x, xf = _kernel_data(train, future_df)
    kernel = _composite(rows, rows, x, x)
    model = KernelRidge(alpha=2.5, kernel="precomputed")
    model.fit(kernel, _winsorize(rows, z), sample_weight=_weights(rows))
    ordinary = _ordinary(rows).to_numpy()
    recent = np.flatnonzero(ordinary)[-35:]
    adjustment = np.median(z[recent] - model.predict(kernel[recent]), axis=0)
    pred = model.predict(_composite(future_df, rows, xf, x))
    return _prediction_frame(future_df, anchor * np.exp(pred + adjustment))


def _spline(values, upper, intervals):
    knots = np.linspace(0.0, upper, intervals + 1)[:, None]
    basis = SplineTransformer(knots=knots, degree=3, extrapolation="periodic", include_bias=False)
    return basis.fit(knots).transform(np.asarray(values)[:, None])


def _gam_features(frame):
    week = _spline(frame["dow"], 7.0, 7)
    month = _spline(frame["dom_frac"], 1.0, 7)
    weekend = frame["is_weekend"].to_numpy()[:, None]
    return np.column_stack([week, month, _events(frame), month * weekend])


def _quantile_predict(x, z, weight, xf, alpha):
    output = []
    for target in z.T:
        fit = QuantileRegressor(quantile=QUANTILE, alpha=alpha, solver="highs")
        fit.fit(x, target, sample_weight=weight)
        output.append(fit.predict(xf))
    return np.column_stack(output)


def _choose_alpha(train):
    # Each 28-day validation block is forecast from a separately frozen origin.
    losses = np.zeros(len(ALPHAS))
    for stop in [len(train) - 56, len(train) - 28]:
        prefix = train.iloc[:stop]
        held = train.iloc[stop:stop + 28]
        rows, z, rate = _training_shapes(prefix)
        x, xv = _gam_features(rows), _gam_features(held)
        anchor = rate * prefix["tBalance"].iloc[-1]
        actual = held[list(TARGETS)].to_numpy()
        for i, alpha in enumerate(ALPHAS):
            log_shape = _quantile_predict(x, z, _weights(rows), xv, alpha)
            errors = np.abs(anchor * np.exp(log_shape) / actual - 1)
            losses[i] += errors.mean(axis=0) @ [0.45, 0.55]
    return ALPHAS[np.argmin(losses)]


def e3_spline_quantile_gam(train_df, future_df, cutoff_date):
    """Periodic GAM with q=0.46 and L1 penalty chosen on past forecast blocks."""
    train = _history(train_df, cutoff_date)
    alpha = _choose_alpha(train)
    rows, z, rate = _training_shapes(train)
    log_shape = _quantile_predict(
        _gam_features(rows), z, _weights(rows), _gam_features(future_df), alpha
    )
    return _prediction_frame(future_df, train["tBalance"].iloc[-1] * rate * np.exp(log_shape))


def _level_state(train, rates):
    days = train["report_date"]
    ordinary = rates.where(_ordinary(train), axis=0)
    short = _trailing(ordinary, days, 28, "mean")
    long = _trailing(ordinary, days, 56, "mean")
    mature = ordinary.where(days >= BREAK, axis=0).expanding(min_periods=5).mean().fillna(long)
    baseline = 0.70 * short + 0.20 * long + 0.10 * mature

    macro = train[["mfd_daily_yield", "Interest_1_M", "Interest_3_M"]].copy()
    # Daily yuan per 10,000 -> annualized percentage points for the SHIBOR spread.
    macro["spread"] = 3.65 * macro["mfd_daily_yield"] - macro["Interest_1_M"]
    users = train["active_users"].rolling(14).mean()
    growth = np.log(users / users.shift(28))
    consume_share = train["consume_amt"].rolling(28).sum() / train["total_redeem_amt"].rolling(28).sum()
    features = np.column_stack([
        np.log(short), np.log(long), np.log(mature / short), macro,
        macro.diff(14), macro.diff(28), growth, consume_share,
    ])
    return baseline.to_numpy(), features, ordinary


def _monthly_level(train):
    rates = _turnovers(train)
    baseline, state, ordinary = _level_state(train, rates)
    # For an origin i, trailing mean evaluated at i+30 uses exactly i+1..i+30.
    labels = ordinary.rolling(30, min_periods=5).mean().shift(-30).to_numpy()
    origins = np.arange(55, len(train) - 30, 7)
    dates = train["report_date"].to_numpy()
    crosses_break = (dates[origins] < BREAK.to_datetime64()) & (
        dates[origins + 30] >= BREAK.to_datetime64()
    )
    origins = origins[~crosses_break]
    weights = np.where(dates[origins] >= BREAK.to_datetime64(), 1.0, 0.30)
    scaler = StandardScaler().fit(state[origins], sample_weight=weights)
    x = scaler.transform(state[origins])
    xf = np.clip(scaler.transform(state[-1:]), -2.5, 2.5)
    model = Ridge(alpha=32.0).fit(x, np.log(labels[origins] / baseline[origins]), sample_weight=weights)
    correction = np.clip(model.predict(xf)[0], -0.12, 0.12)
    return baseline[-1] * np.exp(correction)


def e4_macro_turnover_huber(train_df, future_df, cutoff_date):
    """Monthly ordinary-workday turnover, daily Huber shape and recursive AUM."""
    train = _history(train_df, cutoff_date)
    monthly = _monthly_level(train)
    rows, z, _ = _training_shapes(train, statistic="mean")
    x, xf = _gam_features(rows), _gam_features(future_df)
    # The level label always spans 30 days. Preserve the same forecast prefix for
    # a single day, a CV10 horizon, and a 31-day calendar month at the same origin.
    month = future_df.iloc[:30]
    if len(month) < 30:
        cutoff = pd.Timestamp(cutoff_date)
        month = build_calendar_df(cutoff + pd.Timedelta(days=1), cutoff + pd.Timedelta(days=30))
    normal_x = _gam_features(month.loc[_ordinary(month)])
    shape = np.empty((len(future_df), len(TARGETS)))
    for j, target in enumerate(z.T):
        model = HuberRegressor(epsilon=1.35, alpha=7.0, max_iter=350)
        model.fit(x, target, sample_weight=_weights(rows))
        daily = np.exp(model.predict(xf))
        shape[:, j] = daily / np.exp(model.predict(normal_x)).mean()
    daily_rates = monthly * shape
    # On day 1 the opening AUM is the last observed close. Both flows then update it.
    growth = 1 + daily_rates[:, 0] - daily_rates[:, 1]
    if np.any(growth <= 0):
        raise ValueError("Estimated redemptions would exhaust opening AUM and daily purchases")
    opening = train["tBalance"].iloc[-1] * np.r_[1.0, np.cumprod(growth[:-1])]
    return _prediction_frame(future_df, opening[:, None] * daily_rates)


FAMILY_E = {model.__name__: model for model in (
    e1_svr_rbf_logratio, e2_kernel_ridge_periodic,
    e3_spline_quantile_gam, e4_macro_turnover_huber,
)}
