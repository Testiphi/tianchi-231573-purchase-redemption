"""Causal level anchors, smooth relative-error objectives and small calendar networks."""

from dataclasses import dataclass
from warnings import catch_warnings, simplefilter

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPRegressor

from ..cv import PREDICTIONS
from ..data import TARGETS


MATURE = pd.Timestamp("2014-03-01")
G2_SEEDS = tuple(range(12))
G3_SEEDS = tuple(range(4))
G4_SEEDS = tuple(range(15))
EPS = 0.005
CUTOFF_ERROR = 0.30
TEMPERATURE = 0.018
CAP_NORM = TEMPERATURE * np.logaddexp(0, CUTOFF_ERROR / TEMPERATURE)


def _fourier(phase, order):
    angles = 2 * np.pi * np.asarray(phase)[:, None] * np.arange(1, order + 1)
    return np.column_stack((np.sin(angles), np.cos(angles)))


def _blocks(days, harmonic_week):
    dow = days["dow"].to_numpy()
    holiday = days["is_statutory_holiday"].to_numpy()
    makeup = days["is_makeup_workday"].to_numpy()
    weekend = days["is_weekend"].to_numpy()
    # Weekend makeup dates borrow an ordinary midweek prior. Weekday holidays
    # borrow a Sunday prior. The event stack can learn departures from both.
    effective = np.where(makeup, 2, np.where(holiday & ~weekend, 6, dow))
    weekly = _fourier(effective / 7, 3) if harmonic_week else np.eye(7)[effective]
    phase = (days["dom"] - 1) / days["days_in_month"]
    month = np.column_stack([
        _fourier(phase, 3), days["is_month_start"], days["is_month_end"],
        days["workday_idx_in_month"] == 1, days["workday_idx_from_month_end"] == 0,
        days["is_payday_exact"], days["payday_shift_pre"], days["payday_shift_post"],
        days["dom"] == 10, days["dom"] == 15, days["dom_from_end"] == 0,
    ])
    early = days["report_date"].lt(MATURE).to_numpy()
    event = np.column_stack([
        holiday, holiday & weekend, days["is_holiday_first_day"], days["is_holiday_last_day"],
        days["holiday_len"] >= 7, makeup, days["is_makeup_sun"],
        days["is_pre_holiday_workday_1"], days["is_pre_holiday_workday_2"],
        days["is_post_holiday_workday_1"], days["is_post_holiday_workday_2"],
        days["is_pre_long_holiday_1"], days["is_pre_long_holiday_2"],
        days["prev_offday_streak_len"] >= 3, early, early & weekend,
    ])
    return weekly, month, event


def _origin_state(train):
    """Row O includes observations through O. Apply explicit O < target indexing."""
    rates = np.log(train[list(TARGETS)].div(train["yBalance"], axis=0))
    ordinary = train["eval_slice"].eq("normal_workday")
    mature = train["report_date"].ge(MATURE)

    def weekday_level(window):
        # Equally weight the five weekdays regardless of holidays or composition
        # of the recent window. Switch each weekday to the new regime once seen.
        levels = []
        for dow in range(5):
            take = ordinary & train["dow"].eq(dow)
            values = rates.where(take, axis=0)
            rolling = values.rolling(window, min_periods=1).median()
            recent = values.where(mature, axis=0).rolling(window, min_periods=1).median()
            levels.append(recent.combine_first(rolling).to_numpy())
        return np.mean(levels, axis=0)

    short, long = weekday_level(28), weekday_level(63)
    level = 0.72 * short + 0.28 * long
    log_anchor = np.log(train["tBalance"].to_numpy())[:, None] + level
    macro = train[["mfd_7daily_yield", "Interest_1_M"]].ffill()
    # Fixed units and zero neutral changes permit prefix-only construction.
    quarter = train["is_quarter_end_month"].astype(float).where(ordinary)
    quarter_levels = []
    for window in (28, 63):
        prior = quarter.rolling(window, min_periods=1).mean()
        recent = quarter.where(mature).rolling(window, min_periods=1).mean()
        quarter_levels.append(recent.combine_first(prior))
    quarter_mix = 0.72 * quarter_levels[0] + 0.28 * quarter_levels[1]
    state = np.column_stack([
        (short - long) / 0.18, np.log(train["tBalance"]).diff(21) / 0.22,
        (macro.iloc[:, 0] - macro.iloc[:, 1]) / 1.5, macro.diff(14) / 0.55, quarter_mix,
    ])
    return log_anchor, np.clip(np.nan_to_num(state, nan=0.0), -2.5, 2.5)


@dataclass
class _Design:
    linear: np.ndarray
    context: np.ndarray
    basis: np.ndarray
    penalty: np.ndarray


def _design(days, state, horizon, mode):
    weekly, month, event = _blocks(days, harmonic_week=mode == "g3")
    one = np.ones(len(days))
    # Estimate the quarter-end liquidity effect relative to the mix of months
    # already reflected in the anchor at this origin.
    quarter_change = days["is_quarter_end_month"].to_numpy(float) - state[:, -1]
    month = np.column_stack([month, quarter_change])
    x = np.column_stack([one, weekly, month, event])
    # Sums of squared coefficients, applied to the normalized mean daily loss.
    ridge = np.repeat([0.003, 0.035, 0.22, 0.055],
                      [1, weekly.shape[1], month.shape[1], event.shape[1]])
    if mode == "g3":
        # A context network emits five coefficients for a residual forecast
        # basis. Its conditional amplitudes supplement the shared periodic stacks.
        ctx = np.column_stack([event, state[:, :-1], days["is_month_end"], days["is_workday"]])
        basis = np.column_stack([one, weekly[:, [0, 3]], month[:, [0, 3]]])
    else:
        ctx = np.column_stack([x[:, 1:], state[:, :-1]])
        basis = one[:, None]
    if mode == "g4":
        ctx = np.column_stack([ctx, (horizon - 15) / 15])
    return _Design(x, ctx, basis, ridge)


def _weights(days, cutoff):
    age = (cutoff - days["report_date"]).dt.days.to_numpy()
    mature = days["report_date"].ge(MATURE).to_numpy()
    rare = (days["is_statutory_holiday"] | days["is_makeup_workday"]).to_numpy()
    regime = np.where(mature, 1.0, np.where(rare, 0.70, 0.23))
    return regime * np.exp2(-age / 140) * np.where(rare, 2.5, 1.0)


def _metric(eta, log_ratio, weights, cap_weight):
    """Return weighted loss and its exact derivative w.r.t. log prediction."""
    ratio = np.exp(eta - log_ratio)  # y_hat / y, including the correct denominator
    r = ratio - 1
    radius = np.hypot(r, EPS)
    a = radius - EPS
    exp_score = np.exp(-6 * a)
    margin = (CUTOFF_ERROR - a) / TEMPERATURE
    soft_score = TEMPERATURE * np.logaddexp(0, margin) / CAP_NORM
    tail_radius = np.hypot(0.15, r)
    loss = 1 - exp_score + cap_weight * (1 - soft_score) + 0.05 * 0.15 * (tail_radius - 0.15)
    slope = (6 * exp_score + cap_weight * expit(margin) / CAP_NORM) * r / radius
    slope += 0.05 * 0.15 * r / tail_radius
    return weights @ loss, weights * slope * ratio


def _ridge_start(x, target, weights):
    normal = x.T * weights
    # Keep one early whale from moving the basin of the redescending objective.
    clipped = np.clip(target, *np.quantile(target, [0.025, 0.975]))
    return np.linalg.solve(normal @ x + 0.009 * np.eye(x.shape[1]), normal @ clipped)


def _linear_objective(par, data, target, weights, cap_weight):
    loss, slope = _metric(data.linear @ par, target, weights, cap_weight)
    decay = data.penalty * par
    return loss + 0.5 * (par @ decay), data.linear.T @ slope + decay


class _ResidualNet:
    """Linear skip plus tanh features projected onto a fixed forecast basis."""

    def __init__(self, data, hidden, seed, conditional):
        rng = np.random.default_rng(seed)
        self.nlinear = data.linear.shape[1]
        self.shape = (data.context.shape[1], hidden)
        self.nbasis = data.basis.shape[1]
        self.ends = np.cumsum([self.nlinear, np.prod(self.shape), hidden])
        self.directions = rng.normal(0, 0.62 / np.sqrt(self.shape[0]), self.shape)
        if conditional:
            # Ridge toward the seeded basis directions; output amplitudes shrink
            # to zero. Different fits can adapt different nonlinear basis shapes.
            start_w = np.zeros(self.shape)
            branch_decay = (0.34, 0.34, 0.29)
        else:
            start_w = self.directions.copy()
            self.directions.fill(0)
            branch_decay = (0.018, 0.04, 0.04)
        self.start = np.r_[np.zeros(self.nlinear), start_w.ravel(), np.zeros(hidden),
                           rng.normal(0, 0.045, hidden * self.nbasis)]
        self.penalty = np.r_[data.penalty, np.repeat(branch_decay, [
            start_w.size, hidden, hidden * self.nbasis])]

    def _forward(self, par, data):
        skip, w, bias, out = np.split(par, self.ends)
        out = out.reshape(self.shape[1], self.nbasis)
        h = np.tanh(data.context @ (self.directions + w.reshape(self.shape)) + bias)
        pred = data.linear @ skip + np.sum((h @ out) * data.basis, axis=1)
        return pred, h, out

    def predict(self, par, data):
        return self._forward(par, data)[0]

    def objective(self, par, data, target, weights, cap_weight):
        eta, h, out = self._forward(par, data)
        loss, slope = _metric(eta, target, weights, cap_weight)
        coeff_grad = slope[:, None] * data.basis
        hidden_grad = (coeff_grad @ out.T) * (1 - h * h)
        decay = self.penalty * par
        grad = np.r_[data.linear.T @ slope, (data.context.T @ hidden_grad).ravel(),
                     hidden_grad.sum(axis=0), (h.T @ coeff_grad).ravel()]
        return loss + 0.5 * (par @ decay), grad + decay


def _lbfgs(objective, start, args, iterations):
    fit = minimize(objective, start, jac=True, args=args, method="L-BFGS-B",
                   options={"maxiter": iterations, "maxcor": 6, "ftol": 2e-8})
    if not np.isfinite(fit.fun) or not np.isfinite(fit.x).all():
        raise FloatingPointError(f"Nonfinite L-BFGS-B result: {fit.message}")
    if not fit.success and fit.status != 1:
        raise RuntimeError(f"L-BFGS-B failed: {fit.message}")
    return fit.x


def _adam(net, start, args, epochs=52):
    par = start.copy()
    first, second = np.zeros_like(par), np.zeros_like(par)
    best, best_loss = par.copy(), np.inf
    for step in range(1, epochs + 1):
        loss, grad = net.objective(par, *args)
        if loss < best_loss:
            best, best_loss = par.copy(), loss
        first = 0.9 * first + 0.1 * grad
        second = 0.99 * second + 0.01 * grad**2
        rate = 0.008 / (1 + step / 30)
        par -= rate * (first / (1 - 0.9**step)) / (np.sqrt(second / (1 - 0.99**step)) + 1e-8)
    return best


def _direct_target(mode, data, future, target, weight):
    start = _ridge_start(data.linear, target, weight)
    cap_weight = 0.10 if mode == "g2" else 0.35
    args = (data, target, weight, cap_weight)
    if mode == "g1":
        return future.linear @ _lbfgs(_linear_objective, start, args, 100)
    predictions = []
    conditional = mode == "g3"
    for seed in G3_SEEDS if conditional else G2_SEEDS:
        net = _ResidualNet(data, 8 if conditional else 24, seed, conditional)
        net.start[:len(start)] = start
        fit = _lbfgs(net.objective, net.start, args, 65) if conditional else _adam(net, net.start, args)
        predictions.append(net.predict(fit, future))
    return np.mean(predictions, axis=0)


def _history(train, cutoff):
    return train.loc[train["report_date"] <= cutoff].sort_values("report_date", ignore_index=True)


def _output(future, logs):
    out = pd.DataFrame(np.exp(logs), columns=PREDICTIONS)
    out.insert(0, "report_date", future["report_date"].to_numpy())
    return out


def _direct(mode, train, future, cutoff):
    cutoff = pd.Timestamp(cutoff)
    train = _history(train, cutoff)
    anchors, state = _origin_state(train)
    # The ramp-era pool supplies holiday shape on its prevailing local level.
    # For mature dates integrate the daily loss over short, middle and long
    # horizons. One lucky draw of an origin should not define a rare holiday.
    days = np.repeat(np.arange(len(train)), 3)
    lags = np.tile([1, 15, 30], len(train))
    origin = days - lags
    mature = train["report_date"].ge(MATURE).to_numpy()
    eligible = (origin >= 0) & np.isfinite(anchors[np.maximum(origin, 0)]).all(axis=1)
    eligible &= (lags == 1) | (mature[days] & mature[np.maximum(origin, 0)])
    days, origin, lags = days[eligible], origin[eligible], lags[eligible]
    rows = train.iloc[days]
    target = np.log(rows[list(TARGETS)].to_numpy()) - anchors[origin]
    x = _design(rows, state[origin], lags, mode)
    xf = _design(future, np.repeat(state[-1:], len(future), axis=0), future["horizon"], mode)
    weights = _weights(rows, cutoff) / np.bincount(days)[days]
    shape = np.column_stack([_direct_target(mode, x, xf, z, weights / weights.sum()) for z in target.T])
    return _output(future, anchors[-1] + shape)


def g1_direct_metric_loglinear(train_df, future_df, cutoff_date):
    return _direct("g1", train_df, future_df, cutoff_date)


def g2_direct_metric_mlp(train_df, future_df, cutoff_date):
    return _direct("g2", train_df, future_df, cutoff_date)


def g3_nbeats_basis_net(train_df, future_df, cutoff_date):
    return _direct("g3", train_df, future_df, cutoff_date)


def _winsorize(target, groups):
    """Clip within each calendar group, pooling residual scale across rare events."""
    group_center = pd.DataFrame(target).groupby(groups).median()
    centers = group_center.loc[groups].to_numpy()
    residual = target - centers
    width = np.maximum(3.5 * np.median(np.abs(residual), axis=0), 0.18)
    return centers + np.clip(residual, -width, width)


def _fit_sklearn_member(seed, x, y, xf, target_day, origin, groups, weight):
    # Select epochs on one frozen 31-day origin. Purge all overlapping training
    # labels, including copies of the validation days attached to older origins.
    train_mask = target_day <= origin[-1]
    valid_mask = origin == origin[-1]

    kwargs = dict(hidden_layer_sizes=((32, 16), (24, 12), (32,))[seed % 3],
                  alpha=(1.0, 2.5, 4.0)[seed % 3], activation=("tanh", "relu")[seed % 2],
                  random_state=seed, learning_rate_init=0.008, batch_size=128,
                  n_iter_no_change=100, tol=0.0)
    inner = MLPRegressor(**kwargs)
    xt, yt, wt = x[train_mask], _winsorize(y[train_mask], groups[train_mask]), weight[train_mask]
    xv, yv = x[valid_mask], y[valid_mask]
    best, best_epoch = np.inf, 1
    for epoch in range(1, 51):
        inner.partial_fit(xt, yt, sample_weight=wt)
        error = np.abs(np.expm1(inner.predict(xv) - yv))
        loss = np.minimum(error, CUTOFF_ERROR).mean(axis=0) @ [0.45, 0.55]
        if loss < best - 0.0003:
            best, best_epoch = loss, epoch
        if epoch - best_epoch >= 7:
            break
    model = MLPRegressor(**kwargs, max_iter=best_epoch)
    with catch_warnings():
        # Fixed-budget refit uses the epoch count selected on the chronological holdout.
        simplefilter("ignore", ConvergenceWarning)
        model.fit(x, _winsorize(y, groups), sample_weight=weight)
    return model.predict(xf)


def g4_bagged_sklearn_mlp_ratio(train_df, future_df, cutoff_date):
    cutoff = pd.Timestamp(cutoff_date)
    train = _history(train_df, cutoff)
    anchors, state = _origin_state(train)
    # Staggered, fully observed 31-day forecast blocks ending no later than the
    # outer cutoff. A given target has multiple distinct historical origin states.
    origins = np.arange(len(train) - 32, 0, -10)[::-1]
    origins = origins[np.isfinite(anchors[origins]).all(axis=1)]
    origin = np.repeat(origins, 31)
    horizon = np.tile(np.arange(1, 32), len(origins))
    day = origin + horizon
    rows = train.iloc[day]
    x = _design(rows, state[origin], horizon, "g4").context
    y = np.log(rows[list(TARGETS)].to_numpy()) - anchors[origin]
    xf = _design(future_df, np.repeat(state[-1:], len(future_df), axis=0),
                 future_df["horizon"], "g4").context
    groups = np.where(rows["eval_slice"].isin(["normal_workday", "normal_weekend"]),
                      rows["dow"].astype(str), rows["eval_slice"])
    weight = _weights(rows, cutoff) / np.bincount(day)[day]
    weight /= weight.mean()
    shapes = [_fit_sklearn_member(s, x, y, xf, day, origin, groups, weight) for s in G4_SEEDS]
    return _output(future_df, anchors[-1] + np.mean(shapes, axis=0))


def check_gradients():
    """Central differences for every parameter in three small nonzero networks."""
    rng = np.random.default_rng(713)
    n = 17
    weights = rng.uniform(0.2, 2, n)
    weights /= weights.sum()
    # Include exact hits, both sides of the cap, and large misses of both signs.
    ratios = np.resize([0., 0.29, 0.31, -0.31, -0.29, 0.8, -0.65, 0.05], n)
    errors = {}
    for mode in ("g1", "g2", "g3"):
        basis = rng.normal(size=(n, 3)) if mode == "g3" else np.ones((n, 1))
        data = _Design(rng.normal(size=(n, 4)), rng.normal(size=(n, 5)), basis, np.arange(1, 5) * 0.02)
        if mode == "g1":
            objective = _linear_objective
            par = rng.normal(0, 0.2, 4)
            eta = data.linear @ par
        else:
            net = _ResidualNet(data, 3, 7, mode == "g3")
            objective = net.objective
            par = net.start + rng.normal(0, 0.12, net.start.size)
            eta = net.predict(par, data)
        args = (data, eta - np.log1p(ratios), weights, 0.1 if mode == "g2" else 0.35)
        analytical = objective(par, *args)[1]
        numerical = np.empty_like(par)
        for i in range(len(par)):
            step = np.zeros_like(par)
            step[i] = 1e-6
            numerical[i] = (objective(par + step, *args)[0] - objective(par - step, *args)[0]) / 2e-6
        max_grad_diff = float(np.max(np.abs(analytical - numerical)))
        assert max_grad_diff < 1e-5, (mode, max_grad_diff)
        errors[mode] = max_grad_diff
    return errors


FAMILY_G = {model.__name__: model for model in (
    g1_direct_metric_loglinear, g2_direct_metric_mlp, g3_nbeats_basis_net,
    g4_bagged_sklearn_mlp_ratio,
)}
