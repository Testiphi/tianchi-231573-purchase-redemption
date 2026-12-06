"""Fixed-origin spline GAM and direct-reward boosted residual ensembles."""

from dataclasses import dataclass
from hashlib import blake2b
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

from . import r6_micro_ledger as m

WEIGHT = np.array([0.45, 0.55])
ALPHAS = np.array([0.0, 0.25, 0.50, 0.75, 1.0])
SEEDS = (19, 43, 71, 109, 157)
NEAR, TAPER, LIMIT = 0.015, 0.285, 0.30
DEN = -np.expm1(-6 * LIMIT)


def _interior(e):
    u = 1 - e / LIMIT
    val = 0.45 * u**1.5 + 0.30 * u * u + 0.25 * (np.exp(-6 * e) - np.exp(-6 * LIMIT)) / DEN
    d = -(0.675 * np.sqrt(u) + 0.60 * u) / LIMIT - 1.5 * np.exp(-6 * e) / DEN
    dd = (0.3375 / np.sqrt(u) + 0.60) / LIMIT**2 + 9 * np.exp(-6 * e) / DEN
    return val, d, dd


def loss(z):
    """Negative unit reward and two log-ratio derivatives, C1 at zero and the cutoff."""
    ratio = np.exp(np.clip(z, -30, 30))
    r = ratio - 1
    a = np.abs(r)
    s = np.minimum(a / NEAR, 1.0)
    e = a * s * (2 - s)
    de = np.sign(r) * (4 * s - 3 * s * s)
    dde = np.where(a < NEAR, (4 - 6 * s) / NEAR, 0.0)
    value, slope, curvature = _interior(np.minimum(e, TAPER))
    width = LIMIT - TAPER
    v, d, _ = _interior(TAPER)
    A, B = 3 * v + width * d, -2 * v - width * d
    u = np.clip((LIMIT - e) / width, 0, 1)
    edge = e >= TAPER
    value = np.where(edge, u * u * (A + B * u), value)
    slope = np.where(edge, -u * (2 * A + 3 * B * u) / width, slope)
    curvature = np.where(edge, np.where(e < LIMIT, (2 * A + 6 * B * u) / width**2, 0), curvature)
    g = -slope * de * ratio
    h = -(curvature * de**2 + slope * dde) * ratio**2 + g
    return -value, g, h


def tree_loss(raw, label):
    b = np.tanh(raw)
    link = 0.08 * (1 - b * b) / (1 + 0.08 * b)
    _, g, h = loss(np.log1p(0.08 * b) - label)
    return g * link, np.maximum((h - g) * link**2 - 2 * g * b * link, 0.07)


def _adjust_gam(t, side, state):
    season, shape, residual, _ = state
    n, c = len(t), season.c
    # Fit block-specific deviations from the stable EB shape to relative daily transaction levels.
    center = (
        pd.Series(residual[:, 0])
        .where(season.normal)
        .rolling(31, center=True, min_periods=4)
        .median()
        .interpolate(limit_direction="both")
        .to_numpy()
    )
    label = residual[:, 0] - center
    week = np.eye(7)[season.role]
    month = m.dom_basis(c, side == 0, spline=True)
    if side:
        ramp = np.clip((c.dom.to_numpy() - 23) / 7, 0, 1)
        month = np.column_stack([month, ramp * ramp * (3 - 2 * ramp)])
    # Events are exclusive; the weekly/monthly refinement sees ordinary days only.
    ordinary = season.event == 0
    weeks = (week - week[:n][season.recent].mean(axis=0)) * ordinary[:, None]
    months = (month - month[:n][season.recent].mean(axis=0)) * ordinary[:, None]
    # The pooled makeup coefficient in the anchor is already complete.
    event = np.eye(7)[season.event][:, [1, 2, 4, 5, 6]]
    delta = np.zeros(len(c))
    mature = np.where(season.mature == season.mature[-1], 1.0, 0.15)
    fits = []
    for design, half, reg in ((weeks, 55, 2.5), (months, 210, 3.5), (event, 210, 4.0)):
        w = mature * np.exp2(-season.age / half)
        w /= w.sum()
        # On the affine relative-error scale the worst negative loss curvature
        # is bounded analytically on each of the two Hermite joins. Adding its
        # weighted Gram matrix makes each regularized subproblem convex.
        ratio = np.exp(delta[:n] - label)
        jac = ratio[:, None] * design[:n]
        _, slope, dd = _interior(0.0)
        central = dd * (4 / 3) ** 2 + abs(slope) * 2 / NEAR
        v, d, inner = _interior(TAPER)
        span = LIMIT - TAPER
        a, b = 3 * v + span * d, -2 * v - span * d
        curvature = max(central, inner, 2 * a / span**2, (2 * a + 6 * b) / span**2)
        penalty = curvature * ((jac.T * w) @ jac) + reg * np.eye(design.shape[1])

        def objective(beta):
            relative = 1 + design[:n] @ beta
            logratio = np.log(relative) + np.log(ratio)
            v, g, _ = loss(logratio)
            pb = penalty @ beta
            return w @ v + (beta @ pb) / 2, (w * g / relative) @ design[:n] + pb

        limit = 0.20 / max(1.0, np.abs(design).sum(axis=1).max())
        res = minimize(
            objective,
            np.zeros(design.shape[1]),
            jac=True,
            method="L-BFGS-B",
            bounds=[(-limit, limit)] * design.shape[1],
            options={"maxiter": 150, "ftol": 1e-11},
        )
        if not res.success:
            raise ArithmeticError(res.message)
        delta += np.log1p(design @ res.x)
        fits.append(int(res.nit))
    return delta[n:] - np.median(delta[:n][season.recent]), fits


def r6_d1_spline_gam_decoupled_cn(
    train_df, future_df, cutoff_date, *, ledger=None, break_enabled=True
):
    with threadpool_limits(1), m.fit_session():
        ledger = ledger or m.Ledger.read(pd.Timestamp(cutoff_date))
        t, f = m.origin(train_df, future_df, cutoff_date, ledger)
        paths, states = m.paired_core(t, f, spline=True)
        fits = []
        for side, state in enumerate(states):
            delta, nit = _adjust_gam(t, side, state)
            fits.append(nit)
            paths[:, side] *= np.exp(delta)
        return m.frame(
            f,
            paths + break_enabled * m.break_delta(t, f, paths),
            optimizer_iterations=fits,
            purchase_break_gate=m.gate(t)[0],
            cat4_gate=m.gate(t)[1],
        )


def features(t, f, states):
    cols = [
        "dow",
        "dom",
        "dom_frac",
        "holiday_len",
        "holiday_idx",
        "is_makeup_workday",
        "pre1",
        "pre2",
        "post",
    ]
    x = f[cols].to_numpy(float)
    y = t[m.TARGET].to_numpy()
    recent, prior = np.arange(len(t)) >= len(t) - 28, np.arange(len(t)) >= len(t) - 84
    prior &= ~recent
    work = t.eval_slice.eq("normal_workday").to_numpy()
    context = []
    for mask in [
        t.eval_slice.eq("normal_weekend").to_numpy(),
        *[
            work & t.dow.eq(d).to_numpy()
            if d < 5
            else t.eval_slice.eq("normal_weekend").to_numpy() & t.dow.eq(d).to_numpy()
            for d in (0, 4, 5)
        ],
    ]:

        def ratio(period):
            if not (mask & period).any() or not (work & period).any():
                return np.ones(2)
            return y[mask & period].mean(axis=0) / y[work & period].mean(axis=0)

        r = ratio(recent)
        context.extend([*r, *np.log(r / ratio(prior))])
    obs = t.tail(14)
    context.extend(
        [
            obs.consume_amt.sum() / obs[m.TARGET[1]].sum(),
            obs.category4.sum() / obs[m.TARGET[1]].sum(),
            obs.purchase_bank_amt.sum() / obs[m.TARGET[0]].sum(),
        ]
    )
    for col in ["yBalance", "active_users"]:
        context.append(np.log(t[col].tail(7).mean() / t[col].iloc[-35:-28].mean()))
    context.extend(
        [
            t.mfd_7daily_yield.tail(7).mean() - t.mfd_7daily_yield.iloc[-37:-30].mean(),
            t.Interest_1_M.tail(7).mean() - t.Interest_1_M.iloc[-67:-7].median(),
        ]
    )
    for _, _, residual, _ in states:
        context.append(np.median(residual[-7:]) - np.median(residual[-42:-7]))
    return np.column_stack([x, np.arange(1, len(f) + 1), np.tile(context, (len(f), 1))]).astype(
        "float32"
    )


@dataclass
class Block:
    cutoff: pd.Timestamp
    dates: pd.DatetimeIndex
    x: np.ndarray
    anchor: np.ndarray
    labels: np.ndarray


def anchor(t, f, break_enabled=True):
    base, states = m.paired_core(t, f)
    return base + break_enabled * m.break_delta(t, f, base), features(t, f, states)


def blocks(t):
    result = []
    end = t.report_date.iat[-1]
    for start in pd.date_range("2013-11-01", end - 30 * m.DAY, freq="14D"):
        past = t[t.report_date <= start]
        known = t[t.report_date.between(start + m.DAY, start + 30 * m.DAY)]
        if len(past) < 98 or len(known) != 30:
            continue
        f = m.calendar(known.report_date, future=True)
        cache = m._FIT_CACHE.get()
        cache_key = ("history_block", m.fingerprint(past))
        if cache is not None and cache_key in cache:
            base, x = cache[cache_key]
        else:
            base, x = anchor(past, f)
            if cache is not None:
                cache[cache_key] = base, x
        result.append(
            Block(
                start,
                pd.DatetimeIndex(known.report_date),
                x,
                base,
                np.log(known[m.TARGET].to_numpy() / base),
            )
        )
    return result


class CatObjective:
    def calc_ders_range(self, approxes, targets, weights):
        g, h = tree_loss(np.asarray(approxes), np.asarray(targets))
        if weights is not None:
            g, h = g * np.asarray(weights), h * np.asarray(weights)
        return list(zip(-g, -h))


def trees(samples, query, cutoff):
    import lightgbm as lgb
    from catboost import CatBoostRegressor

    x = np.vstack([b.x for b in samples])
    labels = np.vstack([b.labels for b in samples])
    dates = pd.DatetimeIndex(np.concatenate([b.dates for b in samples]))
    if dates.max() > cutoff:
        raise ValueError("Training label unsettled")
    freq = pd.Series(dates).value_counts().reindex(dates).to_numpy()
    weights = (
        np.exp2(-np.asarray((cutoff - dates).days) / 100)
        * np.where(dates >= "2014-03-01", 1.0, 0.22)
        / freq
    )
    weights /= weights.mean()
    digest = blake2b(digest_size=16)
    for array in (x, labels, weights, query):
        digest.update(np.ascontiguousarray(array).tobytes())
    cache_key = ("boosted_residual", cutoff, digest.digest())
    cache = m._FIT_CACHE.get()
    if cache is not None and cache_key in cache:
        return cache[cache_key]

    def objective(raw, dataset):
        g, h = tree_loss(raw, dataset.get_label())
        return g * dataset.get_weight(), h * dataset.get_weight()

    out = np.zeros((len(query), 2))
    for side, y in enumerate(labels.T):
        data = lgb.Dataset(
            x,
            label=y,
            weight=weights,
            params={"max_bin": 23, "feature_pre_filter": False},
            free_raw_data=False,
        )
        for seed in SEEDS:
            params = dict(
                objective=objective,
                verbosity=-1,
                num_threads=1,
                deterministic=True,
                force_col_wise=True,
                seed=seed,
                bagging_freq=1,
                bagging_fraction=0.85,
                feature_fraction=0.78,
                max_depth=3,
                num_leaves=7,
                min_data_in_leaf=20,
                max_bin=23,
                lambda_l2=18.0,
                learning_rate=0.13,
            )
            light = lgb.train(params, data, num_boost_round=14)
            cat = CatBoostRegressor(
                loss_function=CatObjective(),
                eval_metric="RMSE",
                iterations=14,
                depth=3,
                l2_leaf_reg=18.0,
                min_data_in_leaf=20,
                grow_policy="Depthwise",
                bootstrap_type="Bernoulli",
                subsample=0.85,
                rsm=0.78,
                random_seed=seed,
                learning_rate=0.13,
                leaf_estimation_method="Newton",
                leaf_estimation_iterations=1,
                verbose=False,
                thread_count=1,
                allow_writing_files=False,
                border_count=23,
            )
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message="Failed to import numba for optimizing custom metrics and objectives",
                )
                cat.fit(x, y, sample_weight=weights)
            out[:, side] += (
                0.08
                * (
                    np.tanh(light.predict(query, raw_score=True, num_threads=1))
                    + np.tanh(cat.predict(query, thread_count=1))
                )
                / (2 * len(SEEDS))
            )
    if cache is not None:
        cache[cache_key] = out
    return out


def r6_d2_direct_metric_gbdt_resid(
    train_df, future_df, cutoff_date, *, ledger=None, break_enabled=True
):
    with threadpool_limits(1), m.fit_session():
        ledger = ledger or m.Ledger.read(pd.Timestamp(cutoff_date))
        t, f = m.origin(train_df, future_df, cutoff_date, ledger)
        cutoff = t.report_date.iat[-1]
        base, x = anchor(t, f)
        history = blocks(t)
        settled = [b for b in history if b.cutoff >= pd.Timestamp("2014-04-15")]
        validation = settled
        scores = []
        for b in validation:
            fitted = trees([past for past in history if past.dates[-1] <= b.cutoff], b.x, b.cutoff)
            e = abs(np.expm1(np.log1p(ALPHAS[:, None, None] * fitted) - b.labels))
            scores.append(300 * (np.maximum(1 - e / 0.3, 0) ** 2).mean(axis=1) @ WEIGHT)
        alpha = float(ALPHAS[np.argmax(np.mean(scores, axis=0))]) if scores else 0.0
        r = trees(history, x, cutoff)
        if not break_enabled:
            base, _ = anchor(t, f, False)
        inner = np.mean(scores, axis=0).tolist() if scores else []
        if (abs(r) > 0.08).any() or (inner and inner[ALPHAS.tolist().index(alpha)] < inner[0]):
            raise ArithmeticError("Invalid residual or alpha selection")
        return m.frame(
            f,
            base * (1 + alpha * r),
            alpha=alpha,
            inner_pow2=inner,
            validation_origins=[str(b.cutoff.date()) for b in validation],
            anchor_fen=np.rint(base).astype("int64").tolist(),
            purchase_break_gate=m.gate(t)[0],
            cat4_gate=m.gate(t)[1],
        )
