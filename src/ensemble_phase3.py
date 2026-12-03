"""Phase 3 model pool and deterministic, date-purged ensemble estimators."""

from dataclasses import dataclass
from functools import lru_cache
import hashlib

import numpy as np
from scipy.optimize import minimize, minimize_scalar


# Two different constructions per paradigm, in a fixed order, before meta-fitting.
# The first eight are the representatives explicitly specified for the equal blend.
PAIRS = {
    "balance_tier": ("w25_f2_tier_segqend_whale", "w2_f1_tier_bottomup_qend"),
    "city": ("w25_f1_city_segqend_whale", "w2_f2_city_bottomup_qend"),
    "structural_eb": ("w2_a1_whale_eb_periodic", "w2_a3_user_yield_eb"),
    "state_space": ("w25_c_sarimax_segqend_500k", "w2_c2_kalman_ucm_qend_yield"),
    "spline_gam": ("w25_e_gam_segqend_500k", "w2_e1_spline_gam_qend_whale"),
    "residual_gbdt": ("w2_d1_lgbm_resid_l1", "w2_d4_catboost_comp_simshare"),
    "accounting": ("w25_b_comp_segqend_simshare", "w2_b1_comp_eb_simshare"),
    "metric": ("w25_g1_metric_segqend_500k", "w2_g3_metric_end2end_comp"),
}
MODELS = tuple(pair[i] for i in range(2) for pair in PAIRS.values())
GROUP = {m: group for group, pair in PAIRS.items() for m in pair}
STRATEGIES = (
    "ens_1_equal_geom_8paradigms", "ens_2_trimmed_geom_pool",
    "ens_3_target_simplex_geom", "ens_4_target_simplex_bagged",
    "ens_5_power_mean_comparison", "ens_6_regime_aware_blend",
    "ens_7_scale_calibration_audit",
)
S1, S2, S3, S4, S5, S6, S7 = STRATEGIES
POWERS = (0., 1., .5, -.5)
CONFIGS = ((.25, 24.), (.35, 24.), (.25, 6.), (.35, 6.))
TOL = .2
N_BOOT = 60
BLOCK = 7
PRIOR = np.array([1 / (len(PAIRS) * len(PAIRS[GROUP[m]])) for m in MODELS])
TARGET_WEIGHT = np.array([.45, .55])
EXP_FLOOR = np.exp(-1.8)


def utility(ratio):
    """Requested fit objective in 30-day points, evaluated without smoothing."""
    err = np.abs(ratio - 1.)
    lin = np.maximum(1 - err / .3, 0.)
    return 300 * (.35 * lin + .25 * lin**1.5
                  + .20 * np.maximum(np.exp(-6 * err) - EXP_FLOOR, 0.) / (1 - EXP_FLOOR)
                  + .10 * (1 + np.cos(np.pi * np.minimum(err / .3, 1.))))


def utility_derivative(ratio):
    err = np.abs(ratio - 1.)
    lin = np.maximum(1 - err / .3, 0.)
    slope = (.35 / .3 + .375 / .3 * np.sqrt(lin)
             + 1.2 * np.exp(-6 * err) / (1 - EXP_FLOOR)
             + .1 * np.pi / .3 * np.sin(np.pi * np.minimum(err / .3, 1.)))
    return -300 * np.sign(ratio - 1.) * ratio * slope * (err < .3)


def split_folds(frame, indices):
    """Purge the entire validation date interval, also for every inner split."""
    sub = frame.iloc[indices]
    dates = sub.report_date.to_numpy()
    folds = sub.fold.to_numpy()
    for fold in np.unique(folds):
        val = folds == fold
        low, high = dates[val].min(), dates[val].max()
        train = ~val & ((dates < low) | (dates > high))
        if not train.any() or np.intersect1d(dates[train], dates[val]).size:
            raise ValueError(f"Invalid nested split for {fold}")
        yield fold, indices[train], indices[val]


def project(weights, cap):
    """Euclidean projection of each row onto the capped simplex."""
    low = weights.min(axis=-1, keepdims=True) - cap
    high = weights.max(axis=-1, keepdims=True)
    for _ in range(52):
        mid = (low + high) * .5
        over = np.clip(weights - mid, 0, cap).sum(axis=-1, keepdims=True) > 1.
        low, high = np.where(over, mid, low), np.where(over, high, mid)
    return np.clip(weights - (low + high) * .5, 0., cap)


@lru_cache(maxsize=None)
def starts(cap):
    rng = np.random.default_rng(231573)
    n = len(PRIOR)
    draws = np.vstack([PRIOR, np.eye(n), rng.dirichlet(np.full(n, .25), 160),
                       rng.dirichlet(np.full(n, 1.5), 64)])
    return project(draws, cap)


def bootstrap_counts(frame, indices):
    """Resample contiguous, non-wrapping blocks within each retained origin/run."""
    local = frame.iloc[indices]
    fold = local.fold.to_numpy()
    days = local.report_date.to_numpy(dtype="datetime64[D]").astype(int)
    seed = int.from_bytes(hashlib.sha256(indices.astype("<i8").tobytes()).digest()[:8], "little")
    rng = np.random.default_rng(seed)
    runs = np.split(np.arange(len(local)), np.flatnonzero((fold[1:] != fold[:-1])
                                                         | (np.diff(days) != 1)) + 1)
    counts = np.zeros((N_BOOT, len(local)))
    for run in runs:
        length = min(BLOCK, len(run))
        # Sample from all legal blocks; a random crop avoids a fixed last partial block.
        n_blocks = (len(run) + length - 1) // length + 1
        offsets = rng.integers(len(run) - length + 1, size=(N_BOOT, n_blocks))
        blocks = (offsets[:, :, None] + np.arange(length)).reshape(N_BOOT, -1)
        crop = rng.integers(length, size=(N_BOOT, 1)) + np.arange(len(run))
        positions = run[np.take_along_axis(blocks, crop, axis=1)]
        np.add.at(counts, (np.arange(N_BOOT)[:, None], positions), 1)
    if not (counts.sum(axis=1) == len(local)).all():
        raise AssertionError("Bootstrap size mismatch")
    return counts / len(local)


def optimize_weights(design, masses, cap, strength):
    """Dirichlet initialization and SLSQP refinement on the exact penalized score."""
    bank = starts(cap)
    scores = utility(np.exp(design @ bank.T))
    penalty = strength * ((bank - PRIOR)**2).sum(axis=1)
    ranks = masses @ scores - penalty
    solution = []
    bounds = [(0., cap)] * len(PRIOR)
    ones = np.ones_like(PRIOR)
    simplex = {"type": "eq", "fun": lambda w: w.sum() - 1., "jac": lambda w: ones}
    for mass, rank in zip(masses, ranks):
        start = bank[rank.argmax()]
        def objective(w):
            ratio = np.exp(design @ w)
            value = mass @ utility(ratio) - strength * np.sum((w - PRIOR)**2)
            grad = (mass * utility_derivative(ratio)) @ design - 2 * strength * (w - PRIOR)
            return -value, -grad

        best, best_loss = start, objective(start)[0]
        for w0 in (start, PRIOR):
            result = minimize(objective, w0, jac=True, bounds=bounds, constraints=simplex,
                              method="SLSQP", options={"maxiter": 65, "ftol": 2e-7})
            if np.isfinite(result.fun) and abs(result.x.sum() - 1.) < 1e-7:
                value = objective(result.x)[0]
                if value < best_loss:
                    best, best_loss = result.x, value
        solution.append(best)
    arr = np.array(solution)
    if not (np.allclose(arr.sum(axis=1), 1.) and arr.min() >= -1e-8 and arr.max() <= cap + 1e-8):
        raise AssertionError("Invalid capped-simplex fit")
    return arr.mean(axis=0)


def power_mean(logs, weights, p=0.):
    # Center by a per-row reference for both numerical precision and scale invariance.
    ref = logs[:, :1, :]
    delta = logs - ref
    if p == 0.:
        offset = np.einsum("nmt,tm->nt", delta, weights)
    else:
        offset = np.log1p(np.einsum("nmt,tm->nt", np.expm1(p * delta), weights)) / p
    return np.exp(ref[:, 0, :] + offset)


def robust(logs, selected, median_fraction):
    ordered = np.sort(logs[:, selected, :], axis=1)
    trimmed = ordered[:, 2:-2].mean(axis=1)
    return np.exp((1 - median_fraction) * trimmed + median_fraction * np.median(ordered, axis=1))


def robust_weights(logs, selected):
    """Integer twelfths of log-weight, assigned separately by day and target."""
    ranks = np.argsort(logs[:, selected, :], axis=1, kind="stable")
    indices = np.asarray(selected)[ranks]
    result = np.zeros_like(logs, dtype=np.int64)
    units = np.array([0, 0, 1, 1, 4, 4, 1, 1, 0, 0])
    np.put_along_axis(result, indices, np.broadcast_to(units[None, :, None], ranks.shape), axis=1)
    if (result.sum(axis=1) != 12).any():
        raise AssertionError("Invalid trimmed/median log-weights")
    return result


def specialists(logs):
    # Geometric pairs within state-space and direct metric paradigms. The
    # requested lead specialist gets 75% and the second construction gets 25%.
    return np.exp(.75 * logs[:, [3, 7], :] + .25 * logs[:, [11, 15], :])


def scalar_calibration(base, truth):
    ratios = base / truth
    # Include all absolute-error and truncation kinks and refine grid-local peaks.
    grid = np.unique(np.clip(np.r_[np.linspace(.96, 1.04, 161), 1 / ratios,
                                   .7 / ratios, 1.3 / ratios, 1.], .96, 1.04))
    scores = utility(grid[:, None] * ratios).mean(axis=1)
    options = [(float(s), float(c)) for s, c in zip(scores, grid)]
    for i in np.flatnonzero((scores[1:-1] >= scores[:-2]) & (scores[1:-1] >= scores[2:])) + 1:
        fit = minimize_scalar(lambda c: -utility(c * ratios).mean(),
                              bounds=(grid[i-1], grid[i+1]), method="bounded",
                              options={"xatol": 1e-11})
        options.append((-fit.fun, fit.x))
    return max(options, key=lambda item: (item[0], -abs(item[1] - 1.)))[1]


@dataclass
class Fit:
    cap: float
    strength: float
    simplex: np.ndarray
    bag: np.ndarray
    selected: list
    power: float
    beta: list
    scale: np.ndarray
    inner_scores: list

    def predict(self, logs, regime):
        eq = np.exp(logs[:, :8].mean(axis=1))
        bag = power_mean(logs, self.bag)
        routed = bag.copy()
        experts = specialists(logs)
        for j, beta in enumerate(self.beta):
            mask = regime == j + 1
            routed[mask] += beta * (experts[mask, j] - bag[mask])
        variants = {f"power_{p:g}": power_mean(logs, self.bag, p) for p in POWERS}
        return {S1: eq, S2: robust(logs, self.selected, .5), S3: power_mean(logs, self.simplex),
                S4: bag, S5: variants[f"power_{self.power:g}"], S6: routed, S7: bag * self.scale,
                "trim20": robust(logs, self.selected, 0.), "median": robust(logs, self.selected, 1.),
                **variants}

    def params(self, name):
        eq = np.r_[np.full(8, 1/8), np.zeros(8)]
        weights = (np.stack([eq, eq]) if name == S1 else
                   self.simplex if name == S3 else self.bag)
        return {
            "model_order": MODELS, "purchase": weights[0].tolist() if name != S2 else None,
            "redeem": weights[1].tolist() if name != S2 else None,
            "cap": self.cap if name in STRATEGIES[2:] else None,
            "lambda": self.strength if name in STRATEGIES[2:] else None,
            "power": self.power if name == S5 else 0.,
            "scale": self.scale.tolist() if name == S7 else [1., 1.],
            "beta_holiday_makeup": self.beta if name == S6 else [0., 0.],
            "expert_lead_secondary_weights": [.75, .25] if name == S6 else None,
            "selected_top10": [MODELS[i] for i in self.selected] if name == S2 else None,
            "rank_weights_low_to_high": [0., 0., 1/12, 1/12, 1/3, 1/3, 1/12, 1/12, 0., 0.]
            if name == S2 else None,
            "n_bootstraps": N_BOOT if name in STRATEGIES[3:] else 0,
            "inner_cap_lambda_fit_scores": self.inner_scores if name in STRATEGIES[2:] else None,
        }


class Engine:
    def __init__(self, frame, logs, regime):
        self.frame, self.logs, self.regime = frame, logs, regime
        self.truth = frame[["true_purchase", "true_redeem"]].to_numpy()
        self.design = logs - np.log(self.truth[:, None, :])
        self.simplex_cache = {}
        self.fit_cache = {}

    def simplex(self, ix, config, bag=False):
        key = (tuple(ix), config, bag)
        if key not in self.simplex_cache:
            masses = bootstrap_counts(self.frame, ix) if bag else np.full((1, len(ix)), 1 / len(ix))
            self.simplex_cache[key] = np.stack([
                optimize_weights(np.ascontiguousarray(self.design[ix, :, t]), masses, *config)
                for t in range(2)])
        return self.simplex_cache[key]

    def fit(self, ix):
        key = tuple(ix)
        if key in self.fit_cache:
            return self.fit_cache[key]
        # Search cap/penalty on inner held-out origins only. Every call to split_folds
        # inherits its parent's purges. Equal mean of validation-fold scores.
        splits = list(split_folds(self.frame, ix))
        values = []
        for cfg in CONFIGS:
            fold_values = []
            for _, tr, val in splits:
                pred = power_mean(self.logs[val], self.simplex(tr, cfg))
                fold_values.append(utility(pred / self.truth[val]).mean(axis=0) @ TARGET_WEIGHT)
            values.append(float(np.mean(fold_values)))
        cfg = next(cfg for cfg, v in zip(CONFIGS, values) if v >= max(values) - TOL)
        simplex = self.simplex(ix, cfg)
        bag = self.simplex(ix, cfg, True)
        logs, truth = self.logs[ix], self.truth[ix]
        base = power_mean(logs, bag)
        # Top-ten pool always includes all eight designated representatives.
        secondary = utility(np.exp(self.design[ix, 8:, :])).mean(axis=0) @ TARGET_WEIGHT
        selected = list(range(8)) + (8 + np.argsort(-secondary, kind="stable")[:2]).tolist()
        power_scores = [utility(power_mean(logs, bag, p) / truth).mean(axis=0) @ TARGET_WEIGHT
                        for p in POWERS]
        power = next(p for p, v in zip(POWERS, power_scores) if v >= max(power_scores) - TOL)
        expert = specialists(logs)
        beta = []
        for j in range(2):
            active = self.regime[ix] == j + 1
            grid = np.linspace(0., .5, 21)
            if active.any():
                delta = expert[active, j] - base[active]
                ratios = (base[active] + grid[:, None, None] * delta) / truth[active]
                # Four points of shrinkage scaled by seven pseudo-observations.
                scores = utility(ratios).mean(axis=1) @ TARGET_WEIGHT - 28 * grid**2 / active.sum()
                beta.append(float(grid[np.argmax(scores)]))
            else:
                beta.append(0.)
        scale = np.array([scalar_calibration(base[:, t], truth[:, t]) for t in range(2)])
        fit = Fit(*cfg, simplex, bag, selected, power, beta, scale, values)
        self.fit_cache[key] = fit
        return fit
