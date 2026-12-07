"""Wave W30 (Round 7) paradigm pools and zero-empty-split mature nested-LOFO stacking."""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .run_r6_w27a import CV5_FOLDS, CV10_FOLDS, PRED, TEST_SPLIT, TRUTH


R7_PERIODIC = ("r7_a1_decoupled_eb_v2", "r7_a2_decoupled_pf_macro_v2")
R7_KALMAN = ("r7_c1_bivariate_ucm_var_cn",)
R7_MICRO = ("r7_b1_6channel_decoupled_accounting", "r7_b2_tier_turnover_decoupled")
R7_GAM = ("r7_d1_spline_gam_v2", "r7_d2_direct_metric_ml_v2")
LEGACY_ORTH = (
    ("r2_s2_tier_noqend_surgical", "r2_s5_gam_noqend_surgical"),
    ("r3_b2_tier_x_channel_break", "r2_s5_gam_noqend_surgical"),
)

GROUPS_4 = ("r7_periodic", "r7_kalman_var", "r7_micro_ledger", "r7_gam_ml")
GROUPS_5 = (*GROUPS_4, "legacy_orth")
POOLS_4 = (
    (R7_PERIODIC, R7_KALMAN, R7_MICRO, R7_GAM),
    (R7_PERIODIC, R7_KALMAN, R7_MICRO, R7_GAM),
)
POOLS_5 = (
    (*POOLS_4[0], LEGACY_ORTH[0]),
    (*POOLS_4[1], LEGACY_ORTH[1]),
)

BASES = (*R7_PERIODIC, *R7_KALMAN, *R7_MICRO, *R7_GAM)
LEGACY_LEAVES = tuple(dict.fromkeys(leaf for pool in LEGACY_ORTH for leaf in pool))
LEAVES = (*BASES, *LEGACY_LEAVES)

E1, E2, E3, E4, E5 = CANDIDATES = (
    "R7_E1_equal_4paradigm",
    "R7_E2_mature_lofo_4paradigm",
    "R7_E3_mature_lofo_4paradigm_steep",
    "R7_E4_5paradigm_orth_lofo",
    "R7_E5_r6_hedged_lofo",
)
ROUNDS = ("final_master_ensemble", *(f"final_round{i}_ensemble" for i in range(2, 7)))
R4, R5, R6 = ROUNDS[-3:]
SIDES = ("purchase", "redeem")

REG_GRID = (0.5, 2.0, 8.0, 25.0, 100.0, 1e6)
OBJECTIVES = {"standard": (0.45, 0.30, 0.25), "steep": (0.30, 0.40, 0.30)}
PRIOR_4 = np.full(4, 0.25)
PRIOR_5 = np.array([0.22, 0.22, 0.22, 0.22, 0.12])
BOUNDS_4 = ((0.08, 0.48),) * 4
BOUNDS_5 = ((0.08, 0.45),) * 4 + ((0.04, 0.25),)
R6_HEDGE = 0.15
UNIT = 1.0e8

SPLITS = {n: (cut, end) for n, cut, end in (*CV5_FOLDS, *CV10_FOLDS, TEST_SPLIT)}
SEP = TEST_SPLIT[0]
MONTHS = ("m201405", "m201407", "m201408")
ROLLING_MATURE = tuple(n for n, cut, _ in CV10_FOLDS if cut >= pd.Timestamp("2014-04-30"))
ROLLING_STRICT_NOJUNE = ("r20140430", "r20140630", "r20140715", "r20140801")
MATURE_CLEAN_FOLDS = (
    "m201405", "m201407", "m201408",
    "r20140415", "r20140430", "r20140630", "r20140715", "r20140801",
)
FIT_SPECS = {
    "4p_standard": (4, "standard", PRIOR_4, BOUNDS_4),
    "4p_steep": (4, "steep", PRIOR_4, BOUNDS_4),
    "5p_steep": (5, "steep", PRIOR_5, BOUNDS_5),
}


@lru_cache(None)
def dates(fold):
    start, end = SPLITS[fold]
    return pd.date_range(start + pd.Timedelta(days=1), end)


def disjoint(a, b):
    ac, ae = SPLITS[a]
    bc, be = SPLITS[b]
    return ae <= bc or be <= ac


def outer_training(held):
    keep = tuple(f for f in MATURE_CLEAN_FOLDS if disjoint(f, held))
    if not keep:
        raise ValueError(f"Empty outer training pool for {held}")
    held_days = dates(held)
    june_days = dates("m201406")
    for f in keep:
        f_days = dates(f)
        assert f in MATURE_CLEAN_FOLDS and f != SEP
        assert f_days.intersection(held_days).empty
        assert f_days.intersection(june_days).empty
        assert f_days[-1] <= pd.Timestamp("2014-08-31")
    return keep


def masses(folds):
    monthly = np.array([f.startswith("m") for f in folds])
    if monthly.all() or not monthly.any():
        return np.full(len(folds), 1.0 / len(folds))
    return np.where(monthly, 0.55 / monthly.sum(), 0.45 / (~monthly).sum())


def inner_training_plan(train, val_fold, held):
    """Build a strictly date-purged, non-empty inner training split for `val_fold`.

    Uses whole disjoint folds from `train` whenever at least one whole fold is
    disjoint from `val_fold`. For the six splits involving `r20140715` where no
    whole fold is disjoint, purges overlapping calendar dates at the day level
    from `train` (guaranteed non-empty because `r20140415` is in the 8-fold pool).
    """
    val_days = dates(val_fold)
    held_days = dates(held)
    june_days = dates("m201406")
    whole = tuple(f for f in train if disjoint(f, val_fold))
    if whole:
        mode = "whole_fold"
        slices = tuple((f, np.ones(len(dates(f)), dtype=bool)) for f in whole)
    else:
        mode = "date_purged"
        parts = []
        for f in train:
            mask = ~dates(f).isin(val_days)
            if mask.any():
                parts.append((f, mask))
        slices = tuple(parts)
    if not slices:
        raise ValueError(f"Empty inner training split for held={held}, val={val_fold}")

    kept_folds = tuple(f for f, _ in slices)
    base_masses = masses(kept_folds)
    day_counts = {}
    raw_fold_masses = {}
    for m_f, (f, mask) in zip(base_masses, slices):
        kept_days = dates(f)[mask]
        assert len(kept_days) > 0
        assert kept_days.intersection(val_days).empty
        assert kept_days.intersection(held_days).empty
        assert kept_days.intersection(june_days).empty
        assert kept_days[-1] <= pd.Timestamp("2014-08-31")
        day_counts[f] = int(len(kept_days))
        raw_fold_masses[f] = float(m_f * len(kept_days) / len(dates(f)))
    total_raw = sum(raw_fold_masses.values())
    norm_fold_masses = {f: v / total_raw for f, v in raw_fold_masses.items()}
    return dict(
        mode=mode,
        slices=slices,
        folds=kept_folds,
        day_counts=day_counts,
        total_days=int(sum(day_counts.values())),
        fold_masses=norm_fold_masses,
        overlapping_dates=0,
    )


def check_weights(w, bounds):
    k = len(bounds)
    lo = np.array([b[0] for b in bounds])
    hi = np.array([b[1] for b in bounds])
    if (w.shape != (k,) or not np.isfinite(w).all() or abs(w.sum() - 1.0) > 1e-12
            or (w < lo - 1e-12).any() or (w > hi + 1e-12).any()):
        raise ValueError(f"Invalid simplex weights {w} for bounds {bounds}")


@dataclass
class Block:
    frame: pd.DataFrame
    logs4: np.ndarray  # day x target x 4 pure R7 paradigms
    logs5: np.ndarray  # day x target x (4 R7 + legacy_orth)
    r6_anchor: np.ndarray


def block(frames):
    ref = frames[R6]

    def stack_logs(pools):
        return np.stack([
            np.column_stack([
                np.mean([np.log(frames[n][PRED[t]].to_numpy() / UNIT) for n in members], axis=0)
                for members in target_pools
            ])
            for t, target_pools in enumerate(pools)
        ], axis=1)

    return Block(ref, stack_logs(POOLS_4), stack_logs(POOLS_5), ref[PRED].to_numpy())


def utility(error, mode, derivative=False):
    a, b, c = OBJECTIVES[mode]
    t = np.maximum(1.0 - error / 0.3, 0.0)
    floor = np.exp(-1.8)
    tail = np.exp(-6.0 * error)
    if derivative:
        return -300.0 * (5.0 * a * np.sqrt(t) + (2.0 / 0.3) * b * t + 6.0 * c * tail / (1.0 - floor)) * (error < 0.3)
    return 300.0 * (a * t ** 1.5 + b * t * t + c * np.maximum(tail - floor, 0.0) / (1.0 - floor))


def fit_plans(history):
    """Fit all outer and inner LOFO plans strictly on historical folds <= 2014-08-31."""
    if set(history) != set(SPLITS) - {SEP}:
        raise ValueError("Historical folds differ from the frozen CV specification")
    truths = {f: b.frame[TRUTH].to_numpy() / UNIT for f, b in history.items()}

    def logs_for(f, k, t):
        return history[f].logs4[:, t] if k == 4 else history[f].logs5[:, t]

    def solve_weights(x, y, mass, prior, bounds, mode, reg):
        k = len(prior)
        scale = max(100.0, reg)

        def loss(w):
            ratio = np.exp(x @ w) / y
            signed = ratio - 1.0
            error = abs(signed)
            delta = w - prior
            log_ratio = np.log(w / prior)
            penalty = delta @ delta + w @ log_ratio
            slope = -mass * utility(error, mode, derivative=True) * np.sign(signed) * ratio
            return (
                (-mass @ utility(error, mode) + reg * penalty) / scale,
                (slope @ x + reg * (2.0 * delta + log_ratio + 1.0)) / scale,
            )

        opts = dict(
            method="SLSQP",
            jac=True,
            bounds=list(bounds),
            constraints={"type": "eq", "fun": lambda w: w.sum() - 1.0, "jac": lambda w: np.ones(k)},
        )
        result = minimize(loss, prior, **opts, options={"ftol": 1e-12, "maxiter": 400})
        if not result.success:
            result = minimize(loss, (result.x + prior) / 2.0, **opts, options={"ftol": 1e-10, "maxiter": 400})
        if not result.success:
            raise RuntimeError(f"Optimization failed ({mode}/{reg}): {result.message}")
        check_weights(result.x, bounds)
        return result.x

    def slice_design(slice_spec, k, t, fold_masses):
        xs, ys, ws = [], [], []
        for f, mask in slice_spec:
            n_kept = int(mask.sum())
            xs.append(logs_for(f, k, t)[mask])
            ys.append(truths[f][mask, t])
            ws.append(np.full(n_kept, fold_masses[f] / n_kept))
        w_vec = np.concatenate(ws)
        assert abs(w_vec.sum() - 1.0) <= 1e-12
        return np.vstack(xs), np.concatenate(ys), w_vec

    @lru_cache(None)
    def fit_outer(train, spec_name, t, reg):
        k, mode, prior, bounds = FIT_SPECS[spec_name]
        f_masses = dict(zip(train, masses(train)))
        slices = tuple((f, np.ones(len(dates(f)), dtype=bool)) for f in train)
        x, y, mass = slice_design(slices, k, t, f_masses)
        return solve_weights(x, y, mass, prior, bounds, mode, reg)

    @lru_cache(None)
    def tune_for_train(train, spec_name, t):
        k, mode, prior, bounds = FIT_SPECS[spec_name]
        scores_mat = np.zeros((len(train), len(REG_GRID)))
        for vi, val_fold in enumerate(train):
            plan = inner_training_plan(train, val_fold, val_fold)
            x_in, y_in, w_in = slice_design(plan["slices"], k, t, plan["fold_masses"])
            for ri, reg in enumerate(REG_GRID):
                w = solve_weights(x_in, y_in, w_in, prior, bounds, mode, reg)
                pred = np.exp(logs_for(val_fold, k, t) @ w)
                scores_mat[vi, ri] = utility(abs(pred / truths[val_fold][:, t] - 1.0), mode).mean()
        grid_scores = masses(train) @ scores_mat
        reg = REG_GRID[np.flatnonzero(grid_scores == grid_scores.max())[-1]]
        weights = fit_outer(train, spec_name, t, reg)
        return dict(
            reg=float(reg),
            weights=weights.tolist(),
            inner_scores_by_fold=dict(zip(train, scores_mat.tolist())),
            grid_scores=grid_scores.tolist(),
        )

    records = {}
    for held in SPLITS:
        train = outer_training(held)
        inner_audit = {}
        for val_fold in train:
            plan = inner_training_plan(train, val_fold, held)
            inner_audit[val_fold] = {
                "mode": plan["mode"],
                "folds": list(plan["folds"]),
                "day_counts": plan["day_counts"],
                "total_days": plan["total_days"],
                "fold_masses": plan["fold_masses"],
                "overlapping_dates": plan["overlapping_dates"],
            }
        empty_count = sum(1 for info in inner_audit.values() if info["total_days"] == 0)
        assert empty_count == 0
        record = dict(
            train_folds=list(train),
            fold_masses=dict(zip(train, masses(train).tolist())),
            inner_splits=inner_audit,
            empty_inner_splits=0,
            date_purged_inner_splits=sum(1 for info in inner_audit.values() if info["mode"] == "date_purged"),
            fits={},
            candidates={},
        )
        for spec_name in FIT_SPECS:
            record["fits"][spec_name] = {
                side: tune_for_train(train, spec_name, t) for t, side in enumerate(SIDES)
            }

        for name in CANDIDATES:
            schedules = {}
            for side in SIDES:
                if name == E1:
                    w = PRIOR_4.tolist()
                    reg = None
                    groups = GROUPS_4
                elif name == E2:
                    fitted = record["fits"]["4p_standard"][side]
                    w, reg, groups = fitted["weights"], fitted["reg"], GROUPS_4
                elif name in (E3, E5):
                    fitted = record["fits"]["4p_steep"][side]
                    w, reg, groups = fitted["weights"], fitted["reg"], GROUPS_4
                elif name == E4:
                    fitted = record["fits"]["5p_steep"][side]
                    w, reg, groups = fitted["weights"], fitted["reg"], GROUPS_5
                else:
                    raise ValueError(name)
                check_weights(np.array(w), BOUNDS_5 if name == E4 else BOUNDS_4)
                entry = dict(groups=list(groups), weights=w, reg=reg)
                if name == E5:
                    entry["r6_hedge_weight"] = R6_HEDGE
                    entry["r7_e3_weight"] = 1.0 - R6_HEDGE
                schedules[side] = entry
            record["candidates"][name] = schedules
        records[held] = record
    return records


def forecasts(blocks, records):
    out = {n: {} for n in CANDIDATES}
    for f, b in blocks.items():
        n_days = len(b.frame)
        for n in CANDIDATES:
            if n == E5:
                v = UNIT * np.exp((1.0 - R6_HEDGE) * np.log(out[E3][f] / UNIT)
                                  + R6_HEDGE * np.log(b.r6_anchor / UNIT))
            else:
                v = np.empty((n_days, 2))
                src_logs = b.logs5 if n == E4 else b.logs4
                for t, side in enumerate(SIDES):
                    weights = np.array(records[f]["candidates"][n][side]["weights"])
                    v[:, t] = UNIT * np.exp(src_logs[:, t] @ weights)
            if not np.isfinite(v).all() or v.min() <= 0:
                raise ValueError(f"Invalid forecast {f}/{n}")
            out[n][f] = v
    return out
