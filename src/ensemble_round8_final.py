"""Wave W32 (Round 8) diversity-enforced 4-paradigm pools and zero-empty-split nested-LOFO stacking."""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .run_r6_w27a import CV5_FOLDS, CV10_FOLDS, PRED, TEST_SPLIT, TRUTH


R8_PERIODIC = (
    "r6_a1_decoupled_eb_cn",
    "r8_a1_clean_pf_macro_log_cn",
    "r8_a2_clean_eb_channel_dow_cn",
)
R8_STATESPACE_FULL = (
    "r8_c1_standalone_ucm_cn",
    "r8_c2_standalone_sarimax_ets_cn",
)
R8_STATESPACE_SHARP = ("r8_c1_standalone_ucm_cn",)
R8_MICRO = (
    "r8_b1_standalone_7channel_cn",
    "r8_b2_standalone_tier_count_ticket_cn",
)
R8_GAM_P = ("r8_d1_standalone_tv_pspline_gam_cn",)
R8_GAM_R = (
    "r8_d1_standalone_tv_pspline_gam_cn",
    "r8_d2_standalone_direct_gbdt_mlp_cn",
)

GROUPS_4 = ("r8_periodic", "r8_statespace", "r8_micro_ledger", "r8_gam_ml")
POOLS_FULL = (
    (R8_PERIODIC, R8_STATESPACE_FULL, R8_MICRO, R8_GAM_P),
    (R8_PERIODIC, R8_STATESPACE_FULL, R8_MICRO, R8_GAM_R),
)
POOLS_SHARP = (
    (R8_PERIODIC, R8_STATESPACE_SHARP, R8_MICRO, R8_GAM_P),
    (R8_PERIODIC, R8_STATESPACE_SHARP, R8_MICRO, R8_GAM_R),
)

R8_BASES = (
    "r8_a1_clean_pf_macro_log_cn",
    "r8_a2_clean_eb_channel_dow_cn",
    "r8_b1_standalone_7channel_cn",
    "r8_b2_standalone_tier_count_ticket_cn",
    "r8_c1_standalone_ucm_cn",
    "r8_c2_standalone_sarimax_ets_cn",
    "r8_d1_standalone_tv_pspline_gam_cn",
    "r8_d2_standalone_direct_gbdt_mlp_cn",
)
LEAVES = ("r6_a1_decoupled_eb_cn", *R8_BASES)

E1, E2, E3, E4, E5 = CANDIDATES = (
    "R8_E1_equal_4paradigm_full",
    "R8_E2_equal_4paradigm_sharp",
    "R8_E3_lofo_4paradigm_full_std",
    "R8_E4_lofo_4paradigm_sharp_steep",
    "R8_E5_r6_hedged_lofo",
)
CANDIDATE_POOL_KEY = {
    E1: "full",
    E2: "sharp",
    E3: "full",
    E4: "sharp",
    E5: "sharp",
}

ROUNDS = ("final_master_ensemble", *(f"final_round{i}_ensemble" for i in range(2, 8)))
R4, R5, R6, R7 = ROUNDS[-4:]
SIDES = ("purchase", "redeem")

REG_GRID = (2.0, 8.0, 25.0, 100.0, 1e6)
OBJECTIVES = {"standard": (0.45, 0.30, 0.25), "steep": (0.30, 0.40, 0.30)}
PRIOR_4 = np.full(4, 0.25)
BOUNDS_4 = ((0.12, 0.45),) * 4
R6_HEDGE = 0.15
UNIT = 1.0e8

SPLITS = {n: (cut, end) for n, cut, end in (*CV5_FOLDS, *CV10_FOLDS, TEST_SPLIT)}
SEP = TEST_SPLIT[0]
MONTHS = ("m201405", "m201407", "m201408")
C10M7_FOLDS = (
    "r20140331", "r20140415", "r20140430", "r20140515",
    "r20140630", "r20140715", "r20140801",
)
C10M_0430_FOLDS = tuple(n for n, cut, _ in CV10_FOLDS if cut >= pd.Timestamp("2014-04-30"))
MATURE_CLEAN_FOLDS = (
    "m201405", "m201407", "m201408",
    "r20140415", "r20140430", "r20140630", "r20140715", "r20140801",
)
FIT_SPECS = {
    "full_std": ("full", "standard", PRIOR_4, BOUNDS_4),
    "sharp_steep": ("sharp", "steep", PRIOR_4, BOUNDS_4),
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
    disjoint from `val_fold`. Otherwise purges overlapping calendar dates at the
    day level from `train` (guaranteed non-empty because `r20140415` is in the
    8-fold mature clean pool).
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


def effective_n(weights):
    w = np.asarray(weights, dtype=float)
    return float(1.0 / np.sum(w * w))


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
    logs_full: np.ndarray   # day x target x 4 (POOLS_FULL)
    logs_sharp: np.ndarray  # day x target x 4 (POOLS_SHARP)
    r6_anchor: np.ndarray   # day x target (final_round6_ensemble)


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

    return Block(ref, stack_logs(POOLS_FULL), stack_logs(POOLS_SHARP), ref[PRED].to_numpy())


def utility(error, mode, derivative=False):
    a, b, c = OBJECTIVES[mode]
    t = np.maximum(1.0 - error / 0.3, 0.0)
    floor = np.exp(-1.8)
    tail = np.exp(-6.0 * error)
    if derivative:
        return -300.0 * (5.0 * a * np.sqrt(t) + (2.0 / 0.3) * b * t + 6.0 * c * tail / (1.0 - floor)) * (error < 0.3)
    return 300.0 * (a * t ** 1.5 + b * t * t + c * np.maximum(tail - floor, 0.0) / (1.0 - floor))


def paradigm_correlations(history):
    """Compute MJA log-residual Pearson correlation matrices across the 4 independent paradigms."""
    truth_log = np.vstack([np.log(history[f].frame[TRUTH].to_numpy() / UNIT) for f in MONTHS])
    out = {}
    for pool_key, attr in (("full", "logs_full"), ("sharp", "logs_sharp")):
        stacked = np.vstack([getattr(history[f], attr) for f in MONTHS])  # (93, 2, 4)
        res_p = stacked[:, 0, :] - truth_log[:, [0]]
        res_r = stacked[:, 1, :] - truth_log[:, [1]]
        corr_p = np.corrcoef(res_p.T)
        corr_r = np.corrcoef(res_r.T)
        corr_m = 0.5 * (corr_p + corr_r)
        off_mask = ~np.eye(4, dtype=bool)
        out[pool_key] = dict(
            groups=list(GROUPS_4),
            corr_purchase=corr_p.tolist(),
            corr_redeem=corr_r.tolist(),
            corr_mean=corr_m.tolist(),
            max_off_purchase=float(corr_p[off_mask].max()),
            max_off_redeem=float(corr_r[off_mask].max()),
            max_off_mean=float(corr_m[off_mask].max()),
            min_off_mean=float(corr_m[off_mask].min()),
        )
    return out


def correlation_table(corr_info):
    """Flatten paradigm correlation matrices into a clean audit CSV table."""
    rows = []
    for pool_key in ("full", "sharp"):
        info = corr_info[pool_key]
        cp = np.asarray(info["corr_purchase"])
        cr = np.asarray(info["corr_redeem"])
        cm = np.asarray(info["corr_mean"])
        for i, gi in enumerate(GROUPS_4):
            for j, gj in enumerate(GROUPS_4):
                rows.append(dict(
                    pool=pool_key,
                    paradigm_i=gi,
                    paradigm_j=gj,
                    is_off_diagonal=bool(i != j),
                    corr_purchase=float(cp[i, j]),
                    corr_redeem=float(cr[i, j]),
                    corr_mean=float(cm[i, j]),
                ))
    return pd.DataFrame(rows)


def fit_plans(history):
    """Fit all outer and inner LOFO plans strictly on historical folds <= 2014-08-31."""
    if set(history) != set(SPLITS) - {SEP}:
        raise ValueError("Historical folds differ from the frozen CV specification")
    truths = {f: b.frame[TRUTH].to_numpy() / UNIT for f, b in history.items()}

    def logs_for(f, pool_key, t):
        return history[f].logs_full[:, t] if pool_key == "full" else history[f].logs_sharp[:, t]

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

    def slice_design(slice_spec, pool_key, t, fold_masses):
        xs, ys, ws = [], [], []
        for f, mask in slice_spec:
            n_kept = int(mask.sum())
            xs.append(logs_for(f, pool_key, t)[mask])
            ys.append(truths[f][mask, t])
            ws.append(np.full(n_kept, fold_masses[f] / n_kept))
        w_vec = np.concatenate(ws)
        assert abs(w_vec.sum() - 1.0) <= 1e-12
        return np.vstack(xs), np.concatenate(ys), w_vec

    @lru_cache(None)
    def fit_outer(train, spec_name, t, reg):
        pool_key, mode, prior, bounds = FIT_SPECS[spec_name]
        f_masses = dict(zip(train, masses(train)))
        slices = tuple((f, np.ones(len(dates(f)), dtype=bool)) for f in train)
        x, y, mass = slice_design(slices, pool_key, t, f_masses)
        return solve_weights(x, y, mass, prior, bounds, mode, reg)

    @lru_cache(None)
    def tune_for_train(train, spec_name, t):
        pool_key, mode, prior, bounds = FIT_SPECS[spec_name]
        scores_mat = np.zeros((len(train), len(REG_GRID)))
        for vi, val_fold in enumerate(train):
            plan = inner_training_plan(train, val_fold, val_fold)
            x_in, y_in, w_in = slice_design(plan["slices"], pool_key, t, plan["fold_masses"])
            for ri, reg in enumerate(REG_GRID):
                w = solve_weights(x_in, y_in, w_in, prior, bounds, mode, reg)
                pred = np.exp(logs_for(val_fold, pool_key, t) @ w)
                scores_mat[vi, ri] = utility(abs(pred / truths[val_fold][:, t] - 1.0), mode).mean()
        grid_scores = masses(train) @ scores_mat
        reg = REG_GRID[np.flatnonzero(grid_scores == grid_scores.max())[-1]]
        weights = fit_outer(train, spec_name, t, reg)
        return dict(
            reg=float(reg),
            weights=weights.tolist(),
            n_eff=effective_n(weights),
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
        overlap_count = sum(info["overlapping_dates"] for info in inner_audit.values())
        assert empty_count == 0 and overlap_count == 0
        record = dict(
            train_folds=list(train),
            fold_masses=dict(zip(train, masses(train).tolist())),
            inner_splits=inner_audit,
            empty_inner_splits=0,
            overlapping_dates=0,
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
                if name in (E1, E2):
                    w = PRIOR_4.tolist()
                    reg = None
                elif name == E3:
                    fitted = record["fits"]["full_std"][side]
                    w, reg = fitted["weights"], fitted["reg"]
                elif name in (E4, E5):
                    fitted = record["fits"]["sharp_steep"][side]
                    w, reg = fitted["weights"], fitted["reg"]
                else:
                    raise ValueError(name)
                w_arr = np.array(w, dtype=float)
                check_weights(w_arr, BOUNDS_4)
                entry = dict(
                    pool=CANDIDATE_POOL_KEY[name],
                    groups=list(GROUPS_4),
                    weights=w,
                    reg=reg,
                    n_eff=effective_n(w_arr),
                    min_weight=float(w_arr.min()),
                    max_weight=float(w_arr.max()),
                )
                if name == E5:
                    entry["r6_hedge_weight"] = R6_HEDGE
                    entry["r8_e4_weight"] = 1.0 - R6_HEDGE
                    w_5way = np.append((1.0 - R6_HEDGE) * w_arr, R6_HEDGE)
                    entry["n_eff_5way"] = effective_n(w_5way)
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
                v = UNIT * np.exp(
                    (1.0 - R6_HEDGE) * np.log(out[E4][f] / UNIT)
                    + R6_HEDGE * np.log(b.r6_anchor / UNIT)
                )
            else:
                v = np.empty((n_days, 2))
                src_logs = b.logs_full if CANDIDATE_POOL_KEY[n] == "full" else b.logs_sharp
                for t, side in enumerate(SIDES):
                    weights = np.array(records[f]["candidates"][n][side]["weights"])
                    v[:, t] = UNIT * np.exp(src_logs[:, t] @ weights)
            if not np.isfinite(v).all() or v.min() <= 0:
                raise ValueError(f"Invalid forecast {f}/{n}")
            out[n][f] = v
    return out
