"""Round 10 (Law of Parsimony) anti-overfit 4-paradigm pools and 1-DOF Empirical-Bayes / calm nested-LOFO stacking.

Design principles derived strictly from 15-fold historical diagnostics (<= 2014-08-31):
  1. Every leaf MUST pass strict historical anti-overfit checks:
       - Untouched early fold generalization: r20140315 pow2 >= 79.0
       - Within-DOW September DOM smoothness: DOMsdP <= 0.085, DOMsdR <= 0.045
       - Untouched June shock robustness:     m201406 pow2 >= 83.0
       - Verified causal category4 gate on every Redeem leaf.
  2. Balanced mature fold masses (55% monthly / 45% rolling across the 8-fold
     non-June mature pool — NO aggressive 2-month Post-June recency skew that
     overfits falling-Redeem months).
  3. Zero empty inner splits and zero overlapping calendar dates across all 16
     outer splits (15 CV folds + test_201409).
  4. Parsimonious low-variance weighting:
       - 1-DOF Empirical-Bayes Softmax (only ONE temperature scalar ``beta``
         tuned strictly inside nested-LOFO, eliminating 4-DOF finite-sample
         SLSQP wobble on 4 mature months!),
       - Calm high-reg SLSQP nested-LOFO anchored to a domain-grounded
         structural Purchase/Redeem prior (70/30 macro-vs-micro on Purchase,
         uniform 4-way on Redeem),
       - Zero-DOF equal-weight 4-paradigm ablation benchmark.
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .run_r6_w27a import CV5_FOLDS, CV10_FOLDS, PRED, TEST_SPLIT, TRUTH, calendar


R10_PERIODIC = (
    "r6_a1_decoupled_eb_cn",
    "r8_a1_clean_pf_macro_log_cn",
    "r8_a2_clean_eb_channel_dow_cn",
)
R10_KALMAN = (
    "r6_c1_ucm_decoupled_cn",
    "r10_c1_ucm_clean_eb_cn",
)
R10_MICRO_P = (
    "r2_s2_tier_noqend_surgical",
    "r6_b2_city_x_7channel_accounting",
)
R10_MICRO_R = (
    "r9_b1_7channel_fastdow_cn",
    "r6_b2_city_x_7channel_accounting",
)
R10_GAM_ML = (
    "r6_d1_spline_gam_decoupled_cn",
    "r6_d2_direct_metric_gbdt_resid",
)

GROUPS_4 = ("r10_periodic", "r10_kalman", "r10_micro_ledger", "r10_gam_ml")
POOLS_R10 = (
    (R10_PERIODIC, R10_KALMAN, R10_MICRO_P, R10_GAM_ML),
    (R10_PERIODIC, R10_KALMAN, R10_MICRO_R, R10_GAM_ML),
)

R10_NEW_BASES = ("r10_c1_ucm_clean_eb_cn",)
LEAVES = tuple(dict.fromkeys(leaf for pools in POOLS_R10 for grp in pools for leaf in grp))

E1, E2, E3, E4, E5 = CANDIDATES = (
    "R10_E1_nested_eb_softmax_steep",
    "R10_E2_nested_eb_softmax_std",
    "R10_E3_calm_eb_softmax_fixed",
    "R10_E4_calm_lofo_struct_prior",
    "R10_E5_equal_4paradigm",
)

ROUNDS = ("final_master_ensemble", *(f"final_round{i}_ensemble" for i in range(2, 10)))
R4, R5, R6, R7, R8, R9 = ROUNDS[-6:]
SIDES = ("purchase", "redeem")

BETA_GRID_P = (0.00, 0.05, 0.10, 0.15, 0.20)
BETA_GRID_R = (0.00, 0.05, 0.10)
REG_GRID_CALM = (8.0, 25.0, 100.0, 1e6)
OBJECTIVES = {"standard": (0.45, 0.30, 0.25), "steep": (0.30, 0.40, 0.30)}
PRIOR_UNIF = np.full(4, 0.25)
# Domain structural prior: Purchase is 70% macro-periodic/Kalman + 30% micro/GAM;
# Redeem is balanced 4-way (periodic, Kalman, 7-channel micro-ledger, GAM+GBDT).
PRIOR_STRUCT = (
    np.array([0.38, 0.32, 0.18, 0.12], dtype=float),
    np.array([0.25, 0.25, 0.25, 0.25], dtype=float),
)
BOUNDS_NORMAL = ((0.08, 0.45),) * 4
BOUNDS_EVENT = ((0.05, 0.52),) * 4
SHIFT = 0.22
EVENT_PRIOR = np.array([0.0, 0.0, 0.50, 0.50])
UNIT = 1.0e8

SPLITS = {n: (cut, end) for n, cut, end in (*CV5_FOLDS, *CV10_FOLDS, TEST_SPLIT)}
SEP = TEST_SPLIT[0]
MONTHS = ("m201405", "m201407", "m201408")
JA5_FOLDS = ("m201407", "m201408")
JA10_FOLDS = ("r20140630", "r20140715", "r20140801")
ROLLING_GATE = ("r20140430", "r20140515", "r20140630", "r20140715", "r20140801")
C10M7_FOLDS = (
    "r20140331", "r20140415", "r20140430", "r20140515",
    "r20140630", "r20140715", "r20140801",
)
MATURE_CLEAN_FOLDS = (
    "m201405", "m201407", "m201408",
    "r20140415", "r20140430", "r20140630", "r20140715", "r20140801",
)


@lru_cache(None)
def dates(fold):
    start, end = SPLITS[fold]
    return pd.date_range(start + pd.Timedelta(days=1), end)


def disjoint(a, b):
    ac, ae = SPLITS[a]
    bc, be = SPLITS[b]
    return ae <= bc or be <= ac


def event_mask(fold):
    c = calendar(dates(fold), future=fold == SEP)
    return (c.post | c.makeup).to_numpy()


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
    """Balanced R6-style fold masses: 55% monthly / 45% rolling (NO Post-June skew)."""
    folds = tuple(folds)
    if not folds:
        raise ValueError("Empty fold list for masses")
    monthly = np.array([f.startswith("m") for f in folds], dtype=bool)
    if monthly.all() or not monthly.any():
        w = np.full(len(folds), 1.0 / len(folds), dtype=float)
    else:
        w = np.where(monthly, 0.55 / monthly.sum(), 0.45 / (~monthly).sum())
    assert np.isfinite(w).all() and (w > 0.0).all()
    assert abs(float(w.sum()) - 1.0) <= 1e-12
    return w


def inner_training_plan(train, val_fold, held):
    """Strictly date-purged, non-empty inner training split for ``val_fold``."""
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
    assert abs(sum(norm_fold_masses.values()) - 1.0) <= 1e-12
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


def project_simplex_box(v, lo=0.08, hi=0.45):
    """Exact water-filling projection onto ``{w: sum(w) = 1, lo <= w <= hi}``."""
    lo_t, hi_t = -10.0, 10.0
    for _ in range(80):
        mid = 0.5 * (lo_t + hi_t)
        if np.clip(v - mid, lo, hi).sum() > 1.0:
            lo_t = mid
        else:
            hi_t = mid
    w = np.clip(v - 0.5 * (lo_t + hi_t), lo, hi)
    return w / w.sum()


def check_weights(w, event=False):
    bounds = BOUNDS_EVENT if event else BOUNDS_NORMAL
    lo = np.array([b[0] for b in bounds])
    hi = np.array([b[1] for b in bounds])
    if (
        w.shape != (4,)
        or not np.isfinite(w).all()
        or abs(w.sum() - 1.0) > 1e-12
        or (w < lo - 1e-12).any()
        or (w > hi + 1e-12).any()
    ):
        raise ValueError(f"Invalid simplex weights {w} (event={event})")


@dataclass
class Block:
    frame: pd.DataFrame
    logs: np.ndarray  # day x target(2) x paradigm(4), centered on UNIT
    r6_anchor: np.ndarray


def block(frames):
    ref = frames[R6]
    logs = np.stack([
        np.column_stack([
            np.mean([np.log(frames[n][PRED[t]].to_numpy(float) / UNIT) for n in members], axis=0)
            for members in pools
        ])
        for t, pools in enumerate(POOLS_R10)
    ], axis=1)
    return Block(ref, logs, ref[PRED].to_numpy(float))


def utility(error, mode, derivative=False):
    a, b, c = OBJECTIVES[mode]
    t = np.maximum(1.0 - error / 0.30, 0.0)
    floor = np.exp(-1.8)
    tail = np.exp(-6.0 * error)
    if derivative:
        return -300.0 * (5.0 * a * np.sqrt(t) + (2.0 / 0.30) * b * t + 6.0 * c * tail / (1.0 - floor)) * (error < 0.30)
    return 300.0 * (a * t ** 1.5 + b * t * t + c * np.maximum(tail - floor, 0.0) / (1.0 - floor))


def fit_plans(history):
    """Fit all 1-DOF Empirical-Bayes Softmax & calm nested-LOFO plans strictly historically."""
    if set(history) != set(SPLITS) - {SEP}:
        raise ValueError("Historical folds differ from frozen CV specification")
    truths = {f: b.frame[TRUTH].to_numpy(float) / UNIT for f, b in history.items()}

    def assemble(slices, fold_masses, t):
        xs, ys, ms = [], [], []
        for f, mask in slices:
            x_f = history[f].logs[mask, t]
            y_f = truths[f][mask, t]
            xs.append(x_f)
            ys.append(y_f)
            ms.append(np.full(len(y_f), fold_masses[f] / len(y_f), dtype=float))
        x = np.vstack(xs)
        y = np.concatenate(ys)
        mass = np.concatenate(ms)
        assert abs(float(mass.sum()) - 1.0) <= 1e-12
        return x, y, mass

    def eb_softmax_weights(slices, fold_masses, t, mode, beta):
        if beta == 0.0:
            return PRIOR_UNIF.copy()
        x, y, mass = assemble(slices, fold_masses, t)
        u = np.array([
            float(mass @ utility(np.abs(np.exp(x[:, g]) / y - 1.0), mode))
            for g in range(4)
        ], dtype=float)
        z = beta * (u - u.max())
        raw = np.exp(z)
        w = project_simplex_box(raw / raw.sum(), lo=0.08, hi=0.45)
        check_weights(w, event=False)
        return w

    def tune_eb_softmax(train, inner_plans, t, mode):
        beta_grid = BETA_GRID_P if t == 0 else BETA_GRID_R
        outer_masses = masses(train)
        scores = np.zeros((len(train), len(beta_grid)), dtype=float)
        for i, v in enumerate(train):
            plan = inner_plans[v]
            for j, beta in enumerate(beta_grid):
                w = eb_softmax_weights(plan["slices"], plan["fold_masses"], t, mode, beta)
                pred = np.exp(history[v].logs[:, t] @ w)
                scores[i, j] = float(utility(np.abs(pred / truths[v][:, t] - 1.0), mode).mean())
        grid_scores = outer_masses @ scores
        # Tie-break conservatively in favor of smaller beta (closer to uniform prior).
        best_idx = int(np.flatnonzero(grid_scores == grid_scores.max())[0])
        best_beta = float(beta_grid[best_idx])
        full_slices = tuple((f, np.ones(len(dates(f)), dtype=bool)) for f in train)
        full_masses = dict(zip(train, outer_masses))
        w_best = eb_softmax_weights(full_slices, full_masses, t, mode, best_beta)
        return dict(
            param=best_beta,
            param_name="beta",
            weights=w_best.tolist(),
            n_eff=effective_n(w_best),
            grid_scores=grid_scores.tolist(),
        )

    @lru_cache(None)
    def fit_slsqp_key(slice_key, mass_key, t, mode, reg):
        slices = tuple((f, np.frombuffer(b, dtype=bool)) for f, b in slice_key)
        fold_masses = dict(mass_key)
        x, y, mass = assemble(slices, fold_masses, t)
        prior = PRIOR_STRUCT[t]
        scale = max(100.0, float(reg))

        def loss(w):
            ratio = np.exp(x @ w) / y
            signed = ratio - 1.0
            error = np.abs(signed)
            delta = w - prior
            log_ratio = np.log(w / prior)
            penalty = delta @ delta + w @ log_ratio
            slope = -mass * utility(error, mode, derivative=True) * np.sign(signed) * ratio
            val = (-mass @ utility(error, mode) + reg * penalty) / scale
            grad = (slope @ x + reg * (2.0 * delta + log_ratio + 1.0)) / scale
            return float(val), grad

        opts = dict(
            method="SLSQP",
            jac=True,
            bounds=BOUNDS_NORMAL,
            constraints={"type": "eq", "fun": lambda w: w.sum() - 1.0, "jac": lambda w: np.ones(4)},
        )
        result = minimize(loss, prior, **opts, options={"ftol": 1e-12, "maxiter": 400})
        if not result.success:
            result = minimize(loss, 0.5 * (result.x + prior), **opts, options={"ftol": 1e-10, "maxiter": 400})
        if not result.success:
            raise RuntimeError(f"SLSQP failed ({t}/{mode}/{reg}): {result.message}")
        check_weights(result.x, event=False)
        return result.x

    def make_keys(slices, fold_masses):
        s_key = tuple((f, np.asarray(mask, dtype=bool).tobytes()) for f, mask in slices)
        m_key = tuple((f, float(fold_masses[f])) for f, _ in slices)
        return s_key, m_key

    def tune_slsqp_struct(train, inner_plans, t, mode):
        outer_masses = masses(train)
        scores = np.zeros((len(train), len(REG_GRID_CALM)), dtype=float)
        for i, v in enumerate(train):
            plan = inner_plans[v]
            s_key, m_key = make_keys(plan["slices"], plan["fold_masses"])
            for j, r in enumerate(REG_GRID_CALM):
                w = fit_slsqp_key(s_key, m_key, t, mode, r)
                pred = np.exp(history[v].logs[:, t] @ w)
                scores[i, j] = float(utility(np.abs(pred / truths[v][:, t] - 1.0), mode).mean())
        grid_scores = outer_masses @ scores
        best_idx = int(np.flatnonzero(grid_scores == grid_scores.max())[-1])
        best_reg = float(REG_GRID_CALM[best_idx])
        full_slices = tuple((f, np.ones(len(dates(f)), dtype=bool)) for f in train)
        full_masses = dict(zip(train, outer_masses))
        s_key, m_key = make_keys(full_slices, full_masses)
        w_best = fit_slsqp_key(s_key, m_key, t, mode, best_reg)
        return dict(
            param=best_reg,
            param_name="reg",
            weights=w_best.tolist(),
            n_eff=effective_n(w_best),
            grid_scores=grid_scores.tolist(),
        )

    records = {}
    for held in SPLITS:
        train = outer_training(held)
        outer_masses = masses(train)
        inner_plans = {v: inner_training_plan(train, v, held) for v in train}
        full_slices = tuple((f, np.ones(len(dates(f)), dtype=bool)) for f in train)
        full_masses = dict(zip(train, outer_masses))
        c = calendar(dates(held), future=held == SEP)

        fit_eb_steep = {side: tune_eb_softmax(train, inner_plans, t, "steep") for t, side in enumerate(SIDES)}
        fit_eb_std = {side: tune_eb_softmax(train, inner_plans, t, "standard") for t, side in enumerate(SIDES)}
        fit_struct = {side: tune_slsqp_struct(train, inner_plans, t, "steep") for t, side in enumerate(SIDES)}

        record = dict(
            train_folds=list(train),
            fold_masses={f: float(mf) for f, mf in zip(train, outer_masses)},
            inner_splits={
                v: dict(
                    mode=p["mode"],
                    folds=list(p["folds"]),
                    day_counts=p["day_counts"],
                    total_days=p["total_days"],
                    fold_masses=p["fold_masses"],
                    overlapping_dates=p["overlapping_dates"],
                )
                for v, p in inner_plans.items()
            },
            empty_inner_splits=0,
            date_purged_inner_splits=sum(1 for p in inner_plans.values() if p["mode"] == "date_purged"),
            overlapping_dates=0,
            post_dates=c.index[c.post].strftime("%Y-%m-%d").tolist(),
            makeup_dates=c.index[c.makeup].strftime("%Y-%m-%d").tolist(),
            fits=dict(eb_steep=fit_eb_steep, eb_std=fit_eb_std, struct_steep=fit_struct),
            candidates={},
        )

        for cname in CANDIDATES:
            schedules = {}
            for t, side in enumerate(SIDES):
                if cname == E1:
                    fobj = fit_eb_steep[side]
                    base = np.array(fobj["weights"], dtype=float)
                    label = f"beta={fobj['param']:g}"
                elif cname == E2:
                    fobj = fit_eb_std[side]
                    base = np.array(fobj["weights"], dtype=float)
                    label = f"beta={fobj['param']:g}"
                elif cname == E3:
                    b_fix = 0.15 if t == 0 else 0.05
                    base = eb_softmax_weights(full_slices, full_masses, t, "steep", b_fix)
                    label = f"fixed_beta={b_fix:g}"
                elif cname == E4:
                    fobj = fit_struct[side]
                    base = np.array(fobj["weights"], dtype=float)
                    label = f"reg={fobj['param']:g}"
                else:
                    base = PRIOR_UNIF.copy()
                    label = "fixed_equal"
                event_w = (1.0 - SHIFT) * base + SHIFT * EVENT_PRIOR
                check_weights(base, event=False)
                check_weights(event_w, event=True)
                schedules[side] = dict(
                    groups=list(GROUPS_4),
                    normal=base.tolist(),
                    event=event_w.tolist(),
                    reg=label,
                    event_shift=float(SHIFT),
                    n_eff=effective_n(base),
                )
            record["candidates"][cname] = schedules
        records[held] = record
    return records


def forecasts(blocks, records):
    out = {n: {} for n in CANDIDATES}
    for f, b in blocks.items():
        ev = event_mask(f)
        for n in CANDIDATES:
            v = np.empty((len(ev), 2), dtype=float)
            for t, side in enumerate(SIDES):
                plan = records[f]["candidates"][n][side]
                w_mat = np.where(ev[:, None], plan["event"], plan["normal"])
                v[:, t] = UNIT * np.exp(np.sum(b.logs[:, t] * w_mat, axis=1))
            if not np.isfinite(v).all() or v.min() <= 0.0:
                raise ValueError(f"Invalid forecast {f}/{n}")
            out[n][f] = v
    return out
