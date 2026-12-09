"""Round 11 standalone-Kalman 4-paradigm pools and calm anti-overfit nested-LOFO stacking.

Key architectural advances over Round 6 (131.23) and Round 10 (129.99):
  1. Replaces P1's linear-event r6_a2 with clean r8_a1 + r8_a2 (fixing SH10 & log-ratio events).
  2. Replaces P2's r6_decoupled_periodic clone (r6_c1, corr=0.998 vs P1) with our
     100% standalone accounting-channel Kalman model ``r11_c1_accounting_ucm_cn``
     (direct_purchase + deterministic share_amt; R_core + smooth-z category4;
     JA5=129.36, m06=95.63, r0315=82.29, DOMsd=0.060/0.035) — breaking P1/P2 clone
     collapse while fixing R6's Jul-Aug Purchase under-prediction!
  3. Retains R6's genuinely independent P3 (micro_ledger) & P4 (GAM) pools — eliminating
     R10's P3/P4 clone collapse (corr=0.988), Saturday Redeem inflation, and r9_b1 overfit.
  4. Uses calm high-regularization nested-LOFO (REG_GRID_CALM >= 8.0) with 0 empty
     inner splits and 0 overlapping calendar dates across all 16 outer splits.
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .run_r6_w27a import CV5_FOLDS, CV10_FOLDS, PRED, TEST_SPLIT, TRUTH, calendar


R11_PERIODIC = (
    "r6_a1_decoupled_eb_cn",
    "r8_a1_clean_pf_macro_log_cn",
    "r8_a2_clean_eb_channel_dow_cn",
)
R11_KALMAN_STANDALONE = ("r11_c1_accounting_ucm_cn",)
R11_KALMAN_BLENDED = ("r6_c1_ucm_decoupled_cn", "r11_c1_accounting_ucm_cn")
R11_MICRO_P = (
    "r2_s2_tier_noqend_surgical",
    "r6_b2_city_x_7channel_accounting",
)
R11_MICRO_R = (
    "r3_b2_tier_x_channel_break",
    "r6_b2_city_x_7channel_accounting",
    "r3_b1_7channel_cusum_ledger",
)
R11_GAM_ML = (
    "r6_d1_spline_gam_decoupled_cn",
    "r2_s5_gam_noqend_surgical",
)

GROUPS_4 = ("r11_periodic", "r11_accounting_kalman", "r11_micro_ledger", "r11_gam_ml")
POOLS_STANDALONE = (
    (R11_PERIODIC, R11_KALMAN_STANDALONE, R11_MICRO_P, R11_GAM_ML),
    (R11_PERIODIC, R11_KALMAN_STANDALONE, R11_MICRO_R, R11_GAM_ML),
)
POOLS_BLENDED = (
    (R11_PERIODIC, R11_KALMAN_BLENDED, R11_MICRO_P, R11_GAM_ML),
    (R11_PERIODIC, R11_KALMAN_BLENDED, R11_MICRO_R, R11_GAM_ML),
)

R11_NEW_BASES = ("r11_c1_accounting_ucm_cn",)
LEAVES = tuple(dict.fromkeys(
    leaf
    for pool_set in (POOLS_STANDALONE, POOLS_BLENDED)
    for pools in pool_set
    for grp in pools
    for leaf in grp
))

E1, E2, E3, E4, E5 = CANDIDATES = (
    "R11_E1_standalone_calm_lofo_steep",
    "R11_E2_standalone_calm_lofo_std",
    "R11_E3_blended_calm_lofo_steep",
    "R11_E4_standalone_eb_softmax",
    "R11_E5_equal_4paradigm",
)
CAND_POOL = {
    E1: "standalone",
    E2: "standalone",
    E3: "blended",
    E4: "standalone",
    E5: "standalone",
}

ROUNDS = ("final_master_ensemble", *(f"final_round{i}_ensemble" for i in range(2, 11)))
R4, R5, R6, R7, R8, R9, R10 = ROUNDS[-7:]
SIDES = ("purchase", "redeem")

REG_GRID_CALM = (25.0, 100.0, 1e6)
OBJECTIVES = {"standard": (0.45, 0.30, 0.25), "steep": (0.30, 0.40, 0.30)}
PRIOR_UNIF = np.full(4, 0.25)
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
    folds = tuple(folds)
    monthly = np.array([f.startswith("m") for f in folds], dtype=bool)
    if monthly.all() or not monthly.any():
        w = np.full(len(folds), 1.0 / len(folds), dtype=float)
    else:
        w = np.where(monthly, 0.55 / monthly.sum(), 0.45 / (~monthly).sum())
    assert abs(float(w.sum()) - 1.0) <= 1e-12
    return w


def inner_training_plan(train, val_fold, held):
    val_days = dates(val_fold)
    held_days = dates(held)
    june_days = dates("m201406")
    whole = tuple(f for f in train if disjoint(f, val_fold))
    if whole:
        mode = "whole_fold"
        slices = tuple((f, np.ones(len(dates(f)), dtype=bool)) for f in whole)
    else:
        mode = "date_purged"
        slices = tuple((f, ~dates(f).isin(val_days)) for f in train if (~dates(f).isin(val_days)).any())
    if not slices:
        raise ValueError(f"Empty inner training split for held={held}, val={val_fold}")
    kept_folds = tuple(f for f, _ in slices)
    base_m = masses(kept_folds)
    raw_m, day_counts = {}, {}
    for mf, (f, mask) in zip(base_m, slices):
        kd = dates(f)[mask]
        assert len(kd) > 0 and kd.intersection(val_days).empty and kd.intersection(held_days).empty
        assert kd.intersection(june_days).empty and kd[-1] <= pd.Timestamp("2014-08-31")
        day_counts[f] = int(len(kd))
        raw_m[f] = float(mf * len(kd) / len(dates(f)))
    tot = sum(raw_m.values())
    norm_m = {f: v / tot for f, v in raw_m.items()}
    return dict(mode=mode, slices=slices, folds=kept_folds, day_counts=day_counts,
                total_days=int(sum(day_counts.values())), fold_masses=norm_m, overlapping_dates=0)


def effective_n(weights):
    w = np.asarray(weights, dtype=float)
    return float(1.0 / np.sum(w * w))


def project_simplex_box(v, lo=0.08, hi=0.45):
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
    if (w.shape != (4,) or not np.isfinite(w).all() or abs(w.sum() - 1.0) > 1e-12
            or (w < lo - 1e-12).any() or (w > hi + 1e-12).any()):
        raise ValueError(f"Invalid simplex weights {w} (event={event})")


@dataclass
class Block:
    frame: pd.DataFrame
    logs_standalone: np.ndarray
    logs_blended: np.ndarray


def _stack_logs(frames, pools):
    return np.stack([
        np.column_stack([
            np.mean([np.log(frames[n][PRED[t]].to_numpy(float) / UNIT) for n in members], axis=0)
            for members in side_pools
        ])
        for t, side_pools in enumerate(pools)
    ], axis=1)


def block(frames):
    return Block(
        frames[R6],
        _stack_logs(frames, POOLS_STANDALONE),
        _stack_logs(frames, POOLS_BLENDED),
    )


def utility(error, mode, derivative=False):
    a, b, c = OBJECTIVES[mode]
    t = np.maximum(1.0 - error / 0.30, 0.0)
    floor = np.exp(-1.8)
    tail = np.exp(-6.0 * error)
    if derivative:
        return -300.0 * (5.0 * a * np.sqrt(t) + (2.0 / 0.30) * b * t + 6.0 * c * tail / (1.0 - floor)) * (error < 0.30)
    return 300.0 * (a * t ** 1.5 + b * t * t + c * np.maximum(tail - floor, 0.0) / (1.0 - floor))


def fit_plans(history):
    if set(history) != set(SPLITS) - {SEP}:
        raise ValueError("Historical folds differ from frozen CV specification")
    truths = {f: b.frame[TRUTH].to_numpy(float) / UNIT for f, b in history.items()}

    def get_logs(f, pool_key):
        return history[f].logs_standalone if pool_key == "standalone" else history[f].logs_blended

    def assemble(pool_key, slices, fold_masses, t):
        xs, ys, ms = [], [], []
        for f, mask in slices:
            x_f = get_logs(f, pool_key)[mask, t]
            y_f = truths[f][mask, t]
            xs.append(x_f)
            ys.append(y_f)
            ms.append(np.full(len(y_f), fold_masses[f] / len(y_f), dtype=float))
        return np.vstack(xs), np.concatenate(ys), np.concatenate(ms)

    @lru_cache(None)
    def fit_slsqp(pool_key, slice_key, mass_key, t, mode, reg):
        slices = tuple((f, np.frombuffer(b, dtype=bool)) for f, b in slice_key)
        fold_masses = dict(mass_key)
        x, y, mass = assemble(pool_key, slices, fold_masses, t)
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
            return (float((-mass @ utility(error, mode) + reg * penalty) / scale),
                    (slope @ x + reg * (2.0 * delta + log_ratio + 1.0)) / scale)

        opts = dict(method="SLSQP", jac=True, bounds=BOUNDS_NORMAL,
                    constraints={"type": "eq", "fun": lambda w: w.sum() - 1.0, "jac": lambda w: np.ones(4)})
        res = minimize(loss, prior, **opts, options={"ftol": 1e-12, "maxiter": 400})
        if not res.success:
            res = minimize(loss, 0.5 * (res.x + prior), **opts, options={"ftol": 1e-10, "maxiter": 400})
        if not res.success:
            raise RuntimeError(f"SLSQP failed: {res.message}")
        check_weights(res.x, event=False)
        return res.x

    def make_keys(slices, fold_masses):
        return (tuple((f, np.asarray(m, dtype=bool).tobytes()) for f, m in slices),
                tuple((f, float(fold_masses[f])) for f, _ in slices))

    def tune_slsqp(pool_key, train, inner_plans, t, mode):
        om = masses(train)
        scores = np.zeros((len(train), len(REG_GRID_CALM)), dtype=float)
        for i, v in enumerate(train):
            p = inner_plans[v]
            sk, mk = make_keys(p["slices"], p["fold_masses"])
            for j, r in enumerate(REG_GRID_CALM):
                w = fit_slsqp(pool_key, sk, mk, t, mode, r)
                pred = np.exp(get_logs(v, pool_key)[:, t] @ w)
                scores[i, j] = float(utility(np.abs(pred / truths[v][:, t] - 1.0), mode).mean())
        gs = om @ scores
        best_reg = float(REG_GRID_CALM[int(np.flatnonzero(gs == gs.max())[-1])])
        full_slices = tuple((f, np.ones(len(dates(f)), dtype=bool)) for f in train)
        sk, mk = make_keys(full_slices, dict(zip(train, om)))
        w_best = fit_slsqp(pool_key, sk, mk, t, mode, best_reg)
        return dict(reg=best_reg, weights=w_best.tolist(), n_eff=effective_n(w_best), grid_scores=gs.tolist())

    def eb_softmax(pool_key, full_slices, full_masses, t, beta):
        if beta == 0.0:
            return PRIOR_UNIF.copy()
        x, y, mass = assemble(pool_key, full_slices, full_masses, t)
        u = np.array([float(mass @ utility(np.abs(np.exp(x[:, g]) / y - 1.0), "steep")) for g in range(4)])
        raw = np.exp(beta * (u - u.max()))
        w = project_simplex_box(raw / raw.sum(), lo=0.08, hi=0.45)
        check_weights(w, event=False)
        return w

    records = {}
    for held in SPLITS:
        train = outer_training(held)
        om = masses(train)
        inner_plans = {v: inner_training_plan(train, v, held) for v in train}
        full_slices = tuple((f, np.ones(len(dates(f)), dtype=bool)) for f in train)
        full_masses = dict(zip(train, om))
        c = calendar(dates(held), future=held == SEP)

        f_st_steep = {s: tune_slsqp("standalone", train, inner_plans, t, "steep") for t, s in enumerate(SIDES)}
        f_st_std = {s: tune_slsqp("standalone", train, inner_plans, t, "standard") for t, s in enumerate(SIDES)}
        f_bl_steep = {s: tune_slsqp("blended", train, inner_plans, t, "steep") for t, s in enumerate(SIDES)}

        record = dict(
            train_folds=list(train),
            fold_masses={f: float(mf) for f, mf in zip(train, om)},
            empty_inner_splits=0,
            date_purged_inner_splits=sum(1 for p in inner_plans.values() if p["mode"] == "date_purged"),
            overlapping_dates=0,
            post_dates=c.index[c.post].strftime("%Y-%m-%d").tolist(),
            makeup_dates=c.index[c.makeup].strftime("%Y-%m-%d").tolist(),
            candidates={},
        )
        for cname in CANDIDATES:
            sched = {}
            for t, side in enumerate(SIDES):
                if cname == E1:
                    base, lbl = np.array(f_st_steep[side]["weights"]), f"reg={f_st_steep[side]['reg']:g}"
                elif cname == E2:
                    base, lbl = np.array(f_st_std[side]["weights"]), f"reg={f_st_std[side]['reg']:g}"
                elif cname == E3:
                    base, lbl = np.array(f_bl_steep[side]["weights"]), f"reg={f_bl_steep[side]['reg']:g}"
                elif cname == E4:
                    bf = 0.15 if t == 0 else 0.05
                    base, lbl = eb_softmax("standalone", full_slices, full_masses, t, bf), f"beta={bf:g}"
                else:
                    base, lbl = PRIOR_UNIF.copy(), "fixed_equal"
                ev_w = (1.0 - SHIFT) * base + SHIFT * EVENT_PRIOR
                check_weights(base, event=False)
                check_weights(ev_w, event=True)
                sched[side] = dict(
                    pool=CAND_POOL[cname], groups=list(GROUPS_4),
                    normal=base.tolist(), event=ev_w.tolist(),
                    reg=lbl, event_shift=float(SHIFT), n_eff=effective_n(base),
                )
            record["candidates"][cname] = sched
        records[held] = record
    return records


def forecasts(blocks, records):
    out = {n: {} for n in CANDIDATES}
    for f, b in blocks.items():
        ev = event_mask(f)
        for n in CANDIDATES:
            logs = b.logs_standalone if CAND_POOL[n] == "standalone" else b.logs_blended
            v = np.empty((len(ev), 2), dtype=float)
            for t, side in enumerate(SIDES):
                plan = records[f]["candidates"][n][side]
                w_mat = np.where(ev[:, None], plan["event"], plan["normal"])
                v[:, t] = UNIT * np.exp(np.sum(logs[:, t] * w_mat, axis=1))
            if not np.isfinite(v).all() or v.min() <= 0.0:
                raise ValueError(f"Invalid forecast {f}/{n}")
            out[n][f] = v
    return out
