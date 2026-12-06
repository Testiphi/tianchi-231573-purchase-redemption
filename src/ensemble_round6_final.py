"""W28 fixed paradigm pools and date-purged, target-specific nested stacking."""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .run_r6_w27a import CV5_FOLDS, CV10_FOLDS, PRED, TEST_SPLIT, TRUTH, calendar


PERIODIC = ("r6_a1_decoupled_eb_cn", "r6_a2_decoupled_pf_macro_cn")
KALMAN = ("r6_c1_ucm_decoupled_cn",)
GAM = ("r6_d1_spline_gam_decoupled_cn", "r2_s5_gam_noqend_surgical")
CITY = "r6_b2_city_x_7channel_accounting"
GROUPS = ("r6_periodic", "r6_kalman", "micro_ledger", "gam_ml")
POOLS = (
    (PERIODIC, KALMAN, ("r2_s2_tier_noqend_surgical", CITY), GAM),
    (PERIODIC, KALMAN, ("r3_b2_tier_x_channel_break", CITY, "r3_b1_7channel_cusum_ledger"), GAM),
)
LEAVES = tuple(dict.fromkeys(leaf for pools in POOLS for pool in pools for leaf in pool))
BASES = (*PERIODIC, *KALMAN, "r6_b1_tier_x_channel_decoupled", CITY, GAM[0],
         "r6_d2_direct_metric_gbdt_resid")
E1, E2, E3, E4, E5 = CANDIDATES = (
    "R6_E1_equal_4paradigm", "R6_E2_mature_lofo_4paradigm", "R6_E3_mature_lofo_post_routed",
    "R6_E4_mature_lofo_steep", "R6_E5_r4_anchored_post_routed",
)
ROUNDS = ("final_master_ensemble", *(f"final_round{i}_ensemble" for i in range(2, 6)))
R4, R5 = ROUNDS[-2:]
SIDES = ("purchase", "redeem")
REG_GRID = (0.5, 2.0, 8.0, 25.0, 100.0, 1e6)
OBJECTIVES = {"standard": (.45, .30, .25), "steep": (.30, .40, .30)}
PRIOR = np.full(4, .25)
SHIFT = .22
ANCHOR = .22
EVENT_PRIOR = np.array([0., 0., .5, .5])
UNIT = 1.e8
SPLITS = {n: (cut, end) for n, cut, end in (*CV5_FOLDS, *CV10_FOLDS, TEST_SPLIT)}
SEP = TEST_SPLIT[0]
MONTHS = ("m201405", "m201407", "m201408")
ROLLING_MATURE = tuple(n for n, cut, _ in CV10_FOLDS if cut >= pd.Timestamp("2014-04-30"))
# This five-fold evaluation definition reproduces the specified R4 reference of 130.15.
ROLLING_GATE = ("r20140430", "r20140515", "r20140630", "r20140715", "r20140801")


def dates(fold):
    start, end = SPLITS[fold]
    return pd.date_range(start + pd.Timedelta(days=1), end)


def disjoint(a, b):
    ac, ae = SPLITS[a]
    bc, be = SPLITS[b]
    return ae <= bc or be <= ac


MATURE_CLEAN_FOLDS = (*MONTHS, *(f for f in ROLLING_MATURE if disjoint(f, "m201406")))


def training(pool, held):
    keep = tuple(f for f in pool if disjoint(f, held))
    for f in keep:
        assert f in MATURE_CLEAN_FOLDS and f != SEP
        assert dates(f).intersection(dates(held)).empty
        assert dates(f).intersection(dates("m201406")).empty
        assert dates(f)[-1] <= pd.Timestamp("2014-08-31")
    return keep


def masses(folds):
    monthly = np.array([f.startswith("m") for f in folds])
    if monthly.all() or not monthly.any():
        return np.full(len(folds), 1. / len(folds))
    return np.where(monthly, .55 / monthly.sum(), .45 / (~monthly).sum())


def event_mask(fold):
    c = calendar(dates(fold), future=fold == SEP)
    return (c.post | c.makeup).to_numpy()


def check_weights(w, event=False):
    lo, hi = (.05, .52) if event else (.08, .48)
    if (w.shape != (4,) or not np.isfinite(w).all() or abs(w.sum() - 1.) > 1e-12
            or w.min() < lo - 1e-12 or w.max() > hi + 1e-12):
        raise ValueError(f"Invalid simplex weights {w}")


@dataclass
class Block:
    frame: pd.DataFrame
    logs: np.ndarray  # day x target x paradigm, centered on a fixed fen unit
    anchor: np.ndarray


def block(frames):
    ref = frames[R4]
    logs = np.stack([
        np.column_stack([np.mean([np.log(frames[n][PRED[t]].to_numpy() / UNIT)
                                  for n in members], axis=0) for members in pools])
        for t, pools in enumerate(POOLS)
    ], axis=1)
    return Block(ref, logs, ref[PRED].to_numpy())


def utility(error, mode, derivative=False):
    a, b, c = OBJECTIVES[mode]
    t = np.maximum(1. - error / .3, 0.)
    floor = np.exp(-1.8)
    tail = np.exp(-6. * error)
    if derivative:
        return -300. * (5.*a*np.sqrt(t) + (2./.3)*b*t + 6.*c*tail/(1.-floor)) * (error < .3)
    return 300. * (a*t**1.5 + b*t*t + c*np.maximum(tail-floor, 0.)/(1.-floor))


def fit_plans(history):
    """Fit without access to any September leaf forecasts, outcomes or gate results."""
    if set(history) != set(SPLITS) - {SEP}:
        raise ValueError("Historical folds differ from the frozen CV specification")
    truths = {f: b.frame[TRUTH].to_numpy() / UNIT for f, b in history.items()}

    @lru_cache(None)
    def design(train, t):
        return (np.vstack([history[f].logs[:, t] for f in train]),
                np.concatenate([truths[f][:, t] for f in train]),
                np.concatenate([np.full(len(truths[f]), m/len(truths[f]))
                                for m, f in zip(masses(train), train)]))

    @lru_cache(None)
    def fit(train, t, mode, reg):
        # With zero eligible dates, all positive penalties have the same unique minimizer.
        if not train:
            return PRIOR
        x, y, mass = design(train, t)
        scale = max(100., reg)

        def loss(w):
            ratio = np.exp(x @ w) / y
            signed = ratio - 1.
            error = abs(signed)
            delta = w - PRIOR
            log_ratio = np.log(w / PRIOR)
            penalty = delta @ delta + w @ log_ratio
            slope = -mass * utility(error, mode, derivative=True) * np.sign(signed) * ratio
            return ((-mass @ utility(error, mode) + reg*penalty)/scale,
                    (slope @ x + reg*(2.*delta + log_ratio + 1.))/scale)

        opts = dict(method="SLSQP", jac=True, bounds=[(.08, .48)]*4,
                    constraints={"type": "eq", "fun": lambda w: w.sum()-1.,
                                 "jac": lambda w: np.ones(4)})
        result = minimize(loss, PRIOR, **opts, options={"ftol": 1e-12, "maxiter": 400})
        if not result.success:
            result = minimize(loss, (result.x+PRIOR)/2., **opts, options={"ftol": 1e-10, "maxiter": 400})
        if not result.success:
            raise RuntimeError(f"{train}/{t}/{mode}/{reg}: {result.message}")
        check_weights(result.x)
        return result.x

    @lru_cache(None)
    def validation(train, held, t, mode, reg):
        w = fit(train, t, mode, reg)
        pred = np.exp(history[held].logs[:, t] @ w)
        return utility(abs(pred/truths[held][:, t]-1.), mode).mean()

    @lru_cache(None)
    def tune(train, t, mode):
        inner = {v: training(train, v) for v in train}
        scores = np.array([[validation(inner[v], v, t, mode, r) for r in REG_GRID] for v in train])
        grid_scores = masses(train) @ scores
        reg = REG_GRID[np.flatnonzero(grid_scores == grid_scores.max())[-1]]
        return dict(reg=reg, weights=fit(train, t, mode, reg).tolist(),
                    inner_scores_by_fold=dict(zip(train, scores.tolist())), grid_scores=grid_scores.tolist())

    records = {}
    for held in SPLITS:
        train = training(MATURE_CLEAN_FOLDS, held)
        if not train:
            raise ValueError(f"Empty outer training pool for {held}")
        inner = {v: training(train, v) for v in train}
        c = calendar(dates(held), future=held == SEP)
        record = dict(train_folds=train, fold_masses=dict(zip(train, masses(train))),
                      inner_train_by_validation=inner,
                      inner_fold_masses={v: dict(zip(pool, masses(pool))) if pool else {} for v, pool in inner.items()},
                      prior_only_inner_holds=[v for v, pool in inner.items() if not pool],
                      post_dates=c.index[c.post].strftime("%Y-%m-%d").tolist(),
                      makeup_dates=c.index[c.makeup].strftime("%Y-%m-%d").tolist(),
                      fits={}, candidates={})
        for mode in OBJECTIVES:
            record["fits"][mode] = {side: tune(train, t, mode) for t, side in enumerate(SIDES)}
        for n in CANDIDATES:
            mode = "steep" if n == E4 else "standard"
            schedules = {}
            for side in SIDES:
                fitted = record["fits"][mode][side]
                base = PRIOR if n == E1 else np.array(fitted["weights"])
                event = (1.-SHIFT)*base + SHIFT*EVENT_PRIOR if n in (E3, E4, E5) else base
                check_weights(base)
                check_weights(event, True)
                schedules[side] = dict(normal=base.tolist(), event=event.tolist(),
                                       reg=None if n == E1 else fitted["reg"])
            record["candidates"][n] = schedules
        records[held] = record
    return records


def forecasts(blocks, records):
    out = {n: {} for n in CANDIDATES}
    for f, b in blocks.items():
        event = event_mask(f)
        for n in CANDIDATES:
            if n == E5:
                v = UNIT*np.exp((1.-ANCHOR)*np.log(out[E3][f]/UNIT) + ANCHOR*np.log(b.anchor/UNIT))
            else:
                v = np.empty((len(event), 2))
                for t, side in enumerate(SIDES):
                    plan = records[f]["candidates"][n][side]
                    weights = np.where(event[:, None], plan["event"], plan["normal"])
                    v[:, t] = UNIT*np.exp(np.sum(b.logs[:, t]*weights, axis=1))
            if not np.isfinite(v).all() or v.min() <= 0:
                raise ValueError(f"Invalid forecast {f}/{n}")
            out[n][f] = v
    return out
