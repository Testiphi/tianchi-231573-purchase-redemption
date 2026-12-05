"""Four-paradigm geometric ensembles with date-purged nested origin validation."""
from functools import lru_cache

import numpy as np
from scipy.optimize import minimize

from . import cv
from .ensemble_round4_final import P_POOL as CALM
from .run_phase3_ensemble import TRUTH, with_preds


A = ("r5_a1_eb_fastdow_cn", "r5_a2_macro_stress_cn", "r5_a3_convex_steep_glm_cn",
     "r5_a4_adaptive_pf_cn")
C = ("r5_c1_ucm_stochastic_cn", "r5_c2_sarimax_fastdow_cn")
B = ("r5_b1_7channel_fastdow_cat4", "r5_b2_city_behavioral_fastdow")
R3 = ("r3_b1_7channel_cusum_ledger", "r3_b2_tier_x_channel_break",
      "r3_b4_eb_additive_cat4_hybrid", "r3_c1_sarimax_cat4_break_pow15",
      "r3_a2_surgical_w35_pow15_break")
D = ("r5_d1_gbdt_direct_metric_resid", "r5_d2_neural_direct_metric_resid")
UCM = "c1_ucm_kalman_cal"
MACRO = ("r2_a2_macro_yield_eb", "r2_a4_adaptive_pf_holiday")
CURRENT = A + C + B
VERIFIED_LEAVES = CURRENT + CALM + R3 + (UCM,) + MACRO + D

SHARED = {"r5_periodic": A, "r5_kalman": (C[0],), "r5_micro": (B[1],)}
PARADIGMS = ({**SHARED, "w20d_cohort": CALM[1:3]}, {**SHARED, "r3_cat4": R3[1:4]})
LEAVES = tuple(dict.fromkeys(n for groups in PARADIGMS for members in groups.values() for n in members))
H1, H2, H3, H4, H5 = NAMES = (
    "R5_H1_equal_4paradigm", "R5_H2_nested_lofo_4paradigm", "R5_H3_nested_lofo_cn_routed",
    "R5_H4_decoupled_joint_4paradigm", "R5_H5_steep_lofo_cn_routed")
ALL = "all_members_equal"
EVALUATED = (*NAMES, ALL)
REG_GRID = (0.5, 2.0, 8.0, 25.0, 100.0, 1e6)
PRIOR = np.full(4, .25)
BOUNDS = ((.05, .45), (.04, .50))
CURVE = ((.45, .30, .25), (.30, .40, .30))
SUITE_MASS = (.55, .45)
SHIFT = .12
UNIT = 1e8
ROUTES = {"base": (), "holiday": ("r5_periodic", "r5_kalman", "r3_cat4"),
          "pre": ("r5_periodic", "r5_kalman"), "makeup": ("r5_micro", "r5_kalman", "r5_periodic")}
SPLITS = {f.name: f for f in (*cv.CV5_FOLDS, *cv.CV10_FOLDS, cv.TEST_SPLIT)}
JUNE = SPLITS["m201406"]


def disjoint(a, b):
    return a.horizon_end <= b.cutoff_date or b.horizon_end <= a.cutoff_date


CLEAN_TRAIN_FOLDS = tuple(n for n in SPLITS if n != cv.TEST_SPLIT.name and disjoint(SPLITS[n], JUNE))


def training(pool, held):
    return tuple(n for n in pool if n in CLEAN_TRAIN_FOLDS and disjoint(SPLITS[n], SPLITS[held]))


def masses(names):
    if not names:
        raise ValueError("Empty training or validation split")
    monthly = np.array([n.startswith("m") for n in names])
    if monthly.all() or not monthly.any():
        return np.full(len(names), 1. / len(names))
    return np.where(monthly, SUITE_MASS[0]/monthly.sum(), SUITE_MASS[1]/(~monthly).sum())


def routes(calendar):
    return np.select([calendar.is_makeup_sun, calendar.is_statutory_holiday,
                      calendar.is_pre_holiday_workday_1 | calendar.is_pre_long_holiday_2],
                     ["makeup", "holiday", "pre"], default="base")


def utility(err, steep=False, slope=False):
    a, b, c = CURVE[steep]
    t = np.maximum(1.-err/.3, 0.)
    tail = np.exp(-6.*err)
    floor = np.exp(-1.8)
    if slope:
        return -300.*(a*5.*np.sqrt(t) + b*(2./.3)*t + c*6.*tail/(1.-floor))*(err < .3)
    return 300.*(a*t**1.5 + b*t*t + c*np.maximum(tail-floor, 0.)/(1.-floor))


def route_map(target, label):
    if label == "base":
        return 1., np.zeros(4)
    mask = np.array([g in ROUTES[label] for g in PARADIGMS[target]])
    return 1.-SHIFT, SHIFT*mask/mask.sum()


def check(weights, event=False):
    lo, hi = BOUNDS[event]
    if (weights.shape != (4,) or not np.isfinite(weights).all() or abs(weights.sum()-1.) > 1e-12
            or weights.min() < lo-1e-12 or weights.max() > hi+1e-12):
        raise ValueError(f"Invalid paradigm weights: {weights}")


def fit_engine(blocks):
    @lru_cache(None)
    def scores(fold, target):
        x, y, _ = blocks[fold]
        return utility(abs(x[:, :, target] / y[:, [target]] - 1.)).mean(axis=0)

    @lru_cache(None)
    def select(train, target, all_members=False):
        pools = PARADIGMS[target].values()
        if all_members:
            return tuple(pools)
        score = masses(train) @ np.stack([scores(f, target) for f in train])
        return tuple(tuple(sorted(pool, key=lambda n: (-score[LEAVES.index(n)], n))[:2])
                     for pool in pools)

    @lru_cache(None)
    def design(fold, target, members):
        x = blocks[fold][0][:, :, target]
        return np.column_stack([np.log(x[:, [LEAVES.index(n) for n in group]] / UNIT).mean(axis=1)
                                for group in members])

    @lru_cache(None)
    def training_design(train, target, name):
        selected = select(train, target)
        matrices, offsets, levels, truths = [], [], [], []
        for f in train:
            logs = design(f, target, selected)
            _, truth, labels = blocks[f]
            offset = np.zeros(len(logs))
            if name == H4:
                level = np.log(np.exp(logs).mean(axis=0))
                levels.append(np.broadcast_to(level, logs.shape))
                logs = logs - level
            elif name in (H3, H5):
                logs = logs.copy()
                for label in np.unique(labels):
                    mask = labels == label
                    retain, add = route_map(target, label)
                    offset[mask] = logs[mask] @ add
                    logs[mask] *= retain
            matrices.append(logs)
            offsets.append(offset)
            truths.append(truth[:, target] / UNIT)
        sizes = np.array([len(y) for y in truths])
        return (np.vstack(matrices), np.concatenate(offsets), np.vstack(levels) if levels else None,
                np.concatenate(truths), np.repeat(masses(train)/sizes, sizes),
                sizes, np.r_[0, sizes.cumsum()[:-1]])

    @lru_cache(None)
    def fit(train, target, name, reg):
        x, offset, levels, truth, mass, sizes, starts = training_design(train, target, name)
        joint, steep = name == H4, name == H5
        prior = np.tile(PRIOR, 2 if joint else 1)
        eq = np.kron(np.eye(len(prior)//4), np.ones(4))
        def loss(w):
            raw = np.exp(x @ w[-4:] + offset)
            if joint:
                share = raw / np.repeat(np.add.reduceat(raw, starts), sizes)
                raw = np.exp(levels @ w[:4]) * share * np.repeat(sizes, sizes)
            ratio = raw / truth
            residual = ratio - 1.
            err = abs(residual)
            deriv = -mass * utility(err, steep, slope=True) * np.sign(residual) * ratio
            if joint:
                centered = deriv - share * np.repeat(np.add.reduceat(deriv, starts), sizes)
                gradient = np.r_[deriv @ levels, centered @ x]
            else:
                gradient = deriv @ x
            delta = w - prior
            scale = max(100., reg)
            return ((-mass @ utility(err, steep) + reg*(delta @ delta))/scale,
                    (gradient + 2.*reg*delta)/scale)
        constraints = {"type":"eq", "fun":lambda w: eq@w-1., "jac":lambda w: eq}
        def solve(start, tolerance):
            return minimize(loss, start, method="SLSQP", jac=True, bounds=[BOUNDS[0]]*len(prior),
                            constraints=constraints, options={"ftol":tolerance, "maxiter":400})
        res = solve(prior, 1e-12)
        if not res.success:
            # Restart on the same nonsmooth objective when a line search stops at a cusp.
            res = solve((res.x+prior)/2., 1e-10)
        if not res.success:
            raise RuntimeError(f"{train} {target} {name} {reg}: {res.message}")
        for w in res.x.reshape(-1, 4):
            if abs(w.sum()-1.) > 1e-8:
                raise ValueError(f"SLSQP simplex residual: {w.sum()-1.}")
            np.clip(w, *BOUNDS[0], out=w)
            residual = 1. - w.sum()
            slack = BOUNDS[0][1] - w if residual > 0 else w - BOUNDS[0][0]
            w[slack.argmax()] += residual
            check(w)
        return res.x

    def predict(fold, target, name, members, w):
        logs = design(fold, target, members)
        labels = blocks[fold][2] if name in (H3, H5) else np.repeat("base", len(logs))
        audit = {}
        for kind, base in zip(("level", "shape") if name == H4 else ("direct",), w.reshape(-1, 4)):
            schedules = {}
            for label in np.unique(labels):
                retain, add = route_map(target, label)
                vector = retain*base + add
                check(vector, label != "base")
                schedules[str(label)] = vector.tolist()
            audit[kind] = dict(base=base.tolist(), schedules=schedules)
        if name == H4:
            levels = np.log(np.exp(logs).mean(axis=0))
            amount = UNIT * np.exp(np.sum(levels*w[:4]))
            shape = np.exp(np.sum((logs-levels)*w[4:], axis=1))
            return amount * (shape/shape.mean()), audit
        effective = np.array([schedules[label] for label in labels])
        return UNIT * np.exp(np.sum(logs*effective, axis=1)), audit

    @lru_cache(None)
    def inner_score(train, held, target, name, reg):
        w = fit(train, target, name, reg)
        forecast, _ = predict(held, target, name, select(train, target), w)
        return float(utility(abs(forecast/blocks[held][1][:, target]-1.), name == H5).mean())

    def nested(train, inner, fold, target, name):
        members = select(train, target, name == ALL)
        record = {"members":dict(zip(PARADIGMS[target], members)), "reg":None}
        w = PRIOR
        if name not in (H1, ALL):
            by_fold = np.array([[inner_score(inner[v], v, target, name, reg) for reg in REG_GRID] for v in train])
            joint_scores = masses(train) @ by_fold
            reg = REG_GRID[int(joint_scores.argmax())]
            w = fit(train, target, name, reg)
            record.update(reg=reg, inner_scores=joint_scores.tolist(),
                          inner_scores_by_validation=dict(zip(train, by_fold.tolist())))
        forecast, record["tracks"] = predict(fold, target, name, members, w)
        return forecast, record
    return nested, select


def evaluate(frames, inputs, calendar):
    jobs, blocks = [], {}
    for suite, frame in frames.items():
        groups = frame.groupby("fold", sort=False).indices if suite != "sep" else {cv.TEST_SPLIT.name:np.arange(len(frame))}
        for fold, ix in groups.items():
            part = frame.iloc[ix]
            blocks[fold] = (inputs[suite][ix], part[TRUTH].to_numpy() if suite != "sep" else None,
                            routes(calendar.loc[part.report_date]))
            jobs.append((suite, fold, ix))
    nested, select = fit_engine(blocks)
    buffers = {n:{s:np.full((len(f), 2), np.nan) for s, f in frames.items()} for n in EVALUATED}
    audit = {}
    for suite, fold, ix in jobs:
        train = training(CLEAN_TRAIN_FOLDS, fold)
        inner = {v:training(train, v) for v in train}
        dates = frames[suite].report_date.iloc[ix]
        labels = blocks[fold][2]
        record = dict(train_folds=train, inner_train_by_validation=inner, candidates={},
                      dates_by_calendar_route={str(k):dates.iloc[np.flatnonzero(labels == k)].dt.strftime("%Y-%m-%d").tolist()
                                               for k in np.unique(labels)})
        record["inner_top2_by_validation"] = {
            v:{side:dict(zip(PARADIGMS[t], select(keep, t))) for t, side in enumerate(("purchase","redeem"))}
            for v, keep in inner.items()}
        for n in EVALUATED:
            record["candidates"][n] = {}
            for j, side in enumerate(("purchase", "redeem")):
                pred, info = nested(train, inner, fold, j, n)
                buffers[n][suite][ix, j] = pred
                record["candidates"][n][side] = info
        audit[fold] = record
        print(f"Nested validation complete: {fold}", flush=True)
    return {n:{s:with_preds(frames[s], v) for s, v in paths.items()} for n, paths in buffers.items()}, audit
