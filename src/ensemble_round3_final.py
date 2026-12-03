"""Constrained stacking of frozen forecasts, with whole-origin purging."""

import numpy as np
from scipy.optimize import minimize

from . import ensemble_round2_final as r2
from .cv import PREDICTIONS
from .metrics import score_lin, score_pow15, score_exp
from .run_phase3_ensemble import TRUTH, with_preds


A2, B2, B4, C1, B3, B1, A1, D1 = R3 = (
    "r3_a2_surgical_w35_pow15_break", "r3_b2_tier_x_channel_break",
    "r3_b4_eb_additive_cat4_hybrid", "r3_c1_sarimax_cat4_break_pow15",
    "r3_b3_city_x_consume_break", "r3_b1_7channel_cusum_ledger",
    "r3_a1_pf_holiday_regime_pow15", "r3_d1_gbdt_cat4_pow15_bag",
)
AUX = ("r2_s2_tier_noqend_surgical", "r2_s3_city_noqend_surgical",
       "r2_s5_gam_noqend_surgical", "r2_b1_comp_retail_vs_transfer",
       "r2_f1_tier_unbiased_noqend", "r2_a3_convex_metric_arith_glm")
HEDGE = "final_round2_ensemble"
LEAVES = (*R3, *r2.MODELS)
FAMILY = dict(zip(R3, ("r3_tier_surgical", "r3_tier_channel", "r3_eb_channel",
                       "r3_sarimax_break", "r3_city_break", "r3_7channel_ledger",
                       "r3_pf_holiday", "r3_gbdt_break")), **r2.CATALOG)
FAMILIES = tuple(dict.fromkeys(FAMILY.values()))
GROUP = np.equal.outer(FAMILIES, [FAMILY[n] for n in LEAVES]).astype(float)
M1, M2, M3, M4, M5 = NAMES = (
    "R3_M1_r3pool_lofo_pow15", "R3_M2_r3pool_cn_calendar_routed", "R3_M3_r3_pf_consensus",
    "R3_M4_full_r3_r2_lofo", "R3_M5_hedged_85_15",
)
NORMAL, EVENT = .30, .35
HEDGE_SHARE = .15
L2, KL = 10., 4.  # Same penalty scale as Round 2, in 30-day proxy points.
ROUTES = {
    "ordinary": (0., ()),
    "statutory": (.25, (C1, B4, A1)),
    "makeup_or_long_eve": (.25, (B1, B4, B2, A1)),
    "short_eve_or_return": (.20, (C1, B2, B4)),
    "makeup_return": (.20, (B2, B4)),  # May 4 qualifies under both rules.
}


def route_labels(cal):
    special = cal.is_makeup_sun | cal.is_pre_long_holiday_1
    gentle = (cal.is_pre_holiday_workday_1 & ~cal.is_pre_long_holiday_1) | cal.is_post_holiday_workday_1
    return np.select([cal.is_statutory_holiday, special & gentle, special, gentle],
                     ["statutory", "makeup_return", "makeup_or_long_eve", "short_eve_or_return"],
                     default="ordinary")


def objective(w, ratios, mass, prior):
    diff = ratios @ w - 1.
    error = np.abs(diff)
    frac = np.maximum(1. - error/.3, 0.)
    reward = 30.*(.50*score_pow15(error) + .25*score_lin(error) + .25*score_exp(error))
    slope = 300.*(2.5*np.sqrt(frac) + .25/.3 + 1.5*np.exp(-6.*error)/(1.-np.exp(-1.8)))
    gradient = (mass * (error < .3) * slope * np.sign(diff)) @ ratios
    # Continuous extension of relative entropy at zero, with a finite boundary derivative.
    eps = 1e-12
    log_ratio = np.log((w+eps)/(prior+eps))
    loss = -mass @ reward + L2*np.sum((w-prior)**2) + KL*((w+eps) @ log_ratio)
    return loss, gradient + 2.*L2*(w-prior) + KL*(log_ratio+1.)


def fit_pool(names, train, x):
    idx = [LEAVES.index(n) for n in names]
    groups = GROUP[:, idx]
    groups = groups[groups.any(axis=1)]
    prior = np.full(len(idx), 1./len(idx))
    bounds = [(0., NORMAL) for _ in names]
    bounds_hi = np.array([t[1] for t in bounds])
    constraints = [
        dict(type="eq", fun=lambda w: w.sum()-1., jac=lambda w: np.ones_like(w)),
        dict(type="ineq", fun=lambda w: NORMAL-groups@w, jac=lambda w: -groups),
    ]
    mass = r2.row_masses(train, recency=False)
    weights = np.zeros((len(LEAVES), 2))
    for t, truth in enumerate(TRUTH):
        ratios = x[:, idx, t] / train[[truth]].to_numpy()
        singles = mass @ (.5*score_pow15(abs(ratios-1)) + .25*score_lin(abs(ratios-1))
                          + .25*score_exp(abs(ratios-1)))
        fav = int(np.argmax(singles))
        group_mass = (groups @ prior)[groups[:, fav] == 1].item()
        step = min(.12, (bounds_hi[fav]-prior[fav])/(1.-prior[fav]),
                   (NORMAL-group_mass)/(1.-group_mass))
        starts = [prior, (1.-step)*prior + step*np.eye(len(idx))[fav]]
        solutions = []
        for start in starts:
            opt = minimize(objective, start, args=(ratios, mass, prior), jac=True, method="SLSQP",
                           bounds=bounds, constraints=constraints, options={"ftol": 1e-9, "maxiter": 500})
            if opt.success:
                w = np.clip(opt.x, 0., bounds_hi)
                w /= w.sum()
                family_mass = groups @ w
                if family_mass.max() <= NORMAL+1e-9:
                    # SLSQP feasibility tolerances can leave a few ulps above a hard cap.
                    # A convex move toward the feasible prior fixes all such families at once.
                    limit = NORMAL-1e-14
                    active = family_mass > limit
                    if active.any():
                        correction = ((family_mass[active]-limit) /
                                      (family_mass[active]-(groups @ prior)[active])).max()
                        w = w + correction*(prior-w)
                    solutions.append((objective(w, ratios, mass, prior)[0], w))
        if not solutions:
            raise RuntimeError(f"No converged feasible fit for {truth}: {opt.message}")
        weights[idx, t] = min(solutions, key=lambda item: item[0])[1]
    return weights


def specialist_mix(base, route, reserve_pf):
    alpha, names = ROUTES[route]
    if not names:
        return base
    target = np.zeros_like(base)
    target[[LEAVES.index(n) for n in names]] = 1./len(names)
    old = GROUP @ base
    change = GROUP @ target - old
    cap = np.full_like(old, EVENT)
    if reserve_pf:
        cap[FAMILIES.index(FAMILY[A1])] = (EVENT-HEDGE_SHARE)/(1.-HEDGE_SHARE)
    slack = np.full_like(change, np.inf)
    np.divide(cap-old, change, out=slack, where=change > 0.)
    amount = np.clip(slack.min(axis=0), 0., alpha)
    return base + amount*(target-base)


def check_weights(w, cap):
    if (not np.isfinite(w).all() or w.min() < 0. or (GROUP @ w).max() > cap
            or w.max() > cap or np.max(abs(w.sum(axis=0)-1.)) > 1e-12):
        raise ValueError("Violation of model, family or simplex constraints")


def evaluate(frames, x, calendar, hedge_paths, hedge_audit):
    """Return all five OOF/deployment paths and lossless, day-addressable leaf weights."""
    estimates = {n: {} for n in NAMES}
    audit = {}
    pf = np.zeros((len(LEAVES), 2))
    pf[LEAVES.index(A1)] = 1.
    for suite, frame in frames.items():
        source = "cv5" if suite == "sep" else suite
        origins = frame.groupby("fold", sort=False).indices if suite != "sep" else {
            "test_201409": np.arange(len(frame))}
        train_frame = frames[source]
        buffers = {n: np.full((len(frame), 2), np.nan) for n in NAMES}
        audit[suite] = {}
        for fold, ix in origins.items():
            dates = frame.report_date.iloc[ix]
            mask, keep, purged = r2.fit_rows(train_frame, dates, source == "cv5")
            # Verify against closed horizon endpoints independently of fit_rows.
            overlap = {f for f, g in train_frame.groupby("fold")
                       if dates.min() <= g.report_date.max() and g.report_date.min() <= dates.max()}
            allowed = set(train_frame.fold) - overlap
            if source == "cv5":
                allowed.discard("m201406")
            old = hedge_audit["folds"][suite][fold]
            if (set(keep) != allowed or set(purged) != overlap or set(old["train_folds"]) != allowed
                    or set(old["purged_folds"]) != overlap):
                raise ValueError(f"Fold provenance mismatch in {suite}/{fold}")
            cal = calendar.loc[dates]
            routes = route_labels(cal)
            old_event = (cal.is_statutory_holiday | cal.is_pre_holiday_workday_1).to_numpy()
            old_weights = old["weights"][r2.M5]
            base = fit_pool(R3, train_frame.loc[mask], x[source][mask])
            full = fit_pool((*R3, *AUX), train_frame.loc[mask], x[source][mask])
            record = dict(inner_suite=source, train_folds=keep, purged_folds=purged, inner_rows=int(mask.sum()),
                          outer_rows=len(ix), date_overlap=0, schedules={})
            for route, r2event in sorted(set(zip(routes.tolist(), old_event.tolist()))):
                select = (routes == route) & (old_event == r2event)
                rows = ix[select]
                state = "holiday" if r2event else "ordinary"
                routed = specialist_mix(base, route, reserve_pf=True)
                legacy = np.zeros_like(base)
                legacy[len(R3):] = old_weights[state]
                frozen = hedge_paths[suite][PREDICTIONS].iloc[rows].to_numpy()
                np.testing.assert_allclose((x[suite][rows]*legacy).sum(axis=1), frozen, atol=1e-6, rtol=0)
                weights = {M1: base, M2: routed, M3: .85*routed+.15*pf,
                           M4: specialist_mix(full, route, reserve_pf=False), M5: .85*routed+.15*legacy}
                group_record = dict(route=route, r2_state=state, dates=dates.iloc[np.flatnonzero(select)]
                                    .dt.strftime("%Y-%m-%d").tolist(), weights={})
                for name, w in weights.items():
                    check_weights(w, NORMAL if route == "ordinary" or name == M1 else EVENT)
                    pred = (w*x[suite][rows]).sum(axis=1)
                    if name == M5:
                        # Consume the frozen nested OOF directly, after checking its expanded member ledger.
                        mixed = .85*buffers[M2][rows]+.15*frozen
                        np.testing.assert_allclose(pred, mixed, atol=1e-6, rtol=0)
                        pred = mixed
                    buffers[name][rows] = pred
                    group_record["weights"][name] = {leaf: v.tolist() for leaf, v in zip(LEAVES, w) if v.any()}
                record["schedules"][route+"/"+state] = group_record
            audit[suite][fold] = record
        for name, values in buffers.items():
            estimates[name][suite] = with_preds(frame, values)
    return estimates, audit
