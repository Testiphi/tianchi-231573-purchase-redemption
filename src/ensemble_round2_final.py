"""Round 2 frozen-prediction stacking. All fits consume only their inner rows."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .metrics import score_exp, score_pow2
from .run_phase3_ensemble import TRUTH, with_preds


# Shared families span tracks. In particular, the three holiday paths share one cap.
CATALOG = {
    "r2_s1_eb_noqend_surgical": "EB",
    "r2_s2_tier_noqend_surgical": "Balance tier",
    "r2_s3_city_noqend_surgical": "City cohort",
    "r2_s4_sarimax_noqend_surgical": "SARIMAX",
    "r2_s5_gam_noqend_surgical": "Spline GAM",
    "r2_s6_comp_noqend_surgical": "Components",
    "r2_s7_gbdt_noqend_surgical": "GBDT",
    "r2_a1_unbiased_eb_noqend": "EB",
    "r2_a2_macro_yield_eb": "EB",
    "r2_a3_convex_metric_arith_glm": "Convex GLM",
    "r2_a4_adaptive_pf_holiday": "Periodic factor",
    "r2_b1_comp_retail_vs_transfer": "Components",
    "r2_f1_tier_unbiased_noqend": "Balance tier",
    "r2_f2_city_unbiased_noqend": "City cohort",
    "r2_f3_user_activity_retail_mix": "User activity",
    "r2_c1_sarimax_unbiased_noqend": "SARIMAX",
    "r2_e1_spline_gam_convex_noqend": "Spline GAM",
    "r2_d1_gbdt_convex_resid_blend": "GBDT",
    "r2_g1_seq_direct_convex_net": "Sequence net",
    "c2_sarimax_log_exog": "SARIMAX",
    "c4_harmonic_arma_turnover": "Harmonic ARMA",
    "f3_recurring_schedule_hybrid": "Recurring schedule",
}
MODELS = tuple(CATALOG)
SPECIAL = np.array([v == "SARIMAX" for v in CATALOG.values()])
FAMILIES = tuple(dict.fromkeys(CATALOG.values()))
GROUPS = np.equal.outer(FAMILIES, list(CATALOG.values())).astype(float)
M1 = "R2_M1_surgical_lofo_steep"
M2 = "R2_M2_unbiased_abc_lofo_steep"
M3 = "R2_M3_full_pool_lofo_steep"
M4 = "R2_M4_recency_holiday_lofo"
M5 = "R2_M5_dual_track_60_40"
M6 = "R2_M6_dual_track_50_50"
ASYM = "R2_M6_asym"
RATIOS = {M5: (.60, .60), M6: (.50, .50), ASYM: (.50, .55)}
DIRECT = (M1, M2, M3, M4)
NAMES = (*DIRECT, *RATIOS)
HALF_LIFE = 60.0
L2_POINTS = 10.
KL_POINTS = 4.
ROUTING = .25
CAP = .35
EPS = 1e-10


def fit_rows(frame, held_dates, monthly):
    """Drop whole origins, including neighbors with even one common target date."""
    keep, purged = [], []
    for name, block in frame.groupby("fold", sort=False):
        if block.report_date.isin(held_dates).any():
            purged.append(name)
        elif not monthly or name != "m201406":
            keep.append(name)
    mask = frame.fold.isin(keep)
    if not keep or frame.loc[mask, "report_date"].isin(held_dates).any():
        raise ValueError("Empty or leaking inner fit")
    return mask.to_numpy(), keep, purged


def row_masses(frame, recency):
    folds = frame.groupby("fold").report_date
    ends = folds.transform("max")
    mass = 1. / folds.transform("size").to_numpy()
    if recency:
        mass *= np.exp2(-(ends.max() - ends).dt.days.to_numpy() / HALF_LIFE)
    return mass / mass.sum()


def fit_target(design, mass, groups, cap):
    """Multistart local simplex optimization. Penalties use 30-day score points."""
    n = design.shape[1]
    prior = np.full(n, 1. / n)
    floor = np.exp(-1.8)
    def objective(w):
        residual = design @ w - 1.
        e = np.abs(residual)
        frac = np.maximum(1. - e / .3, 0.)
        steep = 15. * (score_exp(e) + score_pow2(e))
        slope = np.where(e < .3, -150. * (6.*np.exp(-6.*e)/(1.-floor) + 2.*frac/.3), 0.)
        log_ratio = np.log((w + EPS) / (prior + EPS))
        penalty = L2_POINTS * np.sum((w-prior)**2) + KL_POINTS * ((w+EPS) @ log_ratio)
        gradient = -(mass * slope * np.sign(residual)) @ design
        gradient += 2.*L2_POINTS*(w-prior) + KL_POINTS*(log_ratio+1.)
        return penalty - mass @ steep, gradient

    constraints = [
        dict(type="eq", fun=lambda w: w.sum()-1., jac=lambda w: np.ones(n)),
        dict(type="ineq", fun=lambda w: cap-groups@w, jac=lambda w: -groups),
    ]
    # Use only inner scores to generate the second start. Mixing with uniform
    # keeps the family masses feasible even for highly correlated forecasts.
    singles = mass @ (score_exp(abs(design-1.)) + score_pow2(abs(design-1.)))
    favored = np.eye(n)[int(np.argmax(singles))]
    start_mix = min(.15, (cap - (groups@prior).max()) / (1.-(groups@prior).max()))
    starts = (prior, (1.-start_mix)*prior + start_mix*favored)
    solutions = []
    for start in starts:
        result = minimize(objective, start, jac=True, bounds=[(0., cap)]*n,
                          constraints=constraints, method="SLSQP",
                          options={"ftol": 1e-8, "maxiter": 300})
        if result.success:
            w = np.maximum(result.x, 0.)
            w /= w.sum()
            if (groups @ w).max() <= cap + 1e-7:
                solutions.append((objective(w)[0], w))
    if not solutions:
        raise RuntimeError(f"No feasible converged inner solution: {result.message}")
    return min(solutions, key=lambda item: item[0])[1]


def verify_weights(weights, cap):
    if (weights.shape != (len(MODELS), 2) or not np.isfinite(weights).all()
            or weights.min() < -1e-10 or np.max(abs(weights.sum(axis=0)-1.)) > 1e-8
            or np.max(GROUPS @ weights) > cap + 1e-7):
        raise ValueError("Invalid simplex or family mass")


def routed(weights):
    """Blend toward equal SARIMAX paths up to the available shared family cap."""
    existing = weights[SPECIAL].sum(axis=0)
    mix = np.clip((CAP-existing)/(1.-existing), 0., ROUTING)
    event = (1.-mix)*weights + mix*SPECIAL[:, None]/SPECIAL.sum()
    verify_weights(event, CAP)
    return event, mix


@dataclass
class Fit:
    base: np.ndarray
    event: np.ndarray
    values: np.ndarray


def predict_block(train, train_x, test_x, holiday):
    fitted = {}
    y = train[TRUTH].to_numpy(float)
    for name in DIRECT:
        indices = np.arange(len(MODELS))
        if name == M1:
            indices = indices[:7]
        elif name == M2:
            indices = indices[7:]
        cap = .30 if name == M2 else CAP
        mass = row_masses(train, recency=name == M4)
        w = np.zeros((len(MODELS), 2))
        for t in range(2):
            ratios = train_x[:, indices, t] / y[:, [t]]
            w[indices, t] = fit_target(ratios, mass, GROUPS[:, indices], cap)
        verify_weights(w, cap)
        event = routed(w)[0] if name == M4 else w
        values = np.einsum("dmt,mt->dt", test_x, w)
        values[holiday] = np.einsum("dmt,mt->dt", test_x[holiday], event)
        fitted[name] = Fit(w, event, values)
    specialist = test_x[:, SPECIAL].mean(axis=1)
    for name, proportions in RATIOS.items():
        ratio = np.array(proportions)
        base = ratio*fitted[M1].base + (1.-ratio)*fitted[M2].base
        verify_weights(base, CAP)
        event, mix = routed(base)
        values = ratio*fitted[M1].values + (1.-ratio)*fitted[M2].values
        values[holiday] = (1.-mix)*values[holiday] + mix*specialist[holiday]
        weights = np.where(holiday[:, None, None], event, base)
        np.testing.assert_allclose(values, (weights*test_x).sum(axis=1), rtol=2e-15)
        fitted[name] = Fit(base, event, values)
    return fitted


def evaluate(frames, inputs, calendar):
    predictions = {name: {} for name in NAMES}
    audit = {}
    for suite, frame in frames.items():
        source = "cv5" if suite == "sep" else suite
        source_frame = frames[source]
        buffers = {name: np.full((len(frame), 2), np.nan) for name in NAMES}
        labels = frame.fold if suite != "sep" else pd.Series("test_201409", index=frame.index)
        audit[suite] = {}
        for label in labels.unique():
            outer = labels.eq(label).to_numpy()
            held_dates = frame.loc[outer, "report_date"]
            mask, keep, purged = fit_rows(source_frame, held_dates, source == "cv5")
            cal = calendar.loc[held_dates]
            event = (cal.is_statutory_holiday | cal.is_pre_holiday_workday_1).to_numpy()
            fits = predict_block(source_frame.loc[mask], inputs[source][mask], inputs[suite][outer], event)
            record = dict(inner_suite=source, train_folds=keep, purged_folds=purged,
                          inner_rows=int(mask.sum()), outer_rows=int(outer.sum()),
                          event_dates=cal.loc[event, "report_date"].dt.strftime("%Y-%m-%d").tolist(),
                          train_date_overlap=0, weights={})
            for name, fit in fits.items():
                record["weights"][name] = dict(ordinary=fit.base.tolist(), holiday=fit.event.tolist())
                buffers[name][outer] = fit.values
            audit[suite][label] = record
        for name in NAMES:
            predictions[name][suite] = with_preds(frame, buffers[name])
    return predictions, audit
