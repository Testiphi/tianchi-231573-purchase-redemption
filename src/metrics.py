"""Official Tianchi 231573 scoring curve (K=5.9189) and diagnostic metrics.

Official daily single-side score (max 10 per day, 300 per 30-day month):
    f(e) = 10 * (exp(-K * e) - exp(-K * 0.3)) / (1 - exp(-K * 0.3)),  e < 0.3
    f(e) = 0,                                                          e >= 0.3
    K = 5.9189,  e = |pred - true| / true
    total = 0.45 * sum_30(f(e_P)) + 0.55 * sum_30(f(e_R))

Model selection uses ONLY the official curve (5-fold CV mean + hard floor
min_fold >= 0.85 * mean). Legacy proxy curves are retained solely for
historical comparison; ``total_score_composite`` has been permanently retired.
"""

import numpy as np
import pandas as pd


K_OFFICIAL = 5.9189
CUTOFF_E = 0.30
WEIGHTS = np.array([0.45, 0.55])


def score_official(e):
    """Official Tianchi 231573 daily score in [0, 10] with K=5.9189, zero at e >= 0.30."""
    e = np.asarray(e, dtype=float)
    floor = np.exp(-K_OFFICIAL * CUTOFF_E)
    return np.where(
        e < CUTOFF_E,
        10.0 * (np.exp(-K_OFFICIAL * e) - floor) / (1.0 - floor),
        0.0,
    )


def _linear_fraction(e):
    return np.clip(1.0 - np.asarray(e, dtype=float) / CUTOFF_E, 0.0, 1.0)


def score_lin(e):
    """Legacy linear proxy (historically +40 pts too loose in medium-error range)."""
    return 10.0 * _linear_fraction(e)


def score_pow15(e):
    """Legacy pow1.5 proxy (retained only for historical backward compatibility)."""
    return 10.0 * _linear_fraction(e) ** 1.5


def score_pow2(e):
    """Legacy pow2 proxy (retained only for historical backward compatibility)."""
    return 10.0 * _linear_fraction(e) ** 2.0


def score_exp(e):
    """Legacy exp(-6e) proxy (superseded by exact official score_official K=5.9189)."""
    e = np.asarray(e, dtype=float)
    floor = np.exp(-1.8)
    return np.where(e < CUTOFF_E, 10.0 * (np.exp(-6.0 * e) - floor) / (1.0 - floor), 0.0)


def score_smooth_s(e):
    """Legacy cosine proxy (retained only for historical backward compatibility)."""
    e = np.asarray(e, dtype=float)
    return np.where(e <= CUTOFF_E, 5.0 * (1.0 + np.cos(np.pi * e / CUTOFF_E)), 0.0)


CURVES = {
    "official": score_official,
    "lin": score_lin,
    "pow15": score_pow15,
    "pow2": score_pow2,
    "exp": score_exp,
    "cos": score_smooth_s,
}


def evaluate_predictions(df: pd.DataFrame, pred_p_col="pred_purchase", pred_r_col="pred_redeem",
                         true_p_col="true_purchase", true_r_col="true_redeem") -> dict:
    """Evaluate predictions on 30-day normalized scale (primary: official K=5.9189)."""
    truth = df[[true_p_col, true_r_col]].to_numpy(dtype=float)
    pred = df[[pred_p_col, pred_r_col]].to_numpy(dtype=float)
    if not len(df) or not (np.isfinite(truth).all() and np.isfinite(pred).all()):
        raise ValueError("Scoring requires nonempty, finite truth and predictions")
    if (truth <= 0).any():
        raise ValueError("Relative errors require strictly positive true amounts")
    error = np.abs(pred - truth) / truth
    result = {}
    for name, curve in CURVES.items():
        p, r = 30.0 * curve(error).mean(axis=0)
        result[f"p_score_{name}"] = float(p)
        result[f"r_score_{name}"] = float(r)
        result[f"total_score_{name}"] = float(0.45 * p + 0.55 * r)

    mapes = error.mean(axis=0)
    result["p_mape"], result["r_mape"] = map(float, mapes)
    result["w_mape"] = float(mapes @ WEIGHTS)
    result["p_medape"], result["r_medape"] = map(float, np.median(error, axis=0))
    result["p_bias"], result["r_bias"] = map(float, (pred / truth - 1.0).mean(axis=0))
    # RMS relative error sigma (per-side, weighted 45/55, and pooled across P & R).
    sq = (error ** 2).mean(axis=0)
    result["sigma_p"], result["sigma_r"] = float(np.sqrt(sq[0])), float(np.sqrt(sq[1]))
    result["sigma_weighted"] = float(np.sqrt(sq @ WEIGHTS))
    result["sigma_pooled"] = float(np.sqrt((error ** 2).mean()))
    result["hit_5pct"] = float((error <= 0.05).mean(axis=0) @ WEIGHTS)
    result["hit_10pct"] = float((error <= 0.10).mean(axis=0) @ WEIGHTS)
    result["zero_days_p"], result["zero_days_r"] = map(int, (error >= CUTOFF_E).sum(axis=0))
    return result


def evaluate_cv5_official(oof_cv5: pd.DataFrame) -> dict:
    """Official 5-fold CV summary with dual selection criteria (mean + min_fold >= 85% mean)."""
    folds = {}
    for fold_name, g in oof_cv5.groupby("fold", sort=True):
        folds[str(fold_name)] = evaluate_predictions(g)
    scores = {k: v["total_score_official"] for k, v in folds.items()}
    mean_off = float(np.mean(list(scores.values())))
    min_fold = min(scores, key=scores.get)
    min_off = float(scores[min_fold])
    pooled = evaluate_predictions(oof_cv5)
    return dict(
        folds=folds,
        cv5_mean_official=mean_off,
        cv5_min_official=min_off,
        cv5_min_fold=min_fold,
        min_to_mean_ratio=float(min_off / max(mean_off, 1e-12)),
        min_fold_gate_pass=bool(min_off >= 0.85 * mean_off),
        cv5_mean_lin=float(np.mean([v["total_score_lin"] for v in folds.values()])),
        cv5_wmape=float(np.mean([v["w_mape"] for v in folds.values()])),
        cv5_sigma_weighted=pooled["sigma_weighted"],
        cv5_sigma_pooled=pooled["sigma_pooled"],
        zero_days_p=pooled["zero_days_p"],
        zero_days_r=pooled["zero_days_r"],
        zero_days_total=int(pooled["zero_days_p"] + pooled["zero_days_r"]),
    )


def evaluate_by_slice(df: pd.DataFrame) -> dict:
    """Pool each observed calendar slice, plus the overlapping month-edge subset."""
    def summarize(group):
        return {"n_days": len(group), **evaluate_predictions(group)}

    slices = {str(name): summarize(group) for name, group in df.groupby("eval_slice", observed=True)}
    edges = df.loc[df["is_month_start"] | df["is_month_end"]]
    if not edges.empty:
        slices["month_start_end"] = summarize(edges)
    return slices
