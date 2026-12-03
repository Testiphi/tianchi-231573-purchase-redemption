"""Proxy scores in 30-day points. Errors, biases and hit rates are fractions."""

import numpy as np
import pandas as pd


def _linear_fraction(e):
    return np.clip(1.0 - np.asarray(e, dtype=float) / 0.3, 0.0, 1.0)


def score_lin(e):
    return 10.0 * _linear_fraction(e)


def score_pow15(e):
    return 10.0 * _linear_fraction(e) ** 1.5


def score_pow2(e):
    return 10.0 * _linear_fraction(e) ** 2.0


def score_exp(e):
    e = np.asarray(e, dtype=float)
    floor = np.exp(-1.8)
    return np.where(e < 0.3, 10.0 * (np.exp(-6.0 * e) - floor) / (1.0 - floor), 0.0)


def score_smooth_s(e):
    e = np.asarray(e, dtype=float)
    return np.where(e <= 0.3, 5.0 * (1.0 + np.cos(np.pi * e / 0.3)), 0.0)


CURVES = {"lin": score_lin, "pow15": score_pow15, "pow2": score_pow2,
          "exp": score_exp, "cos": score_smooth_s}
WEIGHTS = np.array([0.45, 0.55])


def evaluate_predictions(df: pd.DataFrame, pred_p_col="pred_purchase", pred_r_col="pred_redeem",
                         true_p_col="true_purchase", true_r_col="true_redeem") -> dict:
    """Score each target independently. Hit rates weight target-wise rates 45/55."""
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
    result["total_score_composite"] = float(np.mean([result[f"total_score_{k}"] for k in CURVES]))
    mapes = error.mean(axis=0)
    result["p_mape"], result["r_mape"] = map(float, mapes)
    result["w_mape"] = float(mapes @ WEIGHTS)
    result["p_medape"], result["r_medape"] = map(float, np.median(error, axis=0))
    result["p_bias"], result["r_bias"] = map(float, (pred / truth - 1.0).mean(axis=0))
    result["hit_5pct"] = float((error <= 0.05).mean(axis=0) @ WEIGHTS)
    result["hit_10pct"] = float((error <= 0.10).mean(axis=0) @ WEIGHTS)
    result["zero_days_p"], result["zero_days_r"] = map(int, (error > 0.3).sum(axis=0))
    return result


def evaluate_by_slice(df: pd.DataFrame) -> dict:
    """Pool each observed calendar slice, plus the overlapping month-edge subset."""
    def summarize(group):
        return {"n_days": len(group), **evaluate_predictions(group)}

    slices = {str(name): summarize(group) for name, group in df.groupby("eval_slice", observed=True)}
    edges = df.loc[df["is_month_start"] | df["is_month_end"]]
    if not edges.empty:
        slices["month_start_end"] = summarize(edges)
    return slices
