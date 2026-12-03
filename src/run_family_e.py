"""Evaluate the four Family E models and print fold and calendar-slice diagnostics."""

from pathlib import Path
import sys
from time import perf_counter

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from threadpoolctl import threadpool_limits

from src.cv import evaluate_and_save_model
from src.data import load_daily_panel
from src.models.family_e_linear_kernel import ALPHAS, FAMILY_E, QUANTILE, SVR_GRID


METADATA = {
    "e1_svr_rbf_logratio": {"bag_C_gamma_epsilon": SVR_GRID},
    "e2_kernel_ridge_periodic": {"alpha": 2.5, "nonholiday_mad_clip": 2.5,
                                 "calibration": "median error on last 35 ordinary workdays"},
    "e3_spline_quantile_gam": {"quantile": QUANTILE, "alpha_candidates": ALPHAS,
                               "inner_validation": "two preceding disjoint 28-day forecast blocks, weighted MAPE"},
    "e4_macro_turnover_huber": {"monthly_ridge_alpha": 32, "max_monthly_log_adjustment": 0.12,
                                "training_origins": "weekly, complete next 30 days",
                                "ordinary": "normal_workday", "daily_huber_alpha": 7},
}


def _diagnostics(summary):
    for cv in ("cv5", "cv10"):
        folds = summary[f"{cv}_folds"]
        print("  " + cv.upper() + " folds (linear)  " + "  ".join(
            f"{fold} {s['total_score_lin']:.2f}" for fold, s in folds.items()
        ))
        print("  " + cv.upper() + " slices (days, linear, wMAPE)  " + "  ".join(
            f"{name} ({s['n_days']}, {s['total_score_lin']:.2f}, {s['w_mape']:.1%})"
            for name, s in summary[f"{cv}_by_slice"].items()
        ))


def main():
    start = perf_counter()
    panel = load_daily_panel()
    with threadpool_limits(limits=1):
        for model_id, predict in FAMILY_E.items():
            summary = evaluate_and_save_model(
                model_id, family="family_e_linear_kernel", fit_predict_fn=predict,
                panel=panel, run_cv10=True, extra_meta=METADATA[model_id],
            )
            five, ten = summary["cv5_mean"], summary["cv10_mean"]
            august = summary["cv5_folds"]["m201408"]
            print(f"{model_id}  CV5 {five['total_score_lin']:.3f} ({five['w_mape']:.2%})"
                  f"  CV10 {ten['total_score_lin']:.3f} ({ten['w_mape']:.2%})"
                  f"  Aug {august['total_score_lin']:.3f} ({august['w_mape']:.2%})", flush=True)
            _diagnostics(summary)
    print(f"Family E evaluation completed in {perf_counter() - start:.2f} s", flush=True)


if __name__ == "__main__":
    main()
