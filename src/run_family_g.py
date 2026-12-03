"""Run all Family G folds and print local proxy diagnostics. Use python -B."""

import os
from pathlib import Path
import sys
from time import perf_counter

sys.dont_write_bytecode = True
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
# These small dense fits are faster single-threaded, especially during a worker wave.
for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[variable] = "1"

from src.cv import evaluate_and_save_model
from src.data import CACHE, _build_daily_panel, _check_panel, load_daily_panel
from src.models.family_g_neural import FAMILY_G, G2_SEEDS, G3_SEEDS, G4_SEEDS, check_gradients


META = {
    "g1_direct_metric_loglinear": {"optimizer": "ridge start, analytical L-BFGS-B", "cap_weight": 0.35},
    "g2_direct_metric_mlp": {"optimizer": "full-batch Adam", "epochs": 52, "hidden": 24,
                             "seeds": G2_SEEDS, "cap_weight": 0.10},
    "g3_nbeats_basis_net": {"optimizer": "analytical L-BFGS-B", "conditional_basis_terms": 5,
                            "hidden": 8, "seeds": G3_SEEDS, "cap_weight": 0.35},
    "g4_bagged_sklearn_mlp_ratio": {"optimizer": "sklearn Adam", "seeds": G4_SEEDS,
                                    "architectures": [[32, 16], [24, 12], [32]],
                                    "early_stopping": "frozen 31-day origin, then full history refit",
                                    "target": "calendar-group MAD winsorized multi-origin log ratios"},
}


def _reuse_forecasts(predict):
    # CV5 precedes CV10 in the shared evaluator. At four cutoffs the CV10
    # request is identical or a prefix. Cache only within this fixed panel/run.
    cache = {}

    def callback(train, future, cutoff):
        prior = cache.get(cutoff)
        dates = future["report_date"].reset_index(drop=True)
        if prior is not None and prior["report_date"].iloc[:len(dates)].equals(dates):
            return prior.iloc[:len(dates)].copy()
        cache[cutoff] = predict(train, future, cutoff)
        return cache[cutoff].copy()

    return callback


def _report(summary):
    for cv in ("cv5", "cv10"):
        mean = summary[cv + "_mean"]
        folds = summary[cv + "_folds"]
        print(f"  {cv.upper()}  linear {mean['total_score_lin']:.2f}  "
              f"composite {mean['total_score_composite']:.2f}  wMAPE {mean['w_mape']:.2%}")
        print("    " + "  ".join(f"{k} {v['total_score_lin']:.2f}" for k, v in folds.items()))
        for name, v in summary[cv + "_by_slice"].items():
            print(f"    {name:21} n={v['n_days']:3}  linear {v['total_score_lin']:6.2f}"
                  f"  wMAPE {v['w_mape']:6.2%}")
    august = summary["cv5_folds"]["m201408"]
    print(f"  August  linear {august['total_score_lin']:.2f}  wMAPE {august['w_mape']:.2%}", flush=True)


def main():
    start = perf_counter()
    errors = check_gradients()
    print("Maximum finite-difference errors", errors, flush=True)
    if CACHE.is_file():
        panel = load_daily_panel()
    else:
        # This worker must never generate a shared cache.
        panel = _build_daily_panel()
        _check_panel(panel)
    for model_id, predict in FAMILY_G.items():
        model_start = perf_counter()
        meta = dict(META[model_id], anchor="trailing equal-weekday log turnover times origin AUM")
        if model_id[:2] in errors:
            meta["max_grad_diff"] = errors[model_id[:2]]
            meta["historical_origins"] = "1-day ramp; mature daily loss averaged over available 1/15/30-day origins"
        summary = evaluate_and_save_model(
            model_id, family="family_g_neural", fit_predict_fn=_reuse_forecasts(predict),
            panel=panel, run_cv10=True, extra_meta=meta,
        )
        print(f"{model_id}  {perf_counter() - model_start:.2f}s")
        _report(summary)
    print(f"Total evaluation time {perf_counter() - start:.2f}s", flush=True)


if __name__ == "__main__":
    main()
