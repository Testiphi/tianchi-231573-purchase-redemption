"""Run W3's four classical models and print aggregate, fold and calendar-slice scores."""

from pathlib import Path
import sys
from time import perf_counter

sys.dont_write_bytecode = True
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from threadpoolctl import threadpool_limits

from src.cv import evaluate_and_save_model
from src.data import CACHE, _build_daily_panel, _check_panel, load_daily_panel
from src.models.family_c_stat_ts import MODELS


def _print_tables(summaries):
    aggregate, folds, slices = [], [], []
    for summary in summaries:
        model = summary["model_id"]
        for label, stats in [
            ("CV5 mean", summary["cv5_mean"]), ("CV5 weighted", summary["cv5_recent_weighted"]),
            ("CV5 pooled", summary["cv5_pooled"]), ("CV10 mean", summary["cv10_mean"]),
            ("CV10 pooled", summary["cv10_pooled"]), ("Aug", summary["cv5_folds"]["m201408"]),
        ]:
            aggregate.append({"model": model, "split": label, **stats})
        for cv in ("cv5", "cv10"):
            for fold, stats in summary[f"{cv}_folds"].items():
                folds.append({"model": model, "cv": cv, "fold": fold, **stats})
            for label, stats in summary[f"{cv}_by_slice"].items():
                slices.append({"model": model, "cv": cv, "slice": label, **stats})
    for title, rows in (("Aggregate scores", aggregate), ("Fold scores", folds), ("Slice scores", slices)):
        print(f"\n{title}")
        print(pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f"{x:.4f}"))


def _evaluate(model_id, predict, panel):
    origins = {}

    def forecast(train, future, cutoff):
        details = {}
        result = predict(train, future, cutoff, diagnostics=details)
        origins[str(cutoff.date())] = details
        return result

    return evaluate_and_save_model(model_id=model_id, family="family_c_stat_ts", fit_predict_fn=forecast,
                                   panel=panel, run_cv10=True, extra_meta={"fit_by_cutoff": origins})


def main():
    started = perf_counter()
    # Never create the shared cache in an isolated worker run.
    if CACHE.is_file():
        panel = load_daily_panel()
    else:
        panel = _build_daily_panel()
        _check_panel(panel)
    summaries = []
    with threadpool_limits(limits=1, user_api="blas"):
        for model_id, predict in MODELS.items():
            start = perf_counter()
            summary = _evaluate(model_id, predict, panel)
            summaries.append(summary)
            print(f"{model_id:28s} CV5 {summary['cv5_mean']['total_score_lin']:.3f}  "
                  f"CV10 {summary['cv10_mean']['total_score_lin']:.3f}  "
                  f"Aug {summary['cv5_folds']['m201408']['total_score_lin']:.3f}  "
                  f"{perf_counter() - start:.2f}s", flush=True)
    _print_tables(summaries)
    print(f"\nSuite runtime {perf_counter() - started:.2f}s", flush=True)


if __name__ == "__main__":
    main()
