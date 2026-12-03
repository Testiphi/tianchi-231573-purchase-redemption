"""Run all Family A outer folds and print the 30-day proxy scores."""

import json
from pathlib import Path
import sys
from time import perf_counter

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from threadpoolctl import threadpool_limits

from src.cv import CV5_FOLDS, CV10_FOLDS, PREDICTIONS, evaluate_and_save_model
from src.data import ROOT, TARGETS, load_daily_panel
from src.metrics import evaluate_predictions
from src.models.family_a_periodic import MODELS, compare_fixed_quantiles


def _summary_row(summary):
    mean = summary["cv5_mean"]
    row = {
        "Model": summary["model_id"], "CV5 Linear": mean["total_score_lin"],
        "CV5 Pow15": mean["total_score_pow15"], "CV5 Composite": mean["total_score_composite"],
        "CV5 P": mean["p_score_lin"], "CV5 R": mean["r_score_lin"],
        "CV10 Linear": summary["cv10_mean"]["total_score_lin"],
        "Aug Linear": summary["cv5_folds"]["m201408"]["total_score_lin"],
        "CV5 wMAPE %": 100 * mean["w_mape"],
    }
    for name, label in (("statutory_holiday", "Holiday"), ("makeup_workday", "Makeup"),
                        ("pre_holiday_workday", "Pre"), ("post_holiday_return", "Return"),
                        ("month_start_end", "Month edge")):
        row[label] = summary["cv5_by_slice"][name]["total_score_lin"]
    return row


def _quantile_scores(controls, panel):
    truth = panel.set_index("report_date")[list(TARGETS)].set_axis(["true_purchase", "true_redeem"], axis=1)
    result = {}
    for label, folds in (("CV5", CV5_FOLDS), ("CV10", CV10_FOLDS)):
        paired = {}
        for fold in folds:
            dates = pd.date_range(fold.cutoff_date + pd.Timedelta(days=1), fold.horizon_end)
            for profile, values in controls[fold.cutoff_date, fold.horizon_end].items():
                frame = pd.DataFrame(values, columns=PREDICTIONS, index=dates).join(truth)
                score = evaluate_predictions(frame)
                paired.setdefault(profile, {})[fold.name] = score["total_score_lin"]
        result[label] = {p: {"linear": sum(s.values()) / len(s), "folds": s}
                         for p, s in paired.items()}
    return result


def main():
    start = perf_counter()
    panel = load_daily_panel()
    rows = []
    with threadpool_limits(limits=1):
        for model_id, model in MODELS.items():
            tuning = {}
            controls = {}

            def predict(train_df, future_df, cutoff_date):
                if model_id == "a3_joint_l1_quantile":
                    result = compare_fixed_quantiles(train_df, future_df, cutoff_date)
                    controls[cutoff_date, future_df["report_date"].iloc[-1]] = result.attrs["fixed_quantiles"]
                else:
                    result = model(train_df, future_df, cutoff_date)
                tuning[str(cutoff_date.date())] = result.attrs["tuning"]
                return result

            summary = evaluate_and_save_model(
                model_id, family="family_a_periodic", fit_predict_fn=predict,
                panel=panel, run_cv10=True,
                extra_meta={"validation": "Nested 28-day origins; see tuning.json"},
            )
            dest = ROOT / "experiments" / model_id
            (dest / "tuning.json").write_text(
                json.dumps(tuning, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
            )
            if controls:
                comparison = _quantile_scores(controls, panel)
                (dest / "quantile_controls.json").write_text(
                    json.dumps(comparison, indent=2, allow_nan=False) + "\n", encoding="utf-8",
                )
                for fold_set, profiles in comparison.items():
                    print(f"Fixed quantiles, {fold_set} Linear: " + ", ".join(
                        f"{name} {s['linear']:.2f}" for name, s in profiles.items()
                    ))
            rows.append(_summary_row(summary))
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print(f"Family A elapsed: {perf_counter() - start:.2f} s")


if __name__ == "__main__":
    main()
