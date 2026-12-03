"""Run Wave 2 family A, its causal checks, and paired structural ablations."""

from contextlib import redirect_stdout
from dataclasses import asdict
from functools import partial
from io import StringIO
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src import data
from src.cv import (CV5_FOLDS, CV10_FOLDS, TEST_SPLIT, PREDICTIONS,
                    _average_metrics, _score_folds, _validated_predictions, evaluate_and_save_model)
from src.metrics import evaluate_by_slice
from src.models.wave2_super_periodic import CONTROLS, MODELS, SPECS, forecast


EXPERIMENTS = data.ROOT / "experiments"
REPORT = EXPERIMENTS / "w2_a5_structural_report"
BASELINE = "a1_eb_periodic_robust"
FOLDS = {"cv5": CV5_FOLDS, "cv10": CV10_FOLDS}
METRIC = "total_score_lin"


def _dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def _evaluate(model_id, model, panel):
    checks, by_origin = [], {}
    observed = list(data.OBSERVED_COLUMNS)

    def checked(train, future, cutoff):
        clean = model(train, future, cutoff)
        dates = future["report_date"]
        expected = _validated_predictions(clean, dates)
        polluted = panel.copy()
        after = polluted["report_date"] > cutoff
        # Distinct, grossly different values for every future target, aggregate and macro,
        # including September NaNs. Exercise both direct callback arguments, bypassing CV's mask.
        rng = np.random.default_rng(cutoff.toordinal())
        replacements = rng.uniform(1.e10, 1.e12, size=(int(after.sum()), len(observed)))
        polluted.loc[after, observed] = replacements
        poisoned_future = future.merge(polluted[["report_date", *observed]], on="report_date",
                                       validate="one_to_one")
        replay = model(polluted, poisoned_future, cutoff)
        repeated = _validated_predictions(replay, dates)
        np.testing.assert_array_equal(expected[PREDICTIONS].to_numpy(), repeated[PREDICTIONS].to_numpy())
        if replay.attrs["diagnostics"] != clean.attrs["diagnostics"]:
            raise AssertionError("Post-cutoff values affected fitted parameters")
        key = str(cutoff.date())
        by_origin[key] = clean.attrs["diagnostics"]
        checks.append(dict(cutoff=key, end=str(dates.iloc[-1].date()), n_days=len(future),
                           n_future_observed_columns=len(observed), max_abs_delta_fen=0.,
                           min_fen=float(expected[PREDICTIONS].min().min())))
        return clean

    summary = evaluate_and_save_model(
        model_id, family="wave2_super_periodic", fit_predict_fn=checked, panel=panel, run_cv10=True,
        extra_meta={"specification": asdict(SPECS[model_id]),
                    "validation": "Fixed specifications. Exact post-cutoff replay on CV5, CV10 and September."})
    dest = EXPERIMENTS / model_id
    _dump(dest / "cutoff_diagnostics.json", by_origin)
    pd.DataFrame(checks).assign(fold=[f.name for f in (*CV5_FOLDS, *CV10_FOLDS, TEST_SPLIT)]).to_csv(
        dest / "causality_checks.csv", index=False)
    return summary


def _shared_tables(summaries):
    labels = {BASELINE: "W1-A1", **{model: f"W2-A{i}" for i, model in enumerate(MODELS, start=1)}}
    rows, folds, slices = {}, [], []
    for model, s in summaries.items():
        five, ten = s["cv5_mean"], s["cv10_mean"]
        aug = s["cv5_folds"]["m201408"]
        rows[labels[model]] = {
            "CV5": five[METRIC], "CV10": ten[METRIC], "Aug": aug[METRIC],
            "CV5 wMAPE %": 100 * five["w_mape"], "CV10 wMAPE %": 100 * ten["w_mape"],
            "Aug purchase bias %": 100 * aug["p_bias"]}
        for which in FOLDS:
            for fold, metrics in s[f"{which}_folds"].items():
                folds.append(dict(suite=which, fold=fold, model=labels[model], **metrics))
            for segment, metrics in s[f"{which}_by_slice"].items():
                slices.append(dict(suite=which, slice=segment, model=labels[model], **metrics))
    overview = pd.DataFrame.from_dict(rows, orient="index").rename_axis("model")
    fold_detail, slice_detail = pd.DataFrame(folds), pd.DataFrame(slices)
    overview.to_csv(REPORT / "overview.csv")
    fold_detail.to_csv(REPORT / "fold_metrics.csv", index=False)
    slice_detail.to_csv(REPORT / "slice_metrics.csv", index=False)
    print("\n30-day linear proxy score, arithmetic mean across folds")
    print(overview.round(2).to_string())
    for name, frame, keys in (("All folds", fold_detail, ["suite", "fold"]),
                              ("Pooled calendar slices", slice_detail, ["suite", "slice", "n_days"])):
        print("\n" + name)
        table = frame.pivot(index=keys, columns="model", values=METRIC)
        print(table[list(labels.values())].round(2).to_string())


def _inspect_artifacts(panel, summaries):
    """Check saved forecasts against canonical keys and truth, including overlapping origins."""
    truth = panel.set_index("report_date")[list(data.TARGETS)].rename(columns=dict(
        zip(data.TARGETS, ["true_purchase", "true_redeem"])))
    fold_slices, events = [], []
    for model in summaries:
        dest = EXPERIMENTS / model
        for which, folds in FOLDS.items():
            oof = pd.read_csv(dest / f"oof_{which}.csv", parse_dates=["report_date", "cutoff_date"])
            if sorted(oof["fold"].unique()) != sorted(f.name for f in folds):
                raise ValueError(f"Incomplete {model} {which}")
            for fold in folds:
                group = oof.loc[oof["fold"] == fold.name]
                dates = pd.date_range(fold.cutoff_date + pd.Timedelta(days=1), fold.horizon_end)
                _validated_predictions(group, dates)
                np.testing.assert_array_equal(group["cutoff_date"], np.repeat(fold.cutoff_date.to_datetime64(), len(group)))
                np.testing.assert_array_equal(group[truth.columns], truth.loc[group["report_date"]])
                for segment, metrics in evaluate_by_slice(group).items():
                    fold_slices.append(dict(model=model, suite=which, fold=fold.name, slice=segment, **metrics))
            if which == "cv5":
                selected = oof.loc[~oof.eval_slice.str.startswith("normal")].copy()
                for side in ("purchase", "redeem"):
                    selected[side + "_error_pct"] = 100 * (selected["pred_" + side] / selected["true_" + side] - 1)
                events.append(selected.assign(model=model))
        test = pd.read_csv(dest / "test_201409.csv", parse_dates=["report_date"])
        dates = pd.date_range(TEST_SPLIT.cutoff_date + pd.Timedelta(days=1), TEST_SPLIT.horizon_end)
        _validated_predictions(test, dates)
        test = test.merge(panel[["report_date", "eval_slice"]], on="report_date", validate="one_to_one")
        events.append(test.loc[~test.eval_slice.str.startswith("normal")].assign(model=model, fold=TEST_SPLIT.name))
    pd.DataFrame(fold_slices).to_csv(REPORT / "fold_slice_metrics.csv", index=False)
    pd.concat(events, ignore_index=True).to_csv(REPORT / "exceptional_days.csv", index=False)


def _ablate(panel):
    records = []
    for name, spec in CONTROLS.items():
        parent = next(m for m in MODELS if m.startswith("w2_" + name.split("_")[0] + "_"))
        s = json.loads((EXPERIMENTS / parent / "summary.json").read_text(encoding="utf-8"))
        for which, folds in FOLDS.items():
            oof, per_fold = _score_folds(panel, folds, partial(forecast, spec=spec))
            controls = [("mean", "all", _average_metrics(per_fold), s[f"{which}_mean"])]
            controls.extend(("fold", f, metrics, s[f"{which}_folds"][f]) for f, metrics in per_fold.items())
            controls.extend(("slice", k, metrics, s[f"{which}_by_slice"][k])
                            for k, metrics in evaluate_by_slice(oof).items())
            for kind, key, metrics, primary in controls:
                records.append(dict(control=name, parent=parent, suite=which, scope=kind, group=key,
                                    linear=metrics[METRIC], parent_minus_control=primary[METRIC] - metrics[METRIC],
                                    purchase_bias_pct=100 * metrics["p_bias"], redeem_bias_pct=100 * metrics["r_bias"]))
    result = pd.DataFrame(records)
    result.to_csv(REPORT / "paired_controls.csv", index=False)
    print("\nPrimary minus paired control, mean linear points")
    print(result.loc[result.scope == "mean"].pivot(index="control", columns="suite",
                                                  values="parent_minus_control").round(2).to_string())


def _quarter_audit():
    model = "w2_a2_holiday_qend_eb"
    fits = json.loads((EXPERIMENTS / model / "cutoff_diagnostics.json").read_text(encoding="utf-8"))
    rows = []
    for origin, components in fits.items():
        for component, details in components.items():
            for row in details["quarter"]["months"]:
                rows.append(dict(origin=origin, component=component, month=row["month"], segment=row["segment"],
                                 neighbors=",".join(row["neighbors"]), n=row["n"], weight=row["weight"],
                                 contrast_pct=100 * np.expm1(row["log_contrast"])))
    table = pd.DataFrame(rows)
    table.to_csv(REPORT / "quarter_contrasts.csv", index=False)
    latest = table.loc[(table.origin == str(TEST_SPLIT.cutoff_date.date())) & (table.component == "capped")]
    print("\nHistorical quarter contrasts at the September origin, capped component (%)")
    print(latest.pivot(index="month", columns="segment", values="contrast_pct").round(2).to_string())


def main():
    if data.CACHE.is_file():
        panel = data.load_daily_panel()
    else:
        # The worker may read the original archive but may only write its own experiments.
        panel = data._build_daily_panel()
        data._check_panel(panel)
    REPORT.mkdir(exist_ok=True)
    summaries = {BASELINE: json.loads((EXPERIMENTS / BASELINE / "summary.json").read_text(encoding="utf-8"))}
    with threadpool_limits(limits=1):
        for name, model in MODELS.items():
            summaries[name] = _evaluate(name, model, panel)
        _inspect_artifacts(panel, summaries)
        report = StringIO()
        with redirect_stdout(report):
            _shared_tables(summaries)
            _quarter_audit()
            _ablate(panel)
            print("\nCV10 counts origin/date pairs. Month edges overlap the other calendar slices.")
            print("Quarter contrasts use ordinary days and completed same-regime neighbor months at each origin.")
            print("Pre-March contrasts use redemption relative to purchase. Missing cells lack sufficient support.")
            print("September has no observed targets. All four models passed exact post-cutoff replay on 16 forecasts each.")
        (REPORT / "comparison.txt").write_text(report.getvalue().lstrip(), encoding="utf-8")
        print(report.getvalue(), end="")


if __name__ == "__main__":
    main()
