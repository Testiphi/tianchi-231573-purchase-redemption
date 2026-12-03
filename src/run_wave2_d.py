"""Evaluate the four Wave 2 residual models, their paired bases and cutoff invariance."""

import json
import os
import sys
from pathlib import Path
from time import perf_counter

sys.dont_write_bytecode = True
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd

from src.cv import CV5_FOLDS, CV10_FOLDS, PREDICTIONS, TEST_SPLIT, evaluate_and_save_model
from src.data import CACHE, OBSERVED_COLUMNS, ROOT, _build_daily_panel, _check_panel, load_daily_panel
from src.metrics import evaluate_by_slice, evaluate_predictions
from src.models.wave2_super_gbdt import COMPONENTS, KINDS, MODELS, SEEDS, FoldDesign, forecast


def _json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _check_forecast(out):
    actual = out[PREDICTIONS].to_numpy()
    for amounts in (actual, np.array(out.attrs["base"])):
        if not (np.isfinite(amounts).all() and (amounts > 0).all()):
            raise AssertionError("Nonpositive or nonfinite forecast")
    details = out.attrs["tuning"]
    best = details["candidates"].index(tuple(details["scale"]))
    if details["inner_scores"][best] < details["inner_scores"][0] - 1e-10:
        raise AssertionError("Selected scale lost to zero on inner folds")
    if "ledger" in out.attrs:
        ledger = np.array(out.attrs["ledger"])
        if not np.isfinite(ledger).all() or (ledger <= 0).any():
            raise AssertionError("Invalid component or balance")
        np.testing.assert_allclose(actual[:, 0], ledger[:, :2].sum(axis=1) + ledger[:, 5])
        np.testing.assert_allclose(actual[:, 1], ledger[:, 2:5].sum(axis=1))
        np.testing.assert_allclose(ledger[:, 7], ledger[:, 6] + actual[:, 0] - actual[:, 1])
        np.testing.assert_allclose(ledger[1:, 6], ledger[:-1, 7])


def _check_cutoff(panel, model_id, reference):
    """Bypass the evaluator's future-column filter and all clean prediction caches."""
    cutoff = pd.Timestamp("2014-06-30")
    end = pd.Timestamp("2014-07-31")
    day = panel["report_date"]
    cols = list(OBSERVED_COLUMNS)
    def perturb(after):
        frame = panel.copy()
        mask = day > after
        # Vary by date/field, including unknown September values and inactive legs.
        old = frame.loc[mask, cols].fillna(0.).to_numpy()
        frame.loc[mask, cols] = (3. * old + 1.e8 + np.arange(old.size).reshape(old.shape))
        return frame

    damaged = perturb(cutoff)
    future_mask = (day > cutoff) & (day <= end)
    rerun = MODELS[model_id](damaged, damaged.loc[future_mask], cutoff)
    fields = [("forecast", rerun[PREDICTIONS], reference[PREDICTIONS])]
    for key in ("base", "residual", "ledger"):
        if key in reference.attrs:
            fields.append((key, rerun.attrs[key], reference.attrs[key]))
    maximum = {}
    for key, left, right in fields:
        np.testing.assert_array_equal(left, right)
        maximum[key] = float(np.max(np.abs(np.asarray(left) - np.asarray(right))))
    if reference.attrs["tuning"] != rerun.attrs["tuning"]:
        raise AssertionError("Post-cutoff values changed shrink selection or inner scores")

    # Poison dates INSIDE the outer training set, after an earlier row origin.
    # The corresponding design and structural paths (including cap restoration)
    # must still agree even though their subsequent observed labels now differ.
    origin = pd.Timestamp("2014-05-16")
    altered = perturb(origin)
    clean, dirty = [FoldDesign(frame, frame.loc[future_mask], cutoff, KINDS[model_id])
                    for frame in (panel, altered)]
    i = clean.dates.get_loc(origin)
    base, test = clean.block(i, 28, {}), dirty.block(i, 28, {})
    if np.array_equal(clean.labels[i + 1:i + 29], dirty.labels[i + 1:i + 29]):
        raise AssertionError("Perturbation failed to change historical labels")
    for key in ("x", "native", "restore"):
        np.testing.assert_array_equal(getattr(base, key), getattr(test, key))
    np.testing.assert_array_equal(base.totals(0., 0.), test.totals(0., 0.))
    return dict(cutoff=str(cutoff.date()), historical_origin=str(origin.date()),
                perturbed_observation_columns=len(cols), max_absolute_difference=maximum,
                historical_features_base_and_rescale_equal=True, inner_scores_and_scales_equal=True)


def _paired_diagnostics(dest, forecasts):
    records, deltas = [], {}
    for cv, folds in (("cv5", CV5_FOLDS), ("cv10", CV10_FOLDS)):
        oof = pd.read_csv(dest / f"oof_{cv}.csv", parse_dates=["cutoff_date", "report_date"])
        base = oof.copy()
        for fold in folds:
            hit = oof["fold"] == fold.name
            reference = forecasts[fold.cutoff_date, int(hit.sum())]
            np.testing.assert_array_equal(oof.loc[hit, "report_date"], reference["report_date"])
            base.loc[hit, PREDICTIONS] = reference.attrs["base"]
        for c in PREDICTIONS:
            oof["stage1_" + c] = base[c]
        oof.to_csv(dest / f"paired_{cv}.csv", index=False)
        per_stage = []
        for label, frame in (("stage1", base), ("stage1+gbdt", oof)):
            def record(part, result):
                records.append(dict(cv=cv, group=part, stage=label, **result))
            results = []
            for fold in folds:
                part = frame.loc[frame["fold"] == fold.name]
                metric = evaluate_predictions(part)
                results.append(metric)
                record(fold.name, dict(n_days=len(part), **metric))
            means = pd.DataFrame(results).mean().to_dict()
            record("mean", means)
            per_stage.append(means["total_score_lin"])
            record("pooled", dict(n_days=len(frame), **evaluate_predictions(frame)))
            for name, result in evaluate_by_slice(frame).items():
                record(name, result)
        deltas[cv] = dict(stage1=per_stage[0], boosted=per_stage[1], delta=per_stage[1] - per_stage[0])
    table = pd.DataFrame(records)
    table.to_csv(dest / "diagnostics.csv", index=False)
    print(table.to_string(index=False, float_format=lambda x: f"{x:.4f}", na_rep="-"), flush=True)
    print("Paired Stage-1-only vs Stage-1+GBDT (mean linear score)")
    print(pd.DataFrame(deltas).T.to_string(float_format=lambda x: f"{x:.4f}"), flush=True)
    return deltas


def main():
    start = perf_counter()
    panel = load_daily_panel() if CACHE.is_file() else _build_daily_panel()
    _check_panel(panel)
    reports = []
    for model_id, kind in KINDS.items():
        begin = perf_counter()
        print(f"Running {model_id}", flush=True)
        cache, forecasts = ({}, {}), {}
        def predict(history, future, cutoff):
            key = cutoff, len(future)
            if key not in forecasts:
                out = forecast(history, future, cutoff, kind, cache=cache)
                _check_forecast(out)
                forecasts[key] = out
            return forecasts[key]

        summary = evaluate_and_save_model(
            model_id, family="wave2_super_gbdt", fit_predict_fn=predict, panel=panel, run_cv10=True,
            extra_meta=dict(seeds=list(SEEDS), training_origin_stride_days=14, amount_unit="fen",
                            inner_validation="up to three completed nonoverlapping 28-day windows",
                            residual_clip=[-0.35, 0.35], structural_target=kind))
        dest = ROOT / "experiments" / model_id
        scores = _paired_diagnostics(dest, forecasts)
        verify = _check_cutoff(panel, model_id, forecasts[pd.Timestamp("2014-06-30"), 31])
        tuning = {f"{origin:%Y-%m-%d}/{n}": out.attrs["tuning"] for (origin, n), out in forecasts.items()}
        _json(dest / "inner_validation.json", tuning)
        sep = forecasts[TEST_SPLIT.cutoff_date, 30]
        sep_paired = sep.copy()
        sep_paired[["stage1_" + c for c in PREDICTIONS]] = sep.attrs["base"]
        sep_paired.to_csv(dest / "paired_test_201409.csv", index=False)
        if kind == "components":
            ledger = pd.DataFrame(sep.attrs["ledger"], columns=[*COMPONENTS, "share_amt", "yBalance",
                                                                "tBalance", *PREDICTIONS])
            ledger.insert(0, "report_date", sep["report_date"])
            ledger.to_csv(dest / "test_ledger.csv", index=False)
        elapsed = perf_counter() - begin
        aug = summary["cv5_folds"]["m201408"]["total_score_lin"]
        _json(dest / "verification.json", dict(ablation=scores, august_linear=aug, seconds=elapsed,
                                               positive_and_finite=True, perturbation=verify))
        reports.append(dict(model=model_id, cv5=scores["cv5"]["boosted"], delta5=scores["cv5"]["delta"],
                            cv10=scores["cv10"]["boosted"], delta10=scores["cv10"]["delta"],
                            august=aug, seconds=elapsed))
        print(f"Passed cutoff perturbations, positive forecasts and inner-score checks in {elapsed:.2f}s",
              flush=True)
    print(pd.DataFrame(reports).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    elapsed = perf_counter() - start
    print(f"Full suite including verification: {elapsed:.2f}s (under 180s: {elapsed < 180})", flush=True)
    _json(ROOT / "experiments" / next(iter(KINDS)) / "suite_runtime.json",
          dict(seconds=elapsed, under_180_seconds=elapsed < 180, models=reports))


if __name__ == "__main__":
    main()
