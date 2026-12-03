"""Run W17, its paired ablations, and the July-cutoff poison replay. Outputs stay in w3_*."""

from functools import partial
from io import StringIO
import json
from pathlib import Path
import sys
from time import perf_counter

sys.dont_write_bytecode = True
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src import data
from src.cv import (CV5_FOLDS, CV10_FOLDS, DIAGNOSTICS, PREDICTIONS, TEST_SPLIT,
                    _average_metrics, _score_folds, evaluate_and_save_model)
from src.metrics import evaluate_by_slice, evaluate_predictions
from src.models import wave2_super_periodic as eb
from src.models.wave3_adaptive_dow import DEFAULT, HALF_LIVES, MODELS
from src.run_wave25_b import LedgerCache, RAW_FIELDS, _digest, _load_rows, _validate_components


DEST = data.ROOT / "experiments"
REPORT = DEST / "w3_w17_forensics"
AUG = CV5_FOLDS[-1]
PARENTS = {
    "w3_f2_tier_fastdow_asymq": "w25_f2_tier_segqend_whale",
    "w3_a1_eb_fastdow_500k": "w2_a1_whale_eb_periodic",
    "w3_c1_sarimax_fastdow_asymq": "w25_c_sarimax_segqend_500k",
    "w3_f1_city_fastdow_asymq": "w25_f1_city_segqend_whale",
}
CAP_CONTROL = "w8_a1_redeem_cap_500k"


def _write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _bind(name, ledger):
    args = {"ledger": ledger} if name.startswith("w3_f") else {}
    return partial(MODELS[name], cache={}, **args)


def _evaluate(name, panel, ledger):
    bound = _bind(name, ledger)
    selections, control_frames = {}, []
    clean_august = september = None
    monthly = {(fold.cutoff_date, fold.horizon_end): fold for fold in CV5_FOLDS}

    def forecast(train, future, cutoff):
        nonlocal clean_august, september
        fold = monthly.get((cutoff, future.report_date.iloc[-1]))
        do_controls = fold is not None and fold.name not in selections
        if do_controls:
            result, paired = bound(train, future, cutoff, controls=True)
            for key, pred in paired.items():
                pd.testing.assert_series_equal(pred.report_date, future.report_date)
                frame = future[DIAGNOSTICS].copy()
                frame.insert(0, "fold", fold.name)
                frame.insert(1, "variant", key)
                frame[PREDICTIONS] = pred[PREDICTIONS]
                control_frames.append(frame)
        else:
            result = bound(train, future, cutoff)
        if name.startswith("w3_f"):
            _validate_components(result, train, PARENTS[name])
        evidence = result.attrs["selection"]
        prior_end = None
        for block in evidence["blocks"]:
            origin, end = pd.Timestamp(block["origin"]), pd.Timestamp(block["observed_through"])
            if not origin < end <= cutoff or (prior_end is not None and prior_end > origin):
                raise AssertionError("Unsettled or overlapping inner evaluations")
            prior_end = end
        # Overlapping CV5/CV10 callbacks can request the same cutoff and horizon.
        label = fold.name if do_controls else f"{cutoff.date()}_{len(future)}d"
        selections[label] = dict(cutoff=str(cutoff.date()), **evidence)
        if do_controls and fold == AUG:
            clean_august = result.copy()
        if cutoff == TEST_SPLIT.cutoff_date:
            september = result.copy()
        return result

    start = perf_counter()
    summary = evaluate_and_save_model(name, family="wave3_adaptive_dow", fit_predict_fn=forecast,
                                      panel=panel, run_cv10=True, extra_meta={
                                          "parent": PARENTS[name], "half_life_candidates_days": HALF_LIVES,
                                          "cold_start_days": DEFAULT.half_life,
                                          "q_purchase": DEFAULT.q_purchase, "q_redeem": DEFAULT.q_redeem,
                                      })
    dest = DEST / name
    _write_json(dest / "inner_selection.json", selections)
    controls = pd.concat(control_frames, ignore_index=True)
    truth = panel.set_index("report_date").loc[controls.report_date, list(data.TARGETS)].to_numpy()
    controls[["true_purchase", "true_redeem"]] = truth
    controls.to_csv(dest / "paired_cv5.csv", index=False, date_format="%Y-%m-%d")
    if name.startswith("w3_f"):
        september.to_csv(dest / "test_components.csv", index=False)
    for filename, count in (("oof_cv5", 153), ("oof_cv10", 300), ("test_201409", 30)):
        frame = _read(dest / f"{filename}.csv")
        values = frame[PREDICTIONS].to_numpy()
        if len(frame) != count or frame.isna().any().any() or not (np.isfinite(values) & (values > 0)).all():
            raise AssertionError(f"Invalid persisted {name}/{filename}")
        if filename == "test_201409":
            np.testing.assert_array_equal(values, september[PREDICTIONS])
        elif filename == "oof_cv5":
            np.testing.assert_array_equal(frame.loc[frame.fold == AUG.name, PREDICTIONS], clean_august[PREDICTIONS])
    elapsed = perf_counter() - start
    print(f"{name} | CV5 {summary['cv5_mean']['total_score_lin']:.2f} | "
          f"CV10 {summary['cv10_mean']['total_score_lin']:.2f} | {elapsed:.2f}s", flush=True)
    return clean_august, controls, elapsed


def _read(path):
    # Python's float parser round-trips the saved strings for the bitwise readback.
    return pd.read_csv(path, parse_dates=["report_date"], converters=dict.fromkeys(PREDICTIONS, float))


def _poison_replay(panel, ledger, profiles, clean):
    cutoff = AUG.cutoff_date
    dirty = panel.copy()
    after = dirty.report_date > cutoff
    fields = list(data.OBSERVED_COLUMNS)
    dirty.loc[after, fields] = dirty.loc[after, fields].fillna(0) * -2 - 314159
    exposed = dirty.loc[dirty.report_date.between(cutoff + pd.Timedelta(days=1), AUG.horizon_end)].copy()
    raw = ledger.rows.copy()
    suffix = raw.report_date > int(cutoff.strftime("%Y%m%d"))
    nrows = int(suffix.sum())
    if nrows != 382_923:
        raise AssertionError(f"Expected 382,923 raw rows after July 31, found {nrows:,}")
    financial = [key for key in RAW_FIELDS if key not in ("report_date", "user_id")]
    raw.loc[suffix, financial] = raw.loc[suffix, financial] // 2 + 76543
    raw.loc[suffix, "user_id"] = -1 - raw.loc[suffix, "user_id"]
    poisoned = LedgerCache(raw, profiles)
    checks = {}
    for name, expected in clean.items():
        replay = _bind(name, poisoned)(dirty, exposed, cutoff)
        pd.testing.assert_frame_equal(expected, replay, check_exact=True)
        if expected.attrs != replay.attrs:
            raise AssertionError("Inner selection or validation scores changed after poisoning")
        uses_raw = name.startswith("w3_f")
        diff = float(np.max(abs(expected[PREDICTIONS].to_numpy() - replay[PREDICTIONS].to_numpy())))
        checks[name] = dict(cutoff=str(cutoff.date()), days=len(replay), max_abs_diff_fen=diff,
                            exact_all_columns_and_selection=True, clean_sha256=_digest(expected),
                            perturbed_sha256=_digest(replay), poisoned_panel_days=int(after.sum()),
                            poisoned_panel_columns=fields, poisoned_raw_rows=nrows if uses_raw else 0,
                            poisoned_raw_fields=["user_id", *financial] if uses_raw else [])
        _write_json(DEST / name / "cutoff_replay.json", checks[name])
        print(f"{name} | {cutoff.date()} replay {diff:.2f} fen | "
              f"{checks[name]['poisoned_raw_rows']:,} raw rows", flush=True)
    return checks


def _weekday_scores(frame):
    dow = frame.report_date.dt.day_of_week
    result = {}
    for day, side, short in ((6, "redeem", "sun_r"), (0, "purchase", "mon_p")):
        rows = frame.loc[dow == day]
        err = rows["pred_" + side] / rows["true_" + side] - 1.
        result[short + "_n"] = len(rows)
        result[short + "_linear"] = evaluate_predictions(rows)[side[0] + "_score_lin"]
        result[short + "_median_bias_pct"] = 100 * np.median(err)
    return result


def _mean_scores(frame):
    return _average_metrics({key: evaluate_predictions(rows) for key, rows in frame.groupby("fold")})


def _compare(panel, paired):
    names = [*MODELS, *PARENTS.values(), CAP_CONTROL]
    summaries, periods = {}, {}
    # Recompute W8's cap-only comparator under the unchanged A1 specification.
    cap_fn = partial(eb.forecast, spec=eb.CONTROLS["a1_redeem_cap_500k"])
    for name in names:
        if name == CAP_CONTROL:
            frames = {}
            summary = {}
            for suite, folds in (("cv5", CV5_FOLDS), ("cv10", CV10_FOLDS)):
                frame, scores = _score_folds(panel, folds, cap_fn)
                frames[suite] = frame
                summary[suite + "_mean"] = _average_metrics(scores)
                summary[suite + "_folds"] = scores
        else:
            directory = DEST / name
            summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
            frames = {s: _read(directory / f"oof_{s}.csv") for s in ("cv5", "cv10")}
        frames["August"] = frames["cv5"].loc[frames["cv5"].fold == AUG.name]
        periods[name], summaries[name] = frames, summary
    aggregates, folds, slices, comparisons, ablations = [], [], [], [], []
    reference = periods[next(iter(MODELS))]
    for name in names:
        s = summaries[name]
        a, b = s["cv5_mean"], s["cv10_mean"]
        five = periods[name]["cv5"]
        aggregates.append(dict(model=name, cv5_lin=a["total_score_lin"], cv5_comp=a["total_score_composite"],
                               cv10_lin=b["total_score_lin"], cv10_comp=b["total_score_composite"],
                               aug_lin=s["cv5_folds"][AUG.name]["total_score_lin"], cv5_wmape_pct=100*a["w_mape"],
                               cv5_p_median_bias_pct=100*np.median(five.pred_purchase / five.true_purchase - 1)))
        for label, frame in periods[name].items():
            keys = ["fold", "report_date", "eval_slice", "true_purchase", "true_redeem"]
            pd.testing.assert_frame_equal(frame[keys].reset_index(drop=True),
                                          reference[label][keys].reset_index(drop=True), check_dtype=False)
            for key, metrics in evaluate_by_slice(frame).items():
                slices.append(dict(model=name, suite=label, slice=key, **metrics))
        for suite in ("cv5", "cv10"):
            for key, metrics in s[suite + "_folds"].items():
                folds.append(dict(model=name, suite=suite, fold=key, **metrics))
    for name, parent in PARENTS.items():
        full = periods[name]["cv5"]
        for stage, source in (("parent", parent), ("w17", name)):
            comparisons.append(dict(model=name, stage=stage, source=source, **_weekday_scores(periods[source]["cv5"])))
        for variant, frame in [("full", full), *paired[name].groupby("variant")]:
            stats = _mean_scores(frame)
            ablations.append(dict(model=name, variant=variant, cv5_lin=stats["total_score_lin"],
                                  cv5_comp=stats["total_score_composite"], cv5_wmape_pct=100*stats["w_mape"],
                                  **_weekday_scores(frame)))
    rare_checks = {}
    c1 = "w3_c1_sarimax_fastdow_asymq"
    for suite in ("cv5", "cv10"):
        current, parent = (periods[k][suite] for k in (c1, PARENTS[c1]))
        rare = current.eval_slice.isin(["statutory_holiday", "pre_holiday_workday"])
        prediction = current.loc[rare, PREDICTIONS].to_numpy()
        previous = parent.loc[rare, PREDICTIONS].to_numpy()
        np.testing.assert_allclose(prediction, previous, rtol=0., atol=1.e-4)
        rare_checks[suite] = dict(rows=int(rare.sum()), max_abs_diff_fen=float(abs(prediction - previous).max()))
    tables = dict(overall=pd.DataFrame(aggregates), folds=pd.DataFrame(folds), calendar=pd.DataFrame(slices),
                  weekday_before_after=pd.DataFrame(comparisons), paired_ablations=pd.DataFrame(ablations))
    for key, table in tables.items():
        table.to_csv(REPORT / f"{key}.csv", index=False)
    buf = StringIO()

    def show(title, table, index=False):
        print(f"\n{title}\n{table.to_string(index=index, float_format=lambda x: f'{x:.2f}')}", file=buf)

    show("Equal fold means, August holdout and weighted MAPE (%)", tables["overall"])
    show("CV5 before and after, all Sundays and Mondays, signed median 100 * (pred/true - 1)",
         tables["weekday_before_after"].drop(columns="source"))
    show("CV5 one-change controls. Unvaried settings held fixed, each variant refits its own historical feedback.",
         tables["paired_ablations"].drop(columns=["sun_r_n", "mon_p_n"]))
    labels = {n: "_".join(n.split("_")[:2]).upper() for n in names}
    for suite in ("cv5", "cv10"):
        rows = tables["folds"].loc[tables["folds"].suite == suite]
        show(suite.upper() + " fold linear scores",
             rows.pivot(index="fold", columns="model", values="total_score_lin")[names].rename(columns=labels), True)
    for suite in ("cv5", "cv10", "August"):
        rows = tables["calendar"].loc[tables["calendar"].suite == suite]
        show(suite + " calendar linear scores (month edges overlap other slices)",
             rows.pivot(index=["slice", "n_days"], columns="model",
                        values="total_score_lin")[names].rename(columns=labels), True)
    report = buf.getvalue()
    (REPORT / "comparison.txt").write_text(report, encoding="utf-8")
    print(report, end="", flush=True)
    return rare_checks


def main():
    start = perf_counter()
    REPORT.mkdir(parents=True, exist_ok=True)
    panel = data.load_daily_panel() if data.CACHE.is_file() else data._build_daily_panel()
    data._check_panel(panel)
    rows, profiles = _load_rows()
    ledger = LedgerCache(rows, profiles)
    del rows
    clean, paired, timings = {}, {}, {}
    with threadpool_limits(limits=1):
        for name in MODELS:
            clean[name], paired[name], timings[name] = _evaluate(name, panel, ledger)
        checks = _poison_replay(panel, ledger, profiles, clean)
        rare = _compare(panel, paired)
    elapsed = perf_counter() - start
    _write_json(REPORT / "verification.json", dict(suite_seconds=elapsed, model_seconds=timings,
                finite_positive_readback=True, cohort_sums_and_tier_stock_verified=True,
                cutoff_checks=checks, sarimax_rare_vs_saved_parent=rare))
    print(f"Full W17 suite including ablations and replay {elapsed:.2f}s", flush=True)


if __name__ == "__main__":
    main()
