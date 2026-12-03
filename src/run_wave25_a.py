"""Evaluate the four fixed W13 specifications and replay every forecast with poisoned inputs."""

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
from src.cv import (CV5_FOLDS, CV10_FOLDS, PREDICTIONS, TEST_SPLIT, _validated_predictions,
                    evaluate_and_save_model)
from src.models.wave25_unified_champions import MODELS, w25_b_comp_segqend_simshare
from src.run_wave2_b import _audit_ledger, _diagnostics, _ledger_rows


DEST = data.ROOT / "experiments"
SCHEMES = {"cv5": CV5_FOLDS, "cv10": CV10_FOLDS, "201409": (TEST_SPLIT,)}
REFERENCES = ("w2_a1_whale_eb_periodic", "w2_a3_user_yield_eb", "w2_c1_sarimax_qend_yield",
              "w2_e1_spline_gam_qend_whale", "w2_b1_comp_eb_simshare")


def _write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def _readback(dest, suite, folds, panel):
    is_test = suite == "201409"
    frame = pd.read_csv(dest / ("test_201409.csv" if is_test else f"oof_{suite}.csv"),
                        parse_dates=["report_date"])
    expected_count = {"cv5": 153, "cv10": 300, "201409": 30}[suite]
    if len(frame) != expected_count:
        raise AssertionError(f"{dest.name} {suite} has {len(frame)} rows, expected {expected_count}")
    for fold in folds:
        rows = frame if is_test else frame.loc[frame.fold == fold.name]
        dates = pd.date_range(fold.cutoff_date + pd.Timedelta(days=1), fold.horizon_end)
        _validated_predictions(rows, dates)
        if not is_test:
            np.testing.assert_array_equal(rows.cutoff_date, np.repeat(str(fold.cutoff_date.date()), len(rows)))
            np.testing.assert_array_equal(rows[["true_purchase", "true_redeem"]],
                                          panel.loc[rows.report_date, list(data.TARGETS)])
    return frame


def _evaluate(name, model, panel):
    observed = list(data.OBSERVED_COLUMNS)
    indexed = panel.set_index("report_date")
    ledgers, checks, diagnostics = {}, [], {}

    def checked(train, future, cutoff):
        clean = model(train, future, cutoff)
        _validated_predictions(clean, future.report_date)
        after = panel.report_date > cutoff
        poisoned = panel.copy()
        rng = np.random.default_rng(cutoff.toordinal())
        poisoned.loc[after, observed] = rng.integers(1, 10**12, size=(after.sum(), len(observed)))
        end = future.report_date.iloc[-1]
        exposed_future = poisoned.loc[after & (poisoned.report_date <= end)]
        replay = model(poisoned, exposed_future, cutoff)
        pd.testing.assert_frame_equal(clean, replay, check_exact=True)
        if clean.attrs != replay.attrs:
            raise AssertionError("Post-cutoff observations changed fitted parameters")
        checks.append(dict(cutoff=str(cutoff.date()), end=str(end.date()), horizon=len(clean),
                           poisoned_days=int(after.sum()), poisoned_columns=len(observed),
                           max_abs_delta_fen=float(np.abs(clean[PREDICTIONS] - replay[PREDICTIONS]).max().max())))
        diagnostics[f"{cutoff.date()}_{end.date()}"] = clean.attrs["diagnostics"]
        if model is w25_b_comp_segqend_simshare:
            _audit_ledger(clean, train)
            ledgers[cutoff, end] = clean
        return clean

    summary = evaluate_and_save_model(
        name, family="wave25_unified", fit_predict_fn=checked, panel=panel, run_cv10=True,
        extra_meta={"amount_unit": "fen", "validation": "Fixed specification, full post-cutoff replay."})
    dest = DEST / name
    rows, share_mape = {}, {}
    for suite, folds in SCHEMES.items():
        is_test = suite == "201409"
        saved = _readback(dest, suite, folds, indexed)
        rows[suite] = len(saved)
        if ledgers:
            ledger = _ledger_rows(folds, ledgers, None if is_test else indexed)
            keys = ["report_date", *PREDICTIONS] if is_test else ["fold", "report_date", *PREDICTIONS]
            pd.testing.assert_frame_equal(saved[keys], ledger[keys], check_dtype=False, check_exact=True)
            ledger.to_csv(dest / f"components_{suite}.csv", index=False, date_format="%Y-%m-%d")
            if not is_test:
                scores = _diagnostics(ledger)
                scores.to_csv(dest / f"component_scores_{suite}.csv", index=False)
                share_mape[suite] = float(scores.loc[
                    (scores.fold == "pooled") & (scores.series == "share_amt"), "mape"].item())
    receipts = pd.DataFrame(checks)
    expected = [(fold.name, str(fold.cutoff_date.date()), str(fold.horizon_end.date()))
                for folds in SCHEMES.values() for fold in folds]
    if list(zip(receipts.cutoff, receipts.end)) != [row[1:] for row in expected]:
        raise AssertionError("Replay receipts do not match the scored folds and September")
    receipts.insert(0, "fold", [row[0] for row in expected])
    receipts.to_csv(dest / "causality_checks.csv", index=False)
    _write_json(dest / "cutoff_diagnostics.json", diagnostics)
    verification = dict(rows=rows, positive_finite_readback=True, replay_count=len(receipts),
                        max_abs_delta_fen=float(receipts.max_abs_delta_fen.max()), observed_columns=observed)
    if share_mape:
        verification.update(max_ledger_error_fen=0, share_mape=share_mape,
                            share_cv5_below_2_5_pct=share_mape["cv5"] < .025)
    _write_json(dest / "verification.json", verification)
    print(f"{name}  CV5 {summary['cv5_mean']['total_score_lin']:.2f}  "
          f"CV10 {summary['cv10_mean']['total_score_lin']:.2f}  "
          f"{len(receipts)} exact replays" + (f"  share CV5 MAPE {share_mape['cv5']:.3%}" if share_mape else ""),
          flush=True)
    return summary, verification


def _compare(summaries):
    rows = []
    for s in summaries:
        name = s["model_id"]
        for scheme in ("cv5", "cv10"):
            def record(section, group, metrics, n):
                rows.append(dict(model_id=name, suite=scheme, section=section, group=group,
                                 n=n, **metrics))
            folds = SCHEMES[scheme]
            record("mean", "fold mean", s[scheme + "_mean"],
                   sum((f.horizon_end - f.cutoff_date).days for f in folds))
            for f in folds:
                record("fold", f.name, s[scheme + "_folds"][f.name], (f.horizon_end - f.cutoff_date).days)
            for key, val in s[scheme + "_by_slice"].items():
                record("slice", key, val, val["n_days"])
    table = pd.DataFrame(rows)
    dest = DEST / next(iter(MODELS))
    table.to_csv(dest / "comparison.csv", index=False)
    report = StringIO()
    print("30-day linear proxy scores. Fold means weight each origin equally. CV10 rows are origin/date pairs.",
          "Month edges overlap the other calendar slices.", sep="\n", file=report)
    labels = {s["model_id"]: "_".join(s["model_id"].split("_")[:2]).upper() for s in summaries}
    for section in ("mean", "fold", "slice"):
        for title, metric in (("Total", "total_score_lin"), ("Purchase", "p_score_lin"),
                              ("Redeem", "r_score_lin")):
            frame = table.loc[table.section == section]
            wide = frame.pivot(index=["suite", "group", "n"], columns="model_id", values=metric)
            wide = wide.reindex(columns=list(labels)).rename(columns=labels)
            # Show the non-overlapping monthly suite before the rolling suite.
            wide = wide.reindex(["cv5", "cv10"], level="suite")
            print(f"\n{section.capitalize()} | {title}\n{wide.to_string(float_format=lambda x: f'{x:.2f}')}",
                  file=report)
    for name, label in labels.items():
        print(f"{label}  {name}", file=report)
    (dest / "comparison.txt").write_text(report.getvalue(), encoding="utf-8")
    print(report.getvalue(), end="", flush=True)


def _check_targets(summaries, share_mape):
    c = summaries["w25_c_sarimax_segqend_500k"]
    e = summaries["w25_e_gam_segqend_500k"]
    e1 = summaries["w2_e1_spline_gam_qend_whale"]
    tests = [
        ("B CV5 pooled share MAPE (%)", 100 * share_mape, "<", 2.5),
        ("C CV5 statutory holiday", c["cv5_by_slice"]["statutory_holiday"]["total_score_lin"], ">", 190.),
        ("C CV5 pre-holiday", c["cv5_by_slice"]["pre_holiday_workday"]["total_score_lin"], ">", 190.),
        ("E CV5 makeup workday", e["cv5_by_slice"]["makeup_workday"]["total_score_lin"], ">", 120.),
        ("E CV5 Redeem vs E1", e["cv5_mean"]["r_score_lin"], ">=", e1["cv5_mean"]["r_score_lin"]),
    ]
    table = pd.DataFrame(tests, columns=["check", "measured", "operator", "reference"])
    operations = {"<": np.less, ">": np.greater, ">=": np.greater_equal}
    table["passed"] = [operations[op](actual, ref) for _, actual, op, ref in tests]
    table.to_csv(DEST / next(iter(MODELS)) / "benchmark_checks.csv", index=False)
    print("\n" + table.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    if not table.passed.all():
        raise AssertionError(", ".join(table.loc[~table.passed, "check"]))


def main():
    if data.CACHE.is_file():
        panel = data.load_daily_panel()
    else:
        panel = data._build_daily_panel()
        data._check_panel(panel)
    refs = [json.loads((DEST / name / "summary.json").read_text(encoding="utf-8")) for name in REFERENCES]
    summaries, receipts = [], {}
    with threadpool_limits(limits=1):
        for name, model in MODELS.items():
            summary, receipts[name] = _evaluate(name, model, panel)
            summaries.append(summary)
    _compare(summaries + refs)
    share_mape = receipts[w25_b_comp_segqend_simshare.__name__]["share_mape"]["cv5"]
    _check_targets({s["model_id"]: s for s in summaries + refs}, share_mape)


if __name__ == "__main__":
    main()
