"""Evaluate W9, audit complete ledgers, and compare against the saved Wave 1 OOF."""

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

if __package__ in ("", None):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.cv import CV5_FOLDS, CV10_FOLDS, TEST_SPLIT, evaluate_and_save_model
from src.data import CACHE, OBSERVED_COLUMNS, ROOT, TARGETS, load_daily_panel
from src.metrics import evaluate_by_slice, evaluate_predictions
from src.models.wave2_super_components import COMPONENTS, MODELS, OUTPUT, forecast_components


EXPERIMENTS = ROOT / "experiments"
REFERENCE_DIRS = ("a1_eb_periodic_robust", "b2_comp_l1_simshare", "b1_comp_huber_simshare")
DIAGNOSTICS = [*COMPONENTS, "share_amt", "mfd_daily_yield", "yBalance", "tBalance"]
SCHEMES = {"cv5": CV5_FOLDS, "cv10": CV10_FOLDS, "201409": (TEST_SPLIT,)}


def _json(data, path):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def _audit_ledger(frame, train):
    """Check independently of the simulator down to the last fen, including h=1,2."""
    for col in [*COMPONENTS, "share_amt", "yBalance", "tBalance", "pred_purchase", "pred_redeem"]:
        if frame[col].dtype.kind not in "iu" or not (frame[col] > 0).all():
            raise AssertionError(f"{col} must have positive integer fen values")
    np.testing.assert_array_equal(frame.pred_purchase,
                                  frame[["purchase_bal_amt", "purchase_bank_amt", "share_amt"]].sum(axis=1))
    np.testing.assert_array_equal(frame.pred_redeem,
                                  frame[["consume_amt", "tftobal_amt", "tftocard_amt"]].sum(axis=1))
    np.testing.assert_array_equal(frame.tBalance, frame.yBalance + frame.pred_purchase - frame.pred_redeem)
    np.testing.assert_array_equal(frame.yBalance, np.r_[int(train.tBalance.iloc[-1]), frame.tBalance[:-1]])
    lags = np.r_[train.yBalance.tail(2).to_numpy(dtype="int64"), frame.yBalance][:len(frame)]
    np.testing.assert_array_equal(frame.share_lag2_opening, lags)
    np.testing.assert_array_equal(frame.share_amt,
                                  np.rint(lags * frame.mfd_daily_yield * frame.share_weekday_factor / 10_000))


def _perturbation_check(panel, key, ledger, model_id):
    cutoff, end = key
    # Deliberately bypass make_causal_split: leave poisoned columns in BOTH arguments.
    # Dates and official calendar flags are known in advance and stay valid.
    poisoned = panel.copy()
    after = poisoned.report_date > cutoff
    rng = np.random.default_rng(cutoff.toordinal())
    for name in OBSERVED_COLUMNS:
        poisoned.loc[after, name] = rng.integers(1, 10**12, size=int(after.sum()))
    future = poisoned.loc[after & (poisoned.report_date <= end)]
    replay = forecast_components(poisoned, future, cutoff, model_id)
    pd.testing.assert_frame_equal(ledger, replay, check_exact=True)
    if replay.attrs != ledger.attrs:
        raise AssertionError("Calibration changed after cutoff perturbation")


def _ledger_rows(folds, ledgers, observed=None):
    parts = []
    for fold in folds:
        frame = ledgers[fold.cutoff_date, fold.horizon_end].copy()
        frame.insert(0, "fold", fold.name)
        frame.insert(1, "cutoff_date", fold.cutoff_date)
        frame.insert(3, "horizon", np.arange(1, len(frame) + 1))
        if observed is not None:
            actual = observed.loc[frame.report_date]
            frame[["true_" + col for col in DIAGNOSTICS]] = actual[DIAGNOSTICS].to_numpy()
            frame[["true_purchase", "true_redeem"]] = actual[list(TARGETS)].to_numpy()
        parts.append(frame)
    return pd.concat(parts, ignore_index=True)


def _diagnostics(ledger):
    rows = []
    for fold, group in [*ledger.groupby("fold", sort=False), ("pooled", ledger)]:
        for name in [*DIAGNOSTICS, "purchase", "redeem"]:
            forecast = "pred_" + name if name in ("purchase", "redeem") else name
            pred, true = group[forecast], group["true_" + name]
            error = pred / true - 1
            rows.append(dict(fold=fold, series=name, n=len(group), mape=error.abs().mean(),
                             daily_relative_bias=error.mean(), volume_bias=pred.sum() / true.sum() - 1))
    return pd.DataFrame(rows)


def _run(panel, model_id):
    observed = panel.set_index("report_date")
    ledgers = {}

    def predict(train, future, cutoff):
        key = cutoff, future.report_date.max()
        if key not in ledgers:
            frame = forecast_components(train, future, cutoff, model_id)
            _audit_ledger(frame, train)
            ledgers[key] = frame
        return ledgers[key][OUTPUT].copy()

    summary = evaluate_and_save_model(model_id, family="wave2_super_components", fit_predict_fn=predict,
                                      panel=panel, run_cv10=True,
                                      extra_meta={"active_components": list(COMPONENTS),
                                                  "simulated_component": "share_amt", "amount_unit": "fen"})
    dest = EXPERIMENTS / model_id
    audit = []
    for key, frame in sorted(ledgers.items()):
        _perturbation_check(panel, key, frame, model_id)
        audit.append(dict(cutoff=str(key[0].date()), end=str(key[1].date()), days=len(frame),
                          max_accounting_error_fen=0, max_perturbation_difference_fen=0,
                          quarter_end_workday_log_premium=frame.attrs["workday_quarter_end_log_premium"]))
    scores = {}
    for scheme, folds in SCHEMES.items():
        test = scheme == "201409"
        ledger = _ledger_rows(folds, ledgers, None if test else observed)
        saved = pd.read_csv(dest / ("test_201409.csv" if test else f"oof_{scheme}.csv"),
                            parse_dates=["report_date"])
        keys = OUTPUT if test else ["fold", *OUTPUT]
        pd.testing.assert_frame_equal(saved[keys], ledger[keys], check_dtype=False, check_exact=True)
        ledger.to_csv(dest / f"components_{scheme}.csv", index=False, date_format="%Y-%m-%d")
        if not test:
            detail = _diagnostics(ledger)
            detail.to_csv(dest / f"component_scores_{scheme}.csv", index=False)
            scores[scheme] = detail.loc[detail.fold == "pooled"].set_index("series").drop(
                columns="fold").to_dict(orient="index")
    summary["component_pooled"] = scores
    summary["september_quarter_end"] = ledgers[
        TEST_SPLIT.cutoff_date, TEST_SPLIT.horizon_end].attrs["workday_quarter_end_log_premium"]
    summary["checks"] = dict(unique_forecasts=len(audit), full_ledger_perturbation_equal=True,
                             accounting_and_ledger_max_error_fen=0,
                             share_cv5_mape_below_0_028=scores["cv5"]["share_amt"]["mape"] < 0.028)
    _json(audit, dest / "origin_checks.json")
    _json(summary, dest / "summary.json")
    print(f"{model_id}  CV5 {summary['cv5_mean']['total_score_lin']:.2f}  "
          f"CV10 {summary['cv10_mean']['total_score_lin']:.2f}  "
          f"share CV5 {scores['cv5']['share_amt']['mape']:.3%}  "
          f"exact accounting and perturbation checks passed for {len(audit)} forecasts.", flush=True)
    return summary


def _comparison(summaries):
    dest = EXPERIMENTS / "w2_b5_comp_report"
    dest.mkdir(exist_ok=True)
    rows, slices = [], []
    for directory, summary in summaries.items():
        model_id = summary["model_id"]
        oof5 = pd.read_csv(EXPERIMENTS / directory / "oof_cv5.csv")
        oof10 = pd.read_csv(EXPERIMENTS / directory / "oof_cv10.csv")
        august = oof5.loc[oof5.fold == "m201408"]
        for scheme, result, by_slice, frame in (
            ("CV5", summary["cv5_mean"], summary["cv5_by_slice"], oof5),
            ("CV10", summary["cv10_mean"], summary["cv10_by_slice"], oof10),
            ("August", evaluate_predictions(august), evaluate_by_slice(august), august),
        ):
            volumes = frame[["pred_purchase", "pred_redeem"]].sum().to_numpy() / frame[
                ["true_purchase", "true_redeem"]].sum().to_numpy() - 1
            rows.append(dict(model=model_id, scheme=scheme, n=len(frame),
                             purchase_volume_bias=volumes[0], redeem_volume_bias=volumes[1], **result))
            slices.extend(dict(model=model_id, scheme=scheme, calendar_slice=name, **stats)
                          for name, stats in by_slice.items())
    scores, calendars = pd.DataFrame(rows), pd.DataFrame(slices)
    scores.to_csv(dest / "comparison.csv", index=False)
    calendars.to_csv(dest / "calendar_slices.csv", index=False)
    print("\nFold-mean scores (August is one fold); volume bias pools the forecast rows.")
    print(scores[["model", "scheme", "n", "p_score_lin", "r_score_lin", "total_score_lin",
                  "total_score_composite", "w_mape", "purchase_volume_bias", "redeem_volume_bias"]]
          .round(4).to_string(index=False))
    for scheme in ("CV5", "CV10", "August"):
        table = calendars.loc[calendars.scheme == scheme].pivot(
            index=["calendar_slice", "n_days"], columns="model", values="total_score_lin")
        print(f"\n{scheme} calendar slices, total linear score\n{table.round(2).to_string()}")
    _report(dest, summaries, scores, calendars)


def _report(dest, summaries, scores, calendars):
    def table(headers, records):
        return ["| " + " | ".join(map(str, row)) + " |" for row in
                [headers, ["---"] * len(headers), *records]]

    pivot = scores.pivot(index="model", columns="scheme", values="total_score_lin")
    lines = ["# Wave 2 component forecasts", "",
             "CV5 averages five calendar-month linear scores. CV10 averages ten overlapping "
             "30-day forecasts. August is the August CV5 fold. These historical windows informed "
             "model development. September has forecasts only.", "",
             *table(["Model", "CV5", "CV10", "August"], [
                 [m, *(f"{pivot.loc[m, k]:.2f}" for k in ("CV5", "CV10", "August"))]
                 for m in pivot.sort_values("CV5", ascending=False).index]), "",
             "## Ledger checks", "",
             "Each distinct cutoff and horizon was refitted with all post-cutoff observations "
             "replaced in both inputs. The full ledgers matched exactly. Component sums, opening "
             "and closing balances, and rounded interest on the two-day-lagged opening balance "
             "matched to the fen on every day, including September.", "",
             *table(["Model", "CV5 share MAPE", "CV10 share MAPE", "Cutoff/horizon checks"], [
                 [m, *(f"{s['component_pooled'][k]['share_amt']['mape']:.3%}" for k in ("cv5", "cv10")),
                  s["checks"]["unique_forecasts"]] for m, s in summaries.items() if m in MODELS]), "",
             "The 2.8% target applies to pooled CV5 share MAPE across 153 forecasts. "
             "The per-model component score files also give each month's error.", "",
             "## L1 accounting-sum bias", "",
             "Volume bias divides the sum of forecasts by the sum of actuals and subtracts one. "
             "Daily relative bias averages each day's signed percentage error. Each CV10 origin "
             "contributes its own forecast for an overlapping date.", ""]
    diag = summaries["w2_b3_comp_l1_qend_simshare"]["component_pooled"]
    lines += table(["Scheme", "Total", "Volume bias", "Mean daily relative bias"],
                   [[k.upper(), target, f"{diag[k][target]['volume_bias']:+.2%}",
                     f"{diag[k][target]['daily_relative_bias']:+.2%}"]
                    for k in ("cv5", "cv10") for target in ("purchase", "redeem")])
    lines += ["", "## September transfer assumptions", "",
              "The structural quarter-end adjustment applies on official workdays in September. "
              "Balance transfers require positive historical contrasts in at least two quarters. "
              "Level and calendar estimates use the August 31 cutoff. The residual trees can "
              "make an additional correction to B4's structural forecast.", "",
              *table(["Model", "Transfer to balance", "Transfer to card", "Historical quarter contrasts"],
                     [[m, f"{np.expm1(p['tftobal']):+.2%}", f"{np.expm1(p['tftocard']):+.2%}",
                       p["quarters"]] for m in MODELS for p in [summaries[m]["september_quarter_end"]]])]
    lines += ["", "## Calendar slices", "",
              "Cells show total linear score. Month start/end overlaps the other slices. "
              "Small counts are shown so the holiday scores can be interpreted.", ""]
    labels = dict(zip(summaries, ("A1", "W1 L1", "W1 Huber", "B1", "B2", "B3", "B4")))
    for scheme in ("CV5", "CV10", "August"):
        data = calendars.loc[calendars.scheme == scheme].pivot(
            index=["calendar_slice", "n_days"], columns="model", values="total_score_lin")
        cols = [summaries[d]["model_id"] for d in summaries]
        lines += [f"### {scheme}", "", *table(["Slice", "Days", *labels.values()], [
            [name, days, *(f"{row[m]:.2f}" for m in cols)] for (name, days), row in data.iterrows()]), ""]
    lines += ["[All aggregate metrics](comparison.csv) · [All slice metrics](calendar_slices.csv)", ""]
    for m in MODELS:
        lines += [f"- {m} · [CV5 ledger](../{m}/components_cv5.csv) · "
                  f"[CV10 ledger](../{m}/components_cv10.csv) · [September ledger](../{m}/components_201409.csv) "
                  f"· [Origin checks and transfer premiums](../{m}/origin_checks.json)"]
    (dest / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    if not CACHE.is_file():
        raise FileNotFoundError(f"W9 needs the existing shared daily panel at {CACHE}")
    panel = load_daily_panel()
    summaries = {d: json.loads((EXPERIMENTS / d / "summary.json").read_text(encoding="utf-8"))
                 for d in REFERENCE_DIRS}
    with threadpool_limits(limits=1):
        for model_id in MODELS:
            summaries[model_id] = _run(panel, model_id)
    _comparison(summaries)
    misses = [m for m in MODELS if not summaries[m]["checks"]["share_cv5_mape_below_0_028"]]
    if misses:
        raise AssertionError(f"CV5 share MAPE target missed by {misses}")


if __name__ == "__main__":
    main()
