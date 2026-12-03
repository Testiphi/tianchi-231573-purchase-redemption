"""Evaluate W12 models, challenge the August cutoff, and compare frozen OOF runs."""

from functools import partial
import hashlib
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

from src.cv import CV5_FOLDS, PREDICTIONS, TEST_SPLIT, evaluate_and_save_model
from src.data import (CACHE, OBSERVED_COLUMNS, ROOT, _build_daily_panel, _check_panel,
                      load_daily_panel, make_causal_split)
from src.metrics import evaluate_by_slice
from src.models.family_f_user_cohort import MicroLedger
from src.models.wave2_super_ts_micro import MODELS, SIDES
from src.run_family_f import _read_ledger


DEST = ROOT / "experiments"
REFERENCE = ("c2_sarimax_log_exog", "c1_ucm_kalman_cal", "e3_spline_quantile_gam",
             "f2_balance_tier_bottomup", "f4_city_cohort_bottomup", "a1_eb_periodic_robust")
AUGUST = next(f for f in CV5_FOLDS if f.name == "m201408")


def _bind(name, ledger):
    return partial(MODELS[name], ledger=ledger) if name.startswith("w2_f") else MODELS[name]


def _hash(frame):
    return hashlib.sha256(np.ascontiguousarray(frame[PREDICTIONS], dtype="<f8").tobytes()).hexdigest()


def _cutoff_checks(panel, ledger, profiles):
    train, future = make_causal_split(panel, AUGUST.cutoff_date, AUGUST.horizon_end)
    damaged = panel.copy()
    after = damaged.report_date > AUGUST.cutoff_date
    # Poison even the unknown September cells, leaving the calendar intact.
    observations = list(OBSERVED_COLUMNS)
    damaged.loc[after, observations] = 3*damaged.loc[after, observations].fillna(0) + 179
    exposed_future = damaged.loc[damaged.report_date.isin(future.report_date)].copy()

    rows = ledger.rows.copy()
    suffix = rows.report_date > int(AUGUST.cutoff_date.strftime("%Y%m%d"))
    if not (suffix.any() and (~suffix).any() and after.any()):
        raise AssertionError("Mutation needs real observations on both sides of the cutoff")
    fields = [c for c in rows if c not in ("report_date", "user_id")]
    # Invalid IDs expose accidental profile joins against future users.
    rows.loc[suffix, "user_id"] = -rows.loc[suffix, "user_id"] - 1
    rows.loc[suffix, fields] = rows.loc[suffix, fields] // 2 + 76543
    altered_ledger = MicroLedger(rows, profiles)
    checks = {}
    for name in MODELS:
        expected = _bind(name, ledger)(train, future, AUGUST.cutoff_date)
        replay = _bind(name, altered_ledger)(damaged, exposed_future, AUGUST.cutoff_date)
        pd.testing.assert_frame_equal(expected, replay, check_exact=True)
        digest = _hash(expected)
        if digest != _hash(replay):
            raise AssertionError(f"{name}: August forecast bytes differ")
        checks[name] = dict(fold=AUGUST.name, cutoff=str(AUGUST.cutoff_date.date()),
                            forecast_days=len(expected), exact=True, sha256=digest,
                            poisoned_panel_days=int(after.sum()), observed_columns=observations,
                            mutated_raw_rows=int(suffix.sum()) if name.startswith("w2_f") else 0,
                            mutated_raw_fields=["user_id", *fields] if name.startswith("w2_f") else [])
    print(f"Cutoff replay passed for all five models: {after.sum()} panel dates, "
          f"{len(observations)} observed fields, {suffix.sum():,} raw user rows.", flush=True)
    return checks


def _check_components(result, train, name):
    if not np.isfinite(result.drop(columns="report_date").to_numpy()).all():
        raise ValueError(f"{name}: nonfinite component")
    if not name.startswith("w2_f"):
        return
    count = 4 if name.startswith("w2_f1") else 7
    for target, side in zip(PREDICTIONS, SIDES):
        groups = [c for c in result if c.endswith("_"+side) and c != target]
        amounts = result[groups].to_numpy()
        if (len(groups) != count or (amounts <= 0).any()
                or not np.allclose(amounts.sum(axis=1), result[target], rtol=1e-13, atol=1e-6)):
            raise AssertionError(f"{name}: {side} cohort sums do not reconcile")
    if name.startswith("w2_f1"):
        opening = result.filter(regex=r"^tier[0-3]_opening$").sum(axis=1).to_numpy()
        closing = opening + result.pred_purchase.to_numpy() - result.pred_redeem.to_numpy()
        if opening[0] != train.tBalance.iloc[-1] or not np.allclose(
                opening[1:], closing[:-1], rtol=1e-13, atol=1e-5):
            raise AssertionError("Tier roll-forward does not conserve aggregate AUM")


def _evaluate(name, panel, ledger, check):
    forecast = _bind(name, ledger)
    september = None

    def predict(train, future, cutoff):
        nonlocal september
        result = forecast(train, future, cutoff)
        _check_components(result, train, name)
        if cutoff == AUGUST.cutoff_date and _hash(result) != check["sha256"]:
            raise AssertionError("Scored forecast differs from leakage replay")
        if cutoff == TEST_SPLIT.cutoff_date and name.startswith("w2_f"):
            september = result
        return result

    start = perf_counter()
    summary = evaluate_and_save_model(name, family="wave2_super_ts_micro", fit_predict_fn=predict,
                                      panel=panel, run_cv10=True, extra_meta={"cutoff_check": check})
    if september is not None:
        september.to_csv(DEST / name / "test_components.csv", index=False)
    elapsed = perf_counter() - start
    print(f"{name:30s} CV5 {summary['cv5_mean']['total_score_lin']:7.2f} "
          f"CV10 {summary['cv10_mean']['total_score_lin']:7.2f} "
          f"Aug {summary['cv5_folds'][AUGUST.name]['total_score_lin']:7.2f} "
          f"({elapsed:.2f}s)", flush=True)
    return summary, elapsed


def _comparison(summaries):
    records = []
    for summary in summaries:
        name = summary["model_id"]
        frames = {scheme: pd.read_csv(DEST/name/f"oof_{scheme}.csv")
                  for scheme in ("cv5", "cv10")}
        august = frames["cv5"].loc[frames["cv5"].fold == AUGUST.name]

        def record(scheme, section, key, stats, rows):
            records.append(dict(model_id=name, scheme=scheme, section=section, group=key,
                                origin_days=len(rows), unique_days=rows.report_date.nunique(), **stats))

        for scheme, frame in frames.items():
            for suffix in (("mean", "recent_weighted", "pooled") if scheme == "cv5" else ("mean", "pooled")):
                record(scheme, "aggregate", suffix, summary[f"{scheme}_{suffix}"], frame)
            for fold, stats in summary[scheme+"_folds"].items():
                record(scheme, "fold", fold, stats, frame.loc[frame.fold == fold])
        record("aug", "aggregate", AUGUST.name, summary["cv5_folds"][AUGUST.name], august)
        for scheme, frame in {**frames, "aug": august}.items():
            scores = evaluate_by_slice(frame) if scheme == "aug" else summary[scheme+"_by_slice"]
            for label, stats in scores.items():
                use = (frame.is_month_start | frame.is_month_end
                       if label == "month_start_end" else frame.eval_slice == label)
                record(scheme, "slice", label, stats, frame.loc[use])
    table = pd.DataFrame(records)
    destination = DEST / next(iter(MODELS)) / "w12_comparison.csv"
    table.to_csv(destination, index=False)
    aliases = {name: name.split("_")[0].upper() if name in REFERENCE else name[:5].upper()
               for name in table.model_id.unique()}
    table["model"] = table.model_id.map(aliases)
    for section in ("aggregate", "fold", "slice"):
        print(f"\n{section.upper()} | 30-day linear proxy points")
        rows = table[table.section == section]
        pivot = rows.pivot(index=["scheme", "group", "origin_days", "unique_days"],
                           columns="model", values="total_score_lin")
        print(pivot[list(aliases.values())].to_string(float_format=lambda v: f"{v:.2f}"))
    print(f"\nFull proxy metrics (both sides, all folds and slices): {destination}", flush=True)


def main():
    start = perf_counter()
    baseline = [json.loads((DEST/name/"summary.json").read_text(encoding="utf-8")) for name in REFERENCE]
    if CACHE.is_file():
        panel = load_daily_panel()
    else:
        panel = _build_daily_panel()  # Do not create a shared cache from an isolated run.
        _check_panel(panel)
    ledger, profiles = _read_ledger()
    summaries, times = [], {}
    with threadpool_limits(limits=1):
        checks = _cutoff_checks(panel, ledger, profiles)
        for name in MODELS:
            summary, times[name] = _evaluate(name, panel, ledger, checks[name])
            summaries.append(summary)
    _comparison(summaries + baseline)
    elapsed = perf_counter() - start
    receipt = dict(seconds=elapsed, model_evaluation_seconds=times, cutoff_checks=checks,
                   positive_finite_all_folds=True, bottom_up_sums_checked=True,
                   tier_stock_conservation_checked=True)
    (DEST/next(iter(MODELS))/"w12_verification.json").write_text(
        json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Full suite including both fresh replays and baseline comparison: {elapsed:.2f}s")


if __name__ == "__main__":
    main()
