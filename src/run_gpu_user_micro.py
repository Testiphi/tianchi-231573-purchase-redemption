"""Run W16 in isolation with .venv/Scripts/python.exe -B src/run_gpu_user_micro.py."""

from itertools import combinations
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

STARTED = perf_counter()
sys.dont_write_bytecode = True
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import catboost
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import xgboost

from src.cv import CV5_FOLDS, CV10_FOLDS, TEST_SPLIT, PREDICTIONS, evaluate_and_save_model
from src.data import MACRO_FILES, ROOT
from src.models.gpu_user_micro import (CAL, CAP, MODELS, RAW_AMOUNTS, SIDES, FitAudit, UserLedger,
                                       day_index, digest_arrays)


DATA = ROOT / "Purchase Redemption Data"
DEST = ROOT / "experiments"
BENCH = ["w25_f2_tier_segqend_whale", "w2_a1_whale_eb_periodic"]
REPORT = DEST / "gpu_u4_verification"
AUG = CV5_FOLDS[-1]
FIELDS = list(dict.fromkeys([*RAW_AMOUNTS, "total_purchase_amt", "share_amt", "purchase_bal_amt", "tftobal_amt"]))


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def load_inputs():
    rows = pd.read_csv(DATA / "user_balance_table.csv", usecols=["user_id", "report_date", *FIELDS],
                       dtype="int32", engine="pyarrow")
    rows = rows.sort_values("report_date", kind="stable", ignore_index=True)
    profiles = pd.read_csv(DATA / "user_profile_table.csv", usecols=["user_id", "city", "sex"],
                           dtype="int32", engine="pyarrow")
    calendar = CAL.loc[CAL.report_date <= TEST_SPLIT.horizon_end].copy()
    for file, columns in MACRO_FILES.items():
        data = pd.read_csv(DATA / file, usecols=["mfd_date", *columns]).set_index("mfd_date")
        calendar[columns] = data.reindex(calendar.date_int).ffill().to_numpy()
    return rows, profiles, calendar


def aggregate(rows, calendar):
    daily = rows.groupby("report_date", sort=False)[FIELDS].sum()
    for key, limit, col in zip(SIDES, CAP, ("purchase_cap_200k", "redeem_cap_500k")):
        daily[col] = rows[key].clip(upper=limit).groupby(rows.report_date, sort=False).sum()
    daily["purchase_cap_200k"] += daily.share_amt
    return calendar.join(daily, on="date_int")


def evaluate(name, ledger, panel):
    start = perf_counter()
    audit = FitAudit()
    paths, details = {}, {}
    ends = {}
    for f in (*CV5_FOLDS, *CV10_FOLDS, TEST_SPLIT):
        ends[f.cutoff_date] = max(ends.get(f.cutoff_date, f.horizon_end), f.horizon_end)

    def callback(train, future, cutoff):
        if cutoff not in paths:
            then = perf_counter()
            first_fit = len(audit.devices)
            horizon = CAL.iloc[day_index(cutoff) + 1:day_index(ends[cutoff]) + 1]
            result = MODELS[name](train, horizon, cutoff, ledger=ledger, audit=audit)
            paths[cutoff] = result
            for fit in audit.devices[first_fit:]:
                fit["cutoff"] = str(cutoff.date())
            details[str(cutoff.date())] = result.attrs["micro"]
            print(f"  {cutoff.date()}  {perf_counter()-then:.2f}s", flush=True)
        return paths[cutoff].iloc[:len(future)]

    print(name, flush=True)
    summary = evaluate_and_save_model(name, family="gpu_user_micro", fit_predict_fn=callback, panel=panel,
                                      run_cv10=True, extra_meta=dict(cap_fen=CAP, horizon_days=30))
    out = DEST / name
    paths[TEST_SPLIT.cutoff_date].to_csv(out / "test_components.csv", index=False)
    write_json(out / "fold_diagnostics.json", details)
    elapsed = perf_counter() - start
    print(f"  CV5 {summary['cv5_mean']['total_score_lin']:.2f}, "
          f"CV10 {summary['cv10_mean']['total_score_lin']:.2f}, "
          f"August {summary['cv5_folds'][AUG.name]['total_score_lin']:.2f}, {elapsed:.2f}s", flush=True)
    return summary, paths[AUG.cutoff_date], audit, elapsed


def perturbation(rows, profiles, calendar, references):
    cutoff = AUG.cutoff_date
    dirty = rows.copy()
    mask = dirty.report_date > int(cutoff.strftime("%Y%m%d"))
    count = int(mask.sum())
    assert count == 382_923
    dirty.loc[mask, FIELDS] = dirty.loc[mask, FIELDS] // 2 + 76543
    dirty.loc[mask, "user_id"] = -dirty.loc[mask, "user_id"] - 1
    panel = aggregate(dirty, calendar)
    after = panel.report_date > cutoff
    for columns in MACRO_FILES.values():
        panel.loc[after, columns] = 999.
    # Deliberately expose the dirty full daily frame on both model inputs.
    future = panel.loc[panel.report_date.between(cutoff + pd.Timedelta(days=1), AUG.horizon_end)]
    checks = {}
    for name, (expected, reference) in references.items():
        ledger = UserLedger(dirty, profiles)
        replay = FitAudit()
        actual = MODELS[name](panel, future, cutoff, ledger=ledger, audit=replay)
        if replay.training_inputs != reference.training_inputs:
            raise AssertionError("Perturbation changed training design, labels, weights or parameters")
        pd.testing.assert_frame_equal(actual, expected, check_exact=True)
        if actual.attrs != expected.attrs:
            raise AssertionError("Perturbation changed calibration, totals or diagnostic inputs")
        diff = (actual[PREDICTIONS] - expected[PREDICTIONS]).abs().max()
        checks[name] = dict(mutated_raw_rows=count, mutated_fields=["user_id", *FIELDS], days=len(actual),
                            cutoff=str(cutoff.date()), max_purchase_diff_fen=float(diff.iloc[0]),
                            max_redeem_diff_fen=float(diff.iloc[1]), complete_component_path_equal=True,
                            independent_gpu_refit=True, replay_gpu_fits=replay.devices,
                            training_design_label_weight_sha256={k: v["sha256"] for k, v in replay.training_inputs.items()},
                            predictions_sha256=digest_arrays(actual[PREDICTIONS].to_numpy()))
        print(f"  {name} | {count:,} mutated rows | P {diff.iloc[0]:.2f} R {diff.iloc[1]:.2f} fen", flush=True)
    return checks


def compare(summaries):
    scores = []
    for s in summaries:
        scores.append(dict(model=s["model_id"], CV5=s["cv5_mean"]["total_score_lin"],
                           CV10=s["cv10_mean"]["total_score_lin"], August=s["cv5_folds"][AUG.name]["total_score_lin"]))
    scores = pd.DataFrame(scores)
    scores.to_csv(REPORT / "scores.csv", index=False)
    print("\nFold mean linear proxy scores\n" + scores.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    records = []
    for split in ("cv5", "cv10", "august"):
        data = {}
        for name in scores.model:
            oof = pd.read_csv(DEST / name / ("oof_cv10.csv" if split == "cv10" else "oof_cv5.csv"))
            if split == "august":
                oof = oof.loc[oof.fold.eq(AUG.name)]
            data[name] = oof.set_index(["fold", "cutoff_date", "report_date"]).sort_index()
            if not data[name].index.is_unique:
                raise AssertionError(f"Duplicate OOF keys for {name}")
        for left, right in combinations(data, 2):
            a, b = data[left], data[right]
            pd.testing.assert_index_equal(a.index, b.index)
            record = dict(period=split, model=left, other=right, forecast_days=len(a))
            for side in ("purchase", "redeem"):
                truth = a["true_" + side]
                np.testing.assert_array_equal(truth, b["true_" + side])
                p = "pred_" + side
                record[side] = np.log(a[p] / truth).corr(np.log(b[p] / truth))
            records.append(record)
    correlations = pd.DataFrame(records)
    correlations.to_csv(REPORT / "log_residual_correlations.csv", index=False)
    print("\nPearson correlation of aligned log(predicted / actual), purchase and redeem")
    print(correlations.pivot(index=["model", "other"], columns="period", values=["purchase", "redeem"])
          .to_string(float_format=lambda x: f"{x:.3f}"), flush=True)


def main():
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                                   "--format=csv,noheader"], text=True).strip()
    rows, profiles, calendar = load_inputs()
    panel = aggregate(rows, calendar)
    ledger = UserLedger(rows, profiles)
    read_time = perf_counter() - STARTED
    print(f"{gpu} | {len(rows):,} ledger rows | {len(profiles):,} profiles | ready in {read_time:.2f}s", flush=True)
    summaries, refs, timings, devices = [], {}, {}, {}
    with threadpool_limits(limits=1):
        for name in MODELS:
            summary, expected, audit, timings[name] = evaluate(name, ledger, panel)
            summaries.append(summary)
            refs[name] = expected, audit
            devices[name] = audit.devices
        checks = perturbation(rows, profiles, calendar, refs)
    REPORT.mkdir(exist_ok=True)
    compare(summaries + [json.loads((DEST / n / "summary.json").read_text(encoding="utf-8")) for n in BENCH])
    seconds = perf_counter() - STARTED
    receipt = dict(gpu=gpu, python=sys.executable, xgboost=xgboost.__version__, catboost=catboost.__version__,
                   total_seconds=seconds, under_240_seconds=seconds < 240, data_ready_seconds=read_time,
                   evaluation_seconds=timings, gpu_fits=devices, perturbation=checks,
                   paired_test="Fresh raw prefixes, features, targets, GPU fits, calibration and predictions. "
                               "Equal training hashes and exact equality of every output column are required.",
                   fold_counts=dict(cv5=5, cv10=10, september=1))
    write_json(REPORT / "verification.json", receipt)
    print(f"Full suite including perturbation and comparisons: {seconds:.2f}s", flush=True)


if __name__ == "__main__":
    main()
