"""Evaluate the four Family F models and verify raw-ledger cutoff invariance."""

import hashlib
from io import BytesIO
from pathlib import Path
import sys
from time import perf_counter
from zipfile import ZipFile

sys.dont_write_bytecode = True
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.cv import CV5_FOLDS, CV10_FOLDS, TEST_SPLIT, PREDICTIONS, evaluate_and_save_model
from src.data import CACHE, ROOT, load_daily_panel, make_causal_split
from src.metrics import evaluate_by_slice, evaluate_predictions
from src.models.family_f_user_cohort import DIRECT, MODELS, P, R, MicroLedger


def _read_ledger():
    directory = ROOT / "Purchase Redemption Data"

    def read(name, columns):
        source = directory / name
        if not source.is_file():
            with ZipFile(directory.with_suffix(".zip")) as archive:
                source = BytesIO(archive.read(f"{directory.name}/{name}"))
        return pd.read_csv(source, usecols=columns, dtype="int32", engine="pyarrow")

    rows = read("user_balance_table.csv", ["user_id", "report_date", "tBalance", "yBalance", DIRECT, P, R])
    profiles = read("user_profile_table.csv", ["user_id", "city"])
    return MicroLedger(rows, profiles), profiles


def _check_cutoff(panel, ledger, profiles):
    """Fit fresh callbacks twice, including the raw prefix selection and city join."""
    fold = next(f for f in CV5_FOLDS if f.name == "m201408")
    train, future = make_causal_split(panel, fold.cutoff_date, fold.horizon_end)
    rows = ledger.rows.copy()
    after = rows.report_date > 20140731
    if not after.any() or after.all():
        raise AssertionError("Mutation needs both historical and held-out raw rows")
    # Change financial data and which profile would be joined on every held-out
    # row. Preserve report dates so the test changes observations after the cutoff.
    fields = ["tBalance", "yBalance", DIRECT, P, R]
    rows.loc[after, fields] = rows.loc[after, fields] * 2 + 12345
    user_ids = profiles.user_id.sort_values().to_numpy()
    shift_id = pd.Series(np.roll(user_ids, 1), index=user_ids)
    rows.loc[after, "user_id"] = rows.loc[after, "user_id"].map(shift_id)
    mutated = MicroLedger(rows, profiles)
    checks = {}
    for model_id in ("f3_recurring_schedule_hybrid", "f4_city_cohort_bottomup"):
        model = MODELS[model_id]
        original = model(train, future, fold.cutoff_date, ledger=ledger)
        replay = model(train, future, fold.cutoff_date, ledger=mutated)
        if not original.report_date.equals(replay.report_date):
            raise AssertionError(f"{model_id}: forecast dates changed")
        def forecast_bytes(frame):
            return np.ascontiguousarray(frame[PREDICTIONS], dtype="<f8").tobytes()

        original_bytes = forecast_bytes(original)
        if original_bytes != forecast_bytes(replay):
            raise AssertionError(f"{model_id}: future ledger mutation changed predictions")
        digest = hashlib.sha256(original_bytes).hexdigest()
        checks[model_id] = dict(fold=fold.name, cutoff="2014-07-31", mutated_rows=int(after.sum()),
                                mutated_columns=["user_id", *fields], forecast_days=len(future),
                                byte_identical=True, predictions_sha256=digest)
        print(f"{model_id} cutoff check passed | {after.sum():,} mutated rows | SHA-256 {digest}")
    return checks


def _diagnostics(model_id, records, summary):
    dest = ROOT / "experiments" / model_id
    summary_rows = {
        "CV5 mean": summary["cv5_mean"], "CV5 recent weighted": summary["cv5_recent_weighted"],
        "CV5 pooled": summary["cv5_pooled"], "CV10 mean": summary["cv10_mean"],
        "CV10 pooled": summary["cv10_pooled"], "August": summary["cv5_folds"]["m201408"],
    }
    scores = pd.DataFrame.from_dict(summary_rows, orient="index")
    print(f"\n{model_id}\n{scores.round(5).to_string()}")
    schemes = (("cv5", CV5_FOLDS), ("cv10", CV10_FOLDS), ("201409", [TEST_SPLIT]))
    slice_frames, controls = [], []
    for name, folds in schemes:
        parts = []
        for fold in folds:
            frame = records[fold.cutoff_date, fold.horizon_end].copy()
            frame.insert(0, "fold", fold.name)
            parts.append(frame)
        components = pd.concat(parts, ignore_index=True)
        components.to_csv(dest / f"components_{name}.csv", index=False, date_format="%Y-%m-%d")
        if name == "201409":
            continue
        fold_scores = pd.DataFrame(summary[name + "_folds"]).T
        print(f"\n{name.upper()} folds\n{fold_scores.round(5).to_string()}")
        by_slice = pd.DataFrame(summary[name + "_by_slice"]).T.rename_axis("slice")
        slice_frames.append(by_slice.assign(scheme=name))
        actual = pd.read_csv(dest / f"oof_{name}.csv", parse_dates=["report_date"])
        august = actual[actual.fold == "m201408"]
        if not august.empty:
            slices = pd.DataFrame(evaluate_by_slice(august)).T.rename_axis("slice")
            slice_frames.append(slices.assign(scheme="august"))
        if model_id == "f3_recurring_schedule_hybrid":
            merged = actual.merge(components[["fold", "report_date", "purchase_no_schedule",
                                              "redeem_no_schedule"]], on=["fold", "report_date"],
                                  validate="one_to_one")
            for fold, group in merged.groupby("fold", sort=False):
                for variant, p, r in [("scheduled", *PREDICTIONS),
                                      ("no_schedule", "purchase_no_schedule", "redeem_no_schedule")]:
                    score = evaluate_predictions(group, p, r)
                    for side, col in [("p", p), ("r", r)]:
                        truth = group["true_purchase" if side == "p" else "true_redeem"]
                        score[side + "_wape"] = (group[col] - truth).abs().sum() / truth.sum()
                    controls.append(dict(scheme=name, fold=fold, variant=variant, **score))
    slices = pd.concat(slice_frames).reset_index().set_index(["scheme", "slice"])
    slices.to_csv(dest / "slice_scores.csv")
    print(f"\nCalendar slices\n{slices.round(5).to_string()}", flush=True)
    if controls:
        ablation = pd.DataFrame(controls)
        ablation.to_csv(dest / "schedule_ablation.csv", index=False)
        cols = ["total_score_lin", "w_mape", "p_wape", "r_wape"]
        means = ablation.groupby(["scheme", "variant"])[cols].mean()
        aug = ablation.query("fold == 'm201408'").set_index("variant")[cols]
        print(f"\nSchedule ablation, fold means\n{means.round(5)}\nAugust\n{aug.round(5)}")


def main():
    start = perf_counter()
    if not CACHE.is_file():
        raise FileNotFoundError(f"Family F requires the existing daily panel at {CACHE}")
    panel = load_daily_panel()
    ledger, profiles = _read_ledger()
    print(f"Loaded {len(ledger.rows):,} ledger rows, {len(profiles):,} profiles.", flush=True)
    with threadpool_limits(limits=1):
        checks = _check_cutoff(panel, ledger, profiles)
        for model_id, model in MODELS.items():
            records = {}
            kwargs = {} if model_id == "f1_user_count_x_ticket" else {"ledger": ledger}

            def forecast(train, future, cutoff):
                key = cutoff, future.report_date.iloc[-1]
                if key not in records:
                    result = model(train, future, cutoff, **kwargs)
                    if not np.isfinite(result.drop(columns="report_date").to_numpy()).all():
                        raise ValueError(f"Nonfinite {model_id} component at {cutoff}")
                    records[key] = result
                return records[key][["report_date", *PREDICTIONS]]

            meta = {"cutoff_invariance": checks[model_id]} if model_id in checks else {}
            summary = evaluate_and_save_model(model_id, family="family_f_user_cohort",
                                              fit_predict_fn=forecast, panel=panel,
                                              run_cv10=True, extra_meta=meta)
            _diagnostics(model_id, records, summary)
    print(f"Family F elapsed time: {perf_counter() - start:.2f} seconds", flush=True)


if __name__ == "__main__":
    main()
