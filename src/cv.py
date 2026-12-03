"""Fixed fold definitions, calendar-only forecasting, proxy scoring and submission I/O."""

import json
from pathlib import Path
import re
from typing import NamedTuple

import numpy as np
import pandas as pd

from .data import ROOT, TARGETS, load_daily_panel, make_causal_split
from .metrics import evaluate_by_slice, evaluate_predictions


class Fold(NamedTuple):
    name: str
    cutoff_date: pd.Timestamp
    horizon_end: pd.Timestamp


CV5_FOLDS = tuple(
    Fold(f"m{start:%Y%m}", start - pd.Timedelta(days=1), start + pd.offsets.MonthEnd(0))
    for start in pd.date_range("2014-04-01", "2014-08-01", freq="MS")
)
CV10_FOLDS = tuple(
    Fold(f"r{cutoff:%Y%m%d}", cutoff, cutoff + pd.Timedelta(days=30))
    for cutoff in pd.to_datetime([
        "2014-03-15", "2014-03-31", "2014-04-15", "2014-04-30", "2014-05-15",
        "2014-05-31", "2014-06-15", "2014-06-30", "2014-07-15", "2014-08-01",
    ])
)
TEST_SPLIT = Fold("test_201409", pd.Timestamp("2014-08-31"), pd.Timestamp("2014-09-30"))
RECENT_WEIGHTS = [0.10, 0.15, 0.20, 0.25, 0.30]
PREDICTIONS = ["pred_purchase", "pred_redeem"]
DIAGNOSTICS = ["report_date", "horizon", "eval_slice", "is_month_start", "is_month_end"]


def _validated_predictions(pred, expected_dates):
    """Validate keys, then align by date even when the callback returns shuffled rows."""
    if not isinstance(pred, pd.DataFrame) or not pred.columns.is_unique:
        raise ValueError("Model must return a DataFrame with distinct column names")
    required = ["report_date", *PREDICTIONS]
    if not set(required).issubset(pred):
        raise ValueError(f"Model output needs columns {required}")
    result = pred.loc[:, required].copy().reset_index(drop=True)
    dates = pd.to_datetime(result["report_date"].astype(str), format="mixed")
    expected = pd.DatetimeIndex(expected_dates, name="report_date")
    if len(result) != len(expected) or not dates.is_unique or not dates.isin(expected).all():
        raise ValueError("Forecast dates must match the entire requested horizon exactly once")
    for col in PREDICTIONS:
        values = pd.to_numeric(result[col], errors="raise")
        if not np.isfinite(values.to_numpy(dtype=float)).all() or not values.gt(0).all():
            raise ValueError(f"{col} must contain finite, strictly positive fen amounts")
        result[col] = values
    result["report_date"] = dates
    return result.set_index("report_date").loc[expected].reset_index()


def _forecast(panel, fold, fit_predict_fn):
    train, future = make_causal_split(panel, fold.cutoff_date, fold.horizon_end)
    keys = future[DIAGNOSTICS].copy()
    pred = fit_predict_fn(train, future, fold.cutoff_date)
    aligned = _validated_predictions(pred, keys["report_date"])
    keys[PREDICTIONS] = aligned[PREDICTIONS]
    return keys


def _average_metrics(per_fold, weights=None):
    frame = pd.DataFrame.from_records(list(per_fold.values()))
    values = np.average(frame.to_numpy(dtype=float), weights=weights, axis=0)
    return dict(zip(frame.columns, map(float, values)))


def _score_folds(panel, folds, fit_predict_fn):
    held_out = panel.reset_index(drop=True).set_index("report_date")[list(TARGETS)]
    records, per_fold = [], {}
    for fold in folds:
        scored = _forecast(panel, fold, fit_predict_fn)
        scored.insert(0, "fold", fold.name)
        scored.insert(1, "cutoff_date", fold.cutoff_date)
        scored[["true_purchase", "true_redeem"]] = held_out.loc[scored["report_date"]].to_numpy()
        per_fold[fold.name] = evaluate_predictions(scored)
        records.append(scored)
    return pd.concat(records, ignore_index=True), per_fold


def evaluate_and_save_model(model_id, family, fit_predict_fn, panel=None, run_cv10=True, extra_meta=None) -> dict:
    """Save date-aligned OOF rows and a September forecast after all folds validate.

    Pooled CV10 metrics count each forecast origin/date pair, including overlapping
    target dates. Fold means average raw zero-day counts as well as score metrics.
    """
    if not isinstance(model_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", model_id):
        raise ValueError("model_id must be a single experiment directory name")
    if panel is None:
        panel = load_daily_panel()
    oof5, scores5 = _score_folds(panel, CV5_FOLDS, fit_predict_fn)
    oof10, scores10 = _score_folds(panel, CV10_FOLDS, fit_predict_fn) if run_cv10 else (oof5.iloc[:0], {})
    test = _forecast(panel, TEST_SPLIT, fit_predict_fn)[["report_date", *PREDICTIONS]]
    summary = {
        "model_id": model_id, "family": family, "extra_meta": extra_meta,
        "cv5_folds": scores5, "cv5_mean": _average_metrics(scores5),
        "cv5_recent_weighted": _average_metrics(scores5, RECENT_WEIGHTS),
        "cv5_pooled": evaluate_predictions(oof5), "cv5_by_slice": evaluate_by_slice(oof5),
        "cv10_folds": scores10, "cv10_mean": _average_metrics(scores10) if run_cv10 else None,
        "cv10_pooled": evaluate_predictions(oof10) if run_cv10 else None,
        "cv10_by_slice": evaluate_by_slice(oof10) if run_cv10 else {},
    }
    json_text = json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False)
    dest = ROOT / "experiments" / model_id
    dest.mkdir(parents=True, exist_ok=True)
    for name, frame in (("oof_cv5", oof5), ("oof_cv10", oof10), ("test_201409", test)):
        (dest / f"{name}.csv").write_bytes(frame.to_csv(index=False, date_format="%Y-%m-%d").encode("utf-8"))
    (dest / "summary.json").write_text(json_text + "\n", encoding="utf-8")
    return summary


def write_and_validate_submission(pred_df, out_path="outputs/tc_comp_predict_table.csv"):
    """Write integer fen with nearest-even rounding and a one-fen positive floor."""
    dates = pd.date_range(TEST_SPLIT.cutoff_date + pd.Timedelta(days=1), TEST_SPLIT.horizon_end)
    pred = _validated_predictions(pred_df, dates)
    rounded = [[max(1, round(value)) for value in row]
               for row in pred[PREDICTIONS].itertuples(index=False, name=None)]
    if any(value > 2**63 - 1 for row in rounded for value in row):
        raise ValueError("Submission exceeds signed int64 range")
    amounts = np.array(rounded, dtype=np.int64)
    date_keys = dates.strftime("%Y%m%d").tolist()
    panel = load_daily_panel()
    august = panel.loc[panel["report_date"].between("2014-08-01", "2014-08-31"), list(TARGETS)]
    path = Path(out_path)
    if not path.is_absolute():
        path = ROOT / path
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="ascii", newline="\n") as stream:
        for day, (purchase, redeem) in zip(date_keys, amounts):
            stream.write(f"{day},{purchase},{redeem}\n")

    lines = path.read_bytes().decode("ascii").splitlines()
    if len(lines) != 30:
        raise ValueError("Expected exactly 30 submission rows")
    for idx, line in enumerate(lines):
        if not re.fullmatch(r"[0-9]{8},[1-9][0-9]*,[1-9][0-9]*", line):
            raise ValueError(f"Invalid submission fields on row {idx + 1}")
        day, p, r = line.split(",")
        if day != date_keys[idx] or (int(p), int(r)) != tuple(amounts[idx]):
            raise ValueError(f"Submission differs from validated forecast on row {idx + 1}")
    # One hundred million yuan equals ten billion fen.
    sep = [sum(map(int, col)) / 1e10 for col in amounts.T]
    aug = august.sum().to_numpy() / 1e10
    print(f"亿元 | Sep forecast: purchase {sep[0]:.4f}, redeem {sep[1]:.4f}"
          f" | Aug actual: purchase {aug[0]:.4f}, redeem {aug[1]:.4f}")
    return path
