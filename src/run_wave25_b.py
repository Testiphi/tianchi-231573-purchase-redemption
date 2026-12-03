"""Evaluate and audit W14. All persisted outputs belong to its three experiment directories."""

from dataclasses import dataclass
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
from src.data import (CACHE, CAPS_YUAN, OBSERVED_COLUMNS, ROOT, TARGETS, _build_daily_panel,
                      _check_panel, _table_source, load_daily_panel, make_causal_split)
from src.metrics import evaluate_by_slice
from src.models.wave2_super_ts_micro import TIER_LIMITS
from src.models.wave25_micro_metric import CAPS, MODELS, SIDES, check_gradients


DEST = ROOT / "experiments"
BENCHMARKS = ("w2_f2_city_bottomup_qend", "w2_f1_tier_bottomup_qend",
              "w2_g1_metric_loglinear_v2", "w2_a1_whale_eb_periodic")
AUGUST = CV5_FOLDS[-1]
RAW_FIELDS = ["report_date", "user_id", "direct_purchase_amt", "share_amt", *TARGETS, "yBalance", "tBalance"]
# The canonical daily panel names caps in thousands of yuan. The CSV stores fen.
P_CAP, R_CAP = [amount * 100 for amount in CAPS_YUAN if amount in (200_000, 500_000)]


@dataclass
class Prefix:
    cities: pd.DataFrame
    tiers: pd.DataFrame
    transitions: np.ndarray


class LedgerCache:
    """Aggregate a new date range once. Earlier requests see only the requested prefix."""

    def __init__(self, rows, profiles):
        self.rows = rows if rows.report_date.is_monotonic_increasing else rows.sort_values(
            "report_date", kind="stable", ignore_index=True)
        self.dates = self.rows.report_date.to_numpy()
        self.cities = profiles.set_index("user_id").city
        if not self.cities.index.is_unique or self.cities.index.hasnans:
            raise ValueError("Expected a unique profile for each user")
        self.city_daily = self.tier_daily = None
        self.days = np.empty(0, dtype=np.int32)
        self.transitions = np.empty((0, 4, 4))
        self.end = 0
        self.aggregation_seconds = 0.

    def through(self, cutoff):
        day = int(pd.Timestamp(cutoff).strftime("%Y%m%d"))
        end = self.dates.searchsorted(day, side="right")
        if not end or self.dates[end-1] != day:
            raise ValueError(f"Ledger does not cover {day}")
        if end > self.end:
            start_time = perf_counter()
            rows = self.rows.iloc[self.end:end]
            city = rows.user_id.map(self.cities).rename("city")
            if city.isna().any():
                raise ValueError("Missing city on a historical row")
            opening = np.searchsorted(TIER_LIMITS, rows.yBalance)
            closing = np.searchsorted(TIER_LIMITS, rows.tBalance)
            tier = pd.Series(opening, index=rows.index, name="tier")
            flows = rows[[*TARGETS, "yBalance", "tBalance"]].assign(
                purchase_cap_200k=rows.direct_purchase_amt.clip(upper=P_CAP) + rows.share_amt,
                redeem_cap_500k=rows.total_redeem_amt.clip(upper=R_CAP))
            new_cities = flows.groupby([rows.report_date, city], sort=True).sum()
            new_tiers = flows.groupby([rows.report_date, tier], sort=True).sum()
            days, index = np.unique(rows.report_date.to_numpy(), return_inverse=True)
            matrix = np.bincount(index * 16 + opening * 4 + closing, weights=rows.tBalance,
                                 minlength=len(days) * 16).reshape(-1, 4, 4)
            self.city_daily = new_cities if self.city_daily is None else pd.concat([self.city_daily, new_cities])
            self.tier_daily = new_tiers if self.tier_daily is None else pd.concat([self.tier_daily, new_tiers])
            self.days = np.r_[self.days, days]
            self.transitions = np.concatenate([self.transitions, matrix])
            self.end = end
            self.aggregation_seconds += perf_counter() - start_time
        stop = self.days.searchsorted(day, side="right")
        return Prefix(self.city_daily.loc[:day], self.tier_daily.loc[:day], self.transitions[:stop])


def _load_rows():
    directory = ROOT / "Purchase Redemption Data"

    def read(name, columns):
        path = directory / name
        if path.exists():
            return pd.read_csv(path, usecols=columns, dtype="int32", engine="pyarrow")
        with _table_source() as table, table(name) as stream:
            return pd.read_csv(stream, usecols=columns, dtype="int32", engine="pyarrow")

    return read("user_balance_table.csv", RAW_FIELDS), read("user_profile_table.csv", ["user_id", "city"])


def _bind(name, ledger):
    # Each binding serves one immutable panel/ledger/calendar. Perturbed replays
    # get independent bindings, including all pseudo-origin and feedback caches.
    inputs = {"record_cache": {}} if name.startswith("w25_g") else {"ledger": ledger}
    return partial(MODELS[name], feedback_cache={}, **inputs)


def _digest(frame):
    return hashlib.sha256(np.ascontiguousarray(frame[PREDICTIONS], dtype="<f8").tobytes()).hexdigest()


def _write(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def _cutoff_checks(panel, ledger, profiles):
    checks = {name: [] for name in MODELS}
    for fold in (f for f in CV5_FOLDS if f.name in ("m201405", "m201406", AUGUST.name)):
        cutoff = fold.cutoff_date
        train, future = make_causal_split(panel, cutoff, fold.horizon_end)
        dirty = panel.copy()
        after = dirty.report_date > cutoff
        fields = list(OBSERVED_COLUMNS)
        dirty.loc[after, fields] = dirty.loc[after, fields].fillna(0) * -2 - 314159
        exposed = dirty.loc[dirty.report_date.isin(future.report_date)].copy()
        rows = ledger.rows.copy()
        suffix = rows.report_date > int(cutoff.strftime("%Y%m%d"))
        financial = [field for field in RAW_FIELDS if field not in ("report_date", "user_id")]
        rows.loc[suffix, financial] = rows.loc[suffix, financial] // 2 + 76543
        rows.loc[suffix, "user_id"] = -1 - rows.loc[suffix, "user_id"]
        mutated = int(suffix.sum())
        if not mutated or (fold == AUGUST and mutated != 382_923):
            raise AssertionError(f"Unexpected raw suffix length {mutated}")
        poisoned = LedgerCache(rows, profiles)
        for name in MODELS:
            expected = _bind(name, ledger)(train, future, cutoff)
            replay = _bind(name, poisoned)(dirty, exposed, cutoff)
            pd.testing.assert_frame_equal(expected, replay, check_exact=True)
            if expected.attrs != replay.attrs or _digest(expected) != _digest(replay):
                raise AssertionError("Forecast bytes or prequential evidence changed")
            diff = float(np.max(abs(expected[PREDICTIONS].to_numpy() - replay[PREDICTIONS].to_numpy())))
            uses_rows = name.startswith("w25_f")
            checks[name].append(dict(cutoff=str(cutoff.date()), days=len(future), max_diff_fen=diff,
                                     sha256=_digest(expected), exact_all_columns=True,
                                     poisoned_panel_days=int(after.sum()), poisoned_observed_columns=len(fields),
                                     mutated_raw_rows=mutated if uses_rows else 0,
                                     mutated_raw_fields=["user_id", *financial] if uses_rows else []))
        print(f"{cutoff.date()} cutoff replay | {mutated:,} raw rows | {int(after.sum())} panel days "
              f"| all three maximum differences 0.00 fen", flush=True)
    return checks


def _validate_components(result, train, name):
    numeric = result.drop(columns="report_date").to_numpy()
    if not np.isfinite(numeric).all() or not (result[PREDICTIONS].to_numpy() > 0).all():
        raise ValueError(f"Invalid {name} forecast")
    if name.startswith("w25_g"):
        return
    city = name.startswith("w25_f1")
    for target, side in zip(PREDICTIONS, SIDES):
        cols = result.filter(regex=rf"^{'city_' if city else 'tier'}\d+_{side}$")
        if cols.shape[1] != (7 if city else 4) or (cols <= 0).any().any():
            raise AssertionError(f"Invalid cohort paths for {name}")
        np.testing.assert_allclose(cols.sum(axis=1), result[target], rtol=1e-13, atol=1e-6)
    if not city:
        opening = result.filter(regex=r"^tier\d_opening$").sum(axis=1).to_numpy()
        closing = opening + result.pred_purchase.to_numpy() - result.pred_redeem.to_numpy()
        if opening[0] != train.tBalance.iloc[-1]:
            raise AssertionError("Opening AUM differs from the historical close")
        np.testing.assert_allclose(opening[1:], closing[:-1], rtol=1e-13, atol=1e-5)


def _evaluate(name, panel, ledger, checks, gradients):
    bound = _bind(name, ledger)
    feedback, elapsed, makeup_support = {}, [], {}
    september = None

    def predict(train, future, cutoff):
        nonlocal september
        start = perf_counter()
        result = bound(train, future, cutoff)
        elapsed.append(perf_counter() - start)
        _validate_components(result, train, name)
        diagnostics = result.attrs["purchase_feedback"]
        for block in diagnostics["blocks"]:
            if not pd.Timestamp(block["origin"]) < pd.Timestamp(block["observed_through"]) <= cutoff:
                raise AssertionError("Feedback used an incomplete interval")
        feedback[str(cutoff.date())] = diagnostics
        if result.attrs.get("mature_makeup_support"):
            makeup_support[str(cutoff.date())] = result.attrs["mature_makeup_support"]
        for check in checks:
            if str(cutoff.date()) == check["cutoff"] and len(future) == check["days"]:
                if _digest(result) != check["sha256"]:
                    raise AssertionError("Scored forecast differs from independent cutoff replay")
        if cutoff == TEST_SPLIT.cutoff_date and name.startswith("w25_f"):
            september = result
        return result

    start = perf_counter()
    metadata = dict(w14_cutoff_checks=checks, cap_fen=[P_CAP, R_CAP])
    if name.startswith("w25_g"):
        metadata["gradient_checks"] = gradients
        metadata["makeup_prior"] = ("Fresh W2-G1 historical fit for makeup workdays; capped forecast "
                                    "weight n/(n+4) from mature prior makeup dates of the same return role. "
                                    "Replace the parent EB quarter premium by the segmented capped premium.")
        metadata["makeup_support_by_cutoff"] = makeup_support
    summary = evaluate_and_save_model(name, family="wave25_micro_metric", fit_predict_fn=predict,
                                      panel=panel, run_cv10=True, extra_meta=metadata)
    timing = dict(evaluation_seconds=perf_counter()-start, max_forecast_seconds=max(elapsed),
                  callbacks=len(elapsed))
    if september is not None:
        september.to_csv(DEST / name / "test_components.csv", index=False)
    _write(DEST / name / "purchase_feedback.json", feedback)
    print(f"{name} | CV5 {summary['cv5_mean']['total_score_lin']:.2f} "
          f"CV10 {summary['cv10_mean']['total_score_lin']:.2f} "
          f"Aug {summary['cv5_folds'][AUGUST.name]['total_score_lin']:.2f} "
          f"| {timing['evaluation_seconds']:.2f}s", flush=True)
    return summary, timing


def _compare(summaries, dest):
    totals, slices = [], []
    for s in summaries:
        name = s["model_id"]
        short = "_".join(name.split("_")[:2])
        totals.append(dict(model=short, model_id=name, CV5=s["cv5_mean"]["total_score_lin"],
                           CV10=s["cv10_mean"]["total_score_lin"], August=s["cv5_folds"][AUGUST.name]["total_score_lin"]))
        oof = pd.read_csv(DEST / name / "oof_cv5.csv")
        rolling = pd.read_csv(DEST / name / "oof_cv10.csv")
        august = evaluate_by_slice(oof.loc[oof.fold == AUGUST.name])
        for period, groups, frame in (("CV5", s["cv5_by_slice"], oof), ("CV10", s["cv10_by_slice"], rolling),
                                      ("August", august, oof.loc[oof.fold == AUGUST.name])):
            for label, stats in groups.items():
                keep = (frame.is_month_start | frame.is_month_end if label == "month_start_end"
                        else frame.eval_slice == label)
                dates = frame.loc[keep, "report_date"]
                if len(dates) != stats["n_days"]:
                    raise AssertionError(f"Saved slice count differs for {name}, {period}, {label}")
                slices.append(dict(model=short, model_id=name, period=period, slice=label,
                                   unique_dates=dates.nunique(), **stats))
    totals, slices = pd.DataFrame(totals), pd.DataFrame(slices)
    totals.to_csv(dest / "comparison.csv", index=False)
    slices.to_csv(dest / "comparison_by_slice.csv", index=False)
    print("\nFold means and August, 30-day linear proxy points")
    print(totals.drop(columns="model_id").to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    table = slices.pivot(index=["period", "slice", "n_days", "unique_dates"], columns="model", values="total_score_lin")
    table = table.reindex(["CV5", "CV10", "August"], level="period")[totals.model]
    table.to_csv(dest / "calendar_comparison.csv")
    for period in ("CV5", "CV10", "August"):
        print(f"\n{period} calendar slices")
        print(table.loc[period].to_string(float_format=lambda v: f"{v:.2f}"), flush=True)


def main():
    start = perf_counter()
    panel = load_daily_panel() if CACHE.is_file() else _build_daily_panel()
    _check_panel(panel)
    raw_start = perf_counter()
    rows, profiles = _load_rows()
    ledger = LedgerCache(rows, profiles)
    read_seconds = perf_counter() - raw_start
    del rows
    baseline = [json.loads((DEST/name/"summary.json").read_text(encoding="utf-8")) for name in BENCHMARKS]
    summaries, times = [], {}
    with threadpool_limits(limits=1):
        train, future = make_causal_split(panel, AUGUST.cutoff_date, AUGUST.horizon_end)
        gradients = check_gradients(train, future, AUGUST.cutoff_date)
        print("G1 gradient checks", gradients, flush=True)
        checks = _cutoff_checks(panel, ledger, profiles)
        for name in MODELS:
            summary, times[name] = _evaluate(name, panel, ledger, checks[name], gradients)
            summaries.append(summary)
    dest = DEST / next(iter(MODELS))
    _compare(summaries + baseline, dest)
    seconds = perf_counter() - start
    receipt = dict(seconds=seconds, raw_read_and_sort_seconds=read_seconds,
                   raw_aggregate_seconds=ledger.aggregation_seconds, raw_rows=int(ledger.end),
                   model_timings=times, positive_finite_all_folds=True, cohort_sums_checked=True,
                   tier_stock_conservation_checked=True, gradient_checks=gradients, cutoff_checks=checks)
    _write(dest / "verification.json", receipt)
    print(f"Raw CSV read, sort and clean aggregation {read_seconds+ledger.aggregation_seconds:.2f}s. "
          f"Full suite {seconds:.2f}s.", flush=True)


if __name__ == "__main__":
    main()
