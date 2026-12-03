"""Evaluate the five W18A families and audit the saved fixed-origin forecasts."""

import argparse
from dataclasses import asdict
from functools import partial
import json
from pathlib import Path
import sys
from zipfile import ZipFile

sys.dont_write_bytecode = True
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src import cv, data
from src.calendar_cn import CALENDAR_COLUMNS
from src.metrics import evaluate_predictions
from src.models import wave35_champions as champions
from src.models.wave3_adaptive_dow import _settled_blocks
from src.run_wave25_b import LedgerCache, RAW_FIELDS, _digest, _validate_components
from src.run_wave3 import _read, _weekday_scores


DEST = data.ROOT / "experiments"
REPORT = DEST / "w35_w18a_report"
JAN = cv.Fold("jan25", pd.Timestamp("2014-01-25"), pd.Timestamp("2014-01-30"))
AUDITS = (cv.CV5_FOLDS[3], cv.CV10_FOLDS[6], JAN)
FAMILIES = dict(a1="wave35_periodic_eb", tier="wave35_tier_bottomup", city="wave35_city_bottomup",
                sarimax="wave35_stat_ts", gam="wave35_spline_gam")
PARENTS = {
    "a1": ("w2_a1_whale_eb_periodic", "w25_a_unified_eb_500k", "w3_a1_eb_fastdow_500k"),
    "tier": ("w25_f2_tier_segqend_whale", "w3_f2_tier_fastdow_asymq"),
    "city": ("w25_f1_city_segqend_whale", "w3_f1_city_fastdow_asymq"),
    "sarimax": ("w25_c_sarimax_segqend_500k", "w3_c1_sarimax_fastdow_asymq"),
    "gam": ("w25_e_gam_segqend_500k",),
}
TARGETS = {
    "a1": dict(cv5_lin=163.5, cv10_lin=159.5),
    "tier": dict(cv5_lin=163.8, cv10_lin=160.8),
    "city": dict(cv5_lin=161.2, cv10_lin=157.3, aug_lin=167.5),
    "sarimax": dict(cv5_lin=161.5, cv10_lin=156.0),
    "gam": dict(cv5_lin=160.2, cv10_lin=157.0, cv5_r=157.5),
}
SUITES = {"cv5": cv.CV5_FOLDS, "cv10": cv.CV10_FOLDS}
SCORES = dict(lin="total_score_lin", comp="total_score_composite", p="p_score_lin", r="r_score_lin",
              wmape_pct="w_mape")


def _inputs():
    # Read only the archive and the immutable daily cache. No source extraction.
    with ZipFile(data.ROOT / "Purchase Redemption Data.zip") as z:
        def read(filename, **kwargs):
            with z.open("Purchase Redemption Data/" + filename) as stream:
                return pd.read_csv(stream, engine="pyarrow", **kwargs)
        rows = read("user_balance_table.csv")
        profiles = read("user_profile_table.csv", usecols=["user_id", "city"])
    panel = pd.read_csv(data.CACHE, parse_dates=["report_date"])
    data._check_panel(panel)
    return panel, rows, profiles


def _summarize(result, suite, metrics):
    for short, key in SCORES.items():
        result[f"{suite}_{short}"] = metrics[key] * (100 if short == "wmape_pct" else 1.)


def _bench(panel, ledger):
    records = []
    truth = panel.set_index("report_date")[list(data.TARGETS)]
    for kind, variants in champions.CANDIDATES.items():
        cache, duplicate = {}, {}
        rows = {label: dict(kind=kind, variant=label) for label in variants}
        for suite, folds in SUITES.items():
            metrics = {label: {} for label in variants}
            for fold in folds:
                key = (fold.cutoff_date, fold.horizon_end)
                if key not in duplicate:
                    train, future = data.make_causal_split(panel, *key)
                    results = champions.forecasts(kind, train, future, fold.cutoff_date, variants.values(),
                                                  ledger=ledger, cache=cache)
                    duplicate[key] = {}
                    for label, cfg in variants.items():
                        result = results[cfg]
                        scored = result[cv.PREDICTIONS].copy()
                        scored[["true_purchase", "true_redeem"]] = truth.loc[result.report_date].to_numpy()
                        duplicate[key][label] = evaluate_predictions(scored)
                for label in variants:
                    metrics[label][fold.name] = duplicate[key][label]
            for label, scores in metrics.items():
                _summarize(rows[label], suite, cv._average_metrics(scores))
                if suite == "cv5":
                    rows[label]["aug_lin"] = scores["m201408"]["total_score_lin"]
        for row in rows.values():
            row["joint_linear_mean"] = .5 * (row["cv5_lin"] + row["cv10_lin"])
            row["worst_target_deficit"] = max(0., *(v - row[k] for k, v in TARGETS[kind].items()))
        records.extend(rows.values())
        print(pd.DataFrame(rows.values())[["kind", "variant", "cv5_lin", "cv10_lin", "aug_lin",
                                            "cv5_r", "worst_target_deficit"]].round(3).to_string(index=False), flush=True)
    return pd.DataFrame(records)


def _write_json(file, value):
    (REPORT / file).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _bind(kind, ledger):
    args = dict(ledger=ledger) if kind in ("tier", "city") else {}
    return partial(champions.MODELS_BY_KIND[kind], cache={}, **args)


def _components(kind, prediction, train):
    if kind in ("tier", "city"):
        _validate_components(prediction, train, PARENTS[kind][0])


def _evaluate(panel, ledger, controls):
    for kind, fn in champions.MODELS_BY_KIND.items():
        variant = champions.SELECTED[kind]
        candidates = controls.loc[controls.kind == kind].sort_values(
            ["worst_target_deficit", "joint_linear_mean"], ascending=[True, False])
        assert variant == candidates.iloc[0].variant, candidates
        selected = candidates.iloc[0]
        if kind == "a1":
            native = candidates.loc[candidates.variant == "native"].iloc[0]
            assert selected.cv5_lin >= native.cv5_lin and selected.cv10_lin >= native.cv10_lin
        callback = _bind(kind, ledger)
        outputs = {}

        def predict(train, future, cutoff):
            result = callback(train, future, cutoff)
            _components(kind, result, train)
            outputs[cutoff, future.report_date.iloc[-1]] = result
            return result

        summary = cv.evaluate_and_save_model(
            fn.__name__, FAMILIES[kind], predict, panel=panel, run_cv10=True,
            extra_meta=dict(selected_variant=variant, settings=asdict(champions.CANDIDATES[kind][variant]),
                            purchase_cap_yuan=200000, redeem_cap_yuan=500000,
                            long1_prior=3., long2_prior=8., parents=PARENTS[kind]))
        directory = DEST / fn.__name__
        for suite, folds in SUITES.items():
            oof = _read(directory / f"oof_{suite}.csv")
            assert len(oof) == sum((f.horizon_end - f.cutoff_date).days for f in folds)
            for f in folds:
                result = outputs[f.cutoff_date, f.horizon_end]
                saved = oof.loc[oof.fold == f.name]
                np.testing.assert_array_equal(saved.report_date, result.report_date)
                np.testing.assert_array_equal(saved[cv.PREDICTIONS], result[cv.PREDICTIONS])
            np.testing.assert_allclose(summary[suite + "_mean"]["total_score_lin"],
                                       selected[suite + "_lin"], rtol=0., atol=1e-10)
        sep = outputs[cv.TEST_SPLIT.cutoff_date, cv.TEST_SPLIT.horizon_end]
        np.testing.assert_array_equal(_read(directory / "test_201409.csv")[cv.PREDICTIONS], sep[cv.PREDICTIONS])
        if kind in ("tier", "city"):
            sep.to_csv(directory / "test_components.csv", index=False)
        print(f"{fn.__name__} saved | CV5 {selected.cv5_lin:.2f} / CV10 {selected.cv10_lin:.2f}", flush=True)


def _poison(panel, rows, profiles):
    checks, backtests, january_paths = [], [], []
    fields = list(data.OBSERVED_COLUMNS)
    raw_fields = rows.columns.drop("report_date").tolist()
    assert set(fields) == set(panel) - set(CALENDAR_COLUMNS) - {"is_test"}
    assert set(raw_fields) == {"user_id", *data.AMOUNTS}
    assert [f.name for f in AUDITS] == ["m201407", "r20140615", "jan25"]
    for fold in AUDITS:
        cutoff, end = fold.cutoff_date, fold.horizon_end
        train, future = data.make_causal_split(panel, cutoff, end)
        dirty = panel.copy()
        after = dirty.report_date > cutoff
        for field in fields:
            old = dirty.loc[after, field]
            dirty.loc[after, field] = -old.fillna(0).abs() - 314159
            assert dirty.loc[after, field].ne(old).all()
        exposed = dirty.loc[dirty.report_date.between(future.report_date.iloc[0], end)].copy()
        suffix = rows.report_date > int(cutoff.strftime("%Y%m%d"))
        assert suffix.any()
        poisoned_rows = rows.copy()
        for field in raw_fields:
            old = rows.loc[suffix, field]
            poisoned_rows.loc[suffix, field] = -old.fillna(0).abs() - 1
            assert poisoned_rows.loc[suffix, field].ne(old).all()
        clean_ledger = LedgerCache(rows.loc[~suffix, RAW_FIELDS], profiles)
        dirty_ledger = LedgerCache(poisoned_rows[RAW_FIELDS], profiles)
        del poisoned_rows
        for kind, model in champions.MODELS_BY_KIND.items():
            clean = _bind(kind, clean_ledger)(train, future, cutoff)
            dirty_fit = _bind(kind, dirty_ledger)(dirty, exposed, cutoff)
            pd.testing.assert_frame_equal(clean, dirty_fit, check_exact=True)
            assert clean.attrs == dirty_fit.attrs
            diff = float(np.abs(clean[cv.PREDICTIONS].to_numpy() - dirty_fit[cv.PREDICTIONS].to_numpy()).max())
            assert diff == 0. and _digest(clean) == _digest(dirty_fit)
            _components(kind, clean, train)
            checks.append(dict(model=model.__name__, fold=fold.name, cutoff=str(cutoff.date()),
                               horizon=len(clean), poisoned_panel_days=int(after.sum()), panel_fields=len(fields),
                               raw_suffix_rows=int(suffix.sum()), raw_non_date_fields=len(raw_fields),
                               consumes_raw_ledger=kind in ("city", "tier"), max_abs_diff_fen=diff,
                               clean_sha256=_digest(clean), poisoned_sha256=_digest(dirty_fit)))
            if fold != JAN:
                suite = "cv5" if fold in cv.CV5_FOLDS else "cv10"
                persisted = _read(DEST / model.__name__ / f"oof_{suite}.csv")
                np.testing.assert_array_equal(clean[cv.PREDICTIONS], persisted.loc[persisted.fold == fold.name, cv.PREDICTIONS])
                continue
            before = _bind(kind, clean_ledger)(train, future, cutoff, adjust_long1=False)
            _components(kind, before, train)
            evidence = clean.attrs["holiday_evidence"]
            assert [r["date"] for r in evidence["events"] if r["event"] == "long1"] == ["2013-09-30"]
            assert evidence["n2"] == 0 and max(r["date"] for r in evidence["events"]) <= str(cutoff.date())
            day = future.is_pre_long_holiday_1.to_numpy()
            assert day.sum() == 1 and clean.loc[day, "report_date"].item() == end
            np.testing.assert_array_equal(clean.loc[~day, cv.PREDICTIONS], before.loc[~day, cv.PREDICTIONS])
            truth = panel.loc[panel.report_date == end, list(data.TARGETS)].to_numpy()[0]
            pre = before.loc[day, cv.PREDICTIONS].to_numpy()[0]
            post = clean.loc[day, cv.PREDICTIONS].to_numpy()[0]
            np.testing.assert_allclose(post / pre, np.exp(evidence["long1_log"]), rtol=1e-12)
            for i, side in enumerate(("purchase", "redeem")):
                a, b = 100 * abs(np.array([pre[i], post[i]]) / truth[i] - 1.)
                backtests.append(dict(model=model.__name__, side=side, truth_fen=int(truth[i]), before_fen=pre[i],
                                      after_fen=post[i], before_ape_pct=a, after_ape_pct=b, reduction_pp=a-b))
            paths = future[["report_date", "is_pre_long_holiday_1", "is_pre_long_holiday_2"]].copy()
            paths.insert(0, "model", model.__name__)
            paths[["before_purchase", "before_redeem"]] = before[cv.PREDICTIONS]
            paths[["after_purchase", "after_redeem"]] = clean[cv.PREDICTIONS]
            paths[["true_purchase", "true_redeem"]] = panel.set_index("report_date").loc[
                paths.report_date, list(data.TARGETS)].to_numpy()
            january_paths.append(paths)
        print(f"{fold.name} | {suffix.sum():,} poisoned raw rows | five exact replays", flush=True)
    differences = pd.DataFrame(checks)
    differences.to_csv(REPORT / "cutoff_replays.csv", index=False)
    _write_json("perturbed_columns.json", dict(panel=fields, raw=raw_fields))
    backtest = pd.DataFrame(backtests)
    backtest.to_csv(REPORT / "january_backtest.csv", index=False)
    pd.concat(january_paths, ignore_index=True).to_csv(REPORT / "january_paths.csv", index=False)
    return differences, backtest


def _holiday_audit(panel, ledger):
    evidence, comparisons = {}, []
    for fold in (JAN, cv.TEST_SPLIT):
        train, future = data.make_causal_split(panel, fold.cutoff_date, fold.horizon_end)
        o, factors, detail = champions._setup(train, future, fold.cutoff_date)
        evidence[fold.name] = detail
        for r in detail["events"]:
            t = pd.Timestamp(r["date"])
            d = pd.to_datetime(r["reference_dates"])
            assert t <= fold.cutoff_date and (d < t).all() and (d >= t - pd.Timedelta(days=28)).all()
        gate = o.cal.is_quarter_end_month & o.cal.is_workday
        canonical = pd.concat([train[list(CALENDAR_COLUMNS)], future[list(CALENDAR_COLUMNS)]],
                              ignore_index=True)
        expected = (canonical.is_quarter_end_month & canonical.is_workday & ~canonical.is_pre_long_holiday_1
                    & ~canonical.is_statutory_holiday)
        np.testing.assert_array_equal(gate, expected)
        np.testing.assert_array_equal(o.quarter, expected.astype(float))
        if fold != cv.TEST_SPLIT:
            continue
        assert np.array_equal(gate.iloc[-3:], [True, True, False])
        assert detail["n1"] == 2 and detail["n2"] == 1
        assert 1 <= factors[-2, 0] <= 1.12 and factors[-2, 1] == 1.
        for kind, model in champions.MODELS_BY_KIND.items():
            before = _bind(kind, ledger)(train, future, fold.cutoff_date, adjust_long1=False)
            before2 = _bind(kind, ledger)(train, future, fold.cutoff_date, adjust_long2=False)
            after = _read(DEST / model.__name__ / "test_201409.csv")
            np.testing.assert_array_equal(before[cv.PREDICTIONS].iloc[:-1], after[cv.PREDICTIONS].iloc[:-1])
            ratio = after[cv.PREDICTIONS].iloc[-1] / before[cv.PREDICTIONS].iloc[-1]
            np.testing.assert_allclose(ratio, np.exp(detail["long1_log"]), rtol=1e-12)
            ratio2 = after[cv.PREDICTIONS].iloc[-2] / before2[cv.PREDICTIONS].iloc[-2]
            np.testing.assert_allclose(ratio2, np.exp(detail["long2_log"]), rtol=1e-12)
            assert after.pred_redeem.iloc[-2] == before2.pred_redeem.iloc[-2]
            for idx, day in ((-2, 29), (-1, 30)):
                for side, bounds in zip(("purchase", "redeem"),
                                        ((315, 385), (370, 435)) if day == 29 else ((190, 230), (250, 305))):
                    col = "pred_" + side
                    value = after[col].iloc[idx] / 1e6
                    comparisons.append(dict(model=model.__name__, day=day, side=side, gate=bool(gate.iloc[idx]),
                                            prediction_wanyuan=value, lower=bounds[0], upper=bounds[1],
                                            inside=bounds[0] <= value <= bounds[1],
                                            before_increment_fen=(before if day == 30 else before2)[col].iloc[idx]))
    bands = pd.DataFrame(comparisons)
    assert bands.loc[bands.day == 30, "inside"].all()
    bands.to_csv(REPORT / "september_band_checks.csv", index=False)
    _write_json("holiday_evidence.json", evidence)
    return bands, evidence


def _comparison():
    records = []
    for kind, fn in champions.MODELS_BY_KIND.items():
        for name in (*PARENTS[kind], fn.__name__):
            directory = DEST / name
            summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
            row = dict(kind=kind, model=name, aug_lin=summary["cv5_folds"]["m201408"]["total_score_lin"])
            for suite in SUITES:
                _summarize(row, suite, summary[suite + "_mean"])
                frame = _read(directory / f"oof_{suite}.csv")
                row.update({suite + "_" + k: v for k, v in _weekday_scores(frame).items()})
                for side in ("purchase", "redeem"):
                    row[f"{suite}_{side}_median_bias_pct"] = 100 * np.median(frame["pred_" + side] / frame["true_" + side] - 1)
                for sl in ("statutory_holiday", "pre_holiday_workday"):
                    row[f"{suite}_{sl}"] = summary[suite + "_by_slice"][sl]["total_score_lin"]
            sep = _read(directory / "test_201409.csv").set_index("report_date")
            for day in (28, 29, 30):
                for short, col in zip(("p", "r"), cv.PREDICTIONS):
                    row[f"sep{day}_{short}_wanyuan"] = sep.at[pd.Timestamp(2014, 9, day), col] / 1e6
            records.append(row)
    table = pd.DataFrame(records)
    table.to_csv(REPORT / "comparison.csv", index=False)
    return table


def _gam_inner(panel):
    """Settled August-origin evidence for the quantile and whale controls."""
    fit, horizon = data.make_causal_split(panel, cv.TEST_SPLIT.cutoff_date, cv.TEST_SPLIT.horizon_end)
    outer, _, _ = champions._setup(fit, horizon, cv.TEST_SPLIT.cutoff_date)
    results, cache = [], {}
    variants = champions.CANDIDATES["gam"]
    for origin, n, known in _settled_blocks(outer):
        assert origin < known.report_date.iloc[0] <= known.report_date.iloc[-1] <= cv.TEST_SPLIT.cutoff_date
        pred = champions.forecasts("gam", fit.iloc[:n], known[list(CALENDAR_COLUMNS)], origin,
                                   variants.values(), cache=cache)
        for label, cfg in variants.items():
            frame = pred[cfg][cv.PREDICTIONS].copy()
            frame[["true_purchase", "true_redeem"]] = known[list(data.TARGETS)].to_numpy()
            metrics = evaluate_predictions(frame)
            results.append(dict(variant=label, origin=origin, settled_through=known.report_date.iloc[-1],
                                days=len(frame), linear=metrics["total_score_lin"], composite=metrics["total_score_composite"],
                                redeem=metrics["r_score_lin"]))
    scores = pd.DataFrame(results)
    scores.to_csv(REPORT / "gam_inner_controls.csv", index=False)
    return scores.groupby("variant")[["linear", "composite", "redeem"]].mean().reset_index()


def _complete(panel, rows, profiles, ledger, controls):
    _evaluate(panel, ledger, controls)
    checks, january = _poison(panel, rows, profiles)
    bands, evidence = _holiday_audit(panel, ledger)
    gam_inner = _gam_inner(panel)
    comparison = _comparison()
    sar = comparison.loc[comparison.kind == "sarimax"].set_index("model")
    for suite in SUITES:
        for sl in ("statutory_holiday", "pre_holiday_workday"):
            np.testing.assert_allclose(sar.loc[champions.MODELS_BY_KIND["sarimax"].__name__, suite+"_"+sl],
                                       sar.loc[PARENTS["sarimax"][-1], suite+"_"+sl], rtol=0., atol=1e-5)
    c5 = ["cv5_lin", "cv5_comp", "cv5_p", "cv5_r", "cv5_wmape_pct", "aug_lin"]
    c10 = [c.replace("cv5", "cv10") for c in c5[:-1]]
    weekdays = [s + "_" + col for s in SUITES for col in
                ("sun_r_n", "sun_r_linear", "sun_r_median_bias_pct", "mon_p_n", "mon_p_linear", "mon_p_median_bias_pct")]
    sepcols = [c for c in comparison if c.startswith("sep")]
    def show(frame):
        return frame.to_string(index=False, float_format=lambda x: f"{x:.3f}")
    analog = evidence["test_201409"]
    sections = [
        "Wave 3.5A | Tianchi 231573 | local fixed-origin proxies",
        "Equal fold means. CV5 and CV10 overlap. The candidate comparison uses both suites for selection. "
        "Neither validation suite contains a long-holiday departure. Their gains measure the paired model settings. "
        "January 30 tests the holiday mechanism separately. September has no observed outcomes. "
        "Amounts are fen unless labelled wanyuan (1,000,000 fen).",
        "Monthly and rolling results, including parent models\n" + show(comparison[["model", *c5, *c10]]),
        "Sunday redemption and Monday purchase. Bias is median 100 * (forecast / actual - 1).\n"
        + show(comparison[["model", *weekdays]]),
        "September 28 to 30 | each parent next to its champion | 10,000 yuan\n" + show(comparison[["model", *sepcols]]),
        "Observed candidate scores. Prefer meeting all specified thresholds, then maximize the mean of both linear scores. "
        "Thresholds use unrounded numbers.\n" + show(controls[["kind", "variant", "cv5_lin", "cv10_lin", "cv5_comp",
        "cv10_comp", "cv5_r", "aug_lin", "worst_target_deficit"]]),
        "Fixed choices\n" + "\n".join(f"{k}  {v}" for k, v in champions.SELECTED.items()),
        "Spline GAM controls on three fully settled historical blocks available at August 31, equal block means\n"
        + show(gam_inner),
        "CV5/CV10 targets (the GAM redemption target refers to CV5)\n" + str(TARGETS),
        "Calendar handling. Same-date native weekday, month position, yield, and balance exposures provide the level. "
        "For day 1 the ordinary three-day departure multiplier uses prior short events relative to matched weekdays "
        "in the prior 28 calendar days. An edge-specific estimate borrows three events from the pooled, one-pseudoevent "
        "prior. Without a same-edge ordinary short example the native short-departure estimate is retained. "
        "The long increment always uses all normal workdays as its denominator. "
        "Before March, the latest eight weeks anchor each model. SARIMAX fits that regime directly. "
        "Tier and city adjustments enter each cohort before the daily stock recursion or summation.",
        "September EB evidence. n1=2, tau1=3, compared to four ordinary short departures. n2=1, tau2=8. "
        f"Day 1 P/R multipliers {np.exp(analog['long1_log']).round(6).tolist()}. "
        f"Day 2 P/R multipliers {np.exp(analog['long2_log']).round(6).tolist()}. "
        "The quarter gate is active Sep 28 and 29. It is disabled Sep 30 and during statutory holidays. "
        "Every reference date and event denominator is in holiday_evidence.json.",
        "September ranges are diagnostics. Numerical misses of the requested approximate bands\n"
        + show(bands.loc[~bands.inside, ["model", "day", "side", "prediction_wanyuan", "lower", "upper"]]),
        "January 30 | cutoff Jan 25 | paired adjustment only | APE in percent, reduction in percentage points\n"
        + show(january),
        "Raw balance CSV and observed panel suffix poisoning. Date keys retained. Each replay uses fresh model caches. "
        "City and Tier consume the raw ledger. Direct models consume the daily panel.\n"
        + show(checks[["fold", "model", "raw_suffix_rows", "panel_fields", "raw_non_date_fields", "max_abs_diff_fen"]]),
        "SARIMAX parent and champion calendar slices\n" + show(sar.reset_index()[["model", *[
            f"{s}_{k}" for s in SUITES for k in ("statutory_holiday", "pre_holiday_workday")]]]),
    ]
    (REPORT / "summary_report.txt").write_text("\n\n".join(sections) + "\n", encoding="utf-8")
    print("Saved W18A verification and comparison report.", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--controls-only", action="store_true")
    args = parser.parse_args()
    REPORT.mkdir(exist_ok=True)
    panel, rows, profiles = _inputs()
    ledger = LedgerCache(rows[RAW_FIELDS], profiles)
    with threadpool_limits(1):
        controls = _bench(panel, ledger)
        controls.to_csv(REPORT / "paired_controls.csv", index=False)
        if not args.controls_only:
            _complete(panel, rows, profiles, ledger, controls)


if __name__ == "__main__":
    main()
