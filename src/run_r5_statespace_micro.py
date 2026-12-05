"""Run W25B's four fixed-origin models and write only their experiment folders."""

import json
import sys
from collections import defaultdict

sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

from src import cv, data, metrics
from src.models.r5_statespace_micro import Forecast, IDS, Ledger


def _oracle(frame):
    """Ex post shape diagnostic. Each fold and target gets one constant scale."""
    scales = np.arange(50, 151, 2)/100
    records = []
    for _, fold in frame.groupby("fold", sort=False):
        ratio = fold[cv.PREDICTIONS].to_numpy()/fold[["true_purchase", "true_redeem"]].to_numpy()
        scores = 30*metrics.score_pow15(abs(scales[:, None, None]*ratio-1)).mean(axis=1)
        records.append(scores.max(axis=0))
    p, r = np.mean(records, axis=0)
    return dict(P=p, R=r, total=float(np.dot([p, r], metrics.WEIGHTS)))


def _read(path):
    return pd.read_csv(path, parse_dates=["report_date"])


def _report(dest, summary, september):
    cv5 = _read(dest/"oof_cv5.csv")
    cv10 = _read(dest/"oof_cv10.csv")
    four = cv5[cv5.fold.ne("m201406")]
    means = pd.DataFrame({k: v for k, v in summary["cv5_folds"].items() if k != "m201406"}).mean(axis=1)
    scores = {"cv4_"+k: float(means["total_score_"+k]) for k in ("lin", "pow15", "pow2", "exp")}
    scores.update(cv5_pow15=summary["cv5_mean"]["total_score_pow15"],
                  cv10_pow15=summary["cv10_mean"]["total_score_pow15"],
                  cv10_pow2=summary["cv10_mean"]["total_score_pow2"],
                  aug_pow15=summary["cv5_folds"]["m201408"]["total_score_pow15"])
    by_date = september.set_index("report_date")[cv.PREDICTIONS]/1e6
    sep = {"P_day": by_date.iloc[:, 0].mean(), "R_day": by_date.iloc[:, 1].mean()}
    for day in (5, 6, 7, 8, 9, 28, 29, 30):
        sep[f"09/{day:02}"] = by_date.loc[f"2014-09-{day:02}"].tolist()
    sep["09/06-08_mean"] = by_date.loc["2014-09-06":"2014-09-08"].mean().tolist()
    oracle = {k: _oracle(d) for k, d in (("cv4", four), ("cv5", cv5), ("cv10", cv10))}
    return dict(scores=scores, shape_oracle_pow15=oracle, september_10k_CNY=sep)


def _equal(actual, expected):
    a, b = actual.set_index("report_date"), expected.set_index("report_date")
    pd.testing.assert_index_equal(a.index, b.index, exact=False)
    np.testing.assert_array_equal(a[cv.PREDICTIONS], b[cv.PREDICTIONS])
    return 0


def _verify(kind, panel, ledger, bounded, dest):
    # Refit every origin, including a cold-start physically truncated raw
    # ledger at an overlapping rolling origin. No forecast-result cache exists.
    f = Forecast(kind, ledger)
    receipts = {}
    for suite, folds in (("cv10", cv.CV10_FOLDS), ("cv5", cv.CV5_FOLDS)):
        saved = _read(dest/f"oof_{suite}.csv")
        for fold in reversed(folds):
            train, future = data.make_causal_split(panel, fold.cutoff_date, fold.horizon_end)
            observed = saved.loc[saved.fold.eq(fold.name)]
            result = f(train, future, fold.cutoff_date)
            receipts[fold.name] = _equal(result, observed)
            if fold == cv.CV10_FOLDS[-1]:
                # Poison post-origin observations, expose the extra fields on future,
                # and remove the raw suffix entirely in an independent ledger.
                fields = list(data.OBSERVED_COLUMNS)
                dirty = panel.copy()
                dirty.loc[dirty.report_date > fold.cutoff_date, fields] = -987654321
                exposed = dirty.loc[dirty.report_date.isin(future.report_date)]
                truncated = Forecast(kind, bounded)(dirty, exposed, fold.cutoff_date)
                _equal(truncated, observed)
    fold = cv.TEST_SPLIT
    t, future = data.make_causal_split(panel, fold.cutoff_date, fold.horizon_end)
    yes = f(t, future.assign(is_quarter_end_month=True), fold.cutoff_date)
    no = f(t, future.assign(is_quarter_end_month=False), fold.cutoff_date)
    saved = _read(dest/"test_201409.csv")
    replay = _equal(yes, saved)
    flip = _equal(no, yes)
    calm = f(t, future, fold.cutoff_date, break_enabled=False)
    delta = yes[cv.PREDICTIONS].to_numpy()-calm[cv.PREDICTIONS].to_numpy()
    if np.any(delta[:, 0]) or not np.all(delta[:, 1] > 0):
        raise AssertionError("September must show a redemption-only break")
    signal = yes.attrs["signal"]
    if (signal["purchase_break_gate"], signal["p_gate"], signal["r_gate"]) != (0., 0., 1.):
        raise AssertionError("Unexpected September ledger evidence")
    audit = dict(replay_max_diff_fen=receipts, september_replay_max_diff_fen=replay,
        september_qend_true_vs_false_max_diff_fen=flip, raw_prefix_and_poisoned_suffix_max_diff_fen=0,
        raw_prefix_check_cutoff=str(cv.CV10_FOLDS[-1].cutoff_date.date()),
        september_break_purchase_max_abs_fen=0, september_break_redeem_delta_fen=delta[:, 1].tolist(),
        september_details=yes.attrs)
    return saved, audit


def main():
    # The canonical loader rebuilds a missing cache on disk. This runner always
    # leaves outputs/ untouched, even on a fresh checkout.
    panel = data.load_daily_panel() if data.CACHE.is_file() else data._build_daily_panel()
    data._check_panel(panel)
    ledger = Ledger.read()
    profiles = ledger.cohorts.cities.reset_index()
    cutoff = cv.CV10_FOLDS[-1].cutoff_date
    bounded = Ledger(ledger.rows.loc[ledger.rows.report_date <= int(cutoff.strftime("%Y%m%d"))], profiles)
    replay = Ledger(ledger.rows, profiles)
    for kind, (model_id, family) in IDS.items():
        print(f"{model_id} | fitting CV5, CV10 and September", flush=True)
        f = Forecast(kind, ledger)
        origins = defaultdict(dict)

        def predict(train, future, cutoff):
            result = f(train, future, cutoff)
            origins[str(cutoff.date())][str(len(future))] = result.attrs
            return result

        dest = data.ROOT/"experiments"/model_id
        summary = cv.evaluate_and_save_model(model_id, family, predict, panel=panel,
            extra_meta=dict(origin_audit=origins))
        september, audit = _verify(kind, panel, replay, bounded, dest)
        report = _report(dest, summary, september)
        report.update(model_id=model_id, verification=audit,
            units="predictions in fen, September summary in 10,000 CNY; pairs ordered purchase, redeem",
            cv4="mean of April, May, July and August fold scores",
            oracle_grid="independent per-fold/per-target hindsight scales 0.50..1.50 inclusive, step 0.02")
        if kind == "ucm":
            scores, oracle = report["scores"], report["shape_oracle_pow15"]
            report["target_checks"] = dict(cv4_pow15_ge145=scores["cv4_pow15"] >= 145,
                cv10_pow15_ge135=scores["cv10_pow15"] >= 135, cv4_P_oracle_ge151=bool(oracle["cv4"]["P"] >= 151),
                cv10_P_oracle_ge151=bool(oracle["cv10"]["P"] >= 151))
        (dest/"metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
        print(json.dumps({k: round(v, 2) for k, v in report["scores"].items()}), flush=True)
        print("shape_oracle", report["shape_oracle_pow15"], "exact replay and Q flip passed", flush=True)


if __name__ == "__main__":
    main()
