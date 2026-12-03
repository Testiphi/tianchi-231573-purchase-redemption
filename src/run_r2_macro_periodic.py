"""Run the four W20A models and their paired, fixed-origin verification."""

from functools import partial
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src import cv, data
from src.calendar_cn import CALENDAR_COLUMNS
from src.metrics import evaluate_predictions
from src.models import r2_macro_periodic as models


DEST = data.ROOT / "experiments"
REPORT = DEST / "r2_w20a_report"
BASELINES = ("final_master_ensemble", "w35_a1_eb_half_fb_500k")
A3 = models.r2_a3_convex_metric_arith_glm.__name__
CLASSIC = "classic_pf_from_201403"
SUITES = {"cv5": cv.CV5_FOLDS, "cv10": cv.CV10_FOLDS}
CURVES = ("lin", "pow15", "exp", "pow2", "composite")
PRED = cv.PREDICTIONS
TRUE = ["true_purchase", "true_redeem"]
DELTA = pd.Timedelta(days=1)


def classic(train, future, cutoff):
    """March-start, unanchored, holiday-blind classic weekday x DOM-base rule."""
    train = train.loc[train.report_date.between("2014-03-01", cutoff)]
    y = train[list(data.TARGETS)]
    overall = y.mean().to_numpy()
    dow = y.groupby(train.dow).mean().to_numpy() / overall
    # The published full-month rule counts training months, even months
    # missing a 31st. On a mid-month cutoff count only elapsed opportunities.
    months = train.report_date.dt.to_period("M").nunique()
    slots = np.arange(1, 32)
    exposure = months - ((not cutoff.is_month_end) & (slots > cutoff.day))
    observed = np.zeros((32, 2))
    np.add.at(observed, train.dom, dow[train.dow])
    dom_mean = y.groupby(train.dom).mean().reindex(slots).to_numpy()
    base = np.broadcast_to(overall, dom_mean.shape).copy()
    np.divide(dom_mean*exposure[:, None], observed[1:], where=observed[1:]>0, out=base)
    result = pd.DataFrame(base[future.dom-1] * dow[future.dow], columns=PRED)
    result.insert(0, "report_date", future.report_date.to_numpy())
    return result


def _read(path):
    # Python's float parser round-trips each persisted prediction bit-for-bit.
    return pd.read_csv(path, parse_dates=["report_date"], converters=dict.fromkeys(PRED, float))


def _metrics(frame):
    scores = evaluate_predictions(frame)
    result = {k: scores["total_score_"+k] for k in CURVES}
    result["steep"] = .5*(result["exp"] + result["pow2"])
    result["wmape_pct"] = 100.*scores["w_mape"]
    level_bias = frame[PRED].sum().to_numpy() / frame[TRUE].sum().to_numpy() - 1.
    for side, bias, metric in zip(("P", "R"), level_bias, ("p_bias", "r_bias")):
        result[side+"_bias_pct"] = float(100.*bias)
        result[side+"_mean_daily_relative_bias_pct"] = 100.*scores[metric]
    return result


def _aggregate(cv5, cv10):
    groups = dict(cv4=cv5.loc[cv5.fold != "m201406"], cv5=cv5, cv10=cv10,
                  aug=cv5.loc[cv5.fold == "m201408"])
    return {scope: pd.DataFrame([_metrics(rows) for _, rows in group.groupby("fold")]).mean().to_dict()
            for scope, group in groups.items()}


def _diagnostic_column(group, side):
    if group == "day":
        return f"sep_{side}_day"
    if group == "wd10":
        return f"sep_wd{side}_10+"
    if group in ("wd", "we", "Fri"):
        return f"sep_{group}{side}"
    return f"sep_{group}_{side}"


def _diagnostics(panel, test):
    days = panel.loc[panel.report_date.between(cv.TEST_SPLIT.cutoff_date+DELTA, cv.TEST_SPLIT.horizon_end)]
    joined = days.merge(test, on="report_date", validate="one_to_one")
    assert len(joined) == 30
    work = joined.is_workday
    weekend = joined.eval_slice == "normal_weekend"
    friday = joined.dow == 4
    masks = dict(day=joined.dom > 0, wd=work, wd10=work & (joined.dom >= 10), we=weekend,
                 all_fri=friday, Fri=friday & (joined.eval_slice == "normal_workday"),
                 off=~work, civil_weekend=joined.is_weekend,
                 mid_autumn=joined.dom.between(6, 8))
    for day in (6, 7, 8, 9, 28, 29, 30):
        masks[f"d{day:02}"] = joined.dom == day
    result = {}
    for key, mask in masks.items():
        p, r = joined.loc[mask, PRED].mean().to_numpy()/1e6
        result[_diagnostic_column(key, "P")], result[_diagnostic_column(key, "R")] = p, r
    return result


def _score_callback(panel, fn):
    return [cv._score_folds(panel, folds, fn)[0] for folds in SUITES.values()]


def _validate_oof(panel, frame, folds):
    assert set(frame.fold) == {fold.name for fold in folds}
    for fold in folds:
        rows = frame.loc[frame.fold == fold.name]
        dates = pd.date_range(fold.cutoff_date+DELTA, fold.horizon_end)
        np.testing.assert_array_equal(rows.report_date, dates)
        np.testing.assert_array_equal(pd.to_datetime(rows.cutoff_date).unique(), [fold.cutoff_date.to_datetime64()])
        truth = panel.set_index("report_date").loc[dates, list(data.TARGETS)]
        np.testing.assert_array_equal(rows[TRUE].to_numpy(), truth.to_numpy())


def _run_models(panel):
    selections = {}
    for model, fn in models.MODELS.items():
        fits = {}

        def predict(train, future, cutoff):
            output = fn(train, future, cutoff)
            fit = output.attrs["fit"]
            assert all(pd.Timestamp(a) < pd.Timestamp(b) <= cutoff for a, b in fit["blocks"])
            fits[str(cutoff.date())] = fit
            return output

        family = "r2_direct_metric" if model == A3 else "r2_periodic"
        cv.evaluate_and_save_model(model, family, predict, panel, run_cv10=True, extra_meta={
            "origin_selection": "settled 28-day blocks, equal-weight exp and pow2",
            "amount_unit": "fen", "cutoff_policy": "calendar-only horizon",
            "audit": "../r2_w20a_report/fit_audit.json"})
        selections[model] = fits
        print(f"Saved {model}", flush=True)
    (REPORT/"fit_audit.json").write_text(json.dumps(selections, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    return selections


def _comparison(panel):
    comparison, fold_scores = [], []
    for model in (*models.MODELS, *BASELINES, CLASSIC):
        if model == CLASSIC:
            oof5, oof10 = _score_callback(panel, classic)
            test = cv._forecast(panel, cv.TEST_SPLIT, classic)[["report_date", *PRED]]
        else:
            oof5, oof10, test = [_read(DEST/model/(part+".csv"))
                                 for part in ("oof_cv5", "oof_cv10", "test_201409")]
        row = {"model": model}
        for (suite, folds), frame in zip(SUITES.items(), (oof5, oof10)):
            _validate_oof(panel, frame, folds)
            for fold, values in frame.groupby("fold"):
                fold_scores.append(dict(model=model, suite=suite, fold=fold, **_metrics(values)))
        for group, scores in _aggregate(oof5, oof10).items():
            row.update({f"{group}_{metric}": value for metric, value in scores.items()})
        row.update(_diagnostics(panel, test))
        comparison.append(row)
    result = pd.DataFrame(comparison).set_index("model")
    result.to_csv(REPORT/"comparison.csv")
    pd.DataFrame(fold_scores).to_csv(REPORT/"fold_scores.csv", index=False)
    return result


def _replays(panel):
    fields = list(data.OBSERVED_COLUMNS)
    assert set(fields) == set(panel) - set(CALENDAR_COLUMNS) - {"is_test"}
    results = []
    for suite, fold in (("cv5", cv.CV5_FOLDS[3]), ("cv10", cv.CV10_FOLDS[6])):
        train, calendar = data.make_causal_split(panel, *fold[1:])
        dirty = panel.copy()
        suffix = dirty.report_date > fold.cutoff_date
        original = dirty.loc[suffix, fields]
        dirty.loc[suffix, fields] = -original.abs().fillna(0.) - np.arange(1, len(fields)+1)*1000003.
        assert (dirty.loc[suffix, fields] != original).all().all()
        exposed = dirty.loc[dirty.report_date.between(fold.cutoff_date+DELTA, fold.horizon_end)]
        for model, fn in models.MODELS.items():
            clean = fn(train, calendar, fold.cutoff_date)
            poisoned = fn(dirty, exposed, fold.cutoff_date)
            via_cv = cv._forecast(dirty, fold, fn)
            stored = _read(DEST/model/f"oof_{suite}.csv")
            saved = stored.loc[stored.fold == fold.name]
            deltas = []
            for other in (poisoned, via_cv, saved):
                np.testing.assert_array_equal(clean.report_date, other.report_date)
                deltas.append(float(np.max(abs(clean[PRED].to_numpy() - other[PRED].to_numpy()))))
            assert clean.attrs == poisoned.attrs
            assert max(deltas) == 0., (model, fold, deltas)
            results.append(dict(model=model, fold=fold.name, observed_columns=len(fields),
                                poisoned_days=int(suffix.sum()), horizon_days=len(calendar),
                                direct_max_abs_diff_fen=deltas[0], cv_max_abs_diff_fen=deltas[1],
                                saved_max_abs_diff_fen=deltas[2]))
    result = pd.DataFrame(results)
    result.to_csv(REPORT/"cutoff_replays.csv", index=False)
    return result


def _ablate(panel, selections, comparison):
    rows = []
    for control in ("l1", "huber"):
        tuned = partial(models.r2_a3_convex_metric_arith_glm, objective=control)

        def matched(train, future, cutoff):
            cfg = selections[A3][str(cutoff.date())]
            origin = models.Origin(train, future)
            path, _ = origin.forecast("glm", cfg["half_life"], objective=control,
                                      calibration=models.Calibration(), ridge=cfg["ridge"])
            result = pd.DataFrame(path, columns=PRED)
            result.insert(0, "report_date", future.report_date.to_numpy())
            return result

        for protocol, callback in (("matched_A3_settings", matched), ("independently_inner_tuned", tuned)):
            scores = _aggregate(*_score_callback(panel, callback))
            for group, values in scores.items():
                row = dict(protocol=protocol, control=control, suite=group)
                for metric in (*CURVES, "steep", "wmape_pct"):
                    steep = comparison.loc[A3, f"{group}_{metric}"]
                    row[metric] = values[metric]
                    row[f"A3_minus_control_{metric}"] = steep-values[metric]
                rows.append(row)
            print(f"Scored {control}, {protocol}", flush=True)
    result = pd.DataFrame(rows)
    result.to_csv(REPORT/"glm_ablation.csv", index=False)
    return result


def _gradient_check():
    rng = np.random.default_rng(231573)
    x = rng.normal(size=(90, 7))
    b = rng.normal(0., .03, 7)
    g = np.arange(len(x)) % 2
    w = rng.uniform(.1, 1., len(x))
    w /= w.sum()
    norm = w / np.bincount(g, weights=w)[g]
    ratio = rng.uniform(.6, 1.4, len(x))
    errors = {}
    for obj in ("steep", "l1", "huber"):
        def fun(beta):
            return models._glm_objective(beta, x, ratio, w, norm, g, obj, .36)
        eps = 1.e-6
        numeric = np.array([(fun(b+d)[0]-fun(b-d)[0])/(2.*eps) for d in np.eye(len(b))*eps])
        errors[obj] = float(np.max(np.abs(fun(b)[1]-numeric)))
        assert errors[obj] < 1e-7
    edges = np.array([-.31, -.30, -.299, -.20, 0., .20, .299, .30, .31])
    loss, derivative = models._loss_curve(edges, "steep")
    np.testing.assert_array_equal(derivative[[0, 1, 4, 7, 8]], 0.)
    assert loss[0] == loss[1] == loss[7] == loss[8] and abs(loss[4]) < 1e-15
    assert loss[4] < loss[5] < loss[6] < loss[7]
    return errors


def _report(c, ablation, replays, fits, gradients):
    current = c.loc[list(models.MODELS)]
    best = current.cv4_steep.idxmax()
    text = ["Tianchi 231573 | Round 2A W20A | fixed-origin backtests",
            f"{best} leads Round 2A on non-June CV4 at {current.at[best, 'cv4_steep']:.2f} steep points. "
            f"M7 scores {c.at[BASELINES[0], 'cv4_steep']:.2f} on the same folds.",
            f"All four August monthly biases are within {max(current.aug_P_bias_pct.abs().max(), current.aug_R_bias_pct.abs().max()):.2f}%. "
            f"September workday redemption from day 10 ranges from {current['sep_wdR_10+'].min():.2f} "
            f"to {current['sep_wdR_10+'].max():.2f} in 10,000 yuan/day.",
            f"All {len(replays)} pairs reproduce the persisted forecast to 0.00 fen.",
            "",
            "All amounts below are 10,000 yuan/day (1,000,000 fen). Bias is percent of monthly true sum.",
            "Each suite equally weights folds. wMAPE is 45/55 target-weighted mean daily APE in percent.",
            "Steep = (exp + pow2)/2. Composite = canonical mean of lin, pow15, exp, pow2 and cos.",
            "The competition does not disclose the interior score curve. September results are forecasts.",
            "August and the requested September bands informed development. No untouched test score is available.",
            "Classic PF uses the March-start arithmetic weekday x DOM-base formula. Unseen DOMs at the first",
            "mid-March cutoff use the prefix mean. Partial final months count only elapsed DOM opportunities.",
            "The published full-month formula is generate_base in https://zg104.github.io/eda1.",
            "Online scores 115.6586 (M7) and 135.51 (Classic PF) are user-supplied historical references.",
            "Classic PF backtest values are from local reconstruction.",
            "A3 chooses the largest ridge penalty within one paired standard error on settled inner folds.",
            "The matched control fixes A3's selected half-life and ridge. Independent controls retune both."]
    def table(title, frame):
        text.extend(["", title, frame.to_string(float_format=lambda v: f"{v:.2f}")])

    for suite in ("cv4", "cv5", "cv10", "aug"):
        metrics = [*CURVES, "steep", "wmape_pct"]
        if suite == "aug":
            metrics += ["P_bias_pct", "R_bias_pct", "P_mean_daily_relative_bias_pct", "R_mean_daily_relative_bias_pct"]
        cols = [f"{suite}_{k}" for k in metrics]
        table(suite.upper() + (" (Apr, May, Jul, Aug)" if suite == "cv4" else ""),
              c[cols].set_axis(metrics, axis=1))
    text.extend(["", "wd = official workday including makeup. wd10 = those workdays on DOM 10 through 30.",
                 "we = normal weekends. off = all official non-workdays. Fri = ordinary working Fridays.",
                 "all_fri includes the holiday eve. civil_weekend includes holiday weekends and the makeup Sunday."])
    for group in (("day", "wd", "wd10", "we", "Fri"), ("mid_autumn", "d06", "d07", "d08", "d09"),
                  ("d28", "d29", "d30", "off", "civil_weekend", "all_fri")):
        cols = [_diagnostic_column(k, side) for k in group for side in ("P","R")]
        table("September daily means", c[cols].rename(columns=lambda name: name[4:]))
    bands = {"aug_P_bias_pct": (-4, 4), "aug_R_bias_pct": (-4, 4), "sep_wdR_10+": (275, 310),
             "sep_P_day": (255, 278), "sep_weP": (175, 195), "sep_FriP": (240, 265),
             "sep_d30_P": (215, 250), "sep_d30_R": (245, 290)}
    text.extend(["", "Requested diagnostic bands (August uses the stricter 4% threshold for both sides)"])
    for model in models.MODELS:
        misses = []
        for col, (low, high) in bands.items():
            val = c.at[model, col]
            inside = low < val < high if col.startswith("aug_") else low <= val <= high
            if not inside:
                misses.append(f"{col} {val:.2f} vs [{low}, {high}]")
        text.append(model + " | " + (", ".join(misses) if misses else "all bands met"))
    table("GLM matched and independently tuned controls | positive deltas favor direct steep score",
          ablation.set_index(["protocol", "control", "suite"])[["exp", "pow2", "A3_minus_control_exp",
                                                                "A3_minus_control_pow2", "A3_minus_control_steep"]])
    relevant = ablation.loc[ablation.suite.isin(["cv4", "cv5", "cv10"])]
    wins = int((relevant[["A3_minus_control_exp","A3_minus_control_pow2"]]>0).sum().sum())
    text.append(f"Direct steep beats the control in {wins}/{2*len(relevant)} paired curve/suite/protocol cells.")
    for protocol, sample in relevant.groupby("protocol", sort=False):
        missed = sample.loc[sample.A3_minus_control_steep <= 0]
        losses = ", ".join(f"{r.control} on {r.suite} ({r.A3_minus_control_steep:+.2f})"
                           for r in missed.itertuples())
        text.append(f"{protocol} | steep-score shortfalls relative to controls = {losses or 'none'}")
    a1, a2 = list(models.MODELS)[:2]
    fold = pd.read_csv(REPORT/"fold_scores.csv")
    macro = fold.loc[(fold.suite=="cv5") & fold.model.isin([a1, a2])].pivot(index="fold",columns="model",values="steep")
    macro["A2_minus_A1"] = macro[a2]-macro[a1]
    table("Incremental macro-model steep score (includes origin-local momentum and half-life selection)", macro)
    stress = pd.DataFrame(fits[a2]).T
    table("Macro inputs are percentage points, stress/shift are fractional multipliers",
          stress[["yield_drop_30d_pp","shibor_1m_excess_pp","redemption_stress_at_origin",
                  "users_momentum","consume_share_momentum","applied_purchase_shift"]].astype(float))
    last = fits[a2]["2014-08-31"]
    text.append(f"August 31 yield drop {last['yield_drop_30d_pp']:.4f} pp, SHIBOR excess "
                f"{last['shibor_1m_excess_pp']:.4f} pp, origin redemption uplift "
                f"{100*last['redemption_stress_at_origin']:.4f}%.")
    table("Post-cutoff perturbation replay | unrounded fen", replays.set_index(["model","fold"]))
    text.extend(["Poisoned panel columns = " + ", ".join(data.OBSERVED_COLUMNS),
                 "", f"Maximum absolute central-difference gradient errors = {gradients}",
                 "Both signs of 0.30 and larger errors give exactly zero reward and slope.",
                 "Per-origin tuning blocks, candidate scores and fitted elasticities are in fit_audit.json."])
    (REPORT/"summary_report.txt").write_text("\n".join(text)+"\n", encoding="utf-8")


def main():
    REPORT.mkdir(parents=True, exist_ok=True)
    panel = data.load_daily_panel()
    with threadpool_limits(1):
        gradients = _gradient_check()
        fits = _run_models(panel)
        comparison = _comparison(panel)
        replays = _replays(panel)
        ablation = _ablate(panel, fits, comparison)
        _report(comparison, ablation, replays, fits, gradients)
    print(comparison[["cv4_steep", "cv5_steep", "cv10_steep", "aug_P_bias_pct",
                      "aug_R_bias_pct", "sep_P_day", "sep_wdR_10+"]].round(2).to_string())


if __name__ == "__main__":
    main()
