"""Run, replay and compare W20C. All writes are private to the five W20C directories."""

import argparse
import json

import numpy as np
import pandas as pd

from .cv import CV5_FOLDS, CV10_FOLDS, PREDICTIONS, _forecast, evaluate_and_save_model
from .data import OBSERVED_COLUMNS, ROOT, TARGETS, load_daily_panel
from .metrics import evaluate_predictions
from .models.r2_ts_gbdt_neural import MODELS, REGIME


EXP = ROOT / "experiments"
REPORT = EXP / "r2_w20c_report"
BASELINES = {
    "M7": "final_master_ensemble",
    "w35_c1": "w35_c1_sarimax_prelong_champ",
    "w35_e1": "w35_e1_gam_prelong_champ",
    "w35_d1": "w35_d1_lgbm_segqend_500k",
    "w25_g1": "w25_g1_metric_segqend_500k",
}
METRICS = ("lin", "pow15", "exp", "pow2", "composite")
REPLAYS = (next(f for f in CV5_FOLDS if f.name == "m201407"),
           next(f for f in CV10_FOLDS if f.name == "r20140615"))


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def perturb(panel, fold):
    dirty = panel.copy()
    mask = dirty.report_date > fold.cutoff_date
    rows = np.arange(1, mask.sum() + 1)
    for j, name in enumerate(OBSERVED_COLUMNS, 1):
        original = dirty.loc[mask, name].to_numpy(float)
        # Replace missing future values as well; every finite cell changes.
        values = np.nan_to_num(original, nan=0.) * 3. + (j * 1009 + rows) * 12345.
        assert np.all(values != original) and np.isfinite(values).all()
        dirty.loc[mask, name] = values
    return dirty


def run_model(model_id, panel):
    family, fn = MODELS[model_id]
    audit, clean = {}, {}

    def record(train, future, cutoff):
        key = f"{cutoff.date()}_{len(future)}"
        result = fn(train, future, cutoff)
        audit[key] = result.attrs["inner_selection"]
        if (cutoff, future.report_date.iloc[-1]) in [f[1:] for f in REPLAYS]:
            clean[key] = result[PREDICTIONS].to_numpy(copy=True)
        return result

    print(f"Evaluating {model_id}", flush=True)
    evaluate_and_save_model(model_id, family, record, panel=panel, run_cv10=True, extra_meta={
        "selection": "three settled 30-day inner origins; 0.5 * exp + 0.5 * pow2",
        "raw_targets": list(TARGETS), "unit": "fen"})
    replays = []
    for f in REPLAYS:
        dirty = perturb(panel, f)
        future = dirty.loc[dirty.report_date.between(f.cutoff_date + pd.Timedelta(days=1), f.horizon_end)]
        reference = clean[f"{f.cutoff_date.date()}_{len(future)}"]
        through_cv = _forecast(dirty, f, fn)[PREDICTIONS].to_numpy()
        # Deliberately bypass the framework's calendar allowlist as a second test.
        exposed = fn(dirty, future, f.cutoff_date)[PREDICTIONS].to_numpy()
        cv_diff = float(np.max(np.abs(through_cv - reference)))
        raw_diff = float(np.max(np.abs(exposed - reference)))
        assert cv_diff == raw_diff == 0., (f.name, model_id, cv_diff, raw_diff)
        replays.append(dict(model=model_id, fold=f.name, cutoff=str(f.cutoff_date.date()),
                            forecast_days=len(future), perturbed_days=int((dirty.report_date > f.cutoff_date).sum()),
                            perturbed_columns=len(OBSERVED_COLUMNS), cv_max_abs_diff_fen=cv_diff,
                            exposed_max_abs_diff_fen=raw_diff, max_abs_diff_fen=max(cv_diff, raw_diff)))
    write_json(EXP / model_id / "inner_selection.json", audit)
    write_json(EXP / model_id / "perturbation_replay.json", replays)
    print(f"Saved {model_id}, both perturbation origins passed", flush=True)


def metrics(rows):
    s = evaluate_predictions(rows)
    result = {k: s["total_score_" + k] for k in METRICS}
    result.update(steep=.5 * (result["exp"] + result["pow2"]), wmape_pct=100 * s["w_mape"])
    return result


def diagnostics(rows, cal):
    rows = rows.merge(cal, on="report_date", validate="one_to_one")
    amounts = rows[PREDICTIONS] / 1e6
    d = {}
    groups = {"day": np.ones(len(rows), bool), "wd": rows.is_workday,
              "we": rows.eval_slice.eq("normal_weekend"),
              "Fri": rows.eval_slice.eq("normal_workday") & rows.dow.eq(4),
              "mid_autumn": rows.dom.between(6, 8)}
    groups.update({f"day{i:02d}": rows.dom.eq(i) for i in [6, 7, 8, 28, 29, 30]})
    for group, mask in groups.items():
        for side, numeric in zip(("P", "R"), amounts.loc[mask].mean()):
            key = f"{side}_day" if group == "day" else (
                f"{group}{side}" if group in ("wd", "we", "Fri") else f"{group}_{side}")
            d[key] = numeric
    d["wdR_10+"] = amounts.loc[rows.is_workday & rows.dom.ge(10), "pred_redeem"].mean()
    return d


def compare_model(model, cal):
    path = EXP / model
    def read(name):
        return pd.read_csv(path / name, parse_dates=["report_date"])
    cv5, cv10, test = (read(name + ".csv") for name in ("oof_cv5", "oof_cv10", "test_201409"))
    for folds, frame in ((CV5_FOLDS, cv5), (CV10_FOLDS, cv10)):
        assert set(frame.fold) == {f.name for f in folds}
        for f in folds:
            group = frame[frame.fold.eq(f.name)]
            assert group.report_date.tolist() == list(pd.date_range(f.cutoff_date + pd.Timedelta(days=1), f.horizon_end))
            assert group.cutoff_date.eq(str(f.cutoff_date.date())).all()
    assert test.report_date.tolist() == list(pd.date_range("2014-09-01", "2014-09-30"))
    assert np.isfinite(test[PREDICTIONS]).all().all() and test[PREDICTIONS].gt(0).all().all()
    row = dict(model=model)
    for split, data in [("cv4", cv5[cv5.fold != "m201406"]), ("cv5", cv5), ("cv10", cv10)]:
        folds = [metrics(g) for _, g in data.groupby("fold")]
        row.update({f"{split}_{k}": np.mean([v[k] for v in folds]) for k in folds[0]})
    aug = cv5[cv5.fold == "m201408"]
    row.update({"aug_" + k: v for k, v in metrics(aug).items()})
    for tag, side in [("P", "purchase"), ("R", "redeem")]:
        pred, truth = aug["pred_" + side], aug["true_" + side]
        row["aug_" + tag + "_bias_pct"] = 100 * (pred.sum() / truth.sum() - 1.)
        row["aug_" + tag + "_daily_bias_pct"] = 100 * (pred / truth - 1.).mean()
    for key in ["statutory_holiday", "pre_holiday_workday"]:
        sub = cv5[cv5.eval_slice == key]
        row["cv5_" + key + "_lin"] = metrics(sub)["lin"]
        row["cv5_" + key + "_n"] = len(sub)
    row.update({"sep_" + k: v for k, v in diagnostics(test, cal).items()})
    return row


def report(panel):
    REPORT.mkdir(exist_ok=True)
    cal = panel[["report_date", "dom", "dow", "eval_slice", "is_workday"]]
    names = {**BASELINES, **{m.split("_")[1].upper(): m for m in MODELS}}
    comp = pd.DataFrame([dict(label=k, **compare_model(m, cal)) for k, m in names.items()])
    comp.to_csv(REPORT / "comparison.csv", index=False)
    replays = pd.DataFrame([v for m in MODELS for v in json.loads((EXP / m / "perturbation_replay.json").read_text())])
    assert len(replays) == 8 and set(replays.max_abs_diff_fen) == {0.}
    replays.to_csv(REPORT / "cutoff_replays.csv", index=False)
    write_json(REPORT / "perturbed_columns.json", list(OBSERVED_COLUMNS))
    display = comp.set_index("label")
    new = display.loc[["C1", "E1", "D1", "G1"]]
    def table(columns):
        return display[columns].to_string(float_format=lambda x: f"{x:.3f}")
    lines = ["W20C  |  Tianchi 231573  |  Round 2C",
             "CV4 = April, May, July and August. Each fold has equal weight. CV5 and CV10 overlap.",
             "Steep = (exp + pow2)/2. Composite averages the five repository proxies.",
             "wMAPE = 0.45 x purchase MAPE + 0.55 x redeem MAPE, in percent.",
             "Online scores were not measured for W20C. M7's reported online score was 115.6586.",
             "All nine model identifiers are listed in comparison.csv. Amounts below are in 10,000 yuan.",
             "", "Measured outcomes"]
    for metric in ("cv4_steep", "cv5_steep", "cv10_steep"):
        best = new[metric].idxmax()
        lines.append(f"On {metric}, {best} leads W20C with {new.loc[best, metric]:.3f}. "
                     f"M7 scores {display.loc['M7', metric]:.3f}, a difference of "
                     f"{new.loc[best, metric]-display.loc['M7', metric]:+.3f} for {best}.")
    lines += [f"August purchase aggregate bias spans {new.aug_P_bias_pct.min():+.2f}% to "
              f"{new.aug_P_bias_pct.max():+.2f}% (M7 {display.loc['M7', 'aug_P_bias_pct']:+.2f}%).",
              "The initial implementation used a 28-day level and refit the rare-day SARIMAX. During development",
              "the outer diagnostics exposed incomplete DOM coverage and loss of the archived C2 precision.",
              "The final design uses full month-position cycles and retains the original C2 rare-day path.",
              "Final hyperparameter choices use only settled inner forecasts. The outer suites were seen during design."]
    for split in ("cv4", "cv5", "cv10"):
        lines += ["", split.upper(), table([f"{split}_{k}" for k in [*METRICS, "steep", "wmape_pct"]])]
    lines += ["", "August holdout. P/R bias = 100 x (sum forecast / sum truth - 1).",
              "Daily bias is the mean signed daily relative error reported by src.metrics.",
              table(["aug_lin", "aug_exp", "aug_pow2", "aug_P_bias_pct", "aug_R_bias_pct",
                     "aug_P_daily_bias_pct", "aug_R_daily_bias_pct"]),
              "", "September daily mean forecasts. wd = Chinese effective workday, we = ordinary weekend,",
              "Fri = ordinary working Friday, wdR_10+ = effective workday redemption with DOM >= 10.",
              table(["sep_" + k for k in ("P_day", "R_day", "wdP", "wdR", "wdR_10+", "weP", "weR", "FriP")])]
    aug = panel.loc[panel.report_date.between("2014-08-01", "2014-08-31"),
                    ["report_date", *TARGETS]].rename(columns=dict(zip(TARGETS, PREDICTIONS)))
    observed = diagnostics(aug, cal)
    lines += ["August actual comparators  " + "  ".join(f"{k}={observed[k]:.2f}" for k in
               ("P_day", "R_day", "wdP", "wdR", "wdR_10+", "weP", "weR", "FriP")),
              "", "Mid-Autumn holiday (Sep 6-8) mean and individual day forecasts",
              table(["sep_" + k + "_" + side for k in ("mid_autumn", "day06", "day07", "day08") for side in "PR"]),
              "", "Sep 28 makeup Sunday and Sep 29-30 pre-National Day forecasts",
              table(["sep_day" + k + "_" + side for k in ("28", "29", "30") for side in "PR"]),
              "", "Observed CV5 rare-day precision (linear proxy, pooled slice counts)",
              table(["cv5_statutory_holiday_n", "cv5_statutory_holiday_lin",
                     "cv5_pre_holiday_workday_n", "cv5_pre_holiday_workday_lin"]),
              "", "Inner selection and causal checks",
              "Each candidate is scored on three disjoint 30-day blocks ending by its outer cutoff.",
              "C1 and E1 fit recent-weighted symmetric Huber calendar contrasts on raw target logs.",
              "Their new level paths use mean(actual / exp(fitted_log)) by effective work/off day and target.",
              "C1 retains the original unmodified C2 point forecast on statutory holidays and pre-holiday days.",
              "That sparse specialist retains its historical innovation cleaning. A shrinkage adjustment on",
              "pre-long-holiday days uses only prior departures. No rare-day multiplier is applied to regular days.",
              "The explicit future feature list omits calendar quarter and month identity for all four models.",
              "The direct network handles horizon 31 using the same horizon basis. Seven deterministic seeds.",
              "The tree engine mean uses LightGBM, CatBoost and XGBoost. The chronological label purge also",
              "covers overlapping training blocks. Per-origin scores and C1/E1 smearing factors are in each",
              "experiment's inner_selection.json. Frozen tree/sequence regime inputs include " + ", ".join(REGIME) + "."]
    for label in ("D1", "G1"):
        selections = json.loads((EXP / names[label] / "inner_selection.json").read_text())
        selected = selections["2014-08-31_30"]
        lines += [f"{label} September  macro selected={selected['macro_selected']}, deployed={selected['macro_used']}.",
                  "The stress feature pair qualifies on inner steep score with a calm-origin guard against",
                  "positive mean redemption uplift overall or on effective workdays from DOM 10."]
        for horizon, key in (("August", "2014-07-31_31"), ("September", "2014-08-31_30")):
            a = selections[key]["macro_audit"]
            assert a["yield_drop_pp"] <= .30 and a["shibor_excess_pp"] <= .60
            assert max(a["deployed_r_uplift_pct"], a["deployed_wdR10_uplift_pct"]) < 1e-9
            if selections[key]["macro_used"]:
                assert a["selected_inner_gain"] > 0.
            lines.append(f"{label} in {horizon} gained {a['selected_inner_gain']:+.3f} inner points over the best "
                         f"nonmacro candidate. Deployed macro uplift over the matched ablation was "
                         f"R_day {a['deployed_r_uplift_pct']:+.3f}%, wdR_10+ {a['deployed_wdR10_uplift_pct']:+.3f}%.")
        if label == "D1":
            active = [v for v in selections.values() if v["alpha"] > 0]
            assert all(v["inner_gain"] > 0 or any(c is not None and c > 0 for c in
                       v["update_vs_anchor_log_error_corr"]) for v in active)
            assert active, "Tree updates supplied no inner evidence on any origin"
            gains = [v["inner_gain"] for v in active]
            lines += [f"Tree update active on {len(active)}/{len(selections)} distinct cutoff/horizon pairs.",
                      f"Active updates gained {min(gains):.3f} to {max(gains):.3f} inner steep points over the anchor.",
                      f"September alpha={selected['alpha']:.3f}. The inner anchor scored {selected['anchor_score']:.3f} "
                      f"and the selected path scored {selected['inner_score']:.3f}.",
                      f"Undamped tree update correlations with inner anchor log error were "
                      f"{selected['undamped_update_log_error_corr'][0]:+.3f} for purchase and "
                      f"{selected['undamped_update_log_error_corr'][1]:+.3f} for redemption."]
            if selected["alpha"] == 0:
                lines.append("The September D1 file contains the arithmetic anchor. The inner steep score rejected the update.")
        else:
            lines.append(f"September validation-selected epoch {selected['epoch']} for the full-history refit.")
    lines += ["", "Post-cutoff perturbation replay in unrounded fen, including previously missing observations.",
              "The CV and exposed columns measure fresh canonical and raw-panel calls, respectively.",
              replays.to_string(index=False), "", ".venv\\Scripts\\python.exe -m src.run_r2_ts_gbdt_neural"]
    (REPORT / "summary_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(table(["cv4_steep", "cv5_steep", "cv10_steep", "aug_P_bias_pct", "sep_wdR_10+"]), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    panel = load_daily_panel()
    if args.model and args.report_only:
        parser.error("Choose either --model or --report-only")
    if not args.report_only:
        for model in [args.model] if args.model else MODELS:
            run_model(model, panel)
    if not args.model:
        report(panel)


if __name__ == "__main__":
    main()
