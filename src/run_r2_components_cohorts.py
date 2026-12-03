"""Build W20B experiments and replay their cutoff boundaries. Run as a module."""

from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pcsv

from src import cv, data
from src.metrics import evaluate_predictions
from src.models import r2_components_cohorts as models


EXPERIMENTS = data.ROOT / "experiments"
REPORT = EXPERIMENTS / "r2_w20b_report"
BASELINES = ("final_master_ensemble", "w35_f2_tier_prelong_champ",
             "w35_f1_city_prelong_champ", "w35_b1_comp_segqend_500k")
SUITES = {"cv5": cv.CV5_FOLDS, "cv10": cv.CV10_FOLDS}
SCORES = ["lin", "pow15", "exp", "pow2", "composite", "wmape_pct"]
REPLAYS = (cv.CV5_FOLDS[3], cv.CV10_FOLDS[6])


def _read(path):
    return pd.read_csv(path, parse_dates=["report_date"], converters=dict.fromkeys(cv.PREDICTIONS, float))


def _bind(name, ledger):
    fn, family = models.MODELS[name]
    return fn if family == "r2_user_activity" else partial(fn, ledger=ledger)


def _evaluate(panel, ledger):
    details = {}
    for name, (_, family) in models.MODELS.items():
        fit = _bind(name, ledger)
        by_origin = {}

        def capture(train, future, cutoff):
            result = fit(train, future, cutoff)
            by_origin[cutoff, future.report_date.iat[-1]] = result
            return result

        cv.evaluate_and_save_model(name, family, capture, panel=panel, run_cv10=True)
        details[name] = by_origin
        print(f"Saved {name}", flush=True)
    return details


def _amount_bias(frame, side):
    return 100 * (frame["pred_"+side].sum()/frame["true_"+side].sum()-1)


def _metrics(frame):
    scores = evaluate_predictions(frame)
    return {metric: scores["total_score_"+metric] for metric in SCORES[:-1]} | {
        "wmape_pct": 100*scores["w_mape"]}


def _fold_mean(frame):
    return pd.DataFrame([_metrics(f) for _, f in frame.groupby("fold")]).mean().to_dict()


def _september(sep):
    work, weekend = sep.is_workday, sep.is_weekend
    masks = {"day": np.ones(len(sep), dtype=bool), "wd": work, "we": weekend,
             "off": ~work, "Fri": sep.dow.eq(4), "mid_autumn": sep.dom.between(6, 8)}
    masks.update({f"sep{day:02}": sep.dom.eq(day) for day in (6, 7, 8, 28, 29, 30)})
    row = {}
    for label, mask in masks.items():
        for short, col in zip("PR", cv.PREDICTIONS):
            key = f"{short}_day" if label == "day" else label+short
            row[key] = sep.loc[mask, col].mean()/1e6
    row["wdR_10+"] = sep.loc[work & (sep.dom >= 10), "pred_redeem"].mean()/1e6
    return row


def _comparison(panel):
    rows = []
    calendar = panel[["report_date", "dow", "dom", "is_workday", "is_weekend"]]
    for name in (*models.MODELS, *BASELINES):
        dest = EXPERIMENTS / name
        monthly, rolling = [_read(dest/f"oof_{suite}.csv") for suite in SUITES]
        row = {"model": name}
        for suite, frame in (("cv4", monthly[monthly.fold != "m201406"]),
                             ("cv5", monthly), ("cv10", rolling)):
            row.update({f"{suite}_{k}": v for k, v in _fold_mean(frame).items()})
        august = monthly[monthly.fold == "m201408"]
        metrics = _metrics(august)
        row.update({"aug_"+k: metrics[k] for k in ("lin", "exp", "pow2")})
        for label, side in zip("PR", ("purchase", "redeem")):
            row[f"aug_{label}_bias_pct"] = _amount_bias(august, side)
            row[f"aug_{label}_daily_bias_pct"] = 100*(august["pred_"+side]/august["true_"+side]-1).mean()
        dow = august.report_date.dt.day_of_week
        for key, keep in (("we", dow >= 5), ("fri", dow == 4)):
            row[f"aug_{key}P_bias_pct"] = _amount_bias(august[keep], "purchase")
        sep = _read(dest/"test_201409.csv").merge(calendar, validate="one_to_one")
        if len(sep) != 30:
            raise ValueError(f"Missing calendar dates in {name}")
        rows.append(row | _september(sep))
    table = pd.DataFrame(rows).set_index("model")
    table.to_csv(REPORT/"comparison.csv")
    return table


def _component_error(train, path):
    # Reconstruct every integer identity independently, including the pending queue.
    opening = np.r_[int(train.tBalance.iat[-1]), path.tBalance.to_numpy()[:-1]]
    direct = (path.purchase_bal_amt + path.purchase_bank_amt).to_numpy()
    known = np.r_[train.direct_purchase_amt.tail(3).to_numpy(dtype="int64"), direct]
    delays = np.take([4, 4, 2, 2, 2, 2, 3], path.report_date.dt.day_of_week)
    pending = np.array([known[k+4-delay:k+3].sum() for k, delay in enumerate(delays)])
    eligible = opening-pending
    expected_share = np.rint(eligible*path.mfd_daily_yield*path.share_weekday_factor/10_000)
    errors = [
        path.yBalance-opening, path.pending_direct_purchase-pending, path.eligible_balance-eligible,
        path.share_amt-expected_share, path.pred_purchase-direct-path.share_amt,
        path.pred_redeem-path.consume_amt-path.tftobal_amt-path.tftocard_amt,
        path.tBalance-opening-path.pred_purchase+path.pred_redeem,
    ]
    return int(np.max(np.abs(np.asarray(errors))))


def _audits(panel, details):
    truth = panel.set_index("report_date")
    b1 = details["r2_b1_comp_retail_vs_transfer"]
    f3 = details["r2_f3_user_activity_retail_mix"]
    rows, components, activity = [], [], []
    for suite, folds in {**SUITES, "test": (cv.TEST_SPLIT,)}.items():
        for fold in folds:
            key = fold.cutoff_date, fold.horizon_end
            path, users = b1[key].copy(), f3[key].copy()
            history = panel[panel.report_date <= fold.cutoff_date]
            error = _component_error(history, path)
            assert error == 0, (fold.name, error)
            path["true_share_amt"] = truth.loc[path.report_date, "share_amt"].to_numpy()
            users["true_active_users"] = truth.loc[users.report_date, "active_users"].to_numpy()
            for dest, frame in ((components, path), (activity, users)):
                dest.append(frame.assign(suite=suite, fold=fold.name))
            row = {"suite": suite, "fold": fold.name, "days": len(path), "max_ledger_error_fen": error}
            if suite != "test":
                share_ape = (path.share_amt/path.true_share_amt-1).abs()
                user_ape = (users.active_users_hat/users.true_active_users-1).abs()
                row.update(share_mape_pct=100*share_ape.mean(), active_30d_mape_pct=100*user_ape.iloc[:30].mean(),
                           active_full_mape_pct=100*user_ape.mean())
            rows.append(row)
    components = pd.concat(components, ignore_index=True)
    users = pd.concat(activity, ignore_index=True)
    components.to_csv(REPORT/"component_ledger.csv", index=False)
    users.to_csv(REPORT/"activity_paths.csv", index=False)
    for suite in SUITES:
        part = components[components.suite == suite]
        act = users[users.suite == suite]
        first30 = act.groupby("fold").head(30)
        rows.append(dict(suite=suite, fold="pooled", days=len(part), max_ledger_error_fen=0,
                         share_mape_pct=100*(part.share_amt/part.true_share_amt-1).abs().mean(),
                         active_30d_mape_pct=100*(first30.active_users_hat/first30.true_active_users-1).abs().mean(),
                         active_full_mape_pct=100*(act.active_users_hat/act.true_active_users-1).abs().mean()))
    audit = pd.DataFrame(rows)
    audit.to_csv(REPORT/"ledger_and_activity_audit.csv", index=False)
    return audit


def _poison_csv(dest, cutoff):
    """Write a real temporary CSV, changing every non-date cell in every later row."""
    schema = models.RAW_SCHEMA
    with models.BALANCE_PATH.open("rb") as source, pcsv.open_csv(
        source, read_options=pcsv.ReadOptions(block_size=8 << 20),
        convert_options=pcsv.ConvertOptions(column_types=schema),
    ) as reader, pa.OSFile(str(dest), "wb") as stream, pcsv.CSVWriter(stream, schema) as writer:
        if set(reader.schema.names) != set(schema.names) or len(schema.names)-1 != 17:
            raise ValueError("Replay must cover every raw non-date field")
        affected = 0
        for raw in reader:
            later = pc.greater(raw["report_date"], int(cutoff.strftime("%Y%m%d")))
            affected += pc.sum(pc.cast(later, pa.int64())).as_py()
            columns = []
            for j, col in enumerate(schema.names):
                before = raw[col]
                if col != "report_date":
                    changed = pc.add(pc.fill_null(before, 0), (j+1)*1_000_000_007)
                    before = pc.if_else(later, changed, before)
                columns.append(before)
            writer.write_batch(pa.RecordBatch.from_arrays(columns, schema=schema))
    assert affected > 0
    return affected


def _replay(panel, details):
    records = []
    for fold in REPLAYS:
        cutoff = fold.cutoff_date
        suite = "cv5" if fold in cv.CV5_FOLDS else "cv10"
        changed = panel.copy()
        mask = changed.report_date > cutoff
        keys = list(data.OBSERVED_COLUMNS)
        for j, col in enumerate(keys):
            changed.loc[mask, col] = changed.loc[mask, col].fillna(0) + (j+1)*1_000_000_007
        train, future = data.make_causal_split(changed, cutoff, fold.horizon_end)
        # Also attack callbacks directly with full observed history and future.
        dirty_future = changed[changed.report_date.between(future.report_date.min(), fold.horizon_end)].copy()
        with TemporaryDirectory(prefix="tc-w20b-") as tmp:
            path = Path(tmp)/"user_balance_table.csv"
            raw_rows = _poison_csv(path, cutoff)
            replay_ledger = models.RawLedger(path)
            for name in models.MODELS:
                fit = _bind(name, replay_ledger)
                clean = details[name][cutoff, fold.horizon_end]
                normal = fit(train, future, cutoff)
                dirty = fit(changed, dirty_future, cutoff)
                inverted = changed.copy()
                inverted["is_quarter_end_month"] = ~inverted.is_quarter_end_month
                flipped = fit(inverted, dirty_future.assign(
                    is_quarter_end_month=~dirty_future.is_quarter_end_month), cutoff)
                # Round-trip persisted OOF predictions, then compare all diagnostics in memory.
                saved = _read(EXPERIMENTS/name/f"oof_{suite}.csv")
                saved = saved[saved.fold == fold.name]
                np.testing.assert_array_equal(saved.report_date, clean.report_date)
                np.testing.assert_array_equal(saved[cv.PREDICTIONS], clean[cv.PREDICTIONS])
                for result in (normal, dirty, flipped):
                    pd.testing.assert_frame_equal(result, clean, check_exact=True)
                diff = np.abs(dirty[cv.PREDICTIONS].to_numpy()-clean[cv.PREDICTIONS].to_numpy()).max(axis=0)
                assert diff.max() == 0.
                records.append(dict(model=name, suite=suite, fold=fold.name, cutoff=cutoff.date(),
                                    raw_rows_changed=raw_rows, raw_fields_changed=17, panel_rows_changed=int(mask.sum()),
                                    panel_fields_changed=len(keys), max_purchase_diff_fen=diff[0],
                                    max_redeem_diff_fen=diff[1], max_abs_diff_fen=diff.max(),
                                    quarter_flag_flip_max_diff_fen=0., saved_oof_match=True))
        print(f"Replayed {fold.name} with {raw_rows:,} poisoned raw rows", flush=True)
    result = pd.DataFrame(records)
    result.to_csv(REPORT/"post_cutoff_perturbation.csv", index=False)
    (REPORT/"perturbation_fields.txt").write_text(
        "Raw CSV\n"+", ".join(c for c in models.RAW_SCHEMA.names if c != "report_date")
        +"\nDaily panel\n"+", ".join(data.OBSERVED_COLUMNS)+"\n", encoding="utf-8")
    return result


def _repricing_ablation(panel, ledger, details):
    """Switch off the yield-conditioned purchase exposure and its drift response together."""
    records = []
    original = models._purchase_exposure

    def neutral(train, future):
        return np.ones(len(train)), np.ones(len(future)), 0.

    with patch.object(models, "_purchase_exposure", neutral):
        for suite, folds in {**SUITES, "test": (cv.TEST_SPLIT,)}.items():
            for fold in folds:
                train, fut = data.make_causal_split(panel, fold.cutoff_date, fold.horizon_end)
                truth = panel.set_index("report_date").loc[fut.report_date, list(data.TARGETS)]
                for name in models.MODELS:
                    on = details[name][fold.cutoff_date, fold.horizon_end]
                    off = _bind(name, ledger)(train, fut, fold.cutoff_date)
                    row = dict(model=name, suite=suite, fold=fold.name, repricing_weight=original(train, fut)[2],
                               delta_P_day_wanyuan=(on.pred_purchase-off.pred_purchase).mean()/1e6,
                               delta_R_day_wanyuan=(on.pred_redeem-off.pred_redeem).mean()/1e6,
                               max_abs_PR_diff_fen=np.abs(on[cv.PREDICTIONS]-off[cv.PREDICTIONS]).to_numpy().max())
                    if suite != "test":
                        scores = []
                        for frame in (on, off):
                            scored = frame[cv.PREDICTIONS].copy()
                            scored[["true_purchase", "true_redeem"]] = truth.to_numpy()
                            scores.append(_metrics(scored))
                        row.update({f"delta_{k}": scores[0][k]-scores[1][k] for k in SCORES})
                    records.append(row)
    table = pd.DataFrame(records)
    table.to_csv(REPORT/"purchase_repricing_ablation.csv", index=False)
    calm = table[table.fold.isin(["m201408", "test_201409"])]
    assert calm.max_abs_PR_diff_fen.eq(0).all()
    validation = table[table.suite.isin(SUITES)].groupby(["model", "suite"])
    assert (validation[["delta_lin", "delta_composite"]].mean() > 0).all().all()
    return table


def _report(table, audit, replay, ablation, panel, details):
    short = {name: name.split("_")[1].upper() for name in models.MODELS}
    short.update(dict(zip(BASELINES, ["M7", "W35 tier", "W35 city", "W35 comp"])))
    compact = table.rename(index=short)
    parts = [
        "Tianchi 231573 | Round 2B | local fixed-origin validation",
        "Model IDs\n"+"\n".join(f"{label} = {name}" for name, label in short.items()),
        "All suite scores are equal fold means. CV4 includes Apr, May, Jul and Aug. "
        "CV10 counts each origin separately and overlaps CV5. All proxy curves and 45/55 wMAPE use src.metrics. "
        "Composite includes the cosine curve. The model design used these validation diagnostics during "
        "development. September has no observed targets.",
    ]
    def add(title, frame):
        parts.append(title+"\n"+frame.to_string(float_format=lambda v: f"{v:.3f}"))

    best = compact.loc[["B1", "F1", "F2", "F3"], "cv4_lin"].idxmax()
    parts.append(f"{best} leads Round 2B on non-June CV4 linear ({compact.at[best, 'cv4_lin']:.2f}, "
                 f"M7 {compact.at['M7', 'cv4_lin']:.2f}). Its August purchase volume bias was "
                 f"{compact.at[best, 'aug_P_bias_pct']:+.2f}% overall and {compact.at[best, 'aug_weP_bias_pct']:+.2f}% "
                 f"on weekends. August redemption was {compact.at[best, 'aug_R_bias_pct']:+.2f}% and Friday "
                 f"purchase was {compact.at[best, 'aug_friP_bias_pct']:+.2f}%.")
    for suite in ("cv4", "cv5", "cv10"):
        cols = [suite+"_"+k for k in SCORES]
        add(suite.upper(), compact[cols].set_axis(SCORES, axis=1))
    add("August holdout | bias = 100 * (sum(pred)/sum(actual) - 1), WE = Saturday/Sunday",
        compact[[c for c in table if c.startswith("aug_") and "daily" not in c]])
    parts.append("comparison.csv also includes mean daily relative bias for both August targets.")
    add("September | 10,000 CNY/day | wd = official workday, we = Sat/Sun (includes makeup), "
        "off = official day off, Fri = calendar Friday, 10+ = DOM >= 10",
        compact[["P_day", "R_day", "wdP", "wdR", "wdR_10+", "weP", "weR", "offP", "offR", "FriP"]])
    add("September | 10,000 CNY/day | Mid-Autumn mean and individual days",
        compact[[k+s for k in ("mid_autumn", "sep06", "sep07", "sep08") for s in "PR"]])
    add("September | 10,000 CNY/day | makeup Sunday and the two days before National Day",
        compact[[k+s for k in ("sep28", "sep29", "sep30") for s in "PR"]])
    add("B1 share and F3 active-user audit | MAPE in percent | first 30 days for active_30d",
        audit.set_index(["suite", "fold"]))
    ref = details["r2_b1_comp_retail_vs_transfer"][cv.TEST_SPLIT.cutoff_date, cv.TEST_SPLIT.horizon_end]
    aug = panel[panel.report_date.between("2014-08-01", "2014-08-31")]
    mix = pd.DataFrame({"August actual": aug[list(models.COMPONENTS)].mean()/1e6,
                        "September B1": ref[list(models.COMPONENTS)].mean()/1e6})
    add("Component means | 10,000 CNY/day", mix)
    day_group = np.select([aug.dow.eq(4), aug.is_weekend], ["Friday", "Sat/Sun"], default="Mon-Thu")
    actual_mix = aug.groupby(day_group)[["consume_amt", "tftocard_amt", "total_redeem_amt"]].mean()/1e6
    actual_mix["retail_share_pct"] = 100*actual_mix.consume_amt/actual_mix.total_redeem_amt
    add("August observed retail composition | daily means in 10,000 CNY and volume share in percent",
        actual_mix)
    users = details["r2_f3_user_activity_retail_mix"][cv.TEST_SPLIT.cutoff_date, cv.TEST_SPLIT.horizon_end]
    parts.append(f"Active users | August mean {aug.active_users.mean():.1f}, August 31 {aug.active_users.iat[-1]:.0f}, "
                 f"September forecast mean {users.active_users_hat.mean():.1f}, "
                 f"September 30 {users.active_users_hat.iat[-1]:.1f}.")
    group = ablation[ablation.suite.isin(SUITES)].groupby(["model", "suite"])[["delta_lin", "delta_composite"]].mean()
    add("Purchase repricing ablation | enabled minus disabled, equal fold means", group)
    add("Calm-cutoff ablation | absolute maximum daily P/R change in fen",
        ablation[ablation.fold.isin(["m201408", "test_201409"])].pivot(index="model", columns="fold",
                                                                      values="max_abs_PR_diff_fen"))
    parts.append("B1 projects retail per active user, wallet transfers at their recent level and card transfers "
                 "with 500k CNY capping. Purchase channels each use a 200k CNY cap. Capped predictions recover "
                 "the ratio of arithmetic raw/capped sums by day type. B1 reconciles noisy card withdrawals "
                 "to damped balance growth before simulating the confirmation queue, yield credit and closing stock "
                 "in integer fen. The credit amount is estimated at portfolio level with weekday confirmation factors.")
    parts.append("F1 groups historical users by opening balances (zero, up to 5k, up to 50k, and above 50k CNY). "
                 "F2 uses seven static city IDs of users observed in the prefix. Each estimates and restores "
                 "capped flow per member separately and projects cohort membership. Both sum cohorts and constrain "
                 "redemption with the portfolio balance trend. F3 forecasts purchase, retail and transfer per active "
                 "user independently; transfer uses the cutoff account size. All four fit DOW with a 52-day half-life. "
                 "DOM and payday use April-onward evidence, with ridge shrinkage. Special-day analogues are "
                 "normalized against local levels and sparse pre-long-holiday adjustments are shrunk and bounded.")
    parts.append("Only the purchase side adapts to sustained fund-yield changes. The strength depends on the "
                 "trailing 28-day log change in the 7-day rate, with a 2% relative deadband. B1 yield inputs "
                 "also drive the interest ledger. The family has no calendar quarter premium or SHIBOR redemption uplift.")
    worst = audit[audit.suite.eq("cv10") & audit.fold.ne("pooled")].nlargest(1, "share_mape_pct").iloc[0]
    parts.append(f"Largest CV10 share error: {worst.fold}, {worst.share_mape_pct:.2f}% MAPE. "
                 "Exact accounting checks the simulated cash ledger; forecast principal and yield still carry error.")
    parts.append(f"Replay | {len(replay)} model/origin comparisons, max {replay.max_abs_diff_fen.max():.2f} fen. "
                 "Fresh date-filtered raw scanners read temporary poisoned CSV copies. Every observed panel column "
                 "and all 17 non-date raw fields (including user_id and null categories) changed after each origin. "
                 "Canonical split, direct over-wide input, flipped quarter flag and saved OOF were checked. "
                 "Ledger identities include both target sums, opening/closing continuity, pending purchases, "
                 "eligible principal and rounded interest. See the accompanying CSVs for daily paths and fold evidence.")
    (REPORT/"summary_report.txt").write_text("\n\n".join(parts)+"\n", encoding="utf-8")


def main():
    REPORT.mkdir(parents=True, exist_ok=True)
    panel = data.load_daily_panel()
    ledger = models.RawLedger()
    details = _evaluate(panel, ledger)
    audit = _audits(panel, details)
    table = _comparison(panel)
    replay = _replay(panel, details)
    ablation = _repricing_ablation(panel, ledger, details)
    _report(table, audit, replay, ablation, panel, details)
    print(table[["cv4_lin", "cv5_lin", "cv10_lin", "aug_lin", "aug_P_bias_pct", "wdR_10+"]].round(2))
    print(audit[audit.fold == "pooled"].to_string(index=False), flush=True)
    assert audit.loc[(audit.suite == "cv5") & (audit.fold == "pooled"), "share_mape_pct"].item() <= 2.5


if __name__ == "__main__":
    main()
