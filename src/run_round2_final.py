"""Rebuild the Round 2 experiment and promote only a fully eligible forecast."""

from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from threadpoolctl import threadpool_limits

from . import cv, ensemble_round2_final as model, leaderboard
from .data import ROOT, TARGETS, load_daily_panel, make_causal_split
from .metrics import CURVES, WEIGHTS, evaluate_predictions
from .run_phase3_ensemble import EXPS, FILES, TRUTH, expected_frame, summarize, with_preds, write_json


NAME = "final_round2_ensemble"
DEST = EXPS / NAME
AUDIT = ROOT / "outputs/final_audit_r2"
LIVE = ROOT / "outputs/tc_comp_predict_table.csv"
BACKUP = LIVE.with_name("round1_tc_comp_predict_table_115.6586.csv")
R1_SHA = "dd2629db55605403a79408e42d8b26f6e9fb5f35c2f1a5c24274509f86fa069c"
M7 = "final_master_ensemble"
PF = "PF_03"
PRED = cv.PREDICTIONS
SIDES = ("purchase", "redeem")
BANDS = dict(P_day=(253, 260), R_day=(248, 256), wdR_10plus=(275, 288),
             weP=(173, 182), FriP=(232, 244), mid_autumn_P=(152, 164),
             mid_autumn_R=(152, 164), sep29_R=(330, 355), sep30_P=(226, 245),
             sep30_R=(260, 290))
SELECTABLE = (model.M4, *model.RATIOS)
W20D = "W20D_fixed_T1"
W20ABC = "W20ABC_fixed_T5"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def preserve_round1():
    if not BACKUP.exists():
        raw = LIVE.read_bytes()
        if sha256(raw).hexdigest() != R1_SHA:
            raise ValueError("Current submission does not match the registered Round 1 digest")
        with BACKUP.open("xb") as out:
            out.write(raw)
    if digest(BACKUP) != R1_SHA:
        raise ValueError("Round 1 backup digest mismatch")


def check_bytes(path, forecast):
    raw = path.read_bytes()
    rows = raw.split(b"\n")
    if len(rows) != 31 or rows[-1] or not raw.isascii():
        raise ValueError("Submission needs 30 ASCII lines terminated by LF")
    amounts = []
    for day, line in enumerate(rows[:-1], 1):
        if not re.fullmatch(rb"201409[0-9]{2},[1-9][0-9]*,[1-9][0-9]*", line):
            raise ValueError(f"Invalid submission fields on line {day}")
        date, p, r = map(int, line.split(b","))
        if date != 20140900+day or max(p, r) > 2**63-1:
            raise ValueError(f"Invalid date or overflow on line {day}")
        amounts.append([p, r])
    expected = forecast.set_index("report_date").loc[pd.date_range("2014-09-01", periods=30), PRED]
    np.testing.assert_array_equal(amounts, np.rint(expected.to_numpy()))
    stats = {}
    for side, col in zip(SIDES, zip(*amounts)):
        stats[side] = dict(min_fen=min(col), max_fen=max(col), sum_fen=sum(col))
    return dict(sha256=sha256(raw).hexdigest(), bytes=len(raw), lines=30, **stats)


def load_path(name, frames):
    directory = EXPS / name
    paths = {}
    manifest = {}
    for key, filename in FILES.items():
        raw = (directory / filename).read_bytes()
        manifest[filename] = sha256(raw).hexdigest()
        table = pd.read_csv(BytesIO(raw), parse_dates=["report_date"], converters=dict.fromkeys(PRED, float))
        reference = frames[key]
        keys = ["report_date"] if key == "sep" else ["fold", "report_date"]
        if len(table) != len(reference):
            raise ValueError(f"Incomplete {name}/{filename}")
        table = reference[keys].merge(table, on=keys, how="left", validate="one_to_one")
        pd.testing.assert_frame_equal(table[reference.columns], reference, check_dtype=False,
                                      check_exact=True, obj=f"{name}/{filename}")
        paths[key] = with_preds(reference, table[PRED].to_numpy())
    return paths, manifest


def verify_pool(panel, sources):
    """Check W20 receipts and replay the three legacy callbacks against both flag values."""
    from .models import family_c_stat_ts as ts, family_f_user_cohort as cohort
    from .models import r2_macro_periodic, r2_ts_gbdt_neural
    from .run_family_f import _read_ledger
    flag = "is_quarter_end_month"
    for allowlist in (r2_macro_periodic.CAL, r2_ts_gbdt_neural.CAL):
        if flag in allowlist or "month" in allowlist:
            raise ValueError("Unexpected future quarter or month in feature list")
    receipts = {}
    for track, names, filename, fields in (
        ("a", model.MODELS[7:11], "cutoff_replays.csv", ["saved_max_abs_diff_fen", "cv_max_abs_diff_fen"]),
        ("b", model.MODELS[11:15], "post_cutoff_perturbation.csv", ["quarter_flag_flip_max_diff_fen", "max_abs_diff_fen"]),
        ("c", model.MODELS[15:19], "cutoff_replays.csv", ["max_abs_diff_fen"]),
        ("d", model.MODELS[:7], "cutoff_replays.csv", ["max_abs_diff_fen"]),
    ):
        path = EXPS / f"r2_w20{track}_report" / filename
        rows = pd.read_csv(path)
        if set(rows.model) != set(names) or not rows[fields].eq(0).all().all():
            raise ValueError(f"Failed W20{track} replay provenance")
        for name in names:
            evidence = rows.loc[rows.model == name]
            if not {"m201407", "r20140615"}.issubset(evidence.fold):
                raise ValueError(f"Missing replay for {name}")
            if track == "d" and set(evidence.loc[evidence.fold == "test_201409", "entry"]) != {
                    "future_flag_True", "future_flag_False"}:
                raise ValueError(f"Missing future-flag controls for {name}")
        receipts[str(path.relative_to(ROOT))] = digest(path)
    train, future = make_causal_split(panel, *cv.TEST_SPLIT[1:])
    legacy = {}
    for name in model.MODELS[-3:]:
        if name in ts.MODELS:
            callback, kwargs = ts.MODELS[name], {}
        else:
            callback, kwargs = cohort.MODELS[name], {"ledger": _read_ledger()[0]}
        outputs = []
        for setting in (False, True):
            result = callback(train, future.assign(is_quarter_end_month=setting),
                              cv.TEST_SPLIT.cutoff_date, **kwargs)
            np.testing.assert_array_equal(result.report_date, future.report_date)
            outputs.append(result[PRED].to_numpy())
        np.testing.assert_array_equal(*outputs)
        original = sources[name]["sep"][PRED].to_numpy()
        np.testing.assert_allclose(outputs[0], original, rtol=1e-7, atol=1.)
        legacy[name] = dict(future_flag_flip_max_diff_fen=0.,
                            stored_max_diff_fen=float(abs(original-outputs[0]).max()))
    return dict(existing_receipts=receipts, legacy_replays=legacy)


def diagnose(cal, path):
    data = path.set_index("report_date")[PRED].loc[cal.index] / 1e6
    p, r = data.pred_purchase, data.pred_redeem
    mid = cal.dom.between(6, 8)
    return dict(P_day=p.mean(), R_day=r.mean(), wdR_10plus=r[cal.is_workday & (cal.dom >= 10)].mean(),
                weP=p[cal.eval_slice == "normal_weekend"].mean(), FriP=p[cal.dow == 4].mean(),
                mid_autumn_P=p[mid].mean(), mid_autumn_R=r[mid].mean(), sep29_R=r[cal.dom == 29].item(),
                sep30_P=p[cal.dom == 30].item(), sep30_R=r[cal.dom == 30].item())


def steep(scores, target="total"):
    return .5*(scores[target+"_score_exp"] + scores[target+"_score_pow2"])


def cv_scores(paths):
    row = {}
    for key in ("cv5", "cv10"):
        scores = {fold: evaluate_predictions(block) for fold, block in paths[key].groupby("fold")}
        groups = {key: list(scores.values())}
        if key == "cv5":
            groups["cv4"] = [v for k, v in scores.items() if k != "m201406"]
            groups["aug"] = [scores["m201408"]]
        for label, group in groups.items():
            row[label+"_lin"] = np.mean([s["total_score_lin"] for s in group])
            for side, prefix in (("total", ""), ("p", "P_"), ("r", "R_")):
                row[label+"_"+prefix+"steep"] = np.mean([steep(s, side) for s in group])
    return row


REGIMES = (
    ("R1_FlatAug", 256, 251, "holiday", "exp"),
    ("R2_MildGrow", 270, 265, "holiday", "exp"),
    ("R3_HighP_CalmR", 305, 255, "holiday", "lin"),
    ("R4_HighP_MedR", 290, 280, "mild", "pow15"),
    ("R5_ModGrow", 275, 275, "mild", "pow15"),
    ("R6_LowSep", 245, 245, "holiday", "exp"),
    ("R7_ModQend", 275, 295, "mild", "pow15"),
)
REFERENCE_SHA = "88eebda34ac13cd3db498615790d95ce995a5f75c54c94fd75d3e6fad28d6523"
# Independent checkpoints from executing r2_track_stress_test.py, in regime order.
REFERENCE_SCORES = {
    M7: [101.34278861, 106.09857510, 114.61185793, 107.07613307, 113.02801902, 96.20826031, 118.21990356],
    PF: [92.87644878, 102.60424247, 131.47443868, 135.74718661, 131.15562391, 85.22562334, 131.34453238],
    W20D: [124.50696980, 122.41096980, 142.78245389, 115.16503136, 123.96856765, 120.42798080, 112.17450230],
    W20ABC: [119.69377592, 130.42812280, 156.59916769, 129.54372148, 131.68044984, 110.72369422, 123.62900136],
}


def classic_pf(train, future, cutoff):
    """PF_03 from the original stress script, including its known-calendar DOM denominator."""
    train = train.loc[train.report_date.between("2014-03-01", cutoff)]
    cal = pd.concat([train[["dow", "dom"]], future[["dow", "dom"]]], ignore_index=True)
    result = future[["report_date"]].copy()
    for target, pred in zip(TARGETS, PRED):
        overall = train[target].mean()
        weekday = train.groupby("dow")[target].mean() / overall
        denominator = cal.dow.map(weekday).groupby(cal.dom).mean()
        dom_base = train.groupby("dom")[target].mean() / denominator
        result[pred] = future.dom.map(dom_base).fillna(overall) * future.dow.map(weekday)
    return result


def historical_tracks(frames, inputs):
    # T1 and T5 use the recovered script's original fixed model shares.
    tracks = {W20D: {0: .18, 1: .28, 2: .20, 3: .14, 4: .12, 5: .08},
              W20ABC: {7: .20, 9: .25, 10: .10, 12: .25, 11: .10, 15: .10}}
    return {name: {s: with_preds(frame, sum(w*inputs[s][:, i] for i, w in mix.items()))
                   for s, frame in frames.items()} for name, mix in tracks.items()}


def scenario_paths(m7, a1, pf):
    """Exact upstream Monte Carlo: normalize within fold, independent target resamples."""
    residuals = []
    for fold in ("m201405", "m201407", "m201408"):
        rows = m7["cv5"].loc[m7["cv5"].fold == fold]
        y, yhat = rows[TRUTH].to_numpy(), rows[PRED].to_numpy()
        residuals.append(y / (yhat * (y.sum(axis=0)/yhat.sum(axis=0))))
    pool = np.concatenate(residuals)
    rng = np.random.default_rng(123)
    noise = np.stack([pool[rng.integers(len(pool), size=(400, 30)), t] for t in range(2)], axis=-1)
    shape = a1["sep"][PRED].to_numpy()
    mild = .5*(shape + pf["sep"][PRED].to_numpy())
    scenarios = {}
    for name, p, r, kind, curve in REGIMES:
        template = shape if kind == "holiday" else mild
        truth = template * (np.array([p, r])*1e6/template.mean(axis=0)) * noise
        scenarios[name] = (truth, curve)
    return scenarios


def compare(predictions, cal, regimes):
    rows, stress = [], []
    for name, paths in predictions.items():
        sep = paths["sep"]
        diag = diagnose(cal, sep)
        failures = [key for key, (lo, hi) in BANDS.items() if not lo <= diag[key] <= hi]
        scores = []
        for regime, (truth, curve) in regimes.items():
            errors = abs(sep[PRED].to_numpy() - truth) / truth
            by_draw = 30.*CURVES[curve](errors).mean(axis=1)
            draws = by_draw @ WEIGHTS
            score = draws.mean()
            scores.append(score)
            stress.append(dict(model=name, regime=regime, curve=curve, score=score,
                               purchase_score=by_draw[:, 0].mean(), redeem_score=by_draw[:, 1].mean(),
                               monte_carlo_se=draws.std(ddof=1)/np.sqrt(len(draws)), draws=len(draws)))
        if name in REFERENCE_SCORES:
            np.testing.assert_allclose(scores, REFERENCE_SCORES[name], rtol=0, atol=1e-7)
        row = dict(model=name, **cv_scores(paths), **diag, regime_mean=np.mean(scores),
                   regime_worst=min(scores), band_pass_count=len(BANDS)-len(failures),
                   failed_bands="|".join(failures), eligible=name in SELECTABLE and not failures)
        row["selection_score"] = np.mean([row[k] for k in ("cv4_steep","aug_steep","regime_worst","regime_mean")])
        august = paths["cv5"].query("fold == 'm201408'").set_index("report_date")
        for key, mask in (("Fri", august.index.day_of_week == 4), ("weekend", august.index.day_of_week >= 5),
                          ("late", august.index.day >= 21)):
            sample = august.loc[mask]
            row[f"aug_{key}_P_bias_pct"] = 100*(sample.pred_purchase.sum()/sample.true_purchase.sum()-1)
        rows.append(row)
    return pd.DataFrame(rows).set_index("model"), pd.DataFrame(stress)


def verify_folds(frames, inputs, calendar, predictions, folds):
    """Independently reconstruct the retained origins and all saved numerical paths."""
    for suite, origins in folds.items():
        frame = frames[suite]
        inner = frames["cv5" if suite == "sep" else suite]
        for name, record in origins.items():
            outer = frame.fold.eq(name) if "fold" in frame else np.ones(len(frame), dtype=bool)
            held = set(frame.loc[outer, "report_date"])
            excluded = {f for f, g in inner.groupby("fold") if held.intersection(g.report_date)}
            keep = set(inner.fold) - excluded
            if suite != "cv10":
                keep.discard("m201406")
            if set(record["train_folds"]) != keep or set(record["purged_folds"]) != excluded:
                raise ValueError(f"Incorrect retained origins for {suite}/{name}")
            cal = calendar.loc[frame.loc[outer, "report_date"]]
            event = (cal.is_statutory_holiday | cal.is_pre_holiday_workday_1).to_numpy()
            for architecture, weights in record["weights"].items():
                ordinary, holiday = (np.array(weights[k]) for k in ("ordinary", "holiday"))
                cap = .30 if architecture == model.M2 else model.CAP
                for w in (ordinary, holiday):
                    model.verify_weights(w, cap)
                effective = np.where(event[:, None, None], holiday, ordinary)
                path = (effective*inputs[suite][outer]).sum(axis=1)
                np.testing.assert_allclose(path, predictions[architecture][suite].loc[outer, PRED],
                                           rtol=2e-15, atol=1e-6)


def save_csv(path, frame, index=False):
    frame.to_csv(path, index=index, date_format="%Y-%m-%d", lineterminator="\n", encoding="utf-8")


def daily_audit(cal, predictions, winner):
    table = cal[["report_date", "dow", "eval_slice", "is_workday", "is_statutory_holiday",
                 "is_pre_holiday_workday_1"]].reset_index(drop=True)
    table["holiday_route"] = table.is_statutory_holiday | table.is_pre_holiday_workday_1
    for name, paths in predictions.items():
        for pred in PRED:
            table[f"{name}_{pred}_fen"] = paths["sep"][pred].to_numpy()
    for side, pred in zip(SIDES, PRED):
        table["final_"+pred+"_fen"] = table[f"{winner}_{pred}_fen"]
        table["delta_"+side+"_10k_CNY"] = (table["final_"+pred+"_fen"]-table[f"{M7}_{pred}_fen"])/1e6
    return table


def save_figure(fig, path):
    from matplotlib.text import Text
    fig.set_dpi(200)
    fig.canvas.draw()
    # Matplotlib keeps Text objects for locator ticks outside the view interval.
    # Only inspect ticks which the Axis actually draws.
    inactive = set()
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            lo, hi = sorted(axis.get_view_interval())
            for tick in axis.get_major_ticks():
                if not lo <= tick.get_loc() <= hi:
                    inactive.update((tick.label1, tick.label2))
    renderer = fig.canvas.get_renderer()
    width, height = fig.canvas.get_width_height()
    for artist in fig.findobj(Text):
        if artist in inactive or not artist.get_visible() or not artist.get_text():
            continue
        box = artist.get_window_extent(renderer)
        if box.width and box.height and (box.x0 < -1 or box.y0 < -1 or
                                        box.x1 > width+1 or box.y1 > height+1):
            raise ValueError(f"Figure text outside canvas: {artist.get_text()}")
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)
    with Image.open(path) as png:
        png.load()
        if (png.size != (width, height) or abs(png.info["dpi"][0]-200) > .1
                or png.convert("L").getextrema()[0] >= 220):
            raise ValueError(f"Invalid figure {path.name}")


SHORT = {**dict(zip(model.NAMES, ("M1", "M2", "M3", "M4", "M5", "M6", "M6 asym"))),
         M7: "M7", PF: "PF_03", W20D: "W20D", W20ABC: "W20A/B/C"}


def charts(folder, table, predictions, comparison, winner, folds):
    import warnings
    palette = ["#005c59", "#9d4939", "#576b99", "#ba8124", "#737578"]
    abbreviate = SHORT[winner]
    days = np.arange(1, 31)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titlelocation": "left", "axes.titleweight": "bold",
                         "axes.labelcolor": "#34434a", "text.color": "#20343b", "axes.axisbelow": True})
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*[Gg]lyph.*")
        warnings.filterwarnings("error", message=".*layout.*")
        fig, axes = plt.subplots(2, 1, figsize=(12.6, 8.0), sharex=True, layout="constrained")
        names = (winner, M7, model.M1, model.M2, PF)
        labels = (f"Final Round 2 ({abbreviate})", "Round 1 M7 (115.66)", "M1 Surgical",
                  "M2 Unbiased", "Classic PF (135.51)")
        for j, (ax, pred, side) in enumerate(zip(axes, PRED, ("Purchase", "Redemption"))):
            ax.grid(axis="y", alpha=.19)
            for left, right, shade in [(5.5, 8.5, "#e8dec7"), (27.5, 28.5, "#cee3de"),
                                       (28.5, 30.5, "#ead6d3")]:
                ax.axvspan(left, right, color=shade, alpha=.69, lw=0)
            for idx, (name, label) in enumerate(zip(names, labels)):
                ax.plot(days, predictions[name]["sep"][pred]/1e6, color=palette[idx],
                        lw=2.7 if not idx else 1.4, ls=["-", "--", "-.", ":", "--"][idx],
                        marker="o" if not idx else None, ms=3, label=label, zorder=6-idx)
            ax.set(ylabel="10,000 CNY / day", xlim=(.6, 30.5))
            delta = comparison.loc[winner, list(BANDS)] - comparison.loc[M7, list(BANDS)]
            title = (f"Purchase   |   Friday +{delta.FriP:.1f}, normal weekends +{delta.weP:.1f} (10,000 CNY/day)"
                     if j == 0 else f"Redemption   |   Workdays from Sep 10: {delta.wdR_10plus:+.1f} million fen/day vs M7")
            ax.set_title(title, fontsize=12)
        fig.suptitle("September 2014   /   Round 2 forecast and benchmarks", fontsize=17, weight="bold")
        axes[0].legend(loc="upper center", bbox_to_anchor=(.5, 1.30), ncol=5, frameon=False, fontsize=9)
        axes[1].set(xticks=[1, 3, 6, 8, 10, 12, 15, 19, 22, 26, 28, 30],
                    xlabel="September day    |    Shaded: Mid-Autumn (6-8), makeup Sunday (28), pre-National Day (29-30)")
        save_figure(fig, folder/"fig1_r2_vs_r1_sep_forecast.png")

        fig, axes = plt.subplots(1, 2, figsize=(12.7, 6.1), layout="constrained",
                                 gridspec_kw={"width_ratios": [1.12, 1.]})
        for ax, items, keys, tags, title in (
            (axes[0], [M7, W20D, W20ABC, *model.NAMES], ["cv4_steep", "aug_steep"],
             ["CV4 steep", "August steep"], "Observed holdouts"),
            (axes[1], [winner, M7, PF, model.M1, model.M2], ["regime_mean", "regime_worst"],
             ["Seven-regime mean", "Worst regime"], "Simulated September")):
            y = np.arange(len(items))
            for k, (col, tag) in enumerate(zip(keys, tags)):
                bars = ax.barh(y + (k-.5)*.36, comparison.loc[items, col], .32,
                               color=[palette[0], "#9caaa8"][k], label=tag)
                ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=8)
            ax.set(yticks=y, yticklabels=[("Final / " if v == winner else "") + SHORT[v] for v in items],
                   xlabel="30-day proxy score", xlim=(0, 1.17*comparison.loc[items, keys].max().max()))
            ax.set_title(title, fontsize=13)
            ax.invert_yaxis()
            ax.grid(axis="x", alpha=.18)
            ax.legend(loc="upper center", bbox_to_anchor=(.5, -.10), ncol=2, frameon=False)
        fig.suptitle("Holdout accuracy and seven-regime robustness", fontsize=17, weight="bold")
        save_figure(fig, folder/"fig2_r2_cv4_and_minimax.png")

        record = folds["sep"]["test_201409"]
        weight = record["weights"][winner]
        n = len(record["event_dates"])
        effective = ((30-n)*np.array(weight["ordinary"]) + n*np.array(weight["holiday"]))/30
        shares = model.GROUPS @ effective * 100.
        order = np.argsort(shares.mean(axis=1))[::-1]
        fig, axes = plt.subplots(1, 2, figsize=(13.2, 6.5), layout="constrained")
        y = np.arange(len(order))
        for i, (side, color) in enumerate(zip(("Purchase", "Redemption"), palette[:2])):
            axes[0].barh(y+(i-.5)*.35, shares[order, i], .32, color=color, label=side)
            axes[1].bar(days+(i-.5)*.38, table["delta_"+SIDES[i]+"_10k_CNY"], .38, color=color,
                        label=side)
        axes[0].set(yticks=y, yticklabels=[model.FAMILIES[i] for i in order],
                    xlabel="Average daily weight (%)")
        axes[0].invert_yaxis()
        axes[0].set_title("Effective family weights")
        axes[1].axhline(0, color="#566060", lw=.8)
        axes[1].set(xlabel="September day", ylabel="Change in 10,000 CNY", xticks=[1,5,10,15,20,25,30])
        axes[1].set_title("Daily forecast change vs Round 1")
        for ax in axes:
            ax.grid(axis="x" if ax is axes[0] else "y", alpha=.18)
            ax.legend(loc="upper center", bbox_to_anchor=(.5, -.08), ncol=2, frameon=False)
        fig.suptitle(f"Final Round 2 ({abbreviate})   /   Contributions and revisions", fontsize=17, weight="bold")
        save_figure(fig, folder/"fig3_r2_weights_and_daily_deltas.png")


def markdown_table(frame, digits=3):
    def cell(value):
        return f"{value:.{digits}f}" if isinstance(value, (float, np.floating)) else str(value)
    rows = [frame.columns, ["---"]*len(frame.columns), *frame.itertuples(index=False, name=None)]
    return "\n".join("| " + " | ".join(cell(v) for v in row) + " |" for row in rows)


def report(winner, comp, stress, folds, receipt, panel):
    selected, old, pf = (comp.loc[n] for n in (winner, M7, PF))
    scores = stress.pivot(index="regime", columns="model", values="score")
    wins = scores[winner] > scores[M7]
    diff = scores[winner] - scores[M7]
    m7_delta = selected.wdR_10plus - old.wdR_10plus
    record = folds["sep"]["test_201409"]
    summary = comp.loc[[*model.NAMES, M7, W20D, W20ABC, PF],
                       ["cv4_lin", "cv4_steep", "aug_steep", "aug_R_steep", "cv5_steep", "cv10_steep",
                        "regime_worst", "regime_mean", "selection_score", "band_pass_count"]].copy()
    eligible = comp[comp.eligible].sort_values("selection_score", ascending=False)
    aug = panel[panel.report_date.between("2014-08-01", "2014-08-31")]
    ap, ar = aug[list(TARGETS)].mean()/1e6
    masks = pd.DataFrame([dict(metric=k, lower=a, upper=b, Round1=old[k], Round2=selected[k],
                               difference=selected[k]-old[k]) for k,(a,b) in BANDS.items()])
    architecture_table = comp.loc[list(model.NAMES), list(BANDS)].rename(index=SHORT)
    gains = scores[[winner, M7, PF, model.M1, model.M2]].copy()
    gains["vs_M7"], gains["vs_PF"] = diff, scores[winner]-scores[PF]
    allowed = ", ".join(SHORT[n] for n in eligible.index)
    weight = record["weights"][winner]
    weight_table = pd.DataFrame(np.column_stack((weight["ordinary"], weight["holiday"]))*100,
                               columns=["普通日 P %", "普通日 R %", "路由日 P %", "路由日 R %"])
    weight_table.insert(0, "模型", model.MODELS)
    family_limit = max((model.GROUPS @ np.array(w)).max() for w in weight.values())
    hold = [(k, len(v["train_folds"]), ", ".join(v["purged_folds"])) for k,v in folds["cv10"].items()]
    group = scores.loc[scores.index.str.startswith(("R3_", "R4_", "R5_")), :]
    regimes = pd.DataFrame(REGIMES, columns=["情景", "P 日水平", "R 日水平", "形状", "评分曲线"])
    ranks = comp.loc[list(model.NAMES), ["regime_mean", "regime_worst"]].idxmax()
    schema = "\n".join(
        f"- {label}为 {receipt[side]['min_fen']:,} 至 {receipt[side]['max_fen']:,} 分，"
        f"全月 {receipt[side]['sum_fen']:,} 分。" for label, side in zip(("申购", "赎回"), SIDES))
    return f"""# 天池 231573 第二轮集成审计

选中 **{winner}**。{len(eligible)} 个可选方案通过全部 {len(BANDS)} 项金额检查，综合分由高到低为 {allowed}。胜者 CV4 steep 为 **{selected.cv4_steep:.4f}**，八月为 **{selected.aug_steep:.4f}**，七情景最低分为 **{selected.regime_worst:.4f}**，均分为 **{selected.regime_mean:.4f}**。综合分为 **{selected.selection_score:.4f}**。

## 候选比较

{markdown_table(summary.rename(index=SHORT).rename_axis("模型").reset_index())}

先在 M4、M5、M6、M6 asym 中检查全部未舍入的金额区间，再最大化 CV4 steep、八月 steep、情景最低分、情景均分的等权算术平均。四项使用相同的 30 天分数尺度。八月也计入 CV4，这个规则额外重视最近一个月。最终架构选择使用了这些外折，表中成绩衡量各固定架构的留折表现。既往基础模型设计也参考过这些月份。

七个新架构中，情景均分最高为 {SHORT[ranks.regime_mean]}，情景最低分最高为 {SHORT[ranks.regime_worst]}。胜者八月赎回 steep 为 {selected.aug_R_steep:.3f}，M7 为 {old.aug_R_steep:.3f}，差 {selected.aug_R_steep-old.aug_R_steep:+.3f}。八月申购按总额计算的周五、日历周末、21 日以后偏差依次为 {selected.aug_Fri_P_bias_pct:+.2f}%、{selected.aug_weekend_P_bias_pct:+.2f}%、{selected.aug_late_P_bias_pct:+.2f}%。

## 九月逐项验收

单位均为万元，1 万元等于 1,000,000 分。P、R 分别为申购、赎回。工作日按官方日历，wdR 从 10 日起，weP 取普通周末（13、14、20、21、27 日），FriP 取全部四个周五。中秋区间分别用于 6 至 8 日的申购均值与赎回均值。八月实测日均申购 {ap:.2f} 万元、赎回 {ar:.2f} 万元。

{markdown_table(masks)}

{markdown_table(architecture_table.rename_axis("架构").reset_index(), 2)}

10 日起工作日赎回较 M7 变化 {m7_delta:+.2f} 万元/日，普通周末、周五申购分别变化 {selected.weP-old.weP:+.2f}、{selected.FriP-old.FriP:+.2f} 万元/日。曲线差额包含重新拟合权重、换入候选与节假日路由的共同影响。

## 七情景压力测试

逐项复现上游 W21 的 `r2_track_stress_test.py`（SHA-256 `{REFERENCE_SHA}`），M7、PF_03、固定 W20D（T1）与固定 W20A/B/C（T5）的 28 个情景对照分均匹配到 1e-7。种子 123，申购与赎回独立抽取，每侧 400 × 30 个残差索引，所有候选共享抽样。残差来自 M7 在五月、七月、八月按折总额校正后的实际值与预测值之比。M7 只作为历史残差来源与对照，集成成员来自 22 个白名单模型。

{markdown_table(regimes)}

holiday 使用 A1 九月日形状，mild 使用 A1 和 PF_03 各半，各侧先按表中日均水平重标再乘残差。PF_03 从三月起估计星期因子与日序因子，按原脚本在日序分母中计入已知九月日历。情景分是各曲线 400 次路径得分的均值，最坏分取七个情景均值的最小值。R3 至 R5 是上游指定的三个校准情景。生成机制使用了 A1 形状，模拟排名依赖这个假设。

{markdown_table(gains.rename(columns=SHORT).rename_axis("情景").reset_index())}

胜者在 {int(wins.sum())}/7 个情景超过 M7，R3 至 R5 平均差 {(group[winner]-group[M7]).mean():+.3f} 分。七情景均分相对 M7 为 {selected.regime_mean-old.regime_mean:+.3f} 分，相对 PF_03 为 {selected.regime_mean-pf.regime_mean:+.3f} 分。用户提供的历史线上分为 M7 115.6586、Classic PF 135.51。九月真值未知，第二轮线上成绩待提交后获得。

## 外折与权重

CV5 使用四至八月完整自然月，共 153 条预测。非六月外折各用其余三个非六月折拟合，六月外折和九月部署各用四个非六月折。CV4 与八月均取对应 CV5 外折预测。CV10 的十个 30 天外折各自独立拟合，按起点和目标日期双键保存。每次删除整段与外折有交集的训练折。LOFO 允许使用时间上晚于留出折的其他无交集折；九月部署只使用八月底前已结算的 OOF。

{markdown_table(pd.DataFrame(hold, columns=["CV10 外折", "训练折数", "剔除的相交折"]))}

M1 使用七个手术模型，含 S7。M2 使用其余十五个。M3 使用全池。M4 在全池上将每折总质量按最近训练折截止日至该折截止日衰减，半衰期 60 天。各折内部逐日等权。每侧独立最大化 30 天 steep 减去 10 × 权重到均匀先验的平方距离和 4 × 相对熵。使用两个预定起点求局部最优。家族跨赛道合并，普通日与节日的家族权重上限均为 35%，M2 上限 30%。

M5、M6、M6 asym 逐日使用 M1、M2 已留出的预测。M5 的手术轨权重为 60%/60%，M6 为 50%/50%，M6 asym 为 50%/55%（申购/赎回）。M4 及三种双轨方案在法定节日和节前最后一个工作日，向三条 SARIMAX 路径的等权均值混入最多 25%，以家族总权重 35% 为限。九月生效日期为 {", ".join(record["event_dates"])}。胜者部署后最大单一家族占比为 {100*family_limit:.3f}%。

{markdown_table(weight_table)}

W20A、W20C 检查了未来特征白名单和既有截止日重放记录，W20B、W20D 同时核对了季末标记翻转记录。早期 c2、c4、f3 使用八月底真实截止点分别强制两种未来季末标记，逐日验证相等并核对存档。各次外折成员、日期、普通日及路由权重、来源哈希在 `weights_audit.json`。

## 提交文件

第一轮备份为 `outputs/{BACKUP.name}`，SHA-256 为 `{R1_SHA}`。本轮文件 `outputs/{LIVE.name}` 经官方仓库写入函数及独立逐字节、逐数值验证，共 {receipt['bytes']} 字节，30 行 ASCII，LF 结行，日期连续，金额为正整数分。

{schema}

第二轮 SHA-256 为 `{receipt['sha256']}`。排行榜使用仓库的 summary.json 接口和 build_leaderboard()，要求回读后包含全部 19 个 r2 模型和最终集成。

![九月轨迹](fig1_r2_vs_r1_sep_forecast.png)

![留折与压力测试](fig2_r2_cv4_and_minimax.png)

![家族权重与逐日调整](fig3_r2_weights_and_daily_deltas.png)
"""


def refresh_board():
    refresh = getattr(leaderboard, "refresh_leaderboard", None)
    path = EXPS / "leaderboard.csv"
    if refresh is not None:
        refresh()
    else:
        board = leaderboard.build_leaderboard()
        with TemporaryDirectory(dir=EXPS) as stage:
            temp = Path(stage) / path.name
            save_csv(temp, board)
            temp.replace(path)
    saved = pd.read_csv(path)
    pd.testing.assert_frame_equal(saved, leaderboard.build_leaderboard(), check_dtype=False)
    ids = [*model.MODELS[:19], NAME]
    if saved.model_id.duplicated().any() or len(saved[saved.model_id.isin(ids)]) != 20:
        raise ValueError("Incomplete final leaderboard")
    return len(saved)


def run():
    preserve_round1()
    original = digest(LIVE)
    if original != R1_SHA:
        previous = DEST / "metrics.json"
        if not previous.is_file() or json.loads(previous.read_bytes())["submission"]["sha256"] != original:
            raise ValueError("Live file differs from both registered submissions")
    panel = load_daily_panel()
    calendar = panel.set_index("report_date", drop=False)
    frames = {s: expected_frame(calendar, s) for s in FILES}
    sources, manifest = {}, {}
    for name in (*model.MODELS, M7):
        sources[name], manifest[name] = load_path(name, frames)
    check_bytes(BACKUP, sources[M7]["sep"])
    checks = verify_pool(panel, sources)
    print("Verified Round 1, all source keys, W20 receipts, and three legacy flag replays.", flush=True)
    inputs = {s: np.stack([sources[m][s][PRED].to_numpy() for m in model.MODELS], axis=1) for s in FILES}
    predictions, folds = model.evaluate(frames, inputs, calendar)
    verify_folds(frames, inputs, calendar, predictions, folds)
    cal = calendar.loc[frames["sep"].report_date]
    predictions[M7] = sources[M7]
    predictions[PF] = {s: cv._score_folds(panel, suite, classic_pf)[0] for s,suite in
                       (("cv5", cv.CV5_FOLDS), ("cv10", cv.CV10_FOLDS))}
    predictions[PF]["sep"] = cv._forecast(panel, cv.TEST_SPLIT, classic_pf)[["report_date", *PRED]]
    predictions.update(historical_tracks(frames, inputs))
    regimes = scenario_paths(sources[M7], sources[model.MODELS[7]], predictions[PF])
    comp, stress = compare(predictions, cal, regimes)
    eligible = comp.loc[comp.eligible].sort_values(["selection_score", "model"], ascending=[False, True])
    if eligible.empty:
        AUDIT.mkdir(parents=True, exist_ok=True)
        save_csv(AUDIT/"r2_meta_comparison.csv", comp, index=True)
        save_csv(AUDIT/"regime_stress_test.csv", stress)
        raise ValueError("No architecture meets every diagnostic band. See final_audit_r2 comparisons.")
    winner = eligible.index[0]
    paths = predictions[winner]
    canonical = summarize(NAME, paths["cv5"], paths["cv10"], {"architecture": winner, "unit": "fen"})
    canonical["family"] = "round2_nested_ensemble"
    daily = daily_audit(cal, predictions, winner)
    deploy_weights = dict(model_order=model.MODELS, target_order=SIDES, model_families=model.CATALOG,
                          excluded_models_weight=0., source_sha256=manifest, pool_verification=checks,
                          family_cap=model.CAP, m2_cap=.30, l2_points=model.L2_POINTS,
                          kl_points=model.KL_POINTS, recency_half_life=model.HALF_LIFE,
                          max_routing=model.ROUTING, track_shares=model.RATIOS, folds=folds,
                          stress_script_sha256=REFERENCE_SHA, stress_regimes=REGIMES, seed=123, draws=400)
    with TemporaryDirectory(dir=LIVE.parent, prefix=".w21-") as staging:
        temp = Path(staging)
        experiment, audit = temp/"experiment", temp/"audit"
        experiment.mkdir()
        audit.mkdir()
        submission = cv.write_and_validate_submission(paths["sep"], temp/LIVE.name)
        receipt = check_bytes(submission, paths["sep"])
        for key, file in FILES.items():
            save_csv(experiment/file, paths[key])
        write_json(experiment/"summary.json", canonical)
        write_json(experiment/"metrics.json", {**canonical, "selection": comp.loc[winner].to_dict(),
                                               "bands_10k_CNY": BANDS, "submission": receipt})
        write_json(experiment/"weights_audit.json", deploy_weights)
        save_csv(experiment/"r2_meta_comparison.csv", comp, index=True)
        save_csv(experiment/"sep_30day_audit.csv", daily)
        save_csv(experiment/"regime_stress_test.csv", stress)
        charts(audit, daily, predictions, comp, winner, folds)
        (audit/"r2_audit_report.md").write_text(report(winner, comp, stress, folds, receipt, panel),
                                               encoding="utf-8")
        if digest(LIVE) != original or digest(BACKUP) != R1_SHA:
            raise RuntimeError("Submission changed during this run")
        for source, target in ((experiment, DEST), (audit, AUDIT)):
            target.mkdir(exist_ok=True, parents=True)
            for path in source.iterdir():
                os.replace(path, target/path.name)
        board_rows = refresh_board()
        if digest(LIVE) != original:
            raise RuntimeError("Concurrent submission replacement detected")
        os.replace(submission, LIVE)
    check_bytes(LIVE, paths["sep"])
    print(f"{winner} | leaderboard {board_rows} rows | 19 Round 2 bases + final verified")
    print(comp.loc[list(model.NAMES), ["cv4_steep","aug_steep","regime_worst","regime_mean",
                                      "band_pass_count","selection_score"]].round(4).to_string())
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
