"""Build the Round 3 holdouts, compare architectures, and publish the verified winner."""

from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import cv, ensemble_round3_final as model, leaderboard
from .data import ROOT, load_daily_panel
from .metrics import CURVES, WEIGHTS, evaluate_predictions
from .run_phase3_ensemble import EXPS, FILES, TRUTH, expected_frame, summarize, write_json
from .run_round2_final import (BACKUP as FIRST, LIVE, M7, PF, PRED, R1_SHA, SIDES, check_bytes,
                               classic_pf, diagnose, digest, load_path, markdown_table, save_csv, save_figure)

NAME = "final_round3_ensemble"
DEST = EXPS / NAME
AUDIT = ROOT / "outputs/final_audit_r3"
SECOND = LIVE.with_name("round2_tc_comp_predict_table_126.1000.csv")
R2_SHA = "586de75c15f153b01e14b959652d8c51f72e82dfb5b59c93aacf3575b8ec1a2c"
REF_SHA = "339989163c3f9b889eb14c0398157f23140683fea545daa9988c872c7cf7aa8d"
HEDGE = model.HEDGE
SCENARIO_A1 = "r2_a1_unbiased_eb_noqend"
BANDS = dict(P_day=(265, 276), R_day=(266, 277), wdR_10plus=(292, 308), weP=(184, 196),
             weR=(198, 214), FriP=(242, 260), mid_autumn_P=(164, 178), mid_autumn_R=(170, 185),
             sep28_P=(230, 260), sep28_R=(268, 302), sep29_P=(335, 370), sep29_R=(330, 360),
             sep30_P=(235, 265), sep30_R=(278, 305))
SCORE_COLS = ("cv4_pow15", "aug_pow15", "regime_worst", "regime_mean", "matched4_mean")
SHORT = {**dict(zip(model.NAMES, [f"R3_M{i}" for i in range(1, 6)])),
         **{n: n.split("_")[1].upper() for n in model.R3}, M7: "M7", HEDGE: "R2_M5", PF: "PF_03"}
REGIMES = (
    ("M1", "hol50", 275, 285, "pow15"), ("M2", "hol50", 285, 285, "pow15"),
    ("M3", "Cat4Real", 278, 282, "pow15"), ("M4", "Cat4Real", 288, 292, "pow15"),
    ("M5", "FlatAug", 256, 251, "pow15"), ("M6", "MildGrow", 268, 268, "pow15"),
    ("M7", "HighP_CalmR", 305, 255, "lin"),
)
# Independent scores from executing r3_special_days_and_stress.py, in M1..M7 order.
CHECKPOINTS = {
    M7: [115.8765815489, 111.3276553496, 121.5053196215, 116.4866806411, 112.9219897733,
         120.1485419974, 114.6118579325],
    HEDGE: [126.4528478321, 124.7467717060, 137.0094342944, 126.8416311751, 137.2345751411,
            141.4753098282, 150.0350810215],
    PF: [132.7885515013, 135.5129464926, 122.1484247291, 121.8742443208, 103.7306809794,
         114.6390907817, 131.4744386785],
}


def preserve():
    if digest(FIRST) != R1_SHA:
        raise ValueError("Incorrect Round 1 backup")
    if not SECOND.exists():
        raw = LIVE.read_bytes()
        if sha256(raw).hexdigest() != R2_SHA:
            raise ValueError("Cannot back up an unrecognized Round 2 submission")
        with SECOND.open("xb") as out:
            out.write(raw)
    if digest(SECOND) != R2_SHA:
        raise ValueError("Incorrect Round 2 backup")
    current = digest(LIVE)
    if current != R2_SHA:
        previous = json.loads((DEST/"metrics.json").read_bytes())
        if previous["submission"]["sha256"] != current:
            raise ValueError("Unrecognized live submission")
    return current


def read_sources(panel):
    calendar = panel.set_index("report_date", drop=False)
    frames = {s: expected_frame(calendar, s) for s in FILES}
    sources, manifest, receipts = {}, {}, {}
    for name in (*model.LEAVES, M7, HEDGE):
        sources[name], manifest[name] = load_path(name, frames)
    check_bytes(FIRST, sources[M7]["sep"])
    check_bytes(SECOND, sources[HEDGE]["sep"])
    for track, members, count in (("a", [model.B1, model.B2, model.B3, model.B4], 9),
                                  ("b", [model.A1, model.A2, model.C1, model.D1], 10)):
        path = EXPS/f"r3_w22{track}_report/cutoff_replays.csv"
        table = pd.read_csv(path)
        if (table.groupby("model").size().to_dict() != dict.fromkeys(members, count)
                or not table[["max_P_diff_fen", "max_R_diff_fen", "max_abs_diff_fen"]].eq(0).all().all()
                or table.duplicated().any()
                or not all(set(g.fold) == {"m201407", "r20140615", "test_201409"}
                           for _, g in table.groupby("model"))):
            raise ValueError(f"Incomplete W22{track} provenance")
        receipts[path.relative_to(ROOT).as_posix()] = {"sha256": digest(path), "zero_diff_rows": len(table)}
    path = EXPS/HEDGE/"weights_audit.json"
    old = json.loads(path.read_bytes())
    if (tuple(old["model_order"]) != model.r2.MODELS or old["model_families"] != model.r2.CATALOG
            or old["excluded_models_weight"] != 0 or tuple(old["target_order"]) != SIDES):
        raise ValueError("Unexpected Round 2 composition")
    if any(n.startswith(("w2_", "w25_", "w3_", "w35_")) or n == M7 for n in model.LEAVES):
        raise ValueError("Ineligible leaf in predictive pool")
    for name in model.r2.MODELS:
        if manifest[name] != old["source_sha256"][name]:
            raise ValueError(f"Round 2 inputs changed: {name}")
    for name, expected in old["pool_verification"]["existing_receipts"].items():
        if digest(ROOT/name) != expected:
            raise ValueError(f"Round 2 replay receipt changed: {name}")
    receipts[path.relative_to(ROOT).as_posix()] = {"sha256": digest(path)}
    return frames, calendar, sources, manifest, receipts, old


def make_scenarios(sources, pf):
    residuals = []
    for fold in ("m201405", "m201407", "m201408"):
        block = sources[M7]["cv5"]
        block = block[block.fold == fold]
        y, yhat = block[TRUTH].to_numpy(), block[PRED].to_numpy()
        residuals.append(y/(yhat*(y.sum(axis=0)/yhat.sum(axis=0))))
    pool = np.vstack(residuals)
    rng = np.random.default_rng(123)
    noise = np.stack([pool[rng.integers(len(pool), size=(400, 30)), t] for t in range(2)], axis=-1)
    a1 = sources[SCENARIO_A1]["sep"][PRED].to_numpy()
    core = sum(w*sources[n]["sep"][PRED].to_numpy() for n, w in zip(model.R3, (.28,.22,.16,.14,.10,.06,.04)))
    shapes = {"hol50": .5*(a1+pf["sep"][PRED].to_numpy()), "Cat4Real": core}
    result = {}
    for label, kind, p, r, curve in REGIMES:
        shape = shapes.get(kind, a1)
        result[label] = shape*(np.array([p,r])*1e6/shape.mean(axis=0))*noise
    return result


def offline(paths):
    row = {}
    for suite in ("cv5", "cv10"):
        per_fold = {f: evaluate_predictions(g) for f, g in paths[suite].groupby("fold")}
        groups = {suite: list(per_fold.values())}
        if suite == "cv5":
            groups.update(cv4=[s for f, s in per_fold.items() if f != "m201406"], aug=[per_fold["m201408"]])
        for label, scores in groups.items():
            for curve in ("lin", "exp", "pow15"):
                row[f"{label}_{curve}"] = np.mean([s[f"total_score_{curve}"] for s in scores])
            row[label+"_pow15_focus"] = sum(w*row[label+"_"+c] for w,c in ((.5,"pow15"),(.25,"lin"),(.25,"exp")))
    return row


def compare(paths, calendar, scenarios):
    records, scores = [], []
    for name, path in paths.items():
        p = path["sep"].set_index("report_date")[PRED]/1e6
        diag = diagnose(calendar, path["sep"])
        diag["weR"] = p.loc[calendar.eval_slice.eq("normal_weekend"), "pred_redeem"].mean()
        for d in (28,29,30):
            diag[f"sep{d}_P"], diag[f"sep{d}_R"] = p.loc[f"2014-09-{d}"]
        failed = [k for k,(lo,hi) in BANDS.items() if not lo <= diag[k] <= hi]
        stress = []
        for regime, kind, level_p, level_r, curve in REGIMES:
            y = scenarios[regime]
            by_side = 30.*CURVES[curve](abs(path["sep"][PRED].to_numpy()-y)/y).mean(axis=1)
            draws = by_side @ WEIGHTS
            stress.append(draws.mean())
            scores.append(dict(model=name, regime=regime, shape=kind, P_level=level_p, R_level=level_r,
                               curve=curve, score=draws.mean(), P_score=by_side[:,0].mean(),
                               R_score=by_side[:,1].mean(), mc_se=draws.std(ddof=1)/20, draws=len(draws)))
        if name in CHECKPOINTS:
            np.testing.assert_allclose(stress, CHECKPOINTS[name], rtol=0, atol=1e-8)
        row = dict(model=name, **offline(path), **diag, regime_mean=np.mean(stress), regime_worst=min(stress),
                   matched4_mean=np.mean(stress[:4]), band_pass_count=len(BANDS)-len(failed),
                   failed_bands="|".join(failed), **{k+"_pass": k not in failed for k in BANDS})
        row["offline_gate"] = min(row[k] for k in SCORE_COLS[:2]) >= 142.5
        row["all_gates"] = row["offline_gate"] and not failed
        row["composite"] = np.mean([row[k] for k in SCORE_COLS])
        records.append(row)
    return pd.DataFrame(records).set_index("model"), pd.DataFrame(scores)


def select(comp):
    candidates = comp.loc[list(model.NAMES)]
    eligible = candidates[candidates.offline_gate]
    if eligible.empty:
        raise ValueError("No candidate passes both mandatory offline gates")
    return eligible.sort_values(["band_pass_count", "composite", "model"],
                                ascending=[False, False, True]).index[0]


def evaluate(panel):
    frames, calendar, sources, manifest, receipts, old = read_sources(panel)
    inputs = {s: np.stack([sources[n][s][PRED].to_numpy() for n in model.LEAVES], axis=1) for s in FILES}
    paths, audit = model.evaluate(frames, inputs, calendar, sources[HEDGE], old)
    pf = {s: cv._score_folds(panel, folds, classic_pf)[0] for s,folds in
          (("cv5",cv.CV5_FOLDS),("cv10",cv.CV10_FOLDS))}
    pf["sep"] = cv._forecast(panel, cv.TEST_SPLIT, classic_pf)[["report_date", *PRED]]
    paths.update({n: sources[n] for n in (*model.R3, M7, HEDGE)})
    paths[PF] = pf
    cal = calendar.loc[frames["sep"].report_date]
    comp, stress = compare(paths, cal, make_scenarios(sources, pf))
    return paths, audit, manifest, receipts, cal, comp, stress


SPECIAL_DAYS = {
    4: "中秋前第二个工作日", 5: "中秋前最后一个工作日", 6: "中秋假期首日",
    7: "中秋假期第二日", 8: "中秋节", 9: "中秋后首个工作日",
    28: "国庆前周日调休上班", 29: "国庆前 T−2 周一", 30: "国庆前 T−1 周二、月末",
}
ROUTE_ZH = {"ordinary": "基础权重", "statutory": "法定假日", "makeup_or_long_eve": "调休或长假前夕",
            "short_eve_or_return": "短假前夕或节后复工", "makeup_return": "调休且复工"}
FLAGS = ("is_workday", "is_statutory_holiday", "is_makeup_sun", "is_pre_holiday_workday_1",
         "is_pre_holiday_workday_2", "is_pre_long_holiday_1", "is_pre_long_holiday_2", "is_post_holiday_workday_1")


def family_weights(mapping):
    return {family: np.sum([v for n,v in mapping.items() if model.FAMILY[n] == family], axis=0)
            for family in model.FAMILIES if any(model.FAMILY[n] == family for n in mapping)}


def daily_audits(cal, paths, folds, winner):
    daily = cal[["report_date", "dow", "eval_slice", *FLAGS]].reset_index(drop=True).copy()
    daily["calendar_note"] = daily.report_date.dt.day.map(SPECIAL_DAYS).fillna("")
    daily["calendar_route"] = model.route_labels(cal)
    daily["final_route"] = "ordinary" if winner == model.M1 else daily.calendar_route
    for name, path in paths.items():
        for t, pred in enumerate(PRED):
            daily[SHORT[name]+"_"+SIDES[t]+"_fen"] = path["sep"][pred].to_numpy()
    for side in SIDES:
        daily["final_"+side+"_fen"] = daily[SHORT[winner]+"_"+side+"_fen"]
        daily["delta_"+side+"_10k_CNY"] = (daily["final_"+side+"_fen"] - daily["R2_M5_"+side+"_fen"])/1e6
    for rec in folds["sep"]["test_201409"]["schedules"].values():
        idx = daily.report_date.isin(pd.to_datetime(rec["dates"]))
        for n, label in ((winner,"final"), (model.M2,"R3_M2")):
            fam = {f: v.tolist() for f,v in family_weights(rec["weights"][n]).items()}
            daily.loc[idx, label+"_family_weights_P_R"] = json.dumps(fam, ensure_ascii=False, separators=(",",":"))
    special = daily.loc[daily.report_date.dt.day.isin(SPECIAL_DAYS)].copy()
    if list(special.report_date.dt.day) != list(SPECIAL_DAYS):
        raise ValueError("Missing September calendar dates")
    expected = ["ordinary", "short_eve_or_return", *["statutory"]*3, "short_eve_or_return",
                "makeup_or_long_eve", "ordinary", "makeup_or_long_eve"]
    if special.calendar_route.tolist() != expected:
        raise ValueError("Unexpected September routing")
    return daily, special


def break_series(panel):
    cols = ["category4", "consume_amt"]
    history = panel.set_index("report_date")[cols].loc[:"2014-08-31"]/1e6
    base, late = history.loc["2014-05-01":"2014-08-17"], history.loc["2014-08-25":]
    z = (late.mean()-base.mean())/(base.std(ddof=1)/np.sqrt(7.))
    np.testing.assert_array_equal(z.round(2), [26.13, 7.51])
    historical = panel.set_index("report_date").loc[:"2014-08-31"]
    holidays = historical.loc["2014-04-01":].query("is_statutory_holiday")
    flows = ["category4", "tftobal_amt"]
    ratios = []
    for day, row in holidays.iterrows():
        vicinity = historical.loc[day-pd.Timedelta(days=14):day+pd.Timedelta(days=14)]
        ratios.append(row[flows].astype(float)/vicinity.loc[vicinity.is_workday, flows].mean())
    retention = pd.DataFrame(ratios).mean()
    end_aug = historical.loc["2014-08-18":]
    weekend = end_aug.loc[~end_aug.is_workday,flows].mean()/end_aug.loc[end_aug.is_workday,flows].mean()
    np.testing.assert_array_equal(retention.round(3), [.726,.844])
    np.testing.assert_array_equal(weekend.round(3), [.904,.998])
    path = EXPS/model.B1/"forecast_components.csv"
    ledger = pd.read_csv(path, parse_dates=["report_date"]).query("fold == 'test_201409'").set_index("report_date")
    sep = ledger[cols].loc[pd.date_range("2014-09-01", periods=30)]/1e6
    # The last displayed September period contains only September 29 and 30.
    projected = sep.groupby(sep.index.to_period("W-SUN")).mean()
    projected.index = [min(v.end_time.normalize(), sep.index.max()) for v in projected.index]
    return (history.loc["2014-06-02":].resample("W-SUN").mean(), projected,
            dict(baseline=base.mean().to_dict(), late7=late.mean().to_dict(), z=z.to_dict(),
                 historical_holiday_ratio=retention.to_dict(), late_aug_weekend_ratio=weekend.to_dict(),
                 b1_component_sha256=digest(path)))


def charts(folder, daily, comp, winner, observed, projected, evidence):
    teal, rust, blue, gold = "#006e69", "#be552e", "#4e6493", "#af7918"
    days = daily.report_date.dt.day
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(12, 7.7), layout="constrained")
    lines = ((winner,"Final Round 3",teal,"-"),(HEDGE,"Round 2 (126.10)",rust,"--"),
             (M7,"Round 1 (115.66)",blue,"-."),(PF,"Classic PF (135.51)",gold,":"))
    for ax, side in zip(axes, SIDES):
        for name, label, color, style in lines:
            ax.plot(days, daily[SHORT[name]+"_"+side+"_fen"]/1e6, style, color=color,
                    lw=2.6 if name == winner else 1.8, label=label)
        for lo, hi, color, label in ((5.5,8.5,"#e9d9a8","Mid-Autumn"),(27.5,28.5,"#a9d5d6","Makeup Sunday"),
                                    (28.5,30.5,"#dccde6","Pre-National Day")):
            ax.axvspan(lo, hi, color=color, alpha=.5, lw=0, label=label, zorder=0)
        ax.set(ylabel=f"{side.title()} (10,000 CNY)", xlim=(.5,30.5))
        ax.grid(axis="y", alpha=.2)
    axes[0].legend(loc="lower center", bbox_to_anchor=(.5,1.01), ncol=4, frameon=False)
    axes[-1].set(xticks=[1,3,5,7,9,11,13,15,17,19,21,23,25,27,28,29,30], xlabel="September 2014 day")
    fig.suptitle("September cash-flow forecasts", fontsize=17, weight="bold")
    save_figure(fig, folder/"fig1_r3_vs_r2_r1_sep_forecast.png")

    fig, axes = plt.subplots(1,2,figsize=(13.4,7.15),layout="constrained", gridspec_kw={"width_ratios":[1.12,1]})
    order = [M7,HEDGE,*model.R3,*model.NAMES]
    ax = axes[0]
    y = np.arange(len(order))
    ax.hlines(y, comp.loc[order,"cv4_pow15"], comp.loc[order,"aug_pow15"], color="#cdd5d4", lw=2)
    for col, label, marker, color in (("cv4_pow15","CV4","o",teal),("aug_pow15","August","D",rust)):
        ax.scatter(comp.loc[order,col], y, label=label, marker=marker, color=color, s=34)
    ax.axvline(142.5, lw=1., ls=":", color="#43484b",label="Gate 142.5")
    ax.set(yticks=y, yticklabels=[("Final / " if n==winner else "")+SHORT[n] for n in order], xlabel="Pow15 score")
    ax.set_title("Observed holdouts", loc="left")
    ax.invert_yaxis()
    ax = axes[1]
    baselines = [winner,HEDGE,M7,PF]
    for k,(col,label,color) in enumerate((("regime_mean","Seven-regime mean",teal),
                                         ("matched4_mean","M1–M4 mean",blue),("regime_worst","Worst regime",rust))):
        vals = comp.loc[baselines,col]
        bars = ax.barh(np.arange(4)+(k-1)*.21, vals, height=.19, color=color, label=label)
        ax.bar_label(bars,fmt="%.1f",padding=3,fontsize=8)
    ax.set(yticks=np.arange(4), yticklabels=["Final Round 3","Round 2","Round 1","Classic PF"],
           xlim=(0,comp.loc[baselines,["regime_mean","matched4_mean","regime_worst"]].max().max()*1.14),
           xlabel="30-day proxy score")
    ax.set_title("Simulated September", loc="left")
    ax.invert_yaxis()
    for ax in axes:
        ax.grid(axis="x",alpha=.17)
        ax.legend(loc="upper center",bbox_to_anchor=(.5,-.09),ncol=2,frameon=False,fontsize=9)
    fig.suptitle("Holdout accuracy and scenario robustness",fontsize=17,weight="bold")
    save_figure(fig, folder/"fig2_r3_cv4_pow15_and_regimes.png")

    fig, axes = plt.subplots(1,2,figsize=(13.1,5.9),layout="constrained")
    ax = axes[0]
    for col, label, color in (("category4","Category 4",teal),("consume_amt","Total consumption",blue)):
        ax.plot(observed.index, observed[col], ".-", color=color, label=label+" observed")
        ax.plot(projected.index, projected[col], ".--", color=color, label=label+" B1 forecast")
    ax.axvspan(pd.Timestamp("2014-08-18"),pd.Timestamp("2014-08-31"),color="#efe0b7",alpha=.55,zorder=0)
    ax.set_title("Weekly channel means",loc="left")
    ax.set(ylabel="10,000 CNY per day",xlabel=f"Late August: category 4 +{evidence['z']['category4']:.2f}σ")
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    ax.set_xlim(pd.Timestamp("2014-06-01"), pd.Timestamp("2014-09-30 23:59"))
    ax.legend(loc="upper left",frameon=False,fontsize=9)
    ax = axes[1]
    for offset, side, color in ((-.21,"purchase",teal),(.21,"redeem",rust)):
        ax.bar(days+offset,daily["delta_"+side+"_10k_CNY"],.40,color=color,label=side.title())
    ax.axhline(0,color="#555555",lw=.7)
    ax.set_title("Final Round 3 minus Round 2",loc="left")
    ax.set(xlim=(.3,30.7),xticks=[1,5,10,15,20,25,30],xlabel="September 2014 day",ylabel="Difference (10,000 CNY)")
    ax.legend(loc="best",frameon=False)
    for ax in axes:
        ax.grid(axis="y",alpha=.18)
    fig.suptitle("Late-August retail break and September forecast revisions",fontsize=16,weight="bold")
    save_figure(fig, folder/"fig3_r3_cat4_break_and_daily_deltas.png")


def replay_serialized(audit, frames, paths):
    """Rebuild all 2,415 OOF/deployment pairs from the persisted leaf-weight schedules."""
    leaves = audit["model_order"]
    sources = {n: load_path(n, frames)[0] for n in leaves}
    for suite, frame in frames.items():
        x = np.stack([sources[n][suite][PRED].to_numpy() for n in leaves], axis=1)
        recon = {n: np.full((len(frame),2), np.nan) for n in model.NAMES}
        for fold, record in audit["folds"][suite].items():
            outer = frame.fold.eq(fold) if suite != "sep" else np.ones(len(frame), dtype=bool)
            for schedule in record["schedules"].values():
                rows = outer & frame.report_date.isin(pd.to_datetime(schedule["dates"]))
                for name, weights in schedule["weights"].items():
                    allowed = model.R3 if name in (model.M1,model.M2,model.M3) else (
                        (*model.R3,*model.AUX) if name == model.M4 else leaves)
                    if set(weights)-set(allowed) or np.isfinite(recon[name][rows]).any():
                        raise ValueError("Unexpected leaf or duplicate schedule row")
                    w = np.array([weights.get(n,[0.,0.]) for n in leaves])
                    cap = model.NORMAL if schedule["route"] == "ordinary" or name == model.M1 else model.EVENT
                    model.check_weights(w, cap)
                    recon[name][rows] = (x[rows]*w).sum(axis=1)
        for name in model.NAMES:
            np.testing.assert_allclose(recon[name], paths[name][suite][PRED], atol=1e-6, rtol=0)
        np.testing.assert_allclose(recon[model.M3], .85*recon[model.M2]+.15*x[:,leaves.index(model.A1)],
                                   atol=1e-6, rtol=0)
        np.testing.assert_allclose(recon[model.M5], .85*recon[model.M2]+.15*paths[HEDGE][suite][PRED],
                                   atol=1e-6, rtol=0)


def report(winner, comp, stress, folds, special, evidence, receipt, checksums):
    win, r2 = comp.loc[winner], comp.loc[HEDGE]
    selected = [winner,HEDGE,M7,PF]
    label = SHORT[winner]
    table = markdown_table
    candidate_rows = []
    for name in model.NAMES:
        s = comp.loc[name]
        candidate_rows.append([SHORT[name], *[s[k] for k in SCORE_COLS], s.composite,
                               str(int(s.band_pass_count))+"/14", "通过" if s.offline_gate else "未通过",
                               s.failed_bands.replace("|", "、") or "无"])
    candidates = pd.DataFrame(candidate_rows, columns=["架构","CV4","八月","七情景最低","七情景均分",
                                                        "M1–M4 均分","五项均分","区间","离线门槛","未命中"])
    diagnostics = pd.DataFrame([
        [k, f"{lo}–{hi}", *[comp.at[n,k] for n in selected], "通过" if win[k+"_pass"] else "未通过"]
        for k,(lo,hi) in BANDS.items()], columns=["指标","目标","第三轮","第二轮","第一轮","PF_03","第三轮验收"])
    day_rows = []
    for _, d in special.iterrows():
        def amounts(n):
            return " / ".join(f"{d[SHORT[n]+'_'+side+'_fen']/1e6:.2f}" for side in SIDES)
        day_rows.append([d.report_date.strftime("%m-%d"), d.calendar_note, ROUTE_ZH[d.calendar_route],
                         amounts(winner), amounts(model.M2), amounts(HEDGE), amounts(M7), amounts(PF)])
    days = pd.DataFrame(day_rows, columns=["日期","日历含义","M2 路由","胜者 P / R","M2 P / R",
                                           "第二轮 P / R","第一轮 P / R","PF_03 P / R"])
    stress_table = stress.pivot(index="regime", columns="model", values="score").loc[:,selected].copy()
    stress_table.columns = ["第三轮","第二轮","第一轮","PF_03"]
    stress_table.insert(0,"形状、日均申购 / 赎回、曲线", [f"{s} · {p} / {r} · {c}" for _,s,p,r,c in REGIMES])
    stress_table.index.name = "情景"
    base_table = pd.DataFrame([[SHORT[n],comp.at[n,"cv4_pow15"],comp.at[n,"aug_pow15"],
                                comp.at[n,"cv5_pow15"],comp.at[n,"cv10_pow15"],comp.at[n,"P_day"],
                                comp.at[n,"R_day"]] for n in (*model.R3,*selected)],
                              columns=["模型","CV4","八月","CV5","CV10","九月日均申购","九月日均赎回"])
    hold = pd.DataFrame([[s,f,len(rec["train_folds"]),", ".join(rec["purged_folds"]) or "无"]
                         for s,ff in folds.items() for f,rec in ff.items()],
                        columns=["评估组","外折","训练折数","与留出日期相交、整折剔除"])
    schedules = folds["sep"]["test_201409"]["schedules"]
    family_rows, seen = [], {}
    for rec in schedules.values():
        row = rec["weights"][winner]
        family = family_weights(row)
        key = tuple((k,tuple(v)) for k,v in family.items())
        seen.setdefault(key, []).extend(rec["dates"])
    for group, dates in seen.items():
        date_label = "全月" if len(dates)==30 else "、".join(d[-2:] for d in sorted(dates))
        family_rows.extend([[date_label, k, repr(float(p)), repr(float(r))] for k,(p,r) in group])
    shares = pd.DataFrame(family_rows, columns=["9 月适用日期","家族","申购权重","赎回权重"])
    missing = "、".join(f"{k} 预测值为 {win[k]:.4f}（要求 {BANDS[k][0]}–{BANDS[k][1]}）"
                        for k in BANDS if not win[k+"_pass"]) or "全部命中"
    m1, m2 = comp.loc[model.M1], comp.loc[model.M2]
    differences = stress_table["第三轮"]-stress_table["第二轮"]
    z = evidence["z"]
    return f"""# 天池 231573 第三轮提交审计

最终提交采用 **{label}**（`{winner}`）。CV4 pow15 为 **{win.cv4_pow15:.4f}**，八月为 **{win.aug_pow15:.4f}**，较第二轮分别变化 **{win.cv4_pow15-r2.cv4_pow15:+.4f}**、**{win.aug_pow15-r2.aug_pow15:+.4f}**。九月命中 **{int(win.band_pass_count)}/14** 个区间。{missing}。第三轮线上成绩待评测。历史线上参照由任务提供，第二轮为 126.1000，较第一轮的 115.6586 提高 10.4414 分，Classic PF 为 135.51。

## 五个候选怎样选出胜者

先要求 CV4 和八月的 pow15 均达到 142.5，再按 14 项区间的命中数降序排列，同数时按五项等权均分选择。均分直接使用下表的五个原始分数。比较和选型使用相同的留折月份，因此胜者分数也包含架构选择的影响。

{table(candidates, 4)}

M1 使用八个第三轮模型。M2 与 M1 共用基础权重，节假日增加专家权重。M3 将 M2 和第三轮 A1 按 85% / 15% 混合。M4 将六个指定的第二轮成员加入基础池并执行 M2 的路由。M5 将 M2 和冻结的第二轮 R2_M5 按 85% / 15% 混合。M2 的路由使 CV4 相对 M1 变化 {m2.cv4_pow15-m1.cv4_pow15:+.4f}，五项均分变化 {m2.composite-m1.composite:+.4f}。八月没有触发这些日历条件。

{table(base_table, 3)}

## 九月 14 项区间验收

金额单位均为万元/日，1 万元等于 1,000,000 分。wdR_10plus 取 10 日起的法定工作日，含 28 日。普通周末为 13、14、20、21、27 日，周五取全部四天。中秋取 6–8 日均值。区间在未舍入的预测上检验，边界包含端点。

{table(diagnostics, 3)}

## 中国国情与调休专项审计表

每格依次为申购和赎回。M2 在短假前最后一个工作日及节后复工向 C1、B2、B4 等权组合混入最多 20%。法定假日向 C1、B4、A1 混入最多 25%，周日调休及长假 T−1 向 B1、B4、B2、A1 混入最多 25%。5 月 4 日同时是调休和复工，取两组共有的 B2、B4，最多 20%。9 月 4 日和 29 日均保留基础权重，模型自身的已知日历特征仍能区分 T−2。9 月 28 日使用节前调休规则，9 月 30 日独立执行长假 T−1 规则。最终采用 {label}，其逐日实际路由见 `cn_calendar_special_days_audit.csv` 的 final_route 列。

{table(days)}

W22B 的 C1 在 CV5 法定假日和节前切片上的线性分为 191.969 和 197.101，分别只有 9 天和 3 天。用二季度每个法定假日与其前后各 14 天内工作日均额相比，再对九个日比值取均值，category4 和 tftobal_amt 的留存率分别为 {evidence['historical_holiday_ratio']['category4']:.3f} 和 {evidence['historical_holiday_ratio']['tftobal_amt']:.3f}。8 月 18–31 日的周末 / 工作日比值分别为 {evidence['late_aug_weekend_ratio']['category4']:.3f} 和 {evidence['late_aug_weekend_ratio']['tftobal_amt']:.3f}。这些观测用于解释专家选择。9 月 30 日 C1 单模赎回为 {comp.at[model.C1,"sep30_R"]:.2f}，M2 为 {m2.sep30_R:.2f}，胜者为 {win.sep30_R:.2f}。T−2 与 T−1 的差额是日历下模型给出的预测，九月交易和计息真值尚未公布。

## 权重与留折

目标为逐侧最大化 0.50 × pow15 + 0.25 × lin + 0.25 × exp，各为 30 天尺度分。每个内折等权，折内各日等权。采用与第二轮相同的惩罚尺度，从目标扣除 10 × 权重到均匀先验的平方距离及 4 × KL 相对熵。SLSQP 从均匀和偏向最佳单模的两个可行起点分别求局部最优，保留训练目标较高者。每侧在每个预测日都校验非负、总和为 1、基础家族与单模上限 30%、路由上限 35%。M2 路由同时为 M3 固定 15% 的 A1 权重预留空间。M4 将两条第二轮分层模型合并计入 Balance tier 家族。

下表用可回读的浮点精度列出胜者部署权重。机器审计保留所有架构、所有外折、每个适用日期的底层成员和顺序为申购、赎回的两侧权重。第二轮对冲展开到原始成员，逐日验证冻结预测。九天专项 CSV 还包含胜者和 M2 的完整家族权重。

{table(shares)}

CV5 外折为四至八月的完整自然月（153 个起点与日期组合）。非六月留出折用其他三个非六月折，六月及九月部署用全部四个非六月折。CV10 含十个 30 天窗口（300 个起点与日期组合），凡目标日期有交集，整折剔除。LOFO 可使用时间在留出折之后的无交集训练折。九月部署使用截至八月底已结算的 OOF。路由只读取预知日历。W22A 的 36 行、W22B 的 40 行既有重放记录中，两侧差异均为 0 分。M7 用作历史比较和模拟噪声来源，所有禁用的一轮模型在五个候选的实际预测权重均为 0。

{table(hold)}

## 七情景压力测试

按 `r3_special_days_and_stress.py`（SHA-256 `{REF_SHA}`）重放。M7 五、七、八月 OOF 按各折总量归一化后组成残差池。固定种子 123，申赎独立、有放回抽样，每侧共 400 条 30 天路径，所有候选共用抽样。M1、M2 的形状各半取自第二轮 EB A1 与 Classic PF，并以三条历史线上成绩为参照。M3、M4 使用原脚本固定的七模型 R3_Core 形状。M5–M7 使用第二轮 EB A1 的形状。M1–M4 均分按这四个情景计算。三个历史对照共 21 个原脚本分数已复核，绝对误差低于 1e−8。

{table(stress_table.reset_index(), 3)}

第三轮在 {int((differences>0).sum())}/7 个情景超过第二轮。七情景均分相差 {win.regime_mean-r2.regime_mean:+.3f}，最低分相差 {win.regime_worst-r2.regime_worst:+.3f}。情景 M3、M4 用第三轮成员构造模拟真值，对相似形状有利。七情景最低分取七个模拟均分的最小值。

## 八月底渠道断点

按原始口径，以 5 月 1 日至 8 月 17 日的逐日均值和样本标准差为基准。8 月 25–31 日的七天均值减基准均值，再除以基准日标准差 / √7。category4 从 {evidence['baseline']['category4']:.2f} 升至 {evidence['late7']['category4']:.2f} 万元/日，对应 +{z['category4']:.2f}σ。consume_amt 从 {evidence['baseline']['consume_amt']:.2f} 升至 {evidence['late7']['consume_amt']:.2f}，对应 +{z['consume_amt']:.2f}σ。图三实线为历史观测，虚线为 B1 分项账本的九月预测，最后一段仅含 29、30 日。该标准化差值描述历史变化，九月持续程度仍取决于情景假设。

## 文件验收

官方写入后独立按字节读回，共 {receipt['lines']} 行、{receipt['bytes']} 字节，ASCII 编码、LF 行尾，无表头和索引。日期从 20140901 连续到 20140930，每笔金额为正整数分，与胜者逐日预测的最近偶数舍入一致。申购合计 {receipt['purchase']['sum_fen']:,} 分，赎回合计 {receipt['redeem']['sum_fen']:,} 分。

| 文件 | SHA-256 |
| --- | --- |
| 第一轮提交备份 | `{R1_SHA}` |
| 第二轮提交备份 | `{R2_SHA}` |
| 第三轮提交 | `{receipt['sha256']}` |
{chr(10).join('| '+k+' | `'+v+'` |' for k,v in checksums.items())}

运行入口 `python -m src.run_round3_final` 独立生成两套结果，逐文件比较实验、图表、报告和提交字节，全部一致后发布。排行榜按仓库函数生成并回读校验。三张图均以 200 DPI 输出，保存时逐项检查可见文字边界、图像尺寸及像素内容。

![九月申购与赎回](fig1_r3_vs_r2_r1_sep_forecast.png)

![离线分与七情景](fig2_r3_cv4_pow15_and_regimes.png)

![渠道断点与逐日调整](fig3_r3_cat4_break_and_daily_deltas.png)
"""


def hashes(directory):
    return {p.relative_to(directory).as_posix(): digest(p) for p in sorted(directory.rglob("*")) if p.is_file()}


def stage(directory):
    exp, auditdir = directory/"experiment", directory/"audit"
    exp.mkdir(parents=True)
    auditdir.mkdir()
    panel = load_daily_panel()
    paths, folds, manifest, receipts, cal, comp, stress = evaluate(panel)
    winner = select(comp)
    comp["selected"] = comp.index == winner
    selected = paths[winner]
    daily, special = daily_audits(cal, paths, folds, winner)
    observed, projected, evidence = break_series(panel)
    for suite, filename in FILES.items():
        save_csv(exp/filename, selected[suite])
    frames = {s: expected_frame(panel.set_index("report_date",drop=False),s) for s in FILES}
    for suite, filename in FILES.items():
        saved = pd.read_csv(exp/filename, parse_dates=["report_date"], converters=dict.fromkeys(PRED, float))
        pd.testing.assert_frame_equal(saved, selected[suite], check_dtype=False, check_exact=True)
    sub = cv.write_and_validate_submission(selected["sep"], directory/LIVE.name)
    receipt = check_bytes(sub, selected["sep"])
    meta = dict(architecture=winner, unit="fen", nested_lofo=True, objective="pow15_focus")
    canonical = summarize(NAME, selected["cv5"], selected["cv10"], meta)
    canonical["family"] = "round3_nested_ensemble"
    weights = dict(model_order=model.LEAVES, model_families=model.FAMILY, target_order=SIDES,
                   round3_pool=model.R3, round2_auxiliary_pool=model.AUX, round2_hedge=HEDGE,
                   excluded_models_weight=0., banned_prefixes=["w2_","w25_","w3_","w35_"],
                   banned_ids=[M7], normal_cap=model.NORMAL, routed_cap=model.EVENT, routes=model.ROUTES,
                   l2_points=model.L2, kl_points=model.KL, prior="uniform within fitted pool",
                   source_sha256=manifest, pool_verification=receipts, folds=folds,
                   stress_script_sha256=REF_SHA, stress_regimes=REGIMES, seed=123, draws=400)
    write_json(exp/"weights_audit.json", weights)
    replay_serialized(json.loads((exp/"weights_audit.json").read_bytes()), frames, paths)
    write_json(exp/"summary.json", canonical)
    write_json(exp/"metrics.json", dict(**canonical, winner=winner, selection=comp.loc[winner].to_dict(),
               selection_priority=["offline_gate","band_pass_count","composite"], composite_fields=SCORE_COLS,
               bands_10k_CNY=BANDS, offline_pow15_floor=142.5, channel_evidence=evidence,
               previous_submissions={"round1": R1_SHA, "round2": R2_SHA}, submission=receipt))
    for file, frame in (("r3_meta_comparison.csv",comp.reset_index()), ("regime_stress_test.csv",stress),
                        ("sep_30day_audit.csv",daily), ("cn_calendar_special_days_audit.csv",special)):
        save_csv(exp/file, frame)
    charts(auditdir, daily, comp, winner, observed, projected, evidence)
    checksums = {**hashes(exp), **hashes(auditdir)}
    (auditdir/"r3_audit_report.md").write_text(report(winner,comp,stress,folds,special,evidence,receipt,checksums),
                                              encoding="utf-8", newline="\n")
    return winner, selected["sep"], comp, receipt


def refresh_leaderboard(staging):
    board = leaderboard.build_leaderboard()
    ids = set(model.R3) | {NAME}
    if board.model_id.duplicated().any() or set(board.loc[board.model_id.isin(ids),"model_id"]) != ids:
        raise ValueError("Incomplete or duplicate Round 3 leaderboard entries")
    path = staging/"leaderboard.csv"
    save_csv(path, board)
    pd.testing.assert_frame_equal(pd.read_csv(path), leaderboard.build_leaderboard(), check_dtype=False)
    os.replace(path, EXPS/path.name)
    return len(board)


def run():
    original = preserve()
    with TemporaryDirectory(dir=LIVE.parent,prefix=".w23-") as scratch:
        temp = Path(scratch)
        with threadpool_limits(limits=1):
            first, second = temp/"first", temp/"second"
            winner, forecast, comp, receipt = stage(first)
            stage(second)
        fingerprints = hashes(first)
        if fingerprints != hashes(second):
            raise RuntimeError("Independent full builds differ")
        if digest(LIVE) != original or digest(FIRST) != R1_SHA or digest(SECOND) != R2_SHA:
            raise RuntimeError("Submission or backup changed during staging")
        for label, target in (("experiment",DEST),("audit",AUDIT)):
            target.mkdir(parents=True,exist_ok=True)
            for p in sorted((first/label).iterdir()):
                os.replace(p, target/p.name)
                if digest(target/p.name) != fingerprints[label+"/"+p.name]:
                    raise RuntimeError(f"Publication digest mismatch for {p.name}")
        count = refresh_leaderboard(temp)
        if digest(LIVE) != original:
            raise RuntimeError("Concurrent submission update")
        os.replace(first/LIVE.name, LIVE)
        if (check_bytes(LIVE, forecast) != receipt or digest(FIRST) != R1_SHA or digest(SECOND) != R2_SHA):
            raise RuntimeError("Final submission or backup integrity check failed")
    print(comp.loc[list(model.NAMES),[*SCORE_COLS,"composite","band_pass_count","offline_gate"]].round(5).to_string())
    print(f"{winner} | {len(fingerprints)} staged files reproduced | leaderboard {count} rows")
    print(f"Round 1 SHA-256 {R1_SHA}\nRound 2 SHA-256 {R2_SHA}\nRound 3 SHA-256 {receipt['sha256']}")


if __name__ == "__main__":
    run()
