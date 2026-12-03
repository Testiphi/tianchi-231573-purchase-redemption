"""Independently reconcile the saved W19 submission, OOF results and figures."""

import hashlib
import json
from pathlib import Path
import re
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.metrics import CURVES, WEIGHTS, evaluate_by_slice, evaluate_predictions

ROOT = Path(__file__).resolve().parents[1]
EX = ROOT/"experiments"
MASTER = EX/"final_master_ensemble"
OUT = ROOT/"outputs/final_audit"
PRED = ["pred_purchase", "pred_redeem"]
SIDES = ("purchase", "redeem")
TRUTH = ["true_purchase", "true_redeem"]
ACTUAL = ["total_purchase_amt", "total_redeem_amt"]
FILE = {"cv5": "oof_cv5.csv", "cv10": "oof_cv10.csv", "sep": "test_201409.csv"}
SEP = pd.date_range("2014-09-01", "2014-09-30")
ARCHIVE = "M0_w15_champion"
STRICT = "M0_w15_whole_fold_refit"
BASELINE = "b0_naive_dow_28d"
TEAL, NAVY, GOLD, GREY = "#007D79", "#23395B", "#B45724", "#687786"
FAMILY_LABEL = ["Periodic EB", "Components", "State space", "GBDT", "Spline GAM",
                "Balance tiers", "City cohorts", "Direct metric"]
FAMILY_COLORS = ["#0173B2", "#DE8F05", "#029E73", "#D55E00", "#7756A4", "#A05265", "#568C9D", "#797A33"]


def read_json(path):
    return json.loads(path.read_bytes())


def csv(path, **kwargs):
    return pd.read_csv(path, **kwargs)


def dated(path):
    return csv(path, parse_dates=["report_date"])


def dump_checks(check):
    (OUT/"submission_check.json").write_text(json.dumps(check, ensure_ascii=False, indent=2,
                                            allow_nan=False)+"\n", encoding="utf-8")


def submission_check(test, daily, hist):
    raw = (ROOT/"outputs/tc_comp_predict_table.csv").read_bytes()
    lines = raw.splitlines()
    fields = [r.split(b",") for r in lines]
    syntax = bool(lines) and all(re.fullmatch(rb"^201409(0[1-9]|[12][0-9]|30),[1-9][0-9]*,[1-9][0-9]*$", r)
                                 for r in lines)
    keys = [s[0].decode("ascii", errors="replace") for s in fields]
    template = ROOT/"Purchase Redemption Data/comp_predict_table.csv"
    template_dates = csv(template, header=None, dtype=str).iloc[:, 0].tolist() if template.is_file() else None
    checks = dict(exactly_30_lines=len(lines)==30, pure_ascii=raw.isascii(),
                  lf_only_and_final_lf=raw.endswith(b"\n") and raw.count(b"\n")==30 and b"\r" not in raw,
                  exact_regex_every_line=syntax, no_header_no_index=syntax and all(len(v)==3 for v in fields),
                  no_nan_or_decimal_positive_integer_fen=syntax,
                  exact_ordered_dates=keys==SEP.strftime("%Y%m%d").tolist(),
                  exact_full_template_date_match=(keys==template_dates if template_dates is not None else None),
                  supplied_template_prefix_matches=(bool(template_dates) and keys[:len(template_dates)]==template_dates
                                                    if template_dates is not None else None))
    check = dict(sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw), lines=len(lines), checks=checks,
                 template_dates=template_dates, template_rows=len(template_dates) if template_dates is not None else 0)
    tests = ("exact_match_to_rounded_forecast", "audit_amounts_match", "daily_purchase_in_band",
             "daily_redeem_in_band", "monthly_totals_reconciled", "opening_aum_verified",
             "all_30_daily_balances_reconciled", "ending_aum_in_band")
    checks.update(dict.fromkeys(tests, False))
    if syntax and checks["exact_ordered_dates"] and all(len(x)<20 for row in fields for x in row[1:]):
        official = np.array([[int(x) for x in row[1:]] for row in fields], dtype=np.int64)
        forecast = test[PRED].to_numpy()
        finite = np.isfinite(forecast).all() and (forecast>0).all()
        checks["exact_match_to_rounded_forecast"] = bool(test.report_date.equals(pd.Series(SEP)) and finite
                    and np.array_equal(official, np.rint(forecast)))
        checks["audit_amounts_match"] = (daily.report_date.equals(pd.Series(SEP)) and
                                         np.array_equal(official, daily[["purchase_fen", "redeem_fen"]]))
        for i, side in enumerate(SIDES):
            checks["daily_"+side+"_in_band"] = bool(((official[:, i]>=100_000_000)&
                                                      (official[:, i]<=500_000_000)).all())
        opening = int(hist.loc["2014-08-31", "tBalance"])
        balance = opening + (official[:, 0]-official[:, 1]).cumsum()
        totals = official.sum(axis=0)
        checks.update(monthly_totals_reconciled=bool(np.array_equal(totals, daily[["purchase_fen", "redeem_fen"]].sum())
                      and balance[-1]==opening+totals[0]-totals[1]),
                      opening_aum_verified=opening==20_098_150_321 and bool(daily.aug31_actual_aum_fen.eq(opening).all()),
                      all_30_daily_balances_reconciled=np.array_equal(balance, daily.implied_tBalance_fen),
                      ending_aum_in_band=bool(1.75e10<=balance[-1]<=2.25e10))
        check.update(purchase_total_fen=int(totals[0]), redeem_total_fen=int(totals[1]),
                     net_total_fen=int(totals[0]-totals[1]), opening_aum_fen=opening,
                     ending_aum_fen=int(balance[-1]), daily_min_fen=official.min(axis=0).tolist(),
                     daily_max_fen=official.max(axis=0).tolist())
        check["per_day"] = [
            dict(report_date=key, purchase_fen=int(p), redeem_fen=int(r), implied_aum_fen=int(balance[i]),
                 exact_forecast_rounding=bool(finite and np.array_equal([p,r],np.rint(forecast[i]))),
                 audit_balance_matches=bool(balance[i]==daily.implied_tBalance_fen.iat[i]),
                 both_amounts_in_band=bool(100e6<=p<=500e6 and 100e6<=r<=500e6))
            for i,(key,(p,r)) in enumerate(zip(keys,official))] if len(test)==len(daily)==30 else []
    check["pass"] = all(v is not False for v in checks.values())
    check["submission_valid"] = all(v is not False for k,v in checks.items() if k!="exact_full_template_date_match")
    dump_checks(check)
    if not check["submission_valid"]:
        raise ValueError(f"Submission verification failed: {checks}")
    return check


def check_metrics(actual, expected):
    for k, v in actual.items():
        np.testing.assert_allclose(v, expected[k], atol=1e-8, rtol=0, err_msg=k)


def reconstruct(trace, name, sources, ix):
    """Independent order-statistic calculation from the exported model nominations."""
    if name.startswith("M7"):
        components = ["M4", "M5", "M6"] if name.endswith("m6") else ["M4", "M5"]
        predictions = [reconstruct(trace, next(k for k in trace if k.startswith(c)), sources, ix)
                       for c in components]
        return np.exp(np.log(predictions).mean(axis=0))
    if name == STRICT:
        values = np.sort(np.stack([np.log(sources[m][ix]) for m in trace[name]], axis=1), axis=1)
        return np.exp((values[:, 2:-2].mean(axis=1)+np.median(values, axis=1))/2)
    prefix = "M1" if name.startswith("M2") else name[:2]
    nomin = trace[next(k for k in trace if k.startswith(prefix))]
    trim = "trim" in name
    result = []
    for t, groups in enumerate(nomin):
        votes = np.stack([np.mean([np.log(sources[m][ix, t]) for m in g], axis=0) for g in groups])
        med = np.median(votes, axis=0)
        k = len(groups)//5
        result.append(np.exp((med+np.sort(votes, axis=0)[k:len(groups)-k].mean(axis=0))/2 if trim else med))
    return np.column_stack(result)


def independent_checks(summary, comparison, hist, day, test):
    manifest = read_json(MASTER/"source_manifest.json")
    traces = read_json(MASTER/"fold_members.json")
    replay = read_json(MASTER/"leakage_replay.json")
    selection = read_json(MASTER/"selection_audit.json")
    verdict = read_json(MASTER/"verification.json")
    families = manifest["paradigms"]
    paths = {d["model_id"]: EX/k for k, d in manifest["models"].items()}
    for k, record in manifest["models"].items():
        for file, digest in record.items():
            if file!="model_id" and hashlib.sha256((EX/k/file).read_bytes()).hexdigest()!=digest:
                raise ValueError(f"Changed source {k}/{file}")
    models = set(sum(families.values(), []))
    for s in traces.values():
        for trace in s.values():
            models.update(trace[STRICT])
    models.update(summary["extra_meta"]["deployment_members"][STRICT])
    scheme_frames = {s: dated(MASTER/FILE[s]) for s in ("cv5", "cv10")}
    champion = summary["extra_meta"]["champion"]
    max_err = 0.
    for s, filename in FILE.items():
        frame = test if s=="sep" else scheme_frames[s]
        keys = ["report_date"] if s=="sep" else ["fold", "report_date"]
        sources = {m: frame[keys].merge(dated(paths[m]/filename), on=keys, how="left",
                    validate="one_to_one")[PRED].to_numpy() for m in models}
        archive = frame[keys].merge(dated(EX/"final_ensemble"/filename), on=keys, validate="one_to_one")[PRED].to_numpy()
        result = {}
        if s=="sep":
            traces_here = {"deployment": summary["extra_meta"]["deployment_members"]}
            groups = {"deployment": np.arange(len(test))}
        else:
            traces_here = traces[s]
            groups = frame.groupby("fold").indices
        for name, row in comparison.iterrows():
            pred = archive.copy() if name==ARCHIVE else np.empty((len(frame), 2))
            if name!=ARCHIVE:
                for fold, ix in groups.items():
                    pred[ix] = reconstruct(traces_here[fold], name, sources, ix)
            result[name] = pred
            if s=="sep":
                cols = [f"sep{d}_{t}_fen" for d in (28, 29, 30) for t in SIDES]
                np.testing.assert_allclose(pred[-3:].ravel(), row[cols].to_numpy(float), rtol=0, atol=.0001)
            else:
                scored = frame.copy()
                scored[PRED] = pred
                fold_scores = {f: evaluate_predictions(scored.iloc[ix]) for f, ix in groups.items()}
                means = pd.DataFrame(fold_scores).mean(axis=1).to_dict()
                check_metrics(means, {k: row[s+"_"+k] for k in means})
                if name==champion:
                    for f, scores in fold_scores.items():
                        check_metrics(scores, summary[s+"_folds"][f])
                    for k, scores in evaluate_by_slice(scored).items():
                        check_metrics(scores, summary[s+"_by_slice"][k])
                    check_metrics(evaluate_predictions(scored), summary[s+"_pooled"])
        max_err = max(max_err, float(abs(frame[PRED].to_numpy()-result[champion]).max()))
        if s=="sep":
            aug = hist.loc["2014-08-01":"2014-08-31"]
            refcal = hist.loc[day.report_date]
            for field in ("dow","eval_slice","holiday_name","is_makeup_workday","is_pre_long_holiday_1",
                          "is_pre_long_holiday_2","is_payday_exact","is_post_holiday_workday_1"):
                np.testing.assert_array_equal(day[field],refcal[field])
            for t, side in enumerate(SIDES):
                reps = []
                for group, members in families.items():
                    rep = np.exp(np.mean([np.log(sources[m][:, t]) for m in members], axis=0))
                    np.testing.assert_allclose(rep, day[group+"_"+side+"_fen"], rtol=0, atol=.0001)
                    reps.append(rep)
                q = np.quantile(reps, [0, .25, .5, .75, 1], axis=0)
                for values, col in zip(q, ("min", "q25", "median", "q75", "max")):
                    np.testing.assert_allclose(values, day[side+"_"+col+"_fen"], atol=.0001, rtol=0)
                np.testing.assert_allclose(100*(q[3]-q[1])/q[2], day[side+"_iqr_pct"])
                dow = aug.groupby("dow")[ACTUAL[t]].mean()
                np.testing.assert_allclose(day[side+"_vs_aug_dow_ratio"], day[side+"_fen"]/day.dow.map(dow))
                np.testing.assert_allclose(day["w15_"+side+"_fen"], archive[:, t])
            continue
        audit = dated(MASTER/f"selection_audit_oof_{s}.csv")
        pd.testing.assert_frame_equal(audit[keys+TRUTH], frame[keys+TRUTH])
        vals = []
        for f, ix in groups.items():
            entry = selection[s][f]
            assert not entry["deployment_inputs_used"]
            assert audit.iloc[ix].selected_strategy.eq(entry["chosen"]).all()
            np.testing.assert_allclose(audit.iloc[ix][PRED], result[entry["chosen"]][ix], rtol=0, atol=.0001)
            vals.append(evaluate_predictions(audit.iloc[ix])["total_score_composite"])
            held = set(frame.report_date.iloc[ix])
            for other, other_frame in scheme_frames.items():
                windows = {k: set(group.report_date) for k, group in other_frame.groupby("fold")}
                blocked = {k for k, days in windows.items() if days & held}
                assert blocked == set(entry["blocked_folds"][other])
                retained = set(windows)-blocked
                inner = entry["inner_splits"][other]
                assert set(inner)==retained
                for inner_fold in retained:
                    allowed = {k for k in retained if not windows[k] & windows[inner_fold]}
                    assert allowed==set(inner[inner_fold]["train_folds"])
                if other==s:
                    assert retained==set(summary["extra_meta"]["outer_purges"][s][f]["train_folds"])
        np.testing.assert_allclose(np.mean(vals), selection[s]["outer_composite"], rtol=0, atol=1e-8)
        np.testing.assert_array_equal(hist.loc[frame.report_date, ACTUAL], frame[TRUTH])
        assert not hist.loc[frame.report_date, "is_pre_long_holiday_1"].any()
    assert max_err<.0001 and len(replay["folds"])==15 and replay["max_abs_change_fen"]==0.
    board = csv(EX/"leaderboard.csv")
    rank = int(np.flatnonzero(board.model_id.eq(MASTER.name))[0])+1
    assert rank==verdict["leaderboard_rank"] and len(board)==verdict["leaderboard_size"]
    return max_err


def style():
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":10, "axes.titlesize":13,
        "axes.titleweight":"bold", "axes.titlelocation":"left", "axes.titlepad":13,
        "axes.labelcolor":NAVY, "text.color":NAVY, "xtick.color":NAVY, "ytick.color":NAVY,
        "axes.spines.top":False, "axes.spines.right":False, "axes.spines.left":False,
        "axes.edgecolor":"#BFCCD2", "axes.axisbelow":True, "legend.frameon":False,
        "figure.facecolor":"white", "axes.facecolor":"white", "savefig.facecolor":"white"})


def grid(ax):
    ax.grid(axis="y", color="#E1E7EA", linewidth=.8)
    ax.tick_params(length=0, pad=6)


def dates_axis(ax):
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.MO, interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))


def save(fig, filename):
    fig.savefig(OUT/filename, dpi=180)
    plt.close(fig)


def progression(summary, single):
    ids = [BASELINE, "a1_eb_periodic_robust", "w2_a1_whale_eb_periodic", "w25_f2_tier_segqend_whale",
           "w3_f2_tier_fastdow_asymq", "w35_a1_eb_half_fb_500k", "w35_f2_tier_prelong_champ",
           "final_ensemble", MASTER.name]
    labels = ["Tier 0\nNaive", "Wave 1\nEB", "Wave 2\nEB", "Wave 2.5\nTiers", "Wave 3\nTiers",
              "Wave 3.5\nEB", "Wave 3.5\nTiers", "W15\nEnsemble", "W19\nMaster"]
    sums = {n: read_json(EX/n/"summary.json") for n in ids}
    fig, (a,b) = plt.subplots(2, 1, figsize=(13, 8.6), layout="constrained")
    fig.suptitle("Forecast validation across model generations", fontsize=19, fontweight="bold")
    for metric, scheme, label, color, marker in (("total_score_lin","cv5","CV5 linear",TEAL,"o"),
            ("total_score_lin","cv10","CV10 linear",GOLD,"s"), ("total_score_composite",None,"AvgComp",NAVY,"D")):
        vals = [sums[n][scheme+"_mean"][metric] if scheme else
                np.mean([sums[n][s+"_mean"][metric] for s in ("cv5","cv10")]) for n in ids]
        a.step(range(len(ids)), vals, where="mid", color=color, alpha=.65)
        a.plot(range(len(ids)), vals, marker, color=color, label=label)
    a.set(xticks=range(len(ids)), xticklabels=labels, ylabel="30-day proxy points")
    a.set_title("A   Saved out-of-fold results")
    a.legend(loc="lower right", ncol=3)
    grid(a)
    slices = ["normal_workday","normal_weekend","statutory_holiday","makeup_workday","pre_holiday_workday",
              "post_holiday_return","month_start_end"]
    x = np.r_[np.arange(5),np.arange(6,13)]
    for model, label, color, shift, mark in ((MASTER.name,"Final master",TEAL,-.17,"D"),
               (single,"Best single (CV5 linear)",GOLD,0,"o"),(BASELINE,"Tier 0",GREY,.17,"s")):
        s = sums[model]
        vals = [v["total_score_lin"] for v in s["cv5_folds"].values()]
        vals += [s["cv5_by_slice"][key]["total_score_lin"] for key in slices]
        b.scatter(x+shift, vals, s=44, color=color, marker=mark, label=label, zorder=3)
    b.axvline(5, color="#C5D1D4")
    labels = ["Apr","May","Jun","Jul","Aug","Workday","Weekend","Holiday","Makeup","Pre-\nholiday",
              "Return","Month\nedges"]
    b.set(xticks=x, xticklabels=labels, ylabel="CV5 linear points")
    b.set_title("B   Calendar-month holdouts and calendar slices")
    b.legend(loc="upper left", ncol=3)
    b.margins(y=.22)
    grid(b)
    save(fig, "01_cv_progression_and_slices.png")


def forecast_chart(history, day):
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(14, 9), layout="constrained")
    fig.suptitle("September cash flows in historical context", fontsize=19, fontweight="bold")
    events = [[(1,"Sep 1 payday",.51),(7,"Mid-Autumn, Sep 6-8",.72),(28,"Sep 28 makeup Sunday",.92)],
              [(9,"Sep 9 return",.66),(29,"Sep 29-30 before National Day",.88)]]
    for t, (side, ax) in enumerate(zip(SIDES, axes)):
        scale = 1e8  # one million yuan in fen
        ax.plot(history.index, history[ACTUAL[t]]/scale, color=GREY, lw=1.5, label="Actual")
        dates = day.report_date
        ax.fill_between(dates, day[side+"_min_fen"]/scale, day[side+"_max_fen"]/scale,
                        color="#DFECEB", label="8-family range")
        ax.fill_between(dates, day[side+"_q25_fen"]/scale, day[side+"_q75_fen"]/scale,
                        color="#9BCFCA", label="8-family IQR")
        ax.plot(dates, day[side+"_fen"]/scale, color=TEAL, lw=2.1, marker=".", label="Final master")
        ax.axvline(pd.Timestamp("2014-08-31"), ls="--", lw=1.1, color=NAVY, label="Aug 31 cutoff")
        ax.axvspan(SEP[5], SEP[7], color="#D8AB5B", alpha=.10)
        ceiling = max(history[ACTUAL[t]].max(), day[side+"_max_fen"].max())/scale
        ax.set(ylim=(0,ceiling*1.32), ylabel="Million RMB")
        ax.set_title(("A   " if t==0 else "B   ")+side.capitalize())
        for d, label, xtext in events[t]:
            ax.annotate(label, (SEP[d-1], day[side+"_fen"].iat[d-1]/scale),
                        xytext=(xtext,.92), textcoords="axes fraction", ha="center", fontsize=9,
                        bbox=dict(facecolor="white", edgecolor="none", pad=1),
                        arrowprops=dict(arrowstyle="-", color="#789398", lw=.9))
        grid(ax)
    axes[0].legend(loc="upper left", ncol=2, fontsize=9)
    dates_axis(axes[-1])
    save(fig, "02_september_2014_forecast_vs_history.png")


def agreement_chart(history, day, families):
    fig = plt.figure(figsize=(14, 9.6), layout="constrained")
    gs = fig.add_gridspec(3,2, height_ratios=[3.2,.5,3.2])
    left, right = fig.add_subplot(gs[0,0]), fig.add_subplot(gs[0,1])
    key = fig.add_subplot(gs[1,:])
    key.axis("off")
    fig.suptitle("Paradigm agreement and the implied balance path", fontsize=19, fontweight="bold")
    selected = day.iloc[[0,4,5,7,8,27,28,29]]
    x = np.arange(len(selected))
    for t, (ax, side) in enumerate(zip((left,right),SIDES)):
        for j, (fam, label, color) in enumerate(zip(families,FAMILY_LABEL,FAMILY_COLORS)):
            ax.scatter(x+(j-3.5)*.075, selected[fam+"_"+side+"_fen"]/1e8, color=color,
                       s=28, marker=("o","s","^","v","P","X","<",">")[j], label=label)
        ax.scatter(x, selected[side+"_fen"]/1e8, color=NAVY, s=60, marker="D", zorder=5,
                   edgecolor="white", linewidth=.7, label="Final master")
        ax.set(xticks=x, xticklabels=selected.report_date.dt.strftime("%d"), xlabel="September day",
               ylabel="Million RMB")
        ax.margins(y=.15)
        ax.set_title("A   Event-day purchases" if t==0 else "Event-day redemptions")
        grid(ax)
    handles, labels = left.get_legend_handles_labels()
    key.legend(handles, labels, loc="center", ncol=5, columnspacing=2, fontsize=9)
    ax = fig.add_subplot(gs[2,:])
    flow = ax.twinx()
    flow.set_zorder(0)
    ax.set_zorder(1)
    ax.patch.set_visible(False)
    net = day.net_flow_fen/1e8
    flow.bar(day.report_date, net, width=.76, color=np.where(net>=0,"#86C5AE","#E2A793"),
             alpha=.72, label="Projected net flow")
    flow.axhline(0, color="#C8D3D5", lw=.7)
    flow.set_ylabel("Daily net flow (million RMB)", labelpad=10)
    flow.set_ylim(-max(abs(net))*1.45,max(abs(net))*1.45)
    ax.plot(history.index, history.tBalance/1e10, color=GREY, label="Observed AUM", lw=1.9)
    ax.plot([history.index[-1], *day.report_date], [history.tBalance.iat[-1]/1e10, *day.implied_tBalance_fen/1e10],
            color=TEAL, label="Implied AUM", lw=2.2)
    ax.axvline(history.index[-1], ls="--", lw=1, color=NAVY)
    ax.set_title("B   Assets under management and projected daily net flow")
    ax.set_ylabel("AUM (100 million RMB)")
    h, l = ax.get_legend_handles_labels()
    hb, lb = flow.get_legend_handles_labels()
    ax.legend(h+hb, l+lb, loc="lower left", ncol=3)
    dates_axis(ax)
    grid(ax)
    save(fig, "03_september_paradigm_agreement_and_aum.png")


def table(headers, rows):
    def format_cell(v):
        if isinstance(v, (float, np.floating)):
            return f"{v:.3f}"
        return str(v).replace("|", "\\|")
    def line(items):
        return "| "+" | ".join(map(format_cell, items))+" |"
    return "\n".join([line(headers), line(["---"]*len(headers)), *(line(row) for row in rows)])


def analogue(hist, day):
    periods = [("Qingming", "2014-04-05","2014-04-08"),("Dragon Boat","2014-05-31","2014-06-03"),
               ("Mid-Autumn forecast","2014-09-06","2014-09-09"),
               ("National Day 2013","2013-09-28","2013-09-30"),("Spring Festival","2014-01-26","2014-01-30"),
               ("National Day forecast","2014-09-28","2014-09-30")]
    projected = day.set_index("report_date")
    rows, ratios = [], {}
    for event, start, end in periods:
        dates = pd.date_range(start,end)
        forecast = start.startswith("2014-09")
        data = (projected.loc[dates, ["purchase_fen","redeem_fen"]] if forecast else hist.loc[dates,ACTUAL])
        amounts = data.to_numpy()/1e6
        # Turnover uses the previous closing AUM, including the projected path in September.
        balance = projected.implied_tBalance_fen if forecast else hist.tBalance
        opening = balance.loc[dates-pd.Timedelta(days=1)].to_numpy()/1e6
        for i, d in enumerate(dates):
            cal = hist.loc[d]
            tag = ("pre-long 1" if cal.is_pre_long_holiday_1 else "pre-long 2" if cal.is_pre_long_holiday_2
                   else cal.eval_slice.replace("_"," "))
            rows.append([event, d.strftime("%Y-%m-%d"),tag,*amounts[i],*(100*amounts[i]/opening[i])])
        ratios[event] = amounts[-1]/(amounts[:-1].mean(axis=0) if len(dates)==4 else amounts[-2])
    def pair(event):
        return " / ".join(f"{v:.2f}x" for v in ratios[event])
    return [table(["Period","Date","Calendar role","P (wan)","R (wan)","P / opening AUM %","R / opening AUM %"],rows),
            f"The first workday versus the three holiday days averaged {pair('Qingming')} for purchase / redemption "
            f"at Qingming and {pair('Dragon Boat')} at Dragon Boat. September projects {pair('Mid-Autumn forecast')}. "
            "The two historical returns bracket both projected rebound ratios. The shared Saturday-to-Monday holiday "
            "and Tuesday reopening give these two episodes the same weekday sequence.",
            f"The last workday versus the previous day was {pair('National Day 2013')} in September 2013, "
            f"{pair('Spring Festival')} in January 2014 and {pair('National Day forecast')} in the September forecast. "
            "The comparable makeup Sundays were September 29 in 2013, January 26 in 2014 and September 28 in the "
            "forecast. September 28, 2013 was an ordinary Saturday. Opening-balance percentages account for "
            "the smaller 2013 fund. January shows a much sharper final-day fall, especially in purchases."]


def report(summary, comparison, day, hist, check, replay_gap):
    meta = summary["extra_meta"]
    winner, single = meta["champion"], meta["best_single"]
    choice = comparison.loc[winner]
    ledger = read_json(MASTER/"selection_audit.json")
    verify = read_json(MASTER/"verification.json")
    gpu = read_json(MASTER/"gpu_micro_ablation.json")
    replay = read_json(MASTER/"leakage_replay.json")
    evidence = csv(EX/"w35_w18a_report/january_backtest.csv")
    paired = csv(MASTER/"paired_significance.csv").query("level=='fold_mean'")
    corr = csv(MASTER/"paradigm_correlations.csv",index_col=0)
    off = corr.where(np.triu(np.ones(corr.shape,dtype=bool),1)).stack()
    schemes = ("cv5","cv10")
    scores, holdouts, combined = [], [], []
    for s in schemes:
        for label, data in (("W19 master",summary),("W15 saved",read_json(EX/"final_ensemble/summary.json")),
                            ("W15 whole-fold",None),("Best CV5 single",read_json(EX/single/"summary.json"))):
            m = data[s+"_mean"] if data else {k: comparison.at[STRICT,s+"_"+k] for k in summary[s+"_mean"]}
            scores.append([label,s.upper(),*[m["total_score_"+c] for c in CURVES],m["total_score_composite"],
                           100*m["w_mape"],m["p_score_lin"],m["r_score_lin"]])
        for target in ("p","r"):
            m = summary[s+"_mean"]
            combined.append([s.upper(),target.upper(),*[m[f"{target}_score_{c}"] for c in CURVES],100*m[target+"_mape"]])
        for f, v in summary[s+"_folds"].items():
            holdouts.append([s.upper(),f,v["total_score_lin"],v["total_score_composite"],100*v["w_mape"],
                             ledger[s][f]["chosen"]])
    outer = {s: ledger[s]["outer_composite"] for s in schemes}
    outer_avg = np.mean(list(outer.values()))
    nmatch = sum(v["chosen"]==winner for s in schemes for v in ledger[s].values() if isinstance(v,dict))
    trace = meta["decision"]
    band = ", ".join(trace["within_physical_band"])
    near = comparison.loc[trace["near"]]
    layer = (sum("w35" in m for g in meta["base_pool"].values() for m in g))
    sections = ["# September 2014 submission audit",
        f"**{winner}** leads the specified fixed candidates with **{choice.AvgComp:.4f} AvgComp**. The repository "
        f"ranks its saved experiment **{verify['leaderboard_rank']} of {verify['leaderboard_size']}** by CV5 linear. "
        f"The independent outer strategy selector achieved **{outer_avg:.4f} AvgComp** and selected the deployed "
        f"architecture in **{nmatch} of 15** holdouts. Its variation across folds limits inference about "
        "which strategy will perform best on unseen September labels.",
        "## Executive scorecard",
        table(["Model","Scheme","Linear","Power 1.5","Power 2","Exp","Cos","Composite","wMAPE %","P linear","R linear"],scores),
        table(["Master","Target","Linear","Power 1.5","Power 2","Exp","Cos","MAPE %"],combined),
        f"The strongest single on the official CV5-linear ordering is `{single}`. The strongest single by AvgComp "
        f"is `{meta['best_single_AvgComp']}`. All scores use 30-day points and 45/55 purchase/redemption weights. "
        "Each fold contributes equally within its scheme. Repository wMAPE is the 45/55 mean of the two target MAPEs.",
        "## Paired changes and uncertainty",
        table(["Comparator","Scheme","Delta composite","95% interval","Delta linear","Delta wMAPE (pp)"],
              [[r.reference,r.scheme.upper(),r.delta_composite,f"[{r.delta_composite_ci_low:.3f}, {r.delta_composite_ci_high:.3f}]",
                r.delta_linear,100*r.delta_wmape] for r in paired.itertuples()]),
        "Intervals use 10,000 paired circular moving-block samples of seven successive calendar days, seed 231573. "
        "Each sampled date carries every forecast origin for that date, with inverse fold-size weights to reproduce "
        "the equal-fold estimand. The joint AvgComp interval resamples both schemes with the same date blocks. "
        "The paired CSV includes each origin/day, unique date, fold and scheme aggregate. "
        "These intervals are conditional on the saved forecasts and candidate set. Both whole-fold W15 intervals "
        "include zero. The CV10 comparison against archived W15 is positive throughout its interval.",
        "## Ensemble comparison and selection",
        f"The inventory covers 78 finite, aligned base models. The requested architecture pool contains 28 members "
        f"in eight families, including {layer} Wave 3.5 members. Family representatives throughout this audit "
        "use the geometric mean of all nominated family members. M3/M4 rank members, cap each family at two and "
        "retain 12. M5/M6 rank members separately per target and score each top-two family blend on the training "
        "rows. M5 retains six families, M6 retains all eight. Daily medians and symmetric trims operate on logs. "
        "The trim removes floor(0.2 × votes) from each end. Both M7 variants equally combine the median components "
        "at the same origin. No September labels enter any fit.",
        table(["Strategy","AvgComp","CV5 comp","CV10 comp","CV5 lin","CV10 lin","CV5 wMAPE %","CV10 wMAPE %",
               "Effective families","Aug CV5 comp","Min CV5 comp","Aug CV10 comp","Min CV10 comp"],
              [[n,r.AvgComp,r.cv5_total_score_composite,r.cv10_total_score_composite,r.cv5_total_score_lin,
                r.cv10_total_score_lin,100*r.cv5_w_mape,100*r.cv10_w_mape,r.effective_paradigms,
                r.cv5_aug_composite,r.cv5_min_composite,r.cv10_aug_composite,r.cv10_min_composite]
                for n,r in comparison.iterrows()]),
        "The underlying comparison CSV includes target-wise values for all five curves, both August folds, "
        "the weakest fold in each scheme and unrounded September 28–30 predictions. The CV10 August origin "
        "holds out August 2–31. Archived W15 is the direct saved comparison. Its original code retained "
        "nonoverlapping rows of neighboring CV10 folds. The second M0 row refits its winning ten-member rule "
        "after dropping each overlapping fold in full. Only this refit enters strategy selection.",
        trace["rule"], f"The near-tie set contained {len(near)} candidates. Those inside both prescribed bands "
        f"were {band}. The two M7 variants form the remaining frontier. The three-way blend has "
        f"{choice.effective_paradigms:.2f} effective families and the highest AvgComp. M3 has the highest "
        "CV5 linear score among the proposals. The official leaderboard ranks only saved experiment summaries.",
        f"Against whole-fold W15, August CV5 linear increases from {comparison.at[STRICT,'cv5_aug_lin']:.3f} "
        f"to {choice.cv5_aug_lin:.3f}. The weakest CV5 composite rises from "
        f"{comparison.at[STRICT,'cv5_min_composite']:.3f} to {choice.cv5_min_composite:.3f}. The weakest CV10 "
        f"composite falls from {comparison.at[STRICT,'cv10_min_composite']:.3f} to {choice.cv10_min_composite:.3f} "
        f"on {choice.cv10_min_fold}. The full-data consensus improves both scheme means across all five curves.",
        "## Outer selection and held-label replay",
        f"For each outer window, both source schemes lose every fold that touches a held date. Each retained fold "
        "in turn becomes an inner holdout and triggers the same whole-fold purge. Candidate rankings use only "
        "these inner OOF scores and training-derived family breadth. September base predictions are withheld "
        "throughout this audit because their training ends in August. The September physical tie-break applies "
        "only to the final deployment decision. The outer window is scored once. Final deployment rankings use "
        "all five CV5 months. This is a leave-origin-out experiment on frozen forecasts; training origins can "
        "lie on either side of a holdout.",
        table(["Scheme","Fixed M7 composite","Outer selector composite","Selector minus M7","Selector minus strict W15"],
              [[s.upper(),choice[s+"_total_score_composite"],outer[s],outer[s]-choice[s+"_total_score_composite"],
                outer[s]-comparison.at[STRICT,s+"_total_score_composite"]] for s in schemes]),
        table(["Scheme","Outer fold","Fixed linear","Fixed composite","Fixed wMAPE %","Training-only choice"],holdouts),
        f"Replacing purchase labels by 7.19 times and redemption labels by 0.13 times in every excluded origin "
        f"of both schemes changed the largest forecast by **{replay['max_abs_change_fen']:.2f} fen** over "
        f"{len(replay['folds'])} fresh replays. All strategy choices and inner score records matched. "
        f"The disk audit independently reconstructed all candidate comparison metrics from the saved member "
        f"nominations. The maximum difference from the stored champion predictions was {replay_gap:.8f} fen.",
        "## Family diversity and GPU micro ablation",
        f"Pearson correlations use signed log forecast/actual residuals for purchase and redemption on 153 "
        f"unique CV5 dates (306 target-day pairs). Off-diagonal correlations range from {off.min():.3f} "
        f"({', '.join(off.idxmin())}) to {off.max():.3f} ({', '.join(off.idxmax())}); the median is "
        f"{off.median():.3f}. Common shocks therefore persist across all eight architectures.",
        table(["Family",*[g[:2] for g in corr]],[[g,*r] for g,r in corr.iterrows()]),
        table(["Same consensus","8 families","+ GPU micro","Delta composite"],
              [[s.upper(),*[gpu["schemes"][s][winner][k] for k in ("eight","with_micro","delta")]] for s in schemes]),
        f"Adding the user-horizon CUDA XGBoost as a ninth family changes champion AvgComp by "
        f"{gpu['AvgComp_delta'][winner]:+.4f}. The saved ablation gives the paired result for every rule.",
        "## September cash flows",
        f"September totals are **{check['purchase_total_fen']/1e6:,.2f} wan RMB** purchased and "
        f"**{check['redeem_total_fen']/1e6:,.2f} wan RMB** redeemed, for net flow of "
        f"**{check['net_total_fen']/1e6:,.2f} wan RMB**. Starting from August 31 actual AUM of "
        f"{check['opening_aum_fen']:,} fen gives an implied September 30 balance of "
        f"**{check['ending_aum_fen']:,} fen**. Each balance adds the published integer net flow. "
        "One wan is 10,000 RMB. One yi is 100 million RMB. Each IQR is (Q75 − Q25) / family median.",
        table(["Date","Day","Calendar tag","Purchase (wan)","Redeem (wan)","Net (wan)","AUM (yi)","P IQR %","R IQR %"],
              [[r.report_date.date(),r.weekday,r.tag,r.purchase_fen/1e6,r.redeem_fen/1e6,r.net_flow_fen/1e6,
                f"{r.implied_tBalance_fen/1e10:.6f}",r.purchase_iqr_pct,r.redeem_iqr_pct] for r in day.itertuples()]),
        "## Holiday analogues and September 28–30",
        *analogue(hist,day),
        table(["Strategy","Sep 28 P / R (fen)","Sep 29 P / R (fen)","Sep 30 P / R (fen)"],
              [[n,*[f"{round(r[f'sep{d}_purchase_fen']):,} / {round(r[f'sep{d}_redeem_fen']):,}" for d in (28,29,30)]]
               for n,r in comparison.iterrows()]),
        "Neither CV scheme contains a pre-long-holiday day at offset one. January 30 supplies one causal "
        "backtest across five model constructions with the same realized targets. Its absolute-error improvements "
        "are percentage-point reductions in APE, with limited evidence for transfer to National Day.",
        table(["January 30 model","Target","Before APE %","After APE %","Reduction (pp)"],
              [[r.model,r.side,r.before_ape_pct,r.after_ape_pct,r.reduction_pp] for r in evidence.itertuples()]),
        table(["Family predecessor / successor","Sep 30 prior R (wan)","Sep 30 W3.5 R (wan)"],
              [[old+" / "+new,verify["individual_sep30_fen"][old][1]/1e6,verify["individual_sep30_fen"][new][1]/1e6]
               for old,new in verify["holiday_swaps"].items()]),
        table(["Sep 30 sensitivity","Original P / R (wan)","Four replacements P / R (wan)"],
              [[n,*( " / ".join(f"{v/1e6:.3f}" for v in r[key]) for key in ("unmodified_fen","substituted_fen"))]
               for n,r in verify["holiday_counterfactual"].items() if n.startswith("M5") or n==winner]),
        f"The counterfactual replaces the four Wave 2.5 predictions only on the flagged date, "
        f"{', '.join(verify['substitution_dates'])}. It brings ordinary M5 into the requested bands. The chosen "
        "M7 forecast already lies inside both bands. Every submitted day uses the same blend. On September 30 "
        f"the eight-family redemption IQR is {day.redeem_iqr_pct.iat[-1]:.2f}% of its median. This is the "
        "largest redemption disagreement of the month.",
        "## Submission integrity",
        table(["Check","Result"],[[k.replace("_"," "), "PASS" if v else "N/A" if v is None else "FAIL"]
                                  for k,v in check["checks"].items()]),
        f"The supplied example contains {check['template_rows']} dates. A full 30-row comparison with this "
        f"example returns {('PASS' if check['checks']['exact_full_template_date_match'] else 'FAIL')}. "
        "Every available example date matches in order. All 30 official dates independently match the "
        f"September calendar. The exact file contains {check['bytes']} bytes. SHA-256 `{check['sha256']}`.",
        "![Out-of-fold scores and calendar slices](01_cv_progression_and_slices.png)",
        "![September forecasts and historical flows](02_september_2014_forecast_vs_history.png)",
        "![Agreement by family and implied balances](03_september_paradigm_agreement_and_aum.png)"]
    (OUT/"final_audit_report.md").write_text("\n\n".join(sections)+"\n",encoding="utf-8")


def main():
    OUT.mkdir(exist_ok=True)
    test = dated(MASTER/FILE["sep"])
    day = dated(MASTER/"september_day_by_day_audit.csv")
    hist = dated(ROOT/"outputs/cache/daily_panel.csv").set_index("report_date")
    summary = read_json(MASTER/"summary.json")
    comparison = csv(MASTER/"strategy_comparison.csv",index_col="strategy")
    check = submission_check(test, day, hist)
    gap = independent_checks(summary, comparison, hist, day, test)
    hist_slice = hist.loc["2014-07-01":"2014-08-31"]
    assert len(hist_slice)==62
    style()
    progression(summary,summary["extra_meta"]["best_single"])
    forecast_chart(hist_slice,day)
    agreement_chart(hist_slice,day,summary["extra_meta"]["base_pool"])
    report(summary,comparison,day,hist,check,gap)
    print(f"{len(day)} days verified. SHA-256 {check['sha256']}. Reconstructed master max error {gap:.8f} fen.")


if __name__=="__main__":
    main()
