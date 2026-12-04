"""Rebuild the Round 4 experiment twice in independent processes before promotion."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import cv, ensemble_round4_final as model, leaderboard
from .data import ROOT, load_daily_panel
from .metrics import CURVES, WEIGHTS, evaluate_predictions
from .run_phase3_ensemble import EXPS, FILES, TRUTH, expected_frame, summarize, write_json
from .run_round2_final import (LIVE, M7, PRED, SIDES, check_bytes, classic_pf, diagnose,
                               digest, load_path, markdown_table, save_csv, save_figure, steep)
from .run_round3_final import FIRST, R1_SHA, SECOND, R2_SHA, SPECIAL_DAYS, FLAGS, hashes

NAME = "final_round4_ensemble"
DEST = EXPS / NAME
AUDIT = ROOT / "outputs/final_audit_r4"
R2, R3 = "final_round2_ensemble", "final_round3_ensemble"
R3_SHA = "2c9fa21e10991b3b70d8a239d782475481f17f653db20c597acfe5d3eef3bc6f"
THIRD = LIVE.with_name("round3_tc_comp_predict_table_125.0394.csv")
BACKUPS = {M7:(FIRST,R1_SHA), R2:(SECOND,R2_SHA), R3:(THIRD,R3_SHA)}
ONLINE = {M7:115.6586, R2:126.1000, R3:125.0394}
SHORT = {M7:"R1 / M7", R2:"R2 / M5", R3:"R3 / M1",
         **dict(zip(model.NAMES,[f"R4_M{i}" for i in range(1,6)]))}
GATES = dict(cv4_lin=172., cv4_pow15=147., cv4_steep=131., aug_pow15=146.)
BANDS = dict(P_day=(245,252), R_day=(258,267), wdR_10plus=(285,297), weR=(188,200),
             mid_autumn_P=(152,162), mid_autumn_R=(165,176), sep28_P=(208,232), sep28_R=(258,285),
             sep29_P=(328,355), sep29_R=(324,348), sep30_P=(208,232), sep30_R=(272,296))
COMPOSITE = ("cv4_pow15","aug_pow15","world_worst","world_mean","calibrated_mean")
REF_SHA = "e36ce22b993be6106bcde4bae3a5562bfd7007ae71a155fa39e8c4900dfddd05"
WORLDS = (
    ("W1","Exact3Match","mix50",250,280,"pow15"), ("W2","Cat4Outflow","r3",245,275,"pow15"),
    ("W3","Cat4Outflow_Exp","r3",255,280,"exp"), ("W4","HalfCat4","r2",250,265,"pow15"),
    ("W5","FlatAug_Exp","r2",255,255,"exp"), ("W6","Calm_NoBreak","r2",250,250,"pow15"),
    ("W7","MildGrowth","mix50",265,275,"pow15"))
# Read independently from df_w after executing the original r4_asym_test.py.
REFERENCE = {
    M7:[116.151121609778,120.029401405874,111.693433108074,121.666010171986,
        106.354764608643,114.211982058229,115.933049345864],
    R2:[125.229584224767,130.901074593061,117.854905533937,138.858843893984,
        127.197215293332,136.849852480345,131.474781836583],
    R3:[125.974713172808,130.754445807646,122.855041699826,126.943707080319,
        108.969807936515,114.821525911198,131.778558913664]}
RAW = ROOT / "Purchase Redemption Data/user_balance_table.csv"


def preserve():
    for path, expected in ((FIRST,R1_SHA),(SECOND,R2_SHA)):
        if digest(path) != expected:
            raise ValueError(f"Historical backup mismatch: {path.name}")
    if not THIRD.exists():
        if digest(LIVE) != R3_SHA:
            raise ValueError("Live submission is not the verified Round 3 file")
        with THIRD.open("xb") as out:
            out.write(LIVE.read_bytes())
    if digest(THIRD) != R3_SHA:
        raise ValueError("Round 3 backup mismatch")
    live = digest(LIVE)
    if live != R3_SHA and live != json.loads((DEST/"metrics.json").read_bytes())["submission"]["sha256"]:
        raise ValueError("Unrecognized live submission")
    return live


def read_sources(frames):
    historical = json.loads((EXPS/R3/"weights_audit.json").read_bytes())
    prior = json.loads((EXPS/R2/"weights_audit.json").read_bytes())
    prior_receipts = {k.replace("\\","/"):v for k,v in prior["pool_verification"]["existing_receipts"].items()}
    sources, manifest, receipts = {}, {}, {}
    for n in (*model.LEAVES,*BACKUPS):
        sources[n], manifest[n] = load_path(n,frames)
        if n != R3 and manifest[n] != historical["source_sha256"][n]:
            raise ValueError(f"Frozen paths changed for {n}")
        if n in BACKUPS:
            check_bytes(BACKUPS[n][0],sources[n]["sep"])
    for folder, members, expected_rows in (
            ("r2_w20d_report",model.P_POOL,6), ("r3_w22a_report",[model.R_BREAK_POOL[i] for i in (0,1,4,5)],9),
            ("r3_w22b_report",[model.R_BREAK_POOL[i] for i in (2,3)],10)):
        path = EXPS/folder/"cutoff_replays.csv"
        key = path.relative_to(ROOT).as_posix()
        known = (prior_receipts[key] if folder.startswith("r2")
                 else historical["pool_verification"][key]["sha256"])
        table = pd.read_csv(path).loc[lambda t:t.model.isin(members)]
        if (digest(path) != known or table.groupby("model").size().to_dict() != dict.fromkeys(members,expected_rows)
                or not table[["max_P_diff_fen","max_R_diff_fen","max_abs_diff_fen"]].eq(0.).all().all()):
            raise ValueError(f"Invalid perturbation receipt: {key}")
        receipts[key] = dict(sha256=known, verified_rows=len(table), max_abs_diff_fen=0.)
    if any(n.startswith(("w2_","w25_","w3_","w35_")) or n == M7 for n in model.LEAVES):
        raise ValueError("Ineligible predictive leaf")
    return sources, manifest, receipts


def stress_test(paths,panel):
    # The reference script includes the known September calendar in its PF denominator.
    pf = cv._forecast(panel,cv.TEST_SPLIT,classic_pf)[PRED].to_numpy()
    r2, r3 = [paths[n]["sep"][PRED].to_numpy() for n in (R2,R3)]
    shapes = dict(r2=r2,r3=r3,mix50=.5*r2+.5*pf)
    residuals = []
    for fold in ("m201405","m201407","m201408"):
        g = paths[M7]["cv5"].loc[lambda t:t.fold.eq(fold)]
        y, pred = g[TRUTH].to_numpy(), g[PRED].to_numpy()
        residuals.append(y/(pred*(y.sum(axis=0)/pred.sum(axis=0))))
    pool = np.vstack(residuals)
    rng = np.random.default_rng(123)
    noise = np.stack([pool[rng.integers(len(pool),size=(400,30)),j] for j in range(2)],axis=-1)
    records = []
    for world, label, kind, p, r, curve in WORLDS:
        shape = shapes[kind]
        simulated = shape*(np.array([p,r])*1e6/shape.mean(axis=0))*noise
        for name, path in paths.items():
            err = abs(path["sep"][PRED].to_numpy()-simulated)/simulated
            sides = 30.*CURVES[curve](err).mean(axis=1)
            scores = sides @ WEIGHTS
            records.append(dict(world=world,scenario=label,shape=kind,P_level=p,R_level=r,curve=curve,
                                model=name,score=scores.mean(),P_score=sides[:,0].mean(),
                                R_score=sides[:,1].mean(),mc_se=scores.std(ddof=1)/20.,seed=123,draws=400))
    stress = pd.DataFrame(records)
    for name,expected in REFERENCE.items():
        np.testing.assert_allclose(stress.loc[stress.model.eq(name),"score"],expected,rtol=0,atol=1e-9)
    return stress


def metrics_by_fold(per_fold):
    if set(per_fold) != {f.name for f in cv.CV5_FOLDS}:
        raise ValueError("Incomplete canonical calendar fold set")
    four = [s for k,s in per_fold.items() if k != "m201406"]
    return dict(cv4_lin=np.mean([s["total_score_lin"] for s in four]),
                cv4_pow15=np.mean([s["total_score_pow15"] for s in four]),
                cv4_steep=np.mean([steep(s) for s in four]),
                aug_pow15=per_fold["m201408"]["total_score_pow15"])


def compare(paths,cal,stress):
    records = []
    for n,path in paths.items():
        per_fold = {f:evaluate_predictions(g) for f,g in path["cv5"].groupby("fold")}
        offline = metrics_by_fold(per_fold)
        diag = diagnose(cal,path["sep"])
        by_date = path["sep"].set_index("report_date")[PRED]/1e6
        diag["weR"] = by_date.loc[cal.eval_slice.eq("normal_weekend"),PRED[1]].mean()
        for day in (28,29,30):
            diag[f"sep{day}_P"],diag[f"sep{day}_R"] = by_date.loc[f"2014-09-{day}"]
        passed = {k:bool(lo<=diag[k]<=hi) for k,(lo,hi) in BANDS.items()}
        scores = stress.loc[stress.model.eq(n),"score"].to_numpy()
        row = dict(model=n,**offline,**diag,world_worst=min(scores),world_mean=scores.mean(),
                   calibrated_mean=scores[:4].mean(),band_pass_count=sum(passed.values()),
                   failed_bands="|".join(k for k in passed if not passed[k]),
                   offline_gate=all(offline[k]>=v for k,v in GATES.items()),
                   **{k+"_pass":v for k,v in passed.items()})
        for suite in ("cv5","cv10"):
            scores = per_fold if suite == "cv5" else {f:evaluate_predictions(g) for f,g in path[suite].groupby("fold")}
            for metric in ("lin","pow15"):
                row[f"{suite}_{metric}"] = np.mean([s["total_score_"+metric] for s in scores.values()])
        row["composite"] = np.mean([row[k] for k in COMPOSITE])
        records.append(row)
    comparison = pd.DataFrame(records).set_index("model")
    candidates = comparison.loc[list(model.NAMES)].query("offline_gate")
    if candidates.empty:
        raise ValueError("No candidate passes all four mandatory offline gates")
    winner = candidates.sort_values(["band_pass_count","composite","model"],ascending=[False,False,True]).index[0]
    comparison["selected"] = comparison.index == winner
    return comparison,winner


def repository_ranks(summary):
    """Rank against every existing experiment, including models excluded from stacking."""
    population = {}
    for path in sorted(EXPS.glob("*/summary.json")):
        if path.parent.name == NAME:
            continue
        s = json.loads(path.read_bytes())
        population[s["model_id"]] = metrics_by_fold(s["cv5_folds"])
    population[NAME] = metrics_by_fold(summary["cv5_folds"])
    frame = pd.DataFrame(population).T
    return {k:dict(rank=int(frame[k].rank(ascending=False,method="min").at[NAME]),count=len(frame),
                   best_existing=frame.drop(index=NAME)[k].idxmax(),
                   best_existing_score=frame.drop(index=NAME)[k].max()) for k in GATES}


def replay(frames,inputs,paths,folds):
    for suite,frame in frames.items():
        reconstructed = {n:np.full((len(frame),2),np.nan) for n in model.NAMES}
        for fold,record in folds[suite].items():
            mask = frame.fold.eq(fold) if "fold" in frame else np.ones(len(frame),bool)
            for group in record["schedules"].values():
                sel = mask & frame.report_date.isin(pd.to_datetime(group["dates"]))
                for n,weights in group["weights"].items():
                    w = np.array(weights)
                    caps = [model.EVENT if flag and n!=model.M1 else model.NORMAL for flag in
                            (group["purchase_route"], group["redeem_route"]!="base")]
                    model.check_weights(w,np.array(caps))
                    np.testing.assert_allclose(w[6:,1].sum(),record["w_break"][n],atol=1e-12,rtol=0)
                    if np.isfinite(reconstructed[n][sel]).any():
                        raise ValueError("Overlapping weight schedules")
                    reconstructed[n][sel] = (inputs[suite][sel]*w).sum(axis=1)
        for n,values in reconstructed.items():
            np.testing.assert_allclose(values,paths[n][suite][PRED],rtol=0,atol=1e-6,equal_nan=False)


def daily_tables(cal,paths,winner,record):
    daily = cal[["report_date","dow","eval_slice",*FLAGS]].reset_index(drop=True).copy()
    daily["calendar_note"] = daily.report_date.dt.day.map(SPECIAL_DAYS).fillna("")
    for n in (*BACKUPS,winner):
        tag = {M7:"R1",R2:"R2",R3:"R3"}.get(n,"R4")
        for j,side in enumerate(("P","R")):
            daily[f"{tag}_{side}_fen"] = paths[n]["sep"][PRED[j]].to_numpy()
    for k,g in record["schedules"].items():
        sel = daily.report_date.isin(pd.to_datetime(g["dates"]))
        daily.loc[sel,"schedule"] = k if winner!=model.M1 else "0_base"
        for t,side in enumerate(("P","R")):
            daily.loc[sel,side+"_weights"] = json.dumps(dict(zip(model.LEAVES,np.array(g["weights"][winner])[:,t])))
    special = daily[daily.report_date.dt.day.isin(SPECIAL_DAYS)]
    if list(special.report_date.dt.day) != list(SPECIAL_DAYS):
        raise ValueError("Incomplete special-date audit")
    return daily,special


def charts(folder,daily,comp,winner,cap,share):
    colors = ["#126e66","#ac502c","#465e94","#797470"]
    names = [winner,R3,R2,M7]
    labels = ["Final Round 4","Round 3 (125.04)","Round 2 (126.10)","Round 1 (115.66)"]
    days = daily.report_date.dt.day
    fig, axes = plt.subplots(2,1,sharex=True,figsize=(12.5,7.8),layout="constrained")
    for ax,side,title in zip(axes,"PR",("Purchase","Redemption")):
        for j,(tag,style) in enumerate(zip(("R4","R3","R2","R1"),("-","--","-.",":"))):
            ax.plot(days,daily[f"{tag}_{side}_fen"]/1e6,style,lw=2.5 if j==0 else 1.8,
                    color=colors[j],label=labels[j])
        for lo,hi,color,label in ((5.5,8.5,"#eee0ad","Mid-Autumn"),(27.5,28.5,"#badede","Makeup Sunday"),
                                  (28.5,30.5,"#dbd0e6","Pre-National Day")):
            ax.axvspan(lo,hi,color=color,alpha=.65,lw=0,label=label,zorder=0)
        ax.set(ylabel=f"{title} (10,000 CNY)",xlim=(.5,30.5))
        ax.grid(axis="y",alpha=.18)
    axes[0].legend(loc="lower center",bbox_to_anchor=(.5,1.01),ncol=4,frameon=False)
    axes[1].set(xticks=[1,3,5,7,9,11,13,15,17,19,21,23,25,27,28,29,30],xlabel="September 2014 day")
    fig.suptitle("September cash-flow forecasts",fontsize=17,weight="bold")
    save_figure(fig,folder/"fig1_r4_vs_all_rounds_sep.png")

    fig,axes = plt.subplots(1,2,figsize=(14,6.4),layout="constrained",gridspec_kw={"width_ratios":[1.18,1.]})
    for ax,keys,ticks,title in zip(axes,[list(GATES),["calibrated_mean","world_mean","world_worst"]],
            [["CV4 linear","CV4 pow1.5","CV4 steep","Aug pow1.5"],
             ["W1–W4 mean","All-7 mean","Worst case"]],["Historical holdouts","Simulated September"]):
        for j,n in enumerate(names):
            xx = np.arange(len(keys))+.19*(j-1.5)
            heights = comp.loc[n,keys].to_numpy(float)
            ax.bar(xx,heights,width=.17,color=colors[j],label=labels[j])
            for x,y in zip(xx,heights):
                ax.text(x,y+.35,f"{y:.1f}",ha="center",va="bottom",rotation=90,fontsize=8)
        low = float(comp.loc[names,keys].min().min())
        high = float(comp.loc[names,keys].max().max())
        ax.set(xticks=np.arange(len(keys)),xticklabels=ticks,ylim=(np.floor((low-7)/5)*5,high+9),
               ylabel="30-day proxy points")
        ax.set_title(title,loc="left")
        ax.grid(axis="y",alpha=.18)
    axes[0].legend(loc="upper center",bbox_to_anchor=(.5,-.08),ncol=2,frameon=False,fontsize=9)
    fig.suptitle("Four rounds across holdouts and seven stress scenarios",fontsize=17,weight="bold")
    save_figure(fig,folder/"fig2_r4_offline_records_and_worlds.png")

    fig,axes = plt.subplots(1,2,figsize=(13.6,6.),layout="constrained",gridspec_kw={"width_ratios":[.92,1.22]})
    ax = axes[0]
    values = [cap["purchase_break_gate"],cap["redeem_break_gate"],cap["frac_ge_10k"],cap["remaining_bal_ratio"],
              0.,share]
    ticks = ["Purchase gate","Redemption gate","Users with ≥10k CNY","Balance retained",
             "R3 share · purchase","R3 share · redemption"]
    ax.barh(np.arange(6),values,height=.59,color=["#586778","#586778",colors[2],colors[2],colors[0],colors[0]])
    for i,v in enumerate(values):
        ax.text(v+.025,i,f"{100*v:.1f}%",va="center",fontsize=10)
    ax.set(yticks=np.arange(6),yticklabels=ticks,xlim=(0,1.23),xticks=[0,.25,.5,.75,1],
           xticklabels=["0","25","50","75","100"],xlabel="Percent")
    ax.invert_yaxis()
    ax.set_title("August evidence and September weights",loc="left")
    ax = axes[1]
    for ref,style in (("R3","-"),("R2","--")):
        for j,(side,title) in enumerate(zip("PR",("Purchase","Redemption"))):
            delta = (daily[f"R4_{side}_fen"]-daily[f"{ref}_{side}_fen"])/1e6
            ax.plot(days,delta,style,color=colors[j],lw=1.9,label=f"{title} vs {ref}")
    ax.axhline(0,color="#484848",lw=.8)
    ax.set(xlim=(.5,30.5),xticks=[1,5,10,15,20,25,30],xlabel="September 2014 day",
           ylabel="Round 4 difference (10,000 CNY)")
    ax.set_title("Daily forecast revisions",loc="left")
    ax.legend(loc="upper center",bbox_to_anchor=(.5,-.13),ncol=2,frameon=False,fontsize=9)
    fig.suptitle("Target-specific break evidence and forecast changes",fontsize=17,weight="bold")
    save_figure(fig,folder/"fig3_r4_asymmetric_physics_and_deltas.png")


def audit_report(comp,winner,stress,daily,special,gate,evidence,folds,rank,summary,receipt,checksums):
    names = [M7,R2,R3,winner]
    win = comp.loc[winner]
    rec = folds["sep"]["test_201409"]
    cap = rec["ledger"]
    short = SHORT[winner]
    def table(frame,digits=3):
        return markdown_table(frame.reset_index(drop=True),digits)
    def selected(cols,ids):
        return comp.loc[ids,cols].rename(index=SHORT).rename_axis("模型").reset_index()
    rounds = selected([*GATES,"P_day","R_day","wdR_10plus","weR"],names)
    rounds.insert(1,"线上分",[f"{ONLINE[n]:.4f}" for n in names[:3]]+["待实测"])
    comparison = selected([*GATES,"band_pass_count","world_worst","world_mean","calibrated_mean","composite"],model.NAMES)
    comparison["入围"] = ["是" if comp.at[n,"offline_gate"] else "否" for n in model.NAMES]
    bands = pd.DataFrame([[k,f"{lo}–{hi}",win[k],"通过" if win[k+"_pass"] else "超出"]
                          for k,(lo,hi) in BANDS.items()],columns=["指标","诊断区间","九月预测","结果"])
    matrix = stress.pivot(index="world",columns="model",values="score").loc[:,names].copy()
    matrix["Δ 对第二轮"] = matrix[winner]-matrix[R2]
    matrix["Δ 对第三轮"] = matrix[winner]-matrix[R3]
    matrix = matrix.rename(columns=SHORT).reset_index()
    worlds = pd.DataFrame(WORLDS,columns=["情景","名称","日形状","申购均值","赎回均值","代理曲线"])
    origins = gate.loc[gate.fold.str.startswith(("m","test"))].drop_duplicates("fold")
    origin_view = origins[["fold","cutoff_date","purchase_break_gate","redeem_break_gate","cohort_users",
                           "users_bal_ge_10k","frac_ge_10k","remaining_bal_ratio"]].copy()
    origin_view["cutoff_date"] = origin_view.cutoff_date.dt.strftime("%Y-%m-%d")
    ztable = gate.loc[gate.fold.eq("test_201409"),["channel","z7","z14","capped_z7","per_user_cap_fen"]]
    periods = pd.DataFrame(evidence["period_means_10k_CNY"]).T.rename_axis("日期").reset_index()
    flows = periods[["日期","total_purchase_amt","total_redeem_amt","category4","big_P","big_R","other_P"]]
    n_new = evidence["first_5k_in_month"]
    last = n_new["20140831"]
    ncity = evidence["city_count_up"]
    rank_table = pd.DataFrame([dict(指标=k,名次=f"{v['rank']}/{v['count']}",此前最高模型=v["best_existing"],
                               此前最高分=v["best_existing_score"]) for k,v in rank.items()])
    day_table = special[["report_date","calendar_note","schedule"]].copy()
    day_table["report_date"] = day_table.report_date.dt.strftime("%m-%d")
    for t in ("R1","R2","R3","R4"):
        day_table[t+" 申购 / 赎回"] = [f"{p/1e6:.2f} / {r/1e6:.2f}" for p,r in
                                       special[[t+"_P_fen",t+"_R_fen"]].to_numpy()]
    weight = pd.DataFrame({"模型":model.LEAVES,"家族":[model.FAMILY[n] for n in model.LEAVES]})
    for label,g in rec["schedules"].items():
        w = np.array(g["weights"][winner])
        weight[label+" 申 / 赎"] = [f"{p:.8f} / {r:.8f}" for p,r in w]
    by_slice = summary["cv5_by_slice"]
    sarimax = json.loads((EXPS/model.P_POOL[3]/"summary.json").read_bytes())["cv5_by_slice"]
    nreplay = sum(len(group["dates"]) for suite in folds.values() for fold in suite.values()
                  for group in fold["schedules"].values())
    return f"""# 天池申购赎回预测 · 第四轮审计

**{short} 入选。** 九月日均申购 {win.P_day:.2f} 万元、赎回 {win.R_day:.2f} 万元。四项离线门槛全部通过，九月诊断命中 {win.band_pass_count}/12。七情景最低 {win.world_worst:.3f} 分。历史线上分由本次任务提供。第四轮尚无线上成绩。

## 四轮预测和全库名次

金额单位为万元/日，1 万元等于 1,000,000 分。CV4 等权平均四、五、七、八月。八月列单独计分。wdR_10plus 取 9 月 10 日起的法定工作日，weR 取普通周末，剔除中秋及调休上班日。

{table(rounds)}

{table(rank_table)}

仓库默认排行榜按含六月的 CV5 linear 排序。上表使用每个实验的五份月折成绩独立计算 CV4 名次，并单列八月名次。第四轮八月 pow15 比第三轮低 {comp.at[R3,'aug_pow15']-win.aug_pow15:.4f} 分。第四轮 CV5 linear / pow15 为 {win.cv5_lin:.3f} / {win.cv5_pow15:.3f}，滚动 CV10 为 {win.cv10_lin:.3f} / {win.cv10_pow15:.3f}。

## 截止日流水和余额

以每个起点之前最后 14 天出现过单日 category4 ≥1 万元的用户组成 BigCat4 队列。比较窗口前一日与截止日的 tBalance，沿用原取证脚本的口径，缺少当日记录按零计。八月底两次快照分别缺 {cap['missing_open_users']} 和 {cap['missing_close_users']} 人。留存人数比例用截止日余额仍达 1 万元的人数除以队列人数，余额留存比例用该队列期末余额除以期初余额。

{table(origin_view)}

每个截止日的五个渠道均使用独立的 84 天参照期和末 7 / 14 天的观测期。按历史周均波动、日波动折算的周标准误及相对底限取最大值，以控制序列波动。capped_z7 先在单个用户日金额上截尾后再汇总。每个渠道的三项同向统计量须均 ≥3，申购侧同时要求总申购、余额和银行卡渠道确认，赎回侧同时要求 category4 和总消费确认。以下为 8 月 31 日的数值。逐折文件还包含十个滚动起点。

{table(ztable)}

原诊断用 5 月 1 日至 8 月 17 日的日均值和日波动标准误单独复核，category4 为 +{evidence['raw_aug_z7']['category4']:.2f}，总消费为 +{evidence['raw_aug_z7']['consume_amt']:.2f}。按城市分组，{ncity}/{len(evidence['city_cat4'])} 个城市的末七天均值高于同一参照期。

{table(flows)}

该队列余额从 {cap['opening_bal_fen']/1e6:.2f} 万元降到 {cap['closing_bal_fen']/1e6:.2f} 万元。14 天累计申购减赎回为 {(cap['cohort_purchase_fen']-cap['cohort_redeem_fen'])/1e6:.2f} 万元。余额低于门槛者 {cap['cohort_users']-cap['users_bal_ge_10k']} 人，仍达门槛者 {cap['users_bal_ge_10k']} 人。8 月 18–31 日首次在**当月**单日 category4 达到 5,000 元的用户每天 {min(v['users'] for v in n_new.values())}–{max(v['users'] for v in n_new.values())} 人。31 日有 {last['users']} 人，交易额 {last['amount_fen']/1e6:.2f} 万元。历史分项和余额支持分别处理申购、赎回。九月真实交易和线上分项仍未知，三轮总分无法单独识别申购或赎回对分差的贡献。

## 嵌套验证、权重和选模

每个非六月外折只拟合其余三个非六月折。六月与九月拟合全部四折。CV10 删除与外折预测日期有任何交集的整个起点。每个内层验证折再次删除重叠起点。历史外折是留一折回测，训练可以包含时间在后的无交集月份。原始流水特征只截至各自起点。

申购只使用六个 W20D 叶模型。赎回 R3 轨与 W20D 平稳轨分别拟合后按比例相加。M1 全用 R3，M2/M4 固定 70%，M3 固定 60%，M5 每折使用该折实测的余额达标人数比例。轨道权重是模型混合比例，历史平静月份的两轨仍可有不同基线。M5 九月为 {rec['w_break'][model.M5]:.3f}。门控检验标识渠道冲击，已冻结叶模型各自处理其历史断点。

M4 的申购目标为 (exp + pow2)/2，其余目标均为 0.50 × pow15 + 0.25 × linear + 0.25 × exp。等折计分，L2 / KL 基准系数为 {model.L2:g} 和 {model.KL:g}，先验在池内各叶等权。正则倍数由每个外折内部的再留折得分选择，候选为 {model.PENALTY_GRID}。九月各轨选择见权重文件。开发时先试过第三轮固定正则系数，五个候选八月 pow15 均未达门槛。当前分数属于开发期回测。

四项硬门槛依次为 {list(GATES.values())}。通过后优先比较十二个诊断区间的命中数，再等权平均 CV4 pow15、八月 pow15、七情景最低、七情景均值和前四情景均值。判定使用未舍入数值。

{table(comparison)}

同一物理家族跨两轨合并计算上限，两个 R3 tier 模型也计入同一家族。普通日上限 30%，路由目标当日上限 35%。申购在法定假期和节前两个工作日最多拨 20% 至 SARIMAX。赎回在假期分别向 R3 SARIMAX、EB 和 W20D SARIMAX 倾斜，在调休周日和长假前最后一个工作日向分项账本及分层模型倾斜。在各轨内部调整，保留当日的轨道比例。

{table(weight)}

表中列名的首位 1 表示申购假日路由，0 表示基础权重。后缀 base、holiday、accounting 分别是赎回基础、假期和账本路由。上表保留八位小数。[逐折全精度权重与训练折清单](../../experiments/final_round4_ensemble/weights_audit.json)按日期列出每个有效权重，可回放五架构各 {nreplay} 组预测。禁用第一轮模型的预测权重恒为零。

## 中国节假日与调休九天专项审计

{table(day_table)}

SARIMAX 专家的 CV5 法定假日 / 节前工作日综合 linear 分为 {sarimax['statutory_holiday']['total_score_lin']:.2f} / {sarimax['pre_holiday_workday']['total_score_lin']:.2f}，最终组合为 {by_slice['statutory_holiday']['total_score_lin']:.2f} / {by_slice['pre_holiday_workday']['total_score_lin']:.2f}。9 月 28 日按工作日处理，29 日为国庆前第二个工作日，30 日同时是节前最后一个工作日和月末。

{table(bands)}

## 七个情景

原脚本 r4_asym_test.py 的 SHA-256 为 `{REF_SHA}`。使用 M7 五、七、八月按折总量归一化的残差，申购、赎回依次以种子 123 各抽取 400 条 30 日路径。所有候选共用抽样。mix50 的日形状各半取自 R2 和原脚本的日历周期模型。三个历史提交共 21 个对照分逐一与原脚本比对，容差 1e−9 分。

{table(worlds)}

{table(matrix)}

W1–W4 均值 {win.calibrated_mean:.3f}，全七均值 {win.world_mean:.3f}。最低为各情景期望得分的最小值。W1–W4 围绕历史线上表现设定，各个世界对三个历史分数的拟合程度可由表中数值核对。

## 提交文件与复现

提交文件有 {receipt['lines']} 行、{receipt['bytes']} 字节，日期连续覆盖 20140901–20140930。逐字节检查 ASCII 正整数分、LF 结尾、无表头和索引，并与最终预测逐日取整结果对照。运行入口 `python -m src.run_round4_final` 启动两个独立 Python 进程，各自从原始输入生成提交、实验、排行榜和图文。父进程逐文件比较 SHA-256，通过后才覆盖正式提交。

{table(pd.DataFrame([(p.name,h) for p,h in BACKUPS.values()]+[(LIVE.name,receipt['sha256']),*checksums.items()],columns=['文件','SHA-256']))}

![四轮九月预测](fig1_r4_vs_all_rounds_sep.png)

![离线指标与七情景](fig2_r4_offline_records_and_worlds.png)

![余额容量与逐日调整](fig3_r4_asymmetric_physics_and_deltas.png)
"""


def stage(directory):
    exp = directory/"experiments"/NAME
    art = directory/"outputs"/AUDIT.name
    exp.mkdir(parents=True)
    art.mkdir(parents=True)
    panel = load_daily_panel()
    calendar = panel.set_index("report_date",drop=False)
    frames = {s:expected_frame(calendar,s) for s in FILES}
    sources, manifest, receipts = read_sources(frames)
    inputs = {s:np.stack([sources[n][s][PRED].to_numpy() for n in model.LEAVES],axis=1) for s in FILES}
    gates, capacities, evidence = model.ledger_evidence(RAW)
    final_cap = capacities[cv.TEST_SPLIT.name]
    if (gates.purchase_break_gate.any() or gates.loc[gates.fold.ne(cv.TEST_SPLIT.name),"redeem_break_gate"].any()
            or final_cap["redeem_break_gate"] != 1. or final_cap["users_bal_ge_10k"] != 66
            or final_cap["cohort_users"] != 100):
        raise ValueError("Ledger origin checks failed")
    np.testing.assert_allclose(list(evidence["raw_aug_z7"].values()), [26.13,7.51],rtol=0,atol=.005)
    paths, folds = model.evaluate(frames,inputs,calendar,capacities)
    paths.update({n:sources[n] for n in BACKUPS})
    stress = stress_test(paths,panel)
    cal = calendar.loc[frames["sep"].report_date]
    comp,winner = compare(paths,cal,stress)
    final = paths[winner]
    daily,special = daily_tables(cal,paths,winner,folds["sep"][cv.TEST_SPLIT.name])
    for suite,filename in FILES.items():
        save_csv(exp/filename,final[suite])
        saved = pd.read_csv(exp/filename,parse_dates=["report_date"],converters=dict.fromkeys(PRED,float))
        pd.testing.assert_frame_equal(saved,final[suite],check_exact=True,check_dtype=False)
    weights = dict(model_order=model.LEAVES,model_families=model.FAMILY,target_order=SIDES,
                   purchase_pool=model.P_POOL,redeem_break_pool=model.R_BREAK_POOL,redeem_calm_pool=model.R_CALM_POOL,
                   normal_cap=model.NORMAL,routed_cap=model.EVENT,uniform_prior="within each fitted track",
                   base_l2=model.L2,base_kl=model.KL,inner_penalty_grid=model.PENALTY_GRID,
                   banned_prefixes=["w2_","w25_","w3_","w35_"],banned_ids=[M7],excluded_models_weight=0.,
                   frozen_source_sha256=manifest,perturbation_receipts=receipts,folds=folds)
    write_json(exp/"weights_audit.json",weights)
    replay(frames,inputs,paths,json.loads((exp/"weights_audit.json").read_bytes())["folds"])
    summary = summarize(NAME,final["cv5"],final["cv10"],dict(architecture=winner,unit="fen",nested_lofo=True))
    summary["family"] = "round4_target_asymmetric_nested_ensemble"
    ranks = repository_ranks(summary)
    write_json(exp/"summary.json",summary)
    sub = cv.write_and_validate_submission(final["sep"],directory/"outputs"/LIVE.name)
    receipt = check_bytes(sub,final["sep"])
    metrics = dict(**summary,winner=winner,selection=comp.loc[winner].to_dict(),
                   priority=["offline_gate","band_pass_count","composite"],offline_floors=GATES,
                   composite_fields=COMPOSITE,bands_10k_CNY=BANDS,empirical_ranks=ranks,
                   prior_online_scores=ONLINE,submission=receipt,backup_sha256={p.name:h for p,h in BACKUPS.values()},
                   ledger_sha256=digest(RAW),profile_sha256=digest(RAW.with_name("user_profile_table.csv")),
                   evidence=evidence,worlds=WORLDS,world_reference_sha256=REF_SHA,world_checkpoints=REFERENCE,
                   mc_seed=123,mc_draws=400)
    write_json(exp/"metrics.json",metrics)
    for filename,frame in (("target_break_gate_audit.csv",gates),("r4_meta_comparison.csv",comp.reset_index()),
                           ("regime_stress_test.csv",stress),("sep_30day_audit.csv",daily),
                           ("cn_calendar_special_days_audit.csv",special)):
        save_csv(exp/filename,frame)
    # Stage the canonical leaderboard without creating any sibling experiment directories.
    old = leaderboard.build_leaderboard()
    new = leaderboard.build_leaderboard(exp.parent)
    board = pd.concat([old.loc[old.model_id.ne(NAME)],new],ignore_index=True).sort_values(
        ["cv5_lin","model_id"],ascending=[False,True],ignore_index=True)
    if board.model_id.duplicated().any() or len(board)!=ranks["cv4_lin"]["count"]:
        raise ValueError("Leaderboard population mismatch")
    save_csv(exp.parent/"leaderboard.csv",board)
    record = folds["sep"][cv.TEST_SPLIT.name]
    charts(art,daily,comp,winner,final_cap,record["w_break"][winner])
    checksums = {**hashes(exp),**hashes(art),"leaderboard.csv":digest(exp.parent/"leaderboard.csv")}
    report = audit_report(comp,winner,stress,daily,special,gates,evidence,folds,ranks,summary,receipt,checksums)
    (art/"r4_audit_report.md").write_text(report,encoding="utf-8",newline="\n")


def promote(stage_dir, rollback_dir, original, fingerprints):
    # Install the live submission last. Roll back already replaced files on an unsuccessful refresh.
    live_key = LIVE.relative_to(ROOT).as_posix()
    order = [k for k in sorted(fingerprints) if k != live_key] + [live_key]
    replaced = []
    try:
        for key in order:
            target = ROOT/key
            src = stage_dir/key
            if digest(src) != fingerprints[key]:
                raise RuntimeError(f"Staged file changed: {key}")
            if key == live_key:
                if digest(LIVE) != original or any(digest(p)!=h for p,h in BACKUPS.values()):
                    raise RuntimeError("Submission or backup changed during builds")
                canonical = leaderboard.build_leaderboard()
                pd.testing.assert_frame_equal(pd.read_csv(EXPS/"leaderboard.csv"),canonical,check_dtype=False)
            backup = None
            if target.exists():
                backup = rollback_dir/key
                backup.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(target,backup)
            target.parent.mkdir(parents=True,exist_ok=True)
            os.replace(src,target)
            replaced.append((target,backup))
            if digest(target) != fingerprints[key]:
                raise RuntimeError(f"Installed digest mismatch: {key}")
        forecast = pd.read_csv(DEST/FILES["sep"],parse_dates=["report_date"],converters=dict.fromkeys(PRED,float))
        receipt = check_bytes(LIVE,forecast)
        metrics = json.loads((DEST/"metrics.json").read_bytes())
        if receipt != metrics["submission"] or any(digest(p)!=h for p,h in BACKUPS.values()):
            raise RuntimeError("Final byte verification failed")
        return metrics
    except BaseException:
        for target,backup in reversed(replaced):
            if backup is None:
                target.unlink()
            else:
                os.replace(backup,target)
        raise


def run():
    # The Windows byte-range lock releases automatically if the parent exits unexpectedly.
    from contextlib import ExitStack
    from hashlib import sha256
    from tempfile import gettempdir
    with ExitStack() as stack:
        workspace_id = sha256(os.fsencode(os.path.normcase(str(ROOT)))).hexdigest()[:16]
        lock_path = Path(gettempdir())/f"tianchi-r4-{workspace_id}.lock"
        guard = stack.enter_context(lock_path.open("a+b"))
        guard.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(guard.fileno(),msvcrt.LK_NBLCK,1)
            stack.callback(msvcrt.locking,guard.fileno(),msvcrt.LK_UNLCK,1)
        else:
            import fcntl
            fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        original = preserve()
        directory = Path(stack.enter_context(TemporaryDirectory(dir=LIVE.parent,prefix=".w24-")))
        for label,seed in (("first","123"),("second","456")):
            env = {**os.environ,"PYTHONHASHSEED":seed,"PYTHONUTF8":"1","OMP_NUM_THREADS":"1",
                   "OPENBLAS_NUM_THREADS":"1","MKL_NUM_THREADS":"1"}
            subprocess.run([sys.executable,"-m","src.run_round4_final","--stage",str(directory/label)],
                           cwd=ROOT,env=env,check=True)
        fingerprints = hashes(directory/"first")
        if fingerprints != hashes(directory/"second"):
            raise RuntimeError("Independent processes produced different artifacts")
        metrics = promote(directory/"first",directory/"rollback",original,fingerprints)
    print(f"{metrics['winner']} | {len(fingerprints)} files reproduced across two independent processes")
    for col in (*GATES,*BANDS,"composite","world_worst","world_mean","calibrated_mean"):
        print(f"{col}: {metrics['selection'][col]:.6f}")
    for key,value in metrics["empirical_ranks"].items():
        print(f"{key} rank {value['rank']}/{value['count']}")
    for path,h in (*BACKUPS.values(),(LIVE,metrics["submission"]["sha256"])):
        print(f"{path.name} SHA-256 {h}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",type=Path,help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.stage is None:
        run()
    else:
        with threadpool_limits(limits=1):
            stage(args.stage.resolve())
