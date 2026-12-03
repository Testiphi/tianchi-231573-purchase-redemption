"""Run W22A models, paired controls and cold perturbation replays without publishing."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src import cv, data, metrics
from src.calendar_cn import CALENDAR_COLUMNS
from src.models import r3_channel_break as m
from src.run_round2_final import classic_pf
from src.run_wave35_gbdt_comp import _audit_ledger

EXP = data.ROOT/"experiments"
REPORT = EXP/"r3_w22a_report"
PROTECTED = (EXP/"leaderboard.csv", data.ROOT/"outputs/tc_comp_predict_table.csv")
SUITES = {"cv5":cv.CV5_FOLDS, "cv10":cv.CV10_FOLDS, "test":(cv.TEST_SPLIT,)}
REFS = dict(M7="final_master_ensemble", R2_M5="final_round2_ensemble",
            r2_s2="r2_s2_tier_noqend_surgical", r2_b1="r2_b1_comp_retail_vs_transfer")
MEASURES = ["lin","pow15","exp","pow2","composite","steep","wmape_pct","pow15_focus"]


def hashes():
    return {str(p.relative_to(data.ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in PROTECTED}


def read(path):
    return pd.read_csv(path, parse_dates=["report_date"], engine="pyarrow")


def saved(name):
    return {s:read(EXP/name/("test_201409.csv" if s=="test" else f"oof_{s}.csv")) for s in SUITES}


def fit(panel, ledger, kind):
    bound = m.Binding(kind, ledger)
    name = m.IDS[kind]
    records = {}
    def callback(train, future, cutoff):
        pair = bound.pair(train, future, cutoff)
        records[cutoff, len(future)] = pair
        if kind in ("ledger","eb"):
            for out in pair:
                _audit_ledger(out, train)
                np.testing.assert_array_equal(out.consume_amt, out[m.CATS].sum(axis=1))
        return pair[0]
    print("Evaluating",name,flush=True)
    cv.evaluate_and_save_model(name, m.FAMILIES[kind], callback, panel=panel, run_cv10=True,
        extra_meta=dict(worker="W22A",unit="fen",inner_objective="0.50*pow15+0.25*lin+0.25*exp"))
    dest = EXP/name
    reference = saved(name)
    details, controls, audits, selections = [], [], [], {}
    for suite, folds in SUITES.items():
        for fold in folds:
            dates = reference[suite]
            if suite != "test":
                dates = dates[dates.fold==fold.name]
            key = (fold.cutoff_date, len(dates))
            full, control = records[key]
            np.testing.assert_array_equal(full.report_date, dates.report_date)
            np.testing.assert_array_equal(full[cv.PREDICTIONS], dates[cv.PREDICTIONS])
            details.append(full.assign(suite=suite,fold=fold.name))
            blank = dates.copy()
            blank[cv.PREDICTIONS] = control[cv.PREDICTIONS].to_numpy()
            controls.append(blank.assign(suite=suite,fold=fold.name))
            audits.append(bound.audits[key].assign(suite=suite,fold=fold.name,cutoff=fold.cutoff_date))
            policy, evidence = bound.choices[fold.cutoff_date]
            selections[fold.name] = dict(cutoff=str(fold.cutoff_date.date()),policy=vars(policy),trials=evidence)
    pd.concat(details).to_csv(dest/"forecast_components.csv",index=False)
    pd.concat(controls).to_csv(dest/"no_break_paths.csv",index=False)
    pd.concat(audits).to_csv(dest/"break_evidence.csv",index=False)
    (dest/"inner_selection.json").write_text(json.dumps(selections,indent=2,allow_nan=False),encoding="utf-8")
    print("Verified",name,flush=True)


def replay(panel, clean):
    rows = clean.rows
    profiles = clean.profiles.rename("city").reset_index()
    obs = list(data.OBSERVED_COLUMNS)
    fields = rows.columns.drop("report_date")
    assert len(fields)==17 and len(obs)==62 and set(obs)==set(panel)-set(CALENDAR_COLUMNS)-{"is_test"}
    results = []
    references = {name:saved(name) for name in m.IDS.values()}
    for suite, fold in (("cv5",cv.CV5_FOLDS[3]), ("cv10",cv.CV10_FOLDS[6]), ("test",cv.TEST_SPLIT)):
        cutoff = fold.cutoff_date
        future_mask = panel.report_date > cutoff
        dirty = panel.copy()
        dirty.loc[future_mask,obs] = -dirty.loc[future_mask,obs].abs().fillna(0)-np.arange(1,63)*1000003
        assert dirty.loc[future_mask,obs].ne(panel.loc[future_mask,obs]).all().all()
        raw_mask = rows.report_date > int(cutoff.strftime("%Y%m%d"))
        variants = ["future_quarter_flip"]
        altered = None
        if suite!="test":
            raw = rows.copy()
            for j, field in enumerate(fields,1):
                raw.loc[raw_mask,field] = -rows.loc[raw_mask,field].abs().fillna(0)-j*100003
                assert raw.loc[raw_mask,field].ne(rows.loc[raw_mask,field]).all()
            altered = m.Ledger(raw, profiles)
            assert raw_mask.any()
            variants += ["panel_only","raw_only","panel_and_raw"]
        for variant in variants:
            change_panel = variant in ("panel_only","panel_and_raw")
            change_raw = variant in ("raw_only","panel_and_raw")
            full = dirty if change_panel else panel
            # Expose the unmasked future observation columns to both public inputs.
            future = full[full.report_date.between(cutoff+m.DAY,fold.horizon_end)].copy()
            if variant=="future_quarter_flip":
                future["is_quarter_end_month"] = ~future.is_quarter_end_month
            for kind,name in m.IDS.items():
                ref = references[name][suite]
                if suite!="test":
                    ref = ref[ref.fold==fold.name]
                # All learned state is fresh; dirty and clean raw sources have
                # separate prefix aggregation caches as well as separate model caches.
                out = m.Binding(kind, altered if change_raw else clean)(full,future,cutoff)
                np.testing.assert_array_equal(out.report_date,ref.report_date)
                delta = np.abs(out[cv.PREDICTIONS].to_numpy()-ref[cv.PREDICTIONS].to_numpy()).max(axis=0)
                np.testing.assert_array_equal(delta,[0,0])
                results.append(dict(model=name,fold=fold.name,cutoff=cutoff,perturbation=variant,
                    panel_columns=len(obs) if change_panel else 0,panel_days=int(future_mask.sum()) if change_panel else 0,
                    raw_columns=len(fields) if change_raw else 0,raw_rows=int(raw_mask.sum()) if change_raw else 0,
                    future_flags_flipped=len(future) if variant=="future_quarter_flip" else 0,
                    max_P_diff_fen=delta[0],max_R_diff_fen=delta[1],max_abs_diff_fen=delta.max()))
            print("Replayed",fold.name,variant,flush=True)
    pd.DataFrame(results).to_csv(REPORT/"cutoff_replays.csv",index=False)


def scores(frame):
    a = metrics.evaluate_predictions(frame)
    out = {s:a["total_score_"+s] for s in MEASURES[:5]}
    out.update(steep=.5*(out["exp"]+out["pow2"]),wmape_pct=100*a["w_mape"],
               pow15_focus=.5*out["pow15"]+.25*(out["lin"]+out["exp"]))
    return out


def amounts(frame, calendar):
    f = frame[["report_date",*cv.PREDICTIONS]].merge(calendar,on="report_date",validate="many_to_one")
    slices = dict(day=np.ones(len(f),bool),wd=f.is_workday,we=f.eval_slice.eq("normal_weekend"),
        calendar_we=f.is_weekend,ordinary_wd=f.eval_slice.eq("normal_workday"),
        Fri=f.dow.eq(4),mid_autumn_=f.holiday_name.eq("mid_autumn"),
        **{f"d{d}_":f.dom.eq(d) for d in (28,29,30)})
    out = {}
    for label,mask in slices.items():
        for letter,side in zip("PR",cv.PREDICTIONS):
            out[letter+"_day" if label=="day" else label+letter]=f.loc[mask,side].mean()/1e6
    out["wdR_10+"] = f.loc[f.is_workday & f.dom.ge(10),"pred_redeem"].mean()/1e6
    return out


def cohort_components(panel, ledger, kind, forecast):
    """Allocate a cohort's gross flows for comparison; these splits are not fitted targets."""
    fold = cv.TEST_SPLIT
    t, f = data.make_causal_split(panel, fold.cutoff_date, fold.horizon_end)
    o = m.Origin(t, m.surgical.clean_future(f), fold.cutoff_date)
    cities, tiers = ledger.through(fold.cutoff_date)
    groups = cities if kind=="city" else tiers
    gross = np.zeros((len(f),8))
    for group, local in groups.groupby(level=kind):
        prefix = f"city_{group}" if kind=="city" else f"tier{group}"
        local = local.droplevel(kind).reindex(t.date_int,fill_value=0)
        if kind=="city":
            shape = m.ChannelPath(o,local).fast
        else:
            # Tiers supply their own settled amount shares, dated before this horizon.
            shape = local[m.CHANNELS].tail(28).mean().to_numpy()[None,:]
        for idx, side in ((slice(0,2),"purchase"),(slice(2,8),"redeem")):
            proportions=shape[:,idx]/np.maximum(shape[:,idx].sum(axis=1,keepdims=True),1.)
            gross[:,idx]+=forecast[prefix+"_"+side].to_numpy()[:,None]*proportions
    # Gross purchases include interest. Settle the carry using this model's own
    # daily net flows before splitting direct funding between bank and balance.
    opening=t.tBalance.iat[-1]
    direct=t.direct_purchase_amt.tail(3).tolist()
    rate=m.interest._project_rate(t,len(f))
    factor=m.interest._confirmation_factors(t).to_numpy()[f.dow]
    shares=[]
    for i,row in enumerate(forecast.itertuples(index=False)):
        delay=(4,4,2,2,2,2,3)[f.dow.iat[i]]
        share=round((opening-sum(direct[1-delay:]))*rate[i]*factor[i]/10000)
        gross[i,:2] *= (row.pred_purchase-share)/gross[i,:2].sum()
        direct.append(row.pred_purchase-share)
        opening+=row.pred_purchase-row.pred_redeem
        shares.append(share)
    out=pd.DataFrame(gross,columns=m.CHANNELS)
    out["report_date"]=f.report_date
    out["share_amt"]=shares
    out["consume_amt"]=out[m.CATS].sum(axis=1)
    np.testing.assert_allclose(out[m.CHANNELS[2:]].sum(axis=1),forecast.pred_redeem,rtol=0,atol=1e-5)
    np.testing.assert_allclose(out[m.CHANNELS[:2]].sum(axis=1)+out.share_amt,forecast.pred_purchase,rtol=0,atol=1e-5)
    return out


def breadth_report(panel, ledger):
    """Descriptive raw, post-fit validation. The date windows never enter a forecast."""
    rows = ledger.rows
    selected=rows.loc[rows.report_date.between(20140801,20140831) & rows.category4.gt(0),
                      ["report_date","user_id","category4"]].copy()
    selected["city"]=selected.user_id.map(ledger.profiles)
    records=[]
    for start,end in ((1,17),(18,24),(25,31),(18,31)):
        block=selected[selected.report_date.between(20140800+start,20140800+end)]
        for key,g in [("all",block),*block.groupby("city")]:
            by_amount=g.sort_values("category4",ascending=False)
            ex5=by_amount[by_amount.groupby("report_date").cumcount()>=5]
            user_totals=g.groupby("user_id").category4.sum()
            at_limit=g.category4.eq(5_000_000)
            records.append(dict(start=f"2014-08-{start:02}",end=f"2014-08-{end:02}",city=key,
                calendar_days=end-start+1,unique_users=g.user_id.nunique(),
                raw_wanyuan_day=g.category4.sum()/1e6/(end-start+1),
                ex_daily_top5_wanyuan_day=ex5.category4.sum()/1e6/(end-start+1),
                ex_period_top5_wanyuan_day=(user_totals.sum()-user_totals.nlargest(5).sum())/1e6/(end-start+1),
                capped_10k_wanyuan_day=g.category4.clip(upper=1e6).sum()/1e6/(end-start+1),
                users_exactly_50000_yuan=g.loc[at_limit,"user_id"].nunique(),
                rows_exactly_50000_yuan=at_limit.sum(),users_above_50000_yuan=g.loc[g.category4.gt(5_000_000),"user_id"].nunique()))
    breadth=pd.DataFrame(records)
    breadth.to_csv(REPORT/"category4_breadth.csv",index=False)
    paths=[]
    for day in pd.date_range("2014-04-01",cv.TEST_SPLIT.cutoff_date):
        t,f=data.make_causal_split(panel,day,day+m.DAY)
        o=m.Origin(t,m.surgical.clean_future(f),day)
        cities,_=ledger.through(day)
        path=m.ChannelPath(o,cities.groupby(level=0).sum())
        paths.append(path.audit.query("channel=='category4'").assign(cutoff=day))
    monitor=pd.concat(paths,ignore_index=True)
    monitor.to_csv(REPORT/"category4_daily_monitor.csv",index=False)
    return breadth,monitor


def report(panel, before, after, ledger):
    cal = panel[["report_date","is_workday","is_weekend","dow","dom","holiday_name","eval_slice"]]
    all_paths = {label:saved(name) for label,name in REFS.items()}
    all_paths["PF_03"] = {s:cv._score_folds(panel,fs,classic_pf)[0] if s!="test" else
                          cv._forecast(panel,cv.TEST_SPLIT,classic_pf) for s,fs in SUITES.items()}
    audits, details = [], {}
    for kind,name in m.IDS.items():
        all_paths[name] = saved(name)
        off = read(EXP/name/"no_break_paths.csv")
        all_paths[name+"_off"] = {s:off[off.suite==s] for s in SUITES}
        audits.append(pd.read_csv(EXP/name/"break_evidence.csv").assign(model=name))
        details[kind] = read(EXP/name/"forecast_components.csv")
    rows, daily, ablation = [], [], []
    for label,paths in all_paths.items():
        row = dict(label=label)
        for suite in ("cv4","cv5","cv10","aug"):
            frame = paths["cv10" if suite=="cv10" else "cv5"]
            if suite=="cv4":
                frame = frame[frame.fold!="m201406"]
            if suite=="aug":
                frame = frame[frame.fold=="m201408"]
            means = pd.DataFrame([scores(g) for _,g in frame.groupby("fold")]).mean()
            row.update({suite+"_"+k:v for k,v in means.items()})
            if label.startswith("r3_") and suite in ("cv4","aug"):
                ablation.append(dict(label=label,suite=suite,**means,**amounts(frame,cal)))
        row.update(amounts(paths["test"],cal))
        rows.append(row)
        if label.startswith("r3_"):
            ablation.append(dict(label=label,suite="sep",**amounts(paths["test"],cal)))
        daily.append(paths["test"][["report_date",*cv.PREDICTIONS]].merge(cal,validate="one_to_one").assign(label=label))
    comparison = pd.DataFrame(rows).set_index("label")
    comparison.to_csv(REPORT/"comparison.csv")
    pd.concat(daily).to_csv(REPORT/"sep_daily_comparison.csv",index=False)
    paired = pd.DataFrame(ablation).set_index(["label","suite"])
    for name in m.IDS.values():
        for suite in ("cv4","aug","sep"):
            paired.loc[(name+"_on_minus_off",suite),:] = paired.loc[(name,suite)]-paired.loc[(name+"_off",suite)]
    paired.to_csv(REPORT/"paired_ablation.csv")
    audit = pd.concat(audits, ignore_index=True)
    audit.to_csv(REPORT/"channel_break_audit.csv",index=False)
    channels = [*m.CHANNELS,"consume_amt","share_amt"]
    blocks = []
    def breakdown(label, f):
        f = f[["report_date",*channels]].merge(cal,validate="one_to_one")
        for group,flag in (("all",f.dom>0),("WD",f.is_workday),("WE",f.eval_slice.eq("normal_weekend")),
                           ("calendar_WE",f.is_weekend),("MidAutumn",f.holiday_name.eq("mid_autumn"))):
            blocks.append(dict(source=label,day_type=group,days=flag.sum(),**(f.loc[flag,channels].mean()/1e6)))
    for kind in m.IDS:
        forecasts=details[kind].query("suite=='test'").reset_index(drop=True)
        if kind in ("tier","city"):
            forecasts=cohort_components(panel,ledger,kind,forecasts)
        breakdown(m.IDS[kind],forecasts)
    for start,end in ((1,17),(18,24),(25,31)):
        breakdown(f"actual_Aug_{start}_{end}",panel[(panel.report_date.dt.to_period("M")=="2014-08") & panel.dom.between(start,end)])
    channel_table = pd.DataFrame(blocks)
    channel_table.to_csv(REPORT/"channel_breakdown.csv",index=False)
    share = []
    for kind in ("ledger","eb"):
        for suite in ("cv5","cv10"):
            f = details[kind].query("suite==@suite").merge(panel[["report_date","share_amt"]].rename(
                columns={"share_amt":"actual"}),validate="many_to_one")
            err = abs(f.share_amt/f.actual-1)*100
            share.append(dict(model=m.IDS[kind],suite=suite,fold_mean_pct=err.groupby(f.fold).mean().mean(),
                              pooled_pct=err.mean(),max_ledger_diff_fen=int(max(
                                  abs(f.pred_purchase-f.purchase_bal_amt-f.purchase_bank_amt-f.share_amt).max(),
                                  abs(f.pred_redeem-f[m.CHANNELS[2:]].sum(axis=1)).max(),
                                  abs(f.tBalance-f.yBalance-f.pred_purchase+f.pred_redeem).max()))))
    share = pd.DataFrame(share)
    share.to_csv(REPORT/"share_ledger_audit.csv",index=False)
    breadth,monitor=breadth_report(panel,ledger)
    checks=pd.read_csv(REPORT/"cutoff_replays.csv")
    assert len(checks)==36 and checks.max_abs_diff_fen.eq(0).all() and before==after
    def table(f):
        return f.to_string(float_format=lambda x:f"{x:.3f}",na_rep="—")
    origin = audit[(audit.model==m.IDS["ledger"]) & (audit.channel=="category4") & audit.suite.isin(["cv5","test"])]
    cities = audit[(audit.model==m.IDS["city"]) & (audit.channel=="category4") & (audit.suite=="test") & (audit.cohort!="all")]
    strong=monitor[monitor.gate>=.5]
    aug_strong=strong[strong.cutoff.dt.month.eq(8)]
    b2=comparison.loc[m.IDS["tier"]]
    b1=share[(share.model==m.IDS["ledger"]) & (share.suite=="cv5")].iloc[0]
    fortnight=breadth[(breadth.city=="all") & (breadth.start=="2014-08-18") & (breadth.end=="2014-08-31")].iloc[0]
    sections = ["W22A | 第三轮现金流预测与截止日重放",
        "金额表使用万元/日（1 万元 = 1,000,000 分）。WD 为法定工作日，WE 为普通周末，沿用 R2_M5 的 181.8 万元赎回口径。"
        "calendar_WE 覆盖日历周六、日，包含调休及法定假日。中秋为 9 月 6–8 日。八月对应假期无样本。"
        "CV4 为四、五、七、八月，CV5 加六月，CV10 为固定滚动起点。各评分等折平均，wMAPE 单位为百分比。"
        "steep=(exp+pow2)/2，composite 取五条代理曲线均值，申购/赎回权重 45/55。"
        "各起点按已结算块顺序选择申购尺度、赎回尺度、断点响应，唯一选择指标为 pow15_focus。"
        "最早起点无成熟期内层块，使用先验。开发中检查过外层账本误差和分层修正并调整过架构，"
        "这些分数属于开发期回测。九月无公开真值，历史线上分数由任务提供：M7 115.6586、R2_M5 126.1000、PF_03 135.5091。",
        "七个主要渠道加上稀疏的 category3 共八条非利息流水，share 单独按现金账本计息。"
        "历史金额、截尾金额与参与用户数各自去季节化。末 7/14 天与两周之前的独立基线比较。"
        "基准波动取周均值样本标准差、日均标准误及相对噪声底限的最大值，z 与任务给出的原始统计量口径不同。"
        "断点检验使用 84 天（12 周）参照，三月前按活跃账户规模折算，成熟期积累 14–42 天时逐步放开门控。"
        "每个渠道需同号、跨用户验证；组合消费显著时同组分项可共享证据，仍需自己的截尾或人数见证。"
        "训练期季末仅吸收已观察的转卡压力。每个外层和内层的未来季末标志均归零。",
        "B1 和 B4 输出可逐分复算的分项账本。B4 对季节系数与分项水平按各渠道实际人数向零售共同先验收缩。"
        "申购来源单独跳变时，按历史已结算的同类偏差估计各预测日的保留比例；两种资金来源同向确认时保留共同变动。"
        "B2 在四层迁移前按观测渠道份额加残差，再逐日迁移。B3 在各城市独立估计断点并叠加到本市预测。"
        "两类队列模型的直接产出为队列申赎与增量，详见各自 forecast_components.csv。"
        "分项表里 B2 按每层最近 28 天观测构成分摊、B3 按各城渠道预测比例分摊，利息由各自总额结算。"
        "同参数关闭断点保留相同的历史、日历、尺度和现金约束。所有内层块与候选分数保存在各模型 inner_selection.json。",
        "category4 逐截止日证据\n"+table(origin.set_index("fold")[["baseline_weeks","z7","z14","capped_z7","users_z7","gate","half_life"]]),
        "八月底七个城市的 category4（raw7_fen 单位为分/日）\n"+table(cities.set_index("cohort")[["raw7_fen","z7","z14","capped_z7","users_z7","gate","half_life"]]),
        f"B2 的 CV4 lin={b2.cv4_lin:.3f}、pow15={b2.cv4_pow15:.3f}。目标为 165、140。"
        f"B1 的 CV5 利息 MAPE 等折 {b1.fold_mean_pct:.3f}%、池化 {b1.pooled_pct:.3f}%，目标 ≤2.5%。"
        f"八月底 {int((cities.gate>=.5).sum())}/7 个城市的 category4 门控达到 0.5。"
        f"四至七月逐日重放有 {int((strong.cutoff.dt.month<8).sum())} 天达到该强度，"
        f"八月首次达到的截止日为 {aug_strong.cutoff.min():%Y-%m-%d}。"
        "给定 8 月 18 日对应事后观测区间起点，实时检测需累积数据。"
        "PF_03 使用仓库的 classic_pf 原函数；其 9 月 10 日起法定工作日赎回为 "
        f"{comparison.at['PF_03','wdR_10+']:.3f} 万元/日，任务描述为 310.2。",
        f"8 月 18–31 日共有 {fortnight.unique_users} 名用户使用 category4。剔除按两周累计金额排名的前五名，"
        f"仍有 {fortnight.ex_period_top5_wanyuan_day:.2f} 万元/日。若逐日剔除当天前五名，则为 "
        f"{fortnight.ex_daily_top5_wanyuan_day:.2f} 万元/日。按 5 万元 = 5,000,000 分核对该渠道，"
        f"共有 {fortnight.users_exactly_50000_yuan} 名用户、{fortnight.rows_exactly_50000_yuan} 条用户日恰好达到该金额。"
        "8 月上半月已有一条这样的记录，因此数据不足以确认 8 月 18 日引入了新限额。",
        "原始账本覆盖广度，金额单位为万元/日\n"+table(breadth[breadth.city=="all"])]
    for suite in ("cv4","cv5","cv10","aug"):
        sections.append(suite.upper()+"\n"+table(comparison[[suite+"_"+c for c in MEASURES]].set_axis(MEASURES,axis=1)))
    sections.extend(["九月逐模型预测\n"+table(comparison.loc[:, "P_day":]),
        "成对差值（开减关），九月无真值。逐项分数、金额与节末指标见 paired_ablation.csv。\n"+
        table(paired[paired.index.get_level_values(0).str.endswith("on_minus_off")][["pow15_focus","P_day","R_day","wdR_10+","weR","mid_autumn_R"]]),
        "分项日均\n"+table(channel_table),
        "利息与现金账本核验\n"+table(share),
        "冷启动重放；panel 与 raw 分开、共同扰动，另外翻转预测段季末标志\n"+
        table(checks.groupby(["fold","perturbation"]).agg(models=("model","size"),max_diff_fen=("max_abs_diff_fen","max"))),
        "受保护文件运行前 / 后 SHA-256\n"+"\n".join(f"{k}  {v}  {after[k]}" for k,v in before.items())])
    (REPORT/"summary_report.txt").write_text("\n\n".join(sections)+"\n",encoding="utf-8")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase",choices=("all","fit","replay","report"),default="all")
    parser.add_argument("--kinds",choices=m.IDS,nargs="+",default=tuple(m.IDS))
    args=parser.parse_args()
    before=hashes()
    REPORT.mkdir(exist_ok=True)
    with threadpool_limits(limits=1):
        panel=data.load_daily_panel()
        ledger=m.Ledger.read()
        if args.phase in ("fit","all"):
            for kind in args.kinds:
                fit(panel,ledger,kind)
        if args.phase in ("replay","all"):
            replay(panel,ledger)
        if args.phase in ("report","all"):
            report(panel,before,hashes(),ledger)
    if before!=hashes():
        raise RuntimeError("Protected files changed")


if __name__=="__main__":
    main()
