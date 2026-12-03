"""Run W22B, its matched controls and independent cold-cache leakage replays."""
from hashlib import sha256
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src import cv, data
from src.calendar_cn import CALENDAR_COLUMNS
from src.metrics import evaluate_predictions
from src.models import r3_pow15_regime as models
from src.run_round2_final import classic_pf

EXPERIMENTS = data.ROOT / "experiments"
REPORT = EXPERIMENTS / "r3_w22b_report"
PROTECTED = [EXPERIMENTS/"leaderboard.csv", data.ROOT/"outputs/tc_comp_predict_table.csv"]
PRED = cv.PREDICTIONS
METRICS = ("lin", "pow15", "exp", "pow2", "composite", "steep", "pow15_focus", "wmape_pct")
BASELINES = dict(M7="final_master_ensemble", R2_M5="final_round2_ensemble",
                 r2_s2="r2_s2_tier_noqend_surgical", r2_a3="r2_a3_convex_metric_arith_glm",
                 r2_s4="r2_s4_sarimax_noqend_surgical")
FILES = dict(cv5="oof_cv5.csv", cv10="oof_cv10.csv", sep="test_201409.csv")
MONTHLY = [fold.name for fold in cv.CV5_FOLDS]


def hashes():
    return {p.relative_to(data.ROOT).as_posix(): sha256(p.read_bytes()).hexdigest() for p in PROTECTED}


def read_paths(model):
    return {split: pd.read_csv(EXPERIMENTS/model/name, parse_dates=["report_date"],
                               converters=dict.fromkeys(PRED,float)) for split, name in FILES.items()}


def scores(frame):
    s = evaluate_predictions(frame)
    metrics = {k: s["total_score_"+k] for k in METRICS[:5]}
    metrics.update(steep=(metrics["exp"]+metrics["pow2"])/2,
                   pow15_focus=.5*metrics["pow15"]+.25*(metrics["lin"]+metrics["exp"]),
                   wmape_pct=100*s["w_mape"])
    return metrics


def scopes(paths):
    monthly = paths["cv5"]
    yield "CV4", monthly[monthly.fold.ne("m201406")]
    yield "CV5", monthly
    if "cv10" in paths:
        yield "CV10", paths["cv10"]
    for fold in MONTHLY:
        yield "Aug" if fold == "m201408" else fold, monthly[monthly.fold.eq(fold)]
    yield "Sep", paths["sep"]


def volumes(frame, cal):
    merged = frame[["report_date", *PRED]].merge(cal, on="report_date", validate="many_to_one")
    groups = {"day": merged, "wd": merged[merged.is_workday], "we": merged[merged.dow >= 5],
              "Fri": merged[merged.dow == 4],
              "mid_autumn_": merged[merged.holiday_name.eq("mid_autumn")],
              **{f"d{d}_": merged[merged.dom == d] for d in (6, 7, 8, 28, 29, 30)}}
    stats = {}
    for key, group in groups.items():
        for side, field in zip("PR", PRED):
            stats[side+"_day" if key=="day" else key+side] = group[field].mean()/1e6
    stats["wdR_10+"] = merged.loc[merged.is_workday & merged.dom.ge(10), PRED[1]].mean()/1e6
    return stats


def measures(paths, cal):
    for scope, frame in scopes(paths):
        row = dict(scope=scope, n_rows=len(frame), **volumes(frame, cal))
        if scope != "Sep":
            folds = [scores(group) for _,group in frame.groupby("fold")]
            row.update(pd.DataFrame(folds).mean().to_dict())
        if scope == "CV5":
            for event in ("statutory_holiday","pre_holiday_workday"):
                sample = frame[frame.eval_slice.eq(event)]
                row[event+"_lin"] = scores(sample)["lin"]
                row[event+"_days"] = len(sample)
        yield row


def exact(result, reference):
    np.testing.assert_array_equal(result.report_date.to_numpy(), reference.report_date.to_numpy())
    diff = np.abs(result[PRED].to_numpy()-reference[PRED].to_numpy()).max(axis=0)
    np.testing.assert_array_equal(diff, [0.,0.])
    return dict(max_P_diff_fen=diff[0], max_R_diff_fen=diff[1], max_abs_diff_fen=diff.max())


def replays(kind, panel, saved):
    model = models.IDS[kind]
    obs = list(data.OBSERVED_COLUMNS)
    assert len(obs) == 62 and set(obs) == set(panel)-set(CALENDAR_COLUMNS)-{"is_test"}
    checks = []
    for split, fold in (("cv5",cv.CV5_FOLDS[3]), ("cv10",cv.CV10_FOLDS[6]), ("sep",cv.TEST_SPLIT)):
        cutoff = fold.cutoff_date
        reference = saved[split] if split=="sep" else saved[split].loc[saved[split].fold == fold.name]
        after = panel.report_date > cutoff
        horizon = after & (panel.report_date <= fold.horizon_end)
        tests = ["flip_future_quarter"] if split=="sep" else ["perturb_62","flip_future_quarter"]
        for change in tests:
            dirty = panel.copy()
            if change=="perturb_62":
                for i, col in enumerate(obs, 1):
                    dirty.loc[after,col] = -dirty.loc[after,col].abs().fillna(0) - i*1_000_003
                    assert dirty.loc[after,col].ne(panel.loc[after,col]).all()
            else:
                dirty.loc[after,"is_quarter_end_month"] = ~panel.loc[after,"is_quarter_end_month"]
            for entry in ("canonical_cv", "direct_full_panel"):
                # Public callbacks allocate fresh caches, including the tier
                # ledger. Compare both invocations to the persisted clean run.
                call = models.MODELS[model]
                replay = (cv._forecast(dirty,fold,call) if entry=="canonical_cv"
                          else call(dirty,dirty.loc[horizon],cutoff))
                checks.append(dict(model=model,fold=fold.name,cutoff=str(cutoff.date()),entry=entry,
                              mutation=change,observed_fields=len(obs) if change=="perturb_62" else 0,
                              suffix_rows=int(after.sum()),horizon_rows=int(horizon.sum()),**exact(replay,reference)))
    return checks


def evaluate(kind, panel):
    model = models.IDS[kind]
    bound = models.Binding(kind)
    controls, receipts, native = {}, {}, {}
    def predict(t, f, cutoff):
        out = bound(t,f,cutoff)
        end = f.report_date.iat[-1]
        receipts[f"{cutoff.date()}..{end.date()}"] = out.attrs
        controls[cutoff,end] = bound(t,f,cutoff,enabled=False)
        if kind=="a2":
            menu = bound.menu(t,models.calendar(f))
            cfg = dict(q_P=.51,q_R=.45,late_dom=0.,scale=1.,span=7)
            idx = menu.names.index(cfg)
            native[cutoff,end] = {enabled: pd.DataFrame(menu.chosen([idx,idx],enabled),columns=PRED)
                                   for enabled in (True,False)}
        return out
    print(f"Fitting {model}",flush=True)
    cv.evaluate_and_save_model(model,models.FAMILIES[kind],predict,panel=panel,run_cv10=True,
        extra_meta=dict(worker="W22B", objective="0.50*pow15 + 0.25*lin + 0.25*exp",
                        units="fen",origin_calibration=receipts))
    saved = read_paths(model)
    monthly = []
    for fold in cv.CV5_FOLDS:
        paired = controls[fold.cutoff_date,fold.horizon_end]
        df = saved["cv5"].loc[saved["cv5"].fold == fold.name].copy()
        np.testing.assert_array_equal(df.report_date.to_numpy(),paired.report_date.to_numpy())
        df[PRED] = paired[PRED].to_numpy()
        monthly.append(df)
    off = dict(cv5=pd.concat(monthly,ignore_index=True),
               sep=controls[cv.TEST_SPLIT.cutoff_date,cv.TEST_SPLIT.horizon_end])
    fixed = {}
    if native:
        for enabled in (True,False):
            fixed[enabled] = {name: df.copy() for name,df in off.items()}
            for fold in cv.CV5_FOLDS:
                mask = fixed[enabled]["cv5"].fold.eq(fold.name)
                fixed[enabled]["cv5"].loc[mask,PRED] = native[fold.cutoff_date,fold.horizon_end][enabled].to_numpy()
            fixed[enabled]["sep"][PRED] = native[cv.TEST_SPLIT.cutoff_date,cv.TEST_SPLIT.horizon_end][enabled].to_numpy()
    # Release native training rows before the independent re-fits.
    del bound
    checks = replays(kind,panel,saved)
    print(f"Verified {model} on {len(checks)} independent replays",flush=True)
    return saved, off, checks, receipts, fixed


def verify_paths(paths,panel):
    truth = panel.set_index("report_date")[list(data.TARGETS)]
    for suite, folds in (("cv5",cv.CV5_FOLDS),("cv10",cv.CV10_FOLDS)):
        frame = paths[suite]
        if set(frame.fold) != {f.name for f in folds}:
            raise ValueError(f"Unexpected origins in {suite}")
        for fold in folds:
            sub = frame.loc[frame.fold == fold.name]
            cv._validated_predictions(sub,pd.date_range(fold.cutoff_date+models.DAY,fold.horizon_end))
            np.testing.assert_array_equal(sub[["true_purchase","true_redeem"]],truth.loc[sub.report_date])
    cv._validated_predictions(paths["sep"],pd.date_range(cv.TEST_SPLIT.cutoff_date+models.DAY,cv.TEST_SPLIT.horizon_end))


def run():
    before = hashes()
    panel = data.load_daily_panel()
    cal = panel[["report_date","is_workday","dom","dow","holiday_name","eval_slice"]]
    benchmarks = {label:read_paths(name) for label,name in BASELINES.items()}
    pf = {suite:cv._score_folds(panel,folds,classic_pf)[0] for suite,folds in
          (("cv5",cv.CV5_FOLDS),("cv10",cv.CV10_FOLDS))}
    pf["sep"] = cv._forecast(panel,cv.TEST_SPLIT,classic_pf)[["report_date",*PRED]]
    benchmarks["PF_03"] = pf
    comparison, ablations, daily, checks, receipts = [], [], [], [], {}
    def add(label, model, paths, variant):
        df = paths["sep"][["report_date",*PRED]].merge(cal,on="report_date",validate="one_to_one")
        daily.append(df.assign(label=label,model=model,variant=variant,
                               P_wanyuan=df.pred_purchase/1e6,R_wanyuan=df.pred_redeem/1e6))
        for row in measures(paths,cal):
            comparison.append(dict(label=label,model=model,variant=variant,**row))
    for label, paths in benchmarks.items():
        verify_paths(paths,panel)
        add(label,BASELINES.get(label,label),paths,"reference")
    for kind,model in models.IDS.items():
        on,off,rows,receipt,fixed = evaluate(kind,panel)
        verify_paths(on,panel)
        checks.extend(rows)
        receipts[kind] = receipt
        add(kind,model,on,"with_break")
        add(kind,model,off,"without_break")
        off_frames = dict(scopes(off))
        on_frames = dict(scopes(on))
        on_metrics = {r["scope"]:r for r in measures(on,cal)}
        for control in measures(off,cal):
            scope = control["scope"]
            treat = on_metrics[scope]
            max_diff = abs(on_frames[scope][PRED].to_numpy()-off_frames[scope][PRED].to_numpy()).max()
            for variant, values in (("with_break",treat),("without_break",control),
                                    ("with_minus_without",{k:v-control[k] for k,v in treat.items()
                                      if k not in ("scope","n_rows") and not k.endswith("_days")})):
                ablations.append(dict(model=model,label=kind,variant=variant,**values,**(
                    {} if "scope" in values else dict(scope=scope,n_rows=treat["n_rows"])),
                    paired_max_abs_diff_fen=max_diff))
        for enabled, paths in fixed.items():
            variant = "native_calibration_with_break" if enabled else "native_calibration_without_break"
            ablations.extend(dict(model=model,label=kind,variant=variant,**row) for row in measures(paths,cal))
    after = hashes()
    if before != after:
        raise RuntimeError(f"Protected bytes changed during the run: {before} -> {after}")
    REPORT.mkdir(exist_ok=True)
    comp, pairs = pd.DataFrame(comparison),pd.DataFrame(ablations)
    for name, df in (("comparison",comp),("ablations",pairs),("sep_daily_comparison",pd.concat(daily)),
                     ("cutoff_replays",pd.DataFrame(checks))):
        df.to_csv(REPORT/(name+".csv"),index=False,date_format="%Y-%m-%d")
    write_summary(comp,pairs,checks,receipts,before,after)
    if hashes() != before:
        raise RuntimeError("Protected bytes changed before report completion")


def write_summary(comp,pairs,checks,receipts,before,after):
    runs = comp[comp.variant.ne("without_break")]
    sep = runs[runs.scope.eq("Sep")].set_index("label")
    audit = runs[runs.scope.eq("CV5")].set_index("label")
    deltas = pairs[pairs.variant.eq("with_minus_without")]
    def table(df):
        return df.to_string(float_format=lambda v:f"{v:.3f}")
    lines = ["天池 231573 · W22B Round 3B · 固定起点回测",
        "金额为万元/日。CV4 为 4、5、7、8 月。CV5、CV10 和 CV4 均等折平均；节日切片合并逐日计算。",
        "lin、pow15、exp、pow2、composite 均沿用 src.metrics；steep=(exp+pow2)/2。"
        "pow15_focus=0.50×pow15+0.25×lin+0.25×exp。wmape_pct 为两侧日相对误差均值的 45/55 加权百分数。",
        "wd 按官方工作日；we 按周六/周日，包含调休周日；Fri 按周五。预测日均按日历天数计算。九月无真值。",
        "M7、R2_M5 和 PF_03 的线上分 115.6586、126.1000、135.5091 来自任务说明。"
        f"PF_03 回测使用 Round 2 主集成的 classic_pf 复现。按上述 wd 定义，PF_03 的 wdR_10+ 为 "
        f"{sep.at['PF_03','wdR_10+']:.2f}，题面为 310.2；两侧月均值及 9 月 8 日金额与题面相符。未进行线上提交。",
        "", "逐模型 pow15 分数（其余曲线见 comparison.csv）",
        table(runs[runs.scope.isin(["CV4","CV5","CV10","Aug"])].pivot(index="label",columns="scope",values="pow15")),
        "", "九月预测",
        table(sep[["P_day","R_day","wdR_10+","weP","weR","mid_autumn_P","mid_autumn_R","d30_P","d30_R"]]),
        "", "配对消融：开启减关闭（九月，万元/日）",
        table(deltas[deltas.scope.eq("Sep")].set_index("label")[["P_day","R_day","wdR_10+","weR",
                                                                "mid_autumn_P","mid_autumn_R"]]),
        "", "各月消融逐日最大差（分）；零值说明这对运行在该折逐日完全一致。",
        table(deltas[deltas.scope.isin([s if s!="m201408" else "Aug" for s in MONTHLY])].pivot(
              index="label", columns="scope",values="paired_max_abs_diff_fen")),
        "", "C1 节日精度（CV5；与 R2_S4 同日同口径）",
        table(audit.loc[["c1","r2_s4"],["statutory_holiday_days","statutory_holiday_lin",
                                          "pre_holiday_workday_days","pre_holiday_workday_lin"]]),
        "", "拟合与消融",
        "A1 将申购拆成余额渠道和其余渠道，将赎回拆成消费、转入余额和其余赎回。"
        "分别拟合星期、月内日期和节假日倍率；按已发生的月内申购回撤压低 DOM 权重。"
        "短假按同长度假期收缩，同名和同假期序日获得额外权重。周末及周五留存使用截止日观测。"
        "周末变化传递给假期的比例按已结束的假期估计；假期缩放按独立假期数向普通日缩放收缩。",
        "A2 保留 W3.5 四层期初余额迁移、20万/50万元截尾、收益率再定价、历史压力吸收及已结算反馈。"
        "平稳起点使用原生分位数和缩放；两侧替代分位数、缩放和晚月 DOM 阻尼随断点权重平滑启用。"
        "ablations.csv 另列固定原分位数、缩放 1 和无 DOM 修正的两组 native_calibration，构成二乘二对照。"
        "7日快速 EWMA 与最近一周开始前的 60 日 EWMA 作差，消费增加与转入余额下降以同符号现金流相加。"
        "申购增量使用余额渠道、活跃用户和按历史新户客单价折算的新增用户。赎回增量工作日/周末/法定假期倍率 1/.88/.72。",
        "C1 对扣除消费后的赎回拟合周季节 SARIMAX。普通日叠加慢速消费与分类快速消费。"
        "各消费类别按本类别的人均变动强度适配；交易表的未分类差额保留在慢速水平内。",
        "假日及放假前工作日沿用父模型的事件总额减慢速消费作为核心，再加回当期消费。增量周末/法定假期倍率 .87/.71。",
        "D1 的每条残差来自前一预测起点当时选定的 A1。训练仅用完整的连续 28 日标签块。"
        "以预测原点为单位作两次贝叶斯自助抽样，LightGBM、CatBoost、XGBoost 分别拟合两侧并等权平均。"
        "alpha=0 作为并列优先候选。"
        "平稳起点仅用同样平稳的历史起点残差；发生断点时历史断点样本按当前强度纳入。"
        "残差按历史起点与当前的活跃用户增长率相似度及新近程度加权。"
        "配对对照固定超参数，关闭 A1 的冲击，按相同起点重建无断点残差标签、冻结特征并重拟合树。",
        "内层采用最近四个结算月份或半月，按目标分别最大化 focus，等价于最大化两侧加权目标。"
        "适配速度还使用最近28天内已经触发且已经结算的短块；按月块和活跃短块等权择优。"
        "A1、C1 固定月块选出的慢速形状；A2 在活跃块上联合选择仅在断点发生时生效的参数。"
        "相同分数取预设候选顺序。无历史触发时速度参数缺少可辨识性。",
        "", "8月31日参数与历史支持"]
    key = "2014-08-31..2014-09-30"
    for kind, history in receipts.items():
        sel = history[key]
        if kind=="d1":
            lines.append(f"D1 两侧 alpha 为 {sel['alpha_PR']}，残差训练包含 {sel['training_blocks']} 个已结算块。"
                         f"各块原点、标签截止日和全部输入特征列见对应 summary.json。")
        else:
            lines.append(f"{kind.upper()}  申购 {sel['P']}；赎回 {sel['R']}。"
                         f"活跃内层块 {sel['break_blocks']}，月块两侧 focus {np.round(sel['selected_focus_PR'],2)}。")
    signal = receipts["a2"][key]
    lines.append(f"按每名活跃用户归一后的周均值，category4 与 consume_amt 的稳健 z 值分别为 "
                 f"{signal['z']['category4']:.2f}、{signal['z']['consume_amt']:.2f}；8 月 31 日门控权重 "
                 f"{signal['gate']:.3f}。预设 7 日速度的申购/赎回增量为 "
                 f"{np.round(np.asarray(signal['nominal_step7_PR_fen'])/1e6,2)} 万元/日。"
                 "短验证块衡量近期响应，不能验证整月持续性。")
    lines += ["", "验收结果"]
    cv4 = runs[(runs.scope=="CV4") & (runs.label=="a2")].iloc[0]
    lines.append(f"A2 CV4 pow15 {cv4.pow15:.3f}，目标 ≥142，{'达到' if cv4.pow15>=142 else '未达到'}。")
    native4 = pairs[(pairs.label=="a2") & (pairs.scope=="CV4") &
                    (pairs.variant=="native_calibration_without_break")].iloc[0]
    lines.append(f"A2 相对同入口原分位数、无断点的 W3.5 骨架，CV4 pow15 差 {cv4.pow15-native4.pow15:+.3f}。")
    a1 = sep.loc["a1"]
    for field,lo,hi in (("mid_autumn_P",168,182),("mid_autumn_R",168,182),("d30_P",250,275),("d30_R",280,310)):
        v = a1[field]
        lines.append(f"A1 {field} {v:.2f} 万元/日，参考区间 [{lo}, {hi}]，{'区间内' if lo<=v<=hi else '区间外'}。")
    lines.extend(["各预测入口先按截止日截断，并只读取未来日历；未来季末标记置零。"
                  "扰动覆盖训练截止日之后全部 62 项观测（含九月原缺失值），另独立翻转未来季末标记。",
                  f"逐模型均使用全新绑定复算，{len(checks)} 项回放的最大绝对差为 "
                  f"{max(row['max_abs_diff_fen'] for row in checks):.2f} 分。文件写入前后 SHA-256："])
    for name, digest in before.items():
        lines.append(f"{name}  before={digest}  after={after[name]}")
    lines.append("八月末的变化可由当时的数据观测到；持续到九月的幅度与时长仍是假设。"
                 "开发中检查过历史回测和九月预测形状，并据此检查了假日收缩与重复计入余额渠道的问题。"
                 "全部运行时参数按各自已结算内层数据选择。外层回测没有提供独立的线上得分估计。")
    (REPORT/"summary_report.txt").write_text("\n".join(lines)+"\n",encoding="utf-8")


if __name__ == "__main__":
    run()
