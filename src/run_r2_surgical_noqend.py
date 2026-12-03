"""Evaluate W20D without publishing. Run as python -m src.run_r2_surgical_noqend."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gc
import hashlib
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
from src.models import r2_surgical_noqend as m
from src.run_wave25_b import LedgerCache, RAW_FIELDS, _validate_components
from src.run_wave35_gbdt_comp import _audit_ledger

EXP = data.ROOT / "experiments"
REPORT = EXP / "r2_w20d_report"
FILES = (EXP / "leaderboard.csv", data.ROOT / "outputs/tc_comp_predict_table.csv")
SUITES = {"cv5": cv.CV5_FOLDS, "cv10": cv.CV10_FOLDS, "test": (cv.TEST_SPLIT,)}
PARENTS = {k: v.__name__ for k, v in m.w.MODELS_BY_KIND.items()}
PARENTS.update(comp="w35_b1_comp_segqend_500k", gbdt="w35_three_engine_equal_mean")
TREE_PARENTS = ("w35_d1_lgbm_segqend_500k", "w35_d2_catboost_segqend_500k", "w35_d3_xgb_segqend_500k")
M7 = "final_master_ensemble"


def hashes():
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in FILES}


def read(file):
    return pd.read_csv(file, parse_dates=["report_date"], engine="pyarrow")


def model_files(model):
    if model == PARENTS["gbdt"]:
        parents = [model_files(name) for name in TREE_PARENTS]
        output = {}
        for suite in SUITES:
            frame = parents[0][suite].copy()
            for peer in parents[1:]:
                pd.testing.assert_frame_equal(frame.drop(columns=cv.PREDICTIONS),
                                              peer[suite].drop(columns=cv.PREDICTIONS), check_exact=True)
            frame[cv.PREDICTIONS] = np.mean([peer[suite][cv.PREDICTIONS] for peer in parents], axis=0)
            output[suite] = frame
        return output
    return {s: read(EXP/model/("test_201409.csv" if s == "test" else f"oof_{s}.csv")) for s in SUITES}


def evaluate(kind):
    with threadpool_limits(limits=1):
        panel = data.load_daily_panel()
        model = m.IDS[kind]
        bound = m.Binding(kind)
        receipts, pure_rows, detail_rows = {}, [], []
        parent = model_files(PARENTS[kind])
        for suite, folds in SUITES.items():
            for fold in folds:
                train, future = data.make_causal_split(panel, fold.cutoff_date, fold.horizon_end)
                path = bound.origin(train, future).control
                keys = parent[suite] if suite == "test" else parent[suite].loc[parent[suite].fold == fold.name]
                np.testing.assert_array_equal(path.report_date, keys.report_date)
                if not future.is_quarter_end_month.any():
                    np.testing.assert_allclose(path[cv.PREDICTIONS], keys[cv.PREDICTIONS], rtol=0, atol=1e-5)
                pure = keys.copy()
                pure[cv.PREDICTIONS] = path[cv.PREDICTIONS].to_numpy()
                pure_rows.append(pure.assign(suite=suite, fold=fold.name))
        def predict(train, future, cutoff):
            cutoff = pd.Timestamp(cutoff)
            result = bound(train, future, cutoff)
            if kind in ("city", "tier"):
                _validate_components(result, train, "w25_f1" if kind == "city" else "w25_f2")
            if kind == "comp":
                _audit_ledger(result, train)
            receipts[cutoff, future.report_date.iat[-1]] = result
            return result
        print(f"Fitting {model}", flush=True)
        cv.evaluate_and_save_model(model, m.FAMILIES[kind], predict, panel=panel, run_cv10=True,
                                   extra_meta={"worker": "W20D", "control_parent": PARENTS[kind],
                                               "unit": "fen", "inner_objective": "equal-fold steep"})
        directory = EXP/model
        stored = model_files(model)
        audits = {}
        for suite, folds in SUITES.items():
            for fold in folds:
                result = receipts[fold.cutoff_date, fold.horizon_end]
                keys = stored[suite] if suite == "test" else stored[suite].loc[stored[suite].fold == fold.name]
                np.testing.assert_array_equal(keys.report_date, result.report_date)
                np.testing.assert_array_equal(keys[cv.PREDICTIONS], result[cv.PREDICTIONS])
                audits[fold.name] = {"cutoff": str(fold.cutoff_date.date()), "policy": result.attrs["policy"],
                                     **result.attrs["inner"]}
                if kind in ("comp", "city", "tier"):
                    detail_rows.append(result.assign(suite=suite, fold=fold.name))
        pd.concat(pure_rows, ignore_index=True).to_csv(directory/"pure_noqend_paths.csv", index=False)
        (directory/"inner_selection.json").write_text(json.dumps(audits, indent=2, allow_nan=False), encoding="utf-8")
        if detail_rows:
            pd.concat(detail_rows, ignore_index=True).to_csv(directory/"forecast_components.csv", index=False)
        print(f"Verified {model}", flush=True)


def _ledger_rows(kind, transformed=None):
    if kind not in ("comp", "tier", "city"):
        return None
    if transformed is None:
        return m._input_ledgers(kind)
    rows, profiles = transformed
    if kind == "comp":
        return m.b.RawCaps([rows])
    return LedgerCache(rows[RAW_FIELDS], profiles)


def _assert_same(path, reference):
    np.testing.assert_array_equal(path.report_date, reference.report_date)
    diff = np.abs(path[cv.PREDICTIONS].to_numpy()-reference[cv.PREDICTIONS].to_numpy()).max(axis=0)
    np.testing.assert_array_equal(diff, np.zeros(2))
    return {"max_P_diff_fen": diff[0], "max_R_diff_fen": diff[1], "max_abs_diff_fen": diff.max()}


def replay(kind):
    with threadpool_limits(limits=1):
        model = m.IDS[kind]
        panel = data.load_daily_panel()
        persisted = model_files(model)
        checks = []
        consumes = kind in ("comp", "tier", "city")
        if consumes:
            base = data.ROOT/"Purchase Redemption Data"
            rows = pd.read_csv(base/"user_balance_table.csv", engine="pyarrow")
            profiles = pd.read_csv(base/"user_profile_table.csv", usecols=["user_id", "city"], engine="pyarrow")
        for suite, fold in (("cv5", cv.CV5_FOLDS[3]), ("cv10", cv.CV10_FOLDS[6])):
            cutoff = fold.cutoff_date
            dirty = panel.copy()
            fields = list(data.OBSERVED_COLUMNS)
            assert len(fields) == 62 and set(fields) == set(panel)-set(CALENDAR_COLUMNS)-{"is_test"}
            suffix = dirty.report_date > cutoff
            for j, name in enumerate(fields):
                dirty.loc[suffix, name] = -dirty.loc[suffix, name].fillna(0).abs()-(j+1)*1000003
                assert dirty.loc[suffix, name].ne(panel.loc[suffix, name]).all()
            altered, count = None, 0
            if consumes:
                raw = rows.copy()
                later = rows.report_date > int(cutoff.strftime("%Y%m%d"))
                count = int(later.sum())
                raw_fields = raw.columns.drop("report_date")
                assert count and len(raw_fields) == 17
                for j, col in enumerate(raw_fields):
                    raw.loc[later, col] = -rows.loc[later, col].fillna(0).abs()-(j+1)*100003
                    assert raw.loc[later, col].ne(rows.loc[later, col]).all()
                altered = raw, profiles
            original = persisted[suite].loc[persisted[suite].fold == fold.name]
            for entry in ("canonical", "direct_full_panel"):
                # New bindings for each call, including raw aggregation and all inner paths.
                ledger = _ledger_rows(kind, altered) if consumes else None
                if entry == "canonical":
                    path = cv._forecast(dirty, fold, m.Binding(kind, ledger))
                else:
                    exposed = dirty[dirty.report_date.between(cutoff+m.DAY, fold.horizon_end)]
                    path = m.MODELS[model](dirty, exposed, cutoff, ledger=ledger)
                checks.append(dict(model=model, fold=fold.name, entry=entry, cutoff=str(cutoff.date()),
                                   panel_fields=62, panel_rows=int(suffix.sum()), raw_fields=17 if consumes else 0,
                                   raw_rows=count, **_assert_same(path, original)))
                del ledger
            if consumes:
                del altered, raw
            gc.collect()
        fold = cv.TEST_SPLIT
        train, future = data.make_causal_split(panel, fold.cutoff_date, fold.horizon_end)
        assert future.is_quarter_end_month.all()
        for flag in (True, False):
            path = m.MODELS[model](train, future.assign(is_quarter_end_month=flag), fold.cutoff_date)
            checks.append(dict(model=model, fold=fold.name, entry=f"future_flag_{flag}",
                               cutoff=str(fold.cutoff_date.date()), panel_fields=0, panel_rows=0, raw_fields=0,
                               raw_rows=0, **_assert_same(path, persisted["test"])))
        print(f"Fresh replays verified {model}", flush=True)
        return checks


def _scores(frame):
    scores = evaluate_predictions(frame)
    out = {k: scores["total_score_"+k] for k in ("lin", "pow15", "exp", "pow2", "composite")}
    out["steep"] = .5*(out["exp"]+out["pow2"])
    out["wmape_pct"] = 100*scores["w_mape"]
    for short, key in (("P", "p"), ("R", "r")):
        out[short+"_steep"] = .5*(scores[key+"_score_exp"]+scores[key+"_score_pow2"])
    return out


def _measure(paths, calendar):
    out = {}
    monthly = paths["cv5"]
    for suite, frame in (("cv4", monthly[monthly.fold.ne("m201406")]), ("cv5", monthly),
                         ("cv10", paths["cv10"])):
        means = pd.DataFrame([_scores(f) for _, f in frame.groupby("fold")]).mean()
        out.update({suite+"_"+k: v for k, v in means.items()})
    for fold, frame in monthly.groupby("fold"):
        out[fold+"_steep"] = _scores(frame)["steep"]
    for label in ("statutory_holiday", "pre_holiday_workday"):
        out["cv5_"+label+"_lin"] = _scores(monthly[monthly.eval_slice.eq(label)])["lin"]
    aug = monthly[monthly.fold.eq("m201408")]
    out.update({"aug_"+k: v for k, v in _scores(aug).items() if k in ("steep", "P_steep", "R_steep", "lin")})
    weekday = aug.report_date.dt.day_of_week
    for label, side, subset in (("P_vol", "purchase", aug), ("R_vol", "redeem", aug),
                                ("weP", "purchase", aug[weekday >= 5]), ("friP", "purchase", aug[weekday == 4]),
                                ("21_31_P", "purchase", aug[aug.report_date.dt.day >= 21])):
        out["aug_"+label+"_bias_pct"] = 100*(subset["pred_"+side].sum()/subset["true_"+side].sum()-1)
    sep = paths["test"].merge(calendar, on="report_date", validate="one_to_one")
    assert len(sep) == 30
    for which, rows in (("day", sep), ("wd", sep[sep.is_workday]), ("we", sep[sep.dow >= 5]),
                        ("Fri", sep[sep.dow == 4]), ("mid_autumn_", sep[sep.dom.between(6, 8)]),
                        *((f"d{d:02d}_", sep[sep.dom == d]) for d in (6, 7, 8, 28, 29, 30))):
        for letter, field in zip("PR", cv.PREDICTIONS):
            key = letter+"_day" if which == "day" else which+letter
            out[key] = rows[field].mean()/1e6
    out["wdR_10+"] = sep.loc[sep.is_workday & sep.dom.ge(10), "pred_redeem"].mean()/1e6
    return out


def report(before, after):
    panel = data.load_daily_panel()
    calendar = panel[["report_date", "dow", "dom", "is_workday", "eval_slice"]]
    rows, pairs, daily, verification, choices, tree_choices = [], [], [], [], [], []
    residuals = {"purchase": {}, "redeem": {}}
    def measure(label, name, variant, paths):
        row = dict(label=label, model=name, variant=variant, **_measure(paths, calendar))
        rows.append(row)
        f = paths["test"][["report_date", *cv.PREDICTIONS]].copy().merge(calendar, validate="one_to_one")
        f["P_wanyuan"] = f.pred_purchase/1e6
        f["R_wanyuan"] = f.pred_redeem/1e6
        daily.append(f.assign(label=label, model=name, variant=variant))
        return row
    master = measure("M7", M7, "master", model_files(M7))
    for i, kind in enumerate(m.KINDS, 1):
        label = f"S{i}"
        name, parent = m.IDS[kind], PARENTS[kind]
        dest = EXP/name
        original = model_files(parent)
        control = read(dest/"pure_noqend_paths.csv")
        pure_paths = {s: control[control.suite == s] for s in SUITES}
        original_row = measure(label+" original", parent, "w35_original", original)
        pure = measure(label+" pure", name, "pure_no_future_qend", pure_paths)
        paths = model_files(name)
        full = measure(label, name, "surgical", paths)
        normal_months = paths["cv5"].loc[paths["cv5"].fold.ne("m201406")].set_index(["fold","report_date"])
        for side, columns in residuals.items():
            columns[label] = normal_months["pred_"+side]/normal_months["true_"+side]-1
        for key, val in pure.items():
            if key in ("label", "model", "variant"):
                continue
            pairs.append(dict(family=kind, model=name, comparison="outer_diagnostic", metric=key,
                              M7=master[key], original=original_row[key], pure=val, surgical=full[key],
                              pure_minus_original=val-original_row[key], surgical_minus_pure=full[key]-val,
                              surgical_minus_M7=full[key]-master[key]))
        mask = control.fold.isin(["m201404", "m201405", "m201407", "m201408"])
        op = original["cv5"].loc[original["cv5"].fold.ne("m201406")]
        delta = abs(control.loc[mask, cv.PREDICTIONS].to_numpy()-op[cv.PREDICTIONS].to_numpy()).max()
        inner = json.loads((dest/"inner_selection.json").read_text(encoding="utf-8"))
        for fold, result in inner.items():
            cutoff = pd.Timestamp(result["cutoff"])
            assert all(pd.Timestamp(e) <= cutoff and s < e for s, e in result["spans"])
            if result["pure"] is not None:
                assert result["selected"] >= result["pure"]-1e-12
            pairs.append(dict(family=kind, model=name, comparison="inner_selection", fold=fold,
                              metric="steep", pure=result["pure"], surgical=result["selected"],
                              surgical_minus_pure=(result["selected"]-result["pure"] if result["spans"] else np.nan),
                              spans=json.dumps(result["spans"]), policy=json.dumps(result["policy"])))
            for step in result["stages"]:
                if kind == "gbdt" and step["stage"] == "alpha" and step["winner"]:
                    tree_choices.append(dict(fold=fold, alpha_P=step["value"][0], alpha_R=step["value"][1],
                                             pure=step["base"], clean_bag=step["score"],
                                             gain=step["score"]-step["base"], accepted=step["accepted"]))
                pairs.append(dict(family=kind, model=name, comparison="inner_candidate", fold=fold,
                                  metric="steep", stage=step["stage"], candidate=json.dumps(step["value"]),
                                  preceding_policy_score=step["base"], candidate_score=step["score"],
                                  candidate_gain=step["score"]-step["base"], selected_candidate=step["accepted"],
                                  candidate_fold_scores=json.dumps(step["fold_scores"]),
                                  winner_jan30_P_steep_gain=step.get("winner_jan30_P_steep_gain")))
        final = inner[cv.TEST_SPLIT.name]
        nondefault = {k:v for k,v in final["policy"].items() if v != getattr(m.PURE, k)}
        choices.append(dict(model=label, settled_pure=final["pure"], settled_selected=final["selected"],
                            gain=final["selected"]-final["pure"],
                            settings=json.dumps(nondefault) if nondefault else "pure"))
        verification.append(dict(model=label, cv4_pure_max_diff_fen=delta,
                                 cv4_gain=full["cv4_steep"]-pure["cv4_steep"],
                                 aug_Fri_abs_bias_gain_pp=abs(pure["aug_friP_bias_pct"])-abs(full["aug_friP_bias_pct"]),
                                 aug_WE_abs_bias_gain_pp=abs(pure["aug_weP_bias_pct"])-abs(full["aug_weP_bias_pct"]),
                                 aug_late_abs_bias_gain_pp=abs(pure["aug_21_31_P_bias_pct"])-abs(full["aug_21_31_P_bias_pct"]),
                                 cv4_ge_127=full["cv4_steep"] >= 127, cv4_ge_M7=full["cv4_steep"] >= master["cv4_steep"],
                                 wdR10_le_298=full["wdR_10+"] <= 298, d29R_le_370=full["d29_R"] <= 370,
                                 d30P_225_to_260=225 <= full["d30_P"] <= 260))
    comp = pd.DataFrame(rows).set_index("label")
    pd.DataFrame(pairs).to_csv(REPORT/"ablations.csv", index=False)
    comp.to_csv(REPORT/"comparison.csv")
    daily = pd.concat(daily, ignore_index=True)
    assert len(daily) == 22*30 and not daily.duplicated(["label", "report_date"]).any()
    daily.to_csv(REPORT/"sep_daily_comparison.csv", index=False)
    checks = pd.read_csv(REPORT/"cutoff_replays.csv")
    assert (len(checks) == 42 and checks.max_abs_diff_fen.eq(0).all()
            and not checks.duplicated(["model", "fold", "entry"]).any())
    for name in m.IDS.values():
        assert len(checks[checks.model == name]) == 6
    def table(frame):
        return frame.to_string(float_format=lambda v: f"{v:.3f}")
    v = pd.DataFrame(verification).set_index("model")
    s = pd.DataFrame(choices).set_index("model")
    labels = [f"S{i}" for i in range(1, 8)]
    lead = comp.loc[labels, "cv4_steep"].idxmax()
    all_three = v.filter(like="abs_bias_gain_pp").gt(0).all(axis=1) & v.cv4_gain.gt(0)
    aligned = v.index[v.cv4_ge_127 & v.wdR10_le_298 & v.d29R_le_370].tolist()
    correlations = []
    for side, columns in residuals.items():
        corr = pd.DataFrame(columns).corr().to_numpy()[np.triu_indices(len(columns), 1)]
        correlations.append(dict(side=side, pairs=len(corr), minimum=corr.min(), median=np.median(corr),
                                 maximum=corr.max()))
    blocks = [
        "Tianchi 231573 · W20D | 七个模型、纯季末对照与截止日重放",
        f"非六月 CV4 最高为 {lead} {comp.at[lead, 'cv4_steep']:.3f}，M7 为 {master['cv4_steep']:.3f}。"
        f"同时达到 CV4 ≥127、9月10日起工作日赎回 ≤298 和 9月29日赎回 ≤370 万元的模型为 {', '.join(aligned) or '无'}。"
        f"相对各自纯对照，CV4 steep 和八月周五、周末、21至31日三项申购绝对偏差同时改善的模型为 {', '.join(v.index[all_three]) or '无'}。",
        "各模型金额单位为万元/日（1 万元 = 1,000,000 分）。偏差按汇总金额 100×(预测/实际−1) 计算。"
        "wd 按官方工作日，we 按日历周六、周日，包含调休上班日。中秋取 9 月 6 至 8 日。"
        "CV4 为 4、5、7、8 月，CV5 包含 6 月，CV10 为固定滚动起点。套内一律等折平均。"
        "steep = (exp + pow2)/2，申购/赎回权重为 45%/55%。composite 含余弦曲线。wMAPE 为两侧 MAPE 的 45/55 加权，单位 %。",
        "pure 只关闭当前预测段季末旗标，保留训练历史、已结算的原版反馈、分层迁移、稀有节日、申购20万/赎回50万元截尾和再定价。"
        "原始的三个树实验没有同名的单一 bag；原版及纯对照均对三个引擎做逐日算术平均。"
        "surgical 使用每个起点自己的内层结果。外层结果用于诊断，设计承接已检查过这些月份的 Wave 3.5 和 W20 研究，"
        "也在实现及检查过程中查看了外层数据。无法据此估计独立测试集分数。九月没有真值，本次没有线上评分。",
        "模型和参照\n"+table(comp[["model","variant"]]),
    ]
    for suite in ("cv4", "cv5", "cv10"):
        cols = ["lin", "pow15", "exp", "pow2", "composite", "steep", "wmape_pct"]
        blocks.append(suite.upper()+" | 等折平均\n"+table(comp[[suite+"_"+c for c in cols]].set_axis(cols, axis=1)))
    blocks += ["逐月 steep\n"+table(comp[[f.name+"_steep" for f in cv.CV5_FOLDS]]),
               "八月留出月 | steep、分目标得分与金额偏差 %\n"+table(comp.filter(regex="^aug_")),
               "九月预测 | 均值\n"+table(comp[["P_day","R_day","wdP","wdR","wdR_10+","weP","weR","FriP"]]),
               "九月预测 | 中秋和月末\n"+table(comp.filter(regex="^(mid_autumn_|d(06|07|08|28|29|30)_)")),
               "纯对照复现、外层改善与数值目标 | bias gain >0 表示绝对偏差缩小\n"+table(v),
               "九月决策所用的已结算内层 steep | settings 仅列通过检验的改变\n"+table(s)]
    blocks += [
        "选择使用已结算、互不重叠的日历块，最多最近四块，含六月。首块为 3 月 16–31 日，树另含二月暖启动。"
        "从纯对照出发依次比较窗口、周内形状、月末形状、零售、申购及赎回分位；顺序固定。"
        "结构修正选择各阶段内层平均 steep 最高的候选，要求至少两个结算块且增益超过 0.35 分和配对标准误。"
        "S7 的残差强度直接最大化内层平均 steep，以纯对照作下界。设置、每折日期及所有候选分数见 ablations.csv 和各模型 inner_selection.json。"
        "分位数是有限候选中的历史选择，不能推论全部分布的最优值或固定的折价系数。",
        "申购月末修正对普通日拟合周期样条，三月权重从 1 降为 0.1，只补回后段下降收窄的部分。"
        "零售候选用截止日之前的活跃人数及消费增长，申购提升上限 4.5%。"
        "S1/4/5 对原生去季节化水平与周内残差调整；S2/3 在组合汇总和四层迁移之前施加调整。"
        "S6 从五个分项分别恢复季节、分位和涨势，在逐日计息之前调整。"
        "S4 保留 C2 特殊日预测。其余模型另测节前一天申购向历史节前金额比率收缩的候选，使用 31 日普通工作日中位数和四个单位的先验。"
        "长假仅有 2013-09-30 和 2014-01-30 两个过往样本。S1/2/3/5/7 对该候选另查 2014-01-25 起报的 01-30，"
        "只有该日申购 steep 不下降才可采用。S6 原生计息模型需要三月后的确认样本，节前参数仅用常规结算块检验。"
        "八月外层偏差不会触发九月的定值调整。9 月 30 日范围和两项赎回范围均只在产出后核对。",
        "S7 用截止日前不同历史起点的样本外锚残差训练 LightGBM、CatBoost、XGBoost；三种子，XGBoost 两个损失。"
        "新树训练和预测均去掉季末列和两项派生交互。每个目标的残差强度遍历 0、0.125、0.35、0.65、1，"
        "按联合 steep 与原生纯对照竞争。失败时回退纯对照。兼容旧树的预测矩阵在这三个旧位置填常数零，从不接入未来旗标。",
        "S7 内层残差缩放 | 按外层起点列出已结算数据上的分数；此表不使用该外层的答案。\n"
        +table(pd.DataFrame(tree_choices).set_index("fold")),
        "假日准确度 | CV5 池化线性分\n"+table(comp.loc[["S4 original","S4 pure","S4"],
                                       ["cv5_statutory_holiday_lin","cv5_pre_holiday_workday_lin"]]),
        "七种架构的外层误差相关性 | CV4 同日期有符号相对误差，两两 Pearson 相关\n"
        +table(pd.DataFrame(correlations).set_index("side")),
    ]
    details = read(EXP/m.IDS["comp"]/"forecast_components.csv")
    details = details.merge(panel[["report_date","share_amt"]].rename(columns={"share_amt":"actual_share"}), validate="many_to_one")
    share = []
    for suite in ("cv5", "cv10"):
        part = details.loc[details.suite == suite].copy()
        error = abs(part.share_amt/part.actual_share-1)*100
        share.append(dict(suite=suite, mean_fold_share_MAPE_pct=error.groupby(part.fold).mean().mean(),
                          pooled_share_MAPE_pct=error.mean(), max_ledger_error_fen=0))
        for fold in SUITES[suite]:
            frame = part.loc[part.fold == fold.name]
            _audit_ledger(frame, panel.loc[panel.report_date <= fold.cutoff_date])
    blocks += ["S6 现金分项和确认队列逐日复算 | 金额恒等式与利息精度\n"+table(pd.DataFrame(share).set_index("suite")),
               "每个模型的两个历史起点分别进行 canonical 和 direct_full_panel 独立冷启动；改变全部 62 个观测列，"
               "S2/S3/S6 另外改变严格晚于截止日的原始账本全部 17 个非日期字段（包括 user_id）。"
               "九月分别强制 True 与 False 后与保存值逐日比较。42 项结果见 cutoff_replays.csv。\n"
               +table(checks.groupby(["fold","entry"]).agg(models=("model","size"),max_abs_fen=("max_abs_diff_fen","max"))),
               "受保护文件 SHA-256（运行前 / 运行后）\n"+"\n".join(f"{name}  {before[name]}  {after[name]}" for name in before)]
    (REPORT/"summary_report.txt").write_text("\n\n".join(blocks)+"\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("all", "fit", "replay", "report"), default="all")
    parser.add_argument("--kinds", nargs="+", choices=m.KINDS, default=m.KINDS)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    start = hashes()
    REPORT.mkdir(exist_ok=True)
    if args.phase in ("all", "fit"):
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(evaluate, args.kinds))
    if args.phase in ("all", "replay"):
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            checks = [row for part in pool.map(replay, args.kinds) for row in part]
        table = pd.DataFrame(checks)
        path = REPORT/"cutoff_replays.csv"
        if set(args.kinds) != set(m.KINDS) and path.exists():
            previous = pd.read_csv(path)
            table = pd.concat([previous[~previous.model.isin(table.model)], table], ignore_index=True)
        temp = path.with_suffix(".tmp")
        table.to_csv(temp, index=False)
        temp.replace(path)
    if hashes() != start:
        raise RuntimeError("Protected file hashes changed during the run")
    if args.phase in ("all", "report"):
        report(start, hashes())


if __name__ == "__main__":
    main()
