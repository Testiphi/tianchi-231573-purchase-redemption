"""Run the four component models and retain their out-of-fold ledgers and diagnostics."""

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.cv import CV5_FOLDS, CV10_FOLDS, TEST_SPLIT, evaluate_and_save_model
from src.data import CACHE, ROOT, load_daily_panel, make_causal_split
from src.metrics import evaluate_predictions, score_lin
from src.models.family_b_components import (
    COMPONENTS, DEFAULT_QUANTILES, MODELS, OUTPUT, QUANTILES, forecast_components,
)


FAMILY = "family_b_components"
DIAGNOSTICS = (*COMPONENTS, "share_amt", "mfd_daily_yield", "yBalance", "tBalance")
LABELS = {"comp_huber_simshare": "Huber", "comp_l1_simshare": "L1",
          "comp_lgbm_simshare": "LightGBM", "comp_turnover_simshare": "Turnover"}


def _csv(frame, path):
    frame.to_csv(path, index=False, date_format="%Y-%m-%d", encoding="utf-8")


def _ledger_frame(folds, predictions, observed=None):
    pieces = []
    for fold in folds:
        frame = predictions[fold.cutoff_date, fold.horizon_end].copy()
        frame.insert(0, "fold", fold.name)
        frame.insert(1, "cutoff_date", fold.cutoff_date)
        frame.insert(3, "horizon", np.arange(1, len(frame) + 1))
        if observed is not None:
            actual = observed.loc[frame["report_date"], list(DIAGNOSTICS)]
            frame[["true_" + c for c in DIAGNOSTICS]] = actual.to_numpy()
        pieces.append(frame)
    return pd.concat(pieces, ignore_index=True)


def _component_metrics(frame):
    rows = []
    for fold, group in [*frame.groupby("fold", sort=False), ("pooled", frame)]:
        for name in DIAGNOSTICS:
            true, pred = group["true_" + name], group[name]
            relative = pred / true - 1
            rows.append(dict(fold=fold, series=name, n=len(group),
                             mape=relative.abs().mean(), mean_relative_bias=relative.mean(),
                             volume_bias=pred.sum() / true.sum() - 1,
                             score_lin=30 * score_lin(relative.abs()).mean()))
    return pd.DataFrame(rows)


def _quantile_check(panel, primary):
    """Fixed candidate comparison on both OOF schemes; no holdout labels enter a fit."""
    observed = panel.set_index("report_date")
    rows = []
    for label in QUANTILES:
        predictions = primary if label == DEFAULT_QUANTILES else {}
        for scheme, folds in [("cv5", CV5_FOLDS), ("cv10", CV10_FOLDS)]:
            scores, ratios = [], []
            for fold in folds:
                key = (fold.cutoff_date, fold.horizon_end)
                if key not in predictions:
                    train, future = make_causal_split(panel, *key)
                    predictions[key] = forecast_components(train, future, key[0], "comp_l1_simshare",
                                                           quantiles=label)
                pred = predictions[key][OUTPUT].copy()
                true = observed.loc[pred["report_date"], ["total_purchase_amt", "total_redeem_amt"]]
                pred[["true_purchase", "true_redeem"]] = true.to_numpy()
                scores.append(evaluate_predictions(pred))
                ratios.append(pred.drop(columns="report_date").sum())
            mean = pd.DataFrame(scores).mean()
            totals = pd.DataFrame(ratios).sum()
            rows.append(dict(candidate=label, quantiles="/".join(map(str, QUANTILES[label])),
                             scheme=scheme, score_lin=mean.total_score_lin,
                             score_composite=mean.total_score_composite, w_mape=mean.w_mape,
                             p_mean_relative_bias=mean.p_bias, r_mean_relative_bias=mean.r_bias,
                             p_volume_bias=totals.pred_purchase / totals.true_purchase - 1,
                             r_volume_bias=totals.pred_redeem / totals.true_redeem - 1))
    return pd.DataFrame(rows)


def _print_scores(summary):
    scores = pd.DataFrame({
        "CV5 fold mean": summary["cv5_mean"], "CV5 recent": summary["cv5_recent_weighted"],
        "CV10 fold mean": summary["cv10_mean"], "August": summary["cv5_folds"]["m201408"],
    }).T
    columns = ["p_score_lin", "r_score_lin", "total_score_lin", "total_score_composite", "w_mape"]
    print(scores[columns].round(4).to_string())
    slices = pd.DataFrame({
        scheme: {k: v["total_score_lin"] for k, v in summary[scheme + "_by_slice"].items()}
        for scheme in ("cv5", "cv10")
    })
    print(slices.round(3).to_string())


def _report(summaries):
    dest = ROOT / "experiments" / "b5_comp_report"
    dest.mkdir(exist_ok=True)
    lines = ["# Family B 分量预测回测", "",
             "金额以分计。CV5 为 4–8 月五个自然月，CV10 为十个滚动 30 天窗口。"
             "两套窗口存在重叠，每折预测只用截点当天及以前的观测。线性分及复合分均以 300 分为满分。"
             "模型设定和分位点经过这些历史窗口比较，9 月线上分数未知。", ""]

    def table(headers, rows):
        lines.append("| " + " | ".join(headers) + " |")
        lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
        lines.extend("| " + " | ".join(map(str, row)) + " |" for row in rows)
        lines.append("")

    lines.extend(["## 总量", "",
                  "CV5、CV10 对各折等权。CV5 近期加权依次使用 10%、15%、20%、25%、30%。", ""])
    rows = []
    for s in summaries:
        for label, m in [("CV5", s["cv5_mean"]), ("CV5 近期加权", s["cv5_recent_weighted"]),
                         ("CV10", s["cv10_mean"]), ("8 月", s["cv5_folds"]["m201408"])]:
            rows.append([LABELS[s["model_id"]], label, *[f"{m[k]:.2f}" for k in
                         ("p_score_lin", "r_score_lin", "total_score_lin", "total_score_composite")],
                         f"{100 * m['w_mape']:.2f}%"])
    table(["模型", "窗口", "申购线性分", "赎回线性分", "加权线性分", "复合分", "加权 MAPE"], rows)
    names = [LABELS[s["model_id"]] for s in summaries]
    for key, title in [("cv5", "CV5"), ("cv10", "CV10")]:
        lines.extend([f"## {title} 各折线性分", ""])
        folds = summaries[0][key + "_folds"]
        table(["验证折"] + names, [
            [fold] + [f"{s[key + '_folds'][fold]['total_score_lin']:.2f}" for s in summaries]
            for fold in folds
        ])
        lines.extend([f"## {title} 日历切片线性分", "",
                      "月初月末为交叉切片。CV10 按预测截点与目标日的组合计数。", ""])
        slices = summaries[0][key + "_by_slice"]
        table(["切片", "样本数"] + names, [
            [k, v["n_days"]] + [f"{s[key + '_by_slice'][k]['total_score_lin']:.2f}" for s in summaries]
            for k, v in slices.items()
        ])
    lines.extend(["## CV5 分量和账本", "",
                  "合并五折的 153 天后计算。每格给出 MAPE 和单序列线性分。"
                  "收益用预测的报价和递推余额计算。", ""])
    table(["序列"] + names, [
        [col] + [f"{100 * m['mape']:.2f}% / {m['score_lin']:.2f}" for s in summaries
                 for m in [s["component_cv5_pooled"][col]]] for col in DIAGNOSTICS
    ])
    lines.extend(["## 分位数校准", "",
                  "分位点顺序为余额申购、银行卡申购、消费、转至余额、转至银行卡。"
                  "金额偏差按各窗口预测金额之和除以实际金额之和再减一。", ""])
    l1 = next(s for s in summaries if s["model_id"] == "comp_l1_simshare")
    directory = l1["extra_meta"]["experiment_directory"]
    comparison = pd.read_csv(dest.parent / directory / "quantile_comparison.csv")
    table(["分位点", "窗口", "线性分", "申购金额偏差", "赎回金额偏差"], [
        [r.quantiles, r.scheme.upper(), f"{r.score_lin:.2f}", f"{r.p_volume_bias:+.2%}",
         f"{r.r_volume_bias:+.2%}"] for r in comparison.itertuples()
    ])
    lines.extend(["采用的分位点为 " + " / ".join(map(str, QUANTILES[DEFAULT_QUANTILES])) + "。", "",
                  "## 逐日结果", ""])
    for s in summaries:
        path = "../" + s["extra_meta"]["experiment_directory"]
        lines.append(f"- {LABELS[s['model_id']]} · [完整指标]({path}/summary.json) · "
                     f"[CV5 账本]({path}/components_cv5.csv) · [CV10 账本]({path}/components_cv10.csv) · "
                     f"[9 月预测]({path}/test_201409.csv)")
    (dest / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _run(model_id, panel, directory):
    predictions = {}

    def fit_predict(train_df, future_df, cutoff_date):
        key = cutoff_date, future_df["report_date"].max()
        if key not in predictions:
            predictions[key] = forecast_components(train_df, future_df, cutoff_date, model_id)
        return predictions[key][OUTPUT].copy()

    # The shared evaluator uses its model_id argument as the literal directory.
    # Preserve the logical ID and the physical directory in the published summary.
    metadata = {"model_id": model_id, "experiment_directory": directory, "components": list(COMPONENTS)}
    if model_id == "comp_l1_simshare":
        metadata["quantiles"] = list(QUANTILES[DEFAULT_QUANTILES])
    summary = evaluate_and_save_model(directory, family=FAMILY, fit_predict_fn=fit_predict,
                                      panel=panel, run_cv10=True, extra_meta=metadata)
    dest = ROOT / "experiments" / directory
    observed = panel.set_index("report_date")
    summary["model_id"] = model_id
    for scheme, folds in (("cv5", CV5_FOLDS), ("cv10", CV10_FOLDS)):
        ledger = _ledger_frame(folds, predictions, observed)
        _csv(ledger, dest / f"components_{scheme}.csv")
        if scheme == "cv5":
            diagnostics = _component_metrics(ledger)
            _csv(diagnostics, dest / "component_scores_cv5.csv")
            pooled = diagnostics.loc[diagnostics.fold.eq("pooled")].set_index("series")
            summary["component_cv5_pooled"] = pooled.drop(columns="fold").T.to_dict()
    _csv(_ledger_frame([TEST_SPLIT], predictions), dest / "components_201409.csv")
    print(f"\n{model_id}", flush=True)
    _print_scores(summary)
    print("CV5 pooled diagnostics (MAPE in percent)")
    print(pooled.assign(mape_pct=100 * pooled.mape)[["mape_pct", "score_lin"]].round(3).to_string())
    if model_id == "comp_l1_simshare":
        comparison = _quantile_check(panel, predictions)
        _csv(comparison, dest / "quantile_comparison.csv")
        print(comparison.round(4).to_string(index=False))
    (dest / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return summary


def main():
    if not CACHE.is_file():
        raise FileNotFoundError(f"Family B requires the shared daily panel at {CACHE}")
    panel = load_daily_panel()
    summaries = []
    with threadpool_limits(limits=1):
        for index, model_id in enumerate(MODELS, start=1):
            summaries.append(_run(model_id, panel, f"b{index}_{model_id}"))
    _report(summaries)


if __name__ == "__main__":
    main()
