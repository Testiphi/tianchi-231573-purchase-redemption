"""Evaluate and zero-leakage verify the Round 14 Option A clean official K=5.9189 model suite."""

from __future__ import annotations

import time
import numpy as np
import pandas as pd

from .cv import evaluate_and_save_model
from .data import load_daily_panel, make_causal_split
from .metrics import evaluate_predictions
from .models.r14_calm_official_suite import (
    fit_predict_r14_a1_postsplit_official,
    fit_predict_r14_c1_accounting_ucm_official,
    fit_predict_r14_d1_standalone_gbdt_official,
)

CALM4 = ("m201404", "m201405", "m201407", "m201408")
C10_CALM = ("r20140331", "r20140415", "r20140430", "r20140515", "r20140630", "r20140715", "r20140801")

MODELS = (
    ("r14_a1_postsplit_official_cn", "r14_periodic_official", fit_predict_r14_a1_postsplit_official),
    ("r14_c1_accounting_ucm_official_cn", "r14_kalman_official", fit_predict_r14_c1_accounting_ucm_official),
    ("r14_d1_standalone_gbdt_official_cn", "r14_standalone_gbdt_official", fit_predict_r14_d1_standalone_gbdt_official),
)


def verify_zero_leakage(panel: pd.DataFrame, model_id: str, fn) -> float:
    max_diff = 0.0
    for cutoff_str, end_str in (("2014-05-31", "2014-06-30"), ("2014-08-31", "2014-09-30")):
        cutoff = pd.Timestamp(cutoff_str)
        end = pd.Timestamp(end_str)
        tr1, fu1 = make_causal_split(panel, cutoff, end)
        p1 = fn(tr1, fu1, cutoff)
        trunc = panel.loc[panel["report_date"] <= cutoff].copy()
        fu2 = fu1.copy()
        fu2["is_quarter_end_month"] = ~fu2["is_quarter_end_month"].astype(bool)
        p2 = fn(trunc, fu2, cutoff)
        d = float(np.max(np.abs(p1[["pred_purchase", "pred_redeem"]].to_numpy()
                                - p2[["pred_purchase", "pred_redeem"]].to_numpy())))
        max_diff = max(max_diff, d)
    if max_diff > 1e-6:
        raise AssertionError(f"Leakage detected in {model_id}: max_diff={max_diff}")
    return max_diff


def main():
    panel = load_daily_panel()
    sep_cal = panel.loc[panel["is_test"]].copy().reset_index(drop=True)
    for model_id, family, fn in MODELS:
        t0 = time.time()
        max_diff = verify_zero_leakage(panel, model_id, fn)
        summary = evaluate_and_save_model(model_id, family, fn, panel=panel, run_cv10=True)
        dt = time.time() - t0
        f5 = summary["cv5_folds"]
        f10 = summary["cv10_folds"]
        cv4 = float(np.mean([f5[k]["total_score_official"] for k in CALM4]))
        cv4p = float(np.mean([f5[k]["p_score_official"] for k in CALM4]))
        cv4r = float(np.mean([f5[k]["r_score_official"] for k in CALM4]))
        cv5 = float(summary["cv5_mean"]["total_score_official"])
        m06 = float(f5["m201406"]["total_score_official"])
        r0315 = float(f10["r20140315"]["total_score_official"])
        c10c = float(np.mean([f10[k]["total_score_official"] for k in C10_CALM]))
        t9 = pd.read_csv(f"experiments/{model_id}/test_201409.csv", parse_dates=["report_date"])
        t9m = t9.merge(sep_cal[["report_date", "dow", "eval_slice"]], on="report_date")
        norm9 = t9m[t9m["eval_slice"].isin(["normal_workday", "normal_weekend"])]
        dom_p = float(np.std(np.log(norm9["pred_purchase"]) - norm9.groupby("dow")["pred_purchase"].transform(lambda s: np.log(s).mean())))
        dom_r = float(np.std(np.log(norm9["pred_redeem"]) - norm9.groupby("dow")["pred_redeem"].transform(lambda s: np.log(s).mean())))
        print(f"[{model_id}] {dt:.1f}s | CV4={cv4:.2f} (P={cv4p:.2f}, R={cv4r:.2f}) | CV5={cv5:.2f} | "
              f"m06={m06:.2f} | r0315={r0315:.2f} | C10c={c10c:.2f} | DOMsd=({dom_p:.3f},{dom_r:.3f}) | "
              f"Sep=({t9['pred_purchase'].mean()/1e8:.2f},{t9['pred_redeem'].mean()/1e8:.2f}) | leak={max_diff:.1e}")


if __name__ == "__main__":
    main()
