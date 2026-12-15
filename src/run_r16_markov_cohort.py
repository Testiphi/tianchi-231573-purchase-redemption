"""Run, zero-leakage verify, and orthogonality-audit Round 16 Markov-Activity & Tenure-Cohort models."""

from __future__ import annotations

import time
import numpy as np
import pandas as pd

from .cv import evaluate_and_save_model, CV5_FOLDS, CV10_FOLDS
from .data import load_daily_panel, make_causal_split
from .metrics import evaluate_predictions
from .models.r16_markov_cohort import (
    MicroStateLedger,
    get_default_ledger,
    fit_predict_r16_m1_markov_activity_cohort,
    fit_predict_r16_m2_tenure_profile_cohort,
)

CALM4 = ("m201404", "m201405", "m201407", "m201408")
C10_CALM = ("r20140331", "r20140415", "r20140430", "r20140515", "r20140630", "r20140715", "r20140801")


def verify_truncated_raw_zero_leakage(panel: pd.DataFrame, model_id: str, fn, full_ledger: MicroStateLedger) -> float:
    """TRUE raw-file truncated replay: build a brand-new MicroStateLedger from raw rows <= 2014-05-31
    and verify 0.00-fen bit-exact identity against the full-panel ledger + future Q-end flip!
    """
    cutoff = pd.Timestamp("2014-05-31")
    end = pd.Timestamp("2014-06-30")
    tr1, fu1 = make_causal_split(panel, cutoff, end)
    p1 = fn(tr1, fu1, cutoff, ledger=full_ledger)

    # Fresh ledger built STRICTLY from raw rows <= 2014-05-31 (ZERO June-August rows ever loaded!)
    trunc_ledger = MicroStateLedger.load("2014-05-31")
    fu2 = fu1.copy()
    fu2["is_quarter_end_month"] = ~fu2["is_quarter_end_month"].astype(bool)
    p2 = fn(tr1, fu2, cutoff, ledger=trunc_ledger)

    d = float(np.max(np.abs(p1[["pred_purchase", "pred_redeem"]].to_numpy()
                            - p2[["pred_purchase", "pred_redeem"]].to_numpy())))
    if d > 1e-6:
        raise AssertionError(f"Leakage detected in {model_id}: max_diff={d}")
    return d


def main():
    panel = load_daily_panel()
    sep_cal = panel.loc[panel["is_test"]].copy().reset_index(drop=True)
    t_load = time.time()
    ledger = get_default_ledger()
    print(f"Loaded MicroStateLedger ({len(ledger.df):,} rows) in {time.time() - t_load:.1f}s")

    models = (
        ("r16_m1_markov_activity_cohort_cn", "r16_markov_activity", fit_predict_r16_m1_markov_activity_cohort),
        ("r16_m2_tenure_profile_cohort_cn", "r16_tenure_cohort", fit_predict_r16_m2_tenure_profile_cohort),
    )

    for model_id, family, fn in models:
        t0 = time.time()
        leak = verify_truncated_raw_zero_leakage(panel, model_id, fn, ledger)
        wrapped = lambda tr, fu, cut, _fn=fn: _fn(tr, fu, cut, ledger=ledger)
        summary = evaluate_and_save_model(model_id, family, wrapped, panel=panel, run_cv10=True)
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
              f"Sep=({t9['pred_purchase'].mean()/1e8:.3f},{t9['pred_redeem'].mean()/1e8:.3f}) | leak={leak:.1e}")
        print("  CV5 folds:", " ".join(f"{k[-2:]}:{f5[k]['total_score_official']:.1f}" for k in sorted(f5)))

    # Orthogonality & complementarity check vs R6, R14, R15
    print("\n=== ORTHOGONALITY (CALM4 LOG-ERROR CORR) & BLEND TEST vs R6 / R14 / R15 ===")
    refs = ["final_round6_ensemble", "final_round14_calm_official", "final_round15_dual_interbank",
            "r16_m1_markov_activity_cohort_cn", "r16_m2_tenure_profile_cohort_cn"]
    o5s = {m: pd.read_csv(f"experiments/{m}/oof_cv5.csv", parse_dates=["report_date"]) for m in refs}
    o10s = {m: pd.read_csv(f"experiments/{m}/oof_cv10.csv", parse_dates=["report_date"]) for m in refs}
    t9s = {m: pd.read_csv(f"experiments/{m}/test_201409.csv", parse_dates=["report_date"]) for m in refs}

    for side, pc, tc in [("PURCHASE", "pred_purchase", "true_purchase"), ("REDEEM", "pred_redeem", "true_redeem")]:
        mat = {}
        for m in refs:
            c = o5s[m][o5s[m]["fold"] != "m201406"]
            mat[m[:12]] = np.log(c[pc].to_numpy() / c[tc].to_numpy())
        print(f"\n-- {side} calm4 log-error corr --")
        print(pd.DataFrame(mat).corr().to_string(float_format=lambda x: f"{x:.3f}"))

    print("\n-- Complementarity Test: adding R16 Markov / Tenure to R6, R14, R15 (strictly zero-DOF blends) --")
    def eval_mix(label, weights_dict):
        df5 = o5s["final_round6_ensemble"].copy()
        df10 = o10s["final_round6_ensemble"].copy()
        dft = t9s["final_round6_ensemble"].copy()
        for dst, store in ((df5, o5s), (df10, o10s), (dft, t9s)):
            dst["pred_purchase"] = sum(w * store[m]["pred_purchase"].to_numpy() for m, w in weights_dict.items())
            dst["pred_redeem"] = sum(w * store[m]["pred_redeem"].to_numpy() for m, w in weights_dict.items())
        f5 = {k: evaluate_predictions(g)["total_score_official"] for k, g in df5.groupby("fold")}
        f10 = {k: evaluate_predictions(g)["total_score_official"] for k, g in df10.groupby("fold")}
        cv4 = np.mean([f5[k] for k in CALM4])
        cv5 = np.mean(list(f5.values()))
        c10c = np.mean([f10[k] for k in C10_CALM])
        print(f"  {label:38s} | CV4={cv4:6.2f} CV5={cv5:6.2f} m06={f5['m201406']:5.1f} "
              f"r0315={f10['r20140315']:5.1f} C10c={c10c:6.2f} | Sep=({dft['pred_purchase'].mean()/1e8:.3f},{dft['pred_redeem'].mean()/1e8:.3f})")

    eval_mix("R6 (131.23)", {"final_round6_ensemble": 1.0})
    eval_mix("R14 (130.51)", {"final_round14_calm_official": 1.0})
    eval_mix("R15 (131.20)", {"final_round15_dual_interbank": 1.0})
    eval_mix("0.80 R14 + 0.20 R16_Markov", {"final_round14_calm_official": 0.80, "r16_m1_markov_activity_cohort_cn": 0.20})
    eval_mix("0.80 R14 + 0.20 R16_Tenure", {"final_round14_calm_official": 0.80, "r16_m2_tenure_profile_cohort_cn": 0.20})
    eval_mix("0.75 R15 + 0.15 Markov + 0.10 Tenure", {"final_round15_dual_interbank": 0.75, "r16_m1_markov_activity_cohort_cn": 0.15, "r16_m2_tenure_profile_cohort_cn": 0.10})
    eval_mix("0.40 R6 + 0.40 R14 + 0.20 Markov", {"final_round6_ensemble": 0.40, "final_round14_calm_official": 0.40, "r16_m1_markov_activity_cohort_cn": 0.20})


if __name__ == "__main__":
    main()
