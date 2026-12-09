"""Step 1 & Step 2 verification script: official K=5.9189 curve audit + 4 negative calibrations."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from .metrics import K_OFFICIAL, evaluate_cv5_official, evaluate_predictions, score_official


ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"

SUBMITTED_10 = [
    ("final_master_ensemble", 115.6586),
    ("final_round2_ensemble", 126.1000),
    ("final_round3_ensemble", 125.0394),
    ("final_round4_ensemble", 126.2239),
    ("final_round5_ensemble", 121.5511),
    ("final_round6_ensemble", 131.2300),
    ("final_round7_ensemble", 129.7056),
    ("final_round8_ensemble", 126.8574),
    ("final_round9_ensemble", 128.7194),
    ("final_round10_ensemble", 129.9893),
]


def check_curve_points():
    print(f"=== STEP 1A: OFFICIAL CURVE POINT-VALUE & CROSS-CHECK (K={K_OFFICIAL}) ===")
    expected = [
        (0.00, 10.000), (0.01, 9.308), (0.02, 8.656), (0.05, 6.916),
        (0.08, 5.459), (0.10, 4.622), (0.15, 2.916), (0.20, 1.646), (0.30, 0.000),
    ]
    for e, tgt in expected:
        got = float(score_official(e))
        diff = abs(got - tgt)
        assert diff < 0.01, f"Point check failed at e={e}: got={got}, tgt={tgt}"
        print(f"  e={e:.2f} -> f(e)={got:6.3f} (target {tgt:6.3f}, diff={diff:.4f}) PASS")

    c1 = float(score_official(0.01) * 30.0)
    c2 = float(score_official(0.10) * 30.0)
    c3 = float(score_official(0.05) * 30.0)
    c4 = float(10.0 - score_official(0.01))
    print(f"  Cross-check 1: f(0.01)*30 = {c1:.2f} (expected 279.2)")
    print(f"  Cross-check 2: f(0.10)*30 = {c2:.2f} (expected 138.7)")
    print(f"  Cross-check 3: f(0.05)*30 = {c3:.2f} (expected 207.5)")
    print(f"  Cross-check 4: 10-f(0.01) = {c4:.3f} (expected 0.692)")
    assert abs(c1 - 279.2) < 0.1 and abs(c2 - 138.7) < 0.1 and abs(c3 - 207.5) < 0.1 and abs(c4 - 0.692) < 0.005


def check_10_rounds():
    print("\n=== STEP 1B: 10 SUBMITTED ROUNDS + R11 (OLD LIN vs OFFICIAL CV_NEW vs ONLINE) ===")
    rows = []
    for name, online in [*SUBMITTED_10, ("final_round11_ensemble", np.nan)]:
        df = pd.read_csv(EXP / name / "oof_cv5.csv", parse_dates=["report_date"])
        res = evaluate_cv5_official(df)
        f = res["folds"]
        rows.append(dict(
            model=name,
            online=online,
            cv5_lin=res["cv5_mean_lin"],
            cv5_new=res["cv5_mean_official"],
            min_fold=res["cv5_min_fold"],
            min_sc=res["cv5_min_official"],
            min_ratio=res["min_to_mean_ratio"],
            m06_sc=f["m201406"]["total_score_official"],
            m06_zero=f["m201406"]["zero_days_p"] + f["m201406"]["zero_days_r"],
            tot_zero=res["zero_days_total"],
            wmape=res["cv5_wmape"] * 100.0,
            sigma_w=res["cv5_sigma_weighted"],
            sigma_p=res["cv5_sigma_pooled"],
        ))
    tbl = pd.DataFrame(rows)
    print(tbl.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    sub = tbl.iloc[:10]
    mean_on = sub["online"].mean()
    mean_lin = sub["cv5_lin"].mean()
    mean_new = sub["cv5_new"].mean()
    sp = spearmanr(sub["cv5_new"], sub["online"])
    pr = pearsonr(sub["cv5_new"], sub["online"])
    print(f"\n  10-Round Online mean    : {mean_on:.2f}")
    print(f"  10-Round Old LIN CV mean: {mean_lin:.2f} (bias = {mean_lin - mean_on:+.2f})")
    print(f"  10-Round Official CV_new: {mean_new:.2f} (bias = {mean_new - mean_on:+.2f})")
    print(f"  Spearman(CV_new, Online): {sp.statistic:.4f} (p={sp.pvalue:.4f})")
    print(f"  Pearson(CV_new, Online) : {pr.statistic:.4f} (p={pr.pvalue:.4f})")
    assert abs(mean_new - mean_on) < 10.0, "Official curve bias exceeded +/-10 pts!"
    print("  STEP 1 VERIFICATION: PASS (bias within +/-10 pts!)")


def check_step2_negative_calibrations():
    print("\n=== STEP 2: SELF-PROOF THAT 4 CALIBRATIONS ON R6 ARE ALL NEGATIVE ===")
    df = pd.read_csv(EXP / "final_round6_ensemble" / "oof_cv5.csv", parse_dates=["report_date"])
    df["dom"] = df["report_date"].dt.day
    df["dow"] = df["report_date"].dt.day_of_week

    base = evaluate_cv5_official(df)["cv5_mean_official"]
    print(f"  0. Original R6 CV_new                           : {base:.2f}")

    # 1. Global level calibration (true.mean() / pred.mean() or ratio mean -> check user's P*1.070, R*1.088 & mean ratio)
    d1 = df.copy()
    kp = float((df["true_purchase"] / df["pred_purchase"]).mean())
    kr = float((df["true_redeem"] / df["pred_redeem"]).mean())
    d1["pred_purchase"] *= kp
    d1["pred_redeem"] *= kr
    s1 = evaluate_cv5_official(d1)["cv5_mean_official"]
    print(f"  1. Global level (P*{kp:.3f}, R*{kr:.3f})         : {s1:.2f} (delta = {s1 - base:+.2f})")

    # 2. By DOM (1..31) mean ratio
    d2 = df.copy()
    for side, pcol, tcol in [("P", "pred_purchase", "true_purchase"), ("R", "pred_redeem", "true_redeem")]:
        fac = df.groupby("dom").apply(lambda g: (g[tcol] / g[pcol]).mean(), include_groups=False)
        d2[pcol] *= d2["dom"].map(fac)
    s2 = evaluate_cv5_official(d2)["cv5_mean_official"]
    print(f"  2. By DOM (1..31) mean-ratio calibration        : {s2:.2f} (delta = {s2 - base:+.2f})")

    # 3. By DOW (0..6) mean ratio
    d3 = df.copy()
    for side, pcol, tcol in [("P", "pred_purchase", "true_purchase"), ("R", "pred_redeem", "true_redeem")]:
        fac = df.groupby("dow").apply(lambda g: (g[tcol] / g[pcol]).mean(), include_groups=False)
        d3[pcol] *= d3["dow"].map(fac)
    s3 = evaluate_cv5_official(d3)["cv5_mean_official"]
    print(f"  3. By DOW (0..6) mean-ratio calibration         : {s3:.2f} (delta = {s3 - base:+.2f})")

    # 4. Per-fold level mean ratio
    d4 = df.copy()
    for side, pcol, tcol in [("P", "pred_purchase", "true_purchase"), ("R", "pred_redeem", "true_redeem")]:
        fac = df.groupby("fold").apply(lambda g: (g[tcol] / g[pcol]).mean(), include_groups=False)
        d4[pcol] *= d4["fold"].map(fac)
    s4 = evaluate_cv5_official(d4)["cv5_mean_official"]
    print(f"  4. Per-fold level mean-ratio calibration        : {s4:.2f} (delta = {s4 - base:+.2f})")

    # Also test strict leave-one-fold-out optimal official-score scalar calibration to prove even OOF optimal scalar gives ~0/negative!
    d5 = df.copy()
    folds = sorted(df["fold"].unique())
    for f in folds:
        tr = df[df["fold"] != f]
        for pcol, tcol in [("pred_purchase", "true_purchase"), ("pred_redeem", "true_redeem")]:
            grid = np.linspace(0.92, 1.08, 81)
            best_g = max(grid, key=lambda g: score_official(np.abs(g * tr[pcol].to_numpy() - tr[tcol].to_numpy()) / tr[tcol].to_numpy()).mean())
            d5.loc[d5["fold"] == f, pcol] *= best_g
    s5 = evaluate_cv5_official(d5)["cv5_mean_official"]
    print(f"  5. Strict LOFO official-optimal global scalar   : {s5:.2f} (delta = {s5 - base:+.2f})")
    assert s1 < base and s2 < base and s3 < base and s4 < base
    print("  STEP 2 VERIFICATION: PASS (all 4 bias calibrations strictly negative!)")


if __name__ == "__main__":
    check_curve_points()
    check_10_rounds()
    check_step2_negative_calibrations()
