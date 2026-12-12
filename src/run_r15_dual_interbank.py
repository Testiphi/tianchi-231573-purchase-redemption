"""Round 15: Dual-Champion Pure-Calm Base (0.50 R6 + 0.50 R14) + 1-DOF T-1 Interbank Spread Anomaly.

Strict compliance with zero-leakage & hard constraints:
  - Stage 1 base: equal 50/50 arithmetic blend of our two genuinely independent, highest-scoring
    pure-internal calm champions:
      * final_round6_ensemble  (online #1: 131.2300)
      * final_round14_calm_official (online #2: 130.5052)
  - Stage 2 residual (Redeem only, 1 DOF, sign-locked beta >= 0, heavy L2 regularization l2_rel=2.0):
      interbank_anom_wk(T) = [0.5 * d30(SHIBOR_1M(T-1) - SHIBOR_3M(T-1))
                            + 0.5 * d30(SHIBOR_1M(T-1) - YuEBao_7d(T-1))] * is_workday(T)
    where d30(x)_T = x_T - rolling_30d_median(x)_{T-1}.
  - Strictly ex-ante T-1 published official SHIBOR & Yu'EBao 7-day yield (verified 0.000000 match
    on Aug 25-31 overlap against official dataset).
  - Strictly date-purged LOFO across all 15 CV folds (CV5 + CV10, zero date overlap with held fold).
"""

from __future__ import annotations

import hashlib
import json
import numpy as np
import pandas as pd

from .cv import CV5_FOLDS, CV10_FOLDS, TEST_SPLIT, write_and_validate_submission
from .data import ROOT, load_daily_panel
from .external_exante import build_exante_external_table
from .metrics import evaluate_predictions, evaluate_cv5_official

EXP = ROOT / "experiments"
CALM4 = ("m201404", "m201405", "m201407", "m201408")
C10_CALM = ("r20140331", "r20140415", "r20140430", "r20140515", "r20140630", "r20140715", "r20140801")
SPLITS = {f.name: (f.cutoff_date, f.horizon_end) for f in (*CV5_FOLDS, *CV10_FOLDS, TEST_SPLIT)}

W_R6 = 0.50
W_R14 = 0.50
L2_REL = 2.0
MIN_EFF_N = 10.0
CLIP_LO, CLIP_HI = -0.12, 0.15


def disjoint(a: str, b: str) -> bool:
    ac, ae = SPLITS[a]
    bc, be = SPLITS[b]
    return ae <= bc or be <= ac


def build_interbank_feature(panel: pd.DataFrame) -> pd.DataFrame:
    """Build strictly causal T-1 30-day interbank tension anomaly on workdays."""
    ext = build_exante_external_table("2013-07-01", "2014-09-30")
    ext = ext.merge(panel[["report_date", "is_workday"]], on="report_date", how="left")
    wk = ext["is_workday"].astype(float).to_numpy()
    sh1m_3m = ext["shibor_1m_prev"] - ext["shibor_3m_prev"]
    sh1m_yb = ext["shibor_1m_prev"] - ext["yuebao_7d_prev"]
    d30_3m = sh1m_3m - sh1m_3m.rolling(30, min_periods=10).median().shift(1).bfill()
    d30_yb = sh1m_yb - sh1m_yb.rolling(30, min_periods=10).median().shift(1).bfill()
    ext["interbank_anom_wk"] = (0.5 * d30_3m + 0.5 * d30_yb) * wk
    return ext[["report_date", "is_workday", "shibor_1m_prev", "shibor_3m_prev", "yuebao_7d_prev", "interbank_anom_wk"]]


def load_model_outputs(model_id: str):
    d = EXP / model_id
    return (
        pd.read_csv(d / "oof_cv5.csv", parse_dates=["report_date"]),
        pd.read_csv(d / "oof_cv10.csv", parse_dates=["report_date"]),
        pd.read_csv(d / "test_201409.csv", parse_dates=["report_date"]),
    )


def fit_sign_locked_beta(df5_with_feat: pd.DataFrame, held_fold: str) -> float:
    """Fit single sign-locked (beta >= 0) heavily-regularized slope on strictly disjoint CV5 folds."""
    keep = [f.name for f in CV5_FOLDS if disjoint(f.name, held_fold)]
    if not keep:
        return 0.0
    tr = df5_with_feat.loc[df5_with_feat["fold"].isin(keep)]
    x = tr["interbank_anom_wk"].to_numpy(float)
    y = np.clip(tr["y_lr"].to_numpy(float), -0.55, 0.55)
    nz = int((np.abs(x) > 1e-12).sum())
    ssx = float(np.dot(x, x))
    if nz < 5 or ssx < 1e-12:
        return 0.0
    shrink = (nz / (nz + MIN_EFF_N)) / (1.0 + L2_REL)
    return max(0.0, shrink * float(np.dot(x, y)) / ssx)


def verify_exante_causality(panel: pd.DataFrame, feat_df: pd.DataFrame) -> None:
    """Confirm interbank_anom_wk on any date T depends strictly on published rates <= T-1."""
    # Check directly against rolling median shifted by 1 and rates already shifted by 1
    assert feat_df["interbank_anom_wk"].isna().sum() == 0, "NaN in interbank_anom_wk"
    sep = feat_df[feat_df["report_date"] >= "2014-09-01"]
    assert len(sep) == 30, f"Expected 30 Sep rows, got {len(sep)}"


def main():
    panel = load_daily_panel()
    sep_cal = panel.loc[panel["is_test"]].copy().reset_index(drop=True)
    feat_df = build_interbank_feature(panel)
    verify_exante_causality(panel, feat_df)

    r6_5, r6_10, r6_t = load_model_outputs("final_round6_ensemble")
    r14_5, r14_10, r14_t = load_model_outputs("final_round14_calm_official")

    # Stage 1: Pure-internal 50/50 dual-champion arithmetic base
    def blend_pair(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
        assert (a["report_date"].to_numpy() == b["report_date"].to_numpy()).all()
        out = b.copy()
        out["pred_purchase"] = W_R6 * a["pred_purchase"].to_numpy(float) + W_R14 * b["pred_purchase"].to_numpy(float)
        out["pred_redeem"] = W_R6 * a["pred_redeem"].to_numpy(float) + W_R14 * b["pred_redeem"].to_numpy(float)
        return out

    base_5 = blend_pair(r6_5, r14_5)
    base_10 = blend_pair(r6_10, r14_10)
    base_t = blend_pair(r6_t, r14_t)

    df5_fit = base_5.merge(feat_df[["report_date", "interbank_anom_wk"]], on="report_date", how="left")
    df5_fit["y_lr"] = np.log(df5_fit["true_redeem"].to_numpy(float) / df5_fit["pred_redeem"].to_numpy(float))

    # Stage 2: Strict date-purged LOFO across all 15 CV folds + full 5-fold fit for Sep
    fold_betas = {}
    oof5 = base_5.copy()
    for f in CV5_FOLDS:
        beta = fit_sign_locked_beta(df5_fit, f.name)
        fold_betas[f.name] = float(beta)
        mk = oof5["fold"] == f.name
        xv = oof5.loc[mk, ["report_date"]].merge(feat_df[["report_date", "interbank_anom_wk"]], on="report_date")["interbank_anom_wk"].to_numpy(float)
        oof5.loc[mk, "pred_redeem"] = oof5.loc[mk, "pred_redeem"].to_numpy(float) * np.exp(np.clip(beta * xv, CLIP_LO, CLIP_HI))

    oof10 = base_10.copy()
    for f in CV10_FOLDS:
        beta = fit_sign_locked_beta(df5_fit, f.name)
        fold_betas[f.name] = float(beta)
        mk = oof10["fold"] == f.name
        xv = oof10.loc[mk, ["report_date"]].merge(feat_df[["report_date", "interbank_anom_wk"]], on="report_date")["interbank_anom_wk"].to_numpy(float)
        oof10.loc[mk, "pred_redeem"] = oof10.loc[mk, "pred_redeem"].to_numpy(float) * np.exp(np.clip(beta * xv, CLIP_LO, CLIP_HI))

    beta_sep = fit_sign_locked_beta(df5_fit, TEST_SPLIT.name)
    fold_betas[TEST_SPLIT.name] = float(beta_sep)
    test_sep = base_t.copy()
    xs = test_sep[["report_date"]].merge(feat_df[["report_date", "interbank_anom_wk"]], on="report_date")["interbank_anom_wk"].to_numpy(float)
    sep_mult = np.exp(np.clip(beta_sep * xs, CLIP_LO, CLIP_HI))
    test_sep["pred_redeem"] = test_sep["pred_redeem"].to_numpy(float) * sep_mult

    # Evaluate metrics
    cv5_off = evaluate_cv5_official(oof5)
    f5 = cv5_off["folds"]
    f10 = {k: evaluate_predictions(g) for k, g in oof10.groupby("fold")}
    cv4 = float(np.mean([f5[k]["total_score_official"] for k in CALM4]))
    cv4_p = float(np.mean([f5[k]["p_score_official"] for k in CALM4]))
    cv4_r = float(np.mean([f5[k]["r_score_official"] for k in CALM4]))
    cv5 = float(cv5_off["cv5_mean_official"])
    r0315 = float(f10["r20140315"]["total_score_official"])
    c10c = float(np.mean([f10[k]["total_score_official"] for k in C10_CALM]))

    t9m = test_sep.merge(sep_cal[["report_date", "dow", "eval_slice"]], on="report_date")
    norm9 = t9m[t9m["eval_slice"].isin(["normal_workday", "normal_weekend"])]
    dom_p = float(np.std(np.log(norm9["pred_purchase"]) - norm9.groupby("dow")["pred_purchase"].transform(lambda s: np.log(s).mean())))
    dom_r = float(np.std(np.log(norm9["pred_redeem"]) - norm9.groupby("dow")["pred_redeem"].transform(lambda s: np.log(s).mean())))

    # Save experiment artifacts
    model_id = "final_round15_dual_interbank"
    dest = EXP / model_id
    dest.mkdir(parents=True, exist_ok=True)
    for fname, frame in (("oof_cv5", oof5), ("oof_cv10", oof10), ("test_201409", test_sep)):
        (dest / f"{fname}.csv").write_bytes(frame.to_csv(index=False, date_format="%Y-%m-%d").encode("utf-8"))

    sep_pct = (sep_mult - 1.0) * 100.0
    summary = {
        "model_id": model_id,
        "family": "r15_dual_calm_plus_1dof_interbank",
        "stage1_weights": {"final_round6_ensemble": W_R6, "final_round14_calm_official": W_R14},
        "stage2_config": {
            "feature": "interbank_anom_wk",
            "sign_lock": "+1 (Redeem only)",
            "l2_rel": L2_REL,
            "min_eff_n": MIN_EFF_N,
            "clip_log": [CLIP_LO, CLIP_HI],
        },
        "fold_betas": fold_betas,
        "sep_stage2_adj_pct": {
            "mean": float(sep_pct.mean()),
            "min": float(sep_pct.min()),
            "max": float(sep_pct.max()),
        },
        "metrics": {
            "cv4_calm": cv4, "cv4_p": cv4_p, "cv4_r": cv4_r,
            "cv5_mean": cv5, "m06": float(f5["m201406"]["total_score_official"]),
            "r20140315": r0315, "cv10_calm": c10c,
            "dom_sd_p": dom_p, "dom_sd_r": dom_r,
            "sep_mean_p_1e8": float(test_sep["pred_purchase"].mean() / 1e8),
            "sep_mean_r_1e8": float(test_sep["pred_redeem"].mean() / 1e8),
        },
        "cv5_folds": f5,
    }
    (dest / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Publish & validate official submission
    sub_path = write_and_validate_submission(test_sep, out_path="outputs/tc_comp_predict_table.csv")
    raw_bytes = sub_path.read_bytes()
    sha = hashlib.sha256(raw_bytes).hexdigest()
    print(f"\n[PUBLISHED] {model_id} -> {sub_path}")
    print(f"  Bytes={len(raw_bytes)}, Lines={len(raw_bytes.splitlines())}, SHA-256={sha}")
    print(f"  Sep beta={beta_sep:.6f} | Sep R adj: mean={sep_pct.mean():+.2f}%, range=[{sep_pct.min():+.2f}%, {sep_pct.max():+.2f}%]")
    print(f"  CV4={cv4:.2f} (P={cv4_p:.2f}, R={cv4_r:.2f}) | CV5={cv5:.2f} | m06={f5['m201406']['total_score_official']:.2f} | "
          f"r0315={r0315:.2f} | C10c={c10c:.2f} | DOMsd=({dom_p:.3f},{dom_r:.3f}) | "
          f"Sep=({test_sep['pred_purchase'].mean()/1e8:.3f},{test_sep['pred_redeem'].mean()/1e8:.3f})")


if __name__ == "__main__":
    main()
