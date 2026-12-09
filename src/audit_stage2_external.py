"""Stage 2 Sign-Constrained L2 Ridge on Stage-1 Log-Residuals with Strict LOFO Verification.

Tests both BASE-0 (calm multi-paradigm internal, NO hardcoded calendar Q-end) and BASE-Q
(internal + causal calendar Q-end H2), evaluating EVERY external feature via strict LOFO:
fold k's signed ridge weights are trained EXCLUSIVELY on the other 4 folds (never seeing fold k!).
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .cv import CV5_FOLDS, TEST_SPLIT
from .data import load_daily_panel
from .external_exante import build_exante_external_table
from .metrics import evaluate_cv5_official
from .models.r12_channel_spike import DAY, causal_qend_redeem_multiplier
from .models.r8_periodic_clean import ROOT


EXP = ROOT / "experiments"


def fit_signed_ridge(X, y, bounds, l2_rel=0.35, min_l2=1.5):
    """Exact sign-constrained L2 ridge with scale-aware per-column regularization.

    Using per-column penalty `alpha_j = max(min_l2, l2_rel * sum(X_j^2))` prevents rare but
    high-signal events (like IPO subscription days or PBOC cuts) from being shrunk to 3% while
    still shrinking noisy continuous series strongly (shrinkage ~ 1 / (1 + l2_rel) ~ 0.74 max)!
    """
    p = X.shape[1]
    if p == 0:
        return np.zeros(0)
    col_ss = np.sum(X * X, axis=0)
    alphas = np.maximum(min_l2, l2_rel * col_ss)

    def obj(b):
        r = X @ b - y
        val = 0.5 * float(r @ r) + 0.5 * float(alphas @ (b * b))
        grad = X.T @ r + alphas * b
        return val, grad

    res = minimize(obj, np.zeros(p), jac=True, method="L-BFGS-B", bounds=bounds)
    return res.x


def build_stage1_bases(panel):
    """Build clean, zero-CV-tuned pure-internal Stage 1 baselines (equal geometric mean)."""
    names = [
        "final_round6_ensemble",
        "r7_b2_tier_turnover_decoupled",
        "r11_c1_accounting_ucm_cn",
        "r9_d1_tv_pspline_gam_clean_cn",
    ]
    oofs = [pd.read_csv(EXP / n / "oof_cv5.csv", parse_dates=["report_date"]) for n in names]
    seps = [pd.read_csv(EXP / n / "test_201409.csv", parse_dates=["report_date"]) for n in names]
    ch_oof = pd.read_csv(EXP / "r12_s1_channel_spike_internal_cn" / "oof_cv5.csv", parse_dates=["report_date"])
    ch_sep = pd.read_csv(EXP / "r12_s1_channel_spike_internal_cn" / "test_201409.csv", parse_dates=["report_date"])

    q_cv5 = np.concatenate([
        causal_qend_redeem_multiplier(
            panel,
            pd.DataFrame({"report_date": pd.date_range(f.cutoff_date + DAY, f.horizon_end)}),
            f.cutoff_date,
        )[0]
        for f in CV5_FOLDS
    ])
    q_sep = causal_qend_redeem_multiplier(
        panel,
        pd.DataFrame({"report_date": pd.date_range(TEST_SPLIT.cutoff_date + DAY, TEST_SPLIT.horizon_end)}),
        TEST_SPLIT.cutoff_date,
    )[0]

    # Base0: Calm 4-paradigm equal geometric mean (NO hardcoded calendar Q-end)
    base0_oof = oofs[0].copy()
    base0_sep = seps[0].copy()
    base0_oof["pred_purchase"] = np.exp(np.mean([np.log(d["pred_purchase"].to_numpy(float)) for d in oofs], axis=0))
    base0_oof["pred_redeem"] = np.exp(np.mean([np.log(d["pred_redeem"].to_numpy(float)) for d in oofs], axis=0))
    base0_sep["pred_purchase"] = np.exp(np.mean([np.log(d["pred_purchase"].to_numpy(float)) for d in seps], axis=0))
    base0_sep["pred_redeem"] = np.exp(np.mean([np.log(d["pred_redeem"].to_numpy(float)) for d in seps], axis=0))

    # BaseQ: 5-paradigm equal geometric mean WITH strictly causal Q-end H2 transfer lift
    baseq_oof = oofs[0].copy()
    baseq_sep = seps[0].copy()
    baseq_oof["pred_purchase"] = np.exp(np.mean(
        [np.log(d["pred_purchase"].to_numpy(float)) for d in oofs] + [np.log(ch_oof["pred_purchase"].to_numpy(float))],
        axis=0,
    ))
    baseq_oof["pred_redeem"] = np.exp(np.mean(
        [np.log(d["pred_redeem"].to_numpy(float) * q_cv5) for d in oofs] + [np.log(ch_oof["pred_redeem"].to_numpy(float))],
        axis=0,
    ))
    baseq_sep["pred_purchase"] = np.exp(np.mean(
        [np.log(d["pred_purchase"].to_numpy(float)) for d in seps] + [np.log(ch_sep["pred_purchase"].to_numpy(float))],
        axis=0,
    ))
    baseq_sep["pred_redeem"] = np.exp(np.mean(
        [np.log(d["pred_redeem"].to_numpy(float) * q_sep) for d in seps] + [np.log(ch_sep["pred_redeem"].to_numpy(float))],
        axis=0,
    ))
    return (base0_oof, base0_sep), (baseq_oof, baseq_sep)


def run_lofo_stage2(base_oof, ext_df, p_specs, r_specs, l2_rel=0.35, min_l2=1.5):
    """Strict Leave-One-Fold-Out (LOFO) evaluation of signed L2 ridge on Stage-1 log-residuals."""
    m = base_oof.merge(ext_df, on="report_date", how="left")
    log_res_p = np.log(m["true_purchase"].to_numpy(float) / m["pred_purchase"].to_numpy(float))
    log_res_r = np.log(m["true_redeem"].to_numpy(float) / m["pred_redeem"].to_numpy(float))

    p_cols = [c for c, _ in p_specs]
    p_bounds = [b for _, b in p_specs]
    r_cols = [c for c, _ in r_specs]
    r_bounds = [b for _, b in r_specs]

    Xp = m[p_cols].to_numpy(float) if p_cols else np.zeros((len(m), 0))
    Xr = m[r_cols].to_numpy(float) if r_cols else np.zeros((len(m), 0))

    out = base_oof.copy()
    adj_p = np.zeros(len(m))
    adj_r = np.zeros(len(m))
    fold_betas_r = {}

    for fold_name in sorted(m["fold"].unique()):
        te = (m["fold"] == fold_name).to_numpy()
        tr = ~te
        bp = fit_signed_ridge(Xp[tr], log_res_p[tr], p_bounds, l2_rel=l2_rel, min_l2=min_l2)
        br = fit_signed_ridge(Xr[tr], log_res_r[tr], r_bounds, l2_rel=l2_rel, min_l2=min_l2)
        if len(bp):
            adj_p[te] = np.clip(Xp[te] @ bp, -0.50, 0.50)
        if len(br):
            adj_r[te] = np.clip(Xr[te] @ br, -0.50, 0.50)
        fold_betas_r[fold_name] = br

    out["pred_purchase"] = base_oof["pred_purchase"].to_numpy(float) * np.exp(adj_p)
    out["pred_redeem"] = base_oof["pred_redeem"].to_numpy(float) * np.exp(adj_r)

    bp_full = fit_signed_ridge(Xp, log_res_p, p_bounds, l2_rel=l2_rel, min_l2=min_l2)
    br_full = fit_signed_ridge(Xr, log_res_r, r_bounds, l2_rel=l2_rel, min_l2=min_l2)
    return out, bp_full, br_full, fold_betas_r


def fmt_row(label, df):
    ev = evaluate_cv5_official(df)
    f = ev["folds"]
    return (
        f"{label:38s} | CV5={ev['cv5_mean_official']:6.2f} | min={ev['cv5_min_official']:6.2f} "
        f"({ev['min_to_mean_ratio']:.3f}, ok={str(ev['min_fold_gate_pass'])[0]}) "
        f"| m04={f['m201404']['total_score_official']:5.1f} m05={f['m201405']['total_score_official']:5.1f} "
        f"m06={f['m201406']['total_score_official']:5.1f} m07={f['m201407']['total_score_official']:5.1f} "
        f"m08={f['m201408']['total_score_official']:5.1f} "
        f"| z={ev['zero_days_total']:2d}(m6={f['m201406']['zero_days_p']+f['m201406']['zero_days_r']:2d}) "
        f"| sig={ev['cv5_sigma_weighted']:.3f}"
    )


def main():
    panel = load_daily_panel()
    ext = build_exante_external_table()
    (base0_oof, _), (baseq_oof, _) = build_stage1_bases(panel)

    NEG = (-0.50, 0.0)
    POS = (0.0, 0.50)

    # Single-feature & cumulative strict LOFO tests!
    tests = [
        ("0. Stage 1 only (pure internal)", [], []),
        ("A. ONLY IPO (pre_t1/t2 + T+3)", [("ipo_sub_t0", NEG), ("ipo_unfreeze_t3", POS)], [("ipo_pre_t1", POS), ("ipo_pre_t2", POS)]),
        ("B. ONLY SHIBOR_1M - Yuebao spread+", [], [("shibor1m_yb_spread_pos", POS)]),
        ("C. ONLY SHIBOR_1M surge (>20d med)", [], [("shibor1m_surge", POS)]),
        ("D. ONLY GC007_pre spike", [("gc007_spike", NEG)], [("gc007_spike", POS)]),
        ("E. ONLY Yuebao 7d yield d14", [("yuebao_yield_d14", POS)], [("yuebao_yield_d14", NEG)]),
        (
            "1. IPO + SHIBOR_1M_spread+",
            [("ipo_sub_t0", NEG), ("ipo_unfreeze_t3", POS)],
            [("ipo_pre_t1", POS), ("ipo_pre_t2", POS), ("shibor1m_yb_spread_pos", POS)],
        ),
        (
            "2. IPO + SHIBOR_1M_surge",
            [("ipo_sub_t0", NEG), ("ipo_unfreeze_t3", POS)],
            [("ipo_pre_t1", POS), ("ipo_pre_t2", POS), ("shibor1m_surge", POS)],
        ),
        (
            "3. IPO + SHIBOR_1M (spread+ & surge)",
            [("ipo_sub_t0", NEG), ("ipo_unfreeze_t3", POS)],
            [("ipo_pre_t1", POS), ("ipo_pre_t2", POS), ("shibor1m_yb_spread_pos", POS), ("shibor1m_surge", POS)],
        ),
        (
            "4. + GC007_pre + Yuebao_d14",
            [("ipo_sub_t0", NEG), ("ipo_unfreeze_t3", POS), ("yuebao_yield_d14", POS)],
            [("ipo_pre_t1", POS), ("ipo_pre_t2", POS), ("shibor1m_yb_spread_pos", POS), ("shibor1m_surge", POS), ("gc007_spike", POS), ("yuebao_yield_d14", NEG)],
        ),
    ]

    for bname, boof in [("BASE-0 (Calm Internal, NO hardcoded Q-end)", base0_oof), ("BASE-Q (Internal + Causal Calendar Q-end)", baseq_oof)]:
        print(f"\n=== STRICT LOFO STAGE-2 ABLATION ON {bname} ===")
        for lbl, p_sp, r_sp in tests:
            out, bp, br, fbr = run_lofo_stage2(boof, ext, p_sp, r_sp, l2_rel=0.35, min_l2=1.5)
            print(fmt_row(lbl, out))
            if lbl.startswith("1.") or lbl.startswith("3."):
                p_str = ", ".join(f"{c}={v:+.3f}" for (c, _), v in zip(p_sp, bp))
                r_str = ", ".join(f"{c}={v:+.3f}" for (c, _), v in zip(r_sp, br))
                print(f"    full-5f beta_P: [{p_str}]")
                print(f"    full-5f beta_R: [{r_str}]")
                print(f"    m201406-LOFO beta_R (trained ONLY on m04/05/07/08!): {np.round(fbr['m201406'], 3)}")


if __name__ == "__main__":
    main()
