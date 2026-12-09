"""Stage 2 v3: Strictly gated SHIBOR_1M + P-side liquidity suppression + deduped IPO + PBOC under strict LOFO.

Every single candidate feature is strictly ex-ante / pre-market observable, sign-constrained,
and evaluated strictly via Leave-One-Fold-Out (LOFO): fold k is 100% unseen when fitting beta!
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .cv import CV5_FOLDS, TEST_SPLIT
from .data import load_daily_panel
from .external_exante import build_exante_external_table
from .metrics import K_OFFICIAL, evaluate_cv5_official
from .audit_stage2_external import build_stage1_bases, fmt_row
from .audit_stage2_v2 import build_early_causal_oof, fit_signed_ridge_w
from .audit_stage2_physics import add_physics_features


def fit_signed_official_ridge(X, log_true, log_base, w, bounds, l2_rel=0.35, min_l2=1.2):
    """Sign-constrained ridge directly optimizing smooth official K=5.9189 + logL2 objective."""
    p = X.shape[1]
    if p == 0:
        return np.zeros(0)
    col_ss = np.sum((X * X) * w[:, None], axis=0)
    alphas = np.maximum(min_l2, l2_rel * col_ss)
    floor = np.exp(-K_OFFICIAL * 0.30)
    eps = 0.005

    def obj(b):
        pred_l = log_base + X @ b
        z = np.clip(pred_l - log_true, -2.5, 2.5)
        # Blend 0.50 quadratic log-residual + 0.50 smooth official K=5.9189 loss (scaled to match curvature)
        # Quadratic part
        val_q = 0.5 * float(w @ (z * z))
        grad_q = X.T @ (w * z)

        # Smooth official part
        ratio = np.exp(z)
        diff = ratio - 1.0
        err = np.sqrt(diff * diff + eps * eps) - eps
        d_err_dz = (diff / np.sqrt(diff * diff + eps * eps)) * ratio
        active = err < 0.30
        exp_k = np.exp(-K_OFFICIAL * np.minimum(err, 0.30))
        rew = np.where(active, (exp_k - floor) / (1.0 - floor), 0.0)
        d_rew_derr = np.where(active, -K_OFFICIAL * exp_k / (1.0 - floor), 0.0)
        # Scale official loss by 0.15 so gradient magnitude matches 0.5*z^2
        val_o = -0.15 * float(w @ rew)
        grad_o = -0.15 * (X.T @ (w * d_rew_derr * d_err_dz))

        val = 0.60 * val_q + 0.40 * val_o + 0.5 * float(alphas @ (b * b))
        grad = 0.60 * grad_q + 0.40 * grad_o + alphas * b
        return val, grad

    res = minimize(obj, np.zeros(p), jac=True, method="L-BFGS-B", bounds=bounds)
    return res.x


def run_lofo_v3(base_oof, early_oof, ext_df, p_specs, r_specs, loss_mode="l2", l2_rel=0.30, min_l2=1.2):
    m = base_oof.merge(ext_df, on="report_date", how="left")
    m["wt"] = 1.0
    m["lr_p"] = np.clip(np.log(m["true_purchase"].to_numpy(float) / m["pred_purchase"].to_numpy(float)), -0.70, 0.70)
    m["lr_r"] = np.clip(np.log(m["true_redeem"].to_numpy(float) / m["pred_redeem"].to_numpy(float)), -0.70, 0.70)

    me = early_oof.merge(ext_df, on="report_date", how="left")
    me["wt"] = 0.50
    me = me[~((me["report_date"] >= "2014-01-28") & (me["report_date"] <= "2014-02-09"))].copy()
    me["lr_p"] = np.clip(np.log(me["true_purchase"].to_numpy(float) / me["pred_purchase"].to_numpy(float)), -0.70, 0.70)
    me["lr_r"] = np.clip(np.log(me["true_redeem"].to_numpy(float) / me["pred_redeem"].to_numpy(float)), -0.70, 0.70)
    for fn in me["fold"].unique():
        mask = me["fold"] == fn
        calm = mask & (me["ipo_batch_pre"] == 0) & (me["sh1m_active_squeeze"] == 0)
        if calm.sum() >= 5:
            dp_m = float(me.loc[calm, "lr_p"].median())
            dr_m = float(me.loc[calm, "lr_r"].median())
            me.loc[mask, "lr_p"] -= dp_m
            me.loc[mask, "lr_r"] -= dr_m
            me.loc[mask, "pred_purchase"] = me.loc[mask, "pred_purchase"] * np.exp(dp_m)
            me.loc[mask, "pred_redeem"] = me.loc[mask, "pred_redeem"] * np.exp(dr_m)

    pool = pd.concat([me, m], ignore_index=True)

    p_cols, p_bounds = [c for c, _ in p_specs], [b for _, b in p_specs]
    r_cols, r_bounds = [c for c, _ in r_specs], [b for _, b in r_specs]

    out = base_oof.copy()
    adj_p = np.zeros(len(m))
    adj_r = np.zeros(len(m))
    fbr, fbp = {}, {}

    def _fit(tr_df, cols, bounds, side):
        if not cols:
            return np.zeros(0)
        X = tr_df[cols].to_numpy(float)
        w = tr_df["wt"].to_numpy(float)
        if loss_mode == "l2":
            y = tr_df["lr_p" if side == "p" else "lr_r"].to_numpy(float)
            return fit_signed_ridge_w(X, y, w, bounds, l2_rel=l2_rel, min_l2=min_l2)
        else:
            lt = np.log(tr_df["true_purchase" if side == "p" else "true_redeem"].to_numpy(float))
            lb = np.log(tr_df["pred_purchase" if side == "p" else "pred_redeem"].to_numpy(float))
            return fit_signed_official_ridge(X, lt, lb, w, bounds, l2_rel=l2_rel, min_l2=min_l2)

    for fn in sorted(m["fold"].unique()):
        te_m = (m["fold"] == fn).to_numpy()
        tr = pool[pool["fold"] != fn]
        te = m[te_m]
        bp = _fit(tr, p_cols, p_bounds, "p")
        br = _fit(tr, r_cols, r_bounds, "r")
        if len(bp):
            adj_p[te_m] = np.clip(te[p_cols].to_numpy(float) @ bp, -0.50, 0.50)
        if len(br):
            adj_r[te_m] = np.clip(te[r_cols].to_numpy(float) @ br, -0.50, 0.50)
        fbp[fn], fbr[fn] = bp, br

    out["pred_purchase"] = base_oof["pred_purchase"].to_numpy(float) * np.exp(adj_p)
    out["pred_redeem"] = base_oof["pred_redeem"].to_numpy(float) * np.exp(adj_r)

    bp_all = _fit(pool, p_cols, p_bounds, "p")
    br_all = _fit(pool, r_cols, r_bounds, "r")
    return out, bp_all, br_all, fbp, fbr


def main():
    panel = load_daily_panel()
    ext = add_physics_features(build_exante_external_table())
    _, (baseq_oof, baseq_sep) = build_stage1_bases(panel)
    early_oof = build_early_causal_oof(panel)

    NEG, POS = (-0.50, 0.0), (0.0, 0.60)
    ladder = [
        ("0. Stage 1 BASE-Q (pure internal)", [], []),
        ("1. + Deduped IPO + Net T+3", [("ipo_sub_clean", NEG), ("ipo_net_unfreeze_t3", POS)], [("ipo_batch_pre", POS)]),
        ("2. + SH1M_active_squeeze (R only)", [("ipo_sub_clean", NEG), ("ipo_net_unfreeze_t3", POS)], [("ipo_batch_pre", POS), ("sh1m_active_squeeze", POS)]),
        ("3. + SH1M_active_squeeze (R & P!)", [("ipo_sub_clean", NEG), ("ipo_net_unfreeze_t3", POS), ("sh1m_active_squeeze", NEG)], [("ipo_batch_pre", POS), ("sh1m_active_squeeze", POS)]),
        ("4. + PBOC_cut_eff (P<=0)", [("ipo_sub_clean", NEG), ("ipo_net_unfreeze_t3", POS), ("sh1m_active_squeeze", NEG), ("pboc_cut_eff", NEG)], [("ipo_batch_pre", POS), ("sh1m_active_squeeze", POS)]),
        ("5. + SH1M_surge_dz on P & active on R", [("ipo_sub_clean", NEG), ("ipo_net_unfreeze_t3", POS), ("sh1m_surge_dz", NEG), ("pboc_cut_eff", NEG)], [("ipo_batch_pre", POS), ("sh1m_active_squeeze", POS)]),
        ("6. + GC007_spike_dz on R & P", [("ipo_sub_clean", NEG), ("ipo_net_unfreeze_t3", POS), ("sh1m_active_squeeze", NEG), ("pboc_cut_eff", NEG), ("gc007_spike_dz", NEG)], [("ipo_batch_pre", POS), ("sh1m_active_squeeze", POS), ("gc007_spike_dz", POS)]),
    ]

    for mode in ("l2", "official"):
        print(f"\n=== STRICT LOFO ON BASE-Q (LOSS={mode.upper()}, l2_rel=0.30, min_l2=1.2) ===")
        for lbl, p_sp, r_sp in ladder:
            out, bp, br, fbp, fbr = run_lofo_v3(baseq_oof, early_oof, ext, p_sp, r_sp, loss_mode=mode, l2_rel=0.30, min_l2=1.2)
            print(fmt_row(lbl, out))
            if lbl.startswith("3.") or lbl.startswith("4."):
                p_str = ", ".join(f"{c}={v:+.3f}" for (c, _), v in zip(p_sp, bp))
                r_str = ", ".join(f"{c}={v:+.3f}" for (c, _), v in zip(r_sp, br))
                print(f"    full beta_P: [{p_str}] | full beta_R: [{r_str}]")
                print(f"    m06-LOFO beta_P: {np.round(fbp['m201406'], 3)} | m06-LOFO beta_R: {np.round(fbr['m201406'], 3)}")


if __name__ == "__main__":
    main()
