"""Physics-driven Stage 2 audit: Consistent NO-hardcoded-Qend Stage 1 + SHIBOR_1M squeeze + IPO + PBOC.

Key insight:
  - Hardcoding a +33% calendar Q-end lift for Sep 2014 H2 is DANGEROUS because PBOC cut the 14d repo
    rate by 20bp on Sep 18 and kept Sep SHIBOR_1M calm (~4.0-4.3%), unlike Jun 2014 (SHIBOR_1M 5.0-5.64%)!
  - Instead, use a calm multi-paradigm Stage 1 (ZERO hardcoded Q-end!) and let strictly pre-market
    interbank stress (`SHIBOR_1M(T-1)` active squeeze, gated against post-quarter retreat & already-frozen
    IPO days) + ex-ante IPO schedule + PBOC notice drive the spikes!
  - Critically, generate early causal OOFs (2013-12..2014-03) with `use_qend=False` so Dec-2013's cash
    crunch & Mar-2014's Q-end enter the residual on the EXACT same footing as Apr-Aug 2014!
"""

from types import SimpleNamespace

import numpy as np
import pandas as pd

from .cv import CV5_FOLDS, TEST_SPLIT
from .data import TARGETS, load_daily_panel
from .external_exante import build_exante_external_table
from .metrics import evaluate_cv5_official
from .models.r12_channel_spike import DAY, r12_s1_channel_spike_internal_cn
from .audit_stage2_external import EXP, fmt_row
from .audit_stage2_v2 import add_refined_external_features, fit_signed_ridge_w


EARLY_FOLDS = (
    SimpleNamespace(name="m201312", cutoff_date=pd.Timestamp("2013-11-30"), horizon_end=pd.Timestamp("2013-12-31")),
    SimpleNamespace(name="m201401", cutoff_date=pd.Timestamp("2013-12-31"), horizon_end=pd.Timestamp("2014-01-31")),
    SimpleNamespace(name="m201402", cutoff_date=pd.Timestamp("2014-01-31"), horizon_end=pd.Timestamp("2014-02-28")),
    SimpleNamespace(name="m201403", cutoff_date=pd.Timestamp("2014-02-28"), horizon_end=pd.Timestamp("2014-03-31")),
)


def build_noq_early_and_ch(panel):
    p_idx = panel.set_index("report_date")
    early_frames, cv5_frames = [], []
    for fold in EARLY_FOLDS:
        dates = pd.date_range(fold.cutoff_date + DAY, fold.horizon_end)
        pred = r12_s1_channel_spike_internal_cn(panel, pd.DataFrame({"report_date": dates}), fold.cutoff_date, use_qend=False)
        early_frames.append(pd.DataFrame({
            "fold": fold.name, "cutoff_date": fold.cutoff_date, "report_date": dates,
            "pred_purchase": pred["pred_purchase"].to_numpy(float),
            "pred_redeem": pred["pred_redeem"].to_numpy(float),
            "true_purchase": p_idx.loc[dates, TARGETS[0]].to_numpy(float),
            "true_redeem": p_idx.loc[dates, TARGETS[1]].to_numpy(float),
        }))
    for fold in CV5_FOLDS:
        dates = pd.date_range(fold.cutoff_date + DAY, fold.horizon_end)
        pred = r12_s1_channel_spike_internal_cn(panel, pd.DataFrame({"report_date": dates}), fold.cutoff_date, use_qend=False)
        cv5_frames.append(pd.DataFrame({
            "fold": fold.name, "cutoff_date": fold.cutoff_date, "report_date": dates,
            "pred_purchase": pred["pred_purchase"].to_numpy(float),
            "pred_redeem": pred["pred_redeem"].to_numpy(float),
            "true_purchase": p_idx.loc[dates, TARGETS[0]].to_numpy(float),
            "true_redeem": p_idx.loc[dates, TARGETS[1]].to_numpy(float),
        }))
    sep_dates = pd.date_range(TEST_SPLIT.cutoff_date + DAY, TEST_SPLIT.horizon_end)
    sep_ch = r12_s1_channel_spike_internal_cn(panel, pd.DataFrame({"report_date": sep_dates}), TEST_SPLIT.cutoff_date, use_qend=False)
    return pd.concat(early_frames, ignore_index=True), pd.concat(cv5_frames, ignore_index=True), sep_ch


def add_physics_features(ext_df):
    df = add_refined_external_features(ext_df)
    n = len(df)
    sub = df["ipo_sub_cnt"].to_numpy(float)
    sh1m = df["shibor_1m_prev"].to_numpy(float)
    surge = df["sh1m_surge_dz"].to_numpy(float)
    # Gate 1: Post-quarter retreat check — is SHIBOR_1M falling sharply from 3-5 days ago?
    # (e.g. Jul 1-3 right after Jun 30: SHIBOR_1M is retreating from 5.64 -> 4.89, NOT tightening!)
    # Check if day is in first 4 days of a new quarter (Jan/Apr/Jul/Oct DOM 1..4) AND falling vs 5d ago
    dom = df["report_date"].dt.day.to_numpy()
    mon = df["report_date"].dt.month.to_numpy()
    sh_lag5 = np.concatenate([np.full(5, sh1m[0]), sh1m[:-5]])
    post_q_retreat = np.isin(mon, [1, 4, 7, 10]) & (dom <= 5) & (sh1m <= sh_lag5 - 0.10)

    # Gate 2: Already-frozen IPO lag — on subscription day T0 or T+1 after a big IPO (>=2 stocks),
    # cash was already pulled from Yu'EBao on T-2/T-1; high SHIBOR on T0/T+1 reflects brokerage lockup!
    sub_lag1 = np.concatenate([[0.0], sub[:-1]])
    already_frozen = (sub >= 2.0) | (sub_lag1 >= 2.0)

    active_surge = surge.copy()
    active_surge[post_q_retreat] = 0.0
    active_surge[already_frozen] *= 0.25  # attenuate brokerage-lockup days (e.g. 06-19, 07-23/24/25)
    df["sh1m_active_squeeze"] = active_surge

    # Also test SHIBOR_2W active squeeze (same physics, zero look-ahead)
    s2w = np.maximum(0.0, df["shibor2w_surge"].to_numpy(float) - 0.50)
    s2w[post_q_retreat] = 0.0
    s2w[already_frozen] *= 0.25
    df["sh2w_active_squeeze"] = s2w

    # Purchase suppression on IPO subscription day + high SHIBOR squeeze
    df["ipo_sub_clean"] = np.where(df["ipo_net_unfreeze_t3"] == 0, df["ipo_sub_t0"], 0.0)
    return df


def run_lofo_phys(base_oof, early_oof, ext_df, p_specs, r_specs, l2_rel=0.25, min_l2=1.0):
    m = base_oof.merge(ext_df, on="report_date", how="left")
    m["wt"] = 1.0
    m["lr_p"] = np.clip(np.log(m["true_purchase"].to_numpy(float) / m["pred_purchase"].to_numpy(float)), -0.75, 0.75)
    m["lr_r"] = np.clip(np.log(m["true_redeem"].to_numpy(float) / m["pred_redeem"].to_numpy(float)), -0.75, 0.75)

    me = early_oof.merge(ext_df, on="report_date", how="left")
    me["wt"] = 0.65
    me = me[~((me["report_date"] >= "2014-01-28") & (me["report_date"] <= "2014-02-09"))].copy()
    me["lr_p"] = np.clip(np.log(me["true_purchase"].to_numpy(float) / me["pred_purchase"].to_numpy(float)), -0.75, 0.75)
    me["lr_r"] = np.clip(np.log(me["true_redeem"].to_numpy(float) / me["pred_redeem"].to_numpy(float)), -0.75, 0.75)
    for fn in me["fold"].unique():
        mask = me["fold"] == fn
        calm = mask & (me["ipo_batch_pre"] == 0) & (me["sh1m_active_squeeze"] == 0)
        if calm.sum() >= 5:
            me.loc[mask, "lr_p"] -= float(me.loc[calm, "lr_p"].median())
            me.loc[mask, "lr_r"] -= float(me.loc[calm, "lr_r"].median())
    pool = pd.concat([me, m], ignore_index=True)

    p_cols, p_bounds = [c for c, _ in p_specs], [b for _, b in p_specs]
    r_cols, r_bounds = [c for c, _ in r_specs], [b for _, b in r_specs]

    out = base_oof.copy()
    adj_p = np.zeros(len(m))
    adj_r = np.zeros(len(m))
    fbr, fbp = {}, {}
    for fn in sorted(m["fold"].unique()):
        te_m = (m["fold"] == fn).to_numpy()
        tr = pool[pool["fold"] != fn]
        te = m[te_m]
        bp = fit_signed_ridge_w(tr[p_cols].to_numpy(float) if p_cols else np.zeros((len(tr), 0)), tr["lr_p"].to_numpy(float), tr["wt"].to_numpy(float), p_bounds, l2_rel=l2_rel, min_l2=min_l2)
        br = fit_signed_ridge_w(tr[r_cols].to_numpy(float) if r_cols else np.zeros((len(tr), 0)), tr["lr_r"].to_numpy(float), tr["wt"].to_numpy(float), r_bounds, l2_rel=l2_rel, min_l2=min_l2)
        if len(bp):
            adj_p[te_m] = np.clip(te[p_cols].to_numpy(float) @ bp, -0.55, 0.55)
        if len(br):
            adj_r[te_m] = np.clip(te[r_cols].to_numpy(float) @ br, -0.55, 0.55)
        fbp[fn], fbr[fn] = bp, br

    out["pred_purchase"] = base_oof["pred_purchase"].to_numpy(float) * np.exp(adj_p)
    out["pred_redeem"] = base_oof["pred_redeem"].to_numpy(float) * np.exp(adj_r)

    bp_all = fit_signed_ridge_w(pool[p_cols].to_numpy(float) if p_cols else np.zeros((len(pool), 0)), pool["lr_p"].to_numpy(float), pool["wt"].to_numpy(float), p_bounds, l2_rel=l2_rel, min_l2=min_l2)
    br_all = fit_signed_ridge_w(pool[r_cols].to_numpy(float) if r_cols else np.zeros((len(pool), 0)), pool["lr_r"].to_numpy(float), pool["wt"].to_numpy(float), r_bounds, l2_rel=l2_rel, min_l2=min_l2)
    return out, bp_all, br_all, fbr


def main():
    panel = load_daily_panel()
    ext = add_physics_features(build_exante_external_table())
    early_noq, ch_noq_cv5, ch_noq_sep = build_noq_early_and_ch(panel)

    # Clean 5-paradigm NO-hardcoded-Qend Stage 1 equal geometric mean:
    #   r6 + r7_b2 + r11_c1 + r9_d1 + r12_s1_noq (brings weekend payday dom=10 & 5-channel separation!)
    names = [
        "final_round6_ensemble",
        "r7_b2_tier_turnover_decoupled",
        "r11_c1_accounting_ucm_cn",
        "r9_d1_tv_pspline_gam_clean_cn",
    ]
    oofs = [pd.read_csv(EXP / n / "oof_cv5.csv", parse_dates=["report_date"]) for n in names]
    seps = [pd.read_csv(EXP / n / "test_201409.csv", parse_dates=["report_date"]) for n in names]

    base0_5p = oofs[0].copy()
    base0_5p["pred_purchase"] = np.exp(np.mean([np.log(d["pred_purchase"].to_numpy(float)) for d in oofs] + [np.log(ch_noq_cv5["pred_purchase"].to_numpy(float))], axis=0))
    base0_5p["pred_redeem"] = np.exp(np.mean([np.log(d["pred_redeem"].to_numpy(float)) for d in oofs] + [np.log(ch_noq_cv5["pred_redeem"].to_numpy(float))], axis=0))

    sep_5p = seps[0].copy()
    sep_5p["pred_purchase"] = np.exp(np.mean([np.log(d["pred_purchase"].to_numpy(float)) for d in seps] + [np.log(ch_noq_sep["pred_purchase"].to_numpy(float))], axis=0))
    sep_5p["pred_redeem"] = np.exp(np.mean([np.log(d["pred_redeem"].to_numpy(float)) for d in seps] + [np.log(ch_noq_sep["pred_redeem"].to_numpy(float))], axis=0))

    NEG, POS = (-0.50, 0.0), (0.0, 0.70)
    tests = [
        ("0. Stage 1 NO-Qend (5-paradigm)", [], []),
        ("1. + Deduped IPO + Net T+3", [("ipo_sub_clean", NEG), ("ipo_net_unfreeze_t3", POS)], [("ipo_batch_pre", POS)]),
        ("2. + SH1M_active_squeeze (gated)", [("ipo_sub_clean", NEG), ("ipo_net_unfreeze_t3", POS)], [("ipo_batch_pre", POS), ("sh1m_active_squeeze", POS)]),
        ("3. + SH1M_surge_dz (ungated)", [("ipo_sub_clean", NEG), ("ipo_net_unfreeze_t3", POS)], [("ipo_batch_pre", POS), ("sh1m_surge_dz", POS)]),
        ("4. + SH2W_active_squeeze (gated)", [("ipo_sub_clean", NEG), ("ipo_net_unfreeze_t3", POS)], [("ipo_batch_pre", POS), ("sh1m_active_squeeze", POS), ("sh2w_active_squeeze", POS)]),
        ("5. + PBOC_cut_eff on P", [("ipo_sub_clean", NEG), ("ipo_net_unfreeze_t3", POS), ("pboc_cut_eff", NEG)], [("ipo_batch_pre", POS), ("sh1m_active_squeeze", POS)]),
    ]

    print("=== STRICT LOFO ON PHYSICS-DRIVEN NO-HARDCODED-QEND ARCHITECTURE (MATCHED early_noq!) ===")
    best_out, best_bp, best_br = None, None, None
    for lbl, p_sp, r_sp in tests:
        out, bp, br, fbr = run_lofo_phys(base0_5p, early_noq, ext, p_sp, r_sp, l2_rel=0.25, min_l2=1.0)
        print(fmt_row(lbl, out))
        if lbl.startswith("2.") or lbl.startswith("5."):
            p_str = ", ".join(f"{c}={v:+.3f}" for (c, _), v in zip(p_sp, bp))
            r_str = ", ".join(f"{c}={v:+.3f}" for (c, _), v in zip(r_sp, br))
            print(f"    full beta_P: [{p_str}] | full beta_R: [{r_str}] | m06-LOFO beta_R: {np.round(fbr['m201406'], 3)}")
        if lbl.startswith("5."):
            best_out, best_bp, best_br = out, bp, br

    # Inspect Sep 2014 predictions under #5 (ZERO hardcoded Q-end lift!)
    s = sep_5p.merge(ext, on="report_date", how="left")
    p_cols = ["ipo_sub_clean", "ipo_net_unfreeze_t3", "pboc_cut_eff"]
    r_cols = ["ipo_batch_pre", "sh1m_active_squeeze"]
    s["adj_p"] = np.clip(s[p_cols].to_numpy(float) @ best_bp, -0.55, 0.55)
    s["adj_r"] = np.clip(s[r_cols].to_numpy(float) @ best_br, -0.55, 0.55)
    s["final_p"] = s["pred_purchase"] * np.exp(s["adj_p"])
    s["final_r"] = s["pred_redeem"] * np.exp(s["adj_r"])
    print("\n=== SEP 2014 PHYSICS-DRIVEN PREDICTIONS (MEAN P/R wan: {:.2f} / {:.2f} vs R6 254.0 / 267.9) ===".format(s.final_p.mean()/1e6, s.final_r.mean()/1e6))
    for _, r in s.iterrows():
        if abs(r.adj_p) > 0.005 or abs(r.adj_r) > 0.005 or r.report_date.day in (1, 8, 18, 22, 23, 24, 25, 29, 30):
            print(f"  {r.report_date.strftime('%Y-%m-%d %a')} | P: {r.pred_purchase/1e6:5.1f} -> {r.final_p/1e6:5.1f}w ({(np.exp(r.adj_p)-1)*100:+5.1f}%) | "
                  f"R: {r.pred_redeem/1e6:5.1f} -> {r.final_r/1e6:5.1f}w ({(np.exp(r.adj_r)-1)*100:+5.1f}%) | ipo_pre={r.ipo_batch_pre:.2f} sh1m_sq={r.sh1m_active_squeeze:.2f} u3={r.ipo_net_unfreeze_t3:.2f} pboc={r.pboc_cut_eff:.2f}")


if __name__ == "__main__":
    main()
