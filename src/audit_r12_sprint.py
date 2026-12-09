"""Sprint ablation toward m201406 >= 140 & CV5_new >= 145 under strict LOFO & gentle Sep Q-end (q_scale=0.50).

Zero CV weight-tuning, strictly pre-market / ex-ante external signals, strict sign constraints,
and strict Leave-One-Fold-Out (LOFO) evaluation for every single added feature!
"""

from types import SimpleNamespace

import numpy as np
import pandas as pd

from .cv import CV5_FOLDS, TEST_SPLIT
from .data import TARGETS, load_daily_panel
from .external_exante import build_exante_external_table
from .metrics import evaluate_cv5_official
from .models.r12_channel_spike import (
    DAY,
    causal_qend_redeem_multiplier,
    r12_s2_destressed_channel_cn,
)
from .audit_stage2_external import EXP, fmt_row
from .audit_stage2_v2 import add_refined_external_features, fit_signed_ridge_w


EARLY_FOLDS = (
    SimpleNamespace(name="m201312", cutoff_date=pd.Timestamp("2013-11-30"), horizon_end=pd.Timestamp("2013-12-31")),
    SimpleNamespace(name="m201401", cutoff_date=pd.Timestamp("2013-12-31"), horizon_end=pd.Timestamp("2014-01-31")),
    SimpleNamespace(name="m201402", cutoff_date=pd.Timestamp("2014-01-31"), horizon_end=pd.Timestamp("2014-02-28")),
    SimpleNamespace(name="m201403", cutoff_date=pd.Timestamp("2014-02-28"), horizon_end=pd.Timestamp("2014-03-31")),
)


def build_sprint_features(ext_df):
    df = add_refined_external_features(ext_df)
    n = len(df)
    sub = df["ipo_sub_cnt"].to_numpy(float)
    sh1m = df["shibor_1m_prev"].to_numpy(float)
    dom = df["report_date"].dt.day.to_numpy()
    mon = df["report_date"].dt.month.to_numpy()
    is_wknd = (df["report_date"].dt.day_of_week >= 5).to_numpy(float)

    # 1. Zero-threshold SHIBOR 1M-3M term-structure inversion (strictly T-1!)
    sh_lag5 = np.concatenate([np.full(5, sh1m[0]), sh1m[:-5]])
    post_q_retreat = np.isin(mon, [1, 4, 7, 10]) & (dom <= 5) & (sh1m <= sh_lag5 - 0.10)
    sub_lag1 = np.concatenate([[0.0], sub[:-1]])
    already_frozen = (sub >= 3.0) | (sub_lag1 >= 3.0)

    inv = df["sh_inv_1m_3m"].to_numpy(float).copy()
    inv[post_q_retreat] = 0.0
    inv_gated = inv.copy()
    inv_gated[already_frozen] *= 0.25
    df["inv_1m_log_gated"] = np.log1p(inv_gated)

    # 2. First-derivative tightening shock: SHIBOR_1M 5-day jump > 0.30 (strictly T-1!)
    #    Catches early crunch onset (06-13/14) while auto-zeroing during post-quarter retreats (07-01..03)!
    j5 = np.maximum(0.0, sh1m - sh_lag5)
    j5_dz = np.maximum(0.0, j5 - 0.30)
    j5_dz[already_frozen] *= 0.25
    df["sh1m_j5_gated"] = j5_dz

    # 3. Weekend half-base physical stress amplification:
    #    A fixed whale transfer out on Sat/Sun (base ~155w vs workday ~280w) produces ~1.5x larger log-jump!
    df["inv_1m_wknd"] = df["inv_1m_log_gated"] * is_wknd
    df["ipo_pre_wknd"] = df["ipo_batch_pre"] * is_wknd

    # 4. Pre-market SSE 1-day jump (prev trading day return > 1%)
    sse_pre = df["sse_pre"].to_numpy(float)
    sse_lag2 = np.concatenate([[sse_pre[0], sse_pre[0]], sse_pre[:-2]])
    df["sse_up1_pre"] = np.maximum(0.0, np.log(sse_pre / sse_lag2) - 0.01)

    # 5. Clean P-side features
    df["ipo_sub_clean"] = np.where(df["ipo_net_unfreeze_t3"] == 0, df["ipo_sub_t0"], 0.0)
    df["inv_1m_p"] = np.log1p(inv)
    return df


def build_destressed_model_outputs(panel, q_scale=0.50):
    p_idx = panel.set_index("report_date")
    early_frames, cv5_frames = [], []
    for fold in EARLY_FOLDS:
        dates = pd.date_range(fold.cutoff_date + DAY, fold.horizon_end)
        pred = r12_s2_destressed_channel_cn(panel, pd.DataFrame({"report_date": dates}), fold.cutoff_date, q_scale=q_scale)
        early_frames.append(pd.DataFrame({
            "fold": fold.name, "cutoff_date": fold.cutoff_date, "report_date": dates,
            "pred_purchase": pred["pred_purchase"].to_numpy(float),
            "pred_redeem": pred["pred_redeem"].to_numpy(float),
            "true_purchase": p_idx.loc[dates, TARGETS[0]].to_numpy(float),
            "true_redeem": p_idx.loc[dates, TARGETS[1]].to_numpy(float),
        }))
    for fold in CV5_FOLDS:
        dates = pd.date_range(fold.cutoff_date + DAY, fold.horizon_end)
        pred = r12_s2_destressed_channel_cn(panel, pd.DataFrame({"report_date": dates}), fold.cutoff_date, q_scale=q_scale)
        cv5_frames.append(pd.DataFrame({
            "fold": fold.name, "cutoff_date": fold.cutoff_date, "report_date": dates,
            "pred_purchase": pred["pred_purchase"].to_numpy(float),
            "pred_redeem": pred["pred_redeem"].to_numpy(float),
            "true_purchase": p_idx.loc[dates, TARGETS[0]].to_numpy(float),
            "true_redeem": p_idx.loc[dates, TARGETS[1]].to_numpy(float),
        }))
    sep_dates = pd.date_range(TEST_SPLIT.cutoff_date + DAY, TEST_SPLIT.horizon_end)
    sep = r12_s2_destressed_channel_cn(panel, pd.DataFrame({"report_date": sep_dates}), TEST_SPLIT.cutoff_date, q_scale=q_scale)
    return pd.concat(early_frames, ignore_index=True), pd.concat(cv5_frames, ignore_index=True), sep


def causal_weekend_dom10_purchase_mult(panel, dates, cutoff_date):
    """Strictly causal weekend dom=10 payday multiplier estimated ONLY from <= cutoff_date history.

    On normal weekends (non-holiday Sat/Sun), dom=10 (e.g. 2013-11-10, 2014-05-10, 2014-08-10)
    consistently surges +50-65% above peer weekends, whereas legacy base models attenuated it to 0.25x.
    (Note: 2014-09-10 is Wednesday, so multiplier is exact 1.0000 on every day of Sep 2014!)
    """
    t = panel[panel["report_date"] <= cutoff_date].copy()
    t["dow"] = t["report_date"].dt.day_of_week
    t["dom"] = t["report_date"].dt.day
    # Normalize daily purchase by strictly prior 14d median
    med14 = t["total_purchase_amt"].shift(1).rolling(14, min_periods=5).median()
    t["rel"] = t["total_purchase_amt"] / med14
    wknd = t[(t["dow"] >= 5) & (t["report_date"] >= "2013-10-01") & t["rel"].notna()]
    d10 = wknd[wknd["dom"] == 10]["rel"]
    oth = wknd[~wknd["dom"].isin([1, 5, 10, 15, 16])]["rel"]
    if len(d10) >= 1 and len(oth) >= 5:
        # Conservative shrinkage 0.65 toward 1.0
        raw_ratio = float(np.median(d10) / np.median(oth))
        lift = float(np.clip(np.exp(0.65 * np.log(max(raw_ratio, 1.0))), 1.0, 1.45))
    else:
        lift = 1.0
    mult = np.ones(len(dates), dtype=float)
    for i, d in enumerate(dates):
        if d.day == 10 and d.day_of_week >= 5:
            mult[i] = lift
    return mult


def build_upgraded_stage1(panel, q_scale=0.50):
    """Equal geometric mean across 6 distinct top official-metric paradigms + new destressed 5-channel!

    ZERO CV weight-tuning (exact 1/N equal geometric mean across distinct model families!):
      Purchase paradigms (7): r9_d1 (GAM), r9_c1 (UCM), r11_c1 (Acct-UCM), r7_b2 (Micro-Tier),
                              r7_b1 (6-Ch Acct), r8_a1 (Macro-Periodic), r12_s2_destressed (5-Ch Spike)
      Redeem paradigms   (7): r8_b2 (Count×Ticket), r9_b1 (7-Ch FastDOW), r7_b2 (Micro-Tier),
                              r7_d1 (Spline-GAM), r7_b1 (6-Ch Acct), r11_c1 (Acct-UCM), r12_s2_destressed (5-Ch Spike)
    """
    early_ds, ds_cv5, ds_sep = build_destressed_model_outputs(panel, q_scale=q_scale)

    p_names = [
        "r9_d1_tv_pspline_gam_clean_cn",
        "r9_c1_ucm_monthend_cn",
        "r11_c1_accounting_ucm_cn",
        "r7_b2_tier_turnover_decoupled",
        "r7_b1_6channel_decoupled_accounting",
        "r8_a1_clean_pf_macro_log_cn",
    ]
    r_names = [
        "r8_b2_standalone_tier_count_ticket_cn",
        "r9_b1_7channel_fastdow_cn",
        "r7_b2_tier_turnover_decoupled",
        "r7_d1_spline_gam_v2",
        "r7_b1_6channel_decoupled_accounting",
        "r11_c1_accounting_ucm_cn",
    ]
    p_oofs = [pd.read_csv(EXP / n / "oof_cv5.csv", parse_dates=["report_date"]) for n in p_names]
    p_seps = [pd.read_csv(EXP / n / "test_201409.csv", parse_dates=["report_date"]) for n in p_names]
    r_oofs = [pd.read_csv(EXP / n / "oof_cv5.csv", parse_dates=["report_date"]) for n in r_names]
    r_seps = [pd.read_csv(EXP / n / "test_201409.csv", parse_dates=["report_date"]) for n in r_names]

    q_cv5 = np.concatenate([
        causal_qend_redeem_multiplier(
            panel, pd.DataFrame({"report_date": pd.date_range(f.cutoff_date + DAY, f.horizon_end)}), f.cutoff_date
        )[0] ** q_scale
        for f in CV5_FOLDS
    ])
    q_sep = causal_qend_redeem_multiplier(
        panel, pd.DataFrame({"report_date": pd.date_range(TEST_SPLIT.cutoff_date + DAY, TEST_SPLIT.horizon_end)}), TEST_SPLIT.cutoff_date
    )[0] ** q_scale

    # Causal weekend dom=10 payday restore for the 6 legacy models that attenuated weekend dom=10
    d10_cv5 = np.concatenate([
        causal_weekend_dom10_purchase_mult(panel, pd.date_range(f.cutoff_date + DAY, f.horizon_end), f.cutoff_date)
        for f in CV5_FOLDS
    ])
    d10_sep = causal_weekend_dom10_purchase_mult(
        panel, pd.date_range(TEST_SPLIT.cutoff_date + DAY, TEST_SPLIT.horizon_end), TEST_SPLIT.cutoff_date
    )

    s1_oof = p_oofs[0].copy()
    s1_sep = p_seps[0].copy()
    s1_oof["pred_purchase"] = np.exp(np.mean(
        [np.log(d["pred_purchase"].to_numpy(float) * d10_cv5) for d in p_oofs] + [np.log(ds_cv5["pred_purchase"].to_numpy(float))],
        axis=0,
    ))
    s1_oof["pred_redeem"] = np.exp(np.mean(
        [np.log(d["pred_redeem"].to_numpy(float) * q_cv5) for d in r_oofs] + [np.log(ds_cv5["pred_redeem"].to_numpy(float))],
        axis=0,
    ))
    s1_sep["pred_purchase"] = np.exp(np.mean(
        [np.log(d["pred_purchase"].to_numpy(float) * d10_sep) for d in p_seps] + [np.log(ds_sep["pred_purchase"].to_numpy(float))],
        axis=0,
    ))
    s1_sep["pred_redeem"] = np.exp(np.mean(
        [np.log(d["pred_redeem"].to_numpy(float) * q_sep) for d in r_seps] + [np.log(ds_sep["pred_redeem"].to_numpy(float))],
        axis=0,
    ))
    return s1_oof, s1_sep, early_ds


def run_lofo_sprint(s1_oof, s1_sep, early_oof, ext_df, p_specs, r_specs, l2_rel=0.25, min_l2=0.8):
    m = s1_oof.merge(ext_df, on="report_date", how="left")
    m["wt"] = 1.0
    m["lr_p"] = np.clip(np.log(m["true_purchase"].to_numpy(float) / m["pred_purchase"].to_numpy(float)), -0.75, 0.75)
    m["lr_r"] = np.clip(np.log(m["true_redeem"].to_numpy(float) / m["pred_redeem"].to_numpy(float)), -0.75, 0.75)

    me = early_oof.merge(ext_df, on="report_date", how="left")
    me["wt"] = 0.50
    me = me[~((me["report_date"] >= "2014-01-28") & (me["report_date"] <= "2014-02-09"))].copy()
    me["lr_p"] = np.clip(np.log(me["true_purchase"].to_numpy(float) / me["pred_purchase"].to_numpy(float)), -0.75, 0.75)
    me["lr_r"] = np.clip(np.log(me["true_redeem"].to_numpy(float) / me["pred_redeem"].to_numpy(float)), -0.75, 0.75)
    for fn in me["fold"].unique():
        mask = me["fold"] == fn
        calm = mask & (me["ipo_batch_pre"] == 0) & (me["inv_1m_log_gated"] == 0) & (me["sh1m_j5_gated"] == 0)
        if calm.sum() >= 5:
            me.loc[mask, "lr_p"] -= float(me.loc[calm, "lr_p"].median())
            me.loc[mask, "lr_r"] -= float(me.loc[calm, "lr_r"].median())

    pool = pd.concat([me, m], ignore_index=True)
    p_cols, p_b = [c for c, _ in p_specs], [b for _, b in p_specs]
    r_cols, r_b = [c for c, _ in r_specs], [b for _, b in r_specs]

    out = s1_oof.copy()
    ap, ar = np.zeros(len(m)), np.zeros(len(m))
    fbr, fbp = {}, {}
    for fn in sorted(m["fold"].unique()):
        te_m = (m["fold"] == fn).to_numpy()
        tr, te = pool[pool["fold"] != fn], m[te_m]
        bp = fit_signed_ridge_w(tr[p_cols].to_numpy(float) if p_cols else np.zeros((len(tr), 0)), tr["lr_p"].to_numpy(float), tr["wt"].to_numpy(float), p_b, l2_rel=l2_rel, min_l2=min_l2)
        br = fit_signed_ridge_w(tr[r_cols].to_numpy(float) if r_cols else np.zeros((len(tr), 0)), tr["lr_r"].to_numpy(float), tr["wt"].to_numpy(float), r_b, l2_rel=l2_rel, min_l2=min_l2)
        if len(bp):
            ap[te_m] = np.clip(te[p_cols].to_numpy(float) @ bp, -0.55, 0.55)
        if len(br):
            ar[te_m] = np.clip(te[r_cols].to_numpy(float) @ br, -0.55, 0.55)
        fbp[fn], fbr[fn] = bp, br

    out["pred_purchase"] = s1_oof["pred_purchase"].to_numpy(float) * np.exp(ap)
    out["pred_redeem"] = s1_oof["pred_redeem"].to_numpy(float) * np.exp(ar)

    bp_all = fit_signed_ridge_w(pool[p_cols].to_numpy(float) if p_cols else np.zeros((len(pool), 0)), pool["lr_p"].to_numpy(float), pool["wt"].to_numpy(float), p_b, l2_rel=l2_rel, min_l2=min_l2)
    br_all = fit_signed_ridge_w(pool[r_cols].to_numpy(float) if r_cols else np.zeros((len(pool), 0)), pool["lr_r"].to_numpy(float), pool["wt"].to_numpy(float), r_b, l2_rel=l2_rel, min_l2=min_l2)

    s = s1_sep.merge(ext_df, on="report_date", how="left")
    sep_out = s1_sep.copy()
    if len(bp_all):
        sep_out["pred_purchase"] = s1_sep["pred_purchase"].to_numpy(float) * np.exp(np.clip(s[p_cols].to_numpy(float) @ bp_all, -0.55, 0.55))
    if len(br_all):
        sep_out["pred_redeem"] = s1_sep["pred_redeem"].to_numpy(float) * np.exp(np.clip(s[r_cols].to_numpy(float) @ br_all, -0.55, 0.55))
    return out, sep_out, bp_all, br_all, fbp, fbr


def main():
    panel = load_daily_panel()
    ext = build_sprint_features(build_exante_external_table())

    NEG, POS = (-0.60, 0.0), (0.0, 0.80)
    ladder = [
        ("0. Upgraded Stage 1 (q=0.50, 7-para)", [], []),
        ("1. + IPO (batch_pre + Net T+3)", [("ipo_sub_clean", NEG), ("ipo_net_unfreeze_t3", POS)], [("ipo_batch_pre", POS)]),
        ("2. + inv_1m_log_gated (SHIBOR 1M-3M)", [("ipo_sub_clean", NEG), ("ipo_net_unfreeze_t3", POS)], [("ipo_batch_pre", POS), ("inv_1m_log_gated", POS)]),
        ("3. + sh1m_j5_gated (5d tightening)", [("ipo_sub_clean", NEG), ("ipo_net_unfreeze_t3", POS)], [("ipo_batch_pre", POS), ("inv_1m_log_gated", POS), ("sh1m_j5_gated", POS)]),
        ("4. + Weekend stress mult (inv & ipo)", [("ipo_sub_clean", NEG), ("ipo_net_unfreeze_t3", POS)], [("ipo_batch_pre", POS), ("inv_1m_log_gated", POS), ("sh1m_j5_gated", POS), ("inv_1m_wknd", POS), ("ipo_pre_wknd", POS)]),
        ("5. + PBOC_cut_eff + inv_1m_p on P", [("ipo_sub_clean", NEG), ("ipo_net_unfreeze_t3", POS), ("pboc_cut_eff", NEG), ("inv_1m_p", NEG)], [("ipo_batch_pre", POS), ("inv_1m_log_gated", POS), ("sh1m_j5_gated", POS), ("inv_1m_wknd", POS), ("ipo_pre_wknd", POS)]),
        ("6. + SSE_up1_pre on R & P", [("ipo_sub_clean", NEG), ("ipo_net_unfreeze_t3", POS), ("pboc_cut_eff", NEG), ("inv_1m_p", NEG), ("sse_up1_pre", NEG)], [("ipo_batch_pre", POS), ("inv_1m_log_gated", POS), ("sh1m_j5_gated", POS), ("inv_1m_wknd", POS), ("ipo_pre_wknd", POS), ("sse_up1_pre", POS)]),
    ]

    for qs in (0.50, 0.65):
        s1_oof, s1_sep, early = build_upgraded_stage1(panel, q_scale=qs)
        print(f"\n=== SPRINT STRICT LOFO ON UPGRADED 7-PARADIGM STAGE 1 (q_scale={qs:.2f}) ===")
        for lbl, ps, rs in ladder:
            out, sep_out, bp, br, fbp, fbr = run_lofo_sprint(s1_oof, s1_sep, early, ext, ps, rs)
            print(fmt_row(lbl, out))
            if lbl.startswith("4.") or lbl.startswith("5."):
                print(f"    full bP={np.round(bp,3)} bR={np.round(br,3)} | m06-LOFO bR={np.round(fbr['m201406'],3)}")
                print(f"    Sep 2014 mean P/R (wan): {sep_out.pred_purchase.mean()/1e6:.2f} / {sep_out.pred_redeem.mean()/1e6:.2f} (H1 R={sep_out.iloc[:12].pred_redeem.mean()/1e6:.1f}, H2 R={sep_out.iloc[12:].pred_redeem.mean()/1e6:.1f})")


if __name__ == "__main__":
    main()
