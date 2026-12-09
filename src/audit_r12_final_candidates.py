"""Final candidate audit for Round 12: Clean 6-paradigm Stage 1 + Orthogonal Sign-Constrained Stage 2 (strict LOFO).

Tests:
  1. Expanded zero-CV-tuned 6-paradigm Stage 1 internal ensemble (equal geometric mean across
     r6, r7_b2, r7_b1, r7_d1, r9_d1, r11_c1, r12_s1 — covering periodic, micro-tier, 6-channel accounting,
     spline GAM, state-space UCM, and 5-channel payday/spike).
  2. Orthogonal decomposition of quarter-end H2 stress:
       q_scale * causal_calendar_Q_end (institutional bank deposit assessment) + SHIBOR_1M_surge (extra cash crunch)
  3. Split deduped IPO pre-funding (`ipo_pre_t1_clean` vs `ipo_pre_t2_clean`) to fix 08-26 T-2 overshoot,
     plus `ipo_net_unfreeze_t3` and `pboc_cut_eff`.
  4. Strict Leave-One-Fold-Out (LOFO) evaluation for EVERY single variant + full Sep 2014 sanity audit!
"""

from types import SimpleNamespace

import numpy as np
import pandas as pd

from .cv import CV5_FOLDS, TEST_SPLIT
from .data import TARGETS, load_daily_panel
from .external_exante import build_exante_external_table
from .metrics import evaluate_cv5_official
from .models.r12_channel_spike import DAY, causal_qend_redeem_multiplier, r12_s1_channel_spike_internal_cn
from .audit_stage2_external import EXP, fmt_row
from .audit_stage2_v2 import add_refined_external_features, fit_signed_ridge_w


EARLY_FOLDS = (
    SimpleNamespace(name="m201312", cutoff_date=pd.Timestamp("2013-11-30"), horizon_end=pd.Timestamp("2013-12-31")),
    SimpleNamespace(name="m201401", cutoff_date=pd.Timestamp("2013-12-31"), horizon_end=pd.Timestamp("2014-01-31")),
    SimpleNamespace(name="m201402", cutoff_date=pd.Timestamp("2014-01-31"), horizon_end=pd.Timestamp("2014-02-28")),
    SimpleNamespace(name="m201403", cutoff_date=pd.Timestamp("2014-02-28"), horizon_end=pd.Timestamp("2014-03-31")),
)


def build_features(ext_df):
    df = add_refined_external_features(ext_df)
    sub = df["ipo_sub_cnt"].to_numpy(float)
    n = len(df)

    # Split deduped T-1 vs T-2 pre-funding so ridge learns separate weights (fixes 08-26 T-2 overshoot!)
    pre_t1 = np.zeros(n)
    pre_t2 = np.zeros(n)
    for i in range(n):
        nxt1 = sub[i + 1] if i + 1 < n else 0.0
        nxt2 = sub[i + 2] if i + 2 < n else 0.0
        if nxt1 > 0:
            # Attenuate if day i is already an active subscription day (cash already out!)
            pre_t1[i] = np.log1p(nxt1 * (0.25 if sub[i] > 0 else 1.0))
        if nxt2 > 0 and nxt1 == 0 and sub[i] == 0:
            # Pure T-2 pre-funding day (e.g. Mon 06-16 for Wed 06-18, Mon 07-21 for Wed 07-23, Tue 08-26 for Thu 08-28, Mon 09-22 for Wed 09-24)
            pre_t2[i] = np.log1p(nxt2)
    df["ipo_pre_t1_clean"] = pre_t1
    df["ipo_pre_t2_clean"] = pre_t2

    # Post-quarter retreat gate on SHIBOR_1M surge (strictly pre-market T-1!)
    sh1m = df["shibor_1m_prev"].to_numpy(float)
    dom = df["report_date"].dt.day.to_numpy()
    mon = df["report_date"].dt.month.to_numpy()
    sh_lag5 = np.concatenate([np.full(5, sh1m[0]), sh1m[:-5]])
    post_q_retreat = np.isin(mon, [1, 4, 7, 10]) & (dom <= 5) & (sh1m <= sh_lag5 - 0.10)

    s_dz = df["sh1m_surge_dz"].to_numpy(float).copy()
    s_dz[post_q_retreat] = 0.0
    df["sh1m_surge_clean"] = s_dz

    # Also gate already-frozen days (T0 / T+1 of >=3 IPOs) mildly (0.50x)
    sub_lag1 = np.concatenate([[0.0], sub[:-1]])
    frozen_big = (sub >= 3.0) | (sub_lag1 >= 3.0)
    s_dz2 = s_dz.copy()
    s_dz2[frozen_big] *= 0.50
    df["sh1m_surge_gated"] = s_dz2

    # Clean Purchase IPO suppression on big subscription days when NOT net-unfreezing
    df["ipo_sub_clean"] = np.where(df["ipo_net_unfreeze_t3"] == 0, df["ipo_sub_t0"], 0.0)
    return df


def build_stage1_ensemble(panel, q_scale=1.0):
    """Equal geometric mean across 6 distinct pure-internal paradigms (ZERO CV weight tuning!)."""
    # 6 distinct paradigms (all strictly <= cutoff_date, originally Q-end=False):
    #   1. final_round6_ensemble (balanced periodic/macro core, #1 online 131.23)
    #   2. r7_b2_tier_turnover_decoupled (4-tier micro wealth turnover, official 135.27)
    #   3. r7_b1_6channel_decoupled_accounting (6-channel accounting identity, official 134.07)
    #   4. r7_d1_spline_gam_v2 (spline GAM, official 134.34)
    #   5. r9_d1_tv_pspline_gam_clean_cn (time-varying P-spline GAM, m07=138.7 m08=142.5)
    #   6. r11_c1_accounting_ucm_cn (accounting state-space UCM, m06=100.2)
    # Plus 7th distinct paradigm: r12_s1_channel_spike_internal_cn (5-channel weekend-payday spike engine!)
    base_names = [
        "final_round6_ensemble",
        "r7_b2_tier_turnover_decoupled",
        "r7_b1_6channel_decoupled_accounting",
        "r7_d1_spline_gam_v2",
        "r9_d1_tv_pspline_gam_clean_cn",
        "r11_c1_accounting_ucm_cn",
    ]
    oofs = [pd.read_csv(EXP / n / "oof_cv5.csv", parse_dates=["report_date"]) for n in base_names]
    seps = [pd.read_csv(EXP / n / "test_201409.csv", parse_dates=["report_date"]) for n in base_names]
    ch_oof = pd.read_csv(EXP / "r12_s1_channel_spike_internal_cn" / "oof_cv5.csv", parse_dates=["report_date"])
    ch_sep = pd.read_csv(EXP / "r12_s1_channel_spike_internal_cn" / "test_201409.csv", parse_dates=["report_date"])

    # Causal Q-end multiplier scaled by q_scale in log-space: mult^q_scale
    q_cv5_full = np.concatenate([
        causal_qend_redeem_multiplier(
            panel,
            pd.DataFrame({"report_date": pd.date_range(f.cutoff_date + DAY, f.horizon_end)}),
            f.cutoff_date,
        )[0]
        for f in CV5_FOLDS
    ])
    q_sep_full = causal_qend_redeem_multiplier(
        panel,
        pd.DataFrame({"report_date": pd.date_range(TEST_SPLIT.cutoff_date + DAY, TEST_SPLIT.horizon_end)}),
        TEST_SPLIT.cutoff_date,
    )[0]
    q_cv5 = q_cv5_full ** q_scale
    q_sep = q_sep_full ** q_scale

    # Also scale ch_oof/ch_sep's embedded Q-end lift to match q_scale cleanly
    ch_r_cv5 = ch_oof["pred_redeem"].to_numpy(float) * (q_cv5_full ** (q_scale - 1.0))
    ch_r_sep = ch_sep["pred_redeem"].to_numpy(float) * (q_sep_full ** (q_scale - 1.0))

    s1_oof = oofs[0].copy()
    s1_sep = seps[0].copy()
    s1_oof["pred_purchase"] = np.exp(np.mean(
        [np.log(d["pred_purchase"].to_numpy(float)) for d in oofs] + [np.log(ch_oof["pred_purchase"].to_numpy(float))],
        axis=0,
    ))
    s1_oof["pred_redeem"] = np.exp(np.mean(
        [np.log(d["pred_redeem"].to_numpy(float) * q_cv5) for d in oofs] + [np.log(ch_r_cv5)],
        axis=0,
    ))
    s1_sep["pred_purchase"] = np.exp(np.mean(
        [np.log(d["pred_purchase"].to_numpy(float)) for d in seps] + [np.log(ch_sep["pred_purchase"].to_numpy(float))],
        axis=0,
    ))
    s1_sep["pred_redeem"] = np.exp(np.mean(
        [np.log(d["pred_redeem"].to_numpy(float) * q_sep) for d in seps] + [np.log(ch_r_sep)],
        axis=0,
    ))
    return s1_oof, s1_sep


def build_early_matched(panel, q_scale=1.0):
    """Causal early OOF (2013-12..2014-03) matched to q_scale."""
    p_idx = panel.set_index("report_date")
    frames = []
    for fold in EARLY_FOLDS:
        dates = pd.date_range(fold.cutoff_date + DAY, fold.horizon_end)
        fut = pd.DataFrame({"report_date": dates})
        pred = r12_s1_channel_spike_internal_cn(panel, fut, fold.cutoff_date, use_qend=True)
        q_full = causal_qend_redeem_multiplier(panel, fut, fold.cutoff_date)[0]
        frames.append(pd.DataFrame({
            "fold": fold.name, "cutoff_date": fold.cutoff_date, "report_date": dates,
            "pred_purchase": pred["pred_purchase"].to_numpy(float),
            "pred_redeem": pred["pred_redeem"].to_numpy(float) * (q_full ** (q_scale - 1.0)),
            "true_purchase": p_idx.loc[dates, TARGETS[0]].to_numpy(float),
            "true_redeem": p_idx.loc[dates, TARGETS[1]].to_numpy(float),
        }))
    return pd.concat(frames, ignore_index=True)


def run_lofo_eval(s1_oof, s1_sep, early_oof, ext_df, p_specs, r_specs, l2_rel=0.35, min_l2=1.5):
    m = s1_oof.merge(ext_df, on="report_date", how="left")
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
        calm = mask & (me["ipo_pre_t1_clean"] == 0) & (me["ipo_pre_t2_clean"] == 0) & (me["sh1m_surge_clean"] == 0)
        if calm.sum() >= 5:
            me.loc[mask, "lr_p"] -= float(me.loc[calm, "lr_p"].median())
            me.loc[mask, "lr_r"] -= float(me.loc[calm, "lr_r"].median())

    pool = pd.concat([me, m], ignore_index=True)
    p_cols, p_bounds = [c for c, _ in p_specs], [b for _, b in p_specs]
    r_cols, r_bounds = [c for c, _ in r_specs], [b for _, b in r_specs]

    out = s1_oof.copy()
    adj_p = np.zeros(len(m))
    adj_r = np.zeros(len(m))
    fbr = {}
    for fn in sorted(m["fold"].unique()):
        te_m = (m["fold"] == fn).to_numpy()
        tr = pool[pool["fold"] != fn]
        te = m[te_m]
        bp = fit_signed_ridge_w(tr[p_cols].to_numpy(float) if p_cols else np.zeros((len(tr), 0)), tr["lr_p"].to_numpy(float), tr["wt"].to_numpy(float), p_bounds, l2_rel=l2_rel, min_l2=min_l2)
        br = fit_signed_ridge_w(tr[r_cols].to_numpy(float) if r_cols else np.zeros((len(tr), 0)), tr["lr_r"].to_numpy(float), tr["wt"].to_numpy(float), r_bounds, l2_rel=l2_rel, min_l2=min_l2)
        if len(bp):
            adj_p[te_m] = np.clip(te[p_cols].to_numpy(float) @ bp, -0.50, 0.50)
        if len(br):
            adj_r[te_m] = np.clip(te[r_cols].to_numpy(float) @ br, -0.50, 0.50)
        fbr[fn] = br

    out["pred_purchase"] = s1_oof["pred_purchase"].to_numpy(float) * np.exp(adj_p)
    out["pred_redeem"] = s1_oof["pred_redeem"].to_numpy(float) * np.exp(adj_r)

    bp_all = fit_signed_ridge_w(pool[p_cols].to_numpy(float) if p_cols else np.zeros((len(pool), 0)), pool["lr_p"].to_numpy(float), pool["wt"].to_numpy(float), p_bounds, l2_rel=l2_rel, min_l2=min_l2)
    br_all = fit_signed_ridge_w(pool[r_cols].to_numpy(float) if r_cols else np.zeros((len(pool), 0)), pool["lr_r"].to_numpy(float), pool["wt"].to_numpy(float), r_bounds, l2_rel=l2_rel, min_l2=min_l2)

    s = s1_sep.merge(ext_df, on="report_date", how="left")
    sep_out = s1_sep.copy()
    if len(bp_all):
        sep_out["pred_purchase"] = s1_sep["pred_purchase"].to_numpy(float) * np.exp(np.clip(s[p_cols].to_numpy(float) @ bp_all, -0.50, 0.50))
    if len(br_all):
        sep_out["pred_redeem"] = s1_sep["pred_redeem"].to_numpy(float) * np.exp(np.clip(s[r_cols].to_numpy(float) @ br_all, -0.50, 0.50))
    return out, sep_out, bp_all, br_all, fbr


def main():
    panel = load_daily_panel()
    ext = build_features(build_exante_external_table())

    NEG, POS = (-0.50, 0.0), (0.0, 0.60)
    p_specs = [("ipo_sub_clean", NEG), ("ipo_net_unfreeze_t3", POS), ("pboc_cut_eff", NEG)]
    r_specs_clean = [("ipo_pre_t1_clean", POS), ("ipo_pre_t2_clean", POS), ("sh1m_surge_clean", POS)]
    r_specs_gated = [("ipo_pre_t1_clean", POS), ("ipo_pre_t2_clean", POS), ("sh1m_surge_gated", POS)]
    r_specs_ipo_only = [("ipo_pre_t1_clean", POS), ("ipo_pre_t2_clean", POS)]

    for q_scale in (0.0, 0.50, 0.75, 1.00):
        s1_oof, s1_sep = build_stage1_ensemble(panel, q_scale=q_scale)
        early = build_early_matched(panel, q_scale=q_scale)
        print(f"\n=== 7-PARADIGM STAGE 1 (q_scale={q_scale:.2f}) + STRICT LOFO STAGE 2 ===")
        print(fmt_row("0. Stage 1 only (pure internal)", s1_oof))
        o1, _, _, _, _ = run_lofo_eval(s1_oof, s1_sep, early, ext, p_specs[:2], r_specs_ipo_only)
        print(fmt_row("1. + Split IPO (T-1, T-2, Net T+3)", o1))
        o2, s2, bp2, br2, fbr2 = run_lofo_eval(s1_oof, s1_sep, early, ext, p_specs[:2], r_specs_clean)
        print(fmt_row("2. + SH1M_surge_clean (post-Q gated)", o2))
        o3, s3, bp3, br3, fbr3 = run_lofo_eval(s1_oof, s1_sep, early, ext, p_specs, r_specs_gated)
        print(fmt_row("3. + SH1M_gated + PBOC_cut", o3))
        print(f"    #2 full beta_P={np.round(bp2,3)} beta_R={np.round(br2,3)} | m06-LOFO beta_R={np.round(fbr2['m201406'],3)}")
        print(f"    #2 Sep 2014 mean P/R (wan): {s2.pred_purchase.mean()/1e6:.2f} / {s2.pred_redeem.mean()/1e6:.2f} (H1 R={s2.iloc[:12].pred_redeem.mean()/1e6:.1f}, H2 R={s2.iloc[12:].pred_redeem.mean()/1e6:.1f})")


if __name__ == "__main__":
    main()
