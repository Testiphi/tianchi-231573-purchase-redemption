"""Sprint 2: Physical refinement of Stage 2 (batch IPO >=2 stocks, non-double-counted SHIBOR+IPO, unfreeze gate)
plus short-vs-long holiday post-return fix, strictly evaluated via Leave-One-Fold-Out (LOFO)!
"""

import numpy as np
import pandas as pd

from .data import load_daily_panel
from .external_exante import build_exante_external_table
from .metrics import evaluate_cv5_official
from .audit_stage2_external import fmt_row
from .audit_r12_sprint import (
    build_upgraded_stage1,
    fit_signed_ridge_w,
    run_lofo_sprint,
)


def build_sprint2_features(ext_df):
    df = ext_df.copy().sort_values("report_date").reset_index(drop=True)
    n = len(df)
    sub = df["ipo_sub_cnt"].to_numpy(float)
    u3 = df["ipo_unfreeze_cnt"].to_numpy(float)
    sh1m = df["shibor_1m_prev"].to_numpy(float)
    dom = df["report_date"].dt.day.to_numpy()
    mon = df["report_date"].dt.month.to_numpy()

    # Law 1: Batch IPO crowding (>= 2 simultaneous IPOs crowd out Yu'EBao cash; single-stock IPOs
    # like 北特科技/禾丰牧业/会稽山/重庆燃气 require minimal cash and do NOT trigger market-wide runs!)
    # Use concave log1p(max(0, cnt - 1)): cnt=1 -> 0.0, cnt=2 -> 0.69, cnt=4 -> 1.39, cnt=6 -> 1.79, cnt=8 -> 2.08!
    batch_cnt = np.maximum(0.0, sub - 1.0)
    pre_wave = np.zeros(n)
    for i in range(n):
        nxt1 = batch_cnt[i + 1] if i + 1 < n else 0.0
        nxt2 = batch_cnt[i + 2] if i + 2 < n else 0.0
        # T-2 is moderated (0.65 vs 1.0 for T-1) so Tue T-2 doesn't explode (08-26) while Mon T-2 still captures 06-16/07-21/09-22!
        w = max(nxt1, 0.65 * nxt2)
        if sub[i] >= 2.0:
            w *= 0.20  # already inside a batch subscription day -> cash already out!
        pre_wave[i] = np.log1p(w)
    df["ipo_batch_pre"] = pre_wave

    # Net IPO T+3 unfreeze: unfrozen cash flows back into Yu'EBao when no concurrent/next-day batch IPO absorbs it
    net_u3 = np.zeros(n)
    for i in range(n):
        nxt1 = sub[i + 1] if i + 1 < n else 0.0
        if u3[i] > 0 and sub[i] == 0 and nxt1 <= 1.0:
            net_u3[i] = np.log1p(u3[i])
    df["ipo_net_unfreeze_t3"] = net_u3

    # Law 2 & 4: SHIBOR 1M-3M term-structure inversion (strictly T-1!), gated against:
    #   (a) post-quarter retreat (Jul 1-3 falling from Jun 30),
    #   (b) already-frozen brokerage lockup days (sub >= 3 or sub_lag1 >= 3),
    #   (c) major T+3 unfreeze inflow days (u3 >= 3 or next day u3 >= 3: liquidity is flooding BACK IN!),
    #   (d) double-counting on strong ipo_batch_pre days (attenuated where IPO pre-funding already explains stress!).
    sh_lag5 = np.concatenate([np.full(5, sh1m[0]), sh1m[:-5]])
    post_q_retreat = np.isin(mon, [1, 4, 7, 10]) & (dom <= 5) & (sh1m <= sh_lag5 - 0.10)
    sub_lag1 = np.concatenate([[0.0], sub[:-1]])
    already_frozen = (sub >= 3.0) | (sub_lag1 >= 3.0)
    u3_next1 = np.concatenate([u3[1:], [0.0]])
    unfreeze_relief = (u3 >= 3.0) | (u3_next1 >= 3.0)

    inv = df["sh_inv_1m_3m"].to_numpy(float).copy()
    inv[post_q_retreat] = 0.0
    inv[unfreeze_relief] = 0.0
    inv_gated = inv.copy()
    inv_gated[already_frozen] *= 0.25
    # Orthogonalize against strong batch IPO pre-funding so 07-22 isn't double-counted to +73%!
    inv_ortho = inv_gated * np.where(pre_wave > 1.0, 0.35, 1.0)
    df["inv_1m_log_gated"] = np.log1p(inv_ortho)

    # First-derivative tightening shock for early crunch onset (06-13/14)
    j5 = np.maximum(0.0, sh1m - sh_lag5)
    j5_dz = np.maximum(0.0, j5 - 0.30)
    j5_dz[already_frozen | unfreeze_relief] = 0.0
    df["sh1m_j5_gated"] = j5_dz

    # PBOC 14d repo cut notice (strictly notice day T0 and T+1)
    pboc0 = df["pboc_cut_t0"].to_numpy(float)
    pboc1 = np.concatenate([[0.0], pboc0[:-1]])
    df["pboc_cut_eff"] = np.maximum(pboc0, 0.70 * pboc1)

    # Clean P-side IPO suppression & inversion suppression
    df["ipo_sub_clean"] = np.where(net_u3 == 0, np.log1p(batch_cnt), 0.0)
    return df


def main():
    panel = load_daily_panel()
    ext = build_sprint2_features(build_exante_external_table())

    NEG, POS = (-0.60, 0.0), (0.0, 0.85)
    tests = [
        ("0. Upgraded Stage 1 (7-para)", [], []),
        ("1. + Batch IPO (>=2) + Net T+3", [("ipo_net_unfreeze_t3", POS)], [("ipo_batch_pre", POS)]),
        ("2. + Ortho SHIBOR 1M-3M inv (R)", [("ipo_net_unfreeze_t3", POS)], [("ipo_batch_pre", POS), ("inv_1m_log_gated", POS)]),
        ("3. + PBOC_cut_eff (P<=0)", [("ipo_net_unfreeze_t3", POS), ("pboc_cut_eff", NEG)], [("ipo_batch_pre", POS), ("inv_1m_log_gated", POS)]),
        ("4. + sh1m_j5_gated (R>=0)", [("ipo_net_unfreeze_t3", POS)], [("ipo_batch_pre", POS), ("inv_1m_log_gated", POS), ("sh1m_j5_gated", POS)]),
    ]

    for qs in (0.50, 0.75):
        s1_oof, s1_sep, early = build_upgraded_stage1(panel, q_scale=qs)
        print(f"\n=== SPRINT 2 STRICT LOFO (7-PARADIGM STAGE 1, q_scale={qs:.2f}) ===")
        for lbl, ps, rs in tests:
            out, sep_out, bp, br, fbp, fbr = run_lofo_sprint(s1_oof, s1_sep, early, ext, ps, rs, l2_rel=0.25, min_l2=0.8)
            print(fmt_row(lbl, out))
            if lbl.startswith("2."):
                print(f"    full bP={np.round(bp,3)} bR={np.round(br,3)} | m06-LOFO bR={np.round(fbr['m201406'],3)}")
                print(f"    Sep 2014 mean P/R (wan): {sep_out.pred_purchase.mean()/1e6:.2f} / {sep_out.pred_redeem.mean()/1e6:.2f} (H1 R={sep_out.iloc[:12].pred_redeem.mean()/1e6:.1f}, H2 R={sep_out.iloc[12:].pred_redeem.mean()/1e6:.1f})")


if __name__ == "__main__":
    main()
