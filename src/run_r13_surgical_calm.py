"""Round 13 Final Production Pipeline: Surgical Calm Anchor (0.5 R6 + 0.5 R11, q_scale=0.00) +
Heavily-Regularized 2-Factor Ex-Ante Sign-Constrained L2 Ridge Stage 2 (strict LOFO verified).

Post-mortem fixes directly addressing ALL 3 root causes of Round 12 (120.88):
  1. ZERO hardcoded calendar quarter-end lift (`q_scale = 0.00` permanently!):
       - In Sep 2014, PBOC cut 14d repo -20bp (Sep 18) + injected 500B SLF, keeping SHIBOR_1M < SHIBOR_3M
         on all 30 days (NO bank cash crunch). Hardcoding q_scale=0.50 lifted Sep H2 by +15.6% for 15 days.
       - Instead, bank liquidity crunches are captured EXCLUSIVELY by strictly T-1 SHIBOR term-structure
         inversion `SHIBOR_1M(T-1) - SHIBOR_3M(T-1) > 0` (fires in Jun 2014 +13.2 pts, EXACT 0.000 in Sep 2014!).
  2. Removed `n=1` overfit `ipo_net_unfreeze_t3` (+0.00 LOFO on R6; blew up Sep 2/3/29 by +38%/+40%)
     and negative-LOFO `gc7_sat`, keeping ONLY heavily-regularized (`l2_rel=0.60, min_l2=6.0`) cash-conservation
     `ipo_batch_pre` on Redeem (touches ONLY 5 pre-IPO days in Sep 2014 by conservative +4%..+20%!).
  3. Anchored Stage 1 strictly to proven calm online #1 `final_round6_ensemble` (131.23) blended 50/50
     with smooth accounting-UCM upgrade `final_round11_ensemble` (avoids the Spearman=0.60 CV-selection trap!).
"""

import hashlib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .cv import CV5_FOLDS, TEST_SPLIT
from .data import load_daily_panel
from .metrics import evaluate_cv5_official
from .audit_stage2_external import EXP, fmt_row
from .audit_r12_sprint import build_destressed_model_outputs, run_lofo_sprint
from .run_r12_final import build_final_exante_features


ROOT = Path(__file__).resolve().parents[1]
L2_REL = 0.60
MIN_L2 = 6.0


@threadpool_limits.wrap(limits=1)
def main():
    panel = load_daily_panel()
    ext = build_final_exante_features()
    # Matched zero-calendar-Q-end early causal OOFs (2013-12..2014-03) so Dec-2013 crunch & Jan-2014 IPOs
    # enter Stage 2 on the exact same q_scale=0.00 footing as Apr-Aug 2014!
    early_0, _, _ = build_destressed_model_outputs(panel, q_scale=0.00)

    # 1. Stage 1: Proven calm 50/50 anchor (R6 #1 online 131.23 + R11 smooth accounting UCM, ZERO calendar Q-end!)
    r6_oof = pd.read_csv(EXP / "final_round6_ensemble" / "oof_cv5.csv", parse_dates=["report_date"])
    r6_sep = pd.read_csv(EXP / "final_round6_ensemble" / "test_201409.csv", parse_dates=["report_date"])
    r11_oof = pd.read_csv(EXP / "final_round11_ensemble" / "oof_cv5.csv", parse_dates=["report_date"])
    r11_sep = pd.read_csv(EXP / "final_round11_ensemble" / "test_201409.csv", parse_dates=["report_date"])
    r10_oof = pd.read_csv(EXP / "final_round10_ensemble" / "oof_cv5.csv", parse_dates=["report_date"])

    s1_oof = r6_oof.copy()
    s1_sep = r6_sep.copy()
    s1_oof["pred_purchase"] = 0.5 * r6_oof["pred_purchase"].to_numpy(float) + 0.5 * r11_oof["pred_purchase"].to_numpy(float)
    s1_oof["pred_redeem"] = 0.5 * r6_oof["pred_redeem"].to_numpy(float) + 0.5 * r11_oof["pred_redeem"].to_numpy(float)
    s1_sep["pred_purchase"] = 0.5 * r6_sep["pred_purchase"].to_numpy(float) + 0.5 * r11_sep["pred_purchase"].to_numpy(float)
    s1_sep["pred_redeem"] = 0.5 * r6_sep["pred_redeem"].to_numpy(float) + 0.5 * r11_sep["pred_redeem"].to_numpy(float)

    # 2. Stage 2: Heavily-regularized 2-factor sign-constrained L2 ridge on Redeem log-residuals ONLY!
    #    - Purchase untouched (ZERO n=1 unfreeze blowup!)
    #    - Redeem: strictly T-1 SHIBOR 1M-3M inversion (0.000 in Sep!) + cash-conservation IPO pre-funding
    POS = (0.0, 1.0)
    p_specs = []
    r_specs = [("inv_1m_log_gated", POS), ("ipo_batch_pre", POS)]

    s2_oof, s2_sep, bp, br, fbp, fbr = run_lofo_sprint(
        s1_oof, s1_sep, early_0, ext, p_specs, r_specs, l2_rel=L2_REL, min_l2=MIN_L2
    )

    print("=== OFFICIAL K=5.9189 FULL BENCHMARK (R13 SURGICAL CALM, q_scale=0.00, STRICT LOFO) ===")
    print(fmt_row("R6 (#1 online 131.23)", r6_oof))
    print(fmt_row("R10 (#2 online 129.99)", r10_oof))
    print(fmt_row("R11 (calm accounting UCM)", r11_oof))
    print(fmt_row("R13 Stage 1 (0.5 R6 + 0.5 R11)", s1_oof))
    print(fmt_row("R13 Final Stage 2 (2-factor LOFO)", s2_oof))

    ev = evaluate_cv5_official(s2_oof)
    print("\n=== PER-FOLD P/R & DISPERSION AUDIT (R13 FINAL) ===")
    for fn, d in ev["folds"].items():
        g = s2_oof[s2_oof.fold == fn]
        cvp = (g.pred_purchase.std() / g.pred_purchase.mean()) / (g.true_purchase.std() / g.true_purchase.mean())
        cvr = (g.pred_redeem.std() / g.pred_redeem.mean()) / (g.true_redeem.std() / g.true_redeem.mean())
        print(
            f"  {fn} | Tot={d['total_score_official']:6.2f} | P={d['p_score_official']:6.2f} (z={d['zero_days_p']:2d}, cvr={cvp:.2f}) "
            f"| R={d['r_score_official']:6.2f} (z={d['zero_days_r']:2d}, cvr={cvr:.2f}) | sig={d['sigma_weighted']:.3f} wMAPE={d['w_mape']*100:.2f}%"
        )
    print(f"  Full-pool signed beta_R : {dict(zip([c for c, _ in r_specs], np.round(br, 4)))}")
    print(f"  m201406-LOFO beta_R     : {np.round(fbr['m201406'], 4)}")
    print(f"  m201407-LOFO beta_R     : {np.round(fbr['m201407'], 4)}")
    print(f"  m201408-LOFO beta_R     : {np.round(fbr['m201408'], 4)}")

    # 3. Save experiment outputs
    dest = EXP / "r13_surgical_calm_exante"
    dest.mkdir(parents=True, exist_ok=True)
    s2_oof.to_csv(dest / "oof_cv5.csv", index=False, date_format="%Y-%m-%d")
    s2_sep.to_csv(dest / "test_201409.csv", index=False, date_format="%Y-%m-%d")

    # 4. Complete 30-day Sep 2014 audit vs R6 (#1 online 131.23)
    audit = s2_sep[["report_date", "pred_purchase", "pred_redeem"]].merge(
        r6_sep[["report_date", "pred_purchase", "pred_redeem"]], on="report_date", suffixes=("_r13", "_r6")
    ).merge(
        s1_sep[["report_date", "pred_purchase", "pred_redeem"]].rename(columns={"pred_purchase": "s1_p", "pred_redeem": "s1_r"}),
        on="report_date",
    ).merge(
        ext[["report_date", "ipo_batch_pre", "inv_1m_log_gated"]],
        on="report_date",
    )

    dp_vs_r6 = (audit.pred_purchase_r13 / audit.pred_purchase_r6 - 1.0) * 100
    dr_vs_r6 = (audit.pred_redeem_r13 / audit.pred_redeem_r6 - 1.0) * 100
    print(
        f"\n=== ALL 30 DAYS OF SEP 2014: R13 FINAL (q=0.00) vs R6 (131.23) ===\n"
        f"Mean P (wan): R13={audit.pred_purchase_r13.mean()/1e6:.2f} vs R6={audit.pred_purchase_r6.mean()/1e6:.2f} (signed {dp_vs_r6.mean():+.2f}%, max|dP|={dp_vs_r6.abs().max():.2f}%)\n"
        f"Mean R (wan): R13={audit.pred_redeem_r13.mean()/1e6:.2f} vs R6={audit.pred_redeem_r6.mean()/1e6:.2f} (signed {dr_vs_r6.mean():+.2f}%, max|dR|={dr_vs_r6.abs().max():.2f}%)\n"
        f"H1 (1..15) R={audit.iloc[:15].pred_redeem_r13.mean()/1e6:.1f}w vs R6 {audit.iloc[:15].pred_redeem_r6.mean()/1e6:.1f}w ({(audit.iloc[:15].pred_redeem_r13.mean()/audit.iloc[:15].pred_redeem_r6.mean()-1)*100:+.2f}%) | "
        f"H2 (16..30) R={audit.iloc[15:].pred_redeem_r13.mean()/1e6:.1f}w vs R6 {audit.iloc[15:].pred_redeem_r6.mean()/1e6:.1f}w ({(audit.iloc[15:].pred_redeem_r13.mean()/audit.iloc[15:].pred_redeem_r6.mean()-1)*100:+.2f}%)"
    )
    for _, r in audit.iterrows():
        dp_r6 = (r.pred_purchase_r13 / r.pred_purchase_r6 - 1.0) * 100
        dr_r6 = (r.pred_redeem_r13 / r.pred_redeem_r6 - 1.0) * 100
        dr_s2 = (r.pred_redeem_r13 / r.s1_r - 1.0) * 100
        flag = "  <-- IPO PRE" if dr_s2 > 0.5 else ""
        print(
            f"  {r.report_date.strftime('%Y-%m-%d %a')} | P: R6={r.pred_purchase_r6/1e6:5.1f} -> R13={r.pred_purchase_r13/1e6:5.1f}w ({dp_r6:+4.1f}%) | "
            f"R: R6={r.pred_redeem_r6/1e6:5.1f} -> R13={r.pred_redeem_r13/1e6:5.1f}w ({dr_r6:+5.1f}%, S2:{dr_s2:+5.1f}%){flag}"
        )

    # 5. Visual audit plot comparing R13 vs R6 & R12 on June OOF and Sep 2014
    r12_sep = pd.read_csv(EXP / "r12_final_stage2_exante_q50" / "test_201409.csv", parse_dates=["report_date"])
    fig, axes = plt.subplots(2, 2, figsize=(14, 8), dpi=130)
    j6 = s2_oof[s2_oof.fold == "m201406"].merge(
        r6_oof[r6_oof.fold == "m201406"][["report_date", "pred_purchase", "pred_redeem"]], on="report_date", suffixes=("_13", "_6")
    )
    axes[0, 0].plot(j6.report_date.dt.day, j6.true_purchase / 1e6, "k-o", ms=3, label="True P")
    axes[0, 0].plot(j6.report_date.dt.day, j6.pred_purchase_6 / 1e6, "--", alpha=0.7, label="R6 (131.23)")
    axes[0, 0].plot(j6.report_date.dt.day, j6.pred_purchase_13 / 1e6, "-", lw=2, label="R13 Surgical Calm")
    axes[0, 0].set_title(f"June 2014 OOF Purchase (R13 P={ev['folds']['m201406']['p_score_official']:.1f})")
    axes[0, 0].legend(fontsize=8)
    axes[0, 1].plot(j6.report_date.dt.day, j6.true_redeem / 1e6, "k-o", ms=3, label="True R")
    axes[0, 1].plot(j6.report_date.dt.day, j6.pred_redeem_6 / 1e6, "--", alpha=0.7, label="R6 (m06=94.6)")
    axes[0, 1].plot(j6.report_date.dt.day, j6.pred_redeem_13 / 1e6, "-", lw=2, label=f"R13 LOFO (m06={ev['folds']['m201406']['total_score_official']:.1f})")
    axes[0, 1].set_title(f"June 2014 OOF Redeem (R13 R={ev['folds']['m201406']['r_score_official']:.1f}, q=0.00)")
    axes[0, 1].legend(fontsize=8)
    d_sep = audit.report_date.dt.day
    axes[1, 0].plot(d_sep, audit.pred_purchase_r6 / 1e6, "--", alpha=0.75, label="R6 (131.23)")
    axes[1, 0].plot(d_sep, r12_sep.pred_purchase / 1e6, ":", alpha=0.65, label="R12 (120.88 - crashed)")
    axes[1, 0].plot(d_sep, audit.pred_purchase_r13 / 1e6, "-o", ms=3, lw=2, label="R13 Surgical Calm (q=0.00)")
    axes[1, 0].set_title("Sep 2014 Purchase Forecast (wan yuan)")
    axes[1, 0].legend(fontsize=8)
    axes[1, 1].plot(d_sep, audit.pred_redeem_r6 / 1e6, "--", alpha=0.75, label="R6 (131.23)")
    axes[1, 1].plot(d_sep, r12_sep.pred_redeem / 1e6, ":", alpha=0.65, label="R12 (120.88 - crashed)")
    axes[1, 1].plot(d_sep, audit.pred_redeem_r13 / 1e6, "-o", ms=3, lw=2, label="R13 Surgical Calm (q=0.00)")
    axes[1, 1].set_title("Sep 2014 Redeem Forecast (wan yuan)")
    axes[1, 1].legend(fontsize=8)
    for ax in axes.flat:
        ax.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(dest / "sep2014_audit.png")
    plt.close()
    print(f"\nSaved visual audit plot to {dest / 'sep2014_audit.png'}")

    # 6. Publish official submission CSV (30 lines, NO header, integer fen, ASCII LF, exact 870 bytes)
    sub_df = pd.DataFrame({
        "report_date": s2_sep["report_date"].dt.strftime("%Y%m%d"),
        "purchase": np.rint(s2_sep["pred_purchase"].to_numpy(float)).astype(np.int64),
        "redeem": np.rint(s2_sep["pred_redeem"].to_numpy(float)).astype(np.int64),
    })
    assert len(sub_df) == 30
    assert (sub_df["purchase"] > 0).all() and (sub_df["redeem"] > 0).all()
    assert list(sub_df["report_date"]) == [f"201409{d:02d}" for d in range(1, 31)]
    lines = [f"{r.report_date},{r.purchase},{r.redeem}" for r in sub_df.itertuples(index=False)]
    payload = ("\n".join(lines) + "\n").encode("ascii")
    assert len(payload) == 870, f"Unexpected byte length: {len(payload)}"

    out_path = ROOT / "outputs" / "tc_comp_predict_table.csv"
    out_path.write_bytes(payload)
    sha = hashlib.sha256(payload).hexdigest()
    print(f"\nPublished official submission: {out_path} | bytes={len(payload)} | lines={len(lines)} | SHA-256={sha}")


if __name__ == "__main__":
    main()
