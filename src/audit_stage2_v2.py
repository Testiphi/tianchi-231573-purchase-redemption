"""Stage 2 v2: Deadzone SHIBOR_1M surge + deduped IPO batch pre-funding + causal early-history (2013-12..2014-03) LOFO.

Every single evaluation on CV5 folds (m201404..m201408) is STRICT Leave-One-Fold-Out (LOFO):
when evaluating fold k, fold k is 100% excluded from Stage 2 training!
Early causal OOF folds (2013-12, 2014-01, 2014-02, 2014-03) are generated strictly causally
(<= prior month-end) so Stage 2 can legitimately observe the Dec-2013 cash crunch, Jan-2014 IPO
restart (34 stocks), and Feb-2014 PBOC 14d repo cut before predicting Jun/Jul/Aug 2014!
"""

from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .cv import CV5_FOLDS
from .data import TARGETS, load_daily_panel
from .external_exante import build_exante_external_table
from .metrics import evaluate_cv5_official
from .models.r12_channel_spike import DAY, PRED, r12_s1_channel_spike_internal_cn
from .audit_stage2_external import build_stage1_bases, fmt_row


EARLY_FOLDS = (
    SimpleNamespace(name="m201312", cutoff_date=pd.Timestamp("2013-11-30"), horizon_end=pd.Timestamp("2013-12-31")),
    SimpleNamespace(name="m201401", cutoff_date=pd.Timestamp("2013-12-31"), horizon_end=pd.Timestamp("2014-01-31")),
    SimpleNamespace(name="m201402", cutoff_date=pd.Timestamp("2014-01-31"), horizon_end=pd.Timestamp("2014-02-28")),
    SimpleNamespace(name="m201403", cutoff_date=pd.Timestamp("2014-02-28"), horizon_end=pd.Timestamp("2014-03-31")),
)


def build_early_causal_oof(panel):
    """Strictly causal OOF predictions for 2013-12..2014-03 using pure-internal Stage 1."""
    frames = []
    p_idx = panel.set_index("report_date")
    for fold in EARLY_FOLDS:
        dates = pd.date_range(fold.cutoff_date + DAY, fold.horizon_end)
        pred = r12_s1_channel_spike_internal_cn(panel, pd.DataFrame({"report_date": dates}), fold.cutoff_date)
        df = pd.DataFrame({
            "fold": fold.name,
            "cutoff_date": fold.cutoff_date,
            "report_date": dates,
            "pred_purchase": pred["pred_purchase"].to_numpy(float),
            "pred_redeem": pred["pred_redeem"].to_numpy(float),
            "true_purchase": p_idx.loc[dates, TARGETS[0]].to_numpy(float),
            "true_redeem": p_idx.loc[dates, TARGETS[1]].to_numpy(float),
        })
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def add_refined_external_features(ext_df):
    """Add deadzone-filtered & batch-deduped ex-ante external features (100% pre-market!)."""
    df = ext_df.copy().sort_values("report_date").reset_index(drop=True)
    sub = df["ipo_sub_cnt"].to_numpy(float)
    n = len(df)

    # 1. Deduped IPO batch pre-funding (avoids double-counting Day 1 + Day 2 of back-to-back batches!):
    #    - If day T is NOT already a big subscription day (sub[T]==0), investors pre-redeem on T-1 & T-2
    #      for the upcoming wave max(sub[T+1], sub[T+2])!
    #    - If day T IS already a subscription day (sub[T]>0), pre-funding for T+1 is attenuated (0.35x)
    #      because cash was already pulled before the batch started!
    pre_wave = np.zeros(n)
    for i in range(n):
        nxt1 = sub[i + 1] if i + 1 < n else 0.0
        nxt2 = sub[i + 2] if i + 2 < n else 0.0
        # Discount T+2 slightly vs T+1, take max (not sum!) so 2-day batches don't explode
        w = max(nxt1, 0.85 * nxt2)
        if sub[i] > 0:
            w *= 0.25  # already inside subscription day -> cash already out!
        pre_wave[i] = np.log1p(w)
    df["ipo_batch_pre"] = pre_wave

    # Net IPO T+3 unfreeze: unfrozen cash flows back into Yu'EBao ONLY when there is no concurrent
    # or next-day IPO subscription absorbing the liquidity (e.g. 07-28 & 09-29, NOT mid-wave 06-23!).
    u3 = df["ipo_unfreeze_cnt"].to_numpy(float)
    net_u3 = np.zeros(n)
    for i in range(n):
        nxt1 = sub[i + 1] if i + 1 < n else 0.0
        if u3[i] > 0 and sub[i] == 0 and nxt1 == 0:
            net_u3[i] = np.log1p(u3[i])
    df["ipo_net_unfreeze_t3"] = net_u3

    # 2. Deadzone-filtered SHIBOR_1M liquidity stress (strictly T-1 published vs 60-trading-day median!):
    #    Ignores normal +/- 0.30% daily chatter; activates ONLY on genuine interbank squeezes!
    df["sh1m_surge_dz"] = np.maximum(0.0, df["shibor1m_surge"] - 0.30)
    #    Arbitrage spread deadzone: activates ONLY when SHIBOR_1M exceeds Yu'EBao 7d by > +0.35%!
    df["sh1m_spread_dz"] = np.maximum(0.0, df["shibor1m_yb_spread_pos"] - 0.35)
    #    GC007 deadzone (strictly pre-market open(T))
    df["gc007_spike_dz"] = np.maximum(0.0, df["gc007_spike"] - 0.35)

    # 3. PBOC 14-day repo cut notice (affects notice day T0 and next day T1)
    pboc0 = df["pboc_cut_t0"].to_numpy(float)
    pboc1 = np.concatenate([[0.0], pboc0[:-1]])
    df["pboc_cut_eff"] = np.maximum(pboc0, 0.70 * pboc1)

    return df


def fit_signed_ridge_w(X, y, w, bounds, l2_rel=0.30, min_l2=1.0):
    p = X.shape[1]
    if p == 0:
        return np.zeros(0)
    col_ss = np.sum((X * X) * w[:, None], axis=0)
    alphas = np.maximum(min_l2, l2_rel * col_ss)

    def obj(b):
        r = X @ b - y
        val = 0.5 * float(w @ (r * r)) + 0.5 * float(alphas @ (b * b))
        grad = X.T @ (w * r) + alphas * b
        return val, grad

    res = minimize(obj, np.zeros(p), jac=True, method="L-BFGS-B", bounds=bounds)
    return res.x


def run_lofo(base_oof, early_oof, ext_df, p_specs, r_specs, use_early=False, l2_rel=0.35, min_l2=1.5):
    m = base_oof.merge(ext_df, on="report_date", how="left")
    m["wt"] = 1.0
    m["lr_p"] = np.clip(np.log(m["true_purchase"].to_numpy(float) / m["pred_purchase"].to_numpy(float)), -0.7, 0.7)
    m["lr_r"] = np.clip(np.log(m["true_redeem"].to_numpy(float) / m["pred_redeem"].to_numpy(float)), -0.7, 0.7)
    if use_early:
        me = early_oof.merge(ext_df, on="report_date", how="left")
        me["wt"] = 0.50
        # Exclude Spring Festival week (2014-01-28..2014-02-09) from residual regression
        me = me[~((me["report_date"] >= "2014-01-28") & (me["report_date"] <= "2014-02-09"))].copy()
        me["lr_p"] = np.clip(np.log(me["true_purchase"].to_numpy(float) / me["pred_purchase"].to_numpy(float)), -0.7, 0.7)
        me["lr_r"] = np.clip(np.log(me["true_redeem"].to_numpy(float) / me["pred_redeem"].to_numpy(float)), -0.7, 0.7)
        # De-mean each early growth-phase month by its calm-day median so Jan-2014 hypergrowth drift
        # cannot bias event slopes (keeps ONLY relative event spikes vs calm days in that month!).
        for fn in me["fold"].unique():
            mask = me["fold"] == fn
            calm = mask & (me["ipo_batch_pre"] == 0) & (me["sh1m_surge_dz"] == 0)
            if calm.sum() >= 5:
                me.loc[mask, "lr_p"] -= float(me.loc[calm, "lr_p"].median())
                me.loc[mask, "lr_r"] -= float(me.loc[calm, "lr_r"].median())
        pool = pd.concat([me, m], ignore_index=True)
    else:
        pool = m.copy()

    p_cols = [c for c, _ in p_specs]
    p_bounds = [b for _, b in p_specs]
    r_cols = [c for c, _ in r_specs]
    r_bounds = [b for _, b in r_specs]

    out = base_oof.copy()
    adj_p = np.zeros(len(m))
    adj_r = np.zeros(len(m))
    fold_br = {}

    for fold_name in sorted(m["fold"].unique()):
        te_mask_m = (m["fold"] == fold_name).to_numpy()
        tr_df = pool[pool["fold"] != fold_name]
        te_df = m[te_mask_m]

        y_p = tr_df["lr_p"].to_numpy(float)
        y_r = tr_df["lr_r"].to_numpy(float)
        w = tr_df["wt"].to_numpy(float)

        Xp_tr = tr_df[p_cols].to_numpy(float) if p_cols else np.zeros((len(tr_df), 0))
        Xr_tr = tr_df[r_cols].to_numpy(float) if r_cols else np.zeros((len(tr_df), 0))
        Xp_te = te_df[p_cols].to_numpy(float) if p_cols else np.zeros((len(te_df), 0))
        Xr_te = te_df[r_cols].to_numpy(float) if r_cols else np.zeros((len(te_df), 0))

        bp = fit_signed_ridge_w(Xp_tr, y_p, w, p_bounds, l2_rel=l2_rel, min_l2=min_l2)
        br = fit_signed_ridge_w(Xr_tr, y_r, w, r_bounds, l2_rel=l2_rel, min_l2=min_l2)
        if len(bp):
            adj_p[te_mask_m] = np.clip(Xp_te @ bp, -0.50, 0.50)
        if len(br):
            adj_r[te_mask_m] = np.clip(Xr_te @ br, -0.50, 0.50)
        fold_br[fold_name] = br

    out["pred_purchase"] = base_oof["pred_purchase"].to_numpy(float) * np.exp(adj_p)
    out["pred_redeem"] = base_oof["pred_redeem"].to_numpy(float) * np.exp(adj_r)

    y_p = pool["lr_p"].to_numpy(float)
    y_r = pool["lr_r"].to_numpy(float)
    w = pool["wt"].to_numpy(float)
    bp_all = fit_signed_ridge_w(pool[p_cols].to_numpy(float) if p_cols else np.zeros((len(pool), 0)), y_p, w, p_bounds, l2_rel=l2_rel, min_l2=min_l2)
    br_all = fit_signed_ridge_w(pool[r_cols].to_numpy(float) if r_cols else np.zeros((len(pool), 0)), y_r, w, r_bounds, l2_rel=l2_rel, min_l2=min_l2)
    return out, bp_all, br_all, fold_br


def main():
    panel = load_daily_panel()
    ext = add_refined_external_features(build_exante_external_table())
    (base0_oof, _), (baseq_oof, _) = build_stage1_bases(panel)
    early_oof = build_early_causal_oof(panel)

    NEG = (-0.50, 0.0)
    POS = (0.0, 0.60)

    specs = [
        ("0. Stage 1 only", [], []),
        ("1. + Deduped IPO + Net T+3", [("ipo_sub_t0", NEG), ("ipo_net_unfreeze_t3", POS)], [("ipo_batch_pre", POS)]),
        ("2. + SH1M_surge_dz (60d med)", [("ipo_sub_t0", NEG), ("ipo_net_unfreeze_t3", POS)], [("ipo_batch_pre", POS), ("sh1m_surge_dz", POS)]),
        ("3. + SH1M_spread_dz (>+0.35%)", [("ipo_sub_t0", NEG), ("ipo_net_unfreeze_t3", POS)], [("ipo_batch_pre", POS), ("sh1m_surge_dz", POS), ("sh1m_spread_dz", POS)]),
        ("4. + PBOC_cut_eff", [("ipo_sub_t0", NEG), ("ipo_net_unfreeze_t3", POS), ("pboc_cut_eff", NEG)], [("ipo_batch_pre", POS), ("sh1m_surge_dz", POS)]),
        ("5. + GC007_spike_dz (>0.35)", [("ipo_sub_t0", NEG), ("ipo_net_unfreeze_t3", POS), ("pboc_cut_eff", NEG)], [("ipo_batch_pre", POS), ("sh1m_surge_dz", POS), ("gc007_spike_dz", POS)]),
    ]

    for bname, boof in [("BASE-0 (Calm, NO calendar Q-end)", base0_oof), ("BASE-Q (Internal + Causal Q-end H2)", baseq_oof)]:
        for use_early in (False, True):
            tag = "CV5+Early(13-12..14-03)" if use_early else "CV5-only"
            print(f"\n=== STRICT LOFO ON {bname} [{tag}] ===")
            for lbl, p_sp, r_sp in specs:
                out, bp, br, fbr = run_lofo(boof, early_oof, ext, p_sp, r_sp, use_early=use_early, l2_rel=0.35, min_l2=1.5)
                print(fmt_row(lbl, out))
                if lbl.startswith("2.") or lbl.startswith("4."):
                    p_str = ", ".join(f"{c}={v:+.3f}" for (c, _), v in zip(p_sp, bp))
                    r_str = ", ".join(f"{c}={v:+.3f}" for (c, _), v in zip(r_sp, br))
                    print(f"    full beta_P: [{p_str}] | full beta_R: [{r_str}] | m06-LOFO beta_R: {np.round(fbr['m201406'], 3)}")


if __name__ == "__main__":
    main()
