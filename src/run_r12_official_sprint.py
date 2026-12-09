"""Evaluate K=5.9189-native Stage 1 models (5-ch & LGBM 6-ch) + Stage 2 strict LOFO at q_scale=0.50."""

from types import SimpleNamespace

import numpy as np
import pandas as pd

from .cv import CV5_FOLDS, TEST_SPLIT, make_causal_split
from .data import TARGETS, load_daily_panel
from .external_exante import build_exante_external_table
from .metrics import evaluate_cv5_official
from .models.r12_channel_spike import DAY, PRED, causal_qend_redeem_multiplier
from .models.r12_official_stage1 import r12_s3_official_5ch_cn, r12_s3_official_lgbm_6ch_cn
from .audit_stage2_external import EXP, fmt_row
from .audit_r12_sprint import causal_weekend_dom10_purchase_mult, run_lofo_sprint


EARLY_FOLDS = (
    SimpleNamespace(name="m201312", cutoff_date=pd.Timestamp("2013-11-30"), horizon_end=pd.Timestamp("2013-12-31")),
    SimpleNamespace(name="m201401", cutoff_date=pd.Timestamp("2013-12-31"), horizon_end=pd.Timestamp("2014-01-31")),
    SimpleNamespace(name="m201402", cutoff_date=pd.Timestamp("2014-01-31"), horizon_end=pd.Timestamp("2014-02-28")),
    SimpleNamespace(name="m201403", cutoff_date=pd.Timestamp("2014-02-28"), horizon_end=pd.Timestamp("2014-03-31")),
)


def eval_model_all(fn, panel, name, q_scale=0.50):
    p_idx = panel.set_index("report_date")
    early_fr, cv5_fr, by_n = [], [], {}
    for fold in EARLY_FOLDS:
        dates = pd.date_range(fold.cutoff_date + DAY, fold.horizon_end)
        pred = fn(panel, pd.DataFrame({"report_date": dates}), fold.cutoff_date, q_scale=q_scale)
        early_fr.append(pd.DataFrame({
            "fold": fold.name, "cutoff_date": fold.cutoff_date, "report_date": dates,
            "pred_purchase": pred["pred_purchase"].to_numpy(float),
            "pred_redeem": pred["pred_redeem"].to_numpy(float),
            "true_purchase": p_idx.loc[dates, TARGETS[0]].to_numpy(float),
            "true_redeem": p_idx.loc[dates, TARGETS[1]].to_numpy(float),
        }))
    for fold in CV5_FOLDS:
        dates = pd.date_range(fold.cutoff_date + DAY, fold.horizon_end)
        pred = fn(panel, pd.DataFrame({"report_date": dates}), fold.cutoff_date, q_scale=q_scale)
        df = pd.DataFrame({
            "fold": fold.name, "cutoff_date": fold.cutoff_date, "report_date": dates,
            "pred_purchase": pred["pred_purchase"].to_numpy(float),
            "pred_redeem": pred["pred_redeem"].to_numpy(float),
            "true_purchase": p_idx.loc[dates, TARGETS[0]].to_numpy(float),
            "true_redeem": p_idx.loc[dates, TARGETS[1]].to_numpy(float),
        })
        cv5_fr.append(df)
        by_n[fold.name] = df
    sep_dates = pd.date_range(TEST_SPLIT.cutoff_date + DAY, TEST_SPLIT.horizon_end)
    sep = fn(panel, pd.DataFrame({"report_date": sep_dates}), TEST_SPLIT.cutoff_date, q_scale=q_scale)
    by_n[TEST_SPLIT.name] = sep

    # Strict 0.00-fen truncated-panel replay check on 2014-05-31 & 2014-08-31!
    for fold in (CV5_FOLDS[2], TEST_SPLIT):
        t_tr = panel.loc[panel.report_date <= fold.cutoff_date].copy().reset_index(drop=True)
        _, fut = make_causal_split(panel, fold.cutoff_date, fold.horizon_end)
        rep = fn(t_tr, fut, fold.cutoff_date, q_scale=q_scale)
        diff = np.max(np.abs(rep[PRED].to_numpy(float) - by_n[fold.name][PRED].to_numpy(float)))
        assert diff == 0.0, f"Leakage in {name} @ {fold.cutoff_date}: {diff}"

    cv5 = pd.concat(cv5_fr, ignore_index=True)
    dest = EXP / name
    dest.mkdir(parents=True, exist_ok=True)
    cv5.to_csv(dest / "oof_cv5.csv", index=False, date_format="%Y-%m-%d")
    sep.to_csv(dest / "test_201409.csv", index=False, date_format="%Y-%m-%d")
    return pd.concat(early_fr, ignore_index=True), cv5, sep


def build_clean_ext():
    ext = build_exante_external_table().sort_values("report_date").reset_index(drop=True)
    n = len(ext)
    sub = ext["ipo_sub_cnt"].to_numpy(float)
    u3 = ext["ipo_unfreeze_cnt"].to_numpy(float)
    sh1m = ext["shibor_1m_prev"].to_numpy(float)
    dom = ext["report_date"].dt.day.to_numpy()
    mon = ext["report_date"].dt.month.to_numpy()
    sh_inv = ext["sh_inv_1m_3m"].to_numpy(float)

    pre_wave = np.zeros(n)
    for i in range(n):
        nxt1 = sub[i + 1] if i + 1 < n else 0.0
        nxt2 = sub[i + 2] if i + 2 < n else 0.0
        raw = max(nxt1, 0.75 * nxt2)
        if sub[i] >= 2.0:
            raw *= 0.20
        pre_wave[i] = np.log1p(max(0.0, raw - u3[i]))
    ext["ipo_batch_pre"] = pre_wave

    net_u3 = np.zeros(n)
    for i in range(n):
        nxt1 = sub[i + 1] if i + 1 < n else 0.0
        if u3[i] >= 2.0 and sub[i] == 0 and nxt1 == 0 and sh_inv[i] <= 0.25:
            net_u3[i] = np.log1p(u3[i])
    ext["ipo_net_unfreeze_t3"] = net_u3

    sh_lag5 = np.concatenate([np.full(5, sh1m[0]), sh1m[:-5]])
    post_q_retreat = np.isin(mon, [1, 4, 7, 10]) & (dom <= 5) & (sh1m <= sh_lag5 - 0.10)
    sub_lag1 = np.concatenate([[0.0], sub[:-1]])
    already_frozen = (sub >= 3.0) | (sub_lag1 >= 3.0)
    u3_next1 = np.concatenate([u3[1:], [0.0]])
    unfreeze_relief = (u3 >= 3.0) | (u3_next1 >= 3.0)

    inv = sh_inv.copy()
    inv[post_q_retreat | unfreeze_relief] = 0.0
    inv_g = inv.copy()
    inv_g[already_frozen] *= 0.25
    inv_g = inv_g * np.where(pre_wave > 1.0, 0.35, 1.0)
    ext["inv_1m_log_gated"] = 1.0 - np.exp(-inv_g / 0.45)

    gc7_inv = np.maximum(0.0, ext["gc007_pre"].to_numpy(float) - ext["shibor_3m_prev"].to_numpy(float))
    gc7_inv[post_q_retreat | unfreeze_relief | already_frozen] = 0.0
    gc7_inv = gc7_inv * np.where(pre_wave > 1.0, 0.25, 1.0)
    ext["gc7_sat"] = 1.0 - np.exp(-gc7_inv / 1.50)

    # Yu'EBao 7-day yield 7-day slope (strictly T-1!)
    ext["yb_slope7"] = ext["yuebao_7d_prev"] - ext["yuebao_7d_prev"].shift(7).bfill()
    ext["sh1m_j5_gated"] = np.zeros(n)
    return ext


def main():
    panel = load_daily_panel()
    q_scale = 0.50

    ear_5ch, cv5_5ch, sep_5ch = eval_model_all(r12_s3_official_5ch_cn, panel, "r12_s3_official_5ch_cn", q_scale=q_scale)
    ear_lgb, cv5_lgb, sep_lgb = eval_model_all(r12_s3_official_lgbm_6ch_cn, panel, "r12_s3_official_lgbm_6ch_cn", q_scale=q_scale)
    print("Strict 0.00-fen truncated-panel replay PASS for BOTH new K=5.9189-native models!\n")

    for lbl, df in [("New r12_s3_official_5ch (q=0.50)", cv5_5ch), ("New r12_s3_official_lgbm6 (q=0.50)", cv5_lgb)]:
        bp = (df.pred_purchase / df.true_purchase - 1.0).median() * 100
        br = (df.pred_redeem / df.true_redeem - 1.0).median() * 100
        print(fmt_row(lbl, df) + f" | med_bias=({bp:+.1f}%,{br:+.1f}%)")

    # Build clean 8-paradigm Stage 1 (ZERO CV weight tuning: equal geometric mean across 8 distinct families!)
    # Includes BOTH new K=5.9189-native sum-reconciled models (5-ch Huber + 6-ch LightGBM)!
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
        causal_qend_redeem_multiplier(panel, pd.DataFrame({"report_date": pd.date_range(f.cutoff_date + DAY, f.horizon_end)}), f.cutoff_date)[0] ** q_scale
        for f in CV5_FOLDS
    ])
    q_sep = causal_qend_redeem_multiplier(
        panel, pd.DataFrame({"report_date": pd.date_range(TEST_SPLIT.cutoff_date + DAY, TEST_SPLIT.horizon_end)}), TEST_SPLIT.cutoff_date
    )[0] ** q_scale
    d10_cv5 = np.concatenate([
        causal_weekend_dom10_purchase_mult(panel, pd.date_range(f.cutoff_date + DAY, f.horizon_end), f.cutoff_date)
        for f in CV5_FOLDS
    ])
    d10_sep = causal_weekend_dom10_purchase_mult(
        panel, pd.date_range(TEST_SPLIT.cutoff_date + DAY, TEST_SPLIT.horizon_end), TEST_SPLIT.cutoff_date
    )

    # Note: Use arithmetic mean (NOT geometric mean!) across paradigms so ensemble Jensen downward shift is zero!
    s1_oof = p_oofs[0].copy()
    s1_sep = p_seps[0].copy()
    s1_oof["pred_purchase"] = np.mean(
        [d["pred_purchase"].to_numpy(float) * d10_cv5 for d in p_oofs]
        + [cv5_5ch["pred_purchase"].to_numpy(float), cv5_lgb["pred_purchase"].to_numpy(float)],
        axis=0,
    )
    s1_oof["pred_redeem"] = np.mean(
        [d["pred_redeem"].to_numpy(float) * q_cv5 for d in r_oofs]
        + [cv5_5ch["pred_redeem"].to_numpy(float), cv5_lgb["pred_redeem"].to_numpy(float)],
        axis=0,
    )
    s1_sep["pred_purchase"] = np.mean(
        [d["pred_purchase"].to_numpy(float) * d10_sep for d in p_seps]
        + [sep_5ch["pred_purchase"].to_numpy(float), sep_lgb["pred_purchase"].to_numpy(float)],
        axis=0,
    )
    s1_sep["pred_redeem"] = np.mean(
        [d["pred_redeem"].to_numpy(float) * q_sep for d in r_seps]
        + [sep_5ch["pred_redeem"].to_numpy(float), sep_lgb["pred_redeem"].to_numpy(float)],
        axis=0,
    )

    ear_ens = ear_5ch.copy()
    ear_ens["pred_purchase"] = 0.5 * (ear_5ch["pred_purchase"].to_numpy(float) + ear_lgb["pred_purchase"].to_numpy(float))
    ear_ens["pred_redeem"] = 0.5 * (ear_5ch["pred_redeem"].to_numpy(float) + ear_lgb["pred_redeem"].to_numpy(float))

    ext = build_clean_ext()
    NEG, POS = (-1.0, 0.0), (0.0, 1.0)
    print("\n=== STRICT LOFO ON 8-PARADIGM STAGE 1 (q_scale=0.50, ARITHMETIC MEAN + K=5.9189-NATIVE MODELS) ===")
    for lbl, ps, rs in [
        ("0. Stage 1 (8-paradigm, q=0.50)", [], []),
        ("1. + IPO + inv_sat", [("ipo_net_unfreeze_t3", POS)], [("ipo_batch_pre", POS), ("inv_1m_log_gated", POS)]),
        ("2. + gc7_sat (pre-mkt GC007)", [("ipo_net_unfreeze_t3", POS)], [("ipo_batch_pre", POS), ("inv_1m_log_gated", POS), ("gc7_sat", POS)]),
        ("3. + yb_slope7 (T-1 Yuebao 7d)", [("ipo_net_unfreeze_t3", POS), ("yb_slope7", POS)], [("ipo_batch_pre", POS), ("inv_1m_log_gated", POS), ("gc7_sat", POS), ("yb_slope7", NEG)]),
        ("4. + yb_slope7 (P only)", [("ipo_net_unfreeze_t3", POS), ("yb_slope7", POS)], [("ipo_batch_pre", POS), ("inv_1m_log_gated", POS), ("gc7_sat", POS)]),
    ]:
        out, sep_out, bp, br, _, fbr = run_lofo_sprint(s1_oof, s1_sep, ear_ens, ext, ps, rs, l2_rel=0.25, min_l2=0.8)
        print(fmt_row(lbl, out))
        if lbl.startswith("2.") or lbl.startswith("3.") or lbl.startswith("4."):
            ev = evaluate_cv5_official(out)["folds"]
            print(f"    P/R: m06=({ev['m201406']['p_score_official']:.1f},{ev['m201406']['r_score_official']:.1f}) "
                  f"m07=({ev['m201407']['p_score_official']:.1f},{ev['m201407']['r_score_official']:.1f}) "
                  f"m08=({ev['m201408']['p_score_official']:.1f},{ev['m201408']['r_score_official']:.1f}) | "
                  f"bP={np.round(bp,3)} bR={np.round(br,3)}")
            print(f"    Sep 2014 mean P/R (wan): {sep_out.pred_purchase.mean()/1e6:.2f} / {sep_out.pred_redeem.mean()/1e6:.2f} (H1 R={sep_out.iloc[:12].pred_redeem.mean()/1e6:.1f}, H2 R={sep_out.iloc[12:].pred_redeem.mean()/1e6:.1f})")


if __name__ == "__main__":
    main()
