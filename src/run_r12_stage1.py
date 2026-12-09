"""Run and audit Round 12 Stage 1 (pure internal-data channel + tier3 whale + multi-paradigm Q-end H2)."""

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .cv import CV5_FOLDS, TEST_SPLIT, make_causal_split
from .data import TARGETS, load_daily_panel
from .metrics import evaluate_cv5_official
from .models.r12_channel_spike import (
    DAY,
    PRED,
    causal_qend_redeem_multiplier,
    get_calendar,
    r12_s1_channel_spike_internal_cn,
    r12_s1_tier3_whale_internal_cn,
)
from .models.r8_periodic_clean import ROOT


EXP = ROOT / "experiments"
TRUTH = ["true_purchase", "true_redeem"]


def evaluate_split(fn, panel, fold):
    dates = pd.date_range(fold.cutoff_date + DAY, fold.horizon_end)
    future = pd.DataFrame({"report_date": dates})
    pred = fn(panel, future, fold.cutoff_date)
    np.testing.assert_array_equal(pd.DatetimeIndex(pred["report_date"]), dates)
    if fold.name == TEST_SPLIT.name:
        return pred
    info = get_calendar(dates)[["eval_slice", "is_month_start", "is_month_end"]].reset_index(drop=True)
    info.insert(0, "horizon", np.arange(1, len(dates) + 1))
    info.insert(0, "report_date", dates)
    info.insert(0, "cutoff_date", fold.cutoff_date)
    info.insert(0, "fold", fold.name)
    info[PRED] = pred[PRED].to_numpy(float)
    info[TRUTH] = panel.set_index("report_date").loc[dates, list(TARGETS)].to_numpy(float)
    info.attrs = pred.attrs.copy()
    return info


def run_model_cv5_and_sep(fn, panel, name):
    frames, by_name = [], {}
    for fold in [*CV5_FOLDS, TEST_SPLIT]:
        fr = evaluate_split(fn, panel, fold)
        frames.append(fr)
        by_name[fold.name] = fr
    cv5 = pd.concat(frames[:5], ignore_index=True)
    sep = frames[-1]

    # Strict truncated-panel replay check on 2014-05-31 (m201406) & 2014-08-31 (test_201409)
    for lbl, fold in [("2014-05-31", CV5_FOLDS[2]), ("2014-08-31", TEST_SPLIT)]:
        t_trunc = panel.loc[panel.report_date <= fold.cutoff_date].copy().reset_index(drop=True)
        _, fut = make_causal_split(panel, fold.cutoff_date, fold.horizon_end)
        rep = fn(t_trunc, fut, fold.cutoff_date)
        delta = np.abs(rep[PRED].to_numpy(float) - by_name[fold.name][PRED].to_numpy(float))
        assert delta.max() == 0.0, f"Leakage in replay {name} @ {lbl}: {delta.max()}"

    dest = EXP / name
    dest.mkdir(parents=True, exist_ok=True)
    cv5.to_csv(dest / "oof_cv5.csv", index=False, date_format="%Y-%m-%d")
    sep.to_csv(dest / "test_201409.csv", index=False, date_format="%Y-%m-%d")
    return cv5, sep, by_name


def print_row(label, df):
    res = evaluate_cv5_official(df)
    f = res["folds"]
    cv_p = np.mean([
        (g.pred_purchase.std() / g.pred_purchase.mean()) / (g.true_purchase.std() / g.true_purchase.mean())
        for _, g in df.groupby("fold")
    ])
    cv_r = np.mean([
        (g.pred_redeem.std() / g.pred_redeem.mean()) / (g.true_redeem.std() / g.true_redeem.mean())
        for _, g in df.groupby("fold")
    ])
    print(
        f"{label:28s} | CV5={res['cv5_mean_official']:6.2f} | min={res['cv5_min_official']:6.2f} "
        f"({res['min_to_mean_ratio']:.3f}, ok={str(res['min_fold_gate_pass'])[0]}) "
        f"| m04={f['m201404']['total_score_official']:5.1f} m05={f['m201405']['total_score_official']:5.1f} "
        f"m06={f['m201406']['total_score_official']:5.1f} m07={f['m201407']['total_score_official']:5.1f} "
        f"m08={f['m201408']['total_score_official']:5.1f} "
        f"| z={res['zero_days_total']:2d}(m6={f['m201406']['zero_days_p']+f['m201406']['zero_days_r']:2d}) "
        f"| sig={res['cv5_sigma_weighted']:.3f} cvr=({cv_p:.2f},{cv_r:.2f})"
    )


@threadpool_limits.wrap(limits=1)
def main():
    panel = load_daily_panel()

    cv5_ch, sep_ch, by_ch = run_model_cv5_and_sep(
        r12_s1_channel_spike_internal_cn, panel, "r12_s1_channel_spike_internal_cn"
    )
    cv5_t3, sep_t3, by_t3 = run_model_cv5_and_sep(
        r12_s1_tier3_whale_internal_cn, panel, "r12_s1_tier3_whale_internal_cn"
    )
    print("Strict truncated-panel replay (2014-05-31 & 2014-08-31): 0.00 fen PASS for both Stage 1 models!\n")

    # Compute strictly causal Q-end H2 transfer-weighted total redeem multiplier for every fold + Sep
    q_mult_cv5 = []
    for fold in CV5_FOLDS:
        dates = pd.date_range(fold.cutoff_date + DAY, fold.horizon_end)
        mult, tr_sh, q_aud = causal_qend_redeem_multiplier(panel, pd.DataFrame({"report_date": dates}), fold.cutoff_date)
        q_mult_cv5.append(mult)
        if fold.name == "m201406":
            print(f"Causal Q-end H2 multiplier for m201406: tr_share={tr_sh:.3f}, lifts={ {k: round(v,3) for k,v in q_aud.items()} }, max_mult={mult.max():.3f}")
    q_mult_cv5 = np.concatenate(q_mult_cv5)

    sep_dates = pd.date_range(TEST_SPLIT.cutoff_date + DAY, TEST_SPLIT.horizon_end)
    q_mult_sep, tr_sh_sep, q_aud_sep = causal_qend_redeem_multiplier(
        panel, pd.DataFrame({"report_date": sep_dates}), TEST_SPLIT.cutoff_date
    )
    print(f"Causal Q-end H2 multiplier for Sep2014: tr_share={tr_sh_sep:.3f}, lifts={ {k: round(v,3) for k,v in q_aud_sep.items()} }, max_mult={q_mult_sep.max():.3f}\n")

    # Load existing pure-internal multi-paradigm pillars (all strictly <= cutoff_date, originally Q-end=False):
    #   - final_round6_ensemble (#1 online best 131.23, balanced periodic/SSM/micro/GAM)
    #   - r7_b2_tier_turnover_decoupled (micro tier turnover, m04=148.5 m05=159.3)
    #   - r11_c1_accounting_ucm_cn (accounting UCM state-space, m06=100.2)
    #   - r9_d1_tv_pspline_gam_clean_cn (GAM spline, m07=138.7 m08=142.5)
    pillars = {
        "r6": "final_round6_ensemble",
        "r7_b2": "r7_b2_tier_turnover_decoupled",
        "r11_c1": "r11_c1_accounting_ucm_cn",
        "r9_d1": "r9_d1_tv_pspline_gam_clean_cn",
        "r11": "final_round11_ensemble",
    }
    oofs = {k: pd.read_csv(EXP / v / "oof_cv5.csv", parse_dates=["report_date"]) for k, v in pillars.items()}
    seps = {k: pd.read_csv(EXP / v / "test_201409.csv", parse_dates=["report_date"]) for k, v in pillars.items()}

    # Apply strictly causal Q-end H2 transfer-weighted multiplier to the Q-end=False base pillars
    # (exact 1.0000 on Apr/May/Jul/Aug; strictly causal transfer H2 surge on Jun/Sep!)
    r6_q = oofs["r6"].copy()
    r6_q["pred_redeem"] = r6_q["pred_redeem"].to_numpy(float) * q_mult_cv5

    # Clean equal-paradigm pure-internal Stage 1 ensemble (ZERO CV weight-tuning! Equal 1/6 weights across 6 distinct paradigms):
    #   1. r6 (balanced 5-paradigm core, + causal Q-end H2)
    #   2. r7_b2 (micro 4-tier turnover, + causal Q-end H2)
    #   3. r11_c1 (accounting state-space UCM, + causal Q-end H2)
    #   4. r9_d1 (time-varying P-spline GAM, + causal Q-end H2)
    #   5. r12_s1_channel_spike (new 5-channel spike model, already has native Q-end H2)
    #   6. r12_s1_tier3_whale (new uncapped >200k whale tier model, already has native Q-end H2)
    s1_cv5 = oofs["r6"].copy()
    s1_sep = seps["r6"].copy()
    p_stack_cv5 = np.vstack([
        oofs["r6"]["pred_purchase"].to_numpy(float),
        oofs["r7_b2"]["pred_purchase"].to_numpy(float),
        oofs["r11_c1"]["pred_purchase"].to_numpy(float),
        oofs["r9_d1"]["pred_purchase"].to_numpy(float),
        cv5_ch["pred_purchase"].to_numpy(float),
        cv5_t3["pred_purchase"].to_numpy(float),
    ])
    r_stack_cv5 = np.vstack([
        oofs["r6"]["pred_redeem"].to_numpy(float) * q_mult_cv5,
        oofs["r7_b2"]["pred_redeem"].to_numpy(float) * q_mult_cv5,
        oofs["r11_c1"]["pred_redeem"].to_numpy(float) * q_mult_cv5,
        oofs["r9_d1"]["pred_redeem"].to_numpy(float) * q_mult_cv5,
        cv5_ch["pred_redeem"].to_numpy(float),
        cv5_t3["pred_redeem"].to_numpy(float),
    ])
    p_stack_sep = np.vstack([
        seps["r6"]["pred_purchase"].to_numpy(float),
        seps["r7_b2"]["pred_purchase"].to_numpy(float),
        seps["r11_c1"]["pred_purchase"].to_numpy(float),
        seps["r9_d1"]["pred_purchase"].to_numpy(float),
        sep_ch["pred_purchase"].to_numpy(float),
        sep_t3["pred_purchase"].to_numpy(float),
    ])
    r_stack_sep = np.vstack([
        seps["r6"]["pred_redeem"].to_numpy(float) * q_mult_sep,
        seps["r7_b2"]["pred_redeem"].to_numpy(float) * q_mult_sep,
        seps["r11_c1"]["pred_redeem"].to_numpy(float) * q_mult_sep,
        seps["r9_d1"]["pred_redeem"].to_numpy(float) * q_mult_sep,
        sep_ch["pred_redeem"].to_numpy(float),
        sep_t3["pred_redeem"].to_numpy(float),
    ])
    # Equal geometric mean across the 6 distinct internal paradigms (zero CV tuning!)
    s1_cv5["pred_purchase"] = np.exp(np.mean(np.log(p_stack_cv5), axis=0))
    s1_cv5["pred_redeem"] = np.exp(np.mean(np.log(r_stack_cv5), axis=0))
    s1_sep["pred_purchase"] = np.exp(np.mean(np.log(p_stack_sep), axis=0))
    s1_sep["pred_redeem"] = np.exp(np.mean(np.log(r_stack_sep), axis=0))

    dest_ens = EXP / "r12_stage1_internal_ensemble"
    dest_ens.mkdir(parents=True, exist_ok=True)
    s1_cv5.to_csv(dest_ens / "oof_cv5.csv", index=False, date_format="%Y-%m-%d")
    s1_sep.to_csv(dest_ens / "test_201409.csv", index=False, date_format="%Y-%m-%d")

    print("=== OFFICIAL K=5.9189 CV5 COMPARISON (PURE INTERNAL STAGE 1 — ZERO EXTERNAL DATA) ===")
    print_row("R6 (131.23 #1 online)", oofs["r6"])
    print_row("R11 (current)", oofs["r11"])
    print_row("R6 + causal Q-end H2", r6_q)
    print_row("R12_S1A 5-channel (v2)", cv5_ch)
    print_row("R12_S1B tier3 whale", cv5_t3)
    print_row("R12_Stage1 6-paradigm ENS", s1_cv5)

    print(f"\nStage 1 Sep 2014 mean P/R (wan): {s1_sep.pred_purchase.mean()/1e6:.2f} / {s1_sep.pred_redeem.mean()/1e6:.2f}")
    print(f"Stage 1 Sep 2014 H1 (1..12) vs H2 (13..30) R (wan): H1={s1_sep.iloc[:12].pred_redeem.mean()/1e6:.1f} vs H2={s1_sep.iloc[12:].pred_redeem.mean()/1e6:.1f}")


if __name__ == "__main__":
    main()
