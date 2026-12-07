"""Run Round 8 Workstream W31D — Paradigm 4 Standalone Direct-Metric GAM & Non-Linear ML/Neural Suite.

Evaluates and saves:
  - experiments/r8_d1_standalone_tv_pspline_gam_cn/{oof_cv5.csv, oof_cv10.csv, test_201409.csv, summary.json}
  - experiments/r8_d2_standalone_direct_gbdt_mlp_cn/{oof_cv5.csv, oof_cv10.csv, test_201409.csv, summary.json}
  - experiments/r8_w31d_report/summary.json

Enforces ALL hard anti-clone, zero-leakage, replay, quarter-end-flip, and determinism audits.
Does NOT touch experiments/leaderboard.csv or any frozen production files.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.calendar_cn import build_calendar_df
from src.cv import (
    CV5_FOLDS,
    CV10_FOLDS,
    TEST_SPLIT,
    evaluate_and_save_model,
    make_causal_split,
)
from src.data import ROOT, load_daily_panel
from src.metrics import evaluate_by_slice, evaluate_predictions
from src.models.r8_gam_ml_standalone import (
    _detect_cat4_step,
    r8_d1_standalone_tv_pspline_gam_cn,
    r8_d2_standalone_direct_gbdt_mlp_cn,
)

EXPERIMENTS = ROOT / "experiments"
PRED_COLS = ["pred_purchase", "pred_redeem"]
TRUTH_COLS = ["true_purchase", "true_redeem"]
CURVES = ("lin", "pow15", "pow2", "exp", "cos")
MJA_FOLDS = ["m201405", "m201407", "m201408"]
CV4_FOLDS = ["m201404", "m201405", "m201407", "m201408"]
C10_MATURE7 = ["r20140331", "r20140415", "r20140430", "r20140515", "r20140630", "r20140715", "r20140801"]
C10_MATURE5 = ["r20140430", "r20140515", "r20140630", "r20140715", "r20140801"]
C10_STRICT5 = ["r20140415", "r20140430", "r20140515", "r20140630", "r20140801"]
FORBIDDEN_IMPORTS = (
    "r6_decoupled_periodic",
    "r7_decoupled_periodic_v2",
    "r8_periodic_clean",
    "r6_micro_ledger",
    "r7_gam_ml_v2",
)
KEY_DAYS = [1, 4, 5, 6, 7, 8, 9, 10, 13, 14, 20, 21, 28, 29, 30]


def audit_zero_clone_imports(module_path: Path) -> dict:
    """AST-audit module_path to guarantee ZERO imports of periodic or micro-ledger anchors."""
    source = module_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(module_path))
    imports: list[str] = []
    violations: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.append(alias.name)
                if any(bad in alias.name for bad in FORBIDDEN_IMPORTS):
                    violations.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            for alias in node.names:
                full = f"{mod}.{alias.name}" if mod else alias.name
                imports.append(full)
                if any(bad in full for bad in FORBIDDEN_IMPORTS):
                    violations.append(full)
    passed = len(violations) == 0
    if not passed:
        raise RuntimeError(f"Zero-clone AST audit FAILED: {violations}")
    return {
        "checked_file": str(module_path),
        "forbidden_patterns": list(FORBIDDEN_IMPORTS),
        "violations": violations,
        "passed": passed,
    }


def check_oof_schema_match(model_id: str) -> dict:
    """Verify saved OOF metadata rows & columns match frozen Round 4 identically."""
    r4_dir = EXPERIMENTS / "final_round4_ensemble"
    m_dir = EXPERIMENTS / model_id
    for suite in ("cv5", "cv10"):
        ref = pd.read_csv(r4_dir / f"oof_{suite}.csv", parse_dates=["cutoff_date", "report_date"])
        act = pd.read_csv(m_dir / f"oof_{suite}.csv", parse_dates=["cutoff_date", "report_date"])
        meta_cols = [c for c in act.columns if c not in PRED_COLS]
        pd.testing.assert_frame_equal(act[meta_cols], ref[meta_cols], check_dtype=False)
        assert np.isfinite(act[PRED_COLS].to_numpy(float)).all()
        assert (act[PRED_COLS].to_numpy(float) > 0.0).all()
    test = pd.read_csv(m_dir / "test_201409.csv", parse_dates=["report_date"])
    expected_dates = pd.date_range("2014-09-01", "2014-09-30")
    np.testing.assert_array_equal(pd.DatetimeIndex(test["report_date"]), expected_dates)
    assert list(test.columns) == ["report_date", "pred_purchase", "pred_redeem"]
    assert np.isfinite(test[PRED_COLS].to_numpy(float)).all()
    assert (test[PRED_COLS].to_numpy(float) > 0.0).all()
    return {"cv5_metadata_match": True, "cv10_metadata_match": True, "test_201409_valid": True}


def compute_headlines(oof5: pd.DataFrame, oof10: pd.DataFrame, summary: dict, ref_cv5: pd.DataFrame) -> dict:
    """Compute comprehensive 15-fold headlines, slices, correlations, blend lift, and biases."""
    f5 = summary["cv5_folds"]
    f10 = summary["cv10_folds"]

    m_cur = oof5[oof5["fold"].isin(MJA_FOLDS)].reset_index(drop=True)
    m_ref = ref_cv5[ref_cv5["fold"].isin(MJA_FOLDS)].reset_index(drop=True)
    cv4_df = oof5[oof5["fold"].isin(CV4_FOLDS)].reset_index(drop=True)

    rp = m_cur["pred_purchase"].to_numpy(float) / m_cur["true_purchase"].to_numpy(float) - 1.0
    rr = m_cur["pred_redeem"].to_numpy(float) / m_cur["true_redeem"].to_numpy(float) - 1.0
    refp = m_ref["pred_purchase"].to_numpy(float) / m_ref["true_purchase"].to_numpy(float) - 1.0
    refr = m_ref["pred_redeem"].to_numpy(float) / m_ref["true_redeem"].to_numpy(float) - 1.0

    lp = np.log(m_cur["pred_purchase"].to_numpy(float) / m_cur["true_purchase"].to_numpy(float))
    lr = np.log(m_cur["pred_redeem"].to_numpy(float) / m_cur["true_redeem"].to_numpy(float))
    lrefp = np.log(m_ref["pred_purchase"].to_numpy(float) / m_ref["true_purchase"].to_numpy(float))
    lrefr = np.log(m_ref["pred_redeem"].to_numpy(float) / m_ref["true_redeem"].to_numpy(float))

    bl = m_cur.copy()
    bl["pred_purchase"] = 0.5 * m_cur["pred_purchase"].to_numpy(float) + 0.5 * m_ref["pred_purchase"].to_numpy(float)
    bl["pred_redeem"] = 0.5 * m_cur["pred_redeem"].to_numpy(float) + 0.5 * m_ref["pred_redeem"].to_numpy(float)
    bl_mja = float(np.mean([evaluate_predictions(bl[bl["fold"] == f])["total_score_pow2"] for f in MJA_FOLDS]))

    dow = pd.DatetimeIndex(m_cur["report_date"]).day_of_week.to_numpy(int)
    cv4_slices = evaluate_by_slice(cv4_df)
    cv10_slices = summary["cv10_by_slice"]

    out = {
        **{f"MJA_{c}": float(np.mean([f5[f][f"total_score_{c}"] for f in MJA_FOLDS])) for c in CURVES},
        "MJA_P_pow2": float(np.mean([f5[f]["p_score_pow2"] for f in MJA_FOLDS])),
        "MJA_R_pow2": float(np.mean([f5[f]["r_score_pow2"] for f in MJA_FOLDS])),
        "MJA_blend50_with_r6a1_pow2": bl_mja,
        "CV4_pow2": float(np.mean([f5[f]["total_score_pow2"] for f in CV4_FOLDS])),
        "CV5_all_pow2": float(summary["cv5_mean"]["total_score_pow2"]),
        "C10_mature7_pow2": float(np.mean([f10[f]["total_score_pow2"] for f in C10_MATURE7])),
        "C10_mature5_pow2": float(np.mean([f10[f]["total_score_pow2"] for f in C10_MATURE5])),
        "C10_strict5_pow2": float(np.mean([f10[f]["total_score_pow2"] for f in C10_STRICT5])),
        "C10_all10_pow2": float(summary["cv10_mean"]["total_score_pow2"]),
        "SH10_pow2": float(cv10_slices["statutory_holiday"]["total_score_pow2"]),
        "SH4_pow2": float(cv4_slices["statutory_holiday"]["total_score_pow2"]),
        "WE4_pow2": float(cv4_slices["normal_weekend"]["total_score_pow2"]),
        "WD4_pow2": float(cv4_slices["normal_workday"]["total_score_pow2"]),
        "MK4_pow2": float(cv4_slices["makeup_workday"]["total_score_pow2"]),
        "corr_vs_r6a1_MJA_P": float(np.corrcoef(rp, refp)[0, 1]),
        "corr_vs_r6a1_MJA_R": float(np.corrcoef(rr, refr)[0, 1]),
        "log_corr_vs_r6a1_MJA_P": float(np.corrcoef(lp, lrefp)[0, 1]),
        "log_corr_vs_r6a1_MJA_R": float(np.corrcoef(lr, lrefr)[0, 1]),
        "bias_mean_MJA_P_pct": float(100.0 * np.mean(rp)),
        "bias_mean_MJA_R_pct": float(100.0 * np.mean(rr)),
        "bias_median_MJA_P_pct": float(100.0 * np.median(rp)),
        "bias_median_MJA_R_pct": float(100.0 * np.median(rr)),
        "bias_MJA_Mon_P_pct": float(100.0 * np.median(rp[dow == 0])),
        "bias_MJA_Fri_P_pct": float(100.0 * np.median(rp[dow == 4])),
        "bias_MJA_Sat_R_pct": float(100.0 * np.median(rr[dow == 5])),
        "zero_days_MJA_P": int(sum(f5[f]["zero_days_p"] for f in MJA_FOLDS)),
        "zero_days_MJA_R": int(sum(f5[f]["zero_days_r"] for f in MJA_FOLDS)),
        "fold_pow2": {f: float(f5[f]["total_score_pow2"]) for f in f5},
        "cv10_fold_pow2": {f: float(f10[f]["total_score_pow2"]) for f in f10},
    }
    return out


def run_leakage_and_sep_audits(fn, panel: pd.DataFrame, saved_test: pd.DataFrame) -> tuple[dict, dict, dict]:
    """Run strict truncated-cutoff replay, quarter-end flip, determinism, and Sep 2014 audits."""
    # 1. Truncated cutoff replay audits at 2014-05-31, 2014-07-31, 2014-08-31
    replay_cases = [
        ("2014-05-31", "2014-06-30"),
        ("2014-07-31", "2014-08-31"),
        ("2014-08-31", "2014-09-30"),
    ]
    replay_diffs = {}
    for cut_str, end_str in replay_cases:
        cut = pd.Timestamp(cut_str)
        end = pd.Timestamp(end_str)
        dates = pd.date_range(cut + pd.Timedelta(days=1), end)
        fut = pd.DataFrame({"report_date": dates, "is_quarter_end_month": False})
        full_pred = fn(panel, fut, cut)
        trunc_tr = panel.loc[panel["report_date"] <= cut].copy()
        trunc_pred = fn(trunc_tr, fut, cut)
        diff = float(np.max(np.abs(full_pred[PRED_COLS].to_numpy(float) - trunc_pred[PRED_COLS].to_numpy(float))))
        replay_diffs[f"replay_{cut_str}_max_fen"] = diff
        assert diff == 0.0, f"Truncated replay diff != 0 at {cut_str}: {diff}"

    # 2. Future is_quarter_end_month flip audit (2014-08-31 -> 2014-09)
    sep_cut = TEST_SPLIT.cutoff_date
    sep_dates = pd.date_range(sep_cut + pd.Timedelta(days=1), TEST_SPLIT.horizon_end)
    trunc_sep = panel.loc[panel["report_date"] <= sep_cut].copy()
    fut_false = pd.DataFrame({"report_date": sep_dates, "is_quarter_end_month": False})
    fut_true = pd.DataFrame({"report_date": sep_dates, "is_quarter_end_month": True})
    p_false = fn(trunc_sep, fut_false, sep_cut)
    p_true = fn(trunc_sep, fut_true, sep_cut)
    qflip_diff = float(np.max(np.abs(p_false[PRED_COLS].to_numpy(float) - p_true[PRED_COLS].to_numpy(float))))
    assert qflip_diff == 0.0, f"Quarter-end flip diff != 0: {qflip_diff}"

    # 3. Deterministic reproducibility check against saved test_201409.csv AND repeated call
    p_repeat = fn(trunc_sep, fut_false, sep_cut)
    det_diff = float(np.max(np.abs(p_false[PRED_COLS].to_numpy(float) - p_repeat[PRED_COLS].to_numpy(float))))
    saved_diff = float(np.max(np.abs(p_false[PRED_COLS].to_numpy(float) - saved_test[PRED_COLS].to_numpy(float))))
    assert det_diff == 0.0, f"Determinism check failed: {det_diff}"
    assert saved_diff == 0.0, f"Saved test_201409 replay diff != 0: {saved_diff}"

    # 4. cat4 break gate check across all 16 origins
    cat4_gates = {}
    for fold in (*CV5_FOLDS, *CV10_FOLDS, TEST_SPLIT):
        tr = panel.loc[panel["report_date"] <= fold.cutoff_date]
        fired, _, _ = _detect_cat4_step(tr)
        cat4_gates[fold.name] = int(fired)
    assert all(cat4_gates[f.name] == 0 for f in (*CV5_FOLDS, *CV10_FOLDS)), f"Unexpected historical cat4 gate: {cat4_gates}"
    assert cat4_gates[TEST_SPLIT.name] == 1, "cat4 gate did not fire on test_201409"

    # 5. September 2014 sanity & cat4 ON vs OFF audit
    p_off = fn(trunc_sep, fut_false, sep_cut, cat4_gate=False)
    delta_10k = (p_false[PRED_COLS].to_numpy(float) - p_off[PRED_COLS].to_numpy(float)) / 1e6
    assert float(np.max(np.abs(delta_10k[:, 0]))) == 0.0, "cat4 gate must not alter Purchase!"
    s_cal = build_calendar_df(sep_dates.min(), sep_dates.max()).loc[sep_dates].reset_index(drop=True)
    p_10k = p_false["pred_purchase"].to_numpy(float) / 1e6
    r_10k = p_false["pred_redeem"].to_numpy(float) / 1e6
    ntue = (s_cal["dow"].to_numpy(int) == 1) & s_cal["eval_slice"].eq("normal_workday").to_numpy(bool)
    wknd = s_cal["eval_slice"].eq("normal_weekend").to_numpy(bool)
    work = s_cal["eval_slice"].eq("normal_workday").to_numpy(bool)

    sep_audit = {
        "sep_mean_P_10k": float(np.mean(p_10k)),
        "sep_mean_R_10k": float(np.mean(r_10k)),
        "sep_mean_P_off_10k": float(np.mean(p_off["pred_purchase"].to_numpy(float) / 1e6)),
        "sep_mean_R_off_10k": float(np.mean(p_off["pred_redeem"].to_numpy(float) / 1e6)),
        "cat4_break_delta_R_mean_10k": float(np.mean(delta_10k[:, 1])),
        "cat4_break_delta_R_min_10k": float(np.min(delta_10k[:, 1])),
        "cat4_break_delta_R_max_10k": float(np.max(delta_10k[:, 1])),
        "cat4_break_delta_P_max_abs_10k": float(np.max(np.abs(delta_10k[:, 0]))),
        "normal_weekend_to_workday_P": float(np.mean(p_10k[wknd]) / np.mean(p_10k[work])),
        "normal_weekend_to_workday_R": float(np.mean(r_10k[wknd]) / np.mean(r_10k[work])),
        "sep04_P_gt_sep05_P": bool(p_10k[3] > p_10k[4]),
        "sep29_P_gt_sep30_P": bool(p_10k[28] > p_10k[29]),
        "sep09_P_ratio_normal_tue": float(p_10k[8] / np.mean(p_10k[ntue])),
        "sep09_R_ratio_normal_tue": float(r_10k[8] / np.mean(r_10k[ntue])),
        "key_days_10k": {
            str(d): {
                "slice": str(s_cal.loc[d - 1, "eval_slice"]),
                "P": round(float(p_10k[d - 1]), 2),
                "R": round(float(r_10k[d - 1]), 2),
            }
            for d in KEY_DAYS
        },
    }
    assert sep_audit["sep04_P_gt_sep05_P"], "Mid-Autumn pre2 must exceed pre1 on Purchase"
    assert sep_audit["sep29_P_gt_sep30_P"], "National Day pre2 must exceed pre1 on Purchase"
    assert sep_audit["sep09_P_ratio_normal_tue"] >= 0.99, "09-09 Purchase must not be slashed below normal Tuesday"

    leakage_audit = {
        **replay_diffs,
        "future_quarter_end_flip_max_fen": qflip_diff,
        "determinism_repeat_max_fen": det_diff,
        "saved_test_replay_max_fen": saved_diff,
        "passed": True,
    }
    return leakage_audit, cat4_gates, sep_audit


@threadpool_limits.wrap(limits=1)
def main():
    ast_audit = audit_zero_clone_imports(ROOT / "src" / "models" / "r8_gam_ml_standalone.py")
    print(f"[AUDIT] Zero-clone AST check PASSED: {ast_audit['checked_file']}", flush=True)

    panel = load_daily_panel()
    ref_cv5 = pd.read_csv(EXPERIMENTS / "r6_a1_decoupled_eb_cn" / "oof_cv5.csv", parse_dates=["cutoff_date", "report_date"])

    specs = [
        (
            "r8_d1_standalone_tv_pspline_gam_cn",
            "r8_standalone_tv_pspline_gam",
            r8_d1_standalone_tv_pspline_gam_cn,
            {
                "workstream": "R8_W31D",
                "paradigm": "Paradigm 4: Standalone Time-Varying-DOW Penalized Cyclic P-Spline GAM",
                "zero_periodic_import": True,
                "loss": "Direct L-BFGS-B proximal smooth C1 competition reward",
            },
        ),
        (
            "r8_d2_standalone_direct_gbdt_mlp_cn",
            "r8_standalone_direct_gbdt_mlp",
            r8_d2_standalone_direct_gbdt_mlp_cn,
            {
                "workstream": "R8_W31D",
                "paradigm": "Paradigm 4: Standalone Multi-Horizon Direct-Metric LightGBM + CatBoost + SiLU Residual MLP",
                "zero_periodic_import": True,
                "learners": {"lightgbm_extra_trees": 0.35, "catboost_symmetric_tree": 0.20, "silu_residual_mlp": 0.45},
                "loss": "Direct smooth C1 competition objective across all 3 learners (5 seeds each)",
            },
        ),
    ]

    report_models = {}
    oofs_cv5 = {}
    for model_id, family, fn, extra_meta in specs:
        print(f"\n=== Evaluating & saving {model_id} ===", flush=True)
        summary = evaluate_and_save_model(model_id, family, fn, panel=panel, run_cv10=True, extra_meta=extra_meta)
        schema_audit = check_oof_schema_match(model_id)

        m_dir = EXPERIMENTS / model_id
        oof5 = pd.read_csv(m_dir / "oof_cv5.csv", parse_dates=["cutoff_date", "report_date"])
        oof10 = pd.read_csv(m_dir / "oof_cv10.csv", parse_dates=["cutoff_date", "report_date"])
        test_df = pd.read_csv(m_dir / "test_201409.csv", parse_dates=["report_date"])
        oofs_cv5[model_id] = oof5

        headlines = compute_headlines(oof5, oof10, summary, ref_cv5)
        leakage_audit, cat4_gates, sep_audit = run_leakage_and_sep_audits(fn, panel, test_df)

        # Enforce hard diversity (< 0.93 on BOTH P & R vs r6_a1) and clean bias (<4.0% / <2.5%) gates!
        assert headlines["corr_vs_r6a1_MJA_P"] < 0.93, f"{model_id} corrP >= 0.93: {headlines['corr_vs_r6a1_MJA_P']}"
        assert headlines["corr_vs_r6a1_MJA_R"] < 0.93, f"{model_id} corrR >= 0.93: {headlines['corr_vs_r6a1_MJA_R']}"
        assert abs(headlines["bias_mean_MJA_P_pct"]) < 4.0, f"{model_id} |bP| >= 4.0%: {headlines['bias_mean_MJA_P_pct']}"
        assert abs(headlines["bias_mean_MJA_R_pct"]) < 2.5, f"{model_id} |bR| >= 2.5%: {headlines['bias_mean_MJA_R_pct']}"

        report_models[model_id] = {
            "family": family,
            "headlines": headlines,
            "schema_audit": schema_audit,
            "leakage_and_replay_audit": leakage_audit,
            "cat4_break_gates_by_fold": cat4_gates,
            "september_2014_audit": sep_audit,
            "cv5_by_slice": summary["cv5_by_slice"],
            "cv10_by_slice": summary["cv10_by_slice"],
        }
        print(
            f"  {model_id}: MJA={headlines['MJA_pow2']:.2f} (P={headlines['MJA_P_pow2']:.2f}, R={headlines['MJA_R_pow2']:.2f}, "
            f"b50_r6a1={headlines['MJA_blend50_with_r6a1_pow2']:.2f}) | CV4={headlines['CV4_pow2']:.2f} "
            f"C10m7={headlines['C10_mature7_pow2']:.2f} C10a={headlines['C10_all10_pow2']:.2f} SH10={headlines['SH10_pow2']:.2f} | "
            f"corr_r6a1={headlines['corr_vs_r6a1_MJA_P']:.4f}/{headlines['corr_vs_r6a1_MJA_R']:.4f} | "
            f"bias={headlines['bias_mean_MJA_P_pct']:+.2f}/{headlines['bias_mean_MJA_R_pct']:+.2f}%",
            flush=True,
        )
        print(
            f"  Sep2014: mean P={sep_audit['sep_mean_P_10k']:.2f} R={sep_audit['sep_mean_R_10k']:.2f} (10k CNY) | "
            f"09-09 P/normTue={sep_audit['sep09_P_ratio_normal_tue']:.3f} | "
            f"cat4_delta_R={sep_audit['cat4_break_delta_R_mean_10k']:.2f} | replay/flip/det max diff = 0.00 fen",
            flush=True,
        )

    # Cross-model diversity between r8_d1 and r8_d2 on MJA
    d1_m = oofs_cv5["r8_d1_standalone_tv_pspline_gam_cn"]
    d2_m = oofs_cv5["r8_d2_standalone_direct_gbdt_mlp_cn"]
    d1_mja = d1_m[d1_m["fold"].isin(MJA_FOLDS)].reset_index(drop=True)
    d2_mja = d2_m[d2_m["fold"].isin(MJA_FOLDS)].reset_index(drop=True)
    d1_rp = d1_mja["pred_purchase"].to_numpy(float) / d1_mja["true_purchase"].to_numpy(float) - 1.0
    d1_rr = d1_mja["pred_redeem"].to_numpy(float) / d1_mja["true_redeem"].to_numpy(float) - 1.0
    d2_rp = d2_mja["pred_purchase"].to_numpy(float) / d2_mja["true_purchase"].to_numpy(float) - 1.0
    d2_rr = d2_mja["pred_redeem"].to_numpy(float) / d2_mja["true_redeem"].to_numpy(float) - 1.0

    # 3-way check: equal blend of r6_a1 + r8_d1 + r8_d2
    r6_mja = ref_cv5[ref_cv5["fold"].isin(MJA_FOLDS)].reset_index(drop=True)
    tri = d1_mja.copy()
    tri["pred_purchase"] = (
        0.50 * r6_mja["pred_purchase"].to_numpy(float)
        + 0.30 * d1_mja["pred_purchase"].to_numpy(float)
        + 0.20 * d2_mja["pred_purchase"].to_numpy(float)
    )
    tri["pred_redeem"] = (
        0.50 * r6_mja["pred_redeem"].to_numpy(float)
        + 0.30 * d1_mja["pred_redeem"].to_numpy(float)
        + 0.20 * d2_mja["pred_redeem"].to_numpy(float)
    )
    tri_mja = float(np.mean([evaluate_predictions(tri[tri["fold"] == f])["total_score_pow2"] for f in MJA_FOLDS]))

    report = {
        "workstream": "R8_W31D_standalone_gam_ml",
        "zero_clone_import_audit": ast_audit,
        "cross_model_diversity": {
            "corr_d1_vs_d2_MJA_P": float(np.corrcoef(d1_rp, d2_rp)[0, 1]),
            "corr_d1_vs_d2_MJA_R": float(np.corrcoef(d1_rr, d2_rr)[0, 1]),
            "blend_50r6a1_30d1_20d2_MJA_pow2": tri_mja,
        },
        "models": report_models,
    }
    report_dir = EXPERIMENTS / "r8_w31d_report"
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"\n[DONE] Saved {report_dir / 'summary.json'}", flush=True)
    print(
        f"Cross corr d1 vs d2: P={report['cross_model_diversity']['corr_d1_vs_d2_MJA_P']:.4f}, "
        f"R={report['cross_model_diversity']['corr_d1_vs_d2_MJA_R']:.4f} | "
        f"50/30/20 blend (r6_a1 + r8_d1 + r8_d2) MJA = {tri_mja:.2f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
