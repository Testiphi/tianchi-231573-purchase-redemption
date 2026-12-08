"""Run Round 9 Workstream W33D — Surgical Upgrade of Paradigm 4 Standalone Direct-Metric TV-P-Spline GAM.

Evaluates and saves:
  - experiments/r9_d1_tv_pspline_gam_clean_cn/{oof_cv5.csv, oof_cv10.csv, test_201409.csv, summary.json}
  - experiments/r9_w33d_report/summary.json

Enforces ALL hard accuracy, Purchase-fix, Redeem-preservation, sparse-event,
anti-clone AST, diversity (< 0.935 vs r6_a1 on both P & R), zero-leakage replay,
quarter-end-flip, determinism, and September 2014 sanity gates.
Does NOT touch experiments/leaderboard.csv, outputs/*, or any frozen files.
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
)
from src.data import ROOT, load_daily_panel
from src.metrics import evaluate_by_slice, evaluate_predictions
from src.models.r9_gam_clean import (
    _detect_cat4_step,
    r9_d1_tv_pspline_gam_clean_cn,
)

EXPERIMENTS = ROOT / "experiments"
PRED_COLS = ["pred_purchase", "pred_redeem"]
CURVES = ("lin", "pow15", "pow2", "exp", "cos")
MJA_FOLDS = ["m201405", "m201407", "m201408"]
CV4_FOLDS = ["m201404", "m201405", "m201407", "m201408"]
C10_MATURE7 = ["r20140331", "r20140415", "r20140430", "r20140515", "r20140630", "r20140715", "r20140801"]
C10_MATURE5 = ["r20140430", "r20140515", "r20140630", "r20140715", "r20140801"]
C10_STRICT5 = ["r20140415", "r20140430", "r20140515", "r20140630", "r20140801"]
FORBIDDEN_IMPORTS = (
    "src.models",
    "r6_decoupled_periodic",
    "r7_decoupled_periodic_v2",
    "r8_periodic_clean",
    "r6_micro_ledger",
    "r7_gam_ml_v2",
    "r8_gam_ml_standalone",
)
KEY_DAYS = [1, 4, 5, 6, 7, 8, 9, 10, 13, 14, 20, 21, 28, 29, 30]


def audit_zero_clone_imports(module_path: Path) -> dict:
    """AST-audit module_path to guarantee ZERO imports of any other model module."""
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
                if node.level > 0 or any(bad in full for bad in FORBIDDEN_IMPORTS):
                    violations.append(full)
    passed = len(violations) == 0
    if not passed:
        raise RuntimeError(f"Zero-clone AST audit FAILED: {violations}")
    return {
        "checked_file": str(module_path),
        "imports_found": sorted(set(imports)),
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


def _opt_shape_score(df: pd.DataFrame, pred_col: str, true_col: str) -> tuple[float, float]:
    p = df[pred_col].to_numpy(float)
    t = df[true_col].to_numpy(float)
    s_grid = np.linspace(0.70, 1.30, 601)[:, None]
    e = np.abs(s_grid * p[None, :] - t[None, :]) / t[None, :]
    sc = 300.0 * np.mean(np.clip(1.0 - e / 0.3, 0.0, 1.0) ** 2, axis=1)
    idx = int(np.argmax(sc))
    return float(sc[idx]), float(s_grid[idx, 0])


def compute_headlines(oof5: pd.DataFrame, oof10: pd.DataFrame, summary: dict, ref_cv5: pd.DataFrame) -> dict:
    """Compute comprehensive 15-fold headlines, post-June shape/level diagnostics, slices, and correlations."""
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
    dom_mja = pd.DatetimeIndex(m_cur["report_date"]).day.to_numpy(int)
    d1_10_mja = evaluate_predictions(m_cur[dom_mja <= 10])
    d23_31_mja = evaluate_predictions(m_cur[dom_mja >= 23])

    m7 = oof5[oof5["fold"] == "m201407"]
    m8 = oof5[oof5["fold"] == "m201408"]
    m7_shpp, m7_sp = _opt_shape_score(m7, "pred_purchase", "true_purchase")
    m8_shpp, m8_sp = _opt_shape_score(m8, "pred_purchase", "true_purchase")
    m7_shpr, m7_sr = _opt_shape_score(m7, "pred_redeem", "true_redeem")
    m8_shpr, m8_sr = _opt_shape_score(m8, "pred_redeem", "true_redeem")

    pj5 = [f5["m201407"], f5["m201408"], f10["r20140630"], f10["r20140715"], f10["r20140801"]]
    p5f = float(np.mean([d["p_score_pow2"] for d in pj5]))
    r5f = float(np.mean([d["r_score_pow2"] for d in pj5]))

    cv4_slices = evaluate_by_slice(cv4_df)
    cv10_slices = summary["cv10_by_slice"]
    ja_r_bias = 0.5 * (f5["m201407"]["r_bias"] + f5["m201408"]["r_bias"])
    ja_p_bias = 0.5 * (f5["m201407"]["p_bias"] + f5["m201408"]["p_bias"])

    return {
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
        "SH10_P_pow2": float(cv10_slices["statutory_holiday"]["p_score_pow2"]),
        "SH10_R_pow2": float(cv10_slices["statutory_holiday"]["r_score_pow2"]),
        "SH4_pow2": float(cv4_slices["statutory_holiday"]["total_score_pow2"]),
        "WE4_pow2": float(cv4_slices["normal_weekend"]["total_score_pow2"]),
        "WD4_pow2": float(cv4_slices["normal_workday"]["total_score_pow2"]),
        "MK4_pow2": float(cv4_slices["makeup_workday"]["total_score_pow2"]),
        "MK4_P_pow2": float(cv4_slices["makeup_workday"]["p_score_pow2"]),
        "MK4_R_pow2": float(cv4_slices["makeup_workday"]["r_score_pow2"]),
        "5fP_pow2": p5f,
        "5fR_pow2": r5f,
        "m7P_pow2": float(f5["m201407"]["p_score_pow2"]),
        "m8P_pow2": float(f5["m201408"]["p_score_pow2"]),
        "m7R_pow2": float(f5["m201407"]["r_score_pow2"]),
        "m8R_pow2": float(f5["m201408"]["r_score_pow2"]),
        "JA_P_pow2": float(0.5 * (f5["m201407"]["p_score_pow2"] + f5["m201408"]["p_score_pow2"])),
        "JA_R_pow2": float(0.5 * (f5["m201407"]["r_score_pow2"] + f5["m201408"]["r_score_pow2"])),
        "JA_shpP_pow2": float(0.5 * (m7_shpp + m8_shpp)),
        "JA_shpR_pow2": float(0.5 * (m7_shpr + m8_shpr)),
        "m7_opt_scale_P": m7_sp,
        "m8_opt_scale_P": m8_sp,
        "m7_opt_scale_R": m7_sr,
        "m8_opt_scale_R": m8_sr,
        "D1_10P_MJA_pow2": float(d1_10_mja["p_score_pow2"]),
        "D23_31R_MJA_pow2": float(d23_31_mja["r_score_pow2"]),
        "bP78_pct": float(100.0 * ja_p_bias),
        "bR78_pct": float(100.0 * ja_r_bias),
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
        "fold_P_pow2": {f: float(f5[f]["p_score_pow2"]) for f in f5},
        "fold_R_pow2": {f: float(f5[f]["r_score_pow2"]) for f in f5},
        "cv10_fold_pow2": {f: float(f10[f]["total_score_pow2"]) for f in f10},
        "cv10_fold_P_pow2": {f: float(f10[f]["p_score_pow2"]) for f in f10},
        "cv10_fold_R_pow2": {f: float(f10[f]["r_score_pow2"]) for f in f10},
    }


def run_leakage_and_sep_audits(fn, panel: pd.DataFrame, saved_test: pd.DataFrame) -> tuple[dict, dict, dict]:
    """Run strict truncated-cutoff replay, quarter-end flip, determinism, and Sep 2014 audits."""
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

    # Future is_quarter_end_month flip audit (2014-08-31 -> 2014-09)
    sep_cut = TEST_SPLIT.cutoff_date
    sep_dates = pd.date_range(sep_cut + pd.Timedelta(days=1), TEST_SPLIT.horizon_end)
    trunc_sep = panel.loc[panel["report_date"] <= sep_cut].copy()
    fut_false = pd.DataFrame({"report_date": sep_dates, "is_quarter_end_month": False})
    fut_true = pd.DataFrame({"report_date": sep_dates, "is_quarter_end_month": True})
    p_false = fn(trunc_sep, fut_false, sep_cut)
    p_true = fn(trunc_sep, fut_true, sep_cut)
    qflip_diff = float(np.max(np.abs(p_false[PRED_COLS].to_numpy(float) - p_true[PRED_COLS].to_numpy(float))))
    assert qflip_diff == 0.0, f"Quarter-end flip diff != 0: {qflip_diff}"

    # Determinism & saved test_201409.csv replay check
    p_repeat = fn(trunc_sep, fut_false, sep_cut)
    det_diff = float(np.max(np.abs(p_false[PRED_COLS].to_numpy(float) - p_repeat[PRED_COLS].to_numpy(float))))
    saved_diff = float(np.max(np.abs(p_false[PRED_COLS].to_numpy(float) - saved_test[PRED_COLS].to_numpy(float))))
    assert det_diff == 0.0, f"Determinism check failed: {det_diff}"
    assert saved_diff == 0.0, f"Saved test_201409 replay diff != 0: {saved_diff}"

    # cat4 break gate check across all 16 origins
    cat4_gates = {}
    for fold in (*CV5_FOLDS, *CV10_FOLDS, TEST_SPLIT):
        tr = panel.loc[panel["report_date"] <= fold.cutoff_date]
        fired, _, _ = _detect_cat4_step(tr)
        cat4_gates[fold.name] = int(fired)
    assert all(cat4_gates[f.name] == 0 for f in (*CV5_FOLDS, *CV10_FOLDS)), f"Unexpected historical cat4 gate: {cat4_gates}"
    assert cat4_gates[TEST_SPLIT.name] == 1, "cat4 gate did not fire on test_201409"

    # September 2014 sanity & cat4 ON vs OFF audit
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
        "sep01_P_10k": float(p_10k[0]),
        "sep01_R_10k": float(r_10k[0]),
        "sep09_P_10k": float(p_10k[8]),
        "sep09_R_10k": float(r_10k[8]),
        "sep28_P_10k": float(p_10k[27]),
        "sep28_R_10k": float(r_10k[27]),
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
    assert sep_audit["sep09_P_ratio_normal_tue"] >= 0.99, f"09-09 P/normTue < 0.99: {sep_audit['sep09_P_ratio_normal_tue']}"
    assert sep_audit["sep01_P_10k"] <= 425.0, f"Sep 01 P > 425: {sep_audit['sep01_P_10k']}"

    leakage_audit = {
        **replay_diffs,
        "future_quarter_end_flip_max_fen": qflip_diff,
        "determinism_repeat_max_fen": det_diff,
        "saved_test_replay_max_fen": saved_diff,
        "passed": True,
    }
    return leakage_audit, cat4_gates, sep_audit


def verify_hard_gates(headlines: dict, sep_audit: dict, ast_audit: dict, leakage_audit: dict) -> dict:
    """Assert every Round 9 W33D hard gate strictly."""
    gates = {
        "MJA_pow2 >= 136.0": (headlines["MJA_pow2"], ">= 136.0", headlines["MJA_pow2"] >= 136.0),
        "CV4_pow2 >= 136.5": (headlines["CV4_pow2"], ">= 136.5", headlines["CV4_pow2"] >= 136.5),
        "C10_mature7_pow2 >= 136.5": (headlines["C10_mature7_pow2"], ">= 136.5", headlines["C10_mature7_pow2"] >= 136.5),
        "C10_all10_pow2 >= 121.5": (headlines["C10_all10_pow2"], ">= 121.5", headlines["C10_all10_pow2"] >= 121.5),
        "SH10_pow2 >= 135.0": (headlines["SH10_pow2"], ">= 135.0", headlines["SH10_pow2"] >= 135.0),
        "SH10_P_pow2 >= 112.0": (headlines["SH10_P_pow2"], ">= 112.0", headlines["SH10_P_pow2"] >= 112.0),
        "5fR_pow2 >= 131.5": (headlines["5fR_pow2"], ">= 131.5", headlines["5fR_pow2"] >= 131.5),
        "JA_shpR_pow2 >= 139.0": (headlines["JA_shpR_pow2"], ">= 139.0", headlines["JA_shpR_pow2"] >= 139.0),
        "D23_31R_MJA_pow2 >= 134.5": (headlines["D23_31R_MJA_pow2"], ">= 134.5", headlines["D23_31R_MJA_pow2"] >= 134.5),
        "MK4_pow2 >= 120.0": (headlines["MK4_pow2"], ">= 120.0", headlines["MK4_pow2"] >= 120.0),
        "D1_10P_MJA_pow2 >= 133.0": (headlines["D1_10P_MJA_pow2"], ">= 133.0", headlines["D1_10P_MJA_pow2"] >= 133.0),
        "m7P_pow2 >= 116.5": (headlines["m7P_pow2"], ">= 116.5", headlines["m7P_pow2"] >= 116.5),
        "5fP_pow2 >= 128.5": (headlines["5fP_pow2"], ">= 128.5", headlines["5fP_pow2"] >= 128.5),
        "JA_shpP_pow2 >= 131.5": (headlines["JA_shpP_pow2"], ">= 131.5", headlines["JA_shpP_pow2"] >= 131.5),
        "corr_vs_r6a1_MJA_P < 0.935": (headlines["corr_vs_r6a1_MJA_P"], "< 0.935", headlines["corr_vs_r6a1_MJA_P"] < 0.935),
        "corr_vs_r6a1_MJA_R < 0.935": (headlines["corr_vs_r6a1_MJA_R"], "< 0.935", headlines["corr_vs_r6a1_MJA_R"] < 0.935),
        "abs_bias_MJA_P < 4.0%": (abs(headlines["bias_mean_MJA_P_pct"]), "< 4.0", abs(headlines["bias_mean_MJA_P_pct"]) < 4.0),
        "abs_bias_MJA_R < 2.5%": (abs(headlines["bias_mean_MJA_R_pct"]), "< 2.5", abs(headlines["bias_mean_MJA_R_pct"]) < 2.5),
        "sep01_P_10k <= 425.0": (sep_audit["sep01_P_10k"], "<= 425.0", sep_audit["sep01_P_10k"] <= 425.0),
        "zero_clone_ast_audit": (1.0 if ast_audit["passed"] else 0.0, "== True", bool(ast_audit["passed"])),
        "zero_leakage_replay_and_qflip": (1.0 if leakage_audit["passed"] else 0.0, "== True", bool(leakage_audit["passed"])),
    }
    failed = [k for k, (_, _, ok) in gates.items() if not ok]
    if failed:
        raise AssertionError(f"Hard gates FAILED: {failed}")
    return {k: {"value": round(float(v), 4), "target": tgt, "passed": bool(ok)} for k, (v, tgt, ok) in gates.items()}


@threadpool_limits.wrap(limits=1)
def main():
    model_path = ROOT / "src" / "models" / "r9_gam_clean.py"
    ast_audit = audit_zero_clone_imports(model_path)
    print(f"[AUDIT] Zero-clone AST check PASSED: {ast_audit['checked_file']} (imports={ast_audit['imports_found']})", flush=True)

    panel = load_daily_panel()
    ref_cv5 = pd.read_csv(EXPERIMENTS / "r6_a1_decoupled_eb_cn" / "oof_cv5.csv", parse_dates=["cutoff_date", "report_date"])

    model_id = "r9_d1_tv_pspline_gam_clean_cn"
    family = "r9_standalone_tv_pspline_gam_clean"
    extra_meta = {
        "workstream": "R9_W33D",
        "paradigm": "Paradigm 4: Standalone Direct-Metric TV-P-Spline GAM (Surgical Clean Upgrade)",
        "zero_model_import_ast_verified": True,
        "loss": "Direct L-BFGS-B proximal smooth C1 competition reward with Bayesian ridge sparse-event priors",
        "surgical_upgrades": [
            "Preserved r8_d1 post-June Redeem breakthrough core (10-knot DOM, 4-knot wk*DOM, TV-DOW, 28d/140d level, destress, cat4)",
            "Purchase smooth 6-knot cyclic B-spline DOM + DOM=1 workday DOW attenuation",
            "Purchase phase-aligned 30d/70d multi-window + one-sided negative spread & extreme 14d net-outflow stabilization",
            "Sparse-event Bayesian calibration: isolated 1-day holiday (2014-01-01), non-post makeup -> (work+off)/2, shared post1 with tftocard 1.08x prior, strengthened Redeem pre1_short ridge",
        ],
    }

    print(f"\n=== Evaluating & saving {model_id} ===", flush=True)
    summary = evaluate_and_save_model(model_id, family, r9_d1_tv_pspline_gam_clean_cn, panel=panel, run_cv10=True, extra_meta=extra_meta)
    schema_audit = check_oof_schema_match(model_id)

    m_dir = EXPERIMENTS / model_id
    oof5 = pd.read_csv(m_dir / "oof_cv5.csv", parse_dates=["cutoff_date", "report_date"])
    oof10 = pd.read_csv(m_dir / "oof_cv10.csv", parse_dates=["cutoff_date", "report_date"])
    test_df = pd.read_csv(m_dir / "test_201409.csv", parse_dates=["report_date"])

    headlines = compute_headlines(oof5, oof10, summary, ref_cv5)
    leakage_audit, cat4_gates, sep_audit = run_leakage_and_sep_audits(r9_d1_tv_pspline_gam_clean_cn, panel, test_df)
    gate_results = verify_hard_gates(headlines, sep_audit, ast_audit, leakage_audit)

    # Load frozen r8_d1 baseline for exact before-vs-after comparison in report
    r8_dir = EXPERIMENTS / "r8_d1_standalone_tv_pspline_gam_cn"
    r8_oof5 = pd.read_csv(r8_dir / "oof_cv5.csv", parse_dates=["cutoff_date", "report_date"])
    r8_oof10 = pd.read_csv(r8_dir / "oof_cv10.csv", parse_dates=["cutoff_date", "report_date"])
    r8_sum = json.loads((r8_dir / "summary.json").read_text(encoding="utf-8"))
    r8_test = pd.read_csv(r8_dir / "test_201409.csv", parse_dates=["report_date"])
    r8_headlines = compute_headlines(r8_oof5, r8_oof10, r8_sum, ref_cv5)

    compare_keys = [
        "MJA_pow2", "CV4_pow2", "C10_mature7_pow2", "C10_all10_pow2",
        "SH10_pow2", "SH10_P_pow2", "SH10_R_pow2", "MK4_pow2",
        "5fP_pow2", "m7P_pow2", "m8P_pow2", "JA_shpP_pow2", "D1_10P_MJA_pow2",
        "5fR_pow2", "m7R_pow2", "m8R_pow2", "JA_shpR_pow2", "D23_31R_MJA_pow2",
        "MJA_blend50_with_r6a1_pow2", "corr_vs_r6a1_MJA_P", "corr_vs_r6a1_MJA_R",
        "bias_mean_MJA_P_pct", "bias_mean_MJA_R_pct", "bP78_pct", "bR78_pct",
    ]
    before_vs_after = {
        k: {
            "r8_d1": round(float(r8_headlines[k]), 4),
            "r9_d1": round(float(headlines[k]), 4),
            "delta": round(float(headlines[k] - r8_headlines[k]), 4),
        }
        for k in compare_keys
    }
    before_vs_after["sep_mean_P_10k"] = {
        "r8_d1": round(float(r8_test["pred_purchase"].mean() / 1e6), 2),
        "r9_d1": round(float(sep_audit["sep_mean_P_10k"]), 2),
        "delta": round(float(sep_audit["sep_mean_P_10k"] - r8_test["pred_purchase"].mean() / 1e6), 2),
    }
    before_vs_after["sep_mean_R_10k"] = {
        "r8_d1": round(float(r8_test["pred_redeem"].mean() / 1e6), 2),
        "r9_d1": round(float(sep_audit["sep_mean_R_10k"]), 2),
        "delta": round(float(sep_audit["sep_mean_R_10k"] - r8_test["pred_redeem"].mean() / 1e6), 2),
    }
    before_vs_after["sep01_P_10k"] = {
        "r8_d1": round(float(r8_test["pred_purchase"].iloc[0] / 1e6), 2),
        "r9_d1": round(float(sep_audit["sep01_P_10k"]), 2),
        "delta": round(float(sep_audit["sep01_P_10k"] - r8_test["pred_purchase"].iloc[0] / 1e6), 2),
    }
    before_vs_after["sep09_R_10k"] = {
        "r8_d1": round(float(r8_test["pred_redeem"].iloc[8] / 1e6), 2),
        "r9_d1": round(float(sep_audit["sep09_R_10k"]), 2),
        "delta": round(float(sep_audit["sep09_R_10k"] - r8_test["pred_redeem"].iloc[8] / 1e6), 2),
    }
    before_vs_after["sep28_R_10k"] = {
        "r8_d1": round(float(r8_test["pred_redeem"].iloc[27] / 1e6), 2),
        "r9_d1": round(float(sep_audit["sep28_R_10k"]), 2),
        "delta": round(float(sep_audit["sep28_R_10k"] - r8_test["pred_redeem"].iloc[27] / 1e6), 2),
    }

    report = {
        "workstream": "R9_W33D_tv_pspline_gam_clean",
        "model_id": model_id,
        "zero_clone_import_audit": ast_audit,
        "hard_gates": gate_results,
        "all_hard_gates_passed": True,
        "before_vs_after_r8_d1": before_vs_after,
        "models": {
            model_id: {
                "family": family,
                "headlines": headlines,
                "schema_audit": schema_audit,
                "leakage_and_replay_audit": leakage_audit,
                "cat4_break_gates_by_fold": cat4_gates,
                "september_2014_audit": sep_audit,
                "cv5_by_slice": summary["cv5_by_slice"],
                "cv10_by_slice": summary["cv10_by_slice"],
            }
        },
    }
    report_dir = EXPERIMENTS / "r9_w33d_report"
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    print(f"\n[PASS] ALL {len(gate_results)}/{len(gate_results)} HARD GATES PASSED for {model_id}!", flush=True)
    print(
        f"  HEAD: MJA={headlines['MJA_pow2']:.2f} (r8={r8_headlines['MJA_pow2']:.2f}) | "
        f"CV4={headlines['CV4_pow2']:.2f} ({r8_headlines['CV4_pow2']:.2f}) | "
        f"C10m7={headlines['C10_mature7_pow2']:.2f} ({r8_headlines['C10_mature7_pow2']:.2f}) | "
        f"C10a={headlines['C10_all10_pow2']:.2f} ({r8_headlines['C10_all10_pow2']:.2f}) | "
        f"SH10={headlines['SH10_pow2']:.2f} (P={headlines['SH10_P_pow2']:.2f}, R={headlines['SH10_R_pow2']:.2f}) | "
        f"MK4={headlines['MK4_pow2']:.2f} ({r8_headlines['MK4_pow2']:.2f})",
        flush=True,
    )
    print(
        f"  PURC: 5fP={headlines['5fP_pow2']:.2f} ({r8_headlines['5fP_pow2']:.2f}) | "
        f"m7P={headlines['m7P_pow2']:.2f} ({r8_headlines['m7P_pow2']:.2f}) | "
        f"m8P={headlines['m8P_pow2']:.2f} ({r8_headlines['m8P_pow2']:.2f}) | "
        f"JA_shpP={headlines['JA_shpP_pow2']:.2f} ({r8_headlines['JA_shpP_pow2']:.2f}) | "
        f"D1-10P={headlines['D1_10P_MJA_pow2']:.2f} ({r8_headlines['D1_10P_MJA_pow2']:.2f}) | "
        f"bMJA_P={headlines['bias_mean_MJA_P_pct']:+.2f}%",
        flush=True,
    )
    print(
        f"  REDE: 5fR={headlines['5fR_pow2']:.2f} ({r8_headlines['5fR_pow2']:.2f}) | "
        f"m7R={headlines['m7R_pow2']:.2f} ({r8_headlines['m7R_pow2']:.2f}) | "
        f"m8R={headlines['m8R_pow2']:.2f} ({r8_headlines['m8R_pow2']:.2f}) | "
        f"JA_shpR={headlines['JA_shpR_pow2']:.2f} ({r8_headlines['JA_shpR_pow2']:.2f}) | "
        f"D23-31R={headlines['D23_31R_MJA_pow2']:.2f} ({r8_headlines['D23_31R_MJA_pow2']:.2f}) | "
        f"bMJA_R={headlines['bias_mean_MJA_R_pct']:+.2f}% | bR78={headlines['bR78_pct']:+.2f}%",
        flush=True,
    )
    print(
        f"  DIV/BLEND: corr_r6a1={headlines['corr_vs_r6a1_MJA_P']:.4f}/{headlines['corr_vs_r6a1_MJA_R']:.4f} | "
        f"bl50_r6a1={headlines['MJA_blend50_with_r6a1_pow2']:.2f} ({r8_headlines['MJA_blend50_with_r6a1_pow2']:.2f})",
        flush=True,
    )
    print(
        f"  SEP2014: mean P={sep_audit['sep_mean_P_10k']:.2f} R={sep_audit['sep_mean_R_10k']:.2f} | "
        f"01P={sep_audit['sep01_P_10k']:.2f} | 09R={sep_audit['sep09_R_10k']:.2f} ({sep_audit['sep09_R_ratio_normal_tue']:.3f}x Tue) | "
        f"09P/Tue={sep_audit['sep09_P_ratio_normal_tue']:.3f} | 28R={sep_audit['sep28_R_10k']:.2f} | "
        f"replay/qflip/det max diff = 0.00 fen",
        flush=True,
    )
    print(f"[DONE] Saved {report_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
