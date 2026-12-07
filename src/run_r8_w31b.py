"""Run Round 8 Workstream W31B (Paradigm 2 Standalone State-Space & SARIMAX/ETS) and audits.

Generates:
  - experiments/r8_c1_standalone_ucm_cn/{oof_cv5.csv, oof_cv10.csv, test_201409.csv, summary.json}
  - experiments/r8_c2_standalone_sarimax_ets_cn/{oof_cv5.csv, oof_cv10.csv, test_201409.csv, summary.json}
  - experiments/r8_w31b_report/summary.json

Does NOT edit experiments/leaderboard.csv or any frozen Round 1-7 files.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.calendar_cn import build_calendar_df
from src.cv import CV5_FOLDS, CV10_FOLDS, PREDICTIONS, TEST_SPLIT
from src.data import ROOT, TARGETS, load_daily_panel
from src.metrics import evaluate_by_slice, evaluate_predictions
from src.models.r8_statespace_standalone import (
    Category4LedgerGate,
    r8_c1_standalone_ucm_cn,
    r8_c2_standalone_sarimax_ets_cn,
)

EXPERIMENTS = ROOT / "experiments"
TRUTH = ["true_purchase", "true_redeem"]
CURVES = ("lin", "pow15", "pow2", "exp", "cos")
MJA_FOLDS = ["m201405", "m201407", "m201408"]
C10M_FOLDS = ["r20140331", "r20140415", "r20140430", "r20140515", "r20140630", "r20140715", "r20140801"]
KEY_SEP_DAYS = [1, 4, 5, 6, 7, 8, 9, 10, 13, 14, 16, 20, 21, 23, 28, 29, 30]
DAY = pd.Timedelta(days=1)

MODELS = [
    (r8_c1_standalone_ucm_cn, "r8_standalone_ucm", "Paradigm 2A: Native statsmodels UCM Kalman Filter"),
    (r8_c2_standalone_sarimax_ets_cn, "r8_standalone_sarimax_ets", "Paradigm 2B: Native statsmodels SARIMAX + Mult-HW-ETS + STL-ETS"),
]

FORBIDDEN_IMPORT_FRAGMENTS = (
    "r6_", "r7_", "r8_periodic", "r5_", "r3_", "r2_",
    "family_", "wave", "ensemble_", "run_wave", "run_r6", "run_r7",
)


def audit_anti_clone_imports(module_path: Path) -> dict[str, Any]:
    """Parse AST of r8_statespace_standalone.py and assert zero cloned model imports."""
    tree = ast.parse(module_path.read_text(encoding="utf-8"))
    imports: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            for alias in node.names:
                imports.append(f"{mod}.{alias.name}" if mod else alias.name)
    violations = [imp for imp in imports if any(frag in imp for frag in FORBIDDEN_IMPORT_FRAGMENTS)]
    if violations:
        raise AssertionError(f"Anti-clone import violation in {module_path}: {violations}")
    return {
        "module": str(module_path.relative_to(ROOT)).replace("\\", "/"),
        "imports": sorted(set(imports)),
        "violations": violations,
        "anti_clone_pass": True,
    }


def build_summary_block(cv5: pd.DataFrame, cv10: pd.DataFrame) -> dict[str, Any]:
    """Compute canonical summary dictionary matching r6_a1 / r4 schema."""
    info: dict[str, Any] = {}
    for suite, frame in (("cv5", cv5), ("cv10", cv10)):
        folds = {k: evaluate_predictions(g) for k, g in frame.groupby("fold")}
        values = pd.DataFrame(folds).T
        info[f"{suite}_folds"] = folds
        info[f"{suite}_mean"] = {k: float(v) for k, v in values.mean().to_dict().items()}
        if suite == "cv5":
            weights = np.arange(2, 7, dtype=float) / 20.0
            info["cv5_recent_weighted"] = {
                col: float(weights @ values[col].to_numpy(dtype=float)) for col in values.columns
            }
        info[f"{suite}_pooled"] = evaluate_predictions(frame)
        info[f"{suite}_by_slice"] = evaluate_by_slice(frame)
    return info


def compute_benchmark_and_diversity(
    cv5: pd.DataFrame,
    cv10: pd.DataFrame,
    info: dict[str, Any],
    ref5: pd.DataFrame,
) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
    folds5 = pd.DataFrame(info["cv5_folds"]).T
    folds10 = pd.DataFrame(info["cv10_folds"]).T["total_score_pow2"]
    mja_df = cv5[cv5["fold"].isin(MJA_FOLDS)].reset_index(drop=True)
    ref_mja = ref5[ref5["fold"].isin(MJA_FOLDS)].reset_index(drop=True)
    cv4_df = cv5[cv5["fold"] != "m201406"]

    ratio = mja_df[PREDICTIONS].to_numpy(float) / mja_df[TRUTH].to_numpy(float) - 1.0
    ref_ratio = ref_mja[PREDICTIONS].to_numpy(float) / ref_mja[TRUTH].to_numpy(float) - 1.0
    dow = pd.DatetimeIndex(mja_df["report_date"]).day_of_week

    bench: dict[str, float] = {k: float(folds5.loc[MJA_FOLDS, f"total_score_{k}"].mean()) for k in CURVES}
    bench.update({f"m{m}": float(folds5.loc[f"m2014{m:02d}", "total_score_pow2"]) for m in range(4, 9)})
    bench.update({
        "MJA": float(folds5.loc[MJA_FOLDS, "total_score_pow2"].mean()),
        "CV4": float(folds5.drop("m201406")["total_score_pow2"].mean()),
        "C10m": float(folds10.loc[C10M_FOLDS].mean()),
        "C10a": float(folds10.mean()),
        "CV10_mature_w27a": float(folds10.loc["r20140430":"r20140801"].mean()),
        "SH10": float(info["cv10_by_slice"]["statutory_holiday"]["total_score_pow2"]),
        "r20140615": float(folds10.loc["r20140615"]),
        "bP_mean_pct": float(100.0 * ratio[:, 0].mean()),
        "bR_mean_pct": float(100.0 * ratio[:, 1].mean()),
    })

    slices: dict[str, float] = {
        k: float(evaluate_predictions(g)["total_score_pow2"]) for k, g in cv4_df.groupby("eval_slice")
    }
    slices.update({
        "Mon_P_med_pct": float(100.0 * np.median(ratio[dow == 0, 0])),
        "Fri_P_med_pct": float(100.0 * np.median(ratio[dow == 4, 0])),
        "Sat_R_med_pct": float(100.0 * np.median(ratio[dow == 5, 1])),
        "bias_P_med_pct": float(100.0 * np.median(ratio[:, 0])),
        "bias_R_med_pct": float(100.0 * np.median(ratio[:, 1])),
        "bias_P_mean_pct": float(100.0 * ratio[:, 0].mean()),
        "bias_R_mean_pct": float(100.0 * ratio[:, 1].mean()),
    })

    log_e = np.log(mja_df[PREDICTIONS].to_numpy(float) / mja_df[TRUTH].to_numpy(float))
    ref_log_e = np.log(ref_mja[PREDICTIONS].to_numpy(float) / ref_mja[TRUTH].to_numpy(float))
    ens50 = mja_df.copy()
    ens50["pred_purchase"] = 0.5 * (mja_df["pred_purchase"] + ref_mja["pred_purchase"])
    ens50["pred_redeem"] = 0.5 * (mja_df["pred_redeem"] + ref_mja["pred_redeem"])
    mja_ens50 = float(np.mean([evaluate_predictions(g)["total_score_pow2"] for _, g in ens50.groupby("fold")]))

    div = {
        "mja_resid_corr_P_vs_r6_a1": float(np.corrcoef(ratio[:, 0], ref_ratio[:, 0])[0, 1]),
        "mja_resid_corr_R_vs_r6_a1": float(np.corrcoef(ratio[:, 1], ref_ratio[:, 1])[0, 1]),
        "mja_log_resid_corr_P_vs_r6_a1": float(np.corrcoef(log_e[:, 0], ref_log_e[:, 0])[0, 1]),
        "mja_log_resid_corr_R_vs_r6_a1": float(np.corrcoef(log_e[:, 1], ref_log_e[:, 1])[0, 1]),
        "ensemble_50_50_with_r6_a1_MJA": mja_ens50,
    }
    return bench, slices, div


def evaluate_split(fn, panel: pd.DataFrame, split, gate: Category4LedgerGate) -> pd.DataFrame:
    dates = pd.date_range(split.cutoff_date + DAY, split.horizon_end)
    future = pd.DataFrame({"report_date": dates, "is_quarter_end_month": False})
    pred = fn(panel, future, split.cutoff_date, break_enabled=True, gate=gate)
    np.testing.assert_array_equal(pd.DatetimeIndex(pred["report_date"]), dates)
    if not np.isfinite(pred[PREDICTIONS].to_numpy(float)).all() or (pred[PREDICTIONS].to_numpy(float) <= 0.0).any():
        raise ValueError(f"Non-finite or non-positive forecast for {split.name}")
    if split.name == TEST_SPLIT.name:
        return pred

    cal = build_calendar_df(str(dates[0].date()), str(dates[-1].date()))
    info = cal[["eval_slice", "is_month_start", "is_month_end"]].reset_index(drop=True)
    info.insert(0, "horizon", np.arange(1, len(dates) + 1))
    info.insert(0, "report_date", dates)
    info.insert(0, "cutoff_date", split.cutoff_date)
    info.insert(0, "fold", split.name)
    info[PREDICTIONS] = pred[PREDICTIONS].to_numpy(float)
    held = panel.set_index("report_date")[list(TARGETS)]
    info[TRUTH] = held.loc[dates].to_numpy(float)
    info.attrs = pred.attrs.copy()
    return info


def run_leakage_and_sep_audits(
    fn,
    panel: pd.DataFrame,
    saved_by_fold: dict[str, pd.DataFrame],
    sep_pred: pd.DataFrame,
    gate: Category4LedgerGate,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run strict zero-leakage truncated replay audits (2014-05-31, 2014-07-31, 2014-08-31),
    future is_quarter_end_month flip audit (2014-08-31 -> 2014-09), gate on-vs-off audit,
    and September 2014 economic physics sanity checks.
    """
    checks: dict[str, Any] = {}
    replay_splits = [
        ("m201406", pd.Timestamp("2014-05-31"), pd.Timestamp("2014-06-30"), saved_by_fold["m201406"]),
        ("m201408", pd.Timestamp("2014-07-31"), pd.Timestamp("2014-08-31"), saved_by_fold["m201408"]),
        ("test_201409", pd.Timestamp("2014-08-31"), pd.Timestamp("2014-09-30"), sep_pred),
    ]
    # Use a fresh gate object during replay to ensure zero cross-cutoff state sharing
    fresh_gate = Category4LedgerGate()
    for name, cutoff, end, saved in replay_splits:
        trunc = panel[panel["report_date"] <= cutoff].copy()
        future = pd.DataFrame({"report_date": pd.date_range(cutoff + DAY, end), "is_quarter_end_month": False})
        replay = fn(trunc, future, cutoff, break_enabled=True, gate=fresh_gate)
        delta = np.abs(replay[PREDICTIONS].to_numpy(float) - saved[PREDICTIONS].to_numpy(float))
        max_fen = float(delta.max())
        checks[f"replay_{name}_{cutoff.date()}_max_fen"] = max_fen
        np.testing.assert_array_equal(delta, 0.0)

    # Future is_quarter_end_month flip audit on 2014-08-31 -> 2014-09
    cutoff_sep = pd.Timestamp("2014-08-31")
    trunc_sep = panel[panel["report_date"] <= cutoff_sep].copy()
    future_sep = pd.DataFrame({
        "report_date": pd.date_range("2014-09-01", "2014-09-30"),
        "is_quarter_end_month": False,
    })
    flipped = fn(trunc_sep, future_sep.assign(is_quarter_end_month=True), cutoff_sep, break_enabled=True, gate=gate)
    flip_delta = np.abs(flipped[PREDICTIONS].to_numpy(float) - sep_pred[PREDICTIONS].to_numpy(float))
    checks["future_quarter_flip_max_fen"] = float(flip_delta.max())
    np.testing.assert_array_equal(flip_delta, 0.0)

    # Causal category4 gate on-vs-off audit on 2014-08-31 -> 2014-09
    off_pred = fn(trunc_sep, future_sep, cutoff_sep, break_enabled=False, gate=gate)
    diff_fen = sep_pred[PREDICTIONS].to_numpy(float) - off_pred[PREDICTIONS].to_numpy(float)
    np.testing.assert_array_equal(diff_fen[:, 0], 0.0)
    checks["gate_purchase_max_diff_fen"] = float(np.abs(diff_fen[:, 0]).max())

    cal_sep = build_calendar_df("2014-09-01", "2014-09-30")
    retention = np.select(
        [cal_sep["is_statutory_holiday"].to_numpy(bool), cal_sep["is_workday"].to_numpy(bool)],
        [0.73, 1.00],
        default=0.90,
    )
    diff_wan = diff_fen / 1e6
    np.testing.assert_allclose(diff_wan[:, 1] / retention, diff_wan[0, 1], atol=1e-10, rtol=0.0)
    assert sep_pred.attrs["redeem_break_gate"] == 1
    checks["gate_on_minus_off_wan_yuan"] = {
        "mean": [float(v) for v in diff_wan.mean(axis=0)],
        "min": [float(v) for v in diff_wan.min(axis=0)],
        "max": [float(v) for v in diff_wan.max(axis=0)],
    }
    checks["gate_increment_in_8_18_wan"] = bool(diff_wan[:, 1].min() >= 8.0 and diff_wan[:, 1].max() <= 18.0)
    assert checks["gate_increment_in_8_18_wan"], f"Unexpected gate increment: {checks['gate_on_minus_off_wan_yuan']}"

    # September 2014 Yu'EBao economic physics sanity checks
    p_wan = sep_pred["pred_purchase"].to_numpy(float) / 1e6
    r_wan = sep_pred["pred_redeem"].to_numpy(float) / 1e6
    checks["sep_t2_above_t1_midautumn_P"] = bool(p_wan[3] > p_wan[4])  # 09-04 > 09-05
    checks["sep_t2_above_t1_national_P"] = bool(p_wan[28] > p_wan[29])  # 09-29 > 09-30
    assert checks["sep_t2_above_t1_midautumn_P"] and checks["sep_t2_above_t1_national_P"]

    # Verify 2014-09-09 (post Mid-Autumn Tue) is NOT slashed below normal September Tuesdays (09-16, 09-23)
    norm_tue_p = float(np.mean([p_wan[15], p_wan[22]]))
    norm_tue_r = float(np.mean([r_wan[15], r_wan[22]]))
    checks["sep_0909_P_vs_normal_tue_ratio"] = float(p_wan[8] / norm_tue_p)
    checks["sep_0909_R_vs_normal_tue_ratio"] = float(r_wan[8] / norm_tue_r)
    checks["sep_0909_not_slashed"] = bool(p_wan[8] >= 0.95 * norm_tue_p and r_wan[8] >= 0.95 * norm_tue_r)
    assert checks["sep_0909_not_slashed"], (
        f"09-09 slashed vs normal Tue: P={p_wan[8]:.2f} vs {norm_tue_p:.2f}, R={r_wan[8]:.2f} vs {norm_tue_r:.2f}"
    )

    paths = sep_pred.set_index("report_date")[PREDICTIONS] / 1e6
    wknd_m = cal_sep["eval_slice"].eq("normal_weekend").to_numpy()
    work_m = cal_sep["eval_slice"].eq("normal_workday").to_numpy()
    sep_info = {
        "mean_wan_yuan": [float(v) for v in paths.mean().tolist()],
        "normal_weekend_to_workday": [float(v) for v in (paths.iloc[wknd_m].mean() / paths.iloc[work_m].mean()).tolist()],
        "key_dates_wan_yuan": {
            d.date().isoformat(): [round(float(v), 2) for v in row.tolist()]
            for d, row in paths[paths.index.day.isin(KEY_SEP_DAYS)].iterrows()
        },
    }
    return checks, sep_info


@threadpool_limits.wrap(limits=1)
def main() -> None:
    anti_clone = audit_anti_clone_imports(ROOT / "src" / "models" / "r8_statespace_standalone.py")
    print("Anti-clone AST audit PASSED:", len(anti_clone["imports"]), "clean imports, 0 violations.")

    panel = load_daily_panel()
    r4_cv5 = pd.read_csv(EXPERIMENTS / "final_round4_ensemble" / "oof_cv5.csv", parse_dates=["cutoff_date", "report_date"])
    r4_cv10 = pd.read_csv(EXPERIMENTS / "final_round4_ensemble" / "oof_cv10.csv", parse_dates=["cutoff_date", "report_date"])
    ref_r6_cv5 = pd.read_csv(EXPERIMENTS / "r6_a1_decoupled_eb_cn" / "oof_cv5.csv", parse_dates=["cutoff_date", "report_date"])
    certs = pd.read_csv(EXPERIMENTS / "final_round4_ensemble" / "target_break_gate_audit.csv", parse_dates=["cutoff_date"])

    gate = Category4LedgerGate()
    report_models: dict[str, Any] = {}
    saved_cv5: dict[str, pd.DataFrame] = {}

    for fn, family, desc in MODELS:
        name = fn.__name__
        dest = EXPERIMENTS / name
        print(f"\n=== Running {name} ({desc}) ===", flush=True)

        frames_cv5, frames_cv10 = [], []
        origins: dict[str, Any] = {}
        saved_by_fold: dict[str, pd.DataFrame] = {}

        for split in [*CV5_FOLDS, *CV10_FOLDS, TEST_SPLIT]:
            frame = evaluate_split(fn, panel, split, gate)
            origins[split.name] = frame.attrs.copy()

            # Verify exact causal break gate agreement with frozen R4 audit table across all 16 splits
            cert = certs[certs["fold"] == split.name]
            assert len(cert) == 5 and cert["cutoff_date"].eq(split.cutoff_date).all()
            assert cert["redeem_break_gate"].eq(int(frame.attrs["redeem_break_gate"])).all(), (
                f"Gate mismatch on {split.name}: got {frame.attrs['redeem_break_gate']}"
            )
            assert int(frame.attrs["purchase_break_gate"]) == 0

            if split in CV5_FOLDS:
                frames_cv5.append(frame)
                saved_by_fold[split.name] = frame
            elif split in CV10_FOLDS:
                frames_cv10.append(frame)
            else:
                sep_pred = frame

        cv5 = pd.concat(frames_cv5, ignore_index=True)
        cv10 = pd.concat(frames_cv10, ignore_index=True)

        # Verify exact metadata schema alignment with canonical oof_cv5 / oof_cv10
        meta_cols = [c for c in cv5.columns if c not in PREDICTIONS]
        pd.testing.assert_frame_equal(cv5[meta_cols], r4_cv5[meta_cols], check_dtype=False)
        pd.testing.assert_frame_equal(cv10[meta_cols], r4_cv10[meta_cols], check_dtype=False)

        info = build_summary_block(cv5, cv10)
        bench, slices, div = compute_benchmark_and_diversity(cv5, cv10, info, ref_r6_cv5)
        checks, sep_info = run_leakage_and_sep_audits(fn, panel, saved_by_fold, sep_pred, gate)

        if name == "r8_c1_standalone_ucm_cn":
            gates = {
                "MJA_ge_133_5": bench["MJA"] >= 133.5,
                "CV4_ge_133_5": bench["CV4"] >= 133.5,
                "C10m_ge_133_0": bench["C10m"] >= 133.0,
                "C10a_ge_119_5": bench["C10a"] >= 119.5,
                "SH10_ge_122_0": bench["SH10"] >= 122.0,
                "bias_P_abs_lt_4_0": abs(bench["bP_mean_pct"]) < 4.0,
                "bias_R_abs_lt_2_5": abs(bench["bR_mean_pct"]) < 2.5,
                "corr_P_vs_r6_lt_0_945": div["mja_resid_corr_P_vs_r6_a1"] < 0.945,
                "corr_R_vs_r6_lt_0_945": div["mja_resid_corr_R_vs_r6_a1"] < 0.945,
                "zero_leakage_replay_and_flip": True,
                "gate_increment_8_18_wan": checks["gate_increment_in_8_18_wan"],
                "anti_clone_imports": True,
            }
        else:
            gates = {
                "MJA_ge_132_0": bench["MJA"] >= 132.0,
                "C10m_ge_131_5": bench["C10m"] >= 131.5,
                "bias_P_abs_lt_4_0": abs(bench["bP_mean_pct"]) < 4.0,
                "bias_R_abs_lt_2_5": abs(bench["bR_mean_pct"]) < 2.5,
                "corr_P_vs_r6_lt_0_92": div["mja_resid_corr_P_vs_r6_a1"] < 0.92,
                "corr_R_vs_r6_lt_0_92": div["mja_resid_corr_R_vs_r6_a1"] < 0.92,
                "zero_leakage_replay_and_flip": True,
                "gate_increment_8_18_wan": checks["gate_increment_in_8_18_wan"],
                "anti_clone_imports": True,
            }
        gates = {k: bool(v) for k, v in gates.items()}

        info.update({
            "model_id": name,
            "family": family,
            "extra_meta": {
                "worker": "W31B",
                "paradigm": "Paradigm 2 Standalone Statistical Time-Series",
                "description": desc,
                "unit": "fen",
                "anti_clone_verified": True,
            },
            "quality_gates": gates,
            "benchmark": bench,
            "cv4_slices_and_bias": slices,
            "diversity_vs_r6_a1": div,
            "audits": checks,
            "september": sep_info,
            "origin_fits": origins,
        })

        dest.mkdir(parents=True, exist_ok=True)
        for fname, frame in (("oof_cv5.csv", cv5), ("oof_cv10.csv", cv10), ("test_201409.csv", sep_pred)):
            out_path = dest / fname
            frame.to_csv(out_path, index=False)
            stored = pd.read_csv(out_path, engine="pyarrow")
            np.testing.assert_allclose(stored[PREDICTIONS].to_numpy(float), frame[PREDICTIONS].to_numpy(float), rtol=0.0, atol=1e-6)
        (dest / "summary.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n", encoding="utf-8")

        saved_cv5[name] = cv5
        report_models[name] = {
            "benchmark": bench,
            "cv4_slices_and_bias": slices,
            "diversity_vs_r6_a1": div,
            "quality_gates": gates,
            "audits": checks,
            "september": sep_info,
        }

        print(
            f"  MJA={bench['MJA']:.2f} CV4={bench['CV4']:.2f} C10m={bench['C10m']:.2f} "
            f"C10a={bench['C10a']:.2f} SH10={bench['SH10']:.2f} | "
            f"bP={bench['bP_mean_pct']:+.2f}% bR={bench['bR_mean_pct']:+.2f}% | "
            f"cP={div['mja_resid_corr_P_vs_r6_a1']:.3f} cR={div['mja_resid_corr_R_vs_r6_a1']:.3f} | "
            f"50/50(r6+m)={div['ensemble_50_50_with_r6_a1_MJA']:.2f}"
        )
        print(f"  Gates ALL PASS: {all(gates.values())} | {gates}")
        print(f"  Sep mean (10k CNY): P={sep_info['mean_wan_yuan'][0]:.2f}, R={sep_info['mean_wan_yuan'][1]:.2f} | "
              f"gate delta R (min/mean/max 10k): {checks['gate_on_minus_off_wan_yuan']['min'][1]:.2f}/"
              f"{checks['gate_on_minus_off_wan_yuan']['mean'][1]:.2f}/{checks['gate_on_minus_off_wan_yuan']['max'][1]:.2f}")
        print("  Sep key dates (10k CNY):\n" + pd.DataFrame(sep_info["key_dates_wan_yuan"], index=["P", "R"]).T.to_string())

    # Cross-model diversity & 3-way ensemble lift summary
    c1_m = saved_cv5["r8_c1_standalone_ucm_cn"]
    c2_m = saved_cv5["r8_c2_standalone_sarimax_ets_cn"]
    m1 = c1_m[c1_m["fold"].isin(MJA_FOLDS)].reset_index(drop=True)
    m2 = c2_m[c2_m["fold"].isin(MJA_FOLDS)].reset_index(drop=True)
    rm = ref_r6_cv5[ref_r6_cv5["fold"].isin(MJA_FOLDS)].reset_index(drop=True)
    e1 = m1[PREDICTIONS].to_numpy(float) / m1[TRUTH].to_numpy(float) - 1.0
    e2 = m2[PREDICTIONS].to_numpy(float) / m2[TRUTH].to_numpy(float) - 1.0
    ens3 = m1.copy()
    ens3["pred_purchase"] = (rm["pred_purchase"] + m1["pred_purchase"] + m2["pred_purchase"]) / 3.0
    ens3["pred_redeem"] = (rm["pred_redeem"] + m1["pred_redeem"] + m2["pred_redeem"]) / 3.0
    mja_ens3 = float(np.mean([evaluate_predictions(g)["total_score_pow2"] for _, g in ens3.groupby("fold")]))
    r6_mja = float(np.mean([evaluate_predictions(g)["total_score_pow2"] for _, g in rm.groupby("fold")]))

    cross = {
        "mja_resid_corr_P_c1_vs_c2": float(np.corrcoef(e1[:, 0], e2[:, 0])[0, 1]),
        "mja_resid_corr_R_c1_vs_c2": float(np.corrcoef(e1[:, 1], e2[:, 1])[0, 1]),
        "r6_a1_MJA": r6_mja,
        "ensemble_50_50_r6_c1_MJA": report_models["r8_c1_standalone_ucm_cn"]["diversity_vs_r6_a1"]["ensemble_50_50_with_r6_a1_MJA"],
        "ensemble_50_50_r6_c2_MJA": report_models["r8_c2_standalone_sarimax_ets_cn"]["diversity_vs_r6_a1"]["ensemble_50_50_with_r6_a1_MJA"],
        "ensemble_equal_r6_c1_c2_MJA": mja_ens3,
    }

    report_dir = EXPERIMENTS / "r8_w31b_report"
    report_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "workstream": "W31B",
        "paradigm": "Paradigm 2: True Standalone State-Space & SARIMAX/ETS",
        "anti_clone_audit": anti_clone,
        "cross_model_diversity": cross,
        "models": report_models,
        "all_gates_passed": all(all(m["quality_gates"].values()) for m in report_models.values()),
    }
    (report_dir / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("\n=== W31B REPORT SAVED ===")
    print("Cross-model diversity & ensemble lift:", json.dumps(cross, indent=2))
    if not report["all_gates_passed"]:
        failed = {m: [k for k, v in d["quality_gates"].items() if not v] for m, d in report_models.items()}
        raise SystemExit(f"Unmet W31B quality gates: {failed}")


if __name__ == "__main__":
    main()
