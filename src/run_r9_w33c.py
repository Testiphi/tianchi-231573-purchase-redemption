"""Run Round 9 Workstream W33C — Surgical Fix of Paradigm 3 Standalone 7-Channel Micro-Ledger.

Generates canonical artifacts for:
  - experiments/r9_b1_7channel_fastdow_cn/{oof_cv5.csv, oof_cv10.csv, test_201409.csv, summary.json}
  - experiments/r9_w33c_report/summary.json

Runs strict AST zero-clone import audit, FAQ #8 0-fen exactness, 0-fen stock conservation,
truncated cutoff replay (2014-05-31, 2014-07-31, 2014-08-31 physically re-reading raw CSVs),
future is_quarter_end_month flip audit (2014-08-31 -> 2014-09), post-June & anti-clone gates,
and before-vs-after (r8_b1 vs r9_b1) comparison.
Does NOT touch experiments/leaderboard.csv, outputs/*, or any frozen file.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.cv import CV5_FOLDS, CV10_FOLDS, TEST_SPLIT
from src.data import load_daily_panel
from src.metrics import evaluate_by_slice, evaluate_predictions, score_pow2
from src.models.r9_micro_fastdow import (
    ROOT,
    StandaloneLedger,
    get_calendar,
    r9_b1_7channel_fastdow_cn,
)

EXPERIMENTS = ROOT / "experiments"
MODEL_NAME = "r9_b1_7channel_fastdow_cn"
MJA_FOLDS = ("m201405", "m201407", "m201408")
C10M7_FOLDS = (
    "r20140331",
    "r20140415",
    "r20140430",
    "r20140515",
    "r20140630",
    "r20140715",
    "r20140801",
)
CV10_STRICT5 = ("r20140415", "r20140430", "r20140630", "r20140715", "r20140801")
REPLAY_CUTOFFS = ("2014-05-31", "2014-07-31", "2014-08-31")
FORBIDDEN_IMPORTS = (
    "r6_decoupled_periodic",
    "r7_decoupled_periodic_v2",
    "r8_periodic_clean",
    "r6_micro_ledger",
    "r7_micro_ledger_v2",
    "r8_micro_standalone",
    "r8_statespace_standalone",
    "r8_gam_ml_standalone",
    "src.models",
)


def audit_zero_clone_imports() -> dict:
    """AST-verify zero imports of any non-micro or external model in src/models/r9_micro_fastdow.py."""
    path = ROOT / "src" / "models" / "r9_micro_fastdow.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found_imports = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found_imports.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            found_imports.append(mod)
            for alias in node.names:
                found_imports.append(f"{mod}.{alias.name}")
    violations = [imp for imp in found_imports if any(bad in imp for bad in FORBIDDEN_IMPORTS)]
    if violations:
        raise AssertionError(f"Forbidden clone/model imports detected: {violations}")
    return {
        "checked_file": str(path),
        "found_imports": sorted(set(found_imports)),
        "violations": violations,
        "passed": True,
    }


def _evaluate_suite(model_fn, panel: pd.DataFrame, ledger: StandaloneLedger, folds) -> tuple[pd.DataFrame, list[dict]]:
    rows = []
    fold_attrs = []
    for f in folds:
        tr = panel[panel["report_date"] <= f.cutoff_date].copy()
        va = panel[(panel["report_date"] > f.cutoff_date) & (panel["report_date"] <= f.horizon_end)].copy()
        fut_in = va[["report_date"]].copy()
        pred = model_fn(tr, fut_in, f.cutoff_date, ledger=ledger)
        attrs = dict(pred.attrs)
        attrs["fold"] = f.name
        fold_attrs.append(attrs)

        df = va[
            [
                "report_date",
                "eval_slice",
                "is_month_start",
                "is_month_end",
                "total_purchase_amt",
                "total_redeem_amt",
            ]
        ].copy().reset_index(drop=True)
        df.insert(0, "fold", f.name)
        df.insert(1, "cutoff_date", pd.Timestamp(f.cutoff_date))
        df.insert(3, "horizon", np.arange(1, len(df) + 1, dtype=np.int64))
        df = df.rename(
            columns={
                "total_purchase_amt": "true_purchase",
                "total_redeem_amt": "true_redeem",
            }
        )
        df["pred_purchase"] = pred["pred_purchase"].to_numpy(dtype=np.float64)
        df["pred_redeem"] = pred["pred_redeem"].to_numpy(dtype=np.float64)
        df = df[
            [
                "fold",
                "cutoff_date",
                "report_date",
                "horizon",
                "eval_slice",
                "is_month_start",
                "is_month_end",
                "pred_purchase",
                "pred_redeem",
                "true_purchase",
                "true_redeem",
            ]
        ]
        rows.append(df)
    return pd.concat(rows, ignore_index=True), fold_attrs


def _run_test(model_fn, panel: pd.DataFrame, ledger: StandaloneLedger, *, cat4_break_enabled: bool = True) -> pd.DataFrame:
    tr = panel[panel["report_date"] <= TEST_SPLIT.cutoff_date].copy()
    fut_dates = pd.date_range(
        pd.Timestamp(TEST_SPLIT.cutoff_date) + pd.Timedelta(days=1),
        pd.Timestamp(TEST_SPLIT.horizon_end),
        freq="D",
    )
    fut_in = pd.DataFrame({"report_date": fut_dates})
    return model_fn(tr, fut_in, TEST_SPLIT.cutoff_date, ledger=ledger, cat4_break_enabled=cat4_break_enabled)


def _summarize_cv(cv5: pd.DataFrame, cv10: pd.DataFrame) -> dict:
    info = {}
    for suite, frame in (("cv5", cv5), ("cv10", cv10)):
        folds = {k: evaluate_predictions(g) for k, g in frame.groupby("fold")}
        values = pd.DataFrame(folds).T
        info[f"{suite}_folds"] = folds
        info[f"{suite}_mean"] = {k: float(v) for k, v in values.mean().to_dict().items()}
        if suite == "cv5":
            w = np.arange(2, 2 + len(values), dtype=float)
            w /= w.sum()
            info["cv5_recent_weighted"] = {col: float(w @ values[col].to_numpy(dtype=float)) for col in values.columns}
        info[f"{suite}_pooled"] = evaluate_predictions(frame)
        info[f"{suite}_by_slice"] = evaluate_by_slice(frame)
    return info


def _compute_headlines(cv5: pd.DataFrame, cv10: pd.DataFrame, r6a1_mja: pd.DataFrame) -> dict:
    s5 = {k: evaluate_predictions(g) for k, g in cv5.groupby("fold")}
    s10 = {k: evaluate_predictions(g) for k, g in cv10.groupby("fold")}

    mja_pow2 = float(np.mean([s5[k]["total_score_pow2"] for k in MJA_FOLDS]))
    mja_p_pow2 = float(np.mean([s5[k]["p_score_pow2"] for k in MJA_FOLDS]))
    mja_r_pow2 = float(np.mean([s5[k]["r_score_pow2"] for k in MJA_FOLDS]))
    cv4_pow2 = float(np.mean([s5[k]["total_score_pow2"] for k in s5 if k != "m201406"]))
    c10m7_pow2 = float(np.mean([s10[k]["total_score_pow2"] for k in C10M7_FOLDS]))
    c10_strict5 = float(np.mean([s10[k]["total_score_pow2"] for k in CV10_STRICT5]))
    c10_all10 = float(np.mean([s10[k]["total_score_pow2"] for k in s10]))

    sh10_ev = evaluate_predictions(cv10[cv10["eval_slice"] == "statutory_holiday"])
    sh10 = float(sh10_ev["total_score_pow2"])
    sh10_r = float(sh10_ev["r_score_pow2"])

    cv4_df = cv5[cv5["fold"] != "m201406"]
    sh4 = float(evaluate_predictions(cv4_df[cv4_df["eval_slice"] == "statutory_holiday"])["total_score_pow2"])
    we4 = float(evaluate_predictions(cv4_df[cv4_df["eval_slice"] == "normal_weekend"])["total_score_pow2"])
    mk4 = float(evaluate_predictions(cv4_df[cv4_df["eval_slice"] == "makeup_workday"])["total_score_pow2"])
    wd4 = float(evaluate_predictions(cv4_df[cv4_df["eval_slice"] == "normal_workday"])["total_score_pow2"])

    # Post-June forensic metrics
    ja5_pow2 = float(np.mean([s5["m201407"]["total_score_pow2"], s5["m201408"]["total_score_pow2"]]))
    m7_p = float(s5["m201407"]["p_score_pow2"])
    m8_p = float(s5["m201408"]["p_score_pow2"])
    m7_r = float(s5["m201407"]["r_score_pow2"])
    m8_r = float(s5["m201408"]["r_score_pow2"])

    grid = np.linspace(0.70, 1.40, 701)
    ja_shp_p_folds, ja_shp_r_folds = {}, {}
    for k in ("m201407", "m201408"):
        g = cv5[cv5["fold"] == k]
        tp, pp = g["true_purchase"].to_numpy(), g["pred_purchase"].to_numpy()
        tr, pr = g["true_redeem"].to_numpy(), g["pred_redeem"].to_numpy()
        ja_shp_p_folds[k] = float(np.max(30.0 * score_pow2(np.abs(pp[None, :] * grid[:, None] - tp[None, :]) / tp[None, :]).mean(axis=1)))
        ja_shp_r_folds[k] = float(np.max(30.0 * score_pow2(np.abs(pr[None, :] * grid[:, None] - tr[None, :]) / tr[None, :]).mean(axis=1)))
    ja_shp_p = float(np.mean(list(ja_shp_p_folds.values())))
    ja_shp_r = float(np.mean(list(ja_shp_r_folds.values())))

    mja_df = cv5[cv5["fold"].isin(MJA_FOLDS)].reset_index(drop=True)
    d23_df = mja_df[mja_df["report_date"].dt.day >= 23]
    d23_31_r = float(evaluate_predictions(d23_df)["r_score_pow2"])

    ep = mja_df["pred_purchase"].to_numpy() / mja_df["true_purchase"].to_numpy() - 1.0
    er = mja_df["pred_redeem"].to_numpy() / mja_df["true_redeem"].to_numpy() - 1.0
    ep_a1 = r6a1_mja["pred_purchase"].to_numpy() / r6a1_mja["true_purchase"].to_numpy() - 1.0
    er_a1 = r6a1_mja["pred_redeem"].to_numpy() / r6a1_mja["true_redeem"].to_numpy() - 1.0

    dow_mja = pd.DatetimeIndex(mja_df["report_date"]).dayofweek
    return {
        "MJA_pow2": mja_pow2,
        "MJA_P_pow2": mja_p_pow2,
        "MJA_R_pow2": mja_r_pow2,
        "MJA_lin": float(np.mean([s5[k]["total_score_lin"] for k in MJA_FOLDS])),
        "MJA_pow15": float(np.mean([s5[k]["total_score_pow15"] for k in MJA_FOLDS])),
        "MJA_exp": float(np.mean([s5[k]["total_score_exp"] for k in MJA_FOLDS])),
        "MJA_cos": float(np.mean([s5[k]["total_score_cos"] for k in MJA_FOLDS])),
        "CV4_pow2": cv4_pow2,
        "CV5_all_pow2": float(np.mean([s5[k]["total_score_pow2"] for k in s5])),
        "C10m7_pow2": c10m7_pow2,
        "C10_strict5_pow2": c10_strict5,
        "C10a_pow2": c10_all10,
        "SH10_pow2": sh10,
        "SH10_R_pow2": sh10_r,
        "SH4_pow2": sh4,
        "WE4_pow2": we4,
        "WD4_pow2": wd4,
        "MK4_pow2": mk4,
        "JA5_pow2": ja5_pow2,
        "JA_shpP_pow2": ja_shp_p,
        "JA_shpR_pow2": ja_shp_r,
        "JA_shpP_by_fold": ja_shp_p_folds,
        "m7P_pow2": m7_p,
        "m8P_pow2": m8_p,
        "m7R_pow2": m7_r,
        "m8R_pow2": m8_r,
        "D23_31R_MJA_pow2": d23_31_r,
        "corr_vs_r6a1_MJA_P": float(np.corrcoef(ep, ep_a1)[0, 1]),
        "corr_vs_r6a1_MJA_R": float(np.corrcoef(er, er_a1)[0, 1]),
        "bias_MJA_P_pct": float(100.0 * np.median(ep)),
        "bias_MJA_R_pct": float(100.0 * np.median(er)),
        "bias_MJA_Mon_P_pct": float(100.0 * np.median(ep[dow_mja == 0])),
        "bias_MJA_Fri_P_pct": float(100.0 * np.median(ep[dow_mja == 4])),
        "bias_MJA_Sat_R_pct": float(100.0 * np.median(er[dow_mja == 5])),
        "zero_days_MJA_P": int((np.abs(ep) >= 0.30).sum()),
        "zero_days_MJA_R": int((np.abs(er) >= 0.30).sum()),
        "fold_pow2": {k: float(v["total_score_pow2"]) for k, v in s5.items()},
        "cv10_fold_pow2": {k: float(v["total_score_pow2"]) for k, v in s10.items()},
    }


def _audit_september(test_on: pd.DataFrame, test_off: pd.DataFrame) -> dict:
    cal = get_calendar(test_on["report_date"])
    t = test_on.copy().reset_index(drop=True)
    t["dom"] = cal["dom"]
    t["dow"] = cal["dow"]
    t["eval_slice"] = cal["eval_slice"]

    p_by_dom = dict(zip(t["dom"], t["pred_purchase"]))
    r_by_dom = dict(zip(t["dom"], t["pred_redeem"]))
    normal_tue_p = float(t.loc[(t["dow"] == 1) & (t["eval_slice"] == "normal_workday"), "pred_purchase"].median())

    delta_r = (test_on["pred_redeem"] - test_off["pred_redeem"]).to_numpy()
    delta_p = (test_on["pred_purchase"] - test_off["pred_purchase"]).to_numpy()

    return {
        "sep_mean_P_10k": float(t["pred_purchase"].mean() / 1e6),
        "sep_mean_R_10k": float(t["pred_redeem"].mean() / 1e6),
        "sep_d23_30_mean_R_10k": float(t.loc[t["dom"] >= 23, "pred_redeem"].mean() / 1e6),
        "sep_mean_P_off_10k": float(test_off["pred_purchase"].mean() / 1e6),
        "sep_mean_R_off_10k": float(test_off["pred_redeem"].mean() / 1e6),
        "cat4_break_delta_R_10k": float(delta_r.mean() / 1e6),
        "cat4_break_delta_P_10k": float(delta_p.mean() / 1e6),
        "sep04_P_gt_sep05_P": bool(p_by_dom[4] > p_by_dom[5]),
        "sep29_P_gt_sep30_P": bool(p_by_dom[29] > p_by_dom[30]),
        "sep09_P_ge_normal_tue_P": bool(p_by_dom[9] >= 0.99 * normal_tue_p),
        "sep09_P_ratio_normal_tue": float(p_by_dom[9] / normal_tue_p),
        "key_days_10k": {
            int(dom): {
                "slice": str(t.loc[t["dom"] == dom, "eval_slice"].iat[0]),
                "P": round(float(p_by_dom[dom] / 1e6), 2),
                "R": round(float(r_by_dom[dom] / 1e6), 2),
            }
            for dom in (1, 4, 5, 6, 7, 8, 9, 10, 13, 14, 28, 29, 30)
        },
        "attrs": test_on.attrs,
    }


def _audit_truncation_and_qflip(
    model_name: str,
    model_fn,
    panel: pd.DataFrame,
    full_ledger: StandaloneLedger,
    ref_preds: dict[str, pd.DataFrame],
) -> dict:
    """Physically re-read raw CSVs <= cutoff_date AND slice train_df <= cutoff_date; assert 0.00 fen max diff."""
    replay_results = {}
    for cutoff_str in REPLAY_CUTOFFS:
        cutoff = pd.Timestamp(cutoff_str)
        trunc_ledger = StandaloneLedger.read(cutoff)
        assert int(trunc_ledger.rows["report_date"].max()) == int(cutoff.strftime("%Y%m%d"))
        assert int(trunc_ledger.rates.index.max()) <= int(cutoff.strftime("%Y%m%d"))

        tr_trunc = panel[panel["report_date"] <= cutoff].copy()
        ref = ref_preds[cutoff_str].reset_index(drop=True)
        fut_in = ref[["report_date"]].copy()

        pred_trunc = model_fn(tr_trunc, fut_in, cutoff, ledger=trunc_ledger)
        diff_p = float(np.abs(pred_trunc["pred_purchase"].to_numpy() - ref["pred_purchase"].to_numpy()).max())
        diff_r = float(np.abs(pred_trunc["pred_redeem"].to_numpy() - ref["pred_redeem"].to_numpy()).max())
        if diff_p != 0.0 or diff_r != 0.0:
            raise AssertionError(
                f"Truncation replay failed for {model_name} at {cutoff_str}: diff_p={diff_p}, diff_r={diff_r}"
            )
        replay_results[cutoff_str] = {
            "max_diff_purchase_fen": diff_p,
            "max_diff_redeem_fen": diff_r,
            "passed": True,
        }

    # Future is_quarter_end_month flip audit on 2014-08-31 -> 2014-09
    tr_aug = panel[panel["report_date"] <= pd.Timestamp("2014-08-31")].copy()
    ref_sep = ref_preds["2014-08-31"].reset_index(drop=True)
    fut_q0 = ref_sep[["report_date"]].copy()
    fut_q0["is_quarter_end_month"] = 0
    fut_q1 = ref_sep[["report_date"]].copy()
    fut_q1["is_quarter_end_month"] = 1

    p_q0 = model_fn(tr_aug, fut_q0, "2014-08-31", ledger=full_ledger)
    p_q1 = model_fn(tr_aug, fut_q1, "2014-08-31", ledger=full_ledger)
    qflip_p = float(np.abs(p_q0["pred_purchase"].to_numpy() - p_q1["pred_purchase"].to_numpy()).max())
    qflip_r = float(np.abs(p_q0["pred_redeem"].to_numpy() - p_q1["pred_redeem"].to_numpy()).max())
    qflip_ref_p = float(np.abs(p_q0["pred_purchase"].to_numpy() - ref_sep["pred_purchase"].to_numpy()).max())
    qflip_ref_r = float(np.abs(p_q0["pred_redeem"].to_numpy() - ref_sep["pred_redeem"].to_numpy()).max())
    if max(qflip_p, qflip_r, qflip_ref_p, qflip_ref_r) != 0.0:
        raise AssertionError(f"Quarter-end flip audit failed for {model_name}!")

    return {
        "truncated_cutoff_replay": replay_results,
        "future_quarter_end_flip_201409": {
            "max_diff_purchase_fen": qflip_p,
            "max_diff_redeem_fen": qflip_r,
            "passed": True,
        },
    }


def _check_hard_gates(headlines: dict, sep_audit: dict) -> dict:
    checks = {
        "MJA_ge_137.0": headlines["MJA_pow2"] >= 137.0,
        "CV4_ge_137.0": headlines["CV4_pow2"] >= 137.0,
        "C10m7_ge_136.0": headlines["C10m7_pow2"] >= 136.0,
        "C10a_ge_122.0": headlines["C10a_pow2"] >= 122.0,
        "SH10_ge_145.0": headlines["SH10_pow2"] >= 145.0,
        "JA5_ge_130.0": headlines["JA5_pow2"] >= 130.0,
        "JA_shpP_ge_130.0": headlines["JA_shpP_pow2"] >= 130.0,
        "m7P_ge_117.0": headlines["m7P_pow2"] >= 117.0,
        "m8P_ge_138.0": headlines["m8P_pow2"] >= 138.0,
        "D23_31R_ge_136.5": headlines["D23_31R_MJA_pow2"] >= 136.5,
        "corr_P_lt_0.945": headlines["corr_vs_r6a1_MJA_P"] < 0.945,
        "corr_R_lt_0.945": headlines["corr_vs_r6a1_MJA_R"] < 0.945,
        "sep04_P_gt_sep05_P": bool(sep_audit["sep04_P_gt_sep05_P"]),
        "sep29_P_gt_sep30_P": bool(sep_audit["sep29_P_gt_sep30_P"]),
    }
    return {
        "checks": checks,
        "n_passed": int(sum(checks.values())),
        "n_total": len(checks),
        "all_passed": all(checks.values()),
    }


def main():
    with threadpool_limits(limits=1):
        print("=== Round 9 W33C: Surgical Fix of Standalone 7-Channel Micro-Ledger ===")
        clone_audit = audit_zero_clone_imports()
        print(f"Zero-clone AST import audit: PASSED ({clone_audit['checked_file']})")

        panel = load_daily_panel()
        ledger = StandaloneLedger.read("2014-08-31")

        r6a1_cv5 = pd.read_csv(EXPERIMENTS / "r6_a1_decoupled_eb_cn" / "oof_cv5.csv", parse_dates=["report_date"])
        r6a1_mja = r6a1_cv5[r6a1_cv5["fold"].isin(MJA_FOLDS)].reset_index(drop=True)

        # Load r8_b1 baseline for exact before-vs-after comparison
        r8b1_cv5 = pd.read_csv(EXPERIMENTS / "r8_b1_standalone_7channel_cn" / "oof_cv5.csv", parse_dates=["report_date"])
        r8b1_cv10 = pd.read_csv(EXPERIMENTS / "r8_b1_standalone_7channel_cn" / "oof_cv10.csv", parse_dates=["report_date"])
        r8b1_test = pd.read_csv(EXPERIMENTS / "r8_b1_standalone_7channel_cn" / "test_201409.csv", parse_dates=["report_date"])
        r8b1_head = _compute_headlines(r8b1_cv5, r8b1_cv10, r6a1_mja)

        print(f"\n>>> Running {MODEL_NAME} ...")
        cv5, attrs5 = _evaluate_suite(r9_b1_7channel_fastdow_cn, panel, ledger, CV5_FOLDS)
        cv10, attrs10 = _evaluate_suite(r9_b1_7channel_fastdow_cn, panel, ledger, CV10_FOLDS)
        test_on = _run_test(r9_b1_7channel_fastdow_cn, panel, ledger, cat4_break_enabled=True)
        test_off = _run_test(r9_b1_7channel_fastdow_cn, panel, ledger, cat4_break_enabled=False)

        all_attrs = attrs5 + attrs10 + [{**test_on.attrs, "fold": "test_201409"}]
        faq8_agg_max = max(int(a["faq8_cutoff_agg_diff_fen"]) for a in all_attrs)
        faq8_usr_max = max(int(a["faq8_cutoff_user_max_diff_fen"]) for a in all_attrs)
        stock_err_max = max(int(a["stock_conservation_max_err_fen"]) for a in all_attrs)
        assert faq8_agg_max == 0 and faq8_usr_max == 0 and stock_err_max == 0

        cat4_gates = {a["fold"]: float(a["cat4_break"]["gate"]) for a in all_attrs}

        headlines = _compute_headlines(cv5, cv10, r6a1_mja)
        sep_audit = _audit_september(test_on, test_off)
        gate_audit = _check_hard_gates(headlines, sep_audit)
        if not gate_audit["all_passed"]:
            failed = [k for k, v in gate_audit["checks"].items() if not v]
            raise AssertionError(f"Hard gates failed: {failed}")

        # Build reference dict for 3 truncated replay cutoffs
        ref_preds = {
            "2014-05-31": cv5[cv5["fold"] == "m201406"][["report_date", "pred_purchase", "pred_redeem"]].copy(),
            "2014-07-31": cv5[cv5["fold"] == "m201408"][["report_date", "pred_purchase", "pred_redeem"]].copy(),
            "2014-08-31": test_on[["report_date", "pred_purchase", "pred_redeem"]].copy(),
        }
        leak_audit = _audit_truncation_and_qflip(MODEL_NAME, r9_b1_7channel_fastdow_cn, panel, ledger, ref_preds)

        # Save canonical model directory artifacts
        out_dir = EXPERIMENTS / MODEL_NAME
        out_dir.mkdir(parents=True, exist_ok=True)
        cv5.to_csv(out_dir / "oof_cv5.csv", index=False)
        cv10.to_csv(out_dir / "oof_cv10.csv", index=False)
        test_on[["report_date", "pred_purchase", "pred_redeem"]].to_csv(
            out_dir / "test_201409.csv", index=False
        )

        cv_sum = _summarize_cv(cv5, cv10)
        faq8_audit = {
            "n_cutoffs_verified": len(all_attrs),
            "faq8_cutoff_agg_max_diff_fen": faq8_agg_max,
            "faq8_cutoff_user_max_diff_fen": faq8_usr_max,
            "stock_conservation_max_err_fen": stock_err_max,
            "passed": True,
        }
        model_summary = {
            "model_id": MODEL_NAME,
            "paradigm": "P3_standalone_micro_ledger",
            "headlines": headlines,
            "gate_audit": gate_audit,
            "faq8_and_stock_audit": faq8_audit,
            "cat4_break_gates_by_fold": cat4_gates,
            "september_2014_audit": sep_audit,
            "leakage_and_replay_audit": leak_audit,
            **cv_sum,
        }
        (out_dir / "summary.json").write_text(json.dumps(model_summary, indent=2, default=str), encoding="utf-8")

        # Before-vs-after comparison table
        compare_keys = [
            "MJA_pow2",
            "MJA_P_pow2",
            "MJA_R_pow2",
            "CV4_pow2",
            "C10m7_pow2",
            "C10a_pow2",
            "SH10_pow2",
            "SH10_R_pow2",
            "JA5_pow2",
            "JA_shpP_pow2",
            "m7P_pow2",
            "m8P_pow2",
            "m7R_pow2",
            "m8R_pow2",
            "D23_31R_MJA_pow2",
            "corr_vs_r6a1_MJA_P",
            "corr_vs_r6a1_MJA_R",
        ]
        before_vs_after = {
            k: {
                "r8_b1": float(r8b1_head[k]),
                "r9_b1": float(headlines[k]),
                "delta": float(headlines[k] - r8b1_head[k]),
            }
            for k in compare_keys
        }
        before_vs_after["sep_mean_P_10k"] = {
            "r8_b1": float(r8b1_test["pred_purchase"].mean() / 1e6),
            "r9_b1": float(sep_audit["sep_mean_P_10k"]),
            "delta": float(sep_audit["sep_mean_P_10k"] - r8b1_test["pred_purchase"].mean() / 1e6),
        }
        before_vs_after["sep_mean_R_10k"] = {
            "r8_b1": float(r8b1_test["pred_redeem"].mean() / 1e6),
            "r9_b1": float(sep_audit["sep_mean_R_10k"]),
            "delta": float(sep_audit["sep_mean_R_10k"] - r8b1_test["pred_redeem"].mean() / 1e6),
        }
        before_vs_after["sep_d23_30_mean_R_10k"] = {
            "r8_b1": float(r8b1_test["pred_redeem"].iloc[22:].mean() / 1e6),
            "r9_b1": float(sep_audit["sep_d23_30_mean_R_10k"]),
            "delta": float(sep_audit["sep_d23_30_mean_R_10k"] - r8b1_test["pred_redeem"].iloc[22:].mean() / 1e6),
        }
        before_vs_after["sep30_P_10k"] = {
            "r8_b1": float(r8b1_test["pred_purchase"].iat[29] / 1e6),
            "r9_b1": float(sep_audit["key_days_10k"][30]["P"]),
            "delta": float(sep_audit["key_days_10k"][30]["P"] - r8b1_test["pred_purchase"].iat[29] / 1e6),
        }
        before_vs_after["sep30_R_10k"] = {
            "r8_b1": float(r8b1_test["pred_redeem"].iat[29] / 1e6),
            "r9_b1": float(sep_audit["key_days_10k"][30]["R"]),
            "delta": float(sep_audit["key_days_10k"][30]["R"] - r8b1_test["pred_redeem"].iat[29] / 1e6),
        }

        report = {
            "workstream": "R9_W33C_standalone_7channel_fastdow",
            "model_id": MODEL_NAME,
            "zero_clone_import_audit": clone_audit,
            "gate_audit": gate_audit,
            "before_vs_after_r8b1_vs_r9b1": before_vs_after,
            "headlines": headlines,
            "faq8_and_stock_audit": faq8_audit,
            "cat4_break_gates_by_fold": cat4_gates,
            "september_2014_audit": sep_audit,
            "leakage_and_replay_audit": leak_audit,
            "cv5_by_slice_pow2": {k: float(v["total_score_pow2"]) for k, v in cv_sum["cv5_by_slice"].items()},
            "cv10_by_slice_pow2": {k: float(v["total_score_pow2"]) for k, v in cv_sum["cv10_by_slice"].items()},
        }
        rep_dir = EXPERIMENTS / "r9_w33c_report"
        rep_dir.mkdir(parents=True, exist_ok=True)
        (rep_dir / "summary.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")

        print(
            f"\n{MODEL_NAME} ({gate_audit['n_passed']}/{gate_audit['n_total']} GATES PASSED):\n"
            f"  MJA={headlines['MJA_pow2']:.2f} (vs {r8b1_head['MJA_pow2']:.2f}) | "
            f"CV4={headlines['CV4_pow2']:.2f} (vs {r8b1_head['CV4_pow2']:.2f}) | "
            f"C10m7={headlines['C10m7_pow2']:.2f} (vs {r8b1_head['C10m7_pow2']:.2f}) | "
            f"C10a={headlines['C10a_pow2']:.2f} (vs {r8b1_head['C10a_pow2']:.2f}) | "
            f"SH10={headlines['SH10_pow2']:.2f} (vs {r8b1_head['SH10_pow2']:.2f})\n"
            f"  Post-June: JA5={headlines['JA5_pow2']:.2f} (vs {r8b1_head['JA5_pow2']:.2f}) | "
            f"JA_shpP={headlines['JA_shpP_pow2']:.2f} (vs {r8b1_head['JA_shpP_pow2']:.2f}) | "
            f"m7P={headlines['m7P_pow2']:.2f} (vs {r8b1_head['m7P_pow2']:.2f}) | "
            f"m8P={headlines['m8P_pow2']:.2f} (vs {r8b1_head['m8P_pow2']:.2f}) | "
            f"D23-31R={headlines['D23_31R_MJA_pow2']:.2f} (vs {r8b1_head['D23_31R_MJA_pow2']:.2f})\n"
            f"  Diversity vs r6_a1: corr_P={headlines['corr_vs_r6a1_MJA_P']:.4f}, corr_R={headlines['corr_vs_r6a1_MJA_R']:.4f}\n"
            f"  Sep2014: mean P={sep_audit['sep_mean_P_10k']:.1f}万 R={sep_audit['sep_mean_R_10k']:.1f}万 "
            f"(D23-30 R={sep_audit['sep_d23_30_mean_R_10k']:.1f}万, cat4 break R={sep_audit['cat4_break_delta_R_10k']:+.2f}万) | "
            f"Sep29={sep_audit['key_days_10k'][29]['P']}/{sep_audit['key_days_10k'][29]['R']} "
            f"Sep30={sep_audit['key_days_10k'][30]['P']}/{sep_audit['key_days_10k'][30]['R']} | "
            f"04>05:{sep_audit['sep04_P_gt_sep05_P']} 29>30:{sep_audit['sep29_P_gt_sep30_P']} 09/Tue:{sep_audit['sep09_P_ratio_normal_tue']:.3f}\n"
            f"  Audits: FAQ8_agg={faq8_agg_max}fen FAQ8_usr={faq8_usr_max}fen StockErr={stock_err_max}fen | "
            f"Replay(05-31,07-31,08-31)=0.00fen | QFlip=0.00fen"
        )
        print(f"Saved model artifacts -> {out_dir}")
        print(f"Saved report -> {rep_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
