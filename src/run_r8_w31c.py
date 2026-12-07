"""Run Round 8 Workstream W31C — True Standalone Bottom-Up Micro-Ledger & Wealth-Tier Models.

Generates canonical artifacts for:
  - experiments/r8_b1_standalone_7channel_cn/{oof_cv5.csv, oof_cv10.csv, test_201409.csv, summary.json}
  - experiments/r8_b2_standalone_tier_count_ticket_cn/{oof_cv5.csv, oof_cv10.csv, test_201409.csv, summary.json}
  - experiments/r8_w31c_report/summary.json

Runs strict anti-clone, FAQ #8 0-fen, stock-conservation, truncated cutoff replay
(2014-05-31, 2014-07-31, 2014-08-31), future is_quarter_end_month flip, and September sanity audits.
Does NOT touch experiments/leaderboard.csv or any frozen file.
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
from src.metrics import evaluate_by_slice, evaluate_predictions
from src.models.r8_micro_standalone import (
    ROOT,
    StandaloneLedger,
    get_calendar,
    r8_b1_standalone_7channel_cn,
    r8_b2_standalone_tier_count_ticket_cn,
)

EXPERIMENTS = ROOT / "experiments"
MODELS = [
    ("r8_b1_standalone_7channel_cn", r8_b1_standalone_7channel_cn),
    ("r8_b2_standalone_tier_count_ticket_cn", r8_b2_standalone_tier_count_ticket_cn),
]
MJA_FOLDS = ("m201405", "m201407", "m201408")
CV10_STRICT5 = ("r20140415", "r20140430", "r20140630", "r20140715", "r20140801")
CV10_MATURE5 = ("r20140430", "r20140515", "r20140630", "r20140715", "r20140801")
REPLAY_CUTOFFS = ("2014-05-31", "2014-07-31", "2014-08-31")
FORBIDDEN_IMPORTS = (
    "r6_decoupled_periodic",
    "r7_decoupled_periodic_v2",
    "r8_periodic_clean",
    "r6_micro_ledger",
    "r7_micro_ledger_v2",
)


def audit_zero_clone_imports() -> dict:
    """AST-verify zero forbidden imports in src/models/r8_micro_standalone.py."""
    path = ROOT / "src" / "models" / "r8_micro_standalone.py"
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
        raise AssertionError(f"Forbidden clone imports detected: {violations}")
    return {"checked_file": str(path), "violations": violations, "passed": True}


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
    cv4_pow2 = float(np.mean([s5[k]["total_score_pow2"] for k in s5 if k != "m201406"]))
    c10_strict5 = float(np.mean([s10[k]["total_score_pow2"] for k in CV10_STRICT5]))
    c10_mature5 = float(np.mean([s10[k]["total_score_pow2"] for k in CV10_MATURE5]))
    c10_mature7 = float(np.mean([s10[k]["total_score_pow2"] for k in s10 if k >= "r20140430"]))
    c10_all10 = float(np.mean([s10[k]["total_score_pow2"] for k in s10]))

    sh10 = float(evaluate_predictions(cv10[cv10["eval_slice"] == "statutory_holiday"])["total_score_pow2"])
    cv4_df = cv5[cv5["fold"] != "m201406"]
    sh4 = float(evaluate_predictions(cv4_df[cv4_df["eval_slice"] == "statutory_holiday"])["total_score_pow2"])
    we4 = float(evaluate_predictions(cv4_df[cv4_df["eval_slice"] == "normal_weekend"])["total_score_pow2"])
    mk4 = float(evaluate_predictions(cv4_df[cv4_df["eval_slice"] == "makeup_workday"])["total_score_pow2"])
    wd4 = float(evaluate_predictions(cv4_df[cv4_df["eval_slice"] == "normal_workday"])["total_score_pow2"])

    mja_df = cv5[cv5["fold"].isin(MJA_FOLDS)].reset_index(drop=True)
    ep = mja_df["pred_purchase"].to_numpy() / mja_df["true_purchase"].to_numpy() - 1.0
    er = mja_df["pred_redeem"].to_numpy() / mja_df["true_redeem"].to_numpy() - 1.0

    ep_a1 = r6a1_mja["pred_purchase"].to_numpy() / r6a1_mja["true_purchase"].to_numpy() - 1.0
    er_a1 = r6a1_mja["pred_redeem"].to_numpy() / r6a1_mja["true_redeem"].to_numpy() - 1.0

    dow_mja = pd.DatetimeIndex(mja_df["report_date"]).dayofweek
    return {
        "MJA_pow2": mja_pow2,
        "MJA_lin": float(np.mean([s5[k]["total_score_lin"] for k in MJA_FOLDS])),
        "MJA_pow15": float(np.mean([s5[k]["total_score_pow15"] for k in MJA_FOLDS])),
        "MJA_exp": float(np.mean([s5[k]["total_score_exp"] for k in MJA_FOLDS])),
        "MJA_cos": float(np.mean([s5[k]["total_score_cos"] for k in MJA_FOLDS])),
        "CV4_pow2": cv4_pow2,
        "CV5_all_pow2": float(np.mean([s5[k]["total_score_pow2"] for k in s5])),
        "C10_strict5_pow2": c10_strict5,
        "C10_mature5_pow2": c10_mature5,
        "C10_mature7_pow2": c10_mature7,
        "C10_all10_pow2": c10_all10,
        "SH10_pow2": sh10,
        "SH4_pow2": sh4,
        "WE4_pow2": we4,
        "WD4_pow2": wd4,
        "MK4_pow2": mk4,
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
    """Strictly re-read raw CSVs <= cutoff_date AND slice train_df <= cutoff_date; assert 0.00 fen max diff."""
    replay_results = {}
    for cutoff_str in REPLAY_CUTOFFS:
        cutoff = pd.Timestamp(cutoff_str)
        # Physically re-read raw user_balance_table.csv dropping all rows > cutoff_date!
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


def main():
    with threadpool_limits(limits=1):
        print("=== Round 8 W31C: Standalone Bottom-Up Micro-Ledger & Wealth-Tier Evaluation ===")
        clone_audit = audit_zero_clone_imports()
        print(f"Zero-clone AST import audit: PASSED ({clone_audit['checked_file']})")

        panel = load_daily_panel()
        ledger = StandaloneLedger.read("2014-08-31")

        r6a1_cv5 = pd.read_csv(EXPERIMENTS / "r6_a1_decoupled_eb_cn" / "oof_cv5.csv", parse_dates=["report_date"])
        r6a1_mja = r6a1_cv5[r6a1_cv5["fold"].isin(MJA_FOLDS)].reset_index(drop=True)

        report = {
            "workstream": "R8_W31C_standalone_micro_ledger",
            "zero_clone_import_audit": clone_audit,
            "models": {},
        }
        mja_resids = {}

        for model_name, model_fn in MODELS:
            print(f"\n>>> Running {model_name} ...")
            cv5, attrs5 = _evaluate_suite(model_fn, panel, ledger, CV5_FOLDS)
            cv10, attrs10 = _evaluate_suite(model_fn, panel, ledger, CV10_FOLDS)
            test_on = _run_test(model_fn, panel, ledger, cat4_break_enabled=True)
            test_off = _run_test(model_fn, panel, ledger, cat4_break_enabled=False)

            all_attrs = attrs5 + attrs10 + [{**test_on.attrs, "fold": "test_201409"}]
            faq8_agg_max = max(int(a["faq8_cutoff_agg_diff_fen"]) for a in all_attrs)
            faq8_usr_max = max(int(a["faq8_cutoff_user_max_diff_fen"]) for a in all_attrs)
            stock_err_max = max(int(a["stock_conservation_max_err_fen"]) for a in all_attrs)
            assert faq8_agg_max == 0 and faq8_usr_max == 0 and stock_err_max == 0

            cat4_gates = {
                a["fold"]: float((a.get("cat4_break") or a.get("cat4_tier_break"))["gate"])
                for a in all_attrs
            }

            headlines = _compute_headlines(cv5, cv10, r6a1_mja)
            sep_audit = _audit_september(test_on, test_off)

            # Build reference dict for 3 truncated replay cutoffs
            ref_preds = {
                "2014-05-31": cv5[cv5["fold"] == "m201406"][["report_date", "pred_purchase", "pred_redeem"]].copy(),
                "2014-07-31": cv5[cv5["fold"] == "m201408"][["report_date", "pred_purchase", "pred_redeem"]].copy(),
                "2014-08-31": test_on[["report_date", "pred_purchase", "pred_redeem"]].copy(),
            }
            leak_audit = _audit_truncation_and_qflip(model_name, model_fn, panel, ledger, ref_preds)

            # Save canonical model directory artifacts
            out_dir = EXPERIMENTS / model_name
            out_dir.mkdir(parents=True, exist_ok=True)
            cv5.to_csv(out_dir / "oof_cv5.csv", index=False)
            cv10.to_csv(out_dir / "oof_cv10.csv", index=False)
            test_on[["report_date", "pred_purchase", "pred_redeem"]].to_csv(
                out_dir / "test_201409.csv", index=False
            )

            cv_sum = _summarize_cv(cv5, cv10)
            model_summary = {
                "model_id": model_name,
                "paradigm": "P3_standalone_micro_ledger",
                "headlines": headlines,
                "faq8_and_stock_audit": {
                    "n_cutoffs_verified": len(all_attrs),
                    "faq8_cutoff_agg_max_diff_fen": faq8_agg_max,
                    "faq8_cutoff_user_max_diff_fen": faq8_usr_max,
                    "stock_conservation_max_err_fen": stock_err_max,
                    "passed": True,
                },
                "cat4_break_gates_by_fold": cat4_gates,
                "september_2014_audit": sep_audit,
                "leakage_and_replay_audit": leak_audit,
                **cv_sum,
            }
            (out_dir / "summary.json").write_text(json.dumps(model_summary, indent=2, default=str), encoding="utf-8")

            report["models"][model_name] = {
                "headlines": headlines,
                "faq8_and_stock_audit": model_summary["faq8_and_stock_audit"],
                "cat4_break_gates_by_fold": cat4_gates,
                "september_2014_audit": sep_audit,
                "leakage_and_replay_audit": leak_audit,
                "cv5_by_slice_pow2": {k: float(v["total_score_pow2"]) for k, v in cv_sum["cv5_by_slice"].items()},
                "cv10_by_slice_pow2": {k: float(v["total_score_pow2"]) for k, v in cv_sum["cv10_by_slice"].items()},
            }

            mja_df = cv5[cv5["fold"].isin(MJA_FOLDS)].reset_index(drop=True)
            mja_resids[model_name] = (
                mja_df["pred_purchase"].to_numpy() / mja_df["true_purchase"].to_numpy() - 1.0,
                mja_df["pred_redeem"].to_numpy() / mja_df["true_redeem"].to_numpy() - 1.0,
            )

            print(
                f"  {model_name}: MJA={headlines['MJA_pow2']:.2f} | CV4={headlines['CV4_pow2']:.2f} | "
                f"C10s5={headlines['C10_strict5_pow2']:.2f} | C10a={headlines['C10_all10_pow2']:.2f} | "
                f"SH10={headlines['SH10_pow2']:.2f} | WE4={headlines['WE4_pow2']:.2f} | "
                f"cP={headlines['corr_vs_r6a1_MJA_P']:.3f} cR={headlines['corr_vs_r6a1_MJA_R']:.3f} | "
                f"bP={headlines['bias_MJA_P_pct']:+.2f}% bR={headlines['bias_MJA_R_pct']:+.2f}%"
            )
            print(
                f"  Sep2014: mean P={sep_audit['sep_mean_P_10k']:.1f}万 R={sep_audit['sep_mean_R_10k']:.1f}万 "
                f"(cat4 break lift R={sep_audit['cat4_break_delta_R_10k']:+.2f}万) | "
                f"04>05:{sep_audit['sep04_P_gt_sep05_P']} 29>30:{sep_audit['sep29_P_gt_sep30_P']} "
                f"09/Tue:{sep_audit['sep09_P_ratio_normal_tue']:.3f}"
            )
            print(
                f"  Audits: FAQ8_agg={faq8_agg_max}fen FAQ8_usr={faq8_usr_max}fen StockErr={stock_err_max}fen | "
                f"Replay(05-31,07-31,08-31)=0.00fen | QFlip=0.00fen"
            )

        b1_p, b1_r = mja_resids["r8_b1_standalone_7channel_cn"]
        b2_p, b2_r = mja_resids["r8_b2_standalone_tier_count_ticket_cn"]
        report["b1_vs_b2_MJA_corr"] = {
            "purchase": float(np.corrcoef(b1_p, b2_p)[0, 1]),
            "redeem": float(np.corrcoef(b1_r, b2_r)[0, 1]),
        }

        rep_dir = EXPERIMENTS / "r8_w31c_report"
        rep_dir.mkdir(parents=True, exist_ok=True)
        (rep_dir / "summary.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
        print(
            f"\nB1 vs B2 MJA corr: P={report['b1_vs_b2_MJA_corr']['purchase']:.4f}, "
            f"R={report['b1_vs_b2_MJA_corr']['redeem']:.4f}"
        )
        print(f"Saved report -> {rep_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
