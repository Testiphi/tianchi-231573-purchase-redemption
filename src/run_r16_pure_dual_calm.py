"""Round 16 (Pure-Internal Control): 50/50 Dual-Champion Calm Blend (ZERO September External Data).

Strictly compliant with official Tianchi 231573 FAQ #4/#20 and zero-leakage hard constraints:
  - Uses ONLY historical data strictly <= 2014-08-31 (ZERO September SHIBOR, ZERO September yields,
    ZERO September external news/market series).
  - Exact Stage 1 of Round 15 (131.1982): equal 50/50 arithmetic blend of our two genuinely
    independent, top pure-internal calm champions:
      * final_round6_ensemble       (online #1: 131.2300)
      * final_round14_calm_official (online #3: 130.5052)
  - 0 additional fitted parameters / 0 CV weight tuning: serves as both the cleanest strictly
    FAQ-compliant pure-internal candidate and an exact 1-variable control against Round 15
    (isolating the online effect of the Stage 2 T-1 interbank spread overlay).
"""

from __future__ import annotations

import hashlib
import json
import numpy as np
import pandas as pd

from .cv import CV5_FOLDS, CV10_FOLDS, write_and_validate_submission
from .data import ROOT, load_daily_panel
from .metrics import evaluate_predictions, evaluate_cv5_official

EXP = ROOT / "experiments"
CALM4 = ("m201404", "m201405", "m201407", "m201408")
C10_CALM = ("r20140331", "r20140415", "r20140430", "r20140515", "r20140630", "r20140715", "r20140801")
W_R6 = 0.50
W_R14 = 0.50


def load_model_outputs(model_id: str):
    d = EXP / model_id
    return (
        pd.read_csv(d / "oof_cv5.csv", parse_dates=["report_date"]),
        pd.read_csv(d / "oof_cv10.csv", parse_dates=["report_date"]),
        pd.read_csv(d / "test_201409.csv", parse_dates=["report_date"]),
    )


def blend_pair(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    assert (a["report_date"].to_numpy() == b["report_date"].to_numpy()).all()
    if "fold" in a.columns:
        assert (a["fold"].to_numpy() == b["fold"].to_numpy()).all()
    out = b.copy()
    out["pred_purchase"] = W_R6 * a["pred_purchase"].to_numpy(float) + W_R14 * b["pred_purchase"].to_numpy(float)
    out["pred_redeem"] = W_R6 * a["pred_redeem"].to_numpy(float) + W_R14 * b["pred_redeem"].to_numpy(float)
    return out


def main():
    panel = load_daily_panel()
    sep_cal = panel.loc[panel["is_test"]].copy().reset_index(drop=True)

    r6_5, r6_10, r6_t = load_model_outputs("final_round6_ensemble")
    r14_5, r14_10, r14_t = load_model_outputs("final_round14_calm_official")

    oof5 = blend_pair(r6_5, r14_5)
    oof10 = blend_pair(r6_10, r14_10)
    test_sep = blend_pair(r6_t, r14_t)

    # Evaluate full 15-fold official K=5.9189 metrics
    cv5_off = evaluate_cv5_official(oof5)
    f5 = cv5_off["folds"]
    f10 = {k: evaluate_predictions(g) for k, g in oof10.groupby("fold")}
    calm5 = oof5[oof5["fold"] != "m201406"]
    m_calm = evaluate_predictions(calm5)

    cv4 = float(np.mean([f5[k]["total_score_official"] for k in CALM4]))
    cv4_p = float(np.mean([f5[k]["p_score_official"] for k in CALM4]))
    cv4_r = float(np.mean([f5[k]["r_score_official"] for k in CALM4]))
    cv5 = float(cv5_off["cv5_mean_official"])
    r0315 = float(f10["r20140315"]["total_score_official"])
    c10c = float(np.mean([f10[k]["total_score_official"] for k in C10_CALM]))

    t9m = test_sep.merge(sep_cal[["report_date", "dow", "eval_slice"]], on="report_date")
    norm9 = t9m[t9m["eval_slice"].isin(["normal_workday", "normal_weekend"])]
    dom_p = float(np.std(np.log(norm9["pred_purchase"]) - norm9.groupby("dow")["pred_purchase"].transform(lambda s: np.log(s).mean())))
    dom_r = float(np.std(np.log(norm9["pred_redeem"]) - norm9.groupby("dow")["pred_redeem"].transform(lambda s: np.log(s).mean())))

    # Save experiment archive
    model_id = "final_round16_pure_dual_calm"
    dest = EXP / model_id
    dest.mkdir(parents=True, exist_ok=True)
    for fname, frame in (("oof_cv5", oof5), ("oof_cv10", oof10), ("test_201409", test_sep)):
        (dest / f"{fname}.csv").write_bytes(frame.to_csv(index=False, date_format="%Y-%m-%d").encode("utf-8"))

    summary = {
        "model_id": model_id,
        "family": "r16_pure_internal_dual_calm",
        "external_sep_data_used": False,
        "weights": {"final_round6_ensemble": W_R6, "final_round14_calm_official": W_R14},
        "metrics": {
            "cv4_calm": cv4,
            "cv4_p": cv4_p,
            "cv4_r": cv4_r,
            "cv5_mean": cv5,
            "m04": float(f5["m201404"]["total_score_official"]),
            "m05": float(f5["m201405"]["total_score_official"]),
            "m06": float(f5["m201406"]["total_score_official"]),
            "m07": float(f5["m201407"]["total_score_official"]),
            "m08": float(f5["m201408"]["total_score_official"]),
            "r20140315": r0315,
            "cv10_calm": c10c,
            "w_mape_calm4": float(m_calm["w_mape"]),
            "sigma_calm4": float(m_calm["sigma_weighted"]),
            "dom_sd_p": dom_p,
            "dom_sd_r": dom_r,
            "sep_mean_p_1e8": float(test_sep["pred_purchase"].mean() / 1e8),
            "sep_mean_r_1e8": float(test_sep["pred_redeem"].mean() / 1e8),
        },
        "cv5_folds": f5,
    }
    (dest / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Publish & validate official submission file
    sub_path = write_and_validate_submission(test_sep, out_path="outputs/tc_comp_predict_table.csv")
    raw_bytes = sub_path.read_bytes()
    sha = hashlib.sha256(raw_bytes).hexdigest()
    print(f"\n[PUBLISHED] {model_id} -> {sub_path}")
    print(f"  Bytes={len(raw_bytes)}, Lines={len(raw_bytes.splitlines())}, SHA-256={sha}")
    print(f"  CV4={cv4:.2f} (P={cv4_p:.2f}, R={cv4_r:.2f}) | CV5={cv5:.2f} | "
          f"m06={f5['m201406']['total_score_official']:.2f} | r0315={r0315:.2f} | C10c={c10c:.2f} | "
          f"wM4={m_calm['w_mape']:.4f} | sig4={m_calm['sigma_weighted']:.4f} | "
          f"DOMsd=({dom_p:.3f},{dom_r:.3f}) | "
          f"Sep=({test_sep['pred_purchase'].mean()/1e8:.3f},{test_sep['pred_redeem'].mean()/1e8:.3f})")


if __name__ == "__main__":
    main()
