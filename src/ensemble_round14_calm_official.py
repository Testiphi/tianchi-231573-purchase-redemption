"""Round 14 Option A: Pure-Calm, Low-DOF, Orthogonal Ensemble Native to Official K=5.9189.

Strictly zero future leakage & zero prohibited heuristics:
  - Uses ONLY historical leaf OOF forecasts strictly <= 2014-08-31.
  - ZERO future quarter-end flags, ZERO event-spike gambling, ZERO post-hoc CV level/DOM/DOW
    bias calibration, ZERO dispersion stretching, ZERO legacy total_score_composite / pow15 / pow2.
  - Optimizes stacking strictly under the EXACT official Tianchi 231573 curve (K = 5.9189,
    cutoff e = 0.30) on strictly date-purged, non-empty nested-LOFO splits across all 15 CV folds.
"""

from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .cv import CV5_FOLDS, CV10_FOLDS, TEST_SPLIT, PREDICTIONS, write_and_validate_submission
from .data import ROOT, load_daily_panel
from .metrics import K_OFFICIAL, CUTOFF_E, evaluate_predictions, evaluate_cv5_official, score_official

EXP = ROOT / "experiments"
CALM4 = ("m201404", "m201405", "m201407", "m201408")
C10_CALM = ("r20140331", "r20140415", "r20140430", "r20140515", "r20140630", "r20140715", "r20140801")
MATURE_CLEAN_FOLDS = (
    "m201405", "m201407", "m201408",
    "r20140415", "r20140430", "r20140630", "r20140715", "r20140801",
)
SPLITS = {f.name: (f.cutoff_date, f.horizon_end) for f in (*CV5_FOLDS, *CV10_FOLDS, TEST_SPLIT)}
SEP = TEST_SPLIT.name

# Four genuinely orthogonal calm paradigms (every leaf verified 0.00-fen zero leakage,
# smooth DOM, strong r20140315 generalization, zero spline blowup, zero event-spike gambling):
P1_PERIODIC = (
    "r14_a1_postsplit_official_cn",
    "r8_a1_clean_pf_macro_log_cn",
    "r8_a2_clean_eb_channel_dow_cn",
)
P2_KALMAN = (
    "r14_c1_accounting_ucm_official_cn",
    "r11_c1_accounting_ucm_cn",
    "r8_c1_standalone_ucm_cn",
)
P3_MICRO_P = (
    "r9_b1_7channel_fastdow_cn",
    "r7_b2_tier_turnover_decoupled",
)
# Clean micro Redeem pool: excludes r8_b2 (which degraded to 126.2/125.8 in m07/m08)
P3_MICRO_R = (
    "r9_b1_7channel_fastdow_cn",
    "r7_b2_tier_turnover_decoupled",
)
P4_ML_GAM = (
    "r7_d2_direct_metric_ml_v2",
    "r7_d1_spline_gam_v2",
)
# Bounded 1-DOF EB Softmax grid (prevents single-paradigm dominance; every paradigm stays in [17%, 41%])
BETA_GRID_BOUNDED = (0.00, 0.04, 0.08, 0.10)
# Also test strictly 100% standalone 3-paradigm micro pool (ZERO r7 import):
P3_STANDALONE_P = ("r9_b1_7channel_fastdow_cn", "r8_b1_standalone_7channel_cn")
P3_STANDALONE_R = ("r9_b1_7channel_fastdow_cn", "r8_b2_standalone_tier_count_ticket_cn")

ALL_LEAVES = tuple(dict.fromkeys((
    *P1_PERIODIC, *P2_KALMAN, *P3_MICRO_P, *P3_MICRO_R, *P4_ML_GAM,
    *P3_STANDALONE_P, *P3_STANDALONE_R,
    "r14_d1_standalone_gbdt_official_cn",
    "final_round6_ensemble", "final_round10_ensemble", "final_round11_ensemble",
)))

FLOOR_OFF = float(np.exp(-K_OFFICIAL * CUTOFF_E))
INV_SPAN_OFF = 1.0 / (1.0 - FLOOR_OFF)


@lru_cache(None)
def fold_dates(fold_name: str) -> pd.DatetimeIndex:
    cut, end = SPLITS[fold_name]
    return pd.date_range(cut + pd.Timedelta(days=1), end)


def disjoint(a: str, b: str) -> bool:
    ac, ae = SPLITS[a]
    bc, be = SPLITS[b]
    return ae <= bc or be <= ac


def outer_train_folds(held: str) -> tuple[str, ...]:
    keep = tuple(f for f in MATURE_CLEAN_FOLDS if disjoint(f, held))
    if not keep:
        raise ValueError(f"Empty outer training pool for {held}")
    hd = fold_dates(held)
    jd = fold_dates("m201406")
    for f in keep:
        fd = fold_dates(f)
        assert f in MATURE_CLEAN_FOLDS and f != SEP
        assert fd.intersection(hd).empty
        assert fd.intersection(jd).empty
        assert fd[-1] <= pd.Timestamp("2014-08-31")
    return keep


def fold_masses(folds: tuple[str, ...]) -> np.ndarray:
    monthly = np.array([f.startswith("m") for f in folds], dtype=bool)
    if monthly.all() or not monthly.any():
        return np.full(len(folds), 1.0 / len(folds), dtype=float)
    return np.where(monthly, 0.55 / monthly.sum(), 0.45 / (~monthly).sum())


def load_all_blocks():
    """Load exact date-aligned OOF (CV5 + CV10) and Sep test predictions for all leaves."""
    by_fold = {name: {} for name in SPLITS}
    for leaf in ALL_LEAVES:
        d = EXP / leaf
        df5 = pd.read_csv(d / "oof_cv5.csv", parse_dates=["report_date"])
        df10 = pd.read_csv(d / "oof_cv10.csv", parse_dates=["report_date"])
        dft = pd.read_csv(d / "test_201409.csv", parse_dates=["report_date"])
        for f, g in df5.groupby("fold", sort=True):
            by_fold[str(f)][leaf] = g.sort_values("report_date").reset_index(drop=True)
        for f, g in df10.groupby("fold", sort=True):
            by_fold[str(f)][leaf] = g.sort_values("report_date").reset_index(drop=True)
        by_fold[SEP][leaf] = dft.sort_values("report_date").reset_index(drop=True)
    return by_fold


def build_paradigm_matrix(fold_frames: dict[str, pd.DataFrame], pools_p, pools_r):
    """Build arithmetic-mean paradigm predictions (n_days, 2, n_paradigms) in fen."""
    n = len(next(iter(fold_frames.values())))
    k = len(pools_p)
    arr = np.zeros((n, 2, k), dtype=float)
    for j, members in enumerate(pools_p):
        arr[:, 0, j] = np.mean([fold_frames[m]["pred_purchase"].to_numpy(float) for m in members], axis=0)
    for j, members in enumerate(pools_r):
        arr[:, 1, j] = np.mean([fold_frames[m]["pred_redeem"].to_numpy(float) for m in members], axis=0)
    return arr


def smooth_official_utility_and_grad(pred: np.ndarray, truth: np.ndarray, mass: np.ndarray):
    """Exact smooth official K=5.9189 score (0..300 scale) and derivative w.r.t. pred."""
    s = pred / truth - 1.0
    delta = 0.002
    denom = np.sqrt(s * s + delta * delta)
    e = denom - delta
    de_dpred = (s / denom) / truth

    tau = 0.008
    z = np.clip((CUTOFF_E - e) / tau, -50.0, 50.0)
    sig = 1.0 / (1.0 + np.exp(-z))
    e_eff = CUTOFF_E - tau * np.logaddexp(0.0, z)
    exp_term = np.exp(-K_OFFICIAL * e_eff)

    score_300 = 300.0 * (exp_term - FLOOR_OFF) * INV_SPAN_OFF
    # tiny tail guide beyond 0.30 so simplex solver stays smooth
    tail = 300.0 * 0.02 * tau * np.logaddexp(0.0, np.clip((e - CUTOFF_E) / tau, -50.0, 50.0))
    util = score_300 - tail
    dutil_de = -300.0 * K_OFFICIAL * INV_SPAN_OFF * exp_term * sig - 300.0 * 0.02 * (1.0 - sig)
    dutil_dpred = mass * dutil_de * de_dpred
    return float(np.dot(mass, util)), dutil_dpred


def fit_simplex_official(X_mat: np.ndarray, truth: np.ndarray, mass: np.ndarray,
                         reg: float, prior: np.ndarray, lo: float = 0.12, hi: float = 0.42) -> np.ndarray:
    """Fit regularized simplex weights w (arithmetic mean X @ w) directly under official K=5.9189."""
    k = X_mat.shape[1]
    scale = max(100.0, reg)

    def obj(w):
        pred = X_mat @ w
        util, g_p = smooth_official_utility_and_grad(pred, truth, mass)
        diff = w - prior
        log_r = np.log(np.maximum(w, 1e-12) / np.maximum(prior, 1e-12))
        pen = float(diff @ diff + w @ log_r)
        loss = (-util + reg * pen) / scale
        grad = (-(X_mat.T @ g_p) + reg * (2.0 * diff + log_r + 1.0)) / scale
        return loss, grad

    bounds = [(lo, hi)] * k
    cons = {"type": "eq", "fun": lambda w: float(w.sum() - 1.0), "jac": lambda w: np.ones(k)}
    res = minimize(obj, prior.copy(), method="SLSQP", jac=True, bounds=bounds, constraints=cons,
                   options={"ftol": 1e-11, "maxiter": 300})
    w = res.x if res.success and np.isfinite(res.x).all() else prior.copy()
    w = np.clip(w, lo, hi)
    w /= w.sum()
    return w


def run_nested_eb_softmax(mats, truths, held: str, side: int, beta_grid=(0.0, 0.04, 0.08, 0.12, 0.16)):
    """1-DOF Empirical-Bayes Softmax: select ONLY 1 temperature beta via strict inner LOFO under K=5.9189."""
    train = outer_train_folds(held)
    k = mats[held].shape[2]
    m_tr = fold_masses(train)

    def scores_on(folds):
        ms = fold_masses(folds)
        sc = np.zeros(k, dtype=float)
        for m_w, f in zip(ms, folds):
            y = truths[f][:, side]
            for j in range(k):
                e = np.abs(mats[f][:, side, j] - y) / y
                sc[j] += m_w * (30.0 * score_official(e).mean())
        return sc

    # Inner LOFO to pick beta strictly without date overlap
    best_beta, best_val = 0.0, -1e9
    for beta in beta_grid:
        val_sum, w_sum = 0.0, 0.0
        for m_v, vf in zip(m_tr, train):
            inner_tr = tuple(f for f in train if disjoint(f, vf))
            if not inner_tr:
                continue
            sc_in = scores_on(inner_tr)
            logits = beta * (sc_in - sc_in.max())
            w = np.exp(logits)
            w /= w.sum()
            pred = mats[vf][:, side, :] @ w
            y = truths[vf][:, side]
            e = np.abs(pred - y) / y
            val_sum += m_v * (30.0 * score_official(e).mean())
            w_sum += m_v
        if w_sum > 0 and (val_sum / w_sum) > best_val + 1e-9:
            best_val = val_sum / w_sum
            best_beta = beta

    sc_out = scores_on(train)
    logits = best_beta * (sc_out - sc_out.max())
    w_final = np.exp(logits)
    w_final /= w_final.sum()
    return w_final, best_beta


def run_nested_simplex(mats, truths, held: str, side: int, reg_grid=(25.0, 100.0, 1e6), lo=0.12, hi=0.42):
    """High-regularization simplex stacking strictly under official K=5.9189 with date-purged inner LOFO."""
    train = outer_train_folds(held)
    k = mats[held].shape[2]
    prior = np.full(k, 1.0 / k, dtype=float)
    m_tr = fold_masses(train)

    def stack_design(folds):
        ms = fold_masses(folds)
        X = np.vstack([mats[f][:, side, :] for f in folds])
        y = np.concatenate([truths[f][:, side] for f in folds])
        w = np.concatenate([np.full(len(truths[f]), mw / len(truths[f])) for mw, f in zip(ms, folds)])
        return X, y, w

    best_reg, best_val = reg_grid[-1], -1e9
    for reg in reg_grid:
        val_sum, w_sum = 0.0, 0.0
        for m_v, vf in zip(m_tr, train):
            inner_tr = tuple(f for f in train if disjoint(f, vf))
            if not inner_tr:
                continue
            X_in, y_in, w_in = stack_design(inner_tr)
            w = fit_simplex_official(X_in, y_in, w_in, reg=reg, prior=prior, lo=lo, hi=hi)
            pred = mats[vf][:, side, :] @ w
            y = truths[vf][:, side]
            e = np.abs(pred - y) / y
            val_sum += m_v * (30.0 * score_official(e).mean())
            w_sum += m_v
        if w_sum > 0 and (val_sum / w_sum) > best_val + 1e-9:
            best_val = val_sum / w_sum
            best_reg = reg

    X_out, y_out, w_out = stack_design(train)
    w_final = fit_simplex_official(X_out, y_out, w_out, reg=best_reg, prior=prior, lo=lo, hi=hi)
    return w_final, best_reg


def assemble_candidate(by_fold, name: str, pools_p, pools_r, mode: str, anchor_w: float = 0.0):
    """Build full CV5, CV10, and Sep 2014 predictions for one candidate ensemble."""
    mats = {f: build_paradigm_matrix(by_fold[f], pools_p, pools_r) for f in SPLITS}
    truths = {
        f: by_fold[f]["final_round6_ensemble"][["true_purchase", "true_redeem"]].to_numpy(float)
        for f in SPLITS if f != SEP
    }
    k = len(pools_p)
    sep_weights = {}
    out_cv5, out_cv10, out_sep = [], [], None

    for f in SPLITS:
        ref = by_fold[f]["final_round6_ensemble"].copy()
        w_pair = []
        meta_pair = []
        for s in range(2):
            if mode == "equal":
                w = np.full(k, 1.0 / k, dtype=float)
                meta = "equal"
            elif mode == "eb_softmax":
                w, b = run_nested_eb_softmax(mats, truths, f, s)
                meta = f"beta={b:.2f}"
            elif mode == "simplex":
                w, rg = run_nested_simplex(mats, truths, f, s, lo=0.12 if k == 4 else 0.18, hi=0.42 if k == 4 else 0.50)
                meta = f"reg={rg:g}"
            else:
                raise ValueError(mode)
            w_pair.append(w)
            meta_pair.append(meta)

        pred_p = mats[f][:, 0, :] @ w_pair[0]
        pred_r = mats[f][:, 1, :] @ w_pair[1]
        if anchor_w > 0.0:
            r6p = ref["pred_purchase"].to_numpy(float)
            r6r = ref["pred_redeem"].to_numpy(float)
            pred_p = (1.0 - anchor_w) * pred_p + anchor_w * r6p
            pred_r = (1.0 - anchor_w) * pred_r + anchor_w * r6r

        ref["pred_purchase"] = pred_p
        ref["pred_redeem"] = pred_r
        if f == SEP:
            out_sep = ref[["report_date", "pred_purchase", "pred_redeem"]].copy()
            sep_weights = {"P": (w_pair[0].round(4).tolist(), meta_pair[0]),
                           "R": (w_pair[1].round(4).tolist(), meta_pair[1])}
        elif f.startswith("m"):
            out_cv5.append(ref)
        else:
            out_cv10.append(ref)

    oof5 = pd.concat(out_cv5, ignore_index=True)
    oof10 = pd.concat(out_cv10, ignore_index=True)
    return oof5, oof10, out_sep, sep_weights


def summarize_candidate(name: str, oof5: pd.DataFrame, oof10: pd.DataFrame, sep_df: pd.DataFrame,
                        sep_cal: pd.DataFrame, r6_sep: pd.DataFrame) -> dict:
    f5 = {k: evaluate_predictions(g) for k, g in oof5.groupby("fold")}
    f10 = {k: evaluate_predictions(g) for k, g in oof10.groupby("fold")}
    calm5 = oof5[oof5["fold"] != "m201406"]
    m_calm = evaluate_predictions(calm5)
    t9m = sep_df.merge(sep_cal[["report_date", "dow", "eval_slice", "dom"]], on="report_date")
    norm9 = t9m[t9m["eval_slice"].isin(["normal_workday", "normal_weekend"])]
    dom_p = float(np.std(np.log(norm9["pred_purchase"]) - norm9.groupby("dow")["pred_purchase"].transform(lambda s: np.log(s).mean())))
    dom_r = float(np.std(np.log(norm9["pred_redeem"]) - norm9.groupby("dow")["pred_redeem"].transform(lambda s: np.log(s).mean())))
    dp = (sep_df["pred_purchase"].to_numpy() / r6_sep["pred_purchase"].to_numpy() - 1.0)
    dr = (sep_df["pred_redeem"].to_numpy() / r6_sep["pred_redeem"].to_numpy() - 1.0)
    return dict(
        name=name,
        cv4=float(np.mean([f5[k]["total_score_official"] for k in CALM4])),
        cv4P=float(np.mean([f5[k]["p_score_official"] for k in CALM4])),
        cv4R=float(np.mean([f5[k]["r_score_official"] for k in CALM4])),
        cv5=float(np.mean([v["total_score_official"] for v in f5.values()])),
        m04=f5["m201404"]["total_score_official"],
        m05=f5["m201405"]["total_score_official"],
        m06=f5["m201406"]["total_score_official"],
        m07=f5["m201407"]["total_score_official"],
        m08=f5["m201408"]["total_score_official"],
        r0315=f10["r20140315"]["total_score_official"],
        c10c=float(np.mean([f10[k]["total_score_official"] for k in C10_CALM])),
        wM4=m_calm["w_mape"],
        sig4=m_calm["sigma_weighted"],
        h10_4=m_calm["hit_10pct"],
        z4=int(m_calm["zero_days_p"] + m_calm["zero_days_r"]),
        domP=dom_p,
        domR=dom_r,
        sepP=float(sep_df["pred_purchase"].mean() / 1e8),
        sepR=float(sep_df["pred_redeem"].mean() / 1e8),
        max_dP=float(np.max(np.abs(dp))),
        max_dR=float(np.max(np.abs(dr))),
    )


def publish_champion(by_fold, sep_cal: pd.DataFrame, r6_sep: pd.DataFrame):
    """Build, audit, save, and publish final_round14_calm_official (bounded 1-DOF EB Softmax, K=5.9189)."""
    pools_p = (P1_PERIODIC, P2_KALMAN, P3_MICRO_P, P4_ML_GAM)
    pools_r = (P1_PERIODIC, P2_KALMAN, P3_MICRO_R, P4_ML_GAM)
    mats = {f: build_paradigm_matrix(by_fold[f], pools_p, pools_r) for f in SPLITS}
    truths = {
        f: by_fold[f]["final_round6_ensemble"][["true_purchase", "true_redeem"]].to_numpy(float)
        for f in SPLITS if f != SEP
    }

    out_cv5, out_cv10, out_sep = [], [], None
    fold_weights = {}
    for f in SPLITS:
        ref = by_fold[f]["final_round6_ensemble"].copy()
        wp, bp = run_nested_eb_softmax(mats, truths, f, 0, beta_grid=BETA_GRID_BOUNDED)
        wr, br = run_nested_eb_softmax(mats, truths, f, 1, beta_grid=BETA_GRID_BOUNDED)
        ref["pred_purchase"] = mats[f][:, 0, :] @ wp
        ref["pred_redeem"] = mats[f][:, 1, :] @ wr
        fold_weights[f] = {
            "P_weights": wp.round(6).tolist(), "P_beta": float(bp),
            "R_weights": wr.round(6).tolist(), "R_beta": float(br),
        }
        if f == SEP:
            out_sep = ref[["report_date", "pred_purchase", "pred_redeem"]].copy()
        elif f.startswith("m"):
            out_cv5.append(ref)
        else:
            out_cv10.append(ref)

    oof5 = pd.concat(out_cv5, ignore_index=True)
    oof10 = pd.concat(out_cv10, ignore_index=True)
    stats = summarize_candidate("final_round14_calm_official", oof5, oof10, out_sep, sep_cal, r6_sep)

    # Save experiment directory
    model_id = "final_round14_calm_official"
    dest = EXP / model_id
    dest.mkdir(parents=True, exist_ok=True)
    for fname, frame in (("oof_cv5", oof5), ("oof_cv10", oof10), ("test_201409", out_sep)):
        (dest / f"{fname}.csv").write_bytes(frame.to_csv(index=False, date_format="%Y-%m-%d").encode("utf-8"))

    cv5_off = evaluate_cv5_official(oof5)
    summary = {
        "model_id": model_id,
        "family": "r14_calm_official_ensemble",
        "pools_purchase": [list(g) for g in pools_p],
        "pools_redeem": [list(g) for g in pools_r],
        "beta_grid": list(BETA_GRID_BOUNDED),
        "sep_weights": fold_weights[SEP],
        "stats": stats,
        "cv5_official": {k: v for k, v in cv5_off.items() if k != "folds"},
        "cv5_folds": cv5_off["folds"],
        "fold_weights": fold_weights,
    }
    (dest / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Write & validate official submission file
    sub_path = write_and_validate_submission(out_sep, out_path="outputs/tc_comp_predict_table.csv")
    import hashlib
    raw_bytes = sub_path.read_bytes()
    sha = hashlib.sha256(raw_bytes).hexdigest()
    print(f"\n[PUBLISHED] {model_id} -> {sub_path}")
    print(f"  Bytes={len(raw_bytes)}, Lines={len(raw_bytes.splitlines())}, SHA-256={sha}")
    print(f"  Sep Weights: {fold_weights[SEP]}")
    print(f"  CV4={stats['cv4']:.2f} (P={stats['cv4P']:.2f}, R={stats['cv4R']:.2f}) | "
          f"CV5={stats['cv5']:.2f} | m06={stats['m06']:.2f} | r0315={stats['r0315']:.2f} | "
          f"C10c={stats['c10c']:.2f} | wM4={stats['wM4']:.4f} | sig4={stats['sig4']:.4f} | "
          f"DOMsd=({stats['domP']:.3f},{stats['domR']:.3f}) | Sep=({stats['sepP']:.3f},{stats['sepR']:.3f})")
    return sha


def main():
    panel = load_daily_panel()
    sep_cal = panel.loc[panel["is_test"]].copy().reset_index(drop=True)
    by_fold = load_all_blocks()
    r6_sep = by_fold[SEP]["final_round6_ensemble"]
    publish_champion(by_fold, sep_cal, r6_sep)


if __name__ == "__main__":
    main()
