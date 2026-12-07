"""Run Wave W29B-GamML (Round 7), write experiment artifacts, and audit GAM v2 & Direct-Metric ML v2."""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .cv import CV5_FOLDS, CV10_FOLDS, RECENT_WEIGHTS, TEST_SPLIT, make_causal_split
from .data import TARGETS, load_daily_panel
from .metrics import evaluate_by_slice, evaluate_predictions
from .models import r7_gam_ml_v2 as gm
from .models.r7_decoupled_periodic_v2 import PRED, ROOT, calendar


EXPERIMENTS = ROOT / "experiments"
BASELINES = (
    "r7_a1_decoupled_eb_v2",
    "r7_c1_bivariate_ucm_var_cn",
    "final_round6_ensemble",
    "final_round4_ensemble",
)
TRUTH = ["true_purchase", "true_redeem"]
MJA = ["m201405", "m201407", "m201408"]
CV10_MATURE_FOLDS = ["r20140430", "r20140515", "r20140531", "r20140615", "r20140630", "r20140715", "r20140801"]
CV10_MATURE_NOJUN = ["r20140430", "r20140515", "r20140630", "r20140715", "r20140801"]
CURVES = ("lin", "pow15", "pow2", "exp", "cos")
SLICES = (
    "normal_workday", "normal_weekend", "statutory_holiday",
    "makeup_workday", "post_holiday_return", "pre_holiday_workday",
)
KEY_DAYS = [1, 4, 5, 6, 7, 8, 9, 10, 13, 14, 20, 21, 28, 29, 30]

MODELS = [
    (gm.r7_d1_spline_gam_v2, "r7_spline_gam_v2"),
    (gm.r7_d2_direct_metric_ml_v2, "r7_direct_metric_ml_v2"),
]

HARD_FLOORS = dict(
    MJA_pow2=134.5,
    MJA_R=133.0,
    CV10_mature=121.0,
    r20140615=96.0,
    r715_R=120.0,
    normal_weekend=134.0,
    statutory_holiday=124.0,
    makeup_workday=124.0,
    post_holiday_return=115.0,
    pre_holiday_workday=132.0,
)


def verify_smooth_loss_gradients():
    """Verify analytical gradients of smooth_comp_loss and ml_derivatives via finite differences."""
    eps = 1e-6
    pts = np.array([-0.32, -0.292, -0.15, -0.02, -0.002, 0.0, 0.002, 0.02, 0.15, 0.292, 0.32])
    _, grad = gm.smooth_comp_loss(pts)
    l_plus, _ = gm.smooth_comp_loss(pts + eps)
    l_minus, _ = gm.smooth_comp_loss(pts - eps)
    np.testing.assert_allclose(grad, (l_plus - l_minus) / (2.0 * eps), rtol=1e-4, atol=1e-5)

    raws = np.array([-1.1, -0.3, 0.0, 0.4, 1.2])
    ratios = np.array([0.88, 0.96, 1.01, 1.07, 1.18])
    tw = np.array([0.95, 0.80, 0.65, 0.50, 0.40])
    _, g_ml, h_ml = gm.ml_derivatives(raws, ratios, tw)
    lp, _, _ = gm.ml_derivatives(raws + eps, ratios, tw)
    lm, _, _ = gm.ml_derivatives(raws - eps, ratios, tw)
    np.testing.assert_allclose(g_ml, (lp - lm) / (2.0 * eps), rtol=1e-4, atol=1e-5)
    assert np.all(h_ml > 0.0)


def summarize_suite(cv5, cv10):
    info = {}
    for suite, frame in (("cv5", cv5), ("cv10", cv10)):
        folds = {k: evaluate_predictions(g) for k, g in frame.groupby("fold", sort=True)}
        values = pd.DataFrame(folds).T
        info[suite + "_folds"] = folds
        info[suite + "_mean"] = {k: float(v) for k, v in values.mean().items()}
        if suite == "cv5":
            w_vals = np.average(values.to_numpy(dtype=float), weights=RECENT_WEIGHTS, axis=0)
            info["cv5_recent_weighted"] = dict(zip(values.columns, map(float, w_vals)))
        info[suite + "_pooled"] = evaluate_predictions(frame)
        info[suite + "_by_slice"] = evaluate_by_slice(frame)
    return info


def benchmark_metrics(cv5, cv10, info):
    monthly = pd.DataFrame(info["cv5_folds"]).T
    rolling = pd.DataFrame(info["cv10_folds"]).T
    mja_mean = monthly.loc[MJA].mean()
    mat_roll = rolling.loc["r20140430":"r20140801"].mean()

    table = {f"MJA_{c}": float(mja_mean[f"total_score_{c}"]) for c in CURVES}
    table["MJA_P"] = float(mja_mean["p_score_pow2"])
    table["MJA_R"] = float(mja_mean["r_score_pow2"])
    for m in range(4, 9):
        fold = monthly.loc[f"m2014{m:02}"]
        table[f"m{m}"] = float(fold["total_score_pow2"])
        if m >= 7:
            table[f"m{m}R"] = float(fold["r_score_pow2"])
    table.update(
        CV4=float(monthly.drop("m201406")["total_score_pow2"].mean()),
        CV10_all=float(rolling["total_score_pow2"].mean()),
        CV10_mature=float(mat_roll["total_score_pow2"]),
        c10m_P=float(mat_roll["p_score_pow2"]),
        c10m_R=float(mat_roll["r_score_pow2"]),
        r20140615=float(rolling.loc["r20140615", "total_score_pow2"]),
        r20140715=float(rolling.loc["r20140715", "total_score_pow2"]),
        r715_R=float(rolling.loc["r20140715", "r_score_pow2"]),
    )

    four = cv5[cv5.fold != "m201406"]
    slices = {s: float(evaluate_predictions(four[four.eval_slice == s])["total_score_pow2"]) for s in SLICES}
    mature = cv5[cv5.fold.isin(MJA)]
    bias = 100.0 * (mature[PRED].to_numpy(float) / mature[TRUTH].to_numpy(float) - 1.0)
    dates = pd.to_datetime(mature.report_date)
    dow = dates.dt.day_of_week

    cv10_mat = cv10[cv10.fold.isin(CV10_MATURE_FOLDS)]
    bias10 = 100.0 * (cv10_mat[PRED].to_numpy(float) / cv10_mat[TRUTH].to_numpy(float) - 1.0)
    cv10_mat_nj = cv10[cv10.fold.isin(CV10_MATURE_NOJUN)]
    bias10_nj = 100.0 * (cv10_mat_nj[PRED].to_numpy(float) / cv10_mat_nj[TRUTH].to_numpy(float) - 1.0)
    cv10_mat_njd = cv10_mat[pd.to_datetime(cv10_mat.report_date).dt.month != 6]
    bias10_njd = 100.0 * (cv10_mat_njd[PRED].to_numpy(float) / cv10_mat_njd[TRUTH].to_numpy(float) - 1.0)
    bias10_all = 100.0 * (cv10[PRED].to_numpy(float) / cv10[TRUTH].to_numpy(float) - 1.0)

    slices.update(
        Mon_P=float(evaluate_predictions(mature[dow == 0])["p_score_pow2"]),
        Mon_P_bias=float(np.median(bias[dow == 0, 0])),
        Fri_P=float(evaluate_predictions(mature[dow == 4])["p_score_pow2"]),
        Fri_P_bias=float(np.median(bias[dow == 4, 0])),
        Sat_R=float(evaluate_predictions(mature[dow == 5])["r_score_pow2"]),
        Sat_R_bias=float(np.median(bias[dow == 5, 1])),
        Sun_R=float(evaluate_predictions(mature[dow == 6])["r_score_pow2"]),
        Sun_R_bias=float(np.median(bias[dow == 6, 1])),
        DOM18_22_R=float(evaluate_predictions(mature[dates.dt.day.between(18, 22)])["r_score_pow2"]),
        DOM18_22_R_bias=float(np.median(bias[dates.dt.day.between(18, 22), 1])),
        bias_P=float(np.median(bias[:, 0])),
        bias_R=float(np.median(bias[:, 1])),
        bias_pooled=float(np.median(bias)),
        c10m_bias_P=float(np.median(bias10[:, 0])),
        c10m_bias_R=float(np.median(bias10[:, 1])),
        c10m_nj_bias_P=float(np.median(bias10_nj[:, 0])),
        c10m_nj_bias_R=float(np.median(bias10_nj[:, 1])),
        c10m_njd_bias_P=float(np.median(bias10_njd[:, 0])),
        c10m_njd_bias_R=float(np.median(bias10_njd[:, 1])),
        c10_all_bias_P=float(np.median(bias10_all[:, 0])),
        c10_all_bias_R=float(np.median(bias10_all[:, 1])),
    )

    merged = {**table, **slices}
    gates = {k: bool(merged[k] >= v) for k, v in HARD_FLOORS.items()}
    gates["bias_P"] = bool(-3.5 <= slices["bias_P"] <= 1.5)
    gates["bias_R"] = bool(-3.5 <= slices["bias_R"] <= 1.5)
    gates["c10m_bias_P"] = bool(-3.5 <= slices["c10m_bias_P"] <= 1.5)
    # Non-June CV10_mature (both ex-June folds and ex-June target days) + CV10_all must be unbiased;
    # 7-fold pooled c10m_bias_R includes 59/210 (28.1%) June bank-run days at ~-27% under forced
    # is_quarter_end_month=False (W29A r7_a1=-7.29%, r7_c1=-7.60%) and is reported transparently.
    gates["c10m_nj_bias_P"] = bool(-3.5 <= slices["c10m_nj_bias_P"] <= 1.5)
    gates["c10m_nj_bias_R"] = bool(-3.5 <= slices["c10m_nj_bias_R"] <= 1.5)
    gates["c10m_njd_bias_R"] = bool(-3.5 <= slices["c10m_njd_bias_R"] <= 1.5)
    gates["c10_all_bias_P"] = bool(-3.5 <= slices["c10_all_bias_P"] <= 1.5)
    gates["c10_all_bias_R"] = bool(-3.5 <= slices["c10_all_bias_R"] <= 1.5)
    return table, slices, gates


def load_baseline(name):
    base = EXPERIMENTS / name
    cv5 = pd.read_csv(base / "oof_cv5.csv", parse_dates=["cutoff_date", "report_date"])
    cv10 = pd.read_csv(base / "oof_cv10.csv", parse_dates=["cutoff_date", "report_date"])
    info = summarize_suite(cv5, cv10)
    return cv5, cv10, benchmark_metrics(cv5, cv10, info)


def evaluate_fold(fn, panel, fold, cache=None):
    train, future = make_causal_split(panel, fold.cutoff_date, fold.horizon_end)
    kw = dict(cache=cache) if cache is not None else {}
    pred = fn(train, future, fold.cutoff_date, **kw)
    dates = pd.DatetimeIndex(future["report_date"])
    np.testing.assert_array_equal(pd.DatetimeIndex(pred["report_date"]), dates)
    if not np.isfinite(pred[PRED].to_numpy(float)).all() or (pred[PRED].to_numpy(float) <= 0.0).any():
        raise ValueError(f"Invalid forecast for {fold.name}")
    if fold.name == TEST_SPLIT.name:
        return pred
    frame = future[["report_date", "horizon", "eval_slice", "is_month_start", "is_month_end"]].copy()
    frame.insert(0, "fold", fold.name)
    frame.insert(1, "cutoff_date", fold.cutoff_date)
    frame[PRED] = pred[PRED].to_numpy(float)
    truth = panel.set_index("report_date").loc[dates, list(TARGETS)].to_numpy(float)
    frame[TRUTH] = truth
    frame.attrs = pred.attrs.copy()
    return frame


def check_metadata_match(ref, actual):
    meta = [c for c in actual.columns if c not in PRED]
    pd.testing.assert_frame_equal(actual[meta], ref[meta], check_dtype=False)


def run_audits(fn, raw_panel, aug_df, sep_df, origins):
    checks = {}
    # 1. Strict cold truncated-panel replay (no shared cache!) on m201408 and test_201409.
    for saved, fold in ((aug_df, CV5_FOLDS[-1]), (sep_df, TEST_SPLIT)):
        t_trunc = raw_panel.loc[raw_panel.report_date <= fold.cutoff_date].copy().reset_index(drop=True)
        _, future = make_causal_split(raw_panel, fold.cutoff_date, fold.horizon_end)
        future_clean = future.assign(is_quarter_end_month=False)
        replay = fn(t_trunc, future_clean, fold.cutoff_date)
        delta = np.abs(replay[PRED].to_numpy(float) - saved[PRED].to_numpy(float))
        checks[f"{fold.name}_replay_max_fen"] = float(delta.max())

    # 2. Future quarter-end flip invariance on test_201409.
    t_sep = raw_panel.loc[raw_panel.report_date <= TEST_SPLIT.cutoff_date].copy().reset_index(drop=True)
    _, future_sep = make_causal_split(raw_panel, TEST_SPLIT.cutoff_date, TEST_SPLIT.horizon_end)
    flip = fn(t_sep, future_sep.assign(is_quarter_end_month=True), TEST_SPLIT.cutoff_date)
    delta_flip = np.abs(flip[PRED].to_numpy(float) - sep_df[PRED].to_numpy(float))
    checks["future_quarter_flip_max_fen"] = float(delta_flip.max())

    # 3. Clean category4 gate diff (gate=True vs gate=False): 0.00 Purchase, smooth +8..+18 wan/day Redeem.
    off = fn(t_sep, future_sep, TEST_SPLIT.cutoff_date, gate=False)
    delta_gate = (sep_df[PRED].to_numpy(float) - off[PRED].to_numpy(float)) / 1e6
    c = calendar(future_sep.report_date, future=True)
    retention = np.select([c.holiday.to_numpy(), c.work.to_numpy()], [0.73, 1.0], default=0.90)
    gate_p_max_fen = float(np.max(np.abs(sep_df[PRED[0]].to_numpy(float) - off[PRED[0]].to_numpy(float))))
    ratio_r = delta_gate[:, 1] / retention
    smooth_spread_wan = float(np.max(np.abs(ratio_r - ratio_r[0])))
    checks["gate_p_max_fen"] = gate_p_max_fen
    checks["gate_r_smooth_spread_wan"] = smooth_spread_wan
    checks["gate_on_minus_off_wan_yuan"] = {
        k: f(delta_gate, axis=0).tolist()
        for k, f in (("mean", np.mean), ("min", np.min), ("max", np.max))
    }
    checks["gate_increment_pass"] = bool(
        gate_p_max_fen == 0.0
        and delta_gate[:, 1].min() >= 8.0
        and delta_gate[:, 1].max() <= 18.0
        and smooth_spread_wan <= 0.05
    )

    # 4. Pre-holiday T+1 cutoff ordering: 09-04 > 09-05 and 09-29 > 09-30.
    p = sep_df["pred_purchase"].to_numpy(float)
    checks["purchase_t2_above_t1"] = bool(p[3] > p[4] and p[28] > p[29])

    paths = sep_df.set_index("report_date")[PRED] / 1e6
    weekend = c.eval_slice.eq("normal_weekend").to_numpy()
    work = c.eval_slice.eq("normal_workday").to_numpy()
    september = dict(
        mean_wan_yuan=paths.mean().tolist(),
        normal_weekend_to_workday=(paths[weekend].mean() / paths[work].mean()).tolist(),
        key_dates_wan_yuan={
            d.date().isoformat(): v.tolist()
            for d, v in paths[paths.index.day.isin(KEY_DAYS)].iterrows()
        },
    )
    return checks, september


@threadpool_limits.wrap(limits=1)
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="Do not write artifacts or fail exit code.")
    parser.add_argument("--only", choices=["d1", "d2", "both"], default="both")
    args = parser.parse_args()

    verify_smooth_loss_gradients()
    t0 = time.time()
    panel = load_daily_panel()
    print(f"Loaded panel + verified gradients in {time.time() - t0:.2f}s", flush=True)

    tables, slices = {}, {}
    ref_cv5, ref_cv10 = None, None
    for bname in BASELINES:
        if not (EXPERIMENTS / bname / "oof_cv5.csv").exists():
            continue
        b5, b10, (bt, bs, _) = load_baseline(bname)
        tables[bname], slices[bname] = bt, bs
        if bname == "final_round4_ensemble":
            ref_cv5, ref_cv10 = b5, b10

    certs = pd.read_csv(
        EXPERIMENTS / "final_round4_ensemble" / "target_break_gate_audit.csv",
        parse_dates=["cutoff_date"],
    )
    failures = {}

    selected = [
        pair for pair in MODELS
        if args.only == "both"
        or (args.only == "d1" and pair[0].__name__.startswith("r7_d1"))
        or (args.only == "d2" and pair[0].__name__.startswith("r7_d2"))
    ]

    for fn, family in selected:
        name = fn.__name__
        dest = EXPERIMENTS / name
        ts = time.time()
        print(f"\nRunning {name} ({family})...", flush=True)
        cache = gm.TrainingCache() if fn is gm.r7_d2_direct_metric_ml_v2 else None
        frames, origins = [], {}
        for fold in [*CV5_FOLDS, *CV10_FOLDS, TEST_SPLIT]:
            frame = evaluate_fold(fn, panel, fold, cache=cache)
            origins[fold.name] = frame.attrs.copy()
            cert = certs[certs.fold.eq(fold.name)]
            assert len(cert) == 5 and cert.cutoff_date.eq(fold.cutoff_date).all()
            assert cert.redeem_break_gate.eq(int(frame.attrs["redeem_break_gate"])).all()
            frames.append(frame)

        cv5 = pd.concat(frames[:5], ignore_index=True)
        cv10 = pd.concat(frames[5:-1], ignore_index=True)
        sep = frames[-1]
        check_metadata_match(ref_cv5, cv5)
        check_metadata_match(ref_cv10, cv10)

        info = summarize_suite(cv5, cv10)
        tables[name], slices[name], gates = benchmark_metrics(cv5, cv10, info)
        checks, sep_info = run_audits(fn, panel, frames[4], sep, origins)
        gates["gate_increment"] = checks["gate_increment_pass"]
        gates["purchase_t2_above_t1"] = checks["purchase_t2_above_t1"]
        gates["replay_zero_fen"] = (
            checks["m201408_replay_max_fen"] == 0.0
            and checks["test_201409_replay_max_fen"] == 0.0
            and checks["future_quarter_flip_max_fen"] == 0.0
        )

        # For d2, also evaluate the anchor-only counterfactual to audit genuine ML lift
        if fn is gm.r7_d2_direct_metric_ml_v2:
            anc5, anc10 = cv5.copy(), cv10.copy()
            for df_a in (anc5, anc10):
                for fname, g in df_a.groupby("fold"):
                    df_a.loc[g.index, PRED] = np.asarray(origins[fname]["anchor"], dtype=float)
            anc_info = summarize_suite(anc5, anc10)
            anc_t, anc_s, _ = benchmark_metrics(anc5, anc10, anc_info)
            tables[name + "_anchor"] = anc_t
            slices[name + "_anchor"] = anc_s
            checks["anchor_vs_ml"] = dict(
                anchor_MJA=anc_t["MJA_pow2"],
                ml_MJA=tables[name]["MJA_pow2"],
                delta_MJA=tables[name]["MJA_pow2"] - anc_t["MJA_pow2"],
                anchor_MJA_R=anc_t["MJA_R"],
                ml_MJA_R=tables[name]["MJA_R"],
                delta_MJA_R=tables[name]["MJA_R"] - anc_t["MJA_R"],
                anchor_CV10m=anc_t["CV10_mature"],
                ml_CV10m=tables[name]["CV10_mature"],
                delta_CV10m=tables[name]["CV10_mature"] - anc_t["CV10_mature"],
                alphas={k: (v["alpha_p"], v["alpha_r"]) for k, v in origins.items()},
            )

        info.update(
            model_id=name,
            family=family,
            extra_meta=dict(
                worker="W29B-GamML",
                unit="fen",
                evaluation="Fixed-origin causal backtest (CV5 + CV10 + test_201409).",
                calibration=(
                    "Direct-metric L-BFGS-B cyclic P-spline GAM + disjoint settled 14d inner calibration."
                    if fn is gm.r7_d1_spline_gam_v2
                    else "13-feature horizon-tapered Ridge+LGBM+CatBoost direct-metric residual ensemble with settled mature alpha selection."
                ),
            ),
            quality_gates=gates,
            benchmark=tables[name],
            cv4_slices_and_bias=slices[name],
            audits=checks,
            september=sep_info,
            origin_fits=origins,
        )

        if not args.dry_run:
            dest.mkdir(parents=True, exist_ok=True)
            for filename, frame in (("oof_cv5", cv5), ("oof_cv10", cv10), ("test_201409", sep)):
                out_path = dest / f"{filename}.csv"
                out_path.write_bytes(frame.to_csv(index=False, date_format="%Y-%m-%d").encode("utf-8"))
                stored = pd.read_csv(out_path, engine="pyarrow")
                np.testing.assert_array_equal(stored[PRED].to_numpy(float), frame[PRED].to_numpy(float))
            (dest / "summary.json").write_text(
                json.dumps(info, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
            )

        failures[name] = [k for k, passed in gates.items() if not passed]
        print(f"Finished {name} in {time.time() - ts:.2f}s", flush=True)
        print("Audits:", {k: v for k, v in checks.items() if k != "anchor_vs_ml"})
        if "anchor_vs_ml" in checks:
            avm = checks["anchor_vs_ml"]
            print(
                f"Anchor vs ML: MJA {avm['anchor_MJA']:.2f} -> {avm['ml_MJA']:.2f} ({avm['delta_MJA']:+.2f}), "
                f"MJA_R {avm['anchor_MJA_R']:.2f} -> {avm['ml_MJA_R']:.2f} ({avm['delta_MJA_R']:+.2f}), "
                f"CV10m {avm['anchor_CV10m']:.2f} -> {avm['ml_CV10m']:.2f} ({avm['delta_CV10m']:+.2f})"
            )
            print("Alphas (P, R):", avm["alphas"])
        print(
            "Sep mean P/R (wan), wknd/work ratio:",
            [round(x, 2) for x in sep_info["mean_wan_yuan"]],
            [round(x, 3) for x in sep_info["normal_weekend_to_workday"]],
        )
        print(pd.DataFrame(sep_info["key_dates_wan_yuan"], index=["P", "R"]).T.round(2).to_string())

    pd.set_option("display.max_columns", 40)
    pd.set_option("display.width", 240)
    score_cols = [
        "MJA_lin", "MJA_pow15", "MJA_pow2", "MJA_exp", "MJA_cos", "MJA_P", "MJA_R",
        "m4", "m5", "m6", "m7", "m7R", "m8", "m8R", "CV4", "CV10_mature",
        "c10m_P", "c10m_R", "r20140615", "r20140715", "r715_R",
    ]
    slice_cols = [
        "normal_workday", "normal_weekend", "statutory_holiday", "makeup_workday",
        "post_holiday_return", "pre_holiday_workday",
        "Mon_P", "Mon_P_bias", "Fri_P", "Sat_R", "Sun_R", "Sun_R_bias",
        "DOM18_22_R", "DOM18_22_R_bias", "bias_P", "bias_R", "c10m_bias_P", "c10m_bias_R",
        "c10m_nj_bias_P", "c10m_nj_bias_R", "c10m_njd_bias_R", "c10_all_bias_R",
    ]
    print("\n=== BENCHMARK SCORES ===")
    print(pd.DataFrame(tables).T[score_cols].round(2).to_string())
    print("\n=== CV4 SLICES, DOW/DOM DIAGNOSTICS & MJA/CV10m MEDIAN BIAS (%) ===")
    print(pd.DataFrame(slices).T[slice_cols].round(2).to_string())
    print("\n=== QUALITY GATE SUMMARY ===")
    for name, failed in failures.items():
        print(f"  {name}: {'ALL PASS' if not failed else 'FAILED: ' + str(failed)}")
    if not args.dry_run and any(failures.values()):
        raise SystemExit(f"Unmet W29B-GamML gates: {failures}")


if __name__ == "__main__":
    main()
