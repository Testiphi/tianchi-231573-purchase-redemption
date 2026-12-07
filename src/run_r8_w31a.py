"""Run Round 8 Workstream W31A (Paradigm 1 Clean Periodic & Macro-Equilibrium) and audit."""

import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .cv import CV5_FOLDS, CV10_FOLDS, RECENT_WEIGHTS, TEST_SPLIT, make_causal_split
from .data import TARGETS, load_daily_panel
from .metrics import evaluate_by_slice, evaluate_predictions
from .models import r8_periodic_clean as periodic
from .models.r8_periodic_clean import (
    DAY, PRED, ROOT, calendar,
    r8_a1_clean_pf_macro_log_cn,
    r8_a2_clean_eb_channel_dow_cn,
)


EXPERIMENTS = ROOT / "experiments"
R4 = "final_round4_ensemble"
R6_BASELINES = ("r6_a1_decoupled_eb_cn", "r6_a2_decoupled_pf_macro_cn", "final_round6_ensemble")
TRUTH = ["true_purchase", "true_redeem"]
CURVES = ("lin", "pow15", "pow2", "exp", "cos")
MJA = ("m201405", "m201407", "m201408")
# 7 non-June mature rolling folds (r20140331..r20140801 ex r20140531, r20140615)
CV10_MATURE_7NJ = (
    "r20140331", "r20140415", "r20140430", "r20140515",
    "r20140630", "r20140715", "r20140801",
)
# R6 W27A definition (r20140430..r20140801 inclusive)
CV10_MATURE_R0430 = (
    "r20140430", "r20140515", "r20140531", "r20140615",
    "r20140630", "r20140715", "r20140801",
)
SLICES = (
    "normal_workday", "normal_weekend", "statutory_holiday",
    "makeup_workday", "post_holiday_return", "pre_holiday_workday",
)
KEY_DAYS = [1, 4, 5, 6, 7, 8, 9, 10, 13, 14, 20, 21, 28, 29, 30]

MODELS = [
    (r8_a1_clean_pf_macro_log_cn, "r8_clean_pf_macro_log", "pf_log"),
    (r8_a2_clean_eb_channel_dow_cn, "r8_clean_eb_channel_dow", "eb_huber"),
]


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
    folds = pd.DataFrame(info["cv5_folds"]).T
    rolling = pd.DataFrame(info["cv10_folds"]).T
    mja_folds = folds.loc[list(MJA)]
    c10m_7nj = rolling.loc[list(CV10_MATURE_7NJ)]
    c10m_0430 = rolling.loc[list(CV10_MATURE_R0430)]

    sh5_dict = info["cv5_by_slice"]["statutory_holiday"]
    sh10_dict = info["cv10_by_slice"]["statutory_holiday"]

    table = {k: float(mja_folds["total_score_" + k].mean()) for k in CURVES}
    table.update(
        MJA_P=float(mja_folds["p_score_pow2"].mean()),
        MJA_R=float(mja_folds["r_score_pow2"].mean()),
    )
    for m in range(4, 9):
        table[f"m{m}"] = float(folds.loc[f"m2014{m:02}", "total_score_pow2"])
    table.update(
        CV4=float(folds.drop("m201406")["total_score_pow2"].mean()),
        CV10_mature=float(c10m_7nj["total_score_pow2"].mean()),
        CV10_mature_r0430=float(c10m_0430["total_score_pow2"].mean()),
        CV10_all=float(rolling["total_score_pow2"].mean()),
        r20140615=float(rolling.loc["r20140615", "total_score_pow2"]),
        SH5=float(sh5_dict["total_score_pow2"]),
        SH10=float(sh10_dict["total_score_pow2"]),
        SH10_P=float(sh10_dict["p_score_pow2"]),
        SH10_R=float(sh10_dict["r_score_pow2"]),
    )

    cv4 = cv5[cv5.fold != "m201406"]
    mature = cv5[cv5.fold.isin(MJA)]
    bias = mature[PRED].to_numpy(float) / mature[TRUTH].to_numpy(float) - 1.0
    dow = pd.DatetimeIndex(mature.report_date).day_of_week
    slices = {s: float(evaluate_predictions(cv4[cv4.eval_slice == s])["total_score_pow2"]) for s in SLICES}
    slices.update(
        Mon_P=float(100.0 * np.median(bias[dow == 0, 0])),
        Fri_P=float(100.0 * np.median(bias[dow == 4, 0])),
        Sat_R=float(100.0 * np.median(bias[dow == 5, 1])),
        bias_P=float(100.0 * np.median(bias[:, 0])),
        bias_R=float(100.0 * np.median(bias[:, 1])),
        bias_pooled=float(100.0 * np.median(bias)),
    )

    gates = dict(
        # W31A anti-overfitting target gates
        MJA_target=table["pow2"] >= 135.5,
        CV4_target=table["CV4"] >= 136.5,
        C10m_target=table["CV10_mature"] >= 134.5,
        SH10_target=table["SH10"] >= 125.0,
        # R6 W27A floor gates
        MJA=table["pow2"] >= 132.5,
        CV10_mature_r0430=table["CV10_mature_r0430"] >= 119.5,
        r20140615=table["r20140615"] >= 93.0,
        sc_mkup=slices["makeup_workday"] >= 115.0,
        sc_hol=slices["statutory_holiday"] >= 112.0,
        sc_wknd=slices["normal_weekend"] >= 132.0,
        bias_P=-3.5 <= slices["bias_P"] <= 1.5,
        bias_R=-3.5 <= slices["bias_R"] <= 1.5,
        bias_tighter_design_band=(-3.0 <= slices["bias_P"] <= 1.0) and (-3.0 <= slices["bias_R"] <= 1.0),
    )
    return table, slices, {k: bool(v) for k, v in gates.items()}


def load_reference(name):
    base = EXPERIMENTS / name
    cv5 = pd.read_csv(base / "oof_cv5.csv", parse_dates=["cutoff_date", "report_date"])
    cv10 = pd.read_csv(base / "oof_cv10.csv", parse_dates=["cutoff_date", "report_date"])
    info = summarize_suite(cv5, cv10)
    if name == R4:
        frozen = json.loads((base / "summary.json").read_bytes())
        for suite in ("cv5", "cv10"):
            for fold, got in info[suite + "_folds"].items():
                for metric, value in got.items():
                    np.testing.assert_allclose(value, frozen[suite + "_folds"][fold][metric], atol=1e-9)
    return cv5, cv10, info, benchmark_metrics(cv5, cv10, info)


def evaluate_split(fn, panel, fold):
    # Normal call passes full panel (verifying internal <= cutoff slicing); independent
    # truncated replay audits below pass strictly sliced prefixes with zero future rows.
    dates = pd.date_range(fold.cutoff_date + DAY, fold.horizon_end)
    future = pd.DataFrame({"report_date": dates, "is_quarter_end_month": False})
    pred = fn(panel, future, fold.cutoff_date)
    np.testing.assert_array_equal(pd.DatetimeIndex(pred["report_date"]), dates)
    arr = pred[PRED].to_numpy(float)
    if not np.isfinite(arr).all() or (arr <= 0.0).any():
        raise ValueError(f"Invalid forecast for {fold.name}")
    if fold.name == TEST_SPLIT.name:
        return pred
    info = calendar(dates)[["eval_slice", "is_month_start", "is_month_end"]].reset_index(drop=True)
    info.insert(0, "horizon", np.arange(1, len(dates) + 1))
    info.insert(0, "report_date", dates)
    info.insert(0, "cutoff_date", fold.cutoff_date)
    info.insert(0, "fold", fold.name)
    info[PRED] = arr
    info[TRUTH] = panel.set_index("report_date").loc[dates, list(TARGETS)].to_numpy(float)
    info.attrs = pred.attrs.copy()
    return info


def check_metadata_match(ref, actual):
    meta = [c for c in actual.columns if c not in PRED]
    pd.testing.assert_frame_equal(actual[meta], ref[meta], check_dtype=False)


def run_audits(fn, raw_panel, saved_by_name, mode):
    checks = {}
    # 1. Strict truncated-panel replay on 2014-05-31 (m201406), 2014-07-31 (m201408), and 2014-08-31 (test_201409).
    replay_targets = [
        ("2014-05-31", CV5_FOLDS[2], saved_by_name["m201406"]),
        ("2014-07-31", CV5_FOLDS[4], saved_by_name["m201408"]),
        ("2014-08-31", TEST_SPLIT, saved_by_name["test_201409"]),
    ]
    for label, fold, saved in replay_targets:
        t_trunc = raw_panel.loc[raw_panel.report_date <= fold.cutoff_date].copy().reset_index(drop=True)
        _, future = make_causal_split(raw_panel, fold.cutoff_date, fold.horizon_end)
        replay = fn(t_trunc, future.assign(is_quarter_end_month=False), fold.cutoff_date)
        delta = np.abs(replay[PRED].to_numpy(float) - saved[PRED].to_numpy(float))
        checks[f"replay_{label}_max_fen"] = float(delta.max())
        np.testing.assert_array_equal(delta, 0.0)

    # 2. Future quarter-end flip invariance on test_201409 (must be 0.00 fen).
    t_sep = raw_panel.loc[raw_panel.report_date <= TEST_SPLIT.cutoff_date].copy().reset_index(drop=True)
    _, future_sep = make_causal_split(raw_panel, TEST_SPLIT.cutoff_date, TEST_SPLIT.horizon_end)
    sep_df = saved_by_name["test_201409"]
    flip = fn(t_sep, future_sep.assign(is_quarter_end_month=True), TEST_SPLIT.cutoff_date)
    delta_flip = np.abs(flip[PRED].to_numpy(float) - sep_df[PRED].to_numpy(float))
    checks["future_quarter_flip_max_fen"] = float(delta_flip.max())
    np.testing.assert_array_equal(delta_flip, 0.0)

    # 3. Clean category4 gate diff (gate=True vs gate=False): 0.00 Purchase, smooth +8..+18 wan/day Redeem.
    off = periodic.forecast(t_sep, future_sep.assign(is_quarter_end_month=False), TEST_SPLIT.cutoff_date, mode, gate=False)
    delta_gate = (sep_df[PRED].to_numpy(float) - off[PRED].to_numpy(float)) / 1.0e6
    np.testing.assert_array_equal(delta_gate[:, 0], 0.0)
    c = calendar(future_sep.report_date, future=True)
    assert not c.is_quarter_end_month.any()
    assert c.iloc[[3, 28]].pre2.all() and c.iloc[[4, 29]].pre1.all()
    assert c.iloc[5:8].holiday.all() and c.iloc[8].post and c.iloc[27].makeup
    assert c.iloc[28].long2 and c.iloc[29].long1

    retention = np.select([c.holiday, c.work], [0.73, 1.0], default=0.90)
    np.testing.assert_allclose(delta_gate[:, 1] / retention, delta_gate[0, 1], atol=1e-10, rtol=0.0)
    assert sep_df.attrs["redeem_break_gate"]
    checks["gate_on_minus_off_wan_yuan"] = {
        k: f(delta_gate, axis=0).tolist()
        for k, f in (("mean", np.mean), ("min", np.min), ("max", np.max))
    }
    checks["gate_increment_pass"] = bool(delta_gate[:, 1].min() >= 8.0 and delta_gate[:, 1].max() <= 18.0)

    # 4. Pre-holiday T+1 cutoff ordering: 09-04 > 09-05 and 09-29 > 09-30.
    p = sep_df["pred_purchase"].to_numpy(float)
    checks["purchase_t2_above_t1"] = bool(p[3] > p[4] and p[28] > p[29])
    assert checks["purchase_t2_above_t1"]
    checks["zero_leakage_all_pass"] = bool(
        checks["replay_2014-05-31_max_fen"] == 0.0
        and checks["replay_2014-07-31_max_fen"] == 0.0
        and checks["replay_2014-08-31_max_fen"] == 0.0
        and checks["future_quarter_flip_max_fen"] == 0.0
    )

    paths = sep_df.set_index("report_date")[PRED] / 1.0e6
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


def pairwise_log_resid_corr(frames_by_model):
    names = list(frames_by_model.keys())
    out = {}
    for side, pcol, tcol in (("purchase", "pred_purchase", "true_purchase"),
                             ("redeem", "pred_redeem", "true_redeem")):
        resids = {
            n: np.log(df[pcol].to_numpy(float) / df[tcol].to_numpy(float))
            for n, df in frames_by_model.items()
        }
        mat = {}
        for a in names:
            mat[a] = {b: float(np.corrcoef(resids[a], resids[b])[0, 1]) for b in names}
        out[side] = mat
    return out


@threadpool_limits.wrap(limits=1)
def main():
    panel = load_daily_panel()
    r4_5, r4_10, _, r4_ref = load_reference(R4)
    tables, slices = {R4: r4_ref[0]}, {R4: r4_ref[1]}
    cv5_store, cv10_store, info_store = {}, {}, {}

    for bname in R6_BASELINES:
        b5, b10, binfo, (bt, bs, _) = load_reference(bname)
        tables[bname], slices[bname] = bt, bs
        cv5_store[bname], cv10_store[bname], info_store[bname] = b5, b10, binfo

    certs = pd.read_csv(EXPERIMENTS / R4 / "target_break_gate_audit.csv", parse_dates=["cutoff_date"])
    failures = {}
    audit_store, sep_store, gates_store = {}, {}, {}

    for fn, family, mode in MODELS:
        name = fn.__name__
        dest = EXPERIMENTS / name
        print(f"\nRunning {name} ({family})...", flush=True)
        frames, origins, by_name = [], {}, {}
        for fold in [*CV5_FOLDS, *CV10_FOLDS, TEST_SPLIT]:
            frame = evaluate_split(fn, panel, fold)
            origins[fold.name] = frame.attrs.copy()
            cert = certs[certs.fold.eq(fold.name)]
            assert len(cert) == 5 and cert.cutoff_date.eq(fold.cutoff_date).all()
            assert cert.redeem_break_gate.eq(int(frame.attrs["redeem_break_gate"])).all()
            frames.append(frame)
            by_name[fold.name] = frame

        cv5 = pd.concat(frames[:5], ignore_index=True)
        cv10 = pd.concat(frames[5:-1], ignore_index=True)
        sep = frames[-1]
        check_metadata_match(r4_5, cv5)
        check_metadata_match(r4_10, cv10)

        info = summarize_suite(cv5, cv10)
        tables[name], slices[name], gates = benchmark_metrics(cv5, cv10, info)
        checks, sep_info = run_audits(fn, panel, by_name, mode)
        gates["gate_increment"] = checks["gate_increment_pass"]
        gates["purchase_t2_above_t1"] = checks["purchase_t2_above_t1"]
        gates["zero_leakage_all_pass"] = checks["zero_leakage_all_pass"]

        info.update(
            model_id=name,
            family=family,
            extra_meta=dict(
                worker="W31A",
                unit="fen",
                evaluation="Fixed-origin strictly causal backtest across all 15 folds (CV5 + CV10) and test_201409.",
                calibration="Full-history disjoint settled 14-day blocks from 2014-04-15 (June never excluded).",
                quantiles=list(periodic.QUANTILES),
                anti_overfit_invariants=dict(
                    negative_quantile_shift=False,
                    june_excluded_from_inner_cal=False,
                    dom19_gaussian_trough=False,
                    redeem_dom_111_cap=False,
                    post_prior_slashed_or_014_cap=False,
                    one_sided_r_mom_lt_0=False,
                    short_horizon_ar1=False,
                ),
            ),
            quality_gates=gates,
            benchmark=tables[name],
            cv4_slices_and_bias=slices[name],
            audits=checks,
            september=sep_info,
            origin_fits=origins,
        )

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

        cv5_store[name], cv10_store[name], info_store[name] = cv5, cv10, info
        audit_store[name], sep_store[name], gates_store[name] = checks, sep_info, gates
        failures[name] = [k for k, passed in gates.items() if not passed]

        print("Audits:", checks)
        print("Sep mean P/R (wan), wknd/work ratio:",
              [round(x, 2) for x in sep_info["mean_wan_yuan"]],
              [round(x, 3) for x in sep_info["normal_weekend_to_workday"]])
        print(pd.DataFrame(sep_info["key_dates_wan_yuan"], index=["P", "R"]).T.round(2).to_string(), flush=True)

    # Compute 3-way Paradigm 1 equal geometric blend (r6_a1 + r8_a1 + r8_a2) diagnostic
    p1_members = ("r6_a1_decoupled_eb_cn", "r8_a1_clean_pf_macro_log_cn", "r8_a2_clean_eb_channel_dow_cn")
    blend5 = cv5_store[p1_members[0]].copy()
    blend10 = cv10_store[p1_members[0]].copy()
    for col in PRED:
        blend5[col] = np.exp(np.mean([np.log(cv5_store[m][col].to_numpy(float)) for m in p1_members], axis=0))
        blend10[col] = np.exp(np.mean([np.log(cv10_store[m][col].to_numpy(float)) for m in p1_members], axis=0))
    blend_info = summarize_suite(blend5, blend10)
    tables["p1_equal_blend_3way"], slices["p1_equal_blend_3way"], _ = benchmark_metrics(blend5, blend10, blend_info)

    # Pairwise residual correlations across Paradigm 1 models
    corr_models = (
        "r6_a1_decoupled_eb_cn",
        "r6_a2_decoupled_pf_macro_cn",
        "r8_a1_clean_pf_macro_log_cn",
        "r8_a2_clean_eb_channel_dow_cn",
    )
    corr_cv5 = pairwise_log_resid_corr({m: cv5_store[m] for m in corr_models})
    corr_cv10 = pairwise_log_resid_corr({m: cv10_store[m] for m in corr_models})

    # Full 15-fold table and 6-slice tables for report
    full_15fold = {}
    for m in (*corr_models, "final_round6_ensemble"):
        f5 = info_store[m]["cv5_folds"]
        f10 = info_store[m]["cv10_folds"]
        full_15fold[m] = {
            **{k: dict(pow2=float(v["total_score_pow2"]), p_pow2=float(v["p_score_pow2"]), r_pow2=float(v["r_score_pow2"]))
               for k, v in f5.items()},
            **{k: dict(pow2=float(v["total_score_pow2"]), p_pow2=float(v["p_score_pow2"]), r_pow2=float(v["r_score_pow2"]))
               for k, v in f10.items()},
        }

    slice_tables = {
        suite: {
            m: {
                sl: dict(
                    n_days=int(d["n_days"]),
                    total_pow2=float(d["total_score_pow2"]),
                    p_pow2=float(d["p_score_pow2"]),
                    r_pow2=float(d["r_score_pow2"]),
                )
                for sl, d in info_store[m][f"{suite}_by_slice"].items()
            }
            for m in (*corr_models, "final_round6_ensemble")
        }
        for suite in ("cv5", "cv10")
    }

    report = dict(
        workstream="W31A",
        description="Round 8 Paradigm 1 Clean Low-DOF Periodic & Macro-Equilibrium Report",
        models=[fn.__name__ for fn, _, _ in MODELS],
        benchmarks=tables,
        cv4_slices_and_bias=slices,
        full_15fold_pow2=full_15fold,
        suite_slice_tables=slice_tables,
        pairwise_log_residual_corr=dict(cv5=corr_cv5, cv10=corr_cv10),
        quality_gates=gates_store,
        audits=audit_store,
        september=sep_store,
        anti_overfit_checklist=dict(
            symmetric_quantiles=list(periodic.QUANTILES),
            full_history_inner_cal_includes_june=True,
            no_r7_hacks=True,
            zero_leakage_replay_cutoffs=["2014-05-31", "2014-07-31", "2014-08-31"],
            future_quarter_end_flip_invariance_fen=0.0,
        ),
    )
    report_dir = EXPERIMENTS / "r8_w31a_report"
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    pd.set_option("display.max_columns", 30)
    pd.set_option("display.width", 220)
    cols = ["lin", "pow15", "pow2", "exp", "cos", "CV4", "CV10_mature", "CV10_mature_r0430", "CV10_all", "SH5", "SH10", "SH10_R", "m4", "m5", "m6", "m7", "m8"]
    print("\n=== BENCHMARK TABLE (MJA 5 curves, CV4, CV10_mature(7nj), CV10_all, SH5, SH10, CV5 folds) ===")
    print(pd.DataFrame(tables).T[cols].round(2).to_string())
    print("\n=== CV4 SLICES & MJA MEDIAN BIAS (%) ===")
    print(pd.DataFrame(slices).T.round(2).to_string())
    print("\n=== PAIRWISE LOG-RESIDUAL CORRELATIONS (CV10) ===")
    print("Purchase:\n" + pd.DataFrame(corr_cv10["purchase"]).round(4).to_string())
    print("Redeem:\n" + pd.DataFrame(corr_cv10["redeem"]).round(4).to_string())
    print("\n=== QUALITY GATE SUMMARY ===")
    for name, failed in failures.items():
        print(f"  {name}: {'ALL PASS' if not failed else 'FAILED: ' + str(failed)}")
    if any(failures.values()):
        raise SystemExit(f"Unmet W31A gates: {failures}")


if __name__ == "__main__":
    main()
