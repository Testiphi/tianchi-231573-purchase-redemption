"""Run Round 10 parsimonious zero-overfit Kalman base models and anti-overfit audit."""

import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .cv import CV5_FOLDS, CV10_FOLDS, RECENT_WEIGHTS, TEST_SPLIT, make_causal_split
from .data import TARGETS, load_daily_panel
from .metrics import evaluate_by_slice, evaluate_predictions
from .models import r10_parsimonious_clean as r10
from .models.r10_parsimonious_clean import (
    DAY,
    PRED,
    calendar,
    r10_c1_ucm_clean_eb_cn,
)
from .models.r8_periodic_clean import ROOT


EXPERIMENTS = ROOT / "experiments"
R4 = "final_round4_ensemble"
BASELINES = (
    "r6_c1_ucm_decoupled_cn",
    "r8_a1_clean_pf_macro_log_cn",
    "r8_a2_clean_eb_channel_dow_cn",
    "final_round6_ensemble",
)
TRUTH = ["true_purchase", "true_redeem"]
CURVES = ("lin", "pow15", "pow2", "exp", "cos")
MJA = ("m201405", "m201407", "m201408")
CV10_MATURE_7NJ = (
    "r20140331", "r20140415", "r20140430", "r20140515",
    "r20140630", "r20140715", "r20140801",
)
ROLLING_GATE = ("r20140430", "r20140515", "r20140630", "r20140715", "r20140801")
KEY_DAYS = [1, 4, 5, 6, 7, 8, 9, 10, 13, 14, 20, 21, 28, 29, 30]

MODELS = [
    (r10_c1_ucm_clean_eb_cn, "r10_ucm_clean_eb", "eb_huber"),
]


def sep_dom_sd(sep_df):
    c = calendar(pd.to_datetime(sep_df["report_date"]), future=True)
    norm = c["eval_slice"].isin(["normal_workday", "normal_weekend"]).to_numpy()
    dow = c["dow"].to_numpy()
    out = []
    for col in PRED:
        lv = np.log(sep_df[col].to_numpy(float))
        res = lv.copy()
        for d in range(7):
            m = norm & (dow == d)
            if m.any():
                res[m] = lv[m] - np.median(lv[m])
        out.append(float(np.std(res[norm])))
    return out[0], out[1]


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


def benchmark_metrics(cv5, cv10, sep, info):
    folds = pd.DataFrame(info["cv5_folds"]).T
    rolling = pd.DataFrame(info["cv10_folds"]).T
    mja_folds = folds.loc[list(MJA)]
    c10m_7nj = rolling.loc[list(CV10_MATURE_7NJ)]
    ja5_folds = rolling.loc[list(ROLLING_GATE)]
    sh10_dict = info["cv10_by_slice"]["statutory_holiday"]
    sdp, sdr = sep_dom_sd(sep)

    table = {k: float(mja_folds["total_score_" + k].mean()) for k in CURVES}
    table.update(
        MJA_P=float(mja_folds["p_score_pow2"].mean()),
        MJA_R=float(mja_folds["r_score_pow2"].mean()),
        JA5=float(ja5_folds["total_score_pow2"].mean()),
        CV4=float(folds.drop("m201406")["total_score_pow2"].mean()),
        CV10_mature=float(c10m_7nj["total_score_pow2"].mean()),
        CV10_all=float(rolling["total_score_pow2"].mean()),
        r20140315=float(rolling.loc["r20140315", "total_score_pow2"]),
        m201406=float(folds.loc["m201406", "total_score_pow2"]),
        SH10=float(sh10_dict["total_score_pow2"]),
        DOMsdP=sdp,
        DOMsdR=sdr,
        SepP=float(sep["pred_purchase"].mean() / 1.0e6),
        SepR=float(sep["pred_redeem"].mean() / 1.0e6),
    )
    gates = dict(
        untouched_r0315=table["r20140315"] >= 79.0,
        untouched_m06=table["m201406"] >= 91.0,
        smooth_DOMsdP=table["DOMsdP"] <= 0.0850,
        smooth_DOMsdR=table["DOMsdR"] <= 0.0435,
        MJA_floor=table["pow2"] >= 134.5,
        CV4_floor=table["CV4"] >= 136.0,
        SH10_floor=table["SH10"] >= 123.0,
    )
    return table, {k: bool(v) for k, v in gates.items()}


def load_reference(name):
    base = EXPERIMENTS / name
    cv5 = pd.read_csv(base / "oof_cv5.csv", parse_dates=["cutoff_date", "report_date"])
    cv10 = pd.read_csv(base / "oof_cv10.csv", parse_dates=["cutoff_date", "report_date"])
    sep = pd.read_csv(base / "test_201409.csv", parse_dates=["report_date"])
    info = summarize_suite(cv5, cv10)
    return cv5, cv10, sep, info, benchmark_metrics(cv5, cv10, sep, info)


def evaluate_split(fn, panel, fold):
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


def run_audits(fn, raw_panel, saved_by_name, mode):
    checks = {}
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

    t_sep = raw_panel.loc[raw_panel.report_date <= TEST_SPLIT.cutoff_date].copy().reset_index(drop=True)
    _, future_sep = make_causal_split(raw_panel, TEST_SPLIT.cutoff_date, TEST_SPLIT.horizon_end)
    sep_df = saved_by_name["test_201409"]
    flip = fn(t_sep, future_sep.assign(is_quarter_end_month=True), TEST_SPLIT.cutoff_date)
    delta_flip = np.abs(flip[PRED].to_numpy(float) - sep_df[PRED].to_numpy(float))
    checks["future_quarter_flip_max_fen"] = float(delta_flip.max())
    np.testing.assert_array_equal(delta_flip, 0.0)

    off = r10.forecast_ucm(
        t_sep,
        future_sep.assign(is_quarter_end_month=False),
        TEST_SPLIT.cutoff_date,
        mode,
        gate=False,
    )
    delta_gate = (sep_df[PRED].to_numpy(float) - off[PRED].to_numpy(float)) / 1.0e6
    np.testing.assert_array_equal(delta_gate[:, 0], 0.0)
    c = calendar(future_sep.report_date, future=True)
    retention = np.select([c.holiday, c.work], [0.73, 1.0], default=0.90)
    np.testing.assert_allclose(delta_gate[:, 1] / retention, delta_gate[0, 1], atol=1e-10, rtol=0.0)
    assert sep_df.attrs["redeem_break_gate"]
    checks["gate_on_minus_off_wan_yuan"] = {
        k: f(delta_gate, axis=0).tolist()
        for k, f in (("mean", np.mean), ("min", np.min), ("max", np.max))
    }
    checks["gate_increment_pass"] = bool(delta_gate[:, 1].min() >= 8.0 and delta_gate[:, 1].max() <= 18.0)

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


@threadpool_limits.wrap(limits=1)
def main():
    panel = load_daily_panel()
    r4_5, r4_10, _, _, _ = load_reference(R4)
    tables = {}
    for bname in BASELINES:
        _, _, _, _, (bt, _) = load_reference(bname)
        tables[bname] = bt

    certs = pd.read_csv(EXPERIMENTS / R4 / "target_break_gate_audit.csv", parse_dates=["cutoff_date"])
    failures = {}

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
        meta_cols = [c for c in cv5.columns if c not in PRED]
        pd.testing.assert_frame_equal(cv5[meta_cols], r4_5[meta_cols], check_dtype=False)
        pd.testing.assert_frame_equal(cv10[meta_cols], r4_10[meta_cols], check_dtype=False)

        info = summarize_suite(cv5, cv10)
        tables[name], gates = benchmark_metrics(cv5, cv10, sep, info)
        checks, sep_info = run_audits(fn, panel, by_name, mode)
        gates["gate_increment"] = checks["gate_increment_pass"]
        gates["purchase_t2_above_t1"] = checks["purchase_t2_above_t1"]
        gates["zero_leakage_all_pass"] = checks["zero_leakage_all_pass"]

        info.update(
            model_id=name,
            family=family,
            extra_meta=dict(
                round="R10",
                unit="fen",
                design="Law of Parsimony: exact R6 60-line UnobservedComponents weekly+level Kalman filter on R8 clean decoupled periodic backbone. Zero new hyperparameters.",
                quantiles=list(r10.QUANTILES),
            ),
            quality_gates=gates,
            benchmark=tables[name],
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
        failures[name] = [k for k, ok in gates.items() if not ok]
        print("Audits:", checks)
        print("Sep mean P/R (wan):", [round(x, 2) for x in sep_info["mean_wan_yuan"]], flush=True)

    pd.set_option("display.max_columns", 30)
    pd.set_option("display.width", 220)
    cols = ["lin", "pow15", "pow2", "exp", "cos", "MJA_P", "MJA_R", "JA5", "CV4", "CV10_mature", "CV10_all", "r20140315", "m201406", "SH10", "DOMsdP", "DOMsdR", "SepP", "SepR"]
    print("\n=== ROUND 10 BASE MODELS VS R6/R8 BENCHMARKS ===")
    print(pd.DataFrame(tables).T[cols].round(4).to_string())
    print("\n=== ANTI-OVERFIT & ZERO-LEAKAGE GATES ===")
    for name, failed in failures.items():
        print(f"  {name}: {'ALL PASS' if not failed else 'FAILED: ' + str(failed)}")
    if any(failures.values()):
        raise SystemExit(f"Unmet R10 base gates: {failures}")


if __name__ == "__main__":
    main()
