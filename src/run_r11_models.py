"""Run and audit Round 11 standalone accounting-channel physics models (r11_a1, r11_c1)."""

import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .cv import CV5_FOLDS, CV10_FOLDS, RECENT_WEIGHTS, TEST_SPLIT, make_causal_split
from .data import TARGETS, load_daily_panel
from .metrics import evaluate_by_slice, evaluate_predictions
from .models.r11_accounting_physics import DAY, MODELS, PRED, get_calendar
from .models.r8_periodic_clean import ROOT


EXPERIMENTS = ROOT / "experiments"
TRUTH = ["true_purchase", "true_redeem"]
MJA = ("m201405", "m201407", "m201408")
JA5 = ("m201407", "m201408")
CV10_MATURE_7NJ = (
    "r20140331", "r20140415", "r20140430", "r20140515",
    "r20140630", "r20140715", "r20140801",
)


def sep_dom_sd(sep_df):
    c = get_calendar(pd.to_datetime(sep_df["report_date"]), future=True)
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
        vals = pd.DataFrame(folds).T
        info[suite + "_folds"] = folds
        info[suite + "_mean"] = {k: float(v) for k, v in vals.mean().items()}
        if suite == "cv5":
            w = np.average(vals.to_numpy(float), weights=RECENT_WEIGHTS, axis=0)
            info["cv5_recent_weighted"] = dict(zip(vals.columns, map(float, w)))
        info[suite + "_pooled"] = evaluate_predictions(frame)
        info[suite + "_by_slice"] = evaluate_by_slice(frame)
    return info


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
    info = get_calendar(dates)[["eval_slice"]].reset_index(drop=True)
    info["is_month_start"] = dates.day <= 3
    info["is_month_end"] = (dates.days_in_month - dates.day) < 3
    info.insert(0, "horizon", np.arange(1, len(dates) + 1))
    info.insert(0, "report_date", dates)
    info.insert(0, "cutoff_date", fold.cutoff_date)
    info.insert(0, "fold", fold.name)
    info[PRED] = arr
    info[TRUTH] = panel.set_index("report_date").loc[dates, list(TARGETS)].to_numpy(float)
    info.attrs = pred.attrs.copy()
    return info


def run_audits(fn, panel, by_name):
    checks = {}
    for label, fold, saved in [
        ("2014-05-31", CV5_FOLDS[2], by_name["m201406"]),
        ("2014-07-31", CV5_FOLDS[4], by_name["m201408"]),
        ("2014-08-31", TEST_SPLIT, by_name["test_201409"]),
    ]:
        t_trunc = panel.loc[panel.report_date <= fold.cutoff_date].copy().reset_index(drop=True)
        _, future = make_causal_split(panel, fold.cutoff_date, fold.horizon_end)
        rep = fn(t_trunc, future.assign(is_quarter_end_month=False), fold.cutoff_date)
        delta = np.abs(rep[PRED].to_numpy(float) - saved[PRED].to_numpy(float))
        checks[f"replay_{label}_max_fen"] = float(delta.max())
        np.testing.assert_array_equal(delta, 0.0)

    t_sep = panel.loc[panel.report_date <= TEST_SPLIT.cutoff_date].copy().reset_index(drop=True)
    _, future_sep = make_causal_split(panel, TEST_SPLIT.cutoff_date, TEST_SPLIT.horizon_end)
    sep = by_name["test_201409"]
    flip = fn(t_sep, future_sep.assign(is_quarter_end_month=True), TEST_SPLIT.cutoff_date)
    delta_flip = np.abs(flip[PRED].to_numpy(float) - sep[PRED].to_numpy(float))
    checks["future_quarter_flip_max_fen"] = float(delta_flip.max())
    np.testing.assert_array_equal(delta_flip, 0.0)
    p = sep["pred_purchase"].to_numpy(float)
    checks["purchase_t2_above_t1"] = bool(p[3] > p[4] and p[28] > p[29])
    assert checks["purchase_t2_above_t1"]
    checks["zero_leakage_all_pass"] = True
    return checks


@threadpool_limits.wrap(limits=1)
def main():
    panel = load_daily_panel()
    r4_5 = pd.read_csv(EXPERIMENTS / "final_round4_ensemble" / "oof_cv5.csv", parse_dates=["cutoff_date", "report_date"])
    r4_10 = pd.read_csv(EXPERIMENTS / "final_round4_ensemble" / "oof_cv10.csv", parse_dates=["cutoff_date", "report_date"])
    r6_a1_c5 = pd.read_csv(EXPERIMENTS / "r6_a1_decoupled_eb_cn" / "oof_cv5.csv")
    r6_mja = r6_a1_c5[r6_a1_c5.fold.isin(MJA)]
    r6_ep = np.log(r6_mja.pred_purchase.to_numpy(float) / r6_mja.true_purchase.to_numpy(float))
    r6_er = np.log(r6_mja.pred_redeem.to_numpy(float) / r6_mja.true_redeem.to_numpy(float))

    rows = []
    failures = {}
    for name, fn in MODELS.items():
        print(f"Running {name}...", flush=True)
        frames, by_name, origins = [], {}, {}
        for fold in [*CV5_FOLDS, *CV10_FOLDS, TEST_SPLIT]:
            fr = evaluate_split(fn, panel, fold)
            origins[fold.name] = fr.attrs.copy()
            frames.append(fr)
            by_name[fold.name] = fr
        cv5 = pd.concat(frames[:5], ignore_index=True)
        cv10 = pd.concat(frames[5:-1], ignore_index=True)
        sep = frames[-1]
        meta = [c for c in cv5.columns if c not in PRED]
        pd.testing.assert_frame_equal(cv5[meta], r4_5[meta], check_dtype=False)
        pd.testing.assert_frame_equal(cv10[meta], r4_10[meta], check_dtype=False)

        info = summarize_suite(cv5, cv10)
        audits = run_audits(fn, panel, by_name)
        f5 = pd.DataFrame(info["cv5_folds"]).T
        f10 = pd.DataFrame(info["cv10_folds"]).T
        mja_df = cv5[cv5.fold.isin(MJA)]
        ep = np.log(mja_df.pred_purchase.to_numpy(float) / mja_df.true_purchase.to_numpy(float))
        er = np.log(mja_df.pred_redeem.to_numpy(float) / mja_df.true_redeem.to_numpy(float))
        sdp, sdr = sep_dom_sd(sep)

        rec = dict(
            model=name,
            MJA_lin=float(f5.loc[list(MJA), "total_score_lin"].mean()),
            MJA_pow2=float(f5.loc[list(MJA), "total_score_pow2"].mean()),
            MJA_P=float(f5.loc[list(MJA), "p_score_pow2"].mean()),
            MJA_R=float(f5.loc[list(MJA), "r_score_pow2"].mean()),
            CV4=float(f5.drop("m201406")["total_score_pow2"].mean()),
            JA5=float(f5.loc[list(JA5), "total_score_pow2"].mean()),
            C10m7=float(f10.loc[list(CV10_MATURE_7NJ), "total_score_pow2"].mean()),
            C10a=float(f10["total_score_pow2"].mean()),
            SH10=float(info["cv10_by_slice"]["statutory_holiday"]["total_score_pow2"]),
            r0315=float(f10.loc["r20140315", "total_score_pow2"]),
            m06=float(f5.loc["m201406", "total_score_pow2"]),
            DOMsdP=sdp,
            DOMsdR=sdr,
            corrP_r6a1=float(np.corrcoef(r6_ep, ep)[0, 1]),
            corrR_r6a1=float(np.corrcoef(r6_er, er)[0, 1]),
            SepP=float(sep.pred_purchase.mean() / 1e6),
            SepR=float(sep.pred_redeem.mean() / 1e6),
        )
        gates = dict(
            untouched_r0315=rec["r0315"] >= 80.0,
            untouched_m06=rec["m06"] >= 93.0,
            smooth_DOMsdP=rec["DOMsdP"] <= 0.070,
            smooth_DOMsdR=rec["DOMsdR"] <= 0.038,
            MJA_floor=rec["MJA_pow2"] >= 134.0,
            CV4_floor=rec["CV4"] >= 136.0,
            JA5_floor=rec["JA5"] >= 129.0,
            zero_leakage=audits["zero_leakage_all_pass"],
        )
        failures[name] = [k for k, ok in gates.items() if not ok]
        rows.append(rec)

        info.update(
            model_id=name,
            family="r11_accounting_physics",
            benchmark=rec,
            quality_gates=gates,
            audits=audits,
            origin_fits=origins,
        )
        dest = EXPERIMENTS / name
        dest.mkdir(parents=True, exist_ok=True)
        for fnm, fr in (("oof_cv5", cv5), ("oof_cv10", cv10), ("test_201409", sep)):
            (dest / f"{fnm}.csv").write_bytes(fr.to_csv(index=False, date_format="%Y-%m-%d").encode("utf-8"))
        (dest / "summary.json").write_text(json.dumps(info, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    pd.set_option("display.max_columns", 30)
    pd.set_option("display.width", 240)
    print("\n=== ROUND 11 ACCOUNTING-CHANNEL PHYSICS MODELS ===")
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    for name, failed in failures.items():
        print(f"  {name}: {'ALL PASS' if not failed else 'FAILED: ' + str(failed)}")
    if any(failures.values()):
        raise SystemExit(f"Unmet R11 gates: {failures}")


if __name__ == "__main__":
    main()
