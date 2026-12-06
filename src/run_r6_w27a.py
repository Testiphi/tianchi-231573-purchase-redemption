"""Run W27A and audit its three fixed-origin candidates against frozen Round 4."""

import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .models import r6_decoupled_periodic as periodic
from .models.r6_decoupled_periodic import (
    CAPS, CAP_WITNESSES, DAY, PRED, ROOT, TARGETS, WITNESSES, archive_table, calendar,
)
from .models.r6_statespace_clean import r6_c1_ucm_decoupled_cn, weekly_state


MODELS = [(periodic.r6_a1_decoupled_eb_cn, "r6_decoupled_eb", "eb", None),
          (periodic.r6_a2_decoupled_pf_macro_cn, "r6_decoupled_pf_macro", "pf", None),
          (r6_c1_ucm_decoupled_cn, "r6_statespace_ucm", "ucm", weekly_state)]
EXPERIMENTS = ROOT / "experiments"
R4 = "final_round4_ensemble"
TRUTH = ["true_purchase", "true_redeem"]
CURVES = ("lin", "pow15", "pow2", "exp", "cos")
SIDES = np.array([.45, .55])
CV5_FOLDS = [(f"m2014{m:02}", pd.Timestamp(2014, m, 1)-DAY,
              pd.Timestamp(2014, m, 1)+pd.offsets.MonthEnd()) for m in range(4, 9)]
ROLLING = ("0315", "0331", "0415", "0430", "0515", "0531", "0615", "0630", "0715", "0801")
CV10_FOLDS = [(f"r2014{s}", pd.Timestamp("2014"+s), pd.Timestamp("2014"+s)+30*DAY) for s in ROLLING]
TEST_SPLIT = ("test_201409", pd.Timestamp("2014-08-31"), pd.Timestamp("2014-09-30"))
KEY_DAYS = [1, 4, 5, 6, 7, 8, 9, 10, 13, 14, 20, 21, 28, 29, 30]


def load_panel():
    fields = [*TARGETS, *WITNESSES, "tBalance", "yBalance"]
    rows = archive_table("user_balance_table.csv", ["report_date", *fields])
    key = rows.report_date
    grouped = rows.groupby(key)
    t = grouped[fields].sum()
    t[CAPS] = rows[TARGETS].clip(upper=20_000_000).groupby(key).sum()
    t[CAP_WITNESSES] = rows[WITNESSES].clip(upper=1_000_000).groupby(key).sum()
    t["active_users"] = grouped.size()
    for name, col in [("mfd_day_share_interest.csv", "mfd_7daily_yield"),
                      ("mfd_bank_shibor.csv", "Interest_1_M")]:
        macro = archive_table(name, ["mfd_date", col]).set_index("mfd_date")[col]
        t[col] = macro.sort_index().reindex(t.index, method="ffill")
    t.index = pd.to_datetime(t.index.astype(str))
    return t.reset_index()


def scores(g):
    ratio = g[PRED].to_numpy()/g[TRUTH].to_numpy()-1
    e = abs(ratio)
    lin = np.maximum(1-e/.30, 0.)
    exp = np.maximum(np.exp(-6*e)-np.exp(-1.8), 0.)/(1-np.exp(-1.8))
    out = {}
    for name, curve in zip(CURVES, (lin, lin**1.5, lin**2, exp, (1-np.cos(np.pi*lin))/2), strict=True):
        by_target = 300.*curve.mean(axis=0)
        for key, val in zip(("p", "r", "total"), (*by_target, by_target @ SIDES), strict=True):
            out[f"{key}_score_{name}"] = float(val)
    out["total_score_composite"] = np.mean([out[f"total_score_{k}"] for k in CURVES])
    p, r = e.mean(axis=0)
    out.update(p_mape=p, r_mape=r, w_mape=np.array([p, r]) @ SIDES,
               p_medape=np.median(e[:, 0]), r_medape=np.median(e[:, 1]),
               p_bias=ratio[:, 0].mean(), r_bias=ratio[:, 1].mean(),
               hit_5pct=(e < .05).mean(axis=0) @ SIDES, hit_10pct=(e < .10).mean(axis=0) @ SIDES,
               zero_days_p=int((e[:, 0] >= .30).sum()), zero_days_r=int((e[:, 1] >= .30).sum()))
    return out


def summary(cv5, cv10):
    info = {}
    for suite, frame in (("cv5", cv5), ("cv10", cv10)):
        folds = {k: scores(g) for k, g in frame.groupby("fold")}
        values = pd.DataFrame(folds).T
        info[suite+"_folds"] = folds
        info[suite+"_mean"] = values.mean().to_dict()
        if suite == "cv5":
            info["cv5_recent_weighted"] = dict(zip(values, np.arange(2, 7)/20 @ values))
        info[suite+"_pooled"] = scores(frame)
        slices = {k: dict(n_days=len(g), **scores(g)) for k, g in frame.groupby("eval_slice")}
        ends = frame[frame.is_month_start | frame.is_month_end]
        slices["month_start_end"] = dict(n_days=len(ends), **scores(ends))
        info[suite+"_by_slice"] = slices
    return info


def benchmark(cv5, cv10, info):
    folds = pd.DataFrame(info["cv5_folds"]).T
    rolling = pd.DataFrame(info["cv10_folds"]).T.total_score_pow2
    mja = ["m201405", "m201407", "m201408"]
    cv4 = cv5[cv5.fold != "m201406"]
    mature = cv5[cv5.fold.isin(mja)]
    bias = mature[PRED].to_numpy()/mature[TRUTH].to_numpy()-1
    dow = pd.DatetimeIndex(mature.report_date).day_of_week
    table = {k: folds.loc[mja, "total_score_"+k].mean() for k in CURVES}
    table.update({f"m{m}": folds.loc[f"m2014{m:02}", "total_score_pow2"] for m in range(4, 9)})
    table.update(CV4=folds.drop("m201406").total_score_pow2.mean(), CV10_all=rolling.mean(),
                 CV10_mature=rolling.loc["r20140430":"r20140801"].mean(), r20140615=rolling.r20140615)
    slices = {k: scores(g)["total_score_pow2"] for k, g in cv4.groupby("eval_slice")}
    slices.update(Mon_P=100*np.median(bias[dow == 0, 0]), Fri_P=100*np.median(bias[dow == 4, 0]),
                  Sat_R=100*np.median(bias[dow == 5, 1]), bias_P=100*np.median(bias[:, 0]),
                  bias_R=100*np.median(bias[:, 1]), bias_pooled=100*np.median(bias))
    gates = dict(MJA=table["pow2"] >= 132.5, CV10_mature=table["CV10_mature"] >= 119.5,
                 r20140615=table["r20140615"] >= 93, sc_mkup=slices["makeup_workday"] >= 115,
                 sc_hol=slices["statutory_holiday"] >= 112, sc_wknd=slices["normal_weekend"] >= 132,
                 bias_P=-3.5 <= slices["bias_P"] <= 1.5, bias_R=-3.5 <= slices["bias_R"] <= 1.5)
    return table, slices, {k: bool(v) for k, v in gates.items()}


def reference():
    base = EXPERIMENTS/R4
    cv5, cv10 = [pd.read_csv(base/f"oof_{s}.csv", parse_dates=["cutoff_date", "report_date"])
                 for s in ("cv5", "cv10")]
    frozen = json.loads((base/"summary.json").read_bytes())
    computed = summary(cv5, cv10)
    for suite in ("cv5", "cv10"):
        for fold, got in computed[suite+"_folds"].items():
            for metric, value in got.items():
                np.testing.assert_allclose(value, frozen[suite+"_folds"][fold][metric], atol=1.e-9)
    return cv5, cv10, benchmark(cv5, cv10, computed)


def evaluate(fn, panel, split):
    name, cutoff, end = split
    dates = pd.date_range(cutoff+DAY, end)
    # Normal call intentionally receives the whole panel. The independent replay
    # supplies only the prefix, and never passes realized observations as future data.
    future = pd.DataFrame({"report_date": dates, "is_quarter_end_month": False})
    pred = fn(panel, future, cutoff)
    np.testing.assert_array_equal(pred.report_date, dates)
    if not np.isfinite(pred[PRED]).all().all() or pred[PRED].le(0).any().any():
        raise ValueError(f"Invalid forecast for {name}")
    if name == TEST_SPLIT[0]:
        return pred
    info = calendar(dates)[["eval_slice", "is_month_start", "is_month_end"]].reset_index(drop=True)
    info.insert(0, "horizon", np.arange(1, len(dates)+1))
    info.insert(0, "report_date", dates)
    info.insert(0, "cutoff_date", cutoff)
    info.insert(0, "fold", name)
    info[PRED] = pred[PRED]
    info[TRUTH] = panel.set_index("report_date").loc[dates, TARGETS].to_numpy()
    info.attrs = pred.attrs
    return info


def check_match(reference_frame, actual):
    metadata = [c for c in actual if c not in PRED]
    pd.testing.assert_frame_equal(actual[metadata], reference_frame[metadata], check_dtype=False)


def audits(fn, panel, aug, sep, kind, state):
    checks = {}
    for saved, split in ((aug, CV5_FOLDS[-1]), (sep, TEST_SPLIT)):
        name, cutoff, end = split
        t = panel[panel.report_date <= cutoff].copy()
        future = pd.DataFrame({"report_date": pd.date_range(cutoff+DAY, end),
                               "is_quarter_end_month": False})
        replay = fn(t, future, cutoff)
        delta = abs(replay[PRED].to_numpy()-saved[PRED].to_numpy())
        checks[name+"_replay_max_fen"] = float(delta.max())
        np.testing.assert_array_equal(delta, 0.)
    flip = fn(t, future.assign(is_quarter_end_month=True), cutoff)
    delta = abs(flip[PRED].to_numpy()-sep[PRED].to_numpy())
    checks["future_quarter_flip_max_fen"] = float(delta.max())
    np.testing.assert_array_equal(delta, 0.)
    off = periodic.forecast(t, future, cutoff, kind, state, gate=False)
    delta = (sep[PRED].to_numpy()-off[PRED].to_numpy())/1.e6
    np.testing.assert_array_equal(delta[:, 0], 0.)
    c = calendar(future.report_date, future=True)
    assert not c.is_quarter_end_month.any()
    assert c.iloc[[3, 28]].pre2.all() and c.iloc[[4, 29]].pre1.all()
    assert c.iloc[5:8].holiday.all() and c.iloc[8].post and c.iloc[27].makeup
    assert c.iloc[28].long2 and c.iloc[29].long1
    p = sep.pred_purchase.to_numpy()
    checks["purchase_t2_above_t1"] = bool(p[3] > p[4] and p[28] > p[29])
    assert checks["purchase_t2_above_t1"]
    retention = np.select([c.holiday, c.work], [.73, 1.], default=.90)
    np.testing.assert_allclose(delta[:, 1]/retention, delta[0, 1], atol=1.e-10, rtol=0.)
    assert sep.attrs["redeem_break_gate"]
    checks["gate_on_minus_off_wan_yuan"] = {key: f(delta, axis=0).tolist()
                                            for key, f in (("mean", np.mean), ("min", np.min), ("max", np.max))}
    checks["gate_increment_pass"] = bool(delta[:, 1].min() >= 8 and delta[:, 1].max() <= 18)
    paths = sep.set_index("report_date")[PRED]/1.e6
    weekend, work = c.eval_slice.eq("normal_weekend"), c.eval_slice.eq("normal_workday")
    september = dict(mean_wan_yuan=paths.mean().tolist(),
                     normal_weekend_to_workday=(paths[weekend].mean()/paths[work].mean()).tolist(),
                     key_dates_wan_yuan={d.date().isoformat(): v.tolist()
                                         for d, v in paths[paths.index.day.isin(KEY_DAYS)].iterrows()})
    return checks, september


@threadpool_limits.wrap(limits=1)
def main():
    panel = load_panel()
    r4_5, r4_10, ref = reference()
    tables, slices = {R4: ref[0]}, {R4: ref[1]}
    failures = {}
    certs = pd.read_csv(EXPERIMENTS/R4/"target_break_gate_audit.csv", parse_dates=["cutoff_date"])
    for fn, family, kind, state in MODELS:
        name = fn.__name__
        dest = EXPERIMENTS/name
        print(f"Running {name}", flush=True)
        frames, origins = [], {}
        for split in [*CV5_FOLDS, *CV10_FOLDS, TEST_SPLIT]:
            frame = evaluate(fn, panel, split)
            origins[split[0]] = frame.attrs.copy()
            cert = certs[certs.fold.eq(split[0])]
            assert len(cert) == 5 and cert.cutoff_date.eq(split[1]).all()
            assert cert.redeem_break_gate.eq(int(frame.attrs["redeem_break_gate"])).all()
            frames.append(frame)
        cv5, cv10 = pd.concat(frames[:5], ignore_index=True), pd.concat(frames[5:-1], ignore_index=True)
        check_match(r4_5, cv5)
        check_match(r4_10, cv10)
        info = summary(cv5, cv10)
        tables[name], slices[name], gates = benchmark(cv5, cv10, info)
        checks, sep = audits(fn, panel, frames[4], frames[-1], kind, state)
        gates["gate_increment"] = checks["gate_increment_pass"]
        gates["bias_tighter_design_band"] = all(-3. <= slices[name][key] <= 1.
                                                for key in ("bias_P", "bias_R"))
        info.update(model_id=name, family=family, extra_meta=dict(worker="W27A", unit="fen",
                    evaluation="Development backtest. Calendar and level design refined on these folds.",
                    calibration="Disjoint settled 14-day blocks starting at the 2014-04-15 origin."),
                    quality_gates=gates, benchmark=tables[name], cv4_slices_and_bias=slices[name],
                    audits=checks, september=sep, origin_fits=origins)
        dest.mkdir(exist_ok=True)
        for filename, frame in (("oof_cv5", cv5), ("oof_cv10", cv10), ("test_201409", frames[-1])):
            frame.to_csv(dest/(filename+".csv"), index=False)
            stored = pd.read_csv(dest/(filename+".csv"), engine="pyarrow")
            np.testing.assert_array_equal(stored[PRED].to_numpy(), frame[PRED].to_numpy())
        (dest/"summary.json").write_text(json.dumps(info, indent=2, allow_nan=False)+"\n", encoding="utf-8")
        failures[name] = [k for k, passed in gates.items() if not passed]
        print("Replay and quarter flip (fen), gate on minus off (10k CNY)", checks)
        print(pd.DataFrame(sep["key_dates_wan_yuan"], index=["P", "R"]).T.round(2).to_string())
        print("Sep mean P/R, normal weekend/work P/R", sep["mean_wan_yuan"],
              sep["normal_weekend_to_workday"], flush=True)
    print("\nMJA five curves and fold pow2 scores\n"+pd.DataFrame(tables).T.round(2).to_string())
    print("\nCV4 slice pow2 and MJA signed median errors (%)\n"+pd.DataFrame(slices).T.round(2).to_string())
    if any(failures.values()):
        raise SystemExit(f"Unmet W27A gates: {failures}")


if __name__ == "__main__":
    main()
