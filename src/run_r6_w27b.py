"""Run W27B and compare against frozen R4 forecasts. Exit nonzero on a failed gate."""

import sys

sys.dont_write_bytecode = True

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .models import r6_micro_ledger as m
from .models import r6_gam_ml as ml

MODELS = {
    m.r6_b1_tier_x_channel_decoupled: "r6_tier_channel",
    m.r6_b2_city_x_7channel_accounting: "r6_city_accounting",
    ml.r6_d1_spline_gam_decoupled_cn: "r6_spline_gam",
    ml.r6_d2_direct_metric_gbdt_resid: "r6_direct_metric_gbdt",
}
DEST = m.ROOT / "experiments"
REF = "final_round4_ensemble"
TRUTH = ["true_purchase", "true_redeem"]
CURVES = ["lin", "pow15", "pow2", "exp", "cos"]
WEIGHT = np.array([0.45, 0.55])
KEY_DAYS = [1, 4, 5, 6, 7, 8, 9, 10, 13, 14, 20, 21, 28, 29, 30]


@dataclass(frozen=True)
class Fold:
    name: str
    cutoff: pd.Timestamp
    end: pd.Timestamp


def rolling(s):
    d = pd.Timestamp(s)
    return Fold("r" + d.strftime("%Y%m%d"), d, d + 30 * m.DAY)


CV5_FOLDS = [
    Fold("m" + d.strftime("%Y%m"), d - m.DAY, d + pd.offsets.MonthEnd(0))
    for d in pd.date_range("2014-04-01", "2014-08-01", freq="MS")
]
CV10_FOLDS = [
    rolling("2014-" + s)
    for s in [
        "03-15",
        "03-31",
        "04-15",
        "04-30",
        "05-15",
        "05-31",
        "06-15",
        "06-30",
        "07-15",
        "08-01",
    ]
]
TEST_SPLIT = Fold("test_201409", pd.Timestamp("2014-08-31"), pd.Timestamp("2014-09-30"))


def score(f):
    ratio = f[m.PRED].to_numpy() / f[TRUTH].to_numpy() - 1
    e = abs(ratio)
    u = np.maximum(1 - e / 0.3, 0)
    curves = [
        u,
        u**1.5,
        u**2,
        np.maximum((np.exp(-6 * e) - np.exp(-1.8)) / -np.expm1(-1.8), 0),
        0.5 * (1 - np.cos(np.pi * u)),
    ]
    out = {}
    for name, curve in zip(CURVES, curves):
        p, r = 300 * curve.mean(axis=0)
        out.update(
            {f"p_score_{name}": p, f"r_score_{name}": r, f"total_score_{name}": WEIGHT @ [p, r]}
        )
    out["total_score_composite"] = np.mean([out["total_score_" + k] for k in CURVES])
    out["p_mape"], out["r_mape"] = e.mean(axis=0)
    out["w_mape"] = WEIGHT @ e.mean(axis=0)
    out["p_medape"], out["r_medape"] = np.median(e, axis=0)
    out["p_bias"], out["r_bias"] = ratio.mean(axis=0)
    out["hit_5pct"], out["hit_10pct"] = [WEIGHT @ (e <= v).mean(axis=0) for v in [0.05, 0.1]]
    out["zero_days_p"], out["zero_days_r"] = (e >= 0.30).sum(axis=0).astype(int).tolist()
    return out


def summary(f, suite):
    by = {k: score(g) for k, g in f.groupby("fold", sort=False)}
    slices = {k: dict(n_days=len(g), **score(g)) for k, g in f.groupby("eval_slice")}
    edges = f[f.is_month_start | f.is_month_end]
    slices["month_start_end"] = dict(n_days=len(edges), **score(edges))
    table = pd.DataFrame(by)
    result = {
        suite + "_folds": by,
        suite + "_mean": table.mean(axis=1).to_dict(),
        suite + "_pooled": score(f),
        suite + "_by_slice": slices,
    }
    if suite == "cv5":
        result["cv5_recent_weighted"] = (table @ [0.10, 0.15, 0.20, 0.25, 0.30]).to_dict()
    return result


def report(cv5, cv10):
    cv4 = cv5[cv5.fold.ne("m201406")]
    mja = cv4[cv4.fold.ne("m201404")]
    mature = cv10[cv10.fold.ge("r20140430")]
    s5 = {k: score(g)["total_score_pow2"] for k, g in cv5.groupby("fold")}
    s10 = {k: score(g)["total_score_pow2"] for k, g in cv10.groupby("fold")}
    out = {"MJA_" + k: score(mja)["total_score_" + k] for k in CURVES}
    out.update({"m" + str(i): s5[f"m20140{i}"] for i in range(4, 9)})
    out.update(
        CV4=np.mean([v for k, v in s5.items() if k != "m201406"]),
        CV10_all=np.mean(list(s10.values())),
        CV10_mature=score(mature)["total_score_pow2"],
        r20140615=s10["r20140615"],
    )
    out.update({k: score(g)["total_score_pow2"] for k, g in cv4.groupby("eval_slice")})
    for pop, label in [(mja, "MJA"), (mature, "CV10_mature")]:
        signed = pop[m.PRED].to_numpy() / pop[TRUTH].to_numpy() - 1
        for i, side in enumerate("PR"):
            out[label + "_bias_" + side] = float(np.median(signed[:, i]))
    for dow, side, label in [(0, 0, "Mon_P"), (4, 0, "Fri_P"), (5, 1, "Sat_R")]:
        at = mja.report_date.dt.day_of_week == dow
        out[label] = np.median(mja.loc[at, m.PRED[side]] / mja.loc[at, TRUTH[side]] - 1)
    return out


def quality(r, fn):
    hol = 115 if fn is m.r6_b1_tier_x_channel_decoupled else 110
    makeup = 120 if fn is m.r6_b2_city_x_7channel_accounting else 115
    limits = {
        "statutory_holiday": hol,
        "makeup_workday": makeup,
        "normal_weekend": 130,
        "r20140615": 94,
        "MJA_pow2": 132,
        "CV10_mature": 119,
    }
    gates = {k: bool(r[k] >= limit) for k, limit in limits.items()}
    gates.update({k: bool(-0.035 <= r[k] <= 0.015) for k in ("MJA_bias_P", "MJA_bias_R")})
    return gates


def dates(fold):
    return pd.date_range(fold.cutoff + m.DAY, fold.end)


def evaluate(fn, fold, panel, ledger):
    f = m.calendar(dates(fold), future=True)
    p = fn(panel, f, fold.cutoff, ledger=ledger)
    assert p.report_date.equals(f.report_date)
    if fold == TEST_SPLIT:
        return p
    result = f[["report_date", "eval_slice", "is_month_start", "is_month_end"]].copy()
    result.insert(0, "cutoff_date", fold.cutoff)
    result.insert(0, "fold", fold.name)
    result.insert(3, "horizon", np.arange(1, len(f) + 1))
    result[m.PRED] = p[m.PRED]
    result[TRUTH] = panel.set_index("report_date").loc[f.report_date, m.TARGET].to_numpy()
    result.attrs = p.attrs
    return result


def max_diff(a, b):
    pd.testing.assert_index_equal(pd.DatetimeIndex(a.report_date), pd.DatetimeIndex(b.report_date))
    v = float(np.abs(a[m.PRED].to_numpy(dtype=float) - b[m.PRED].to_numpy(dtype=float)).max())
    if v:
        raise AssertionError(f"Replay changed by {v} fen")
    return v


def reference(name):
    return pd.read_csv(DEST / REF / name, parse_dates=["report_date", "cutoff_date"])


def validate_standard(f, saved):
    pd.testing.assert_frame_equal(
        f.drop(columns=m.PRED).reset_index(drop=True),
        saved.drop(columns=m.PRED).reset_index(drop=True),
        check_dtype=False,
    )


def september(p, off):
    c = m.calendar(p.report_date, future=True)
    amounts = p[m.PRED].to_numpy() / 1e6
    diff = p[m.PRED].to_numpy() - off[m.PRED].to_numpy()
    weekday = c.eval_slice.eq("normal_workday")
    weekend = c.eval_slice.eq("normal_weekend")
    return dict(
        mean_10k_CNY=amounts.mean(axis=0).tolist(),
        ordinary_weekend_work_ratio=(
            amounts[weekend].mean(axis=0) / amounts[weekday].mean(axis=0)
        ).tolist(),
        all_offday_work_ratio=(
            amounts[~c.is_workday].mean(axis=0) / amounts[c.is_workday].mean(axis=0)
        ).tolist(),
        key_dates_10k_CNY={
            str(d.date()): a.tolist() for d, a in zip(c.report_date, amounts) if d.day in KEY_DAYS
        },
        gate_enabled_minus_disabled_fen=diff.tolist(),
        gate_mean_delta_fen=diff.mean(axis=0).tolist(),
        purchase_break_gate=p.attrs["purchase_break_gate"],
        cat4_gate=p.attrs["cat4_gate"],
    )


def check_loss():
    for x in [-0.31, -0.16, -0.004, 0.006, 0.12, 0.25, 0.26, 0.31]:
        h = 1e-6
        l, g, dd = ml.loss(x)
        a, b = ml.loss(x - h), ml.loss(x + h)
        np.testing.assert_allclose(
            [(b[0] - a[0]) / (2 * h), (b[1] - a[1]) / (2 * h)], [g, dd], rtol=1e-5, atol=1e-6
        )
    for v in [-1.0, -0.07, 0.15, 0.7]:
        g, _ = ml.tree_loss(v, 0.03)
        numerical = (
            ml.loss(np.log1p(0.08 * np.tanh(v + 1e-6)) - 0.03)[0]
            - ml.loss(np.log1p(0.08 * np.tanh(v - 1e-6)) - 0.03)[0]
        ) / 2e-6
        np.testing.assert_allclose(g, numerical, rtol=1e-6)


def main():
    check_loss()
    ledger = m.Ledger.read(TEST_SPLIT.cutoff)
    # The outer panel includes labels for scoring. Each model must enforce its own cutoff.
    panel = ledger.panel(TEST_SPLIT.cutoff)
    ref5, ref10 = [reference("oof_" + s + ".csv") for s in ("cv5", "cv10")]
    refsummary = json.loads((DEST / REF / "summary.json").read_text(encoding="utf-8-sig"))
    for f, suite in [(ref5, "cv5"), (ref10, "cv10")]:
        ours = summary(f, suite)
        for split, v in ours[suite + "_folds"].items():
            for k in CURVES:
                np.testing.assert_allclose(
                    v["total_score_" + k], refsummary[suite + "_folds"][split]["total_score_" + k]
                )
    results = {REF: report(ref5, ref10)}
    failures = {}
    for fn, family in MODELS.items():
        name = fn.__name__
        print(f"Fitting {name}", flush=True)
        tables, details, audits = {}, {}, {}
        scoped = ledger.prefix(TEST_SPLIT.cutoff)
        for suite, folds, saved in [("cv5", CV5_FOLDS, ref5), ("cv10", CV10_FOLDS, ref10)]:
            rows = []
            with m.fit_session():
                for fold in folds:
                    p = evaluate(fn, fold, panel, scoped)
                    details[fold.name] = p.attrs.copy()
                    p.attrs.clear()
                    rows.append(p)
            tables[suite] = pd.concat(rows, ignore_index=True)
            validate_standard(tables[suite], saved)
        p = evaluate(fn, TEST_SPLIT, panel, scoped)
        details[TEST_SPLIT.name] = p.attrs.copy()
        for fold in [CV5_FOLDS[-1], TEST_SPLIT]:
            cold = ledger.prefix(fold.cutoff)
            bounded = cold.panel(fold.cutoff)
            f = m.calendar(dates(fold), future=True)
            exposed = f.assign(
                **{k: -999999 for k in m.TARGET + ["category4", "mfd_daily_yield", "yBalance"]}
            )
            expected = (
                p if fold == TEST_SPLIT else tables["cv5"].loc[tables["cv5"].fold.eq(fold.name)]
            )
            replay = fn(bounded, exposed, fold.cutoff, ledger=cold)
            audits[fold.name + "_replay_max_abs_diff_fen"] = max_diff(replay, expected)
            if fold == TEST_SPLIT:
                flipped = fn(
                    bounded, exposed.assign(is_quarter_end_month=True), fold.cutoff, ledger=cold
                )
                audits["future_qend_max_abs_diff_fen"] = max_diff(flipped, replay)
                off = fn(bounded, f, fold.cutoff, ledger=cold, break_enabled=False)
        if fn is m.r6_b2_city_x_7channel_accounting:
            for fold in (*CV5_FOLDS, *CV10_FOLDS, TEST_SPLIT):
                attrs = details[fold.name]
                flows = pd.DataFrame(attrs["channels_fen"])
                actual = (
                    p
                    if fold == TEST_SPLIT
                    else next(
                        f[f.fold.eq(fold.name)]
                        for f in tables.values()
                        if fold.name in f.fold.values
                    )
                )
                np.testing.assert_array_equal(
                    actual[m.PRED],
                    np.column_stack(
                        [flows[m.CHANNEL[:3]].sum(axis=1), flows[m.CHANNEL[3:]].sum(axis=1)]
                    ),
                )
                np.testing.assert_array_equal(
                    np.sum(list(attrs["cohort_target_fen"].values()), axis=0), actual[m.PRED]
                )
                assert attrs["faq_cutoff_diff_fen"] == 0
            audits.update(
                faq_cutoff_max_diff_fen=0, seven_channel_max_diff_fen=0, seven_city_max_diff_fen=0
            )
        sep = september(p, off)
        delta = np.array(sep["gate_enabled_minus_disabled_fen"])
        assert (
            sep["purchase_break_gate"] == 0
            and sep["cat4_gate"] == 1
            and (delta[:, 0] == 0).all()
            and (delta[:, 1] > 0).all()
        )
        r = results[name] = report(tables["cv5"], tables["cv10"])
        flags = quality(r, fn)
        if fn is ml.r6_d2_direct_metric_gbdt_resid:
            controls = {}
            for suite, table in tables.items():
                control = table.copy()
                for k, g in table.groupby("fold"):
                    control.loc[g.index, m.PRED] = details[k]["anchor_fen"]
                controls[suite] = control
            audits["anchor"] = report(controls["cv5"], controls["cv10"])
        dest = DEST / name
        dest.mkdir(exist_ok=True)
        for suite, table in tables.items():
            table.to_csv(dest / f"oof_{suite}.csv", index=False)
        p.to_csv(dest / "test_201409.csv", index=False)
        doc = dict(
            model_id=name,
            family=family,
            extra_meta=dict(unit="fen", half_lives_days=[55, 210]),
            **summary(tables["cv5"], "cv5"),
            **summary(tables["cv10"], "cv10"),
            benchmark=r,
            quality_gates=flags,
            audits=audits,
            origins=details,
            september=sep,
        )
        (dest / "summary.json").write_text(
            json.dumps(doc, indent=2, allow_nan=False), encoding="utf-8"
        )
        failures[name] = [k for k, v in flags.items() if not v]
        print(
            name,
            "failed gates",
            failures[name],
            "MJA / mature",
            round(r["MJA_pow2"], 2),
            round(r["CV10_mature"], 2),
            "audit",
            {k: v for k, v in audits.items() if k != "anchor"},
            flush=True,
        )
        sanity = p.copy()
        sanity[m.PRED] /= 1e6
        sanity[["delta_P_fen", "delta_R_fen"]] = delta
        print(sanity[sanity.report_date.dt.day.isin(KEY_DAYS)].to_string(index=False), flush=True)
        print(
            "September means (10k CNY P/R)",
            sep["mean_10k_CNY"],
            "weekend/work",
            sep["ordinary_weekend_work_ratio"],
            "mean on-off fen",
            sep["gate_mean_delta_fen"],
            flush=True,
        )
    print(pd.DataFrame(results).round(4).to_string(), flush=True)
    if any(failures.values()):
        raise SystemExit("Quality gates missed: " + json.dumps(failures))


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
