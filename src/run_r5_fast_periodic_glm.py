"""Run W25A locally with python -m src.run_r5_fast_periodic_glm."""

from copy import copy
import json

import numpy as np
import pandas as pd

from . import cv, data, metrics
from .models import r5_fast_periodic_glm as model


TRUTH = ["true_purchase", "true_redeem"]
PARENT = dict(eb="r2_a1_unbiased_eb_noqend", macro="r2_a2_macro_yield_eb",
              glm="r2_a3_convex_metric_arith_glm", pf="r2_a4_adaptive_pf_holiday")
# Same grid for every family and every cutoff; the oracle sees validation truth
# only after forecasting. Its scale never enters a prediction or a fit decision.
ORACLE_SCALES = np.arange(25, 76, dtype=float)/50.
REPORT_DAYS = (5, 6, 7, 8, 9, 28, 29, 30)


def score_rows(frame):
    raw, oracle = [], []
    for _, g in frame.groupby("fold"):
        raw.append(metrics.evaluate_predictions(g))
        ratio = g[cv.PREDICTIONS].to_numpy()/g[TRUTH].to_numpy()
        err = np.abs(ORACLE_SCALES[:, None, None]*ratio-1.)
        oracle.append((30*metrics.score_pow15(err).mean(axis=1)).max(axis=0))
    scores = pd.DataFrame(raw).mean().to_dict()
    p, r = np.mean(oracle, axis=0)
    scores["shape_oracle_pow15"] = dict(P=p, R=r, total=float(np.array([p, r])@metrics.WEIGHTS))
    return scores


def summarize(directory):
    a, b = [pd.read_csv(directory/f"oof_{suite}.csv", engine="pyarrow")
            for suite in ("cv5", "cv10")]
    return {name: score_rows(rows) for name, rows in
            (("cv4", a[a.fold != "m201406"]), ("cv5", a), ("cv10", b), ("aug", a[a.fold == "m201408"]))}


def gradient_check():
    rng = np.random.default_rng(25)
    x = rng.normal(size=(80, 6))
    ratio = np.linspace(.57, 1.42, len(x))
    w = np.full(len(x), 1./len(x))
    offset = np.linspace(0., .03, len(x))
    penalty = model.CURVATURE*(x.T*(w*ratio**2))@x + .6*np.eye(x.shape[1])
    b = rng.uniform(-.02, .02, x.shape[1])
    params = (x, ratio, offset, w, penalty)
    _, grad = model.glm_objective(b, *params)
    step = 1.e-6
    numerical = [(model.glm_objective(b+v, *params)[0]-model.glm_objective(b-v, *params)[0])/(2*step)
                 for v in step*np.eye(len(b))]
    np.testing.assert_allclose(grad, numerical, atol=2e-7, rtol=0)
    joins = np.array([0., model.EPS, model.LIMIT-model.TAIL, model.LIMIT])
    joins = np.unique(np.r_[joins, -joins])
    a, da = model.smooth_loss(joins-step)
    b_loss, db = model.smooth_loss(joins+step)
    _, at = model.smooth_loss(joins)
    np.testing.assert_allclose(da, db, atol=.001)
    np.testing.assert_allclose((b_loss-a)/(2*step), at, atol=.0003)
    grid = np.linspace(-.35, .35, 70001)
    curvature = np.diff(model.smooth_loss(grid)[1])/np.diff(grid)
    assert curvature.min() >= -model.CURVATURE - 1.e-7
    return dict(max_abs_gradient_error=float(np.max(abs(grad-numerical))),
                data_loss_negative_curvature_bound=model.CURVATURE,
                sampled_min_curvature=float(curvature.min()))


def verify(kind, panel, saved, ledgers):
    cutoff, end = cv.TEST_SPLIT[1:]
    t, f = data.make_causal_split(panel, cutoff, end)
    want = saved[cv.PREDICTIONS].to_numpy()
    paths = {}
    for label, quarter, ledger in zip(("replay", "forced_false", "forced_true"),
                                      (None, False, True), ledgers, strict=True):
        future = f.copy()
        history = t
        if quarter is not None:
            future["is_quarter_end_month"] = quarter
            # Stray observed columns and a poisoned post-cutoff training tail
            # must be discarded even when a caller supplies them.
            future[list(data.TARGETS)] = -1.e18
            history = pd.concat([t, t.tail(1).assign(report_date=end, category4=1.e18,
                                                     total_purchase_amt=1.e18)], ignore_index=True)
        independent = model.Binding(kind, ledger)
        pred = independent(history, future, cutoff)
        aligned = cv._validated_predictions(pred, saved.report_date)
        paths[label] = aligned[cv.PREDICTIONS].to_numpy()
        np.testing.assert_array_equal(paths[label], want)
    assert model.event_type(f)[np.array(REPORT_DAYS)-1].tolist() == [
        "pre_short_1", "short_holiday", "short_holiday", "short_holiday", "post_holiday_1",
        "makeup_pre_sun", "pre_long_2", "pre_long_1"]
    examples = t[t.date_int.isin([20130929, 20131012, 20140504])]
    assert model.event_type(examples).tolist() == ["makeup_pre_sun", "makeup_sat", "makeup_post_sun"]
    cap = ledgers[0].at(cutoff)
    assert (cap["purchase_break_gate"], cap["redeem_break_gate"]) == (0., 1.)
    lift, detail = model.break_adjustment(t, f, cap)
    np.testing.assert_array_equal(lift[:, 0], np.zeros(len(f)))
    np.testing.assert_allclose(lift[:, 1], detail["redeem_work_lift_fen"]*model._retention(f),
                               rtol=0., atol=0.)
    assert .66 <= detail["capacity_share"] <= .70 and lift[:, 1].min() > 0.
    return dict(replay_max_abs_fen=float(np.abs(paths["replay"]-want).max()),
                future_quarter_true_vs_false_max_abs_fen=float(
                    np.abs(paths["forced_true"]-paths["forced_false"]).max()),
                checked_days=len(f), checked_targets=2)


def run(kind, panel, ledger, verification_ledgers, gradients):
    name = model.IDS[kind]
    root = data.ROOT/"experiments"
    dest = root/name
    fit = model.Binding(kind, ledger)
    cv.evaluate_and_save_model(name, model.FAMILIES[kind], fit, panel, run_cv10=True,
                               extra_meta=dict(worker="W25A", origin="fixed", unit="fen"))
    raw = summarize(dest)
    parent = summarize(root/PARENT[kind])
    sep = pd.read_csv(dest/"test_201409.csv", parse_dates=["report_date"], engine="pyarrow")
    checks = verify(kind, panel, sep, verification_ledgers)
    sept = sep.set_index(sep.report_date.dt.day)[cv.PREDICTIONS]/1e6
    targets = dict(cv4_raw=raw["cv4"]["total_score_pow15"] >= 146.,
                   cv10_raw=raw["cv10"]["total_score_pow15"] >= 136.,
                   cv4_shape=raw["cv4"]["shape_oracle_pow15"]["total"] >= 153.,
                   cv10_shape=raw["cv10"]["shape_oracle_pow15"]["total"] >= 146.)
    info = dict(model_id=name, family=model.FAMILIES[kind], scores=raw, quality_targets=targets,
                evaluation="Development backtest; levels and calibration design revised after inspecting earlier OOF runs.",
                target_floors=dict(cv4_raw=146., cv10_raw=136., cv4_shape=153., cv10_shape=146.),
                parent_id=PARENT[kind], parent_scores=parent,
                shape_oracle="One retrospective scale per target per fold, 0.50..1.50 step 0.02; equal folds.",
                september_10k_yuan=dict(day_mean=sept.mean().tolist(),
                    mid_autumn_mean=sept.loc[6:8].mean().tolist(),
                    dates={f"2014-09-{d:02}":sept.loc[d].tolist() for d in REPORT_DAYS}),
                checks=checks, origin_fits=fit.audits)
    if kind == "glm":
        info["gradient_check"] = gradients
    (dest/"metrics.json").write_text(json.dumps(info, ensure_ascii=False, indent=2, allow_nan=False)+"\n",
                                     encoding="utf-8")
    print(f"{name}  CV4 {raw['cv4']['total_score_pow15']:.2f}  CV10 {raw['cv10']['total_score_pow15']:.2f}"
          f"  shape {raw['cv4']['shape_oracle_pow15']['total']:.2f}/{raw['cv10']['shape_oracle_pow15']['total']:.2f}"
          f"  invariance/replay {list(checks.values())[:2]} fen", flush=True)


def main():
    # The general panel loader writes its cache on a miss. Use its in-memory
    # aggregation in that case to keep this worker's writes within its experiments.
    panel = data.load_daily_panel() if data.CACHE.is_file() else data._build_daily_panel()
    data._check_panel(panel)
    gradients = gradient_check()
    ledger = model.GateLedger()
    # Share immutable input bytes, then independently refit all gate/selection state.
    verification_ledgers = [copy(ledger) for _ in range(3)]
    for instance in verification_ledgers:
        instance.cache = {}
    for kind in model.IDS:
        print(f"Running {model.IDS[kind]}", flush=True)
        run(kind, panel, ledger, verification_ledgers, gradients)


if __name__ == "__main__":
    main()
