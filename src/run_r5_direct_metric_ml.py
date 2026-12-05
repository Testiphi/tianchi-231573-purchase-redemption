"""Run both W25C families, paired anchor controls and independent causality audits."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter

import numpy as np
import pandas as pd

from src import cv, data, metrics
from src.models import r5_direct_metric_ml as model


EXPERIMENTS = data.ROOT / "experiments"
R4 = "final_round4_ensemble"
PRED = cv.PREDICTIONS
TRUTH = ["true_purchase", "true_redeem"]
CURVES = ("lin", "pow15", "pow2", "exp")
SPLITS = {"cv5": cv.CV5_FOLDS, "cv10": cv.CV10_FOLDS, "sep": [cv.TEST_SPLIT]}
FILES = {"cv5": "oof_cv5.csv", "cv10": "oof_cv10.csv", "sep": "test_201409.csv"}
DEPENDENCIES = {"gbdt": ("lightgbm", "xgboost", "catboost"), "neural": ("torch",)}


def protected_hashes():
    files = (EXPERIMENTS/"leaderboard.csv", data.ROOT/"outputs/tc_comp_predict_table.csv")
    return {p.name: sha256(p.read_bytes()).hexdigest() for p in files}


def read_paths(name):
    return {key: pd.read_csv(EXPERIMENTS/name/filename, parse_dates=["report_date"],
                             converters=dict.fromkeys(PRED, float)) for key, filename in FILES.items()}


def objective_check(family):
    raw = np.linspace(-.10, .12, 15)
    relative = np.array([-.37,-.296,-.289,-.24,-.11,-.021,-.008,0,.005,.019,.12,.282,.288,.297,.34])
    label = model.LIMIT*np.tanh(raw/model.LIMIT)-np.log1p(relative)
    def loss(v):
        return 1-model.smooth_score(model.LIMIT*np.tanh(v/model.LIMIT)-label)
    grad, hess = model.loss_derivatives(raw, label)
    eps = 1e-6
    num_grad = (loss(raw+eps)-loss(raw-eps))/(2*eps)
    # At exact zero the cubic splice has a continuous Hessian with a kink in its derivative.
    num_hess = (model.loss_derivatives(raw+eps,label)[0]-model.loss_derivatives(raw-eps,label)[0])/(2*eps)
    np.testing.assert_allclose(grad, num_grad, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(hess, num_hess, rtol=2e-4, atol=1e-5)
    core = np.linspace(model.NEAR_ZERO, model.TAPER, 128)
    plain = (.5*metrics.score_pow15(core)+.25*metrics.score_pow2(core)+.25*metrics.score_exp(core))/10
    np.testing.assert_allclose(model.smooth_score(np.log1p(core)), plain, atol=1e-14)
    e = np.linspace(0, .4, 1001)
    score = model.smooth_score(np.log1p(e))
    assert score[0] == 1. and not np.any(np.diff(score) > 1e-14) and not np.any(score[e >= .30] > 1e-12)
    receipt = dict(max_gradient_abs_error=float(abs(grad-num_grad).max()),
                   max_hessian_abs_error=float(abs(hess-num_hess).max()),
                   max_interior_curve_difference=float(abs(model.smooth_score(np.log1p(core))-plain).max()))
    if family == "neural":
        import torch
        raw_t = torch.tensor(raw, requires_grad=True)
        ratio = model.LIMIT*torch.tanh(raw_t/model.LIMIT)-torch.tensor(label)
        score_t = model.smooth_score(ratio, torch)
        deriv, = torch.autograd.grad((1-score_t).sum(), raw_t, create_graph=True)
        second, = torch.autograd.grad(deriv.sum(), raw_t)
        np.testing.assert_allclose(grad, deriv.detach().numpy(), atol=1e-10)
        # abs() at exactly zero chooses a subgradient in PyTorch; only its first
        # derivative is used by the optimizer. Check both one-sided Hessians above.
        use = relative != 0.
        np.testing.assert_allclose(hess[use], second.detach().numpy()[use], atol=1e-8)
        receipt["autograd_verified"] = True
    return receipt


def exact(actual, ref):
    np.testing.assert_array_equal(actual.report_date.to_numpy(), ref.report_date.to_numpy())
    d = np.max(abs(actual[PRED].to_numpy()-ref[PRED].to_numpy()), axis=0)
    np.testing.assert_array_equal(d, [0., 0.])
    return d.tolist()


def check_inner_prefixes(panel):
    train, future = data.make_causal_split(panel, cv.TEST_SPLIT.cutoff_date, cv.TEST_SPLIT.horizon_end)
    full = model.History(train, future, cv.TEST_SPLIT.cutoff_date)
    checks = {}
    for n in (112, 245, 357, 392):
        origin = train.report_date.iat[n-1]
        t, f = data.make_causal_split(panel, origin, origin+pd.Timedelta(days=28))
        prefix = model.History(t, f, origin)
        a, b = full.training(n), prefix.training(n)
        for lhs, rhs in (*zip(a[:3], b[:3]), *zip(full.rows(n, 28), prefix.rows(n, 28))):
            np.testing.assert_array_equal(lhs, rhs)
        assert a[3] == b[3] and set(a[0][:,model.FEATURES.index("h")]) == set(range(1, 31))
        checks[str(origin.date())] = dict(**a[3], max_array_difference=0.)
    return checks


def replays(family, panel, saved):
    # Both sweeps start with empty model caches and repeat every calibration/fit.
    results = {}
    for change in ("replay", "flip_future_quarter"):
        call = model.Forecaster(family)
        checks = {}
        for suite, folds in SPLITS.items():
            for fold in folds:
                train, future = data.make_causal_split(panel, fold.cutoff_date, fold.horizon_end)
                if change == "flip_future_quarter":
                    future["is_quarter_end_month"] = ~future.is_quarter_end_month
                out = call(train, future, fold.cutoff_date)
                ref = saved[suite]
                if suite != "sep":
                    ref = ref.loc[ref.fold == fold.name]
                checks[fold.name] = exact(out, ref)
        results[change] = checks
        print(f"{family}: {change}, all {len(checks)} folds exact", flush=True)
    # Bypass the canonical split as an extra challenge: expose all future
    # observed fields and poison them in both arguments at a stressed rolling origin.
    fold = cv.CV10_FOLDS[6]
    dirty = panel.copy()
    after = dirty.report_date > fold.cutoff_date
    for i, col in enumerate(data.OBSERVED_COLUMNS, 1):
        dirty.loc[after, col] = -i * 1_000_003.
    future = dirty.loc[after & (dirty.report_date <= fold.horizon_end)].copy()
    out = model.Forecaster(family)(dirty, future, fold.cutoff_date)
    results["poison_future_observations"] = {fold.name: exact(out, saved["cv10"].loc[saved["cv10"].fold == fold.name])}
    return results


def control_paths(saved, controls):
    result = {}
    for suite, folds in SPLITS.items():
        frame = saved[suite].copy()
        for fold in folds:
            key = f"{fold.cutoff_date.date()}/{(fold.horizon_end-fold.cutoff_date).days}"
            mask = frame.fold.eq(fold.name) if suite != "sep" else np.ones(len(frame), dtype=bool)
            frame.loc[mask, PRED] = controls[key]
        result[suite] = frame
    return result


def scopes(paths):
    cv5 = paths["cv5"]
    return dict(CV4=cv5.loc[cv5.fold != "m201406"], CV5=cv5, CV10=paths["cv10"],
                Aug=cv5.loc[cv5.fold == "m201408"])


def fold_scores(frame):
    s = metrics.evaluate_predictions(frame)
    out = {k: s["total_score_"+k] for k in CURVES}
    out["steep_mix"] = .5*out["pow15"]+.25*out["pow2"]+.25*out["exp"]
    # Oracle 1: known aggregate level, retaining the forecast's daily shape.
    # Oracle 2: best possible constant scale per target under pow15. Between
    # successive y/p knots each positive-part power is convex, so a knot maximizes it.
    y, p = frame[TRUTH].to_numpy(), frame[PRED].to_numpy()
    ratio = p/y
    shape = abs(ratio*(y.sum(axis=0)/p.sum(axis=0))-1)
    out["shape_oracle_pow15"] = float(30*metrics.score_pow15(shape).mean(axis=0) @ metrics.WEIGHTS)
    grid_errors = abs(ratio[None,:,:] / ratio[:,None,:] - 1.)
    out["best_scale_oracle_pow15"] = float(30*metrics.score_pow15(grid_errors).mean(axis=1).max(axis=0) @ metrics.WEIGHTS)
    return out


def aggregate(frame):
    return pd.DataFrame([fold_scores(g) for _, g in frame.groupby("fold")]).mean().to_dict()


def r4_comparison(frame, ref):
    a = frame.merge(ref[["fold","report_date",*PRED,*TRUTH]], on=["fold","report_date"],
                    validate="one_to_one", suffixes=("", "_r4"))
    if len(a) != len(frame) or len(a) != len(ref):
        raise ValueError("Incomplete Round 4 alignment")
    y, p = a[TRUTH].to_numpy(), a[PRED].to_numpy()
    np.testing.assert_array_equal(y, a[[s+"_r4" for s in TRUTH]].to_numpy())
    r = a[[s+"_r4" for s in PRED]].to_numpy()
    err, ref_err = p/y-1, r/y-1
    def corrs(x, z):
        return [float(np.corrcoef(u, v)[0, 1]) for u, v in zip(x.T, z.T)]
    blend = a.copy()
    blend[PRED] = .8*r+.2*p
    return dict(relative_error_corr_PR=corrs(err, ref_err),
                weighted_relative_error_corr=float(np.corrcoef(err @ metrics.WEIGHTS, ref_err @ metrics.WEIGHTS)[0,1]),
                log_residual_corr_PR=corrs(np.log(p/y), np.log(r/y)),
                blend_80pct_R4_20pct_candidate=aggregate(blend))


def diagnostics(saved, anchor):
    reference = scopes(read_paths(R4))
    result = {}
    for version, paths in (("base_anchor", anchor), ("base_plus_model", saved)):
        audit = {}
        for scope, f in scopes(paths).items():
            audit[scope] = {**aggregate(f), **r4_comparison(f, reference[scope])}
            flagged = (f.report_date.dt.day.isin([1,5,10,15,20,25]) | f.is_month_end) & (f.report_date.dt.dayofweek >= 4)
            audit[scope]["dom_x_weekend_pooled"] = dict(rows=int(flagged.sum()), **fold_scores(f.loc[flagged]))
        audit["monthly"] = {name: fold_scores(f) for name, f in paths["cv5"].groupby("fold")}
        audit["rolling"] = {name: fold_scores(f) for name, f in paths["cv10"].groupby("fold")}
        sep = paths["sep"].set_index("report_date")[PRED]/1e6
        audit["september_wanyuan"] = dict(P_day=sep.iloc[:,0].mean(), R_day=sep.iloc[:,1].mean(),
                mid_autumn_mean_PR=sep.loc["2014-09-06":"2014-09-08"].mean().tolist(),
                days_PR={str(d.date()): row.tolist() for d, row in sep.iterrows()})
        result[version] = audit
    deltas = {}
    for scope in reference:
        a, b = result["base_anchor"][scope], result["base_plus_model"][scope]
        delta = {k: b[k]-a[k] for k in (*CURVES, "steep_mix","shape_oracle_pow15")}
        delta["pow15_improved"] = delta["pow15"] > 0.
        delta["r4_blend_pow15_minus_r4_anchor_blend"] = (
            b["blend_80pct_R4_20pct_candidate"]["pow15"]-a["blend_80pct_R4_20pct_candidate"]["pow15"])
        delta["r4_blend_pow15_minus_r4"] = b["blend_80pct_R4_20pct_candidate"]["pow15"]-aggregate(reference[scope])["pow15"]
        delta["dom_x_weekend_pooled_pow15"] = b["dom_x_weekend_pooled"]["pow15"]-a["dom_x_weekend_pooled"]["pow15"]
        deltas[scope] = delta
    result["paired_differences"] = deltas
    return result


def run_family(family):
    started = perf_counter()
    if data.CACHE.is_file():
        panel = data.load_daily_panel()
    else:
        panel = data._build_daily_panel()
        data._check_panel(panel)
    analytic = objective_check(family)
    binding = model.Forecaster(family)
    model_id = model.IDS[family]
    # Retain measured pilot results as provenance when upgrading an existing experiment.
    # This metadata is never passed to the fitting or calibration functions.
    dest = EXPERIMENTS/model_id/"metrics.json"
    history = {}
    if dest.is_file():
        old = json.loads(dest.read_text(encoding="utf-8"))
        history = old.get("development_history", {})
        revision = old["extra_meta"].get("revision", "uniform_inner_blocks")
        if revision != "calendar_aligned":
            history[revision] = {k:old[k] for k in ("base_anchor","base_plus_model","paired_differences")}
    def predict(t, f, cutoff):
        out = binding(t, f, cutoff)
        print(f"{family}: {cutoff.date()} +{len(f)} complete", flush=True)
        return out
    versions = {k: importlib.metadata.version(k) for k in ("numpy", "pandas", *DEPENDENCIES[family])}
    meta = dict(worker="W25C", revision="calendar_aligned", units="fen", features=list(model.FEATURES), versions=versions,
        seeds=list(model.TREE_SEEDS if family=="gbdt" else model.NET_SEEDS),
        objective="0.50*pow15 + 0.25*pow2 + 0.25*exp; C1 patches at 0-.015 and .285-.30",
        method=("Equal engine/seed bag. LightGBM/XGBoost exact derivative, Newton floor 12; CatBoost sensitivity-weighted RMSE."
                if family=="gbdt" else "Fourier features, explicit DOM x DOW/holiday gate, AdamW, 45/55 loss, delta L2=1.5."),
        calibration=binding.receipts)
    summary = cv.evaluate_and_save_model(model_id, "r5_direct_metric_"+family, predict, panel=panel, extra_meta=meta)
    evaluation_seconds = perf_counter()-started
    saved = read_paths(model_id)
    anchor = control_paths(saved, binding.controls)
    report = diagnostics(saved, anchor)
    checks = replays(family, panel, saved)
    payload = dict(**summary, **report, development_history=history, inner_prefix_checks=check_inner_prefixes(panel),
        objective_check=analytic, verification_max_abs_fen_PR=checks,
        evaluation_seconds=evaluation_seconds, elapsed_seconds=perf_counter()-started, protected_sha256=protected_hashes(),
        conventions=dict(scores="Equal fold means; CV4 excludes June; CV10 counts each origin/date.",
                     shape_oracle_pow15="Each evaluation fold and target is rescaled to its observed total, diagnostic only.",
                     best_scale_oracle_pow15="Each evaluation fold and target gets the ex-post score-optimal scale.",
                     correlation="Pearson signed prediction/truth-1, aligned on fold and day. P and R separately.",
                     selection="Fits and alpha use only prior observations. Development audits informed regime matching and removal of weekday/horizon aliasing; these folds are development evidence. R4 is diagnostic only."))
    dest.write_text(json.dumps(payload, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(f"{family}: audited in {payload['elapsed_seconds']:.1f}s", flush=True)


def interpreter(family):
    deps = DEPENDENCIES[family]
    if all(importlib.util.find_spec(s) is not None for s in deps):
        return [sys.executable]
    local = data.ROOT/".venv"/("Scripts/python.exe" if os.name=="nt" else "bin/python")
    candidates = [[str(local)], [shutil.which("python")], [shutil.which("py"), "-3"]]
    for cmd in candidates:
        if cmd[0] and Path(cmd[0]).is_file():
            check = subprocess.run([*cmd, "-c", f"import importlib.util as u; assert all(u.find_spec(s) for s in {deps!r})"],
                                   capture_output=True)
            if check.returncode == 0:
                return cmd
    raise RuntimeError(f"Missing a Python interpreter containing {deps}")


def run():
    before = protected_hashes()
    env = {**os.environ, **dict.fromkeys(("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS",
            "NUMEXPR_NUM_THREADS","PYTHONDONTWRITEBYTECODE"), "1"), "PYTHONHASHSEED": "25"}
    commands = [[*interpreter(family), "-m", "src.run_r5_direct_metric_ml", "--family", family]
                for family in model.IDS]
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(subprocess.run, cmd, cwd=data.ROOT, env=env, check=True) for cmd in commands]
        for job in jobs:
            job.result()
    if before != protected_hashes():
        raise RuntimeError("Leaderboard or submission changed during evaluation")
    for family, name in model.IDS.items():
        report = json.loads((EXPERIMENTS/name/"metrics.json").read_text(encoding="utf-8"))
        for label in ("base_anchor","base_plus_model"):
            print(f"{family} {label}", {s: round(report[label][s]["pow15"], 4) for s in ("CV4","CV5","CV10","Aug")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=model.IDS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    run_family(args.family) if args.family else run()
