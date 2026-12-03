"""Run W10, including paired benchmarks and uncached post-cutoff perturbation replays."""

import json
import os
from pathlib import Path
import sys
from time import perf_counter

sys.dont_write_bytecode = True
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd

from src.cv import PREDICTIONS, evaluate_and_save_model
from src.data import CACHE, OBSERVED_COLUMNS, ROOT, _build_daily_panel, _check_panel, load_daily_panel, make_causal_split
from src.metrics import evaluate_by_slice
from src.models.wave2_super_metric_opt import (
    BASIS_SEEDS, CAPS, COMPONENTS, MLP_SEEDS, MODELS, _prepare, _share_rates, check_gradients,
)


EXPERIMENTS = ROOT / "experiments"
BENCHMARKS = ("a1_eb_periodic_robust", "g3_nbeats_basis_net")
SPEC = {
    "g1": {"architecture": "EB calendar prior plus centered log-linear metric correction",
           "development": "30-day calendar centering added after an initial CV5 purchase-bias failure"},
    "g2": {"architecture": "whale-capped EB prior, role-specific restoration, 20-tanh MLP plus linear skip",
           "cap_fen_per_user": 20_000_000, "capped_columns": CAPS, "seeds": MLP_SEEDS,
           "labels": "uncapped aggregate fen", "macro": ["7-day yield", "1-month SHIBOR", "active-user growth"]},
    "g3": {"architecture": "five jointly fitted EB/log-linear components and a differentiable interest ledger",
           "components": COMPONENTS, "initialization": "five separate Huber IRLS fits",
           "aggregate_weights": [0.45, 0.55]},
    "g4": {"architecture": "weekly, monthly/DOM, event and nonlinear residual N-BEATS stacks",
           "backcast_days": 14, "seeds": BASIS_SEEDS, "hidden_units_per_stack": 8},
}


def _json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def _ledger_audit(train, forecast, cutoff):
    components = np.asarray(forecast.attrs["components"])
    amounts = forecast[PREDICTIONS].to_numpy()
    rates = _share_rates(train, forecast["report_date"].dt.day_of_week.to_numpy())
    openings = train["yBalance"].iloc[-2:].tolist()
    closing = float(train["tBalance"].iloc[-1])
    rows = []
    for day, (parts, rate, aggregate) in enumerate(zip(components, rates, amounts)):
        opening = closing
        lagged = openings[-2]
        share = rate * lagged
        p = parts[:2].sum() + share
        r = parts[2:5].sum()
        np.testing.assert_allclose([p, r, share], [*aggregate, parts[5]], rtol=2e-13, atol=1e-5)
        closing = opening + p - r
        if closing <= 0 or not np.isfinite(closing):
            raise AssertionError("Invalid recursively simulated balance")
        rows.append([cutoff, forecast["report_date"].iloc[-1], day + 1, forecast["report_date"].iloc[day], *parts, p, r,
                     opening, closing, lagged, rate, abs(share - parts[5])])
        openings.append(opening)
    return pd.DataFrame(rows, columns=["cutoff_date", "horizon_end", "horizon", "report_date", *COMPONENTS,
                                       "sim_share", *PREDICTIONS, "opening", "closing", "lagged_opening",
                                       "sim_share_rate", "ledger_abs_diff_fen"])


def _checked_callback(predict, panel, checks, ledgers):
    # Only the clean callback enters the evaluator. Refit from scratch with
    # deliberately corrupted future measurements, including extra future rows
    # passed as history. Identical fold requests can reuse this audited pair.
    cache = {}

    def callback(train, future, cutoff):
        key = (cutoff, future["report_date"].iloc[-1])
        if key in cache:
            return cache[key].copy()
        clean = predict(train, future, cutoff)
        later = panel.loc[panel["report_date"] > cutoff].copy()
        rng = np.random.default_rng(int(cutoff.strftime("%Y%m%d")))
        later[list(OBSERVED_COLUMNS)] = np.exp(rng.uniform(1., 24., (len(later), len(OBSERVED_COLUMNS))))
        noisy_future = future.merge(later[["report_date", *OBSERVED_COLUMNS]], on="report_date", validate="1:1")
        dirty = predict(pd.concat([train, later], ignore_index=True), noisy_future, cutoff)
        if not clean["report_date"].equals(dirty["report_date"]):
            raise AssertionError("Perturbation changed forecast dates")
        y = clean[PREDICTIONS].to_numpy()
        noisy_y = dirty[PREDICTIONS].to_numpy()
        if not np.isfinite(y).all() or (y <= 0.).any() or not np.array_equal(y, noisy_y):
            raise AssertionError(f"Invalid forecasts or nonzero perturbation delta at {cutoff.date()}")
        checks.append({"cutoff": str(cutoff.date()), "end": str(key[1].date()), "rows": len(y),
                       "perturbed_future_rows": len(later), "max_abs_diff_fen": float(np.max(np.abs(y-noisy_y))),
                       "min_prediction_fen": y.min(axis=0).tolist()})
        if "components" in clean.attrs:
            np.testing.assert_array_equal(clean.attrs["components"], dirty.attrs["components"])
            ledgers.append(_ledger_audit(train, clean, cutoff))
        cache[key] = clean
        return clean.copy()

    return callback


def _inner_replay(panel, mode):
    """Reconstruct historical training features under a genuinely truncated panel."""
    outer = pd.Timestamp("2014-08-31")
    train, future = make_causal_split(panel, outer, "2014-09-30")
    d = _prepare(train, future, outer, mode)[0]
    checks = []
    for before in ("2013-11-01", "2014-04-01", "2014-07-01"):
        i = d.cutoffs.searchsorted(pd.Timestamp(before)) - 1
        cutoff = d.cutoffs[i]
        rows = np.flatnonzero(d.origin == i)
        train, future = make_causal_split(panel, cutoff, cutoff + pd.Timedelta(days=len(rows)))
        f = _prepare(train, future, cutoff, mode)[1]
        pairs = [(d.x[rows], f.x), (d.base[rows], f.base), (d.state[i], f.state[0]),
                 (d.history[i], f.history[0])]
        pairs.extend((b[i], c[0]) for b, c in zip(d.backcast, f.backcast))
        if mode == "g3":
            pairs.extend([(d.interest[rows], f.interest),
                          (d.remittance[rows][:, rows].toarray(), f.remittance.toarray())])
        diff = max(float(np.max(np.abs(a-b))) for a, b in pairs)
        if diff != 0.:
            raise AssertionError(f"Historical feature replay differed at {cutoff}: {diff}")
        checks.append({"cutoff": str(cutoff.date()), "horizons": len(rows), "max_diff": diff})
    return checks


def _component_shares(ledger, panel):
    """Compare the composition of the five fitted flows to CV5 observed amounts."""
    validation = ledger.loc[ledger.cutoff_date.dt.is_month_end &
                            ledger.horizon_end.dt.is_month_end &
                            ledger.horizon_end.between("2014-04-30", "2014-08-31")]
    actual = panel.set_index("report_date").loc[validation.report_date, [*COMPONENTS, "share_amt"]]
    if len(actual) != 153 or not validation.report_date.is_unique:
        raise AssertionError("Component CV5 coverage mismatch")
    output = {}
    for j, col in enumerate([*COMPONENTS, "share_amt"]):
        group = [0, 1, 5] if j in (0, 1, 5) else [2, 3, 4]
        predicted = validation[[*COMPONENTS, "sim_share"]].to_numpy()
        observed = actual.to_numpy()
        output[col] = {"predicted_fraction_of_side": float(predicted[:, j].sum() / predicted[:, group].sum()),
                       "observed_fraction_of_side": float(observed[:, j].sum() / observed[:, group].sum())}
    return output


def _compare(summaries, dest):
    overall, by_slice = [], []
    for short, summary in summaries.items():
        model_id = summary["model_id"]
        august = summary["cv5_folds"]["m201408"]
        cv5 = summary["cv5_mean"]
        overall.append({"model": short, "model_id": model_id, "CV5": cv5["total_score_lin"],
                        "CV10": summary["cv10_mean"]["total_score_lin"], "August": august["total_score_lin"],
                        "CV5 composite": cv5["total_score_composite"], "CV5 purchase": cv5["p_score_lin"],
                        "CV5 redeem": cv5["r_score_lin"], "CV5 P bias %": 100*cv5["p_bias"],
                        "CV5 R bias %": 100*cv5["r_bias"]})
        aug_rows = pd.read_csv(EXPERIMENTS / model_id / "oof_cv5.csv")
        for period, slices in (("CV5", summary["cv5_by_slice"]), ("CV10", summary["cv10_by_slice"]),
                               ("August", evaluate_by_slice(aug_rows.loc[aug_rows.fold == "m201408"]))):
            for name, metrics in slices.items():
                by_slice.append({"period": period, "slice": name, "model": short, "model_id": model_id, **metrics})
    scores, slices = pd.DataFrame(overall), pd.DataFrame(by_slice)
    scores.to_csv(dest / "comparison.csv", index=False)
    slices.to_csv(dest / "comparison_by_slice.csv", index=False)
    print("\nFold-mean and August linear proxy points (30-day scale)", flush=True)
    print(scores.drop(columns="model_id").to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    table = slices.pivot(index=["period", "slice", "n_days"], columns="model", values="total_score_lin")
    for label in ("CV5", "CV10", "August"):
        print(f"\n{label} calendar slices, pooled linear proxy points")
        print(table.loc[label, list(summaries)].to_string(float_format=lambda x: f"{x:.2f}"))


def main():
    start = perf_counter()
    gradients = check_gradients()
    print("Finite differences", gradients, flush=True)
    if CACHE.is_file():
        panel = load_daily_panel()
    else:
        panel = _build_daily_panel()
        _check_panel(panel)
    summaries = {k: json.loads((EXPERIMENTS / b / "summary.json").read_text(encoding="utf-8"))
                 for k, b in zip(("A1", "Wave1-G3"), BENCHMARKS)}
    bias_ok = False
    for model_id, predict in MODELS.items():
        short = model_id.split("_")[1]
        checks, ledgers = [], []
        t = perf_counter()
        summary = evaluate_and_save_model(
            model_id, family="wave2_super_metric_opt", run_cv10=True, panel=panel,
            fit_predict_fn=_checked_callback(predict, panel, checks, ledgers),
            extra_meta={**SPEC[short], "gradient_check": gradients[short], "optimizer": "analytic L-BFGS-B",
                        "objective": "0.4 exp k=5 + 0.6 smooth capped linear + symmetric log pseudo-Huber + signed-bias penalty + ridge",
                        "anchor": "prefix-only EB shape, 21/28/49/mature log levels, purchase yield elasticity 0.65, workday-only quarter premium",
                        "perturbation_check": "validation.json"},
        )
        dest = EXPERIMENTS / model_id
        audit = {"gradient_check": gradients[short], "inner_feature_replays": _inner_replay(panel, short),
                 "perturbed_observed_columns": list(OBSERVED_COLUMNS),
                 "post_cutoff_refits": checks}
        if ledgers:
            ledger = pd.concat(ledgers, ignore_index=True)
            ledger.to_csv(dest / "component_paths.csv", index=False, date_format="%Y-%m-%d")
            audit["max_recursive_share_error_fen"] = float(ledger.ledger_abs_diff_fen.max())
            audit["cv5_component_shares"] = _component_shares(ledger, panel)
        if short == "g1":
            biases = {key: {k: summary[key][k] for k in ("p_bias", "r_bias")}
                      for key in ("cv5_mean", "cv5_pooled")}
            bias_ok = all(abs(x) <= 0.03 for pair in biases.values() for x in pair.values())
            audit["cv5_bias_gate"] = {"pass": bias_ok, "tolerance": 0.03, **biases}
        _json(dest / "validation.json", audit)
        summaries[short.upper()] = summary
        print(f"{model_id}: CV5 {summary['cv5_mean']['total_score_lin']:.2f}, "
              f"CV10 {summary['cv10_mean']['total_score_lin']:.2f}, "
              f"{len(checks)} exact perturbation replays, {perf_counter()-t:.1f}s", flush=True)
    _compare(summaries, EXPERIMENTS / next(iter(MODELS)))
    if not bias_ok:
        raise AssertionError("G1 purchase/redeem CV5 signed bias exceeded 3%; see validation.json")
    print(f"Total elapsed {perf_counter()-start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
