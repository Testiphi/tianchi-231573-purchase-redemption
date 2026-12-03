"""Run W15 using frozen base predictions and write only the Phase 3 deliverables."""

import contextlib
import hashlib
import io
import json
from pathlib import Path
import re
import sys
from unittest.mock import patch

sys.dont_write_bytecode = True
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src import leaderboard
from src.calendar_cn import build_calendar_df
from src.cv import (CV5_FOLDS, CV10_FOLDS, DIAGNOSTICS, PREDICTIONS, RECENT_WEIGHTS,
                    _average_metrics, write_and_validate_submission)
from src.data import CACHE, ROOT, TARGETS, load_daily_panel
from src.ensemble_phase3 import (BLOCK, CONFIGS, GROUP, MODELS, N_BOOT, PAIRS, POWERS, TARGET_WEIGHT,
                                 S1, S2, S3, S4, S5, S6, S7, STRATEGIES, TOL, Engine,
                                 robust, robust_weights, scalar_calibration, split_folds, utility)
from src.metrics import CURVES, evaluate_by_slice, evaluate_predictions

EXPS = ROOT / "experiments"
FINAL = EXPS / "final_ensemble"
SCHEMES = {"cv5": CV5_FOLDS, "cv10": CV10_FOLDS}
FILES = {"cv5": "oof_cv5.csv", "cv10": "oof_cv10.csv", "sep": "test_201409.csv"}
NAMES = (*STRATEGIES, "trim20", "median", *(f"power_{p:g}" for p in POWERS))
TRUTH = ["true_purchase", "true_redeem"]
PRIMARY = [*(f"total_score_{c}" for c in CURVES), "total_score_composite",
           "w_mape", "p_score_lin", "r_score_lin", "p_bias", "r_bias", "zero_days"]

# Snapshot of the 62 source directories present when W15 began. Other workers
# can publish new experiments while this run is evaluating the frozen models.
SOURCE_DIRS = (
    "a1_eb_periodic_robust", "a2_joint_huber_glm", "a3_joint_l1_quantile",
    "a4_whale_capped_glm", "a5_turnover_anchor_glm", "b0_naive_dow_28d",
    "b1_comp_huber_simshare", "b1_periodic_factor_classic", "b2_comp_l1_simshare",
    "b2_log_ridge_calendar", "b3_comp_lgbm_simshare", "b4_comp_turnover_simshare",
    "c1_ucm_kalman_cal", "c2_sarimax_log_exog", "c3_stl_damped_ets_cal",
    "c4_harmonic_arma_turnover", "d1_lgbm_l1_direct", "d2_lgbm_quantile_ratio",
    "d3_catboost_mae_direct", "d4_xgb_huber_direct", "d5_gbdt_whale_capped_blend",
    "d6_lgbm_huber_single", "e1_svr_rbf_logratio", "e2_kernel_ridge_periodic",
    "e3_spline_quantile_gam", "e4_macro_turnover_huber", "f1_user_count_x_ticket",
    "f2_balance_tier_bottomup", "f3_recurring_schedule_hybrid", "f4_city_cohort_bottomup",
    "g1_direct_metric_loglinear", "g2_direct_metric_mlp", "g3_nbeats_basis_net",
    "g4_bagged_sklearn_mlp_ratio", "w25_a_unified_eb_500k", "w25_b_comp_segqend_simshare",
    "w25_c_sarimax_segqend_500k", "w25_e_gam_segqend_500k", "w25_f1_city_segqend_whale",
    "w25_f2_tier_segqend_whale", "w25_g1_metric_segqend_500k", "w2_a1_whale_eb_periodic",
    "w2_a2_holiday_qend_eb", "w2_a3_user_yield_eb", "w2_a4_whale_huber_qend_glm",
    "w2_b1_comp_eb_simshare", "w2_b2_comp_huber_qend_simshare", "w2_b3_comp_l1_qend_simshare",
    "w2_b4_comp_lgbm_resid_simshare", "w2_c1_sarimax_qend_yield", "w2_c2_kalman_ucm_qend_yield",
    "w2_d1_lgbm_resid_l1", "w2_d2_catboost_resid_mae", "w2_d3_xgb_resid_huber",
    "w2_d4_catboost_comp_simshare", "w2_e1_spline_gam_qend_whale", "w2_f1_tier_bottomup_qend",
    "w2_f2_city_bottomup_qend", "w2_g1_metric_loglinear_v2", "w2_g2_metric_residual_mlp_v2",
    "w2_g3_metric_end2end_comp", "w2_g4_metric_nbeats_v2",
)


def write_json(path, value):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def expected_frame(panel, schema):
    if schema == "sep":
        return pd.DataFrame({"report_date": pd.date_range("2014-09-01", periods=30)})
    result = []
    for fold in SCHEMES[schema]:
        dates = pd.date_range(fold.cutoff_date + pd.Timedelta(days=1), fold.horizon_end)
        frame = panel.loc[dates, [*DIAGNOSTICS[:1], *DIAGNOSTICS[2:], *TARGETS]].copy()
        frame.insert(0, "fold", fold.name)
        frame.insert(1, "cutoff_date", fold.cutoff_date.strftime("%Y-%m-%d"))
        frame.insert(3, "horizon", np.arange(1, len(frame) + 1))
        result.append(frame.rename(columns=dict(zip(TARGETS, TRUTH))))
    return pd.concat(result, ignore_index=True)


def load_models(panel):
    catalog = {}
    frames = {s: expected_frame(panel, s) for s in FILES}
    inputs = {s: {} for s in FILES}
    manifest = {}
    for directory in SOURCE_DIRS:
        path = EXPS / directory / "summary.json"
        raw_summary = path.read_bytes()
        summary = json.loads(raw_summary)
        name = summary["model_id"]
        manifest[directory] = {"model_id": name, "summary.json": hashlib.sha256(raw_summary).hexdigest()}
        if name in catalog:
            raise ValueError(f"Duplicate source model id {name}")
        catalog[name] = summary
        for scheme, filename in FILES.items():
            expected = frames[scheme]
            keys = ["report_date"] if scheme == "sep" else ["fold", "report_date"]
            content = (path.parent / filename).read_bytes()
            manifest[directory][filename] = hashlib.sha256(content).hexdigest()
            raw = pd.read_csv(io.BytesIO(content), parse_dates=["report_date"])
            if raw.duplicated(keys).any() or len(raw) != len(expected):
                raise ValueError(f"Missing or duplicate forecasts: {name}/{scheme}")
            raw = expected[keys].merge(raw, how="left", on=keys, validate="one_to_one")
            pd.testing.assert_frame_equal(raw[expected.columns], expected, check_dtype=False,
                                          check_exact=True, obj=f"{name}/{scheme} metadata")
            amounts = raw[PREDICTIONS].to_numpy()
            if not np.isfinite(amounts).all() or not (amounts > 0).all():
                raise ValueError(f"Invalid base forecast {name}/{scheme}")
            inputs[scheme][name] = amounts
    if len(catalog) != 62 or set(MODELS) - catalog.keys():
        raise ValueError(f"Expected the frozen 62-model inventory, found {len(catalog)}")
    logs = {s: np.log(np.stack([v[m] for m in MODELS], axis=1)) for s, v in inputs.items()}
    write_json(FINAL / "source_manifest.json", manifest)
    return catalog, frames, inputs, logs


def regimes(frame, calendar):
    cal = calendar.loc[frame.report_date]
    hol = cal.is_statutory_holiday | cal.is_pre_holiday_workday_1 | cal.is_pre_long_holiday_2
    makeup = cal.is_makeup_workday | cal.is_post_holiday_workday_1
    return np.select([makeup, hol], [2, 1], default=0)


def correlation_audit(engines):
    rows = []
    for scheme, engine in engines.items():
        for t, target in enumerate(("purchase", "redeem")):
            x = engine.design[:, :, t]
            corr = np.corrcoef(x.T)
            if np.any(np.triu(corr, 1) > 1 - 1e-12):
                raise ValueError(f"Redundant {target} forecasts in candidate pool")
            for i, name in enumerate(MODELS):
                for j, other in enumerate(MODELS):
                    rows.append(dict(scheme=scheme, target=target, kind="model_pair", model=name,
                                     other=other, paradigm=GROUP[name], other_paradigm=GROUP[other],
                                     correlation=corr[i, j], n_rows=len(x)))
            for g, pair in PAIRS.items():
                idx = [MODELS.index(m) for m in pair]
                other_idx = [i for i, m in enumerate(MODELS) if GROUP[m] != g]
                rows.append(dict(scheme=scheme, target=target, kind="paradigm", paradigm=g,
                                 correlation=corr[idx[0], idx[1]],
                                 mean_cross_paradigm_corr=corr[np.ix_(idx, other_idx)].mean(),
                                 mean_abs_log_residual=np.abs(x[:, idx]).mean(),
                                 mean_log_bias=x[:, idx].mean(), n_rows=len(x)))
    pd.DataFrame(rows).to_csv(FINAL / "candidate_correlations.csv", index=False)


def with_preds(frame, values):
    if not np.isfinite(values).all() or not (values > 0).all():
        raise ValueError("Incomplete or invalid ensemble predictions")
    out = frame.copy()
    out[PREDICTIONS] = values
    if "fold" in frame:
        out = out[["fold", "cutoff_date", *DIAGNOSTICS, *PREDICTIONS, *TRUTH]]
    return out


def metrics(frame):
    return {str(k): evaluate_predictions(g) for k, g in frame.groupby("fold", sort=True)}


def summarize(name, five, ten, meta):
    m5, m10 = metrics(five), metrics(ten)
    return dict(model_id=name, family="phase3_ensemble", extra_meta=meta, cv5_folds=m5,
                cv5_mean=_average_metrics(m5), cv5_recent_weighted=_average_metrics(m5, RECENT_WEIGHTS),
                cv5_pooled=evaluate_predictions(five), cv5_by_slice=evaluate_by_slice(five),
                cv10_folds=m10, cv10_mean=_average_metrics(m10), cv10_pooled=evaluate_predictions(ten),
                cv10_by_slice=evaluate_by_slice(ten))


def compare_rows(summary, kind):
    rows = []
    for scheme in SCHEMES:
        entries = [("mean", "fold_mean", summary[scheme + "_mean"]),
                   ("pooled", "pooled", summary[scheme + "_pooled"])]
        for scope, obj in (("fold", "folds"), ("slice", "by_slice")):
            entries.extend((scope, k, v) for k, v in summary[f"{scheme}_{obj}"].items())
        if scheme == "cv5":
            entries.append(("recent", "recent_weighted", summary["cv5_recent_weighted"]))
        for scope, key, scores in entries:
            rows.append(dict(model_id=summary["model_id"], kind=kind, scheme=scheme,
                             scope=scope, group=key, **scores,
                             zero_days=scores["zero_days_p"] + scores["zero_days_r"]))
    return rows


def choose(scores):
    """Judge incremental mechanisms against the same bagged geometric parent."""
    schemes = list(scores[S4])
    outcome = {}
    for name in STRATEGIES:
        eligible = True
        if name in (S5, S6, S7):
            for s in schemes:
                trial, base = scores[name][s], scores[S4][s]
                better = sum(trial["total_score_" + c] > base["total_score_" + c] + 1e-9
                             for c in CURVES)
                eligible &= (trial["total_score_composite"] > base["total_score_composite"] + 1e-9
                             and trial["w_mape"] <= base["w_mape"] + 1e-12
                             and all(trial["total_score_" + c] >= base["total_score_" + c] - 1e-9
                                     for c in ("pow2", "exp"))
                             and (name != S7 or better >= 3))
        outcome[name] = {"eligible": bool(eligible), "mean_composite": float(np.mean(
            [scores[name][s]["total_score_composite"] for s in schemes]))}
    best = max((n for n in STRATEGIES if outcome[n]["eligible"]),
               key=lambda n: outcome[n]["mean_composite"])
    for name in STRATEGIES:
        if outcome[name]["eligible"] and all(
            scores[name][s]["total_score_composite"] >= scores[best][s]["total_score_composite"] - TOL
            for s in schemes
        ):
            return name, outcome
    raise AssertionError("No eligible selection")


def outer_oof(engine):
    all_ix = np.arange(len(engine.frame))
    predictions = {name: np.full((len(all_ix), 2), np.nan) for name in NAMES}
    fits, audit = {}, []
    for fold, tr, val in split_folds(engine.frame, all_ix):
        fit = engine.fit(tr)
        fits[fold] = fit
        for name, values in fit.predict(engine.logs[val], engine.regime[val]).items():
            predictions[name][val] = values
        days = engine.frame.report_date
        audit.append(dict(fold=fold, held_start=str(days.iloc[val].min().date()),
                          held_end=str(days.iloc[val].max().date()), validation_rows=len(val),
                          train_rows=len(tr), purged_other_rows=len(days) - len(tr) - len(val),
                          shared_dates=len(set(days.iloc[tr]) & set(days.iloc[val])),
                          train_folds=sorted(set(engine.frame.fold.iloc[tr]))))
        print(f"{fold}  train={len(tr)}  validation={len(val)}  cap/lambda={fit.cap}/{fit.strength}",
              flush=True)
    return {k: with_preds(engine.frame, v) for k, v in predictions.items()}, fits, audit


def selector_audit(engine, outer):
    """Re-select strategy using solely the parent training scheme and dates.

    Inner strategy predictions themselves repeat all hyperparameter tuning,
    bootstrap, routing and calibration. This checks selection sensitivity without
    importing labels from the other, calendar-overlapping validation scheme.
    """
    oof = np.full_like(engine.truth, np.nan)
    picked = np.empty(len(oof), dtype=object)
    for fold, tr, val in split_folds(engine.frame, np.arange(len(oof))):
        inner = {n: np.full_like(engine.truth, np.nan) for n in STRATEGIES}
        for _, train, valid in split_folds(engine.frame, tr):
            inner_fit = engine.fit(train)
            pred = inner_fit.predict(engine.logs[valid], engine.regime[valid])
            for name in STRATEGIES:
                inner[name][valid] = pred[name]
        scores = {n: {"inner": _average_metrics(metrics(with_preds(engine.frame.iloc[tr], v[tr])))}
                  for n, v in inner.items()}
        chosen, _ = choose(scores)
        oof[val] = outer[chosen].iloc[val][PREDICTIONS].to_numpy()
        picked[val] = chosen
        print(f"Selection audit {fold} -> {chosen}", flush=True)
    result = with_preds(engine.frame, oof)
    result["inner_selected_strategy"] = picked
    return result


def stability(name, full, fits, cv10_fit):
    params = full.params(name)
    result = dict(final_cv5=params, fold_weights={s: {k: v.params(name) for k, v in fs.items()}
                                                  for s, fs in fits.items()},
                  full_cv10_stability_check=cv10_fit.params(name), stability={})
    if name == S2:
        result["stability"]["selected_pool_by_fold"] = {
            fold: f.params(name)["selected_top10"] for fold, f in fits["cv5"].items()}
        return result
    for target in ("purchase", "redeem"):
        weights = np.array(params[target])
        folds = np.array([f.params(name)[target] for f in fits["cv5"].values()])
        diff = abs(folds.mean(axis=0) - weights)
        result["stability"][target] = dict(cv5_mean=folds.mean(axis=0).tolist(),
            cv5_fold_min=folds.min(axis=0).tolist(), cv5_fold_max=folds.max(axis=0).tolist(),
            max_abs_full_minus_cv5_mean=float(diff.max()), l1_full_minus_cv5_mean=float(diff.sum()),
            max_abs_any_fold_minus_full=float(abs(folds - weights).max()),
            max_abs_full_cv5_minus_full_cv10=float(abs(weights - cv10_fit.params(name)[target]).max()),
            within_5pp_max_and_20pp_l1=bool(diff.max() <= .05 and diff.sum() <= .20))
    return result


def september_audit(frame, panel, logs):
    audit = panel.loc[frame.report_date, list(build_calendar_df().columns)].reset_index(drop=True)
    dates = audit.report_date
    audit["weekday"] = dates.dt.day_name().str[:3]
    audit["salary_window_10_15_16"] = dates.dt.day.isin([10, 15, 16])
    tags = ["is_month_start", "is_month_end", "is_statutory_holiday", "is_makeup_workday",
            "is_pre_holiday_workday_1", "is_pre_long_holiday_2", "is_post_holiday_workday_1",
            "is_payday_exact", "is_payday_shifted", "salary_window_10_15_16"]
    audit["calendar_tags"] = ["|".join(t for t in tags if row[t]) or "ordinary"
                              for _, row in audit.iterrows()]
    aug = panel.loc["2014-08-01":"2014-08-31"]
    ref = aug.groupby("dow")[list(TARGETS)].mean()
    official = np.rint(frame[PREDICTIONS].to_numpy()).astype("int64")
    for i, (name, target) in enumerate(zip(("purchase", "redeem"), TARGETS)):
        audit[name + "_fen"] = official[:, i]
        audit[name + "_wan"] = official[:, i] / 1e6
        leaders = np.exp(logs[:, :8, i])
        for stat, fn in (("min", np.min), ("median", np.median), ("max", np.max)):
            audit[f"{name}_{stat}_wan"] = fn(leaders, axis=1) / 1e6
        audit[f"spread_pct_{name}"] = 100 * leaders.std(axis=1, ddof=0) / leaders.mean(axis=1)
        audit[f"aug_same_dow_{name}_wan"] = audit.dow.map(ref[target]) / 1e6
        audit[f"{name}_vs_aug_same_dow_ratio"] = audit[name + "_wan"] / audit[f"aug_same_dow_{name}_wan"]
    opening = int(aug.iloc[-1].tBalance)
    audit["net_flow_fen"] = official[:, 0] - official[:, 1]
    audit["net_wan"] = audit.net_flow_fen / 1e6
    audit["aug31_actual_aum_fen"] = opening
    audit["implied_tBalance_fen"] = opening + audit.net_flow_fen.cumsum()
    audit["implied_aum_yi"] = audit.implied_tBalance_fen / 1e10
    return audit


def run_leaderboard():
    # Execute the repository's actual main and sort. Redirect only its single
    # write so the tracked, out-of-scope experiments/leaderboard.csv stays intact.
    original_csv = pd.DataFrame.to_csv
    dest = FINAL / "leaderboard.csv"
    def redirect(frame, path, *args, **kwargs):
        if Path(path) != EXPS / "leaderboard.csv":
            raise ValueError(f"Unexpected leaderboard write {path}")
        return original_csv(frame, dest, *args, **kwargs)
    with patch.object(pd.DataFrame, "to_csv", redirect), contextlib.redirect_stdout(io.StringIO()):
        leaderboard.main()
    board = pd.read_csv(dest)
    pos = int(board.index[board.model_id.eq("final_ensemble")][0]) + 1
    return {"position_by_repository_sort": pos, "entries": len(board),
            "cv5_linear_rank_with_ties": int(board.cv5_lin.rank(method="min", ascending=False).iloc[pos-1]),
            "first_model": str(board.model_id.iloc[0]), "first_cv5_linear": float(board.cv5_lin.iloc[0])}


def robust_weight_audit(weights, manifest):
    """Compare each fold fit on identical, unlabeled September inputs."""
    dirs = {v["model_id"]: EXPS / k for k, v in manifest.items()}
    audit = []
    stability_rows = pd.DataFrame({"model_id": MODELS})
    checks = {}
    scale_records, scale_oof = [], {}
    for s, filename in FILES.items():
        base = pd.read_csv(FINAL / filename)
        keys = ["report_date"] if s == "sep" else ["fold", "report_date"]
        aligned = [base[keys].merge(pd.read_csv(dirs[m] / filename)[keys + PREDICTIONS],
                                    on=keys, how="left", validate="one_to_one") for m in MODELS]
        logs = np.log(np.stack([b[PREDICTIONS] for b in aligned], axis=1))
        configs = ({"deployment": weights["final_cv5"]} if s == "sep" else weights["fold_weights"][s])
        recovered = np.zeros((len(base), 2))
        for label, params in configs.items():
            ix = np.arange(len(base)) if s == "sep" else np.flatnonzero(base.fold == label)
            chosen = [MODELS.index(m) for m in params["selected_top10"]]
            units = robust_weights(logs[ix], chosen)
            recovered[ix] = np.exp(np.einsum("nmt,nmt->nt", units / 12, logs[ix]))
        gap = abs(recovered - base[PREDICTIONS].to_numpy()).max()
        if gap > 1e-4:
            raise ValueError(f"Rank-weight reconstruction failed on {s}: {gap} fen")
        checks[s + "_max_replay_error_fen"] = float(gap)
        if s != "sep":
            # Matched calibration sensitivity on the actual winning parent, in
            # addition to the pre-specified S7-versus-S4 experiment.
            frame = base.assign(report_date=pd.to_datetime(base.report_date))
            truth = frame[TRUTH].to_numpy()
            calibrated = np.empty_like(recovered)
            for fold, tr, val in split_folds(frame, np.arange(len(frame))):
                secondary = utility(np.exp(logs[tr, 8:, :] - np.log(truth[tr, None, :]))).mean(axis=0)
                order = np.argsort(-(secondary @ TARGET_WEIGHT), kind="stable")[:2] + 8
                selected = list(range(8)) + order.tolist()
                if [MODELS[i] for i in selected] != configs[fold]["selected_top10"]:
                    raise AssertionError(f"Training-only top-ten replay failed: {s}/{fold}")
                p = robust(logs[tr], selected, .5)
                factors = [scalar_calibration(p[:, t], truth[tr, t]) for t in range(2)]
                calibrated[val] = recovered[val] * factors
                scale_records.append(dict(scheme=s, fold=fold, purchase_factor=factors[0],
                                          redeem_factor=factors[1]))
            scale_oof[s] = with_preds(frame, calibrated)
            continue
        unit_totals = {}
        sep_forecasts = {}
        configs = {"full_cv5": weights["final_cv5"], **weights["fold_weights"]["cv5"],
                   "full_cv10": weights["full_cv10_stability_check"]}
        for label, params in configs.items():
            chosen = [MODELS.index(m) for m in params["selected_top10"]]
            units = robust_weights(logs, chosen)
            unit_totals[label] = units.sum(axis=0)
            sep_forecasts[label] = np.exp(np.einsum("nmt,nmt->nt", units / 12, logs))
            for t, target in enumerate(("purchase", "redeem")):
                stability_rows[label + "_" + target + "_units_of_360"] = unit_totals[label][:, t]
            if label == "full_cv5":
                for i, date in enumerate(base.report_date):
                    for j, name in enumerate(MODELS):
                        audit.append(dict(report_date=date, model_id=name,
                                          purchase_weight_units_of_12=int(units[i, j, 0]),
                                          redeem_weight_units_of_12=int(units[i, j, 1])))
        fold_means = np.array([unit_totals[k] for k in weights["fold_weights"]["cv5"]]) / 360
        forecast_changes = np.array([sep_forecasts[k] / sep_forecasts["full_cv5"] - 1
                                     for k in weights["fold_weights"]["cv5"]])
        deployment = unit_totals["full_cv5"] / 360
        for t, target in enumerate(("purchase", "redeem")):
            mean = fold_means[:, :, t].mean(axis=0)
            diff = np.abs(mean - deployment[:, t])
            weights["stability"][target] = dict(full_september_mean=deployment[:, t].tolist(),
                cv5_mean=mean.tolist(), max_abs_full_minus_cv5_mean=float(diff.max()),
                l1_full_minus_cv5_mean=float(diff.sum()),
                max_abs_any_fold_minus_full=float(abs(fold_means[:, :, t] - deployment[:, t]).max()),
                max_abs_full_cv5_minus_full_cv10=float(abs(
                    unit_totals["full_cv10"][:, t] / 360 - deployment[:, t]).max()),
                mean_abs_fold_forecast_change_pct=float(100 * abs(forecast_changes[:, :, t]).mean()),
                max_abs_fold_forecast_change_pct=float(100 * abs(forecast_changes[:, :, t]).max()),
                within_5pp_max_and_20pp_l1=bool(diff.max() <= .05 and diff.sum() <= .20))
        weights["final_cv5"]["effective_september_weights"] = {
            "model_order": MODELS, "daily_denominator": 12, "days": audit,
            "mean_weight_denominator": 360, "purchase_numerators": unit_totals["full_cv5"][:, 0].tolist(),
            "redeem_numerators": unit_totals["full_cv5"][:, 1].tolist(),
            "ties": "stable ordering within the selected model list"}
    pd.DataFrame(audit).to_csv(FINAL / "september_model_weights.csv", index=False)
    stability_rows.to_csv(FINAL / "cv5_weight_stability.csv", index=False)
    write_json(FINAL / "ensemble_weights.json", weights)
    extra = summarize("matched_calibration_on_champion", scale_oof["cv5"], scale_oof["cv10"],
                      {"parent": S2, "fold_calibration_factors": scale_records})
    original = json.loads((FINAL / "summary.json").read_bytes())
    extra["delta_fold_mean"] = {s: {k: v - original[s + "_mean"][k]
                                    for k, v in extra[s + "_mean"].items()} for s in SCHEMES}
    write_json(FINAL / "champion_calibration_audit.json", extra)
    print("September mean log-weights and same-input fold replays, exact units / 360:\n",
          stability_rows.to_string(index=False), flush=True)
    return checks


def verify_outputs():
    manifest = json.loads((FINAL / "source_manifest.json").read_bytes())
    for directory, files in manifest.items():
        for filename, expected in files.items():
            if filename != "model_id":
                actual = hashlib.sha256((EXPS / directory / filename).read_bytes()).hexdigest()
                if actual != expected:
                    raise ValueError(f"Frozen source changed: {directory}/{filename}")
    summary = json.loads((FINAL / "summary.json").read_bytes())
    weights = json.loads((FINAL / "ensemble_weights.json").read_bytes())
    checks = robust_weight_audit(weights, manifest) if weights["champion"] == S2 else {}
    for folder in [FINAL, *(EXPS / name for name in STRATEGIES)]:
        scored = json.loads((folder / "summary.json").read_bytes())
        for s in SCHEMES:
            df = pd.read_csv(folder / FILES[s])
            measured = _average_metrics(metrics(df))
            for key, value in measured.items():
                np.testing.assert_allclose(value, scored[s + "_mean"][key], rtol=1e-11, atol=1e-12)
            if len(evaluate_by_slice(df)) != 7:
                raise AssertionError(f"Missing calendar slices: {folder.name}/{s}")
    lines = (ROOT / "outputs/tc_comp_predict_table.csv").read_bytes().decode("ascii").splitlines()
    dates = pd.date_range("2014-09-01", periods=30).strftime("%Y%m%d").tolist()
    if len(lines) != 30 or not all(re.fullmatch(r"[0-9]{8},[1-9][0-9]*,[1-9][0-9]*", v)
                                   for v in lines) or [v.split(",")[0] for v in lines] != dates:
        raise AssertionError("Official submission format mismatch")
    test = pd.read_csv(FINAL / FILES["sep"])
    fen = np.array([v.split(",")[1:] for v in lines], dtype="int64")
    np.testing.assert_array_equal(fen, np.rint(test[PREDICTIONS].to_numpy()))
    audit = pd.read_csv(FINAL / "september_day_by_day_audit.csv")
    np.testing.assert_array_equal(fen, audit[["purchase_fen", "redeem_fen"]])
    np.testing.assert_array_equal(audit.implied_tBalance_fen, audit.aug31_actual_aum_fen
                                  + np.cumsum(fen[:, 0] - fen[:, 1]))
    board = run_leaderboard()
    summary["extra_meta"]["leaderboard"] = board
    write_json(FINAL / "summary.json", summary)
    checks.update(source_hashes_verified=4 * len(manifest), source_models=len(manifest),
                  mean_metrics_recomputed_for_summaries=1 + len(STRATEGIES), slices_per_scheme=7,
                  submission_lines=30, ascending_exact_dates=True, positive_integer_fen=True,
                  no_header_or_index=True, forecast_equals_official_and_aum_reconciled=True,
                  leaderboard=board)
    write_json(FINAL / "verification.json", checks)
    verification_tables()
    print("Verified:", checks, flush=True)


def verification_tables():
    comparison = pd.read_csv(FINAL / "lofo_comparison.csv")
    header = ["model_id", "scheme", "group", *PRIMARY]
    mean = comparison.loc[comparison.scope.eq("mean"), header + ["kind"]].copy()
    counts = comparison.loc[comparison.scope.eq("pooled"), ["model_id", "scheme", "zero_days"]]
    mean = mean.drop(columns="zero_days").merge(counts, on=["model_id", "scheme"], validate="one_to_one")
    top = mean.query("kind == 'single' and scheme == 'cv5'").nlargest(5, "total_score_lin")
    tables = [("Nested fold means. Errors and biases are fractions; zero_days is the pooled count.",
               mean[mean.model_id.isin((*NAMES, *MODELS, *top.model_id))][header].sort_values("scheme",
                                                                                            kind="stable")),
              ("Seven calendar slices for every ensemble. Month edges overlap the other slices.",
               comparison.query("scope == 'slice' and kind == 'ensemble'")[header + ["n_days"]]),
              ("Paired changes against the bagged geometric parent.",
               pd.read_csv(FINAL / "paired_deltas.csv")[["model_id", "scheme", *PRIMARY[:-1]]])]
    if (FINAL / "cv5_weight_stability.csv").is_file():
        tables.append(("Exact mean log-weight numerators on the same 30 September days; denominator 360.",
                       pd.read_csv(FINAL / "cv5_weight_stability.csv")))
    audit = pd.read_csv(FINAL / "september_day_by_day_audit.csv")
    tables.append(("September forecast in ten-thousand yuan; AUM in hundred-million yuan.",
                   audit[["report_date", "weekday", "eval_slice", "purchase_wan", "redeem_wan", "net_wan",
                          "spread_pct_purchase", "spread_pct_redeem", "implied_aum_yi"]]))
    report = "\n\n".join(title + "\n" + df.to_string(index=False, float_format=lambda x: f"{x:.8f}")
                          for title, df in tables)
    (FINAL / "verification_tables.txt").write_text(report + "\n", encoding="utf-8")
    print(report, flush=True)


def leakage_replay():
    """Poison held-date labels at *every* origin and refit all seven estimators."""
    manifest = json.loads((FINAL / "source_manifest.json").read_bytes())
    dirs = {v["model_id"]: EXPS / k for k, v in manifest.items()}
    calendar = build_calendar_df()
    report = []
    for scheme in SCHEMES:
        filename = FILES[scheme]
        frame = pd.read_csv(FINAL / filename, parse_dates=["report_date"])
        keys = ["fold", "report_date"]
        aligned = [frame[keys].merge(pd.read_csv(dirs[m] / filename, parse_dates=["report_date"]),
                                     on=keys, validate="one_to_one")[PREDICTIONS] for m in MODELS]
        logs = np.log(np.stack(aligned, axis=1))
        regimes_all = regimes(frame, calendar)
        controls = {name: frame[keys].merge(pd.read_csv(EXPS / name / filename, parse_dates=["report_date"]),
                                             on=keys, validate="one_to_one")[PREDICTIONS].to_numpy()
                    for name in STRATEGIES}
        for fold, train, valid in split_folds(frame, np.arange(len(frame))):
            poisoned = frame.copy()
            affected = frame.report_date.between(frame.report_date.iloc[valid].min(),
                                                 frame.report_date.iloc[valid].max())
            if affected.iloc[train].any():
                raise AssertionError("Training contains a poison date")
            poisoned.loc[affected, TRUTH] = frame.loc[affected, TRUTH].to_numpy() * [5.31, .17]
            fit = Engine(poisoned, logs, regimes_all).fit(train)
            result = fit.predict(logs[valid], regimes_all[valid])
            errors = {n: float(np.abs(controls[n][valid] - result[n]).max()) for n in STRATEGIES}
            if max(errors.values()) > 1e-4:
                raise AssertionError(f"Held-date poison changed predictions for {scheme}/{fold}: {errors}")
            report.append(dict(scheme=scheme, fold=fold, held_rows=len(valid),
                               all_origin_rows_poisoned=int(affected.sum()), max_error_fen=errors))
            print(f"Held-label replay {fold}: {int(affected.sum())} rows, max {max(errors.values()):.3g} fen",
                  flush=True)
    write_json(FINAL / "leakage_replay.json", report)


def main():
    if not CACHE.is_file():
        raise FileNotFoundError("Phase 3 needs the existing read-only daily panel cache")
    FINAL.mkdir(exist_ok=True)
    panel = load_daily_panel().set_index("report_date", drop=False)
    catalog, frames, inputs, logs = load_models(panel)
    engines = {s: Engine(frames[s], logs[s], regimes(frames[s], panel)) for s in SCHEMES}
    correlation_audit(engines)
    outer, fits, audits = {}, {}, {}
    for s, engine in engines.items():
        outer[s], fits[s], audits[s] = outer_oof(engine)
    write_json(FINAL / "purge_audit.json", audits)
    full = {s: e.fit(np.arange(len(e.frame))) for s, e in engines.items()}
    sep_pred = full["cv5"].predict(logs["sep"], regimes(frames["sep"], panel))
    scores, rows, summaries = {}, [], {}
    for name in NAMES:
        meta = {"oof": "nested LOFO-CV5 and date-purged LOFO-CV10", "pool": MODELS,
                "source_models_validated": len(catalog), "training_composite": [.35, .25, .20, .20],
                "training_curve_order": ["lin", "pow15", "exp", "cos"],
                "reporting_composite": "repository equal mean of all five curves"}
        summary = summarize(name, outer["cv5"][name], outer["cv10"][name], meta)
        summaries[name] = summary
        scores[name] = {s: summary[s + "_mean"] for s in SCHEMES}
        rows.extend(compare_rows(summary, "ensemble" if name in STRATEGIES else "variant"))
        if name in STRATEGIES:
            folder = EXPS / name
            folder.mkdir(exist_ok=True)
            for s in SCHEMES:
                outer[s][name].to_csv(folder / FILES[s], index=False)
            with_preds(frames["sep"], sep_pred[name]).to_csv(folder / FILES["sep"], index=False)
            write_json(folder / "summary.json", summary)
            write_json(folder / "ensemble_weights.json", stability(name, full["cv5"], fits, full["cv10"]))
    for name in catalog:
        # Recompute all comparator metrics from the aligned frozen rows.
        summary = summarize(name, *(with_preds(frames[s], inputs[s][name]) for s in SCHEMES), None)
        for s in SCHEMES:
            for k in PRIMARY[:-1]:
                if not np.isclose(summary[s + "_mean"][k], catalog[name][s + "_mean"][k], atol=1e-8):
                    raise ValueError(f"Stale base metrics for {name}/{s}/{k}")
        rows.extend(compare_rows(summary, "single"))
    champion, decision = choose(scores)
    summary = summarize("final_ensemble", *(outer[s][champion] for s in SCHEMES),
                        {**summaries[champion]["extra_meta"], "champion": champion,
                         "selection": decision, "deployment_training": "full CV5 only"})
    rows.extend(compare_rows(summary, "final"))
    comparison = pd.DataFrame(rows)
    comparison.to_csv(FINAL / "lofo_comparison.csv", index=False)
    for s in SCHEMES:
        outer[s][champion].to_csv(FINAL / FILES[s], index=False)
    in_sample = full["cv5"].predict(logs["cv5"], engines["cv5"].regime)[champion]
    with_preds(frames["cv5"], in_sample).to_csv(FINAL / "oof_cv5_insample_ref.csv", index=False)
    test = with_preds(frames["sep"], sep_pred[champion])
    test.to_csv(FINAL / FILES["sep"], index=False)
    weights = stability(champion, full["cv5"], fits, full["cv10"])
    weights.update(champion=champion, fit_grid_cap_lambda=CONFIGS, near_tie_points=TOL,
                   bootstrap_replicates=N_BOOT, bootstrap_block_days=BLOCK)
    write_json(FINAL / "ensemble_weights.json", weights)
    write_json(FINAL / "summary.json", summary)
    audit = september_audit(test, panel, logs["sep"])
    audit.to_csv(FINAL / "september_day_by_day_audit.csv", index=False)
    write_and_validate_submission(test, "outputs/tc_comp_predict_table.csv")
    board = run_leaderboard()
    deltas = []
    for name in (S5, S6, S7):
        for s in SCHEMES:
            base, trial = scores[S4][s], scores[name][s]
            deltas.append(dict(model_id=name, scheme=s, reference=S4, eligible=decision[name]["eligible"],
                               **{k: trial[k] - base[k] for k in base}))
    pd.DataFrame(deltas).to_csv(FINAL / "paired_deltas.csv", index=False)
    print("Champion:", champion, "leaderboard:", board, flush=True)
    selection = {}
    for s, engine in engines.items():
        ref = selector_audit(engine, outer[s])
        ref.to_csv(FINAL / f"selection_audit_oof_{s}.csv", index=False)
        selection[s] = {"fold_mean": _average_metrics(metrics(ref)), "decisions": dict(
            ref.groupby("fold").inner_selected_strategy.first()), "by_slice": evaluate_by_slice(ref)}
    summary["extra_meta"].update(leaderboard=board, training_only_family_selection_audit=selection)
    write_json(FINAL / "summary.json", summary)
    verify_outputs()
    leakage_replay()
    print("Training-only family selection audit:", {s: v["fold_mean"]["total_score_composite"]
                                                   for s, v in selection.items()}, flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
