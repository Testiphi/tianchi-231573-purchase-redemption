"""Run the Family D suite and print its fold and calendar-slice diagnostics."""

import os
import sys
from pathlib import Path
from time import perf_counter

sys.dont_write_bytecode = True
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Five seeds execute concurrently. Keep each native OpenMP fit on one thread.
os.environ.setdefault("OMP_NUM_THREADS", "1")

import pandas as pd

from src.cv import CV5_FOLDS, CV10_FOLDS, evaluate_and_save_model
from src.data import CACHE, ROOT, _build_daily_panel, _check_panel, load_daily_panel
from src.models.family_d_gbdt import MODELS, ORIGIN_STRIDE, SEEDS


DESCRIPTIONS = {
    "d1_lgbm_l1_direct": "LightGBM L1 on ordinary-workday 28-day median log ratios",
    "d2_lgbm_quantile_ratio": "LightGBM quantile 0.47 purchase / 0.45 redeem on median log ratios",
    "d3_catboost_mae_direct": "CatBoost depth-4 MAE on median log ratios",
    "d4_xgb_huber_direct": "XGBoost on log(target / origin AUM) with a causal turnover margin, 3 pseudo-Huber + 2 absolute-error seeds",
    "d5_gbdt_whale_capped_blend": "Equal log blend of capped LightGBM L1 and CatBoost Huber, 42-day raw/cap calibration",
    "d6_lgbm_huber_single": "LightGBM Huber, one training row per eligible target day, 15..30-day anchor gap",
}
SLICES = ("normal_workday", "normal_weekend", "statutory_holiday", "makeup_workday",
          "pre_holiday_workday", "post_holiday_return", "month_start_end")


def _reuse_forecast_prefix(predict):
    # Scoped to one model on one immutable panel. CV5 is evaluated before CV10.
    forecasts = {}

    def wrapped(history, future, cutoff):
        saved = forecasts.get(cutoff)
        if saved is not None:
            prefix = saved.iloc[:len(future)]
            if prefix["report_date"].equals(future["report_date"]):
                return prefix.copy()
        result = predict(history, future, cutoff)
        forecasts[cutoff] = result
        return result

    return wrapped


def _report_diagnostics(summary):
    overall, slices = {}, {}
    for key, folds in (("cv5", CV5_FOLDS), ("cv10", CV10_FOLDS)):
        for fold in folds:
            n = (fold.horizon_end - fold.cutoff_date).days
            overall[f"{key} {fold.name}"] = {"n": n, **summary[f"{key}_folds"][fold.name]}
        overall[f"{key} mean"] = summary[f"{key}_mean"]
        for name in SLICES:
            result = summary[f"{key}_by_slice"].get(name, {})
            slices[f"{key} {name}"] = {**result, "n": result.get("n_days", 0)}
    columns = {"n": "days", "p_score_lin": "P_lin", "r_score_lin": "R_lin",
               "total_score_lin": "lin", "total_score_composite": "comp",
               "p_mape": "P_MAPE", "r_mape": "R_MAPE", "w_mape": "W_MAPE",
               "p_bias": "P_bias", "r_bias": "R_bias", "hit_10pct": "hit10",
               "zero_days_p": "P_zero", "zero_days_r": "R_zero"}
    full = pd.DataFrame.from_dict({**overall, **slices}, orient="index").drop(columns="n_days")
    full.index.name = "evaluation"
    full.to_csv(ROOT / "experiments" / summary["model_id"] / "diagnostics.csv")
    for group in (overall, slices):
        frame = full.loc[list(group), list(columns)].rename(columns=columns)
        print(frame.to_string(float_format=lambda value: f"{value:.4f}", na_rep="-"))


def main():
    started = perf_counter()
    if CACHE.is_file():
        panel = load_daily_panel()
    else:
        # The shared loader writes its cache on a miss. Build in memory for this worker.
        panel = _build_daily_panel()
        _check_panel(panel)
    rows = []
    for name, predict in MODELS.items():
        start = perf_counter()
        print(f"\n{name}", flush=True)
        summary = evaluate_and_save_model(
            name, family="family_d_gbdt", fit_predict_fn=_reuse_forecast_prefix(predict),
            panel=panel, run_cv10=True,
            extra_meta={"description": DESCRIPTIONS[name], "seeds": list(SEEDS),
                        "training_origin_stride_days": None if name.startswith("d6_") else ORIGIN_STRIDE,
                        "seed_rotates_origin_grid": not name.startswith("d6_"),
                        "training_max_horizon": 30, "amount_unit": "fen"},
        )
        elapsed = perf_counter() - start
        _report_diagnostics(summary)
        row = {"model": name}
        for period, metrics in (("CV5", summary["cv5_mean"]), ("CV10", summary["cv10_mean"]),
                                ("Aug", summary["cv5_folds"]["m201408"])):
            for title, metric in (("lin", "total_score_lin"), ("comp", "total_score_composite"),
                                  ("wMAPE", "w_mape")):
                row[f"{period}_{title}"] = metrics[metric]
        rows.append({**row, "seconds": elapsed})
        print(f"Completed {name} in {elapsed:.2f}s", flush=True)
    print("\n" + pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"Family D elapsed {perf_counter() - started:.2f}s", flush=True)


if __name__ == "__main__":
    main()

