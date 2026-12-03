"""Causal direct tree forecasts in fen. Each origin is the close of a known day."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostRegressor, Pool

from ..cv import PREDICTIONS
from ..data import TARGETS


SEEDS = (17, 43, 71, 101, 139)
ORIGIN_STRIDE = len(SEEDS)
MAX_HORIZON = 30
CAL_FEATURES = (
    "dow", "dom", "dom_from_end", "dom_frac", "is_weekend", "is_workday", "is_offday",
    "is_statutory_holiday", "holiday_len", "holiday_day_idx", "is_holiday_first_day",
    "is_holiday_last_day", "is_makeup_workday", "is_makeup_sun", "is_makeup_sat",
    "days_to_next_holiday", "days_since_prev_holiday", "days_to_next_long_holiday",
    "days_since_prev_long_holiday", "is_post_holiday_workday_1", "is_post_holiday_workday_2",
    "is_pre_holiday_workday_1", "is_pre_holiday_workday_2", "is_pre_long_holiday_1",
    "is_pre_long_holiday_2", "workday_streak_pos", "offday_streak_len", "prev_offday_streak_len",
    "workday_idx_in_month", "workday_idx_from_month_end", "is_month_start", "is_month_end",
    "is_quarter_end_month", "is_payday_exact", "payday_shift_pre", "payday_shift_post",
)


def _calendar_features(days):
    features = days.loc[:, CAL_FEATURES].copy()
    makeup, returning = days["is_makeup_workday"], days["is_post_holiday_workday_1"]
    features["is_makeup_post_holiday"] = makeup & returning
    features["is_makeup_pre_holiday"] = makeup & ~returning
    for name, phase, harmonics in (("dow", days["dow"] / 7, 3), ("dom", days["dom_frac"], 4)):
        for k in range(1, harmonics + 1):
            angle = 2 * np.pi * k * phase
            features[f"{name}_sin_{k}"] = np.sin(angle)
            features[f"{name}_cos_{k}"] = np.cos(angle)
    return features.to_numpy(dtype=np.float32)


def _ordinary_median(y, ordinary, window):
    # The partial history fallback also allows the very first day to serve as an origin.
    return y.where(ordinary).rolling(window, min_periods=1).median().fillna(
        y.rolling(window, min_periods=1).median()
    )


def _make_rows(n, future_size, single):
    if single:
        # Cycle through lead times independently of amounts, weekday and origin state.
        # At inference labels 1..15 use a 15-day lag and later labels use the cutoff.
        target = np.arange(15, n)
        gap = np.minimum(target, np.maximum(15, 1 + (target * 17) % MAX_HORIZON))
        origin = target - gap
    else:
        grid = np.arange(n - 1)[:, None]
        targets = grid + np.arange(1, MAX_HORIZON + 1)
        valid = targets < n
        origin = np.broadcast_to(grid, targets.shape)[valid]
        target = targets[valid]
    horizon = np.arange(1, future_size + 1)
    future_target = n - 1 + horizon
    future_origin = np.full(future_size, n - 1)
    if single:
        future_origin = np.minimum(future_origin, future_target - 15)
    return np.r_[origin, future_origin], np.r_[target, future_target], len(target)


def _weights(days, targets, cutoff, origin_grid):
    # Each target contributes once in each seed's panel, including partial windows.
    date = days["report_date"].iloc[targets]
    age = (cutoff - date).dt.days.to_numpy()
    mature = date.ge("2014-03-01").to_numpy()
    special = days.iloc[targets]
    holiday = special["is_statutory_holiday"] | special["is_makeup_workday"]
    adjacent = special["is_pre_holiday_workday_1"] | special["is_post_holiday_workday_1"]
    recency = np.exp2(-age / 150) * np.where(mature, 1.0, 0.47)
    weight = np.where(holiday, 2.6 * np.maximum(recency, 0.50),
                      recency * np.where(adjacent, 1.7, 1.0))
    cell = targets if origin_grid is None else targets * ORIGIN_STRIDE + origin_grid
    weight /= np.bincount(cell)[cell]
    return weight


def _shared_state(history, ordinary):
    aum = history["tBalance"]
    purchase, redeem = (history[col] for col in TARGETS)
    p28, r28 = (_ordinary_median(y, ordinary, 28) for y in (purchase, redeem))
    daily_yield, shibor = history["mfd_daily_yield"], history["Interest_1_M"]
    state = pd.DataFrame({
        "aum_O": aum,
        "aum_growth_28d": aum / aum.shift(28) - 1,
        "active_users_O": history["active_users"],
        "new_users_28d_mean": history["new_users"].rolling(28, min_periods=1).mean(),
        "consume_share_28d": (history["consume_amt"] / redeem).rolling(28, min_periods=1).mean(),
        "tftocard_share_28d": (history["tftocard_amt"] / redeem).rolling(28, min_periods=1).mean(),
        "yield_O": daily_yield,
        "yield_diff_28d": daily_yield.diff(28),
        "shibor_1m_O": shibor,
        "shibor_on_O": history["Interest_O_N"],
        "shibor_3m_O": history["Interest_3_M"],
        # Daily income per 10,000 fen -> annualized percent, matching SHIBOR's units.
        "yield_minus_shibor1m_O": daily_yield * 3.65 - shibor,
        "shibor_1m_diff_14d": shibor.diff(14),
        "regime_mature": history["report_date"].ge("2014-02-25"),
        "net_flow_28d_ratio": (p28 - r28) / (p28 + r28),
    })
    return state.to_numpy(dtype=np.float32)


@dataclass
class TrainingSet:
    x: np.ndarray
    future_x: np.ndarray
    z: np.ndarray
    weight: np.ndarray
    initial: np.ndarray
    future_initial: np.ndarray
    restore: np.ndarray
    origin_grid: np.ndarray | None

    def for_seed(self, seed):
        if self.origin_grid is None:
            return self
        keep = self.origin_grid == SEEDS.index(seed)
        weight = self.weight[keep]
        return TrainingSet(self.x[keep], self.future_x, self.z[keep], weight / weight.mean(),
                           self.initial[keep], self.future_initial, self.restore, None)


def _design(train_df, future_df, cutoff_date, kind):
    cutoff = pd.Timestamp(cutoff_date)
    history = train_df.loc[train_df["report_date"] <= cutoff].reset_index(drop=True)
    dates = pd.DatetimeIndex(history["report_date"])
    forecast_dates = pd.DatetimeIndex(future_df["report_date"])
    if (history.empty or dates[-1] != cutoff or not dates.equals(pd.date_range(dates[0], cutoff))
            or not forecast_dates.equals(pd.date_range(cutoff + pd.Timedelta(days=1), periods=len(future_df)))):
        raise ValueError("Family D requires contiguous daily rows aligned to the cutoff")
    if len(history) < 31 or not 1 <= len(future_df) <= 31:
        raise ValueError("Family D needs at least 31 historical dates and a 1..31-day forecast")

    calendar_cols = ["report_date", *CAL_FEATURES]
    days = pd.concat([history[calendar_cols], future_df[calendar_cols]], ignore_index=True)
    origin, target, split = _make_rows(len(history), len(future_df), kind == "single")
    origin_grid = None if kind == "single" else origin[:split] % ORIGIN_STRIDE
    weight = _weights(days, target[:split], cutoff, origin_grid)
    weight /= weight.mean()
    ordinary = history["eval_slice"].eq("normal_workday")
    common = _shared_state(history, ordinary)[origin]
    calendar = _calendar_features(days)[target]
    target_dow = days["dow"].to_numpy(dtype=int)[target]
    is_holiday = days["is_statutory_holiday"].to_numpy()[target]
    is_makeup = days["is_makeup_workday"].to_numpy()[target]
    is_off = days["is_offday"].to_numpy()[target]

    for raw_col, label in zip(TARGETS, ("purchase", "redeem")):
        raw = history[raw_col]
        y = history[f"{label}_cap_200k"] if kind == "capped" else raw
        a14, a28, a49 = (_ordinary_median(y, ordinary, w) for w in (14, 28, 49))
        aum = history["tBalance"]
        whale = (history["top5_" + label] / raw).rolling(28, min_periods=1).mean()
        state = np.column_stack([a14, a28, a49, a14 / a49, a28 / aum, whale])[origin]

        # Both the same-weekday median and the starting seasonal estimate stop at O.
        off_ratio = (_ordinary_median(y, history["eval_slice"].eq("normal_weekend"), 28) / a28)
        off_ratio = off_ratio.to_numpy()[origin]
        same = np.column_stack([
            y.where(history["dow"] == dow).rolling(28, min_periods=1).median() / a28
            for dow in range(7)
        ])[origin, target_dow]
        class_ratio = np.where(is_off, off_ratio, 1.0)
        same = np.where(np.isfinite(same), same, class_ratio)
        initial = 0.75 * np.log(same) + 0.25 * np.log(class_ratio)
        initial = np.where(is_holiday, np.log(off_ratio), initial)
        initial = np.where(is_makeup, 0.5 * np.log(same), initial)

        x = np.ascontiguousarray(np.column_stack([
            calendar, target - origin, common, state, same, off_ratio,
        ]), dtype=np.float32)
        base = (aum if kind == "turnover" else a28).to_numpy()[origin]
        z = np.log(y.to_numpy()[target[:split]] / base[:split])
        restore = base[split:]
        if kind == "capped":
            log_scale = np.log(raw / y).rolling(42, min_periods=1)
            scale = np.exp(0.5 * log_scale.mean() + 0.5 * log_scale.median())
            restore = restore * scale.to_numpy()[origin[split:]]
        if kind == "turnover":
            # Estimate turnover on each historical day's contemporaneous AUM. The
            # booster still fits log(y_t / AUM_O), with a causal initial margin.
            typical_turnover = _ordinary_median(y / aum, ordinary, 28).to_numpy()[origin]
            initial = initial + np.log(typical_turnover)
        yield TrainingSet(x[:split], x[split:], z, weight, initial[:split], initial[split:],
                          restore, origin_grid)


def _lgb(data, seed, loss, alpha):
    train = lgb.Dataset(data.x, label=data.z, weight=data.weight, init_score=data.initial)
    params = dict(objective=loss, metric="None", num_threads=1, verbosity=-1,
                  learning_rate=0.03, num_leaves=9, max_depth=4, min_data_in_leaf=22,
                  feature_fraction=0.75, bagging_fraction=0.8, bagging_freq=1,
                  lambda_l1=0.4, lambda_l2=10.0, max_bin=31, seed=seed, alpha=alpha,
                  force_col_wise=True)
    booster = lgb.train(params, train, num_boost_round=72)
    return booster.predict(data.future_x, num_threads=1) + data.future_initial


def _cat(data, seed, loss):
    train = Pool(data.x, label=data.z, weight=data.weight, baseline=data.initial, thread_count=1)
    model = CatBoostRegressor(
        loss_function=loss, iterations=72, learning_rate=0.03, depth=4, l2_leaf_reg=15,
        border_count=24, bootstrap_type="Bernoulli", subsample=0.8, rsm=0.75,
        boost_from_average=False, random_seed=seed, thread_count=1, verbose=False,
        allow_writing_files=False,
    )
    model.fit(train)
    return model.predict(data.future_x, thread_count=1) + data.future_initial


def _xgb(data, seed):
    train = xgb.DMatrix(data.x, label=data.z, weight=data.weight, base_margin=data.initial, nthread=1)
    future = xgb.DMatrix(data.future_x, base_margin=data.future_initial, nthread=1)
    params = dict(objective="reg:pseudohubererror" if seed in SEEDS[:3] else "reg:absoluteerror",
                  base_score=0.0, eta=0.03, max_depth=3, min_child_weight=10,
                  reg_alpha=0.3, reg_lambda=10, subsample=0.8, colsample_bytree=0.75,
                  tree_method="hist", max_bin=32, seed=seed, nthread=1, verbosity=0)
    if params["objective"] == "reg:pseudohubererror":
        params["huber_slope"] = 0.3
    model = xgb.train(params, train, num_boost_round=104)
    return model.predict(future)


def _member(data, kind, target_idx, seed):
    data = data.for_seed(seed)
    if kind == "turnover":
        return _xgb(data, seed)
    if kind == "cat":
        return _cat(data, seed, "MAE")
    if kind == "capped":
        return 0.5 * (_lgb(data, seed, "regression_l1", 0.9)
                      + _cat(data, seed, "Huber:delta=0.15"))
    if kind == "quantile":
        return _lgb(data, seed, "quantile", (0.47, 0.45)[target_idx])
    if kind == "single":
        return _lgb(data, seed, "huber", 0.2)
    return _lgb(data, seed, "regression_l1", 0.9)


def _forecast(train, future, cutoff, kind):
    forecasts = {}
    with ThreadPoolExecutor(max_workers=len(SEEDS)) as pool:
        for k, data in enumerate(_design(train, future, cutoff, kind)):
            fits = [pool.submit(_member, data, kind, k, seed) for seed in SEEDS]
            mean_z = np.mean([job.result() for job in fits], axis=0)
            forecasts[PREDICTIONS[k]] = data.restore * np.exp(mean_z)
    return pd.DataFrame({"report_date": future["report_date"].to_numpy(), **forecasts})


def d1_lgbm_l1_direct(train_df, future_df, cutoff_date):
    return _forecast(train_df, future_df, cutoff_date, "l1")


def d2_lgbm_quantile_ratio(train_df, future_df, cutoff_date):
    return _forecast(train_df, future_df, cutoff_date, "quantile")


def d3_catboost_mae_direct(train_df, future_df, cutoff_date):
    return _forecast(train_df, future_df, cutoff_date, "cat")


def d4_xgb_huber_direct(train_df, future_df, cutoff_date):
    return _forecast(train_df, future_df, cutoff_date, "turnover")


def d5_gbdt_whale_capped_blend(train_df, future_df, cutoff_date):
    return _forecast(train_df, future_df, cutoff_date, "capped")


def d6_lgbm_huber_single(train_df, future_df, cutoff_date):
    return _forecast(train_df, future_df, cutoff_date, "single")


MODELS = {fn.__name__: fn for fn in (
    d1_lgbm_l1_direct, d2_lgbm_quantile_ratio, d3_catboost_mae_direct,
    d4_xgb_huber_direct, d5_gbdt_whale_capped_blend, d6_lgbm_huber_single,
)}

