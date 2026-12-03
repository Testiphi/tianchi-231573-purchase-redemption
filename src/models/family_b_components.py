"""Five daily flow forecasts in fen, coupled to an aggregate interest ledger."""

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.linear_model import QuantileRegressor


COMPONENTS = ("purchase_bal_amt", "purchase_bank_amt", "consume_amt", "tftobal_amt", "tftocard_amt")
MATURE = pd.Timestamp("2014-03-01")
CARD_START = pd.Timestamp("2013-09-01")
MEDIAN = (0.5,) * len(COMPONENTS)
QUANTILES = {
    "median": MEDIAN,
    "lower_transfers": (0.50, 0.50, 0.50, 0.48, 0.48),
    "bias_adjusted": (0.40, 0.40, 0.50, 0.48, 0.48),
    "higher_flows": (0.52, 0.52, 0.50, 0.52, 0.52),
}
DEFAULT_QUANTILES = "bias_adjusted"
EVENTS = (
    "is_statutory_holiday", "is_makeup_workday", "is_pre_holiday_workday_1",
    "is_post_holiday_workday_1", "is_pre_holiday_workday_2", "is_post_holiday_workday_2",
    "is_pre_long_holiday_1", "is_pre_long_holiday_2",
)
OUTPUT = ["report_date", "pred_purchase", "pred_redeem"]


def _weighted_quantile(values, weights, q):
    order = np.argsort(values)
    w = weights[order]
    return np.interp(q * w.sum(), w.cumsum() - 0.5 * w, values[order])


def _calendar_matrix(frame):
    """Column scales give sparse DOM and event terms stronger coefficient shrinkage."""
    dow = frame["dow"].to_numpy(int)
    dom = frame["dom"].to_numpy(int)
    end = frame["dom_from_end"].to_numpy(int)
    phase = 2 * np.pi * (dom - 1) / frame["days_in_month"].to_numpy()
    holiday = frame["is_statutory_holiday"].to_numpy(bool)
    quarter = frame["is_quarter_end_month"].to_numpy(bool)
    early = frame["report_date"].lt(MATURE).to_numpy()
    return np.column_stack([
        2.0 * np.eye(7)[dow], np.eye(7)[dow] * early[:, None],
        0.65 * np.sin(phase), 0.65 * np.cos(phase),
        0.5 * np.sin(2 * phase), 0.5 * np.cos(2 * phase),
        0.56 * np.eye(31)[dom - 1], 0.48 * (end[:, None] == np.arange(4)),
        0.55 * frame["is_payday_exact"], 0.35 * frame["is_payday_shifted"],
        frame[list(EVENTS)].to_numpy(float) * [1.4, 0.95, 0.9, 0.9, 0.55, 0.55, 0.45, 0.45],
        holiday * (dow >= 5), 0.65 * (frame["holiday_len"] >= 7),
        0.45 * frame["is_holiday_first_day"], 0.45 * frame["is_holiday_last_day"],
        quarter, quarter * np.clip((dom - 7) / 10, 0, 1), quarter * (end < 7),
    ])


def _regime_weights(train):
    age = (train["report_date"].iloc[-1] - train["report_date"]).dt.days.to_numpy()
    mature = train["report_date"].ge(MATURE).to_numpy()
    event = train[list(EVENTS)[:6]].any(axis=1).to_numpy()
    return np.where(mature, 0.5 ** (age / 140.0), np.where(event, 0.53, 0.17))


def _huber_predict(x, y, weights, xf):
    """Fixed-scale Huber loss with an unpenalized intercept and ridge coefficients."""
    design = np.column_stack([np.ones(len(x)), x])
    penalty = np.diag([0.0] + [2.0] * x.shape[1])
    w = weights
    previous = np.zeros(design.shape[1])
    for _ in range(35):
        weighted = design.T * w
        beta = np.linalg.solve(weighted @ design + penalty, weighted @ y)
        if np.max(np.abs(beta - previous)) < 1e-6:
            break
        previous = beta
        errors = np.abs(y - design @ beta)
        w = weights * np.minimum(1.0, 0.18 / np.maximum(errors, 1e-10))
    return beta[0] + xf @ beta[1:]


def _log_level_path(residuals, dates, horizon, component, q):
    """Robust location on mature data and bounded, asymptotically flat log growth."""
    age = (dates.iloc[-1] - dates).dt.days.to_numpy()
    recent = age <= 69
    vals, days = residuals[recent], age[recent]
    old, new = (days >= 21) & (days < 49), days < 21
    drift = 0.0
    if old.sum() >= 10 and new.sum() >= 10:
        slope = (np.median(vals[new]) - np.median(vals[old])) / (days[old].mean() - days[new].mean())
        cap = 0.005 if component == "consume_amt" else 0.0025
        strength = 0.85 if component == "consume_amt" else 0.42
        drift = strength * cap * np.tanh(slope / cap)
    half_life = 16.0 if component in ("consume_amt", "purchase_bank_amt") else 23.0
    weights = 0.5 ** (days / half_life)
    adjusted = vals + drift * np.minimum(days, 30)
    if q is None:
        center = _weighted_quantile(adjusted, weights, 0.5)
        level = np.average(np.clip(adjusted, center - 0.30, center + 0.30), weights=weights)
    else:
        level = _weighted_quantile(adjusted, weights, q)
    return level + drift * 19.0 * (-np.expm1(-horizon / 19.0))


def _linear_paths(train, future, turnover, quantiles):
    x, xf = _calendar_matrix(train), _calendar_matrix(future)
    weights = _regime_weights(train)
    normal = ~train[list(EVENTS)[:4]].any(axis=1)
    horizon = np.arange(1, len(future) + 1)
    paths = []
    for j, component in enumerate(COMPONENTS):
        values = train[component]
        if turnover:
            values = values / train["yBalance"].where(train["yBalance"] > 0)
        ok = values.gt(0) & np.isfinite(values)
        if component == "tftocard_amt":
            ok &= train["report_date"] >= CARD_START
        logs = np.log(values.where(ok))
        # Offline detrending uses only the supplied training fold. Skip event days
        # when estimating the local background, so a long holiday keeps its signal.
        # Estimate the slowly changing turnover background across quarter ends.
        # The GLM can then learn quarter-end pressure even when the product was growing.
        log_aum = np.log(train["yBalance"].where(train["yBalance"] > 0))
        detrend = logs if turnover else logs - log_aum
        reference = normal & ~(train["is_quarter_end_month"] & (train["dom"] >= 15))
        background = detrend.where(reference).rolling(57, center=True, min_periods=5).median()
        if not turnover:
            background = background + log_aum
        valid = (ok & background.notna()).to_numpy()
        y = (logs - background).to_numpy()[valid]
        q = None if quantiles is None else quantiles[j]
        both = np.vstack([x, xf])
        if q is None:
            seasonal = _huber_predict(x[valid], y, weights[valid], both)
        else:
            model = QuantileRegressor(quantile=q, alpha=0.0022, solver="highs")
            model.fit(x[valid], y, sample_weight=weights[valid])
            seasonal = model.predict(both)
        level_start = MATURE if train["report_date"].iloc[-1] >= MATURE else CARD_START
        # Pre-March origins exist only inside the tree's historical training examples.
        mature = (ok & train["report_date"].ge(level_start)).to_numpy()
        if not mature.any():
            raise ValueError("Component levels need positive mature-regime observations")
        residual = logs.to_numpy()[mature] - seasonal[:len(train)][mature]
        level = _log_level_path(residual, train.loc[mature, "report_date"], horizon, component, q)
        paths.append(np.exp(level + seasonal[len(train):]))
    return np.column_stack(paths)


def _tree_calendar(frame):
    fields = ["dow", "dom", "dom_from_end", "dom_frac", "is_weekend", "is_workday",
              "holiday_len", "holiday_day_idx", *EVENTS, "is_payday_exact", "is_payday_shifted",
              "days_to_next_holiday", "days_since_prev_holiday", "workday_idx_in_month",
              "workday_idx_from_month_end", "prev_offday_streak_len", "is_quarter_end_month"]
    return frame[fields].to_numpy(dtype=float)


def _origin_features(history):
    """Summarize flow composition, direction, AUM and macro data at a tree origin."""
    if history["report_date"].iloc[-1] >= MATURE:
        history = history.loc[history["report_date"] >= MATURE]
    history = history.tail(84)
    flows = history[list(COMPONENTS)]
    previous = flows.iloc[-42:-14]
    trend = (np.log(flows.tail(14).mean() / previous.mean()).clip(-0.5, 0.5).to_numpy()
             if len(previous) >= 7 else np.zeros(len(COMPONENTS)))
    sums = flows.tail(21).sum().to_numpy()
    shares = sums / np.repeat([sums[:2].sum(), sums[2:].sum()], [2, 3])
    aum = history["tBalance"]
    yields = history["mfd_daily_yield"]
    macro = [np.log(aum.iloc[-1]), np.log(aum.iloc[-1] / aum.iloc[-min(22, len(history))]),
             yields.iloc[-1], yields.iloc[-1] - yields.iloc[-min(22, len(history))],
             history["Interest_1_W"].iloc[-1]]
    state = np.column_stack([shares, trend, np.log(flows.tail(21).mean() / aum.iloc[-1])])
    return state, np.asarray(macro)


def _tree_paths(train, future):
    """Historical multi-horizon examples repeat the same cutoff-only forecasting task."""
    train_cal, future_cal = _tree_calendar(train), _tree_calendar(future)
    weights = _regime_weights(train)
    log_actual = np.log(train[list(COMPONENTS)].where(train[list(COMPONENTS)] > 0)).to_numpy()
    dates = train["report_date"]
    first = dates.searchsorted(CARD_START) + 20
    blocks, residuals, date_ids = [], [], []
    origins = list(range(first, len(train) - 1, 6)) + [len(train) - 1]
    for origin in origins:
        test = origin == len(train) - 1
        ids = np.arange(origin + 1, min(origin + 32, len(train)))
        if dates.iloc[origin] < MATURE and not test:
            ids = ids[dates.iloc[ids].lt(MATURE).to_numpy()]
        if not test and (len(ids) == 0 or (MATURE <= dates.iloc[origin] < MATURE + pd.Timedelta(days=6))):
            continue
        cal = future_cal if test else train_cal[ids]
        past = train.iloc[:origin + 1]
        # Fit the denominator afresh at each historical origin, including all
        # detrending and level calibration. Held-out target dates never set their anchor.
        calendar = future if test else train.iloc[ids]
        anchor = np.log(_linear_paths(past, calendar, turnover=False, quantiles=None))
        state, macro = _origin_features(past.loc[past["report_date"].ge(CARD_START)
                                                  & past["tftocard_amt"].gt(0)])
        base = np.column_stack([cal, np.arange(1, len(cal) + 1), np.tile(macro, (len(cal), 1))])
        features = [np.column_stack([base, np.tile(s, (len(cal), 1))]) for s in state]
        if test:
            future_features, future_anchor = features, anchor
        else:
            blocks.append(features)
            residuals.append(log_actual[ids] - anchor)
            date_ids.extend(ids)
    targets = np.vstack(residuals)
    coverage = np.bincount(date_ids, minlength=len(train))
    # Equivalent total weight per historical target date, regardless of origin count.
    mature = dates.ge(MATURE).to_numpy()
    weights = weights * np.where(mature, 1.0, 0.32)
    w = weights[date_ids] / coverage[date_ids] * 5
    # A March origin has few mature responses for a residual correction. Its
    # forecast consequently borrows more of the cutoff-fitted calendar anchor.
    residual_weight = mature.sum() / (mature.sum() + 55)
    paths = []
    for j in range(len(COMPONENTS)):
        x = np.vstack([block[j] for block in blocks])
        valid = np.isfinite(targets[:, j])
        bag = []
        for seed in (19, 41, 73):
            tree = LGBMRegressor(objective="regression_l1", n_estimators=95, learning_rate=0.035,
                                 max_depth=3, num_leaves=7, min_child_samples=35, reg_lambda=3.0,
                                 subsample=0.8, subsample_freq=1, colsample_bytree=0.83,
                                 deterministic=True, force_col_wise=True, n_jobs=1,
                                 verbosity=-1, random_state=seed)
            tree.fit(x[valid], targets[valid, j], sample_weight=w[valid])
            bag.append(tree.booster_.predict(future_features[j], num_threads=1))
        paths.append(np.exp(future_anchor[:, j] + residual_weight * np.mean(bag, axis=0)))
    return np.column_stack(paths)


def _forecast_yield(train, horizon):
    logs = np.log(train["mfd_daily_yield"].dropna().tail(49).to_numpy())
    slow_level = pd.Series(logs).ewm(span=14, adjust=False).mean().iloc[-1]
    level = 0.5 * (np.median(logs[-3:]) + slow_level)
    # A slow and a fast slope suppress one-day quotation spikes. Exponentially
    # decaying increments bound the entire forecast even after a steep decline.
    fast = (np.median(logs[-7:]) - np.median(logs[-21:-14])) / 14
    slow = (np.median(logs[-7:]) - np.median(logs[-42:-28])) / 31.5
    slope = 0.0035 * np.tanh((0.4 * fast + 0.6 * slow) / 0.0035)
    h = np.arange(1, horizon + 1)
    return np.exp(level + slope * (1 - 0.94 ** h) / (1 - 0.94))


def _simulate(train, future, paths, turnover):
    base = train["yBalance"].shift(2) * train["mfd_daily_yield"] / 10_000
    mature = train["report_date"].ge(MATURE) & base.gt(0) & train["share_amt"].gt(0)
    ratio = (train.loc[mature, "share_amt"] / base[mature]).tail(70)
    dow = train.loc[ratio.index, "dow"].to_numpy()
    factors = np.empty(7)
    center = np.median(ratio)
    for day in range(7):
        group = ratio[dow == day]
        factors[day] = ((len(group) * group.median() + center) / (len(group) + 1)
                        if len(group) else center)
    rate = _forecast_yield(train, len(future))
    # On horizon one, opening(t-2) is the penultimate historical opening.
    openings = train["yBalance"].iloc[-2:].tolist()
    closing = train["tBalance"].iloc[-1]
    rows = []
    for h, day in enumerate(future["dow"].to_numpy(int)):
        opening = closing
        flow = paths[h] * opening if turnover else paths[h]
        share = openings[-2] * rate[h] * factors[day] / 10_000
        purchase, redeem = flow[:2].sum() + share, flow[2:].sum()
        closing = opening + (purchase - redeem)
        if not np.isfinite(closing) or closing <= 0:
            raise ValueError("Invalid simulated closing balance")
        rows.append([*flow, share, opening, closing, rate[h], openings[-2], factors[day],
                     purchase, redeem])
        openings.append(opening)
    frame = pd.DataFrame(rows, columns=[*COMPONENTS, "share_amt", "yBalance", "tBalance",
                                        "mfd_daily_yield", "share_lag2_opening", "share_weekday_factor",
                                        "pred_purchase", "pred_redeem"])
    frame.insert(0, "report_date", future["report_date"].to_numpy())
    return frame


def forecast_components(train_df, future_df, cutoff_date, model_id, quantiles=None):
    """Return forecasts and ledger diagnostics. Observed inputs stop at cutoff_date."""
    cutoff = pd.Timestamp(cutoff_date)
    if cutoff < MATURE:
        raise ValueError("A Family B forecast needs mature-regime history at its cutoff")
    train = train_df.loc[train_df["report_date"] <= cutoff].sort_values("report_date", ignore_index=True)
    future = future_df.sort_values("report_date", ignore_index=True)
    if train.empty or train["report_date"].iloc[-1] != cutoff:
        raise ValueError("Missing closing balance at the forecast origin")
    expected = pd.date_range(cutoff + pd.Timedelta(days=1), periods=len(future))
    if not len(future) or not pd.DatetimeIndex(future["report_date"]).equals(expected):
        raise ValueError("Ledger forecasts require consecutive future dates")
    turnover = model_id == "comp_turnover_simshare"
    if model_id == "comp_lgbm_simshare":
        paths = _tree_paths(train, future)
    elif model_id in ("comp_huber_simshare", "comp_l1_simshare", "comp_turnover_simshare"):
        q = QUANTILES[quantiles or DEFAULT_QUANTILES] if model_id == "comp_l1_simshare" else None
        paths = _linear_paths(train, future, turnover, q)
    else:
        raise ValueError(f"Unknown Family B model {model_id!r}")
    return _simulate(train, future, paths, turnover)


def comp_huber_simshare(train_df, future_df, cutoff_date):
    return forecast_components(train_df, future_df, cutoff_date, "comp_huber_simshare")[OUTPUT]


def comp_l1_simshare(train_df, future_df, cutoff_date):
    return forecast_components(train_df, future_df, cutoff_date, "comp_l1_simshare")[OUTPUT]


def comp_lgbm_simshare(train_df, future_df, cutoff_date):
    return forecast_components(train_df, future_df, cutoff_date, "comp_lgbm_simshare")[OUTPUT]


def comp_turnover_simshare(train_df, future_df, cutoff_date):
    return forecast_components(train_df, future_df, cutoff_date, "comp_turnover_simshare")[OUTPUT]


MODELS = {fn.__name__: fn for fn in (
    comp_huber_simshare, comp_l1_simshare, comp_lgbm_simshare, comp_turnover_simshare,
)}
