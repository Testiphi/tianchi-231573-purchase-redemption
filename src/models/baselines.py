"""Independent point forecasts for purchase and redemption, in original fen."""

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from ..cv import PREDICTIONS
from ..data import TARGETS


def _history(train, cutoff, days):
    last = pd.Timestamp(cutoff)
    return train.loc[train["report_date"].between(last - pd.Timedelta(days=days - 1), last)]


def _prediction_frame(future, values):
    result = pd.DataFrame(values, columns=PREDICTIONS)
    result.insert(0, "report_date", future["report_date"].to_numpy())
    return result


def b0_naive_dow_28d(train_df, future_df, cutoff_date):
    """Forecast each weekday by its four most recent observations' median."""
    recent = _history(train_df, cutoff_date, 28)
    by_dow = recent.groupby("dow")[list(TARGETS)].median()
    return _prediction_frame(future_df, by_dow.loc[future_df["dow"]].to_numpy())


def b1_periodic_factor_classic(train_df, future_df, cutoff_date):
    """150-day DOW × smoothed DOM, calibrated on the final 28 training dates."""
    train = _history(train_df, cutoff_date, 150)
    targets = list(TARGETS)
    means = train.groupby("dow")[targets].mean()
    factors = means / means.mean()
    adjusted = train[targets] / factors.loc[train["dow"]].to_numpy()
    dom_groups = adjusted.groupby(train["dom"])
    sums = dom_groups.sum().reindex(range(1, 32), fill_value=0)
    counts = dom_groups.size().reindex(range(1, 32), fill_value=0)
    # A triangular (1,2,1) kernel on observations; truncate at DOM 1 and 31.
    smooth_sums = sums.shift(1, fill_value=0) + 2 * sums + sums.shift(-1, fill_value=0)
    smooth_counts = counts.shift(1, fill_value=0) + 2 * counts + counts.shift(-1, fill_value=0)
    dom_base = smooth_sums.div(smooth_counts, axis="index")

    def seasonal(frame):
        return factors.loc[frame["dow"]].to_numpy() * dom_base.loc[frame["dom"]].to_numpy()

    recent = _history(train, cutoff_date, 28)
    scale = recent[targets].mean().to_numpy() / seasonal(recent).mean(axis=0)
    return _prediction_frame(future_df, seasonal(future_df) * scale)


def _ridge_features(frame, cutoff_date):
    weekday = np.eye(7)[frame["dow"].to_numpy(dtype=int)]
    phase = 2 * np.pi * (frame["dom"] - 1) / frame["days_in_month"]
    trend_months = (frame["report_date"] - pd.Timestamp(cutoff_date)).dt.days / 30.0
    return np.column_stack([
        weekday, np.sin(phase), np.cos(phase), np.sin(2 * phase), np.cos(2 * phase),
        trend_months, frame["is_statutory_holiday"], frame["is_makeup_workday"],
    ])


def b2_log_ridge_calendar(train_df, future_df, cutoff_date):
    """150-day log Ridge, two DOM harmonics, fixed alpha, no tuning on holdouts."""
    train = _history(train_df, cutoff_date, 150)
    model = Ridge(alpha=1.0)
    model.fit(_ridge_features(train, cutoff_date), np.log(train[list(TARGETS)].to_numpy()))
    values = np.exp(model.predict(_ridge_features(future_df, cutoff_date)))
    return _prediction_frame(future_df, values)


BASELINES = {model.__name__: model for model in (
    b0_naive_dow_28d, b1_periodic_factor_classic, b2_log_ridge_calendar,
)}
