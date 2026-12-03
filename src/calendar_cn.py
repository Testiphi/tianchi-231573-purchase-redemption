"""Deterministic daily calendar for the competition's 2013–2014 forecast period."""

import numpy as np
import pandas as pd


# Start dates and lengths include the weekends inside each official holiday.
HOLIDAYS = (
    ("mid_autumn", "2013-09-19", 3),
    ("national_day", "2013-10-01", 7),
    ("new_year", "2014-01-01", 1),
    ("spring_festival", "2014-01-31", 7),
    ("qingming", "2014-04-05", 3),
    ("labor_day", "2014-05-01", 3),
    ("dragon_boat", "2014-05-31", 3),
    ("mid_autumn", "2014-09-06", 3),
    ("national_day", "2014-10-01", 7),
)
MAKEUP = pd.to_datetime([
    "2013-09-22", "2013-09-29", "2013-10-12", "2014-01-26",
    "2014-02-08", "2014-05-04", "2014-09-28", "2014-10-11",
])


def build_calendar_df(start="2013-07-01", end="2014-09-30") -> pd.DataFrame:
    """Return inclusive dates. Padding preserves month ranks, shifts and distances."""
    start, end = pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize()
    if start > end:
        raise ValueError("Calendar start must be on or before end")
    padding = pd.Timedelta(days=40)
    dates = pd.date_range(start - padding, end + padding, name="report_date")
    cal = pd.DataFrame(index=dates)
    cal["report_date"] = dates
    cal["date_int"] = dates.year * 10000 + dates.month * 100 + dates.day
    cal["year"], cal["month"], cal["dom"] = dates.year, dates.month, dates.day
    cal["dow"], cal["days_in_month"] = dates.dayofweek, dates.days_in_month
    cal["dom_from_end"] = cal["days_in_month"] - cal["dom"]
    cal["dom_frac"] = cal["dom"] / cal["days_in_month"]
    cal["day_of_year"] = dates.dayofyear
    cal["is_weekend"] = cal["dow"] >= 5
    cal["holiday_name"] = "none"
    cal["holiday_len"] = 0
    cal["holiday_day_idx"] = 0
    for name, first, length in HOLIDAYS:
        block = pd.date_range(first, periods=length).intersection(dates)
        cal.loc[block, "holiday_name"] = name
        cal.loc[block, "holiday_len"] = length
        cal.loc[block, "holiday_day_idx"] = (block - pd.Timestamp(first)).days + 1
    holiday = cal["holiday_len"] > 0
    cal["is_statutory_holiday"] = holiday
    cal["is_holiday_first_day"] = cal["holiday_day_idx"] == 1
    cal["is_holiday_last_day"] = holiday & (cal["holiday_day_idx"] == cal["holiday_len"])
    cal["is_makeup_workday"] = dates.isin(MAKEUP)
    cal["is_makeup_sun"] = cal["is_makeup_workday"] & (cal["dow"] == 6)
    cal["is_makeup_sat"] = cal["is_makeup_workday"] & (cal["dow"] == 5)
    work = (~cal["is_weekend"] & ~holiday) | cal["is_makeup_workday"]
    cal["is_workday"], cal["is_offday"] = work, ~work

    for suffix, mask, cap in (("holiday", holiday, 15), ("long_holiday", cal["holiday_len"] >= 7, 20)):
        marked = cal["report_date"].where(mask)
        ahead = (marked.bfill() - dates).dt.days
        behind = (dates - marked.ffill()).dt.days
        cal["days_to_next_" + suffix] = ahead.fillna(cap).clip(upper=cap).astype(int)
        cal["days_since_prev_" + suffix] = behind.fillna(cap).clip(upper=cap).astype(int)

    work_dates = dates[work]
    for rank in (1, 2):
        cal[f"is_pre_holiday_workday_{rank}"] = False
        cal[f"is_post_holiday_workday_{rank}"] = False
        cal[f"is_pre_long_holiday_{rank}"] = False
    for _, first, length in HOLIDAYS:
        first = pd.Timestamp(first)
        last = first + pd.Timedelta(days=length - 1)
        if length < 3 or last < dates[0] or first > dates[-1]:
            continue
        before = work_dates[work_dates < first][-2:][::-1]
        after = work_dates[work_dates > last][:2]
        for rank, day in enumerate(before, 1):
            cal.at[day, f"is_pre_holiday_workday_{rank}"] = True
            if length >= 7:
                cal.at[day, f"is_pre_long_holiday_{rank}"] = True
        for rank, day in enumerate(after, 1):
            cal.at[day, f"is_post_holiday_workday_{rank}"] = True

    runs = work.ne(work.shift()).cumsum()
    cal["workday_streak_pos"] = (work.groupby(runs).cumcount() + 1).where(work, 0)
    cal["offday_streak_len"] = work.groupby(runs).transform("size").where(~work, 0)
    cal["prev_offday_streak_len"] = cal["offday_streak_len"].shift(fill_value=0).where(work, 0)
    months = work.groupby(dates.to_period("M"))
    cal["workday_idx_in_month"] = months.cumsum().where(work, 0)
    cal["workday_idx_from_month_end"] = (months.transform("sum") - months.cumsum()).where(work, -1)
    cal["is_month_start"] = cal["dom"] <= 3
    cal["is_month_end"] = cal["dom_from_end"] <= 2
    cal["is_quarter_end_month"] = cal["month"].isin([3, 6, 9, 12])
    cal["is_payday_exact"] = cal["dom"].isin([1, 5, 10, 15, 20, 25])
    workday_dates = cal["report_date"].where(work)
    for label, nearest in (("pre", workday_dates.ffill()), ("post", workday_dates.bfill())):
        shifted = nearest[cal["is_payday_exact"] & ~work].dropna()
        cal["payday_shift_" + label] = dates.isin(shifted)
    cal["is_payday_shifted"] = cal["payday_shift_pre"] | cal["payday_shift_post"]
    cal["interest_confirm_lag"] = np.take([2, 2, 2, 2, 4, 4, 3], cal["dow"])
    cal["eval_slice"] = np.select(
        [holiday, cal["is_makeup_workday"], cal["is_post_holiday_workday_1"],
         cal["is_pre_holiday_workday_1"] | cal["is_pre_long_holiday_2"], cal["is_weekend"]],
        ["statutory_holiday", "makeup_workday", "post_holiday_return",
         "pre_holiday_workday", "normal_weekend"], default="normal_workday",
    )
    return cal.loc[start:end].copy()


# The independently defined calendar is the entire allowlist for future features.
CALENDAR_COLUMNS = tuple(build_calendar_df().columns)
