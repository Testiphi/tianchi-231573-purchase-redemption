"""Round 8 Workstream W31C — True Standalone Bottom-Up Micro-Ledger & Wealth-Tier Models.

ZERO imports of r6/r7/r8_periodic* or r6/r7_micro_ledger*.
Directly aggregates user_balance_table.csv strictly <= cutoff_date with:
  1. r8_b1_standalone_7channel_cn:
       True bottom-up 7-channel exact accounting
       (purchase_bank_amt + purchase_bal_amt + exact FAQ #8 share_amt;
        tftocard_amt [ONLY channel with historical June/March bank-run de-stressing,
        settlement-regime B-spline DOM, Shibor liquidity spread, and closed-loop stock feedback]
        + tftobal_amt + consume_cat123 + causal 3-witness broad-retail category4)
  2. r8_b2_standalone_tier_count_ticket_cn:
       True bottom-up 4-wealth-tier (+ zero-bal entrant) x active-transactor count x conditional ticket
       AND closed-loop tier balance stock x turnover accounting + exact FAQ #8 share_amt
       + causal cross-tier category4 ticket-expansion break detector.
"""

from __future__ import annotations

from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.interpolate import BSpline
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
DAY = pd.Timedelta(days=1)
PRED_COLS = ["pred_purchase", "pred_redeem"]
TARGETS = ["total_purchase_amt", "total_redeem_amt"]

# Exact 7 accounting channels
P_CHANNELS = ["purchase_bank_amt", "purchase_bal_amt", "share_amt"]
R_CHANNELS = ["tftocard_amt", "tftobal_amt", "consume_cat123", "category4"]
ALL_CHANNELS = P_CHANNELS + R_CHANNELS

# 4 positive wealth tiers + zero-bal/new entrant stratum (in fen: 0, (0,1k), [1k,10k), [10k,100k), >=100k)
TIER_CUTS_FEN = np.array([1, 100_000, 1_000_000, 10_000_000], dtype=np.int64)
N_TIERS = 5
TIER_NAMES = ("zero_entrant", "t1_lt1k", "t2_1k_10k", "t3_10k_100k", "t4_ge100k")

# FAQ #8 exact confirmation offsets (elapsed calendar days from last eligible close to display day)
# Mon=0..Sun=6 -> 4, 4, 2, 2, 2, 2, 3
FAQ8_OFFSETS = (4, 4, 2, 2, 2, 2, 3)
FAQ8_SCALE = 100_000_000

# Deterministic official PRC State Council holidays (2013-2014)
PRC_HOLIDAYS = (
    ("mid_autumn_2013", "2013-09-19", 3),
    ("national_day_2013", "2013-10-01", 7),
    ("new_year_2014", "2014-01-01", 1),
    ("spring_festival_2014", "2014-01-31", 7),
    ("qingming_2014", "2014-04-05", 3),
    ("labor_day_2014", "2014-05-01", 3),
    ("dragon_boat_2014", "2014-05-31", 3),
    ("mid_autumn_2014", "2014-09-06", 3),
    ("national_day_2014", "2014-10-01", 7),
)
PRC_MAKEUP = (
    "2013-09-22",
    "2013-09-29",
    "2013-10-12",
    "2014-01-26",  # CNY pre-holiday rush outlier — excluded from makeup effect fitting
    "2014-02-08",
    "2014-05-04",
    "2014-09-28",
    "2014-10-11",
)
CNY_MAKEUP_OUTLIER = pd.Timestamp("2014-01-26")
MATURE_START = pd.Timestamp("2014-03-01")


def _date_key(d) -> int:
    return int(pd.Timestamp(d).strftime("%Y%m%d"))


def _to_dates(series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_datetime(series.astype(str), format="%Y%m%d")
    return pd.to_datetime(series)


@lru_cache(maxsize=1)
def _build_master_calendar() -> pd.DataFrame:
    """Purely deterministic PRC calendar. Never exposes is_quarter_end_month to future forecasts."""
    dates = pd.date_range("2013-06-01", "2014-11-15", name="report_date")
    c = pd.DataFrame(index=dates)
    c["report_date"] = dates
    c["date_int"] = dates.year * 10000 + dates.month * 100 + dates.day
    c["year"] = dates.year
    c["month"] = dates.month
    c["dom"] = dates.day
    c["dow"] = dates.dayofweek
    c["days_in_month"] = dates.days_in_month
    c["dom_from_end"] = c["days_in_month"] - c["dom"]
    c["dom_frac"] = (c["dom"] - 0.5) / c["days_in_month"]
    c["is_weekend"] = c["dow"] >= 5

    c["holiday_len"] = 0
    c["holiday_idx"] = 0
    c["holiday_block_id"] = 0
    for block_id, (_, first_str, length) in enumerate(PRC_HOLIDAYS, start=1):
        first = pd.Timestamp(first_str)
        block = pd.date_range(first, periods=length).intersection(dates)
        c.loc[block, "holiday_len"] = length
        c.loc[block, "holiday_idx"] = (block - first).days + 1
        c.loc[block, "holiday_block_id"] = block_id

    hol = c["holiday_len"] > 0
    makeup = dates.isin(pd.to_datetime(list(PRC_MAKEUP)))
    work = (~c["is_weekend"] & ~hol) | makeup

    c["is_statutory_holiday"] = hol
    c["is_short_holiday"] = hol & (c["holiday_len"] == 3)
    c["is_long_holiday"] = hol & (c["holiday_len"] >= 7)
    c["is_1d_holiday"] = hol & (c["holiday_len"] == 1)
    c["is_holiday_first"] = hol & (c["holiday_idx"] == 1)
    c["is_holiday_mid"] = hol & (c["holiday_idx"] > 1) & (c["holiday_idx"] < c["holiday_len"])
    c["is_holiday_last"] = hol & (c["holiday_idx"] == c["holiday_len"])

    c["is_makeup_workday"] = makeup
    c["is_cny_makeup_outlier"] = dates == CNY_MAKEUP_OUTLIER
    c["is_workday"] = work
    c["is_offday"] = ~work

    c["pre1"] = False
    c["pre2"] = False
    c["pre_long1"] = False
    c["pre_long2"] = False
    c["post1"] = False
    work_dates = dates[work]
    for _, first_str, length in PRC_HOLIDAYS:
        if length < 3:
            continue
        first = pd.Timestamp(first_str)
        last = first + pd.Timedelta(days=length - 1)
        before = work_dates[work_dates < first]
        after = work_dates[work_dates > last]
        if len(before) >= 1 and before[-1] in c.index:
            c.at[before[-1], "pre1"] = True
            if length >= 7:
                c.at[before[-1], "pre_long1"] = True
        if len(before) >= 2 and before[-2] in c.index:
            c.at[before[-2], "pre2"] = True
            if length >= 7:
                c.at[before[-2], "pre_long2"] = True
        if len(after) >= 1 and after[0] in c.index:
            c.at[after[0], "post1"] = True

    c["is_makeup_post"] = c["is_makeup_workday"] & c["post1"]
    c["is_makeup_other"] = c["is_makeup_workday"] & (~c["post1"]) & (~c["is_cny_makeup_outlier"])

    # Paydays and month boundaries
    c["is_month_start"] = c["dom"] <= 3
    c["is_month_end"] = c["dom_from_end"] <= 2
    c["is_payday_exact"] = c["dom"].isin([1, 5, 10, 15, 20, 25])
    staffed = pd.Series(dates.where(work), index=dates)
    pay_off = c["dom"].isin([1, 5, 10, 15]) & (~work)
    c["is_payday_shifted"] = dates.isin(staffed.ffill()[pay_off].dropna()) | dates.isin(
        staffed.bfill()[pay_off].dropna()
    )
    ym = dates.to_period("M")
    c["is_first_workday"] = dates.isin(staffed.groupby(ym).min().dropna())
    c["is_last_workday"] = dates.isin(staffed.groupby(ym).max().dropna())

    # Canonical eval_slice matching src/calendar_cn.py exactly
    c["eval_slice"] = np.select(
        [
            hol,
            makeup,
            c["post1"],
            c["pre1"] | c["pre_long2"],
            c["is_weekend"],
        ],
        [
            "statutory_holiday",
            "makeup_workday",
            "post_holiday_return",
            "pre_holiday_workday",
            "normal_weekend",
        ],
        default="normal_workday",
    )
    return c


def get_calendar(dates) -> pd.DataFrame:
    """Lookup deterministic calendar rows for requested dates."""
    idx = pd.DatetimeIndex(_to_dates(dates))
    return _build_master_calendar().loc[idx].reset_index(drop=True)


@contextmanager
def _open_raw_source():
    dirname = "Purchase Redemption Data"
    archive = ROOT / f"{dirname}.zip"
    if archive.is_file():
        with ZipFile(archive) as zf:
            yield lambda name: zf.open(f"{dirname}/{name}")
    else:
        yield lambda name: (ROOT / dirname / name).open("rb")


class StandaloneLedger:
    """Strictly causal raw micro-ledger reader & day-local aggregator.

    Every daily statistic is computed strictly per day (zero cross-day lookahead),
    and .prefix(cutoff) / .read(cutoff) physically drop all rows > cutoff_date.
    """

    RAW_COLS = [
        "user_id",
        "report_date",
        "tBalance",
        "yBalance",
        "total_purchase_amt",
        "direct_purchase_amt",
        "purchase_bal_amt",
        "purchase_bank_amt",
        "total_redeem_amt",
        "consume_amt",
        "transfer_amt",
        "tftobal_amt",
        "tftocard_amt",
        "share_amt",
        "category1",
        "category2",
        "category3",
        "category4",
    ]

    def __init__(self, rows: pd.DataFrame, rates: pd.DataFrame):
        self.rows = rows
        self.rates = rates
        self.date_keys = rows["report_date"].to_numpy(dtype=np.int32)
        self._computed_up_to = 0
        self._daily_cache: pd.DataFrame | None = None
        self._tier_cache: pd.DataFrame | None = None
        self._bal_mig_cache: pd.DataFrame | None = None
        self._usr_mig_cache: pd.DataFrame | None = None

    @classmethod
    def read(cls, cutoff_date="2014-08-31") -> "StandaloneLedger":
        end_key = _date_key(cutoff_date)
        with _open_raw_source() as opener:
            blocks = []
            with opener("user_balance_table.csv") as stream:
                for chunk in pd.read_csv(stream, usecols=cls.RAW_COLS, chunksize=200_000):
                    part = chunk.loc[chunk["report_date"] <= end_key].fillna(0)
                    if len(part):
                        blocks.append(part.astype(np.int32))
            if not blocks:
                raise ValueError(f"No ledger rows found <= {cutoff_date}")
            rows = pd.concat(blocks, ignore_index=True).sort_values(
                ["report_date", "user_id"], kind="mergesort", ignore_index=True
            )

            with opener("mfd_day_share_interest.csv") as stream:
                yld = pd.read_csv(stream, usecols=["mfd_date", "mfd_daily_yield", "mfd_7daily_yield"])
            yld = yld.loc[yld["mfd_date"] <= end_key].set_index("mfd_date").sort_index()

            with opener("mfd_bank_shibor.csv") as stream:
                shib = pd.read_csv(stream, usecols=["mfd_date", "Interest_O_N", "Interest_1_W", "Interest_1_M"])
            shib = shib.loc[shib["mfd_date"] <= end_key].set_index("mfd_date").sort_index()

            rates = yld.join(shib, how="left").ffill()
        return cls(rows, rates)

    def prefix(self, cutoff_date) -> "StandaloneLedger":
        end_key = _date_key(cutoff_date)
        hi = int(self.date_keys.searchsorted(end_key, side="right"))
        return StandaloneLedger(
            self.rows.iloc[:hi].reset_index(drop=True),
            self.rates.loc[:end_key].copy(),
        )

    def raw_window(self, cutoff_date, days: int) -> pd.DataFrame:
        cutoff = pd.Timestamp(cutoff_date)
        lo_key = _date_key(cutoff - (days - 1) * DAY)
        hi_key = _date_key(cutoff)
        lo = int(self.date_keys.searchsorted(lo_key, side="left"))
        hi = int(self.date_keys.searchsorted(hi_key, side="right"))
        return self.rows.iloc[lo:hi]

    def _ensure_aggregated(self, hi: int):
        if hi <= self._computed_up_to:
            return
        daily_parts, tier_parts, bmig_parts, umig_parts = [], [], [], []
        step = 200_000
        for start in range(self._computed_up_to, hi, step):
            r = self.rows.iloc[start : min(hi, start + step)]
            rd = r["report_date"].to_numpy(dtype=np.int32)

            pb = r["purchase_bank_amt"].to_numpy(dtype=np.int64)
            pl = r["purchase_bal_amt"].to_numpy(dtype=np.int64)
            sh = r["share_amt"].to_numpy(dtype=np.int64)
            dp = r["direct_purchase_amt"].to_numpy(dtype=np.int64)
            tp = r["total_purchase_amt"].to_numpy(dtype=np.int64)

            tc = r["tftocard_amt"].to_numpy(dtype=np.int64)
            tb = r["tftobal_amt"].to_numpy(dtype=np.int64)
            c123 = (
                r["category1"].to_numpy(dtype=np.int64)
                + r["category2"].to_numpy(dtype=np.int64)
                + r["category3"].to_numpy(dtype=np.int64)
            )
            c4 = r["category4"].to_numpy(dtype=np.int64)
            tr = r["total_redeem_amt"].to_numpy(dtype=np.int64)
            non_c4 = tr - c4
            yb = r["yBalance"].to_numpy(dtype=np.int64)
            tbal = r["tBalance"].to_numpy(dtype=np.int64)

            ddf = pd.DataFrame(
                {
                    "report_date": rd,
                    "purchase_bank_amt": pb,
                    "purchase_bal_amt": pl,
                    "share_amt": sh,
                    "direct_purchase_amt": dp,
                    "total_purchase_amt": tp,
                    "tftocard_amt": tc,
                    "tftobal_amt": tb,
                    "consume_cat123": c123,
                    "category4": c4,
                    "total_redeem_amt": tr,
                    "yBalance": yb,
                    "tBalance": tbal,
                    "active_users": np.ones(len(r), dtype=np.int64),
                    # Capped cores used strictly for whale-immune seasonal shape estimation
                    "cap_bank": np.minimum(pb, 20_000_000),
                    "cap_bal": np.minimum(pl, 20_000_000),
                    "cap_card": np.minimum(tc, 50_000_000),
                    "cap_tobal": np.minimum(tb, 10_000_000),
                    "cap_c123": np.minimum(c123, 5_000_000),
                    "cap_c4": np.minimum(c4, 1_000_000),
                    "u_bank": (pb > 0).astype(np.int64),
                    "u_bal": (pl > 0).astype(np.int64),
                    "u_card": (tc > 0).astype(np.int64),
                    "u_tobal": (tb > 0).astype(np.int64),
                    "u_c123": (c123 > 0).astype(np.int64),
                    "u_c4": (c4 > 0).astype(np.int64),
                }
            )
            daily_parts.append(ddf.groupby("report_date", sort=True).sum())

            open_t = np.searchsorted(TIER_CUTS_FEN, yb, side="right").astype(np.int32)
            close_t = np.searchsorted(TIER_CUTS_FEN, tbal, side="right").astype(np.int32)

            tdf = pd.DataFrame(
                {
                    "report_date": rd,
                    "tier": open_t,
                    "n_users": np.ones(len(r), dtype=np.int64),
                    "yBalance": yb,
                    "tBalance": tbal,
                    "dp_amt": dp,
                    "dp_cap": np.minimum(dp, 20_000_000),
                    "dp_users": (dp > 0).astype(np.int64),
                    "bank_amt": pb,
                    "bal_amt": pl,
                    "share_amt": sh,
                    "r_amt": tr,
                    "r_cap": np.minimum(tr, 50_000_000),
                    "r_users": (tr > 0).astype(np.int64),
                    "non_c4_r": non_c4,
                    "non_c4_r_cap": np.minimum(non_c4, 50_000_000),
                    "non_c4_r_users": (non_c4 > 0).astype(np.int64),
                    "card_amt": tc,
                    "c4_amt": c4,
                    "c4_cap": np.minimum(c4, 1_000_000),
                    "c4_users": (c4 > 0).astype(np.int64),
                }
            )
            tier_parts.append(tdf.groupby(["report_date", "tier"], sort=True).sum())

            pair = open_t * N_TIERS + close_t
            bmig = (
                pd.DataFrame({"report_date": rd, "pair": pair, "tBalance": tbal})
                .groupby(["report_date", "pair"], sort=True)["tBalance"]
                .sum()
                .unstack(fill_value=0)
            )
            umig = (
                pd.DataFrame({"report_date": rd, "pair": pair, "cnt": np.ones(len(r), dtype=np.int64)})
                .groupby(["report_date", "pair"], sort=True)["cnt"]
                .sum()
                .unstack(fill_value=0)
            )
            bmig_parts.append(bmig)
            umig_parts.append(umig)

        def _merge(old, parts, levels):
            block = pd.concat(parts).groupby(level=levels).sum()
            if old is None:
                return block
            return pd.concat([old, block]).groupby(level=levels).sum()

        self._daily_cache = _merge(self._daily_cache, daily_parts, 0)
        self._tier_cache = _merge(self._tier_cache, tier_parts, [0, 1])
        self._bal_mig_cache = _merge(self._bal_mig_cache, bmig_parts, 0).reindex(
            columns=range(N_TIERS * N_TIERS), fill_value=0
        )
        self._usr_mig_cache = _merge(self._usr_mig_cache, umig_parts, 0).reindex(
            columns=range(N_TIERS * N_TIERS), fill_value=0
        )
        self._computed_up_to = hi

    def through(self, cutoff_date) -> dict:
        end_key = _date_key(cutoff_date)
        hi = int(self.date_keys.searchsorted(end_key, side="right"))
        if hi == 0 or int(self.date_keys[hi - 1]) != end_key:
            raise ValueError(f"Ledger missing cutoff date {cutoff_date}")
        self._ensure_aggregated(hi)

        daily = self._daily_cache.loc[:end_key].copy()
        rates = self.rates.loc[:end_key].reindex(daily.index).ffill()
        daily = daily.join(rates)

        np.testing.assert_array_equal(
            daily["total_purchase_amt"].to_numpy(),
            daily[P_CHANNELS].sum(axis=1).to_numpy(),
        )
        np.testing.assert_array_equal(
            daily["total_redeem_amt"].to_numpy(),
            daily[R_CHANNELS].sum(axis=1).to_numpy(),
        )

        cal = get_calendar(daily.index.to_numpy())
        daily_df = pd.concat([cal, daily.reset_index(drop=True)], axis=1)

        tier = self._tier_cache.loc[:end_key].copy()
        bmig = self._bal_mig_cache.loc[:end_key].copy()
        umig = self._usr_mig_cache.loc[:end_key].copy()
        return {"daily": daily_df, "tier": tier, "bal_mig": bmig, "usr_mig": umig}


# =============================================================================
# Exact User-Level FAQ #8 Interest & Closed-Loop Stock Conservation Engine
# =============================================================================


def _faq8_credit_vector(closes: list[np.ndarray], dow: int, daily_yield: float) -> np.ndarray:
    """Exact FAQ #8 user-level credited interest (integer floor in fen)."""
    lag = FAQ8_OFFSETS[int(dow)]
    eligible = closes[-lag].copy()
    for step in range(lag - 1, 0, -1):
        cur = closes[-step]
        prev = closes[-step - 1]
        eligible = np.where(cur < prev, cur, eligible)
    rate_int = int(round(float(daily_yield) * 10_000))
    return (eligible * rate_int) // FAQ8_SCALE


def _integer_alloc(total_fen: int, weights: np.ndarray) -> np.ndarray:
    """Largest-remainder exact integer fen allocation summing to total_fen."""
    total_fen = int(total_fen)
    if total_fen <= 0:
        return np.zeros(len(weights), dtype=np.int64)
    w = np.maximum(np.asarray(weights, dtype=np.float64), 0.0)
    s = float(w.sum())
    if s <= 0.0:
        w = np.ones(len(weights), dtype=np.float64)
        s = float(len(weights))
    raw = total_fen * (w / s)
    floored = np.floor(raw).astype(np.int64)
    rem = int(total_fen - int(floored.sum()))
    if rem > 0:
        order = np.argsort(-(raw - floored), kind="mergesort")
        floored[order[:rem]] += 1
    return floored


def project_daily_yield(daily_df: pd.DataFrame, horizon: int) -> np.ndarray:
    """Causal damped projection of mfd_daily_yield strictly from <= cutoff_date."""
    y = daily_df["mfd_daily_yield"].to_numpy(dtype=np.float64)
    cur = float(np.median(y[-5:]))
    if len(y) >= 28:
        prev = float(np.median(y[-28:-21]))
        slope_day = np.clip((cur - prev) / 21.0, -0.008, 0.004)
    else:
        slope_day = 0.0
    h = np.arange(1, horizon + 1, dtype=np.float64)
    path = cur + slope_day * 10.0 * (1.0 - np.exp(-h / 10.0))
    return np.round(np.clip(path, 0.40, 3.00), 4)


def simulate_faq8_closed_loop(
    daily_df: pd.DataFrame,
    future_cal: pd.DataFrame,
    direct_purchase_fen: np.ndarray,
    total_redeem_fen: np.ndarray,
    ledger: StandaloneLedger,
) -> dict:
    """Exact user-level FAQ #8 interest & 0-fen closed-loop stock conservation."""
    cutoff = daily_df["report_date"].iat[-1]
    win = ledger.raw_window(cutoff, 35)
    users, inv = np.unique(win["user_id"].to_numpy(dtype=np.int64), return_inverse=True)
    n_u = len(users)
    rd = win["report_date"].to_numpy(dtype=np.int32)
    tbal = win["tBalance"].to_numpy(dtype=np.int64)

    tail_dates = daily_df["report_date"].tail(5).to_list()
    closes_5 = []
    last_mask = None
    for d in tail_dates:
        m = rd == _date_key(d)
        bal = np.zeros(n_u, dtype=np.int64)
        bal[inv[m]] = tbal[m]
        closes_5.append(bal)
        last_mask = m

    cutoff_dow = int(daily_df["dow"].iat[-1])
    cutoff_rate = float(daily_df["mfd_daily_yield"].iat[-1])
    pred_u_cutoff = _faq8_credit_vector(closes_5[:-1], cutoff_dow, cutoff_rate)
    actual_u_cutoff = np.bincount(
        inv[last_mask], weights=win["share_amt"].to_numpy(dtype=np.int64)[last_mask], minlength=n_u
    ).astype(np.int64)
    user_max_diff = int(np.abs(pred_u_cutoff - actual_u_cutoff).max())
    agg_diff = abs(int(pred_u_cutoff.sum()) - int(daily_df["share_amt"].iat[-1]))
    if agg_diff != 0 or user_max_diff != 0:
        raise AssertionError(
            f"FAQ #8 exactness failed at {cutoff.date()}: agg_diff={agg_diff}, user_max_diff={user_max_diff}"
        )

    p_w = np.bincount(inv, weights=win["direct_purchase_amt"].to_numpy(dtype=np.float64), minlength=n_u) + 1.0
    r_w = np.bincount(inv, weights=win["total_redeem_amt"].to_numpy(dtype=np.float64), minlength=n_u) + 1.0

    ring = list(closes_5[-4:])
    rates = project_daily_yield(daily_df, len(future_cal))
    dp_int = np.maximum(1, np.rint(direct_purchase_fen)).astype(np.int64)
    rd_int = np.maximum(1, np.rint(total_redeem_fen)).astype(np.int64)

    H = len(future_cal)
    share_out = np.zeros(H, dtype=np.int64)
    ybal_out = np.zeros(H, dtype=np.int64)
    tbal_out = np.zeros(H, dtype=np.int64)
    max_stock_err = 0

    for h in range(H):
        dow = int(future_cal["dow"].iat[h])
        opening_vec = ring[-1]
        ybal_sum = int(opening_vec.sum())
        credit_vec = _faq8_credit_vector(ring, dow, float(rates[h]))
        share_h = int(credit_vec.sum())

        dep_vec = _integer_alloc(int(dp_int[h]), p_w)
        avail = opening_vec + credit_vec + dep_vec
        tot_avail = int(avail.sum())
        red_h = int(rd_int[h])
        if red_h >= tot_avail:
            raise ValueError(f"Forecasted redemption {red_h} exceeds total available balance {tot_avail}")

        paid = np.minimum(avail, _integer_alloc(red_h, r_w))
        rem = int(red_h - int(paid.sum()))
        if rem > 0:
            paid += _integer_alloc(rem, avail - paid)

        closing_vec = avail - paid
        tbal_sum = int(closing_vec.sum())
        expected_tbal = ybal_sum + int(dp_int[h]) + share_h - red_h
        max_stock_err = max(max_stock_err, abs(tbal_sum - expected_tbal))

        share_out[h] = share_h
        ybal_out[h] = ybal_sum
        tbal_out[h] = tbal_sum
        ring = ring[1:] + [closing_vec]

    return {
        "share_amt_fen": share_out,
        "yBalance_fen": ybal_out,
        "tBalance_fen": tbal_out,
        "projected_yield": rates,
        "faq8_cutoff_agg_diff_fen": int(agg_diff),
        "faq8_cutoff_user_max_diff_fen": int(user_max_diff),
        "stock_conservation_max_err_fen": int(max_stock_err),
    }


# =============================================================================
# Symmetric Statistics, 2-Subspace DOW + Low-DOF DOM + Clean Chinese Holidays
# =============================================================================


def _trimmed_symmetric_center(x: np.ndarray, trim_frac: float = 0.15) -> float:
    """Unbiased symmetric robust center (NO q=0.46, NO negative quantile shift!)."""
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return 0.0
    if len(x) <= 4:
        return float(np.median(x))
    xs = np.sort(x)
    k = int(np.floor(len(xs) * trim_frac))
    core = xs[k : len(xs) - k] if len(xs) - 2 * k >= 1 else xs
    return float(0.50 * np.median(xs) + 0.50 * np.mean(core))


def _weighted_ridge(X: np.ndarray, y: np.ndarray, w: np.ndarray, penalty: float) -> np.ndarray:
    gram = X.T * w
    p = X.shape[1]
    return np.linalg.solve(gram @ X + np.eye(p, dtype=np.float64) * penalty, gram @ y)


def _symmetric_utility_shift(
    log_resid: np.ndarray,
    cal_hist: pd.DataFrame,
    prior_pen: float = 9.0,
    hl: float = 48.0,
    excl_jun: bool = False,
) -> float:
    """Symmetric regularized expected-reward modal centering strictly <= cutoff_date.

    Evaluates symmetric grid [-0.08, +0.08] with symmetric quadratic penalty -prior_pen * g^2
    under the competition's truncated relative-error reward. Zero one-sided quantile hack!
    """
    n = len(log_resid)
    age = np.arange(n - 1, -1, -1, dtype=np.float64)
    normal = cal_hist["eval_slice"].isin(["normal_workday", "normal_weekend"]).to_numpy()
    mature = cal_hist["report_date"].ge(MATURE_START).to_numpy()
    pool = (normal & mature) if (normal & mature).sum() >= 12 else (normal & (age < 49))
    if excl_jun:
        nj = pool & (~cal_hist["report_date"].between("2014-06-15", "2014-06-30").to_numpy())
        if nj.sum() >= 14:
            pool = nj
    if pool.sum() < 6:
        return 0.0
    samp = log_resid[pool]
    w = np.exp2(-age[pool] / hl)
    grid = np.linspace(-0.08, 0.08, 33)
    e = np.abs(np.expm1(grid[:, None] - samp[None, :]))
    u = np.maximum(1.0 - e / 0.30, 0.0)
    rew = (
        0.40 * (u**1.5)
        + 0.35 * (u**2.0)
        + 0.25 * np.maximum((np.exp(-6.0 * e) - np.exp(-1.8)) / (1.0 - np.exp(-1.8)), 0.0)
    )
    obj = np.average(rew, weights=w, axis=1) - prior_pen * (grid**2)
    return float(grid[int(np.argmax(obj))])


def _dom_basis_channel(cal: pd.DataFrame, basis_kind: str) -> np.ndarray:
    """Channel/tier-native low-DOF DOM basis. ZERO hardcoded dom-19 Gaussian, ZERO future Q-end flags."""
    d = cal["dom"].to_numpy(dtype=np.float64)
    u = cal["dom_frac"].to_numpy(dtype=np.float64)
    ang = 2.0 * np.pi * u
    if basis_kind in ("bank", "bal"):
        cols = [
            np.sin(ang),
            np.cos(ang),
            np.sin(2.0 * ang),
            np.cos(2.0 * ang),
            (d == 1).astype(np.float64),
            (d <= 3).astype(np.float64),
            np.isin(d, [5, 10, 15]).astype(np.float64),
            cal["is_payday_shifted"].to_numpy(dtype=np.float64),
            cal["is_first_workday"].to_numpy(dtype=np.float64),
            cal["is_last_workday"].to_numpy(dtype=np.float64),
            np.clip((d - 24.0) / 6.0, 0.0, 1.0),
        ]
        damp = 0.55
    elif basis_kind == "card_sp":
        # Non-Fourier 5-knot cyclic cubic B-spline settlement basis for bank-card clearing
        u5 = u * 5.0
        cubic = BSpline.basis_element(np.arange(5), extrapolate=False)
        sp = np.nan_to_num(cubic((u5[:, None] - np.arange(5)) % 5.0))
        cols = [
            sp,
            (d <= 2).astype(np.float64),
            np.clip((d - 24.0) / 6.0, 0.0, 1.0),
            (d >= 28).astype(np.float64),
            cal["is_first_workday"].to_numpy(dtype=np.float64),
            cal["is_last_workday"].to_numpy(dtype=np.float64),
        ]
        damp = 0.40
    elif basis_kind == "c123":
        cols = [
            np.sin(ang),
            np.cos(ang),
            (d <= 3).astype(np.float64),
            np.clip((d - 23.0) / 7.0, 0.0, 1.0),
            (d >= 27).astype(np.float64),
        ]
        damp = 0.80
    elif basis_kind == "tier_sp_p":
        u4 = u * 4.0
        cubic = BSpline.basis_element(np.arange(5), extrapolate=False)
        sp = np.nan_to_num(cubic((u4[:, None] - np.arange(4)) % 4.0))
        cols = [
            sp,
            (d == 1).astype(np.float64),
            (d <= 3).astype(np.float64),
            np.isin(d, [5, 10, 15]).astype(np.float64),
            cal["is_payday_shifted"].to_numpy(dtype=np.float64),
            cal["is_first_workday"].to_numpy(dtype=np.float64),
            cal["is_last_workday"].to_numpy(dtype=np.float64),
            np.clip((d - 24.0) / 6.0, 0.0, 1.0),
        ]
        damp = 0.55
    elif basis_kind == "tier_sp_r":
        u4 = u * 4.0
        cubic = BSpline.basis_element(np.arange(5), extrapolate=False)
        sp = np.nan_to_num(cubic((u4[:, None] - np.arange(4)) % 4.0))
        cols = [
            sp,
            (d <= 2).astype(np.float64),
            np.clip((d - 24.0) / 6.0, 0.0, 1.0),
            (d >= 28).astype(np.float64),
        ]
        damp = 0.45
    else:
        cols = [
            np.sin(ang),
            np.cos(ang),
            (d <= 3).astype(np.float64),
            (d >= 28).astype(np.float64),
        ]
        damp = 0.70
    return np.column_stack(cols) * np.where(cal["dow"].to_numpy() >= 5, damp, 1.0)[:, None]


def estimate_historical_card_stress(
    daily_df: pd.DataFrame,
    log_series: np.ndarray,
    march_scale: float = 1.25,
) -> np.ndarray:
    """Strictly causal historical bank-run stress estimator ONLY for tftocard / affluent tier redeem.

    Strictly uses observed dates <= cutoff_date. NEVER touches future dates or future is_quarter_end_month.
      1) Historical June 2014 de-stressing (Jun 1-15 vs Jun 16-30 separately, workdays + weekends)
         measured vs matched-DOW normal days in May & July available <= cutoff_date.
      2) Historical March 2014 Q-end liquidity outflow stress inferred from completed two-sided
         2013 Q-end contrasts (2013-09 and 2013-12) in log(R/P), blended smoothly with observed
         March vs April contrast once April days are observed.
    """
    n = len(daily_df)
    stress = np.zeros(n, dtype=np.float64)
    dates = daily_df["report_date"]
    dow = daily_df["dow"].to_numpy()
    is_wd = daily_df["is_workday"].to_numpy()
    is_nw = daily_df["eval_slice"].eq("normal_workday").to_numpy()
    is_we = daily_df["eval_slice"].eq("normal_weekend").to_numpy()

    # 1) Historical June 2014 bank-run de-stressing (Jun 1-15 vs Jun 16-30)
    in_jun = dates.between("2014-06-01", "2014-06-30").to_numpy()
    ref_wd = (~in_jun) & is_nw & dates.between("2014-05-01", "2014-07-31").to_numpy()
    ref_we = (~in_jun) & is_we & dates.between("2014-05-01", "2014-07-31").to_numpy()
    if in_jun.any() and ref_wd.sum() >= 10:
        ref_all = float(np.median(log_series[ref_wd]))
        ref_dow = np.array(
            [
                float(np.median(log_series[ref_wd & (dow == d)]))
                if (ref_wd & (dow == d)).sum() >= 2
                else ref_all
                for d in range(7)
            ]
        )
        for half_mask in (daily_df["dom"].le(15).to_numpy(), daily_df["dom"].gt(15).to_numpy()):
            obs_w = in_jun & is_nw & half_mask
            if obs_w.sum() >= 3:
                excess = float(np.median(log_series[obs_w] - ref_dow[dow[obs_w]]))
                shrunk = float(np.clip(excess, 0.0, 0.80) * (obs_w.sum() / (obs_w.sum() + 4.0)))
                stress[in_jun & is_wd & half_mask] = shrunk
                obs_e = in_jun & is_we & half_mask
                if obs_e.sum() >= 2 and ref_we.sum() >= 4:
                    ex_e = float(np.median(log_series[obs_e]) - np.median(log_series[ref_we]))
                    stress[in_jun & (~is_wd) & half_mask] = float(
                        np.clip(ex_e, 0.0, 0.55) * (obs_e.sum() / (obs_e.sum() + 3.0))
                    )
                elif shrunk > 0.15:
                    stress[in_jun & (~is_wd) & half_mask] = 0.35 * shrunk

    # 2) Historical March 2014 Q-end liquidity outflow stress (workdays & weekends)
    in_mar14 = dates.between("2014-03-01", "2014-03-31").to_numpy()
    if in_mar14.any():
        months = dates.dt.to_period("M")
        odds = np.log(
            np.maximum(daily_df["total_redeem_amt"].to_numpy(float), 1.0)
            / np.maximum(daily_df["total_purchase_amt"].to_numpy(float), 1.0)
        )
        for work_flag, slice_mask in ((True, is_nw), (False, is_we)):
            med_m = pd.Series(odds[slice_mask], index=months[slice_mask]).groupby(level=0).median()
            priors = []
            for q_str in ("2013-09", "2013-12"):
                q = pd.Period(q_str, freq="M")
                if (q - 1) in med_m and q in med_m and (q + 1) in med_m:
                    if dates.iat[-1] >= (q + 1).end_time.normalize():
                        priors.append(float(med_m[q] - 0.5 * (med_m[q - 1] + med_m[q + 1])))
            if not priors:
                continue
            prior_val = float(
                np.clip(np.mean(priors) * march_scale, 0.0, 0.50) * (len(priors) / (len(priors) + 0.6))
            )
            obs_mar = in_mar14 & slice_mask
            obs_apr = dates.between("2014-04-01", "2014-05-15").to_numpy() & slice_mask
            if obs_apr.sum() >= 3 and obs_mar.sum() >= 3:
                emp_val = float(np.median(log_series[obs_mar]) - np.median(log_series[obs_apr]))
                w_emp = float(obs_apr.sum() / (obs_apr.sum() + 6.0))
                val = (1.0 - w_emp) * prior_val + w_emp * float(np.clip(emp_val, 0.0, 0.55))
            else:
                val = prior_val
            stress[in_mar14 & (is_wd == work_flag)] = float(np.clip(val, 0.0, 0.50))

    return stress


def _fit_channel_shape(
    cal_hist: pd.DataFrame,
    cal_fut: pd.DataFrame,
    log_y: np.ndarray,
    is_purchase: bool,
    basis_kind: str,
    *,
    is_retail: bool = False,
    excl_jun: bool = False,
    we_hl: float = 28.0,
    wd_hl: float = 115.0,
    wd_sh: float = 0.72,
    we_sp: float = 0.48,
    dom_hl: float = 200.0,
    dom_ridge: float = 10.0,
    post_we_drift: float = 0.0,
    mp_prior_r: float = 0.35,
) -> np.ndarray:
    """Native 2-subspace Fast-WE / Slow-WD DOW + Low-DOF DOM + Clean Chinese Holiday fitter."""
    hist, fut = cal_hist.reset_index(drop=True), cal_fut.reset_index(drop=True)
    cal = pd.concat([hist, fut], ignore_index=True)
    n, m = len(hist), len(cal)
    age = np.arange(n - 1, -1, -1, dtype=np.float64)
    mature = hist["report_date"].ge(MATURE_START).to_numpy()
    estab = hist["report_date"].ge("2014-04-01").to_numpy()
    normal = hist["eval_slice"].isin(["normal_workday", "normal_weekend"]).to_numpy()
    dow = cal["dow"].to_numpy(dtype=np.int32)

    if estab.sum() >= 14:
        rf = np.where(estab, 1.0, np.where(mature, 0.50, 0.12))
        rs = np.where(estab, 1.0, np.where(mature, 0.65, 0.22))
    elif mature.sum() >= 10:
        rf, rs = np.where(mature, 1.0, 0.25), np.where(mature, 1.0, 0.30)
    else:
        rf, rs = np.where(age < 56, 1.0, 0.25), np.where(age < 63, 1.0, 0.30)

    w_we = rf * np.exp2(-age / we_hl) * normal
    w_wd = rs * np.exp2(-age / wd_hl) * normal
    w_dom = rs * np.exp2(-age / dom_hl) * normal
    if excl_jun:
        ij = hist["report_date"].between("2014-06-01", "2014-06-30").to_numpy()
        w_dom = np.where(ij, 0.08 * w_dom, w_dom)
        w_we = np.where(ij, 0.35 * w_we, w_we)
        w_wd = np.where(ij, 0.35 * w_wd, w_wd)

    def _loc(arr: np.ndarray) -> np.ndarray:
        s = pd.Series(arr).where(pd.Series(normal))
        return (
            s.rolling(29, center=True, min_periods=3)
            .median()
            .interpolate(limit_direction="both")
            .bfill()
            .ffill()
            .to_numpy(dtype=np.float64)
        )

    rel = log_y - _loc(log_y)
    weekly = np.array(
        [
            float(np.median(rel[normal & (dow[:n] == k)])) if (normal & (dow[:n] == k)).any() else 0.0
            for k in range(7)
        ],
        dtype=np.float64,
    )
    weekly -= float(np.mean(weekly[:5]))

    X_dom = _dom_basis_channel(cal, basis_kind)
    X_dom = X_dom - ((X_dom[:n].T @ w_dom) / max(float(w_dom.sum()), 1e-9))[None, :]
    dom_eff = np.zeros(m, dtype=np.float64)

    for _ in range(3):
        rc = log_y - _loc(log_y - weekly[dow[:n]]) - dom_eff[:n]
        mk_wd, mk_we = normal & (dow[:n] < 5), normal & (dow[:n] >= 5)
        we_gap = float(np.average(np.clip(rc[mk_we], -0.90, 0.30), weights=w_we[mk_we])) - float(
            np.average(np.clip(rc[mk_wd], -0.45, 0.45), weights=w_we[mk_wd])
        )
        wd_raw = np.array(
            [
                float(
                    np.average(
                        np.clip(rc[normal & (dow[:n] == k)], weekly[k] - 0.38, weekly[k] + 0.38),
                        weights=w_wd[normal & (dow[:n] == k)],
                    )
                )
                if (normal & (dow[:n] == k)).any()
                else 0.0
                for k in range(5)
            ],
            dtype=np.float64,
        )
        wd_raw -= float(np.mean(wd_raw))
        we_raw = np.array(
            [
                float(
                    np.average(
                        np.clip(rc[normal & (dow[:n] == k)], weekly[k] - 0.40, weekly[k] + 0.40),
                        weights=w_wd[normal & (dow[:n] == k)],
                    )
                )
                if (normal & (dow[:n] == k)).any()
                else 0.0
                for k in (5, 6)
            ],
            dtype=np.float64,
        )
        weekly[:5] = wd_sh * wd_raw
        weekly[5:] = we_gap + we_sp * (we_raw - float(np.mean(we_raw)))

        rc2 = log_y - _loc(log_y - weekly[dow[:n]])
        beta_dom = _weighted_ridge(X_dom[:n], np.clip(rc2 - weekly[dow[:n]], -0.38, 0.38), w_dom, dom_ridge)
        dom_eff = np.clip(X_dom @ beta_dom, -0.32, 0.32)

    rel = log_y - _loc(log_y - weekly[dow[:n]])
    shape = weekly[dow] + dom_eff

    if post_we_drift > 0.0 and (normal & estab).sum() >= 21:
        adj_nd = rel - dom_eff[:n]
        rec_we = normal & estab & (dow[:n] >= 5) & (age < 35)
        rec_wd = normal & estab & (dow[:n] < 5) & (age < 35)
        if excl_jun:
            nj = ~hist["report_date"].between("2014-06-15", "2014-06-30").to_numpy()
            rec_we = rec_we & nj
            rec_wd = rec_wd & nj
        if rec_we.sum() >= 4 and rec_wd.sum() >= 8:
            dr_we = float((np.median(adj_nd[rec_we]) - np.median(adj_nd[rec_wd])) - 0.5 * (weekly[5] + weekly[6]))
            fut_we = (dow[n:] >= 5) & cal["eval_slice"].iloc[n:].eq("normal_weekend").to_numpy()
            shape[n:][fut_we] += post_we_drift * np.clip(dr_we, -0.14, 0.14)

    wknd_bar = 0.5 * (weekly[5] + weekly[6])
    haw = np.exp2(-age / 190.0) * np.where(mature, 1.0, 0.18)

    # Short 3-day statutory holidays (Qingming, Labor, Dragon Boat, Mid-Autumn)
    sh_all = cal["is_short_holiday"].to_numpy()
    if sh_all.any():
        sh_base = wknd_bar + 0.12 * dom_eff
        sh_pr = -0.04 if is_retail else (-0.13 if is_purchase else -0.10)
        sh_h = sh_all[:n]
        if sh_h.any():
            sh_s = float(
                (haw[sh_h] @ np.clip(rel[sh_h] - sh_base[:n][sh_h], sh_pr - 0.55, sh_pr + 0.55) + 3.0 * sh_pr)
                / (haw[sh_h].sum() + 3.0)
            )
        else:
            sh_s = sh_pr
        pp = (
            np.array([0.05, -0.14, 0.09])
            if is_retail
            else (np.array([0.09, -0.24, 0.11]) if is_purchase else np.array([-0.03, -0.13, 0.16]))
        )
        bh = hist["holiday_block_id"].to_numpy()
        pms = [
            cal["is_holiday_first"].to_numpy(),
            cal["is_holiday_mid"].to_numpy(),
            cal["is_holiday_last"].to_numpy(),
        ]
        pe = pp.copy()
        for pi, pm in enumerate(pms):
            ds, ws = [], []
            for bid in np.unique(bh[sh_h]):
                if bid <= 0:
                    continue
                bm = sh_h & (bh == bid)
                pmk = bm & pm[:n]
                if pmk.any() and bm.sum() >= 2:
                    ds.append(np.clip(float(np.median(rel[pmk]) - np.median(rel[bm])), -0.40, 0.40))
                    ws.append(float(np.mean(haw[bm])))
            if ds:
                pe[pi] = float((np.dot(ws, ds) + 1.5 * pp[pi]) / (sum(ws) + 1.5))
        pe -= float(pe.mean())
        shape[sh_all] = sh_base[sh_all] + sh_s
        for pi, pm in enumerate(pms):
            shape[sh_all & pm] += pe[pi]

    # Long 7-day statutory holidays (completely separate from 3-day!)
    lh_all = cal["is_long_holiday"].to_numpy()
    if lh_all.any():
        lh_base = wknd_bar + 0.10 * dom_eff
        lh_pr = -0.35 if is_retail else -0.65
        lh_h = lh_all[:n]
        if lh_h.any():
            wl = np.exp2(-age[lh_h] / 240.0)
            lh_s = float((wl @ np.clip(rel[lh_h] - lh_base[:n][lh_h], -1.2, 0.4) + 3.0 * lh_pr) / (wl.sum() + 3.0))
        else:
            lh_s = lh_pr
        shape[lh_all] = lh_base[lh_all] + lh_s
        ia, la = cal["holiday_idx"].to_numpy(), cal["holiday_len"].to_numpy()
        shape[lh_all & (ia == la)] += 0.30
        shape[lh_all & (ia == la - 1)] += 0.15

    h1_all = cal["is_1d_holiday"].to_numpy()
    if h1_all.any():
        shape[h1_all] = wknd_bar + 0.30 * dom_eff[h1_all]

    # Makeup workdays (excluding CNY 2014-01-26 outlier; separating post-holiday return vs pre-holiday!)
    mp_all = cal["is_makeup_post"].to_numpy()
    if mp_all.any():
        mp_base = weekly[0] + dom_eff
        mp_pr = 0.00 if is_purchase else (0.12 if is_retail else mp_prior_r)
        mp_h = mp_all[:n]
        if mp_h.any():
            mp_e = float(
                (haw[mp_h] @ np.clip(rel[mp_h] - mp_base[:n][mp_h], -0.45, 0.60) + 2.0 * mp_pr)
                / (haw[mp_h].sum() + 2.0)
            )
        else:
            mp_e = mp_pr
        shape[mp_all] = mp_base[mp_all] + mp_e

    mo_all = cal["is_makeup_other"].to_numpy()
    if mo_all.any():
        mo_base = weekly[4] + 0.65 * dom_eff
        mo_pr = -0.10 if is_purchase else (-0.05 if is_retail else -0.08)
        mo_h = mo_all[:n]
        if mo_h.any():
            mo_e = float(
                (haw[mo_h] @ np.clip(rel[mo_h] - mo_base[:n][mo_h], -0.50, 0.40) + 3.0 * mo_pr)
                / (haw[mo_h].sum() + 3.0)
            )
        else:
            mo_e = mo_pr
        shape[mo_all] = mo_base[mo_all] + mo_e

    # Pre-holiday & post-holiday workdays (NEVER slashing 09-09 Purchase below normal Tuesday!)
    nmk, nhl = ~cal["is_makeup_workday"].to_numpy(), ~cal["is_statutory_holiday"].to_numpy()
    for col, prp, prr in [("pre2", 0.04, 0.01), ("pre1", -0.20, 0.00), ("post1", 0.02, 0.01 if is_retail else 0.08)]:
        ev = cal[col].to_numpy() & nmk & nhl
        if ev.any():
            pr = prp if is_purchase else prr
            eh = ev[:n]
            eff = (
                float((haw[eh] @ np.clip(rel[eh] - shape[:n][eh], -0.55, 0.45) + 3.2 * pr) / (haw[eh].sum() + 3.2))
                if eh.any()
                else pr
            )
            if col == "post1" and is_purchase:
                eff = max(eff, 0.0)
            shape[ev] += eff

    # Additional pre-7-day-holiday cutoff contrast (e.g. Sep 30 before National Day Golden Week)
    pl1 = cal["pre_long1"].to_numpy() & nmk & nhl
    if pl1.any():
        pr_ex = -0.35 if is_purchase else (-0.12 if is_retail else -0.30)
        eh = pl1[:n]
        if eh.any():
            wpl = np.exp2(-age[eh] / 260.0)
            eff_ex = float((wpl @ np.clip(rel[eh] - shape[:n][eh], -0.75, 0.25) + 2.5 * pr_ex) / (wpl.sum() + 2.5))
        else:
            eff_ex = pr_ex
        shape[pl1] += eff_ex

    return shape


def _fit_simple_count_shape(cal_hist: pd.DataFrame, cal_fut: pd.DataFrame, log_u: np.ndarray, excl_jun: bool = False) -> np.ndarray:
    """Smooth low-DOF seasonal shape for active-transactor counts u_k (exact complement to ticket shape)."""
    hist, fut = cal_hist.reset_index(drop=True), cal_fut.reset_index(drop=True)
    cal = pd.concat([hist, fut], ignore_index=True)
    n = len(hist)
    age = np.arange(n - 1, -1, -1, dtype=np.float64)
    mature = hist["report_date"].ge(MATURE_START).to_numpy()
    normal = hist["eval_slice"].isin(["normal_workday", "normal_weekend"]).to_numpy()
    dow = cal["dow"].to_numpy(dtype=np.int32)
    w = np.where(mature, 1.0, 0.15) * np.exp2(-age / 42.0) * normal
    if excl_jun:
        w = np.where(hist["report_date"].between("2014-06-01", "2014-06-30").to_numpy(), 0.25 * w, w)
    s = pd.Series(log_u).where(pd.Series(normal))
    loc = s.rolling(29, center=True, min_periods=3).median().interpolate(limit_direction="both").bfill().ffill().to_numpy(float)
    rel = log_u - loc
    weekly = np.zeros(7, dtype=np.float64)
    mk_wd, mk_we = normal & (dow[:n] < 5), normal & (dow[:n] >= 5)
    we_gap = float(np.average(np.clip(rel[mk_we], -0.6, 0.2), weights=w[mk_we])) - float(
        np.average(np.clip(rel[mk_wd], -0.3, 0.3), weights=w[mk_wd])
    )
    wd_raw = np.array(
        [
            float(np.average(np.clip(rel[normal & (dow[:n] == k)], -0.3, 0.3), weights=w[normal & (dow[:n] == k)]))
            if (normal & (dow[:n] == k)).any()
            else 0.0
            for k in range(5)
        ],
        dtype=np.float64,
    )
    wd_raw -= float(np.mean(wd_raw))
    weekly[:5] = 0.65 * wd_raw
    weekly[5:] = we_gap
    shape = weekly[dow]
    sh_all = cal["is_short_holiday"].to_numpy()
    if sh_all.any():
        shape[sh_all] = we_gap - 0.05
    lh_all = cal["is_long_holiday"].to_numpy()
    if lh_all.any():
        shape[lh_all] = we_gap - 0.25
    mp_all = cal["is_makeup_post"].to_numpy()
    if mp_all.any():
        shape[mp_all] = weekly[0]
    mo_all = cal["is_makeup_other"].to_numpy()
    if mo_all.any():
        shape[mo_all] = weekly[4]
    return shape


def _symmetric_mature_level(
    deseas: np.ndarray,
    cal_hist: pd.DataFrame,
    horizon: int,
    *,
    ar_w: float = 0.08,
    excl_jun: bool = False,
    util_pen: float | None = 9.0,
    wins: tuple[int, ...] = (21, 35, 63, 98),
    wts: tuple[float, ...] = (0.24, 0.34, 0.25, 0.17),
    decay_w: float = 0.0,
    raw_dec: np.ndarray | None = None,
) -> np.ndarray:
    """Unbiased symmetric multi-window level strictly inside mature regime (NO q=0.46, NO h=n 2013 drag!)."""
    log_z = np.log(np.maximum(deseas, 1e-12))
    n = len(log_z)
    age = np.arange(n - 1, -1, -1, dtype=np.float64)
    normal = cal_hist["eval_slice"].isin(["normal_workday", "normal_weekend"]).to_numpy()
    mature = cal_hist["report_date"].ge(MATURE_START).to_numpy()
    pool = (normal & mature) if (normal & mature).sum() >= 12 else (normal & (age < 42))
    if excl_jun:
        nj = pool & (~cal_hist["report_date"].between("2014-06-15", "2014-06-30").to_numpy())
        if nj.sum() >= 14:
            pool = nj
    if pool.sum() < 5:
        pool = normal

    base = 0.0
    for win, w in zip(wins, wts):
        mk = pool & (age < win)
        if mk.sum() < 4:
            mk = pool
        base += w * _trimmed_symmetric_center(log_z[mk], 0.15)
    if util_pen is not None:
        base += _symmetric_utility_shift(log_z - base, cal_hist, prior_pen=util_pen, excl_jun=excl_jun)

    h = np.arange(1, horizon + 1, dtype=np.float64)
    if decay_w > 0.0 and raw_dec is not None:
        raw_log = np.log(np.maximum(raw_dec, 1e-12))
        na = normal & (age < 7)
        if na.sum() >= 3:
            innov = float(np.clip(_trimmed_symmetric_center(raw_log[na], 0.15) - base, -0.20, 0.32))
            return np.exp(base + decay_w * innov * np.exp(-h / 7.0))

    near = pool & (age < 10)
    innov = (
        float(np.clip(_trimmed_symmetric_center(log_z[near], 0.15) - base, -0.18, 0.18))
        if near.sum() >= 3 and ar_w > 0.0
        else 0.0
    )
    return np.exp(base + ar_w * innov * np.exp(-h / 10.0))


def detect_cat4_broad_retail_break(
    daily_df: pd.DataFrame,
    cat4_deseas: np.ndarray,
    cat4_cap_deseas: np.ndarray,
) -> dict:
    """Strictly causal 3-witness broad-retail step-change detector for category4."""
    n = len(daily_df)
    if n < 98:
        return {
            "gate": 0.0,
            "z7_raw": 0.0,
            "z14_raw": 0.0,
            "z7_cap": 0.0,
            "cusum": 0.0,
            "recent_level": float(np.median(cat4_deseas[-14:])),
        }

    u_c4 = daily_df["u_c4"].to_numpy(dtype=np.float64)
    tkt_c4 = daily_df["category4"].to_numpy(dtype=np.float64) / np.maximum(u_c4, 1.0)

    def _z(arr: np.ndarray):
        base = arr[-98:-14]
        k = len(base) // 7
        base = base[-7 * k :]
        mu = float(np.mean(base))
        wk_std = float(np.std(base.reshape(k, 7).mean(axis=1), ddof=1))
        se = max(wk_std, float(np.std(base, ddof=1)) / np.sqrt(7.0), 0.03 * abs(mu), 1.0)
        z7 = (float(np.mean(arr[-7:])) - mu) / (se * np.sqrt(1.0 + 1.0 / k))
        z14 = (float(np.mean(arr[-14:])) - mu) / (se * np.sqrt(0.65 + 1.0 / k))
        return z7, z14, mu, float(np.std(base, ddof=1))

    z7_raw, z14_raw, mu_raw, sd_raw = _z(cat4_deseas)
    z7_cap, z14_cap, _, _ = _z(cat4_cap_deseas)
    z7_tkt, z14_tkt, _, _ = _z(tkt_c4)
    z7_u, _, _, _ = _z(u_c4)

    cusum = 0.0
    for val in cat4_deseas[-14:]:
        cusum = max(0.0, cusum + (float(val) - mu_raw) / max(sd_raw, 1.0) - 0.5)

    rel_lift = float(np.mean(cat4_deseas[-7:])) / max(mu_raw, 1.0) - 1.0

    def _ramp(val: float, lo: float, hi: float) -> float:
        t = float(np.clip((val - lo) / max(hi - lo, 1e-9), 0.0, 1.0))
        return t * t * (3.0 - 2.0 * t)

    g_raw = _ramp(min(z7_raw, z14_raw), 2.5, 4.5)
    g_cap = _ramp(min(z7_cap, z14_cap), 2.0, 4.0)
    g_breadth = max(_ramp(min(z7_tkt, z14_tkt), 2.0, 4.0), _ramp(z7_u, 2.0, 4.0))
    g_lift = _ramp(rel_lift, 0.25, 0.60)
    g_cusum = _ramp(cusum, 4.5, 8.0)

    gate = float(g_raw * g_cap * g_breadth * g_lift * g_cusum)
    recent_lvl = float(0.55 * np.median(cat4_deseas[-10:]) + 0.45 * np.median(cat4_deseas[-14:]))
    return {
        "gate": gate,
        "z7_raw": float(z7_raw),
        "z14_raw": float(z14_raw),
        "z7_cap": float(z7_cap),
        "z14_cap": float(z14_cap),
        "z7_tkt": float(z7_tkt),
        "cusum": float(cusum),
        "rel_lift": float(rel_lift),
        "base_level": float(mu_raw),
        "recent_level": recent_lvl,
    }


def _project_active_users(daily_df: pd.DataFrame, horizon: int) -> np.ndarray:
    """Causal damped projection of active_users strictly <= cutoff_date."""
    u = daily_df["active_users"].to_numpy(dtype=np.float64)
    cur = float(np.median(u[-5:]))
    if len(u) >= 35:
        slope = float((np.median(u[-7:]) - np.median(u[-35:-28])) / 28.0)
        slope = float(np.clip(slope, -0.002 * cur, 0.004 * cur))
    else:
        slope = 0.0
    h = np.arange(1, horizon + 1, dtype=np.float64)
    return cur + slope * 35.0 * (1.0 - np.exp(-h / 35.0))


def _project_7d_yield_ratio(daily_df: pd.DataFrame, horizon: int) -> tuple[np.ndarray, np.ndarray]:
    """Causal normalized mfd_7daily_yield history & damped forward trajectory strictly <= cutoff_date."""
    yld7 = daily_df["mfd_7daily_yield"].to_numpy(dtype=np.float64)
    yld_cur = float(np.median(yld7[-5:]))
    yld_rat = np.maximum(yld7, 0.5) / max(yld_cur, 0.5)
    prev7 = float(np.median(yld7[-28:-21])) if len(yld7) >= 28 else yld_cur
    sl7 = float(np.clip((yld_cur - prev7) / 21.0, -0.025, 0.010))
    h = np.arange(1, horizon + 1, dtype=np.float64)
    yld_fut_rat = np.clip(yld_cur + sl7 * 22.0 * (1.0 - np.exp(-h / 22.0)), 2.5, 8.0) / max(yld_cur, 0.5)
    return yld_rat, yld_fut_rat


# =============================================================================
# MODEL 1: r8_b1_standalone_7channel_cn (True Bottom-Up 7-Channel Accounting)
# =============================================================================


def r8_b1_standalone_7channel_cn(
    train_df: pd.DataFrame,
    future_df: pd.DataFrame,
    cutoff_date,
    *,
    ledger: StandaloneLedger | None = None,
    cat4_break_enabled: bool = True,
) -> pd.DataFrame:
    """True standalone bottom-up 7-channel exact accounting model."""
    with threadpool_limits(limits=1):
        cutoff = pd.Timestamp(cutoff_date)
        led = ledger if ledger is not None else StandaloneLedger.read(cutoff)
        data = led.through(cutoff)
        d = data["daily"]
        fut_dates = _to_dates(future_df["report_date"])
        fcal = get_calendar(fut_dates)
        n, H = len(d), len(fcal)

        if train_df is not None and len(train_df) > 0:
            tr_dates = _to_dates(train_df["report_date"])
            tr_max = tr_dates.loc[tr_dates <= cutoff].max()
            if pd.Timestamp(tr_max) != cutoff:
                raise ValueError(f"train_df cutoff mismatch: {tr_max} vs {cutoff}")

        yld_rat, yld_fut_rat = _project_7d_yield_ratio(d, H)
        h_arr = np.arange(1, H + 1, dtype=np.float64)
        users = np.maximum(d["active_users"].to_numpy(dtype=np.float64), 1.0)
        users_fut = _project_active_users(d, H)
        ybal = np.maximum(d["yBalance"].to_numpy(dtype=np.float64), 1.0)
        tbal_cur = float(d["tBalance"].iat[-1])
        st_rat = ybal / max(tbal_cur, 1.0)

        util_pen = 8.5

        # 1) purchase_bank_amt (Mon peak, high yield elasticity)
        rb = np.maximum(d["purchase_bank_amt"].to_numpy(dtype=np.float64), 1.0)
        cb = np.maximum(d["cap_bank"].to_numpy(dtype=np.float64), 1.0)
        sh_b = _fit_channel_shape(
            d, fcal, np.log(cb) - 0.90 * np.log(yld_rat), True, "bank",
            we_hl=28.0, wd_sh=0.68, we_sp=0.45, dom_ridge=8.0, post_we_drift=0.25,
        )
        p_b = (yld_fut_rat**0.90) * _symmetric_mature_level(
            rb / ((yld_rat**0.90) * np.exp(sh_b[:n])), d, H, util_pen=util_pen,
        ) * np.exp(sh_b[n:])

        # 2) purchase_bal_amt (Wed/Thu peak, moderate yield elasticity)
        rl = np.maximum(d["purchase_bal_amt"].to_numpy(dtype=np.float64), 1.0)
        cl = np.maximum(d["cap_bal"].to_numpy(dtype=np.float64), 1.0)
        sh_l = _fit_channel_shape(
            d, fcal, np.log(cl) - 0.45 * np.log(yld_rat), True, "bal",
            is_retail=True, we_hl=28.0, wd_sh=0.68, we_sp=0.45, dom_ridge=10.0, post_we_drift=0.25,
        )
        p_l = (yld_fut_rat**0.45) * _symmetric_mature_level(
            rl / ((yld_rat**0.45) * np.exp(sh_l[:n])), d, H, util_pen=util_pen,
        ) * np.exp(sh_l[n:])

        # 3) tftocard_amt (ONLY channel with historical June/March bank-run de-stressing + 1M Shibor spread)
        rc = np.maximum(d["tftocard_amt"].to_numpy(dtype=np.float64), 1.0)
        cc = np.maximum(d["cap_card"].to_numpy(dtype=np.float64), 1.0)
        cs_adj = st_rat**0.74
        lc = np.log(cc) - np.log(cs_adj)
        stc = estimate_historical_card_stress(d, lc, march_scale=1.25)
        sh_c = _fit_channel_shape(
            d, fcal, lc - stc, False, "card_sp",
            excl_jun=True, we_hl=22.0, wd_hl=85.0, wd_sh=0.84, we_sp=0.65,
            dom_ridge=5.0, post_we_drift=0.35, mp_prior_r=0.37,
        )
        dec_a = 0.50 if float(stc[-1]) > 0.10 else 0.0
        des_c = rc / (cs_adj * np.exp(stc + sh_c[:n]))
        r_c = _symmetric_mature_level(
            des_c, d, H, excl_jun=True, util_pen=util_pen,
            decay_w=dec_a, raw_dec=rc / (cs_adj * np.exp(sh_c[:n])),
        ) * np.exp(sh_c[n:])

        # Smooth 21d EWMA turnover anchor on tftocard (15% geometric weight)
        norm_c = d["eval_slice"].isin(["normal_workday", "normal_weekend"]).to_numpy() & d["report_date"].ge(MATURE_START).to_numpy()
        nj_c = norm_c & (~d["report_date"].between("2014-06-15", "2014-06-30").to_numpy())
        if nj_c.sum() >= 14:
            norm_c = nj_c
        if norm_c.sum() >= 6:
            age_c = np.arange(n - 1, -1, -1, dtype=np.float64)
            w_ew = np.exp2(-age_c[norm_c] / 21.0)
            lv_ew = np.exp(float(np.average(np.log(np.maximum(des_c[norm_c], 1.0)), weights=w_ew)))
            r_c = (r_c**0.85) * ((lv_ew * np.exp(sh_c[n:])) ** 0.15)

        if "Interest_1_M" in d:
            shib = d["Interest_1_M"].ffill().to_numpy(dtype=np.float64)
            sh_sp = float(np.median(shib[-5:]) - np.median(shib[-42:]))
            r_c = r_c * np.exp(0.05 * np.clip(sh_sp, -1.0, 1.5) * np.exp(-h_arr / 14.0))

        # 4) tftobal_amt (flat DOM, high weekend ratio, NO June de-stressing)
        rt = np.maximum(d["tftobal_amt"].to_numpy(dtype=np.float64), 1.0)
        ct = np.maximum(d["cap_tobal"].to_numpy(dtype=np.float64), 1.0)
        sh_t = _fit_channel_shape(
            d, fcal, np.log(ct) - 0.25 * np.log(st_rat), False, "tobal",
            is_retail=True, we_hl=26.0, wd_sh=0.80, we_sp=0.60, dom_ridge=12.0, post_we_drift=0.25, mp_prior_r=0.20,
        )
        r_t = _symmetric_mature_level(
            rt / ((st_rat**0.25) * np.exp(sh_t[:n])), d, H,
            ar_w=0.18, wins=(14, 21, 35, 56), wts=(0.28, 0.34, 0.23, 0.15), util_pen=util_pen,
        ) * np.exp(sh_t[n:])

        # 5) consume_cat123 (per-active-user retail growth, DOM 24-31 lift, NO June de-stressing)
        r1 = np.maximum(d["consume_cat123"].to_numpy(dtype=np.float64), 1.0)
        c1 = np.maximum(d["cap_c123"].to_numpy(dtype=np.float64), 1.0)
        sh_1 = _fit_channel_shape(
            d, fcal, np.log(c1 / users), False, "c123",
            is_retail=True, we_hl=26.0, wd_sh=0.85, we_sp=0.65, dom_ridge=3.0, post_we_drift=0.25, mp_prior_r=0.22,
        )
        r_1 = users_fut * _symmetric_mature_level(
            (r1 / users) / np.exp(sh_1[:n]), d, H, ar_w=0.15, util_pen=util_pen,
        ) * np.exp(sh_1[n:])

        # 6) category4 (causal 3-witness broad-retail step-change detector, NO June de-stressing)
        r4 = np.maximum(d["category4"].to_numpy(dtype=np.float64), 1.0)
        c4 = np.maximum(d["cap_c4"].to_numpy(dtype=np.float64), 1.0)
        sh_4 = _fit_channel_shape(
            d, fcal, np.log(r4), False, "c4",
            is_retail=True, we_hl=36.0, wd_sh=0.70, we_sp=0.45, dom_ridge=16.0,
        )
        c4_deseas = r4 / np.exp(sh_4[:n])
        c4_cap_deseas = c4 / np.exp(sh_4[:n])
        c4_diag = detect_cat4_broad_retail_break(d, c4_deseas, c4_cap_deseas)
        slow_c4 = _symmetric_mature_level(c4_deseas, d, H, ar_w=0.0, util_pen=util_pen)
        gate_eff = c4_diag["gate"] if cat4_break_enabled else 0.0
        if gate_eff > 0.0:
            lvl_c4 = slow_c4 + 0.60 * gate_eff * np.maximum(0.0, c4_diag["recent_level"] - slow_c4)
        else:
            lvl_c4 = slow_c4
        r_4 = lvl_c4 * np.exp(sh_4[n:])

        # Balance-sheet net-flow conservation on the bank-clearing channels (purchase_bank & tftocard)
        sh_approx = float(np.median(d["share_amt"].to_numpy(dtype=np.float64)[-7:]))
        obs_b = d["tBalance"].to_numpy(dtype=np.float64)
        slb = float(np.polyfit(np.arange(min(63, n)), obs_b[-min(63, n) :], 1)[0])
        net_bal = 0.55 * (slb * 20.0 * (1.0 - np.exp(-H / 20.0)) / H) + 0.45 * (
            (obs_b[-1] - obs_b[-min(29, n)]) / max(min(28, n - 1), 1)
        )
        r_clean_hist = (
            d["tftocard_amt"].to_numpy(dtype=np.float64) * np.exp(-stc)
            + d["tftobal_amt"].to_numpy(dtype=np.float64)
            + d["consume_cat123"].to_numpy(dtype=np.float64)
            + d["category4"].to_numpy(dtype=np.float64)
        )
        nf = d["total_purchase_amt"].to_numpy(dtype=np.float64) - r_clean_hist
        net_fl = 0.55 * (0.55 * nf[-14:].mean() + 0.30 * nf[-28:].mean() + 0.15 * nf[-42:].mean())
        # Exclude newly triggered cat4 retail break from the historical balance-gap check
        r4_base_mean = float((slow_c4 * np.exp(sh_4[n:])).mean())
        gap = (p_b.mean() + p_l.mean() + sh_approx) - (r_c.mean() + r_t.mean() + r_1.mean() + r4_base_mean) - 0.5 * (
            net_bal + net_fl
        )
        net_w = 0.36
        p_b = p_b * float(np.clip(1.0 - net_w * gap / max(float(p_b.mean()), 1.0), 0.86, 1.12))
        r_c = r_c * float(np.clip(1.0 + 0.70 * net_w * gap / max(float(r_c.mean()), 1.0), 0.88, 1.12))

        # Closed-loop stock feedback on tftocard over horizon
        cur_b = tbal_cur
        r_c_cl = np.empty(H, dtype=np.float64)
        for hi in range(H):
            sr = float(np.clip(cur_b / max(tbal_cur, 1.0), 0.80, 1.25))
            r_c_cl[hi] = r_c[hi] * (sr**0.55)
            cur_b = max(cur_b + p_b[hi] + p_l[hi] + sh_approx - (r_c_cl[hi] + r_t[hi] + r_1[hi] + r_4[hi]), 1.0)

        # 7) Exact integer-fen rounding & Exact User-Level FAQ #8 share_amt + 0-fen stock conservation
        ch_fc = {
            "purchase_bank_amt": np.maximum(1, np.rint(p_b)).astype(np.int64),
            "purchase_bal_amt": np.maximum(1, np.rint(p_l)).astype(np.int64),
            "tftocard_amt": np.maximum(1, np.rint(r_c_cl)).astype(np.int64),
            "tftobal_amt": np.maximum(1, np.rint(r_t)).astype(np.int64),
            "consume_cat123": np.maximum(1, np.rint(r_1)).astype(np.int64),
            "category4": np.maximum(1, np.rint(r_4)).astype(np.int64),
        }
        dp_final = ch_fc["purchase_bank_amt"] + ch_fc["purchase_bal_amt"]
        rd_final = ch_fc["tftocard_amt"] + ch_fc["tftobal_amt"] + ch_fc["consume_cat123"] + ch_fc["category4"]

        sim_final = simulate_faq8_closed_loop(d, fcal, dp_final, rd_final, led)
        ch_fc["share_amt"] = sim_final["share_amt_fen"]

        pred_p = dp_final + ch_fc["share_amt"]
        pred_r = rd_final

        np.testing.assert_array_equal(pred_p, sum(ch_fc[c] for c in P_CHANNELS))
        np.testing.assert_array_equal(pred_r, sum(ch_fc[c] for c in R_CHANNELS))

        out = pd.DataFrame(
            {
                "report_date": fcal["report_date"].to_numpy(),
                "pred_purchase": pred_p.astype(np.float64),
                "pred_redeem": pred_r.astype(np.float64),
            }
        )
        out.attrs = {
            "model_id": "r8_b1_standalone_7channel_cn",
            "cutoff_date": str(cutoff.date()),
            "faq8_cutoff_agg_diff_fen": sim_final["faq8_cutoff_agg_diff_fen"],
            "faq8_cutoff_user_max_diff_fen": sim_final["faq8_cutoff_user_max_diff_fen"],
            "stock_conservation_max_err_fen": sim_final["stock_conservation_max_err_fen"],
            "cat4_break": c4_diag,
            "card_stress_max": float(stc.max()),
            "channel_means_10k": {c: float(np.mean(ch_fc[c]) / 1e6) for c in ALL_CHANNELS},
        }
        return out


# =============================================================================
# MODEL 2: r8_b2_standalone_tier_count_ticket_cn
#          True Bottom-Up 4-Wealth-Tier (+ zero-bal) x Count x Ticket & Stock x Turnover
# =============================================================================


def _project_tier_users_markov(
    tier_users_hist: np.ndarray,
    usr_mig_df: pd.DataFrame,
    horizon: int,
) -> np.ndarray:
    """Forecast daily user counts N_k(h) across the 5 wealth strata via damped trend + Markov transition."""
    n = len(tier_users_hist)
    cur_n = tier_users_hist[-1].astype(np.float64)
    tot_hist = tier_users_hist.sum(axis=1).astype(np.float64)

    tot_cur = float(np.median(tot_hist[-5:]))
    if n >= 35:
        tot_slope = float((np.median(tot_hist[-7:]) - np.median(tot_hist[-35:-28])) / 28.0)
        tot_slope = float(np.clip(tot_slope, -0.002 * tot_cur, 0.004 * tot_cur))
    else:
        tot_slope = 0.0

    um = usr_mig_df.tail(42).sum().to_numpy(dtype=np.float64).reshape(N_TIERS, N_TIERS)
    um = (um + np.eye(N_TIERS)) / (um.sum(axis=1, keepdims=True) + 1.0)

    shares_now = np.median(tier_users_hist[-7:], axis=0) / max(float(np.median(tot_hist[-7:])), 1.0)
    if n >= 35:
        shares_old = np.median(tier_users_hist[-35:-28], axis=0) / max(float(np.median(tot_hist[-35:-28])), 1.0)
        share_slope = np.clip((shares_now - shares_old) / 28.0, -0.0006, 0.0006)
    else:
        share_slope = np.zeros(N_TIERS, dtype=np.float64)

    out = np.zeros((horizon, N_TIERS), dtype=np.float64)
    state = cur_n.copy()
    for h in range(horizon):
        tot_h = tot_cur + tot_slope * 35.0 * (1.0 - np.exp(-(h + 1) / 35.0))
        markov_next = state @ um
        markov_shares = markov_next / max(float(markov_next.sum()), 1.0)
        trend_shares = np.maximum(shares_now + share_slope * 28.0 * (1.0 - np.exp(-(h + 1) / 28.0)), 0.005)
        trend_shares /= trend_shares.sum()
        blended_shares = 0.35 * markov_shares + 0.65 * trend_shares
        state = tot_h * blended_shares
        out[h] = np.maximum(state, 1.0)
    return out


def _detect_tier_cat4_ticket_break(
    tier_mat: dict[str, np.ndarray],
    cal_hist: pd.DataFrame,
) -> dict:
    """Strictly causal cross-tier broad-retail ticket-expansion detector for category4."""
    n = len(cal_hist)
    c4_amt = tier_mat["c4_amt"]
    c4_cap = tier_mat["c4_cap"]
    c4_u = tier_mat["c4_users"]
    if n < 98:
        return {"gate": 0.0, "tier_z7_tkt": [0.0] * N_TIERS, "breadth_tiers": 0, "users7": 0.0}

    tkt = c4_amt / np.maximum(c4_u, 1.0)
    tkt_cap = c4_cap / np.maximum(c4_u, 1.0)
    z7_list, z14_list = [], []
    tier_confirmed = 0
    for k in range(N_TIERS):
        base = tkt[-98:-14, k]
        wk = len(base) // 7
        base = base[-7 * wk :]
        mu = float(np.mean(base))
        se = max(
            float(np.std(base.reshape(wk, 7).mean(axis=1), ddof=1)),
            float(np.std(base, ddof=1)) / np.sqrt(7.0),
            0.04 * abs(mu),
            1.0,
        )
        z7 = (float(np.mean(tkt[-7:, k])) - mu) / (se * np.sqrt(1.0 + 1.0 / wk))
        z14 = (float(np.mean(tkt[-14:, k])) - mu) / (se * np.sqrt(0.65 + 1.0 / wk))
        base_c = tkt_cap[-98:-14, k]
        mu_c = float(np.mean(base_c))
        se_c = max(float(np.std(base_c, ddof=1)) / np.sqrt(7.0), 0.04 * abs(mu_c), 1.0)
        z7_c = (float(np.mean(tkt_cap[-7:, k])) - mu_c) / se_c
        z7_list.append(float(z7))
        z14_list.append(float(z14))
        if k >= 1 and min(z7, z14) >= 2.2 and z7_c >= 2.0:
            tier_confirmed += 1

    tot_u7 = float(np.mean(c4_u[-7:].sum(axis=1)))
    tot_amt = c4_amt.sum(axis=1)
    base_tot = tot_amt[-98:-14]
    wk = len(base_tot) // 7
    base_tot = base_tot[-7 * wk :]
    mu_tot = float(np.mean(base_tot))
    se_tot = max(float(np.std(base_tot.reshape(wk, 7).mean(axis=1), ddof=1)), 0.03 * mu_tot, 1.0)
    z7_tot = (float(np.mean(tot_amt[-7:])) - mu_tot) / (se_tot * np.sqrt(1.0 + 1.0 / wk))
    z14_tot = (float(np.mean(tot_amt[-14:])) - mu_tot) / (se_tot * np.sqrt(0.65 + 1.0 / wk))

    def _ramp(val: float, lo: float, hi: float) -> float:
        t = float(np.clip((val - lo) / max(hi - lo, 1e-9), 0.0, 1.0))
        return t * t * (3.0 - 2.0 * t)

    g_tiers = _ramp(float(tier_confirmed), 1.5, 3.0)
    g_users = _ramp(tot_u7, 300.0, 450.0)
    g_tot = _ramp(min(z7_tot, z14_tot), 2.5, 4.5)
    gate = float(g_tiers * g_users * g_tot)
    return {
        "gate": gate,
        "tier_z7_tkt": z7_list,
        "tier_z14_tkt": z14_list,
        "breadth_tiers": int(tier_confirmed),
        "users7": tot_u7,
        "z7_tot": float(z7_tot),
        "z14_tot": float(z14_tot),
    }


def r8_b2_standalone_tier_count_ticket_cn(
    train_df: pd.DataFrame,
    future_df: pd.DataFrame,
    cutoff_date,
    *,
    ledger: StandaloneLedger | None = None,
    cat4_break_enabled: bool = True,
) -> pd.DataFrame:
    """True standalone bottom-up 4-wealth-tier (+ zero-bal) x Count x Ticket & Stock x Turnover model."""
    with threadpool_limits(limits=1):
        cutoff = pd.Timestamp(cutoff_date)
        led = ledger if ledger is not None else StandaloneLedger.read(cutoff)
        data = led.through(cutoff)
        d = data["daily"]
        tier_df = data["tier"]
        bmig_df = data["bal_mig"]
        umig_df = data["usr_mig"]

        fut_dates = _to_dates(future_df["report_date"])
        fcal = get_calendar(fut_dates)
        n, H = len(d), len(fcal)

        if train_df is not None and len(train_df) > 0:
            tr_dates = _to_dates(train_df["report_date"])
            tr_max = tr_dates.loc[tr_dates <= cutoff].max()
            if pd.Timestamp(tr_max) != cutoff:
                raise ValueError(f"train_df cutoff mismatch: {tr_max} vs {cutoff}")

        date_keys = d["date_int"].to_numpy(dtype=np.int32)
        tier_cols = [
            "n_users",
            "yBalance",
            "tBalance",
            "dp_amt",
            "dp_cap",
            "dp_users",
            "r_amt",
            "r_cap",
            "r_users",
            "non_c4_r",
            "non_c4_r_cap",
            "non_c4_r_users",
            "c4_amt",
            "c4_cap",
            "c4_users",
            "share_amt",
        ]
        full_idx = pd.MultiIndex.from_product([date_keys, range(N_TIERS)], names=["report_date", "tier"])
        aligned = tier_df[tier_cols].reindex(full_idx, fill_value=0)
        tmat = {col: aligned[col].to_numpy(dtype=np.float64).reshape(n, N_TIERS) for col in tier_cols}

        np.testing.assert_allclose(tmat["dp_amt"].sum(axis=1), d["direct_purchase_amt"].to_numpy(float), atol=0.0)
        np.testing.assert_allclose(tmat["r_amt"].sum(axis=1), d["total_redeem_amt"].to_numpy(float), atol=0.0)

        yld_rat, yld_fut_rat = _project_7d_yield_ratio(d, H)

        # Markov user-tier population projection with sublinear marginal-entrant activity elasticity
        pop_elas = 0.16
        N_raw = _project_tier_users_markov(tmat["n_users"], umig_df, H)
        N_cur = np.maximum(np.median(tmat["n_users"][-5:], axis=0), 1.0)
        pop_mult = np.clip(N_raw / N_cur[None, :], 0.85, 1.20) ** pop_elas

        cutoff_stock = bmig_df.iloc[-1].to_numpy(dtype=np.float64).reshape(N_TIERS, N_TIERS).sum(axis=0)
        stock_shares_cur = np.median(tmat["yBalance"][-14:], axis=0)
        stock_shares_cur /= max(float(stock_shares_cur.sum()), 1.0)

        # Within-B2 hierarchical portfolio prior shape (strictly from B2's own tier sums, ZERO external model!)
        port_dp_cap = np.maximum(tmat["dp_cap"].sum(axis=1), 1.0)
        port_r_cap = np.maximum(tmat["non_c4_r_cap"].sum(axis=1), 1.0)
        tot_yb = np.maximum(tmat["yBalance"].sum(axis=1), 1.0)
        tot_st_rat = tot_yb / max(float(cutoff_stock.sum()), 1.0)
        port_st = estimate_historical_card_stress(d, np.log(port_r_cap) - 0.55 * np.log(tot_st_rat), march_scale=1.25)

        sh_port_p = _fit_channel_shape(
            d, fcal, np.log(port_dp_cap) - 0.60 * np.log(yld_rat), True, "tier_sp_p",
            we_hl=26.0, wd_sh=0.70, we_sp=0.45, dom_ridge=7.0, post_we_drift=0.25,
        )
        sh_port_r = _fit_channel_shape(
            d, fcal, np.log(port_r_cap) - 0.55 * np.log(tot_st_rat) - port_st, False, "tier_sp_r",
            excl_jun=True, we_hl=22.0, wd_hl=90.0, wd_sh=0.82, we_sp=0.62,
            dom_ridge=7.0, post_we_drift=0.30, mp_prior_r=0.35,
        )

        # Empirical Bayes tier-shape weights (affluent tiers keep 78-84% own distinct shape; sparse retail tiers stabilize)
        eb_w = (0.35, 0.45, 0.62, 0.78, 0.84)
        w_st_p = (0.0, 0.12, 0.22, 0.30, 0.35)
        w_st_r = (0.0, 0.22, 0.32, 0.42, 0.50)
        y_scale = 0.64
        py_k = [0.55 * y_scale, 0.35 * y_scale, 0.55 * y_scale, 0.80 * y_scale, 0.90 * y_scale]
        is_ret = [True, True, True, False, False]
        util_pen = 11.0
        st_pow_p, st_pow_r, cl_pow = 0.35, 0.55, 0.45

        dp_ct = np.zeros((H, N_TIERS), dtype=np.float64)
        dp_tr = np.zeros((H, N_TIERS), dtype=np.float64)
        r_ct = np.zeros((H, N_TIERS), dtype=np.float64)
        r_tr = np.zeros((H, N_TIERS), dtype=np.float64)
        st_aff = np.zeros(n, dtype=np.float64)
        june_stress_by_tier: dict[str, float] = {}

        for k in range(N_TIERS):
            Nk = np.maximum(tmat["n_users"][:, k], 1.0)
            yBk = np.maximum(tmat["yBalance"][:, k], 1.0)
            st_rat_k = yBk / max(float(cutoff_stock[k]), 1.0) if k >= 1 else np.ones(n, dtype=np.float64)
            pop_hist_k = (Nk / N_cur[k]) ** pop_elas

            # --- PURCHASE: Law A (active_transactors u_k * conditional ticket) & Law B (stock-elastic turnover) ---
            du = np.maximum(tmat["dp_users"][:, k], 0.5)
            dr = np.maximum(tmat["dp_amt"][:, k], 1.0)
            dc = np.maximum(tmat["dp_cap"][:, k], 1.0)

            sh_own_p = _fit_channel_shape(
                d, fcal, np.log(dc) - py_k[k] * np.log(yld_rat), True, "tier_sp_p",
                is_retail=is_ret[k], we_hl=26.0, wd_sh=0.70, we_sp=0.45, dom_ridge=9.0, post_we_drift=0.25,
            )
            sh_fk_p = eb_w[k] * sh_own_p + (1.0 - eb_w[k]) * sh_port_p

            # Exact algebraic shape split: exp(sh_up) * exp(sh_tp) == exp(sh_fk_p) (zero double-counted WE noise!)
            sh_up = _fit_simple_count_shape(d, fcal, np.log(du / pop_hist_k))
            sh_tp = sh_fk_p - sh_up

            u_fc_p = pop_mult[:, k] * _symmetric_mature_level(
                (du / pop_hist_k) / np.exp(sh_up[:n]), d, H, ar_w=0.06, util_pen=None,
            ) * np.exp(sh_up[n:])
            t_fc_p = (yld_fut_rat ** py_k[k]) * _symmetric_mature_level(
                (dr / du) / ((yld_rat ** py_k[k]) * np.exp(sh_tp[:n])), d, H, ar_w=0.08, util_pen=util_pen,
            ) * np.exp(sh_tp[n:])
            dp_ct[:, k] = u_fc_p * t_fc_p

            if k >= 1:
                sp_adj = st_rat_k**st_pow_p
                dp_tr[:, k] = (yld_fut_rat ** (0.85 * py_k[k])) * _symmetric_mature_level(
                    dr / (sp_adj * (yld_rat ** (0.85 * py_k[k])) * np.exp(sh_fk_p[:n])),
                    d, H, ar_w=0.08, util_pen=util_pen,
                ) * np.exp(sh_fk_p[n:])

            # --- NON-CAT4 REDEEM: Historical June/March bank-run de-stressing ONLY on affluent tiers (T3, T4) ---
            ru = np.maximum(tmat["non_c4_r_users"][:, k], 0.5)
            rr = np.maximum(tmat["non_c4_r"][:, k], 1.0)
            rc = np.maximum(tmat["non_c4_r_cap"][:, k], 1.0)
            aj = k in (3, 4)
            ms = 1.15 if k == 3 else 1.50
            sr_adj = (st_rat_k**st_pow_r) if k >= 1 else np.ones(n, dtype=np.float64)
            st_r = estimate_historical_card_stress(d, np.log(rc / sr_adj), march_scale=ms) if aj else np.zeros(n)
            june_stress_by_tier[TIER_NAMES[k]] = float(st_r.max())
            if k == 4:
                st_aff = st_r

            sh_own_r = _fit_channel_shape(
                d, fcal, np.log(rc / sr_adj) - st_r, False, "tier_sp_r",
                is_retail=is_ret[k], excl_jun=aj, we_hl=22.0, wd_hl=90.0, wd_sh=0.82, we_sp=0.62,
                dom_ridge=9.0, post_we_drift=0.30, mp_prior_r=0.35,
            )
            sh_fk_r = eb_w[k] * sh_own_r + (1.0 - eb_w[k]) * sh_port_r

            sh_ur = _fit_simple_count_shape(d, fcal, np.log(ru / pop_hist_k), excl_jun=aj)
            sh_tr = sh_fk_r - sh_ur
            dec = 0.50 if (aj and float(st_r[-1]) > 0.10) else 0.0

            u_fc_r = pop_mult[:, k] * _symmetric_mature_level(
                (ru / pop_hist_k) / np.exp(0.25 * st_r + sh_ur[:n]), d, H, ar_w=0.06, excl_jun=aj, util_pen=None,
            ) * np.exp(sh_ur[n:])
            t_fc_r = _symmetric_mature_level(
                (rr / ru) / np.exp(0.75 * st_r + sh_tr[:n]), d, H,
                ar_w=0.08, excl_jun=aj, util_pen=util_pen, decay_w=dec, raw_dec=(rr / ru) / np.exp(sh_tr[:n]),
            ) * np.exp(sh_tr[n:])
            r_ct[:, k] = u_fc_r * t_fc_r

            if k >= 1:
                r_tr[:, k] = _symmetric_mature_level(
                    rr / (sr_adj * np.exp(st_r + sh_fk_r[:n])), d, H,
                    ar_w=0.08, excl_jun=aj, util_pen=util_pen, decay_w=dec, raw_dec=rr / (sr_adj * np.exp(sh_fk_r[:n])),
                ) * np.exp(sh_fk_r[n:])

        # --- TIER-LEVEL CATEGORY4 (Active c4 users x conditional c4 ticket + cross-tier ticket-break detector) ---
        c4_break = _detect_tier_cat4_ticket_break(tmat, d)
        gate_c4 = c4_break["gate"] if cat4_break_enabled else 0.0

        c4_agg = np.maximum(tmat["c4_amt"].sum(axis=1), 1.0)
        sh_c4 = _fit_channel_shape(
            d, fcal, np.log(c4_agg), False, "c4",
            is_retail=True, we_hl=36.0, wd_sh=0.70, we_sp=0.45, dom_ridge=16.0,
        )
        c4_fc = np.zeros((H, N_TIERS), dtype=np.float64)
        c4_base_fc = np.zeros((H, N_TIERS), dtype=np.float64)
        for k in range(N_TIERS):
            uk = np.maximum(tmat["c4_users"][:, k], 0.5)
            ak = np.maximum(tmat["c4_amt"][:, k], 1.0)
            pop_hist_k = (np.maximum(tmat["n_users"][:, k], 1.0) / N_cur[k]) ** pop_elas
            pu_fc = pop_mult[:, k] * _symmetric_mature_level(
                uk / (pop_hist_k * np.exp(0.5 * sh_c4[:n])), d, H, ar_w=0.05, util_pen=None,
            ) * np.exp(0.5 * sh_c4[n:])
            tkt_deseas = (ak / uk) / np.exp(0.5 * sh_c4[:n])
            slow_tkt = _symmetric_mature_level(tkt_deseas, d, H, ar_w=0.0, util_pen=util_pen)
            c4_base_fc[:, k] = pu_fc * slow_tkt * np.exp(0.5 * sh_c4[n:])
            if gate_c4 > 0.0:
                recent_tkt = float(0.55 * np.median(tkt_deseas[-10:]) + 0.45 * np.median(tkt_deseas[-14:]))
                tkt_target = slow_tkt + 0.60 * gate_c4 * np.maximum(0.0, recent_tkt - slow_tkt)
            else:
                tkt_target = slow_tkt
            c4_fc[:, k] = pu_fc * tkt_target * np.exp(0.5 * sh_c4[n:])

        # --- CLOSED-LOOP 5-TIER BALANCE STOCK RECURSION ---
        tdp = np.zeros((H, N_TIERS), dtype=np.float64)
        trd = np.zeros((H, N_TIERS), dtype=np.float64)
        cur_st = cutoff_stock.copy()
        rate = float(np.median(d["mfd_daily_yield"].tail(5))) / 10_000.0
        for hi in range(H):
            for k in range(N_TIERS):
                wsp, wsr = w_st_p[k], w_st_r[k]
                sr_dyn = float(np.clip(cur_st[k] / max(float(cutoff_stock[k]), 1.0), 0.78, 1.25)) if k >= 1 else 1.0
                if wsp > 0.0:
                    tdp[hi, k] = (dp_ct[hi, k] ** (1.0 - wsp)) * ((dp_tr[hi, k] * (sr_dyn ** (0.5 * cl_pow))) ** wsp)
                else:
                    tdp[hi, k] = dp_ct[hi, k]
                if wsr > 0.0:
                    nc4 = (r_ct[hi, k] ** (1.0 - wsr)) * ((r_tr[hi, k] * (sr_dyn ** cl_pow)) ** wsr)
                else:
                    nc4 = r_ct[hi, k]
                trd[hi, k] = nc4 + c4_fc[hi, k]
            avail = cur_st + tdp[hi] + cur_st * rate
            trd[hi] = np.minimum(trd[hi], 0.98 * avail)
            closing = np.maximum(avail - trd[hi], 0.0)
            cur_st = 0.85 * closing + 0.15 * (float(closing.sum()) * stock_shares_cur)

        # Affluent-tier balance-sheet net-flow coherence
        sh_approx = float(np.median(d["share_amt"].to_numpy(dtype=np.float64)[-7:]))
        obs_b = d["tBalance"].to_numpy(dtype=np.float64)
        slb = float(np.polyfit(np.arange(min(63, n)), obs_b[-min(63, n) :], 1)[0])
        net_bal = 0.55 * (slb * 20.0 * (1.0 - np.exp(-H / 20.0)) / H) + 0.45 * (
            (obs_b[-1] - obs_b[-min(29, n)]) / max(min(28, n - 1), 1)
        )
        r_norm = d["total_redeem_amt"].to_numpy(dtype=np.float64) - tmat["non_c4_r"][:, 4] * (1.0 - np.exp(-st_aff))
        nf = d["total_purchase_amt"].to_numpy(dtype=np.float64) - r_norm
        net_fl = 0.55 * (0.55 * nf[-14:].mean() + 0.30 * nf[-28:].mean() + 0.15 * nf[-42:].mean())
        c4_lift_mean = float((c4_fc - c4_base_fc).sum(axis=1).mean())
        gap = (tdp.sum(axis=1).mean() + sh_approx) - (trd.sum(axis=1).mean() - c4_lift_mean) - 0.5 * (
            net_bal + net_fl
        )
        net_w = 0.38
        aff_p = float(tdp[:, 3:].sum(axis=1).mean())
        aff_r = float(trd[:, 3:].sum(axis=1).mean())
        tdp[:, 3:] = tdp[:, 3:] * float(np.clip(1.0 - net_w * gap / max(aff_p, 1.0), 0.86, 1.14))
        trd[:, 3:] = trd[:, 3:] * float(np.clip(1.0 + 0.65 * net_w * gap / max(aff_r, 1.0), 0.86, 1.14))

        # Exact integer-fen tier aggregation & Exact User-Level FAQ #8 interest + 0-fen stock conservation
        tier_dp_int = np.maximum(1, np.rint(tdp)).astype(np.int64)
        tier_r_int = np.maximum(1, np.rint(trd)).astype(np.int64)
        dp_total = tier_dp_int.sum(axis=1)
        r_total = tier_r_int.sum(axis=1)

        sim = simulate_faq8_closed_loop(d, fcal, dp_total, r_total, led)
        share_total = sim["share_amt_fen"]

        pred_p = dp_total + share_total
        pred_r = r_total

        np.testing.assert_array_equal(pred_p, tier_dp_int.sum(axis=1) + share_total)
        np.testing.assert_array_equal(pred_r, tier_r_int.sum(axis=1))

        out = pd.DataFrame(
            {
                "report_date": fcal["report_date"].to_numpy(),
                "pred_purchase": pred_p.astype(np.float64),
                "pred_redeem": pred_r.astype(np.float64),
            }
        )
        out.attrs = {
            "model_id": "r8_b2_standalone_tier_count_ticket_cn",
            "cutoff_date": str(cutoff.date()),
            "faq8_cutoff_agg_diff_fen": sim["faq8_cutoff_agg_diff_fen"],
            "faq8_cutoff_user_max_diff_fen": sim["faq8_cutoff_user_max_diff_fen"],
            "stock_conservation_max_err_fen": sim["stock_conservation_max_err_fen"],
            "cat4_tier_break": c4_break,
            "june_stress_by_tier": june_stress_by_tier,
            "tier_dp_means_10k": {TIER_NAMES[k]: float(tier_dp_int[:, k].mean() / 1e6) for k in range(N_TIERS)},
            "tier_r_means_10k": {TIER_NAMES[k]: float(tier_r_int[:, k].mean() / 1e6) for k in range(N_TIERS)},
            "share_mean_10k": float(share_total.mean() / 1e6),
            "cat4_total_mean_10k": float(c4_fc.sum(axis=1).mean() / 1e6),
            "cat4_break_lift_10k": float(c4_lift_mean / 1e6),
        }
        return out
