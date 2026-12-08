"""Round 9 Workstream W33C — Surgical Fix of Paradigm 3 Standalone 7-Channel Micro-Ledger.

Produces `r9_b1_7channel_fastdow_cn`:
  - 100% standalone directly from raw `user_balance_table.csv`, `mfd_day_share_interest.csv`,
    and `mfd_bank_shibor.csv` strictly <= cutoff_date.
  - AST-verified ZERO imports of any non-micro or periodic model module.
  - Exact 0-fen user-level FAQ #8 interest (`share_amt`) and 0-fen closed-loop stock conservation.
  - Two surgical, domain-grounded fixes over `r8_b1_standalone_7channel_cn`:
      1) Fast Per-Weekday Exponential-Decay Purchase DOW + Yield-Elastic Level Reconciliation:
         Replaces slow within-weekday DOW (`wd_hl=115, wd_sh=0.68`) on `purchase_bank_amt` and
         `purchase_bal_amt` with Huber-stabilized fast per-weekday exponential-decay DOW
         (`wd_hl=55d, wd_sh=0.80`) with empirical-Bayes peer shrinkage toward their own exact
         bottom-up composite `direct_purchase_amt = purchase_bank_amt + purchase_bal_amt`,
         un-damped weekend DOM centering (`dom_we_damp=0.95`), stable weekend half-life (`we_hl=80d`),
         and calibrated yield elasticities (`1.22` bank / `0.82` bal) eliminating the `m7P` (+4%)
         and `m8P` (-10%) level swings.
      2) Clean Month-End Redeem Ramp + Mature `pre1`/`pre_long1` Separation:
         Replaces the diluted late-only `tftocard_amt` & `consume_cat123` DOM basis with a clean
         conjugate-prior month-end repayment ramp (`clip((dom-22)/7, 0, 1) + (dom>=27)`),
         separates CNY Eve (`2014-01-30`) & `2013-09-30` (`pre_long1`) out of short-holiday `pre1`
         fitting, shrinks `pre_long1` cleanly toward mature 2014 `pre1` (preserving Yu'EBao T+1
         `Sep 29 P > Sep 30 P` without crashing `Sep 30`), and blends a 10% micro-ledger
         active-transactor count × conditional-ticket anchor on `tftocard_amt`.
"""

from __future__ import annotations

from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
DAY = pd.Timedelta(days=1)
PRED_COLS = ["pred_purchase", "pred_redeem"]
TARGETS = ["total_purchase_amt", "total_redeem_amt"]

# Exact 7 accounting channels
P_CHANNELS = ["purchase_bank_amt", "purchase_bal_amt", "share_amt"]
R_CHANNELS = ["tftocard_amt", "tftobal_amt", "consume_cat123", "category4"]
ALL_CHANNELS = P_CHANNELS + R_CHANNELS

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
        daily_parts = []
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

        block = pd.concat(daily_parts).groupby(level=0).sum()
        if self._daily_cache is None:
            self._daily_cache = block
        else:
            self._daily_cache = pd.concat([self._daily_cache, block]).groupby(level=0).sum()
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
        return {"daily": daily_df}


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
# Symmetric Statistics, Fast Huber DOW, Conjugate Month-End DOM & Clean Holidays
# =============================================================================


def _trimmed_symmetric_center(x: np.ndarray, trim_frac: float = 0.15) -> float:
    """Unbiased symmetric robust center (ZERO negative quantile shift!)."""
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


def _huber_wmean(vals: np.ndarray, w: np.ndarray, init: float, delta: float = 0.28, n_iter: int = 3) -> float:
    """Weighted Huber M-estimator (3 IRLS steps) for outlier-resistant fast DOW."""
    if len(vals) == 0 or float(w.sum()) <= 0.0:
        return 0.0
    mu = float(init)
    for _ in range(n_iter):
        res = vals - mu
        abs_r = np.abs(res)
        hw = np.where(abs_r <= delta, 1.0, delta / np.maximum(abs_r, 1e-9))
        wt = w * hw
        s = float(wt.sum())
        if s <= 0.0:
            break
        mu = float(np.dot(wt, vals) / s)
    return mu


def _bayesian_ridge(
    X: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    pen_vec: np.ndarray,
    beta0: np.ndarray | None = None,
) -> np.ndarray:
    """Exact conjugate Gaussian-prior Ridge: argmin sum w_i(x_i'b - y_i)^2 + sum pen_j(b_j - b0_j)^2."""
    gram = X.T * w
    rhs = gram @ y
    if beta0 is not None:
        rhs = rhs + pen_vec * beta0
    return np.linalg.solve(gram @ X + np.diag(pen_vec), rhs)


def _symmetric_utility_shift(
    log_resid: np.ndarray,
    cal_hist: pd.DataFrame,
    prior_pen: float = 9.0,
    hl: float = 48.0,
    excl_jun: bool = False,
) -> float:
    """Symmetric regularized expected-reward modal centering strictly <= cutoff_date."""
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


def estimate_historical_card_stress(
    daily_df: pd.DataFrame,
    log_series: np.ndarray,
    march_scale: float = 1.25,
) -> np.ndarray:
    """Strictly causal historical bank-run stress estimator ONLY for tftocard_amt.

    Strictly uses observed dates <= cutoff_date. NEVER touches future dates or future is_quarter_end_month.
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

    # 2) Historical March 2014 Q-end liquidity outflow stress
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
    fast_p_dow: bool = False,
    huber_delta: float = 0.28,
    we_hl: float = 28.0,
    wd_hl: float = 115.0,
    wd_sh: float = 0.80,
    we_sp: float = 0.55,
    use_rf_wd: bool = False,
    use_rf_we: bool = True,
    dom_hl: float = 180.0,
    dom_old_w: float = 0.22,
    dom_ridge: float = 8.0,
    me_ridge: float | None = None,
    dom_we_damp: float = 0.95,
    loc_win: int = 29,
    post_we_drift: float = 0.0,
    mp_prior_r: float = 0.35,
    peer_wk: np.ndarray | None = None,
    peer_wd_w: float = 0.0,
    peer_we_w: float = 0.0,
    beta0_ramp: float = 0.0,
    beta0_ge27: float = 0.0,
    pl1_p_prior: float = -0.05,
    pl1_p_shrink: float = 9.0,
    pl1_r_prior: float = -0.02,
    pl1_r_shrink: float = 10.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Channel-native DOW + low-DOF DOM + clean Chinese holiday shape fitter."""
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
        rs_dom = np.where(estab, 1.0, np.where(mature, 0.70, dom_old_w))
    elif mature.sum() >= 10:
        rf = np.where(mature, 1.0, 0.25)
        rs = np.where(mature, 1.0, 0.30)
        rs_dom = np.where(mature, 1.0, dom_old_w)
    else:
        rf = np.where(age < 56, 1.0, 0.25)
        rs = np.where(age < 63, 1.0, 0.30)
        rs_dom = np.where(age < 63, 1.0, dom_old_w)

    w_we = (rf if use_rf_we else rs) * np.exp2(-age / we_hl) * normal
    w_wd = (rf if use_rf_wd else rs) * np.exp2(-age / wd_hl) * normal
    w_dom = rs_dom * np.exp2(-age / dom_hl) * normal
    if excl_jun:
        ij = hist["report_date"].between("2014-06-01", "2014-06-30").to_numpy()
        w_dom = np.where(ij, 0.08 * w_dom, w_dom)
        w_we = np.where(ij, 0.35 * w_we, w_we)
        w_wd = np.where(ij, 0.35 * w_wd, w_wd)

    def _loc(arr: np.ndarray) -> np.ndarray:
        s = pd.Series(arr).where(pd.Series(normal))
        return (
            s.rolling(loc_win, center=True, min_periods=3)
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

    # Build channel-native DOM basis (centered BEFORE weekend damping so weekends have zero bias shift!)
    d_arr = cal["dom"].to_numpy(dtype=np.float64)
    u = cal["dom_frac"].to_numpy(dtype=np.float64)
    ang = 2.0 * np.pi * u
    ramp22 = np.clip((d_arr - 22.0) / 7.0, 0.0, 1.0)
    ge27 = (d_arr >= 27).astype(np.float64)
    mr = me_ridge if me_ridge is not None else dom_ridge

    beta0: np.ndarray | None = None
    if basis_kind in ("bank", "bal"):
        X_raw = np.column_stack(
            [
                np.sin(ang),
                np.cos(ang),
                np.sin(2.0 * ang),
                np.cos(2.0 * ang),
                (d_arr == 1).astype(np.float64),
                (d_arr <= 3).astype(np.float64),
                np.isin(d_arr, [5, 10, 15]).astype(np.float64),
                cal["is_payday_shifted"].to_numpy(dtype=np.float64),
                cal["is_first_workday"].to_numpy(dtype=np.float64),
                cal["is_last_workday"].to_numpy(dtype=np.float64),
                np.clip((d_arr - 24.0) / 6.0, 0.0, 1.0),
            ]
        )
        pen = np.full(X_raw.shape[1], dom_ridge, dtype=np.float64)
        damp = dom_we_damp
    elif basis_kind == "card_me":
        # Clean month-end clearing & repayment ramp on tftocard_amt
        X_raw = np.column_stack([(d_arr <= 3).astype(np.float64), ramp22, ge27])
        pen = np.array([dom_ridge, mr, mr], dtype=np.float64)
        beta0 = np.array([0.0, beta0_ramp, beta0_ge27], dtype=np.float64)
        damp = dom_we_damp
    elif basis_kind == "c123":
        # Retail consumption cycle + month-end repayment ramp on consume_cat123
        X_raw = np.column_stack([np.sin(ang), np.cos(ang), (d_arr <= 3).astype(np.float64), ramp22, ge27])
        pen = np.array([dom_ridge, dom_ridge, dom_ridge, mr, mr], dtype=np.float64)
        beta0 = np.array([0.0, 0.0, 0.0, beta0_ramp, beta0_ge27], dtype=np.float64)
        damp = dom_we_damp
    else:
        X_raw = np.column_stack(
            [
                np.sin(ang),
                np.cos(ang),
                (d_arr <= 3).astype(np.float64),
                (d_arr >= 28).astype(np.float64),
            ]
        )
        pen = np.full(X_raw.shape[1], dom_ridge, dtype=np.float64)
        damp = 0.70

    X_c = X_raw - ((X_raw[:n].T @ w_dom) / max(float(w_dom.sum()), 1e-9))[None, :]
    X_dom = X_c * np.where(cal["dow"].to_numpy() >= 5, damp, 1.0)[:, None]
    dom_eff = np.zeros(m, dtype=np.float64)

    for _ in range(3):
        rc = log_y - _loc(log_y - weekly[dow[:n]]) - dom_eff[:n]
        mk_wd, mk_we = normal & (dow[:n] < 5), normal & (dow[:n] >= 5)
        if fast_p_dow:
            we_gap = _huber_wmean(rc[mk_we], w_we[mk_we], float(np.mean(weekly[5:])), delta=0.35) - _huber_wmean(
                rc[mk_wd], w_we[mk_wd], 0.0, delta=0.28
            )
            wd_raw = np.array(
                [
                    _huber_wmean(rc[normal & (dow[:n] == k)], w_wd[normal & (dow[:n] == k)], weekly[k], delta=huber_delta)
                    if (normal & (dow[:n] == k)).any()
                    else 0.0
                    for k in range(5)
                ],
                dtype=np.float64,
            )
            we_raw = np.array(
                [
                    _huber_wmean(rc[normal & (dow[:n] == k)], w_we[normal & (dow[:n] == k)], weekly[k], delta=0.35)
                    if (normal & (dow[:n] == k)).any()
                    else 0.0
                    for k in (5, 6)
                ],
                dtype=np.float64,
            )
        else:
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
        wd_raw -= float(np.mean(wd_raw))
        we_est = we_gap + we_sp * (we_raw - float(np.mean(we_raw)))

        if peer_wk is not None:
            wd_est = (1.0 - peer_wd_w) * wd_raw + peer_wd_w * peer_wk[:5]
            we_est = (1.0 - peer_we_w) * we_est + peer_we_w * peer_wk[5:]
        else:
            wd_est = wd_raw
        weekly[:5] = wd_sh * wd_est
        weekly[5:] = we_est

        rc2 = log_y - _loc(log_y - weekly[dow[:n]])
        beta_dom = _bayesian_ridge(X_dom[:n], np.clip(rc2 - weekly[dow[:n]], -0.38, 0.38), w_dom, pen, beta0=beta0)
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

    # Short 3-day statutory holidays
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

    # Pre-holiday & post-holiday workdays
    # Surgical Fix #2b: fit `pre1` strictly on short-holiday eve workdays (excluding CNY Eve 2014-01-30
    # and 2013-09-30), and shrink `pre_long1` cleanly toward mature 2014 `pre1`!
    nmk, nhl = ~cal["is_makeup_workday"].to_numpy(), ~cal["is_statutory_holiday"].to_numpy()
    pl1_all = cal["pre_long1"].to_numpy()
    for col, prp, prr in [("pre2", 0.04, 0.01), ("pre1", -0.20, 0.00), ("post1", 0.02, 0.01 if is_retail else 0.08)]:
        ev = cal[col].to_numpy() & nmk & nhl
        if ev.any():
            pr = prp if is_purchase else prr
            eh = (ev[:n] & (~pl1_all[:n])) if col == "pre1" else ev[:n]
            eff = (
                float((haw[eh] @ np.clip(rel[eh] - shape[:n][eh], -0.55, 0.45) + 3.2 * pr) / (haw[eh].sum() + 3.2))
                if eh.any()
                else pr
            )
            if col == "post1" and is_purchase:
                eff = max(eff, 0.0)
            shape[ev] += eff

    pl1 = pl1_all & nmk & nhl
    if pl1.any():
        pr_ex = pl1_p_prior if is_purchase else (0.0 if is_retail else pl1_r_prior)
        sh_k = pl1_p_shrink if is_purchase else pl1_r_shrink
        eh = pl1[:n]
        if eh.any():
            wpl = np.exp2(-age[eh] / 180.0) * np.where(mature[eh], 1.0, 0.25)
            cl_lo = -0.35 if is_purchase else -0.20
            eff_ex = float((wpl @ np.clip(rel[eh] - shape[:n][eh], cl_lo, 0.15) + sh_k * pr_ex) / (wpl.sum() + sh_k))
        else:
            eff_ex = pr_ex
        shape[pl1] += eff_ex

    return shape, weekly


def _fit_simple_count_shape(
    cal_hist: pd.DataFrame,
    cal_fut: pd.DataFrame,
    log_u: np.ndarray,
    excl_jun: bool = False,
) -> np.ndarray:
    """Smooth low-DOF seasonal shape for active-transactor counts (exact algebraic complement to ticket)."""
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
    """Unbiased symmetric multi-window level strictly inside mature regime."""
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
# MODEL: r9_b1_7channel_fastdow_cn (Surgically Fixed 7-Channel Micro-Ledger)
# =============================================================================


def r9_b1_7channel_fastdow_cn(
    train_df: pd.DataFrame,
    future_df: pd.DataFrame,
    cutoff_date,
    *,
    ledger: StandaloneLedger | None = None,
    cat4_break_enabled: bool = True,
) -> pd.DataFrame:
    """True standalone bottom-up 7-channel exact accounting model with fast Purchase DOW & month-end Redeem."""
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

        # ---------------------------------------------------------------------
        # FIX #1: Fast Per-Weekday Huber DOW + Peer EB Shrinkage + Yield Elasticity
        #         separately on purchase_bank_amt and purchase_bal_amt
        # ---------------------------------------------------------------------
        yb_elas, yl_elas = 1.22, 0.82
        ydp_elas = 0.65 * yb_elas + 0.35 * yl_elas

        rb = np.maximum(d["purchase_bank_amt"].to_numpy(dtype=np.float64), 1.0)
        cb = np.maximum(d["cap_bank"].to_numpy(dtype=np.float64), 1.0)
        rl = np.maximum(d["purchase_bal_amt"].to_numpy(dtype=np.float64), 1.0)
        cl = np.maximum(d["cap_bal"].to_numpy(dtype=np.float64), 1.0)

        p_shape_kw = dict(
            fast_p_dow=True,
            huber_delta=0.28,
            wd_hl=55.0,
            we_hl=80.0,
            wd_sh=0.80,
            we_sp=0.55,
            use_rf_wd=True,
            use_rf_we=False,
            dom_hl=180.0,
            dom_we_damp=0.95,
            loc_win=29,
            post_we_drift=0.0,
            pl1_p_prior=-0.05,
            pl1_p_shrink=9.0,
        )
        # Peer DOW anchor strictly from our own exact composite cap_bank + cap_bal
        _, wk_dp = _fit_channel_shape(
            d, fcal, np.log(cb + cl) - ydp_elas * np.log(yld_rat), True, "bank",
            **{**p_shape_kw, "wd_sh": 1.0, "dom_ridge": 6.5},
        )

        # 1) purchase_bank_amt (Mon peak, high yield elasticity, mild peer shrinkage)
        sh_b, _ = _fit_channel_shape(
            d, fcal, np.log(cb) - yb_elas * np.log(yld_rat), True, "bank",
            **p_shape_kw, dom_ridge=6.5, peer_wk=wk_dp, peer_wd_w=0.30, peer_we_w=0.28,
        )
        p_wins = (18, 32, 60, 95)
        p_wts = (0.24, 0.34, 0.25, 0.17)
        p_b = (yld_fut_rat**yb_elas) * _symmetric_mature_level(
            rb / ((yld_rat**yb_elas) * np.exp(sh_b[:n])),
            d, H, ar_w=0.0, wins=p_wins, wts=p_wts, util_pen=16.0,
        ) * np.exp(sh_b[n:])

        # 2) purchase_bal_amt (higher daily volatility, stronger peer shrinkage toward bank+bal composite)
        sh_l, _ = _fit_channel_shape(
            d, fcal, np.log(cl) - yl_elas * np.log(yld_rat), True, "bal",
            is_retail=True, **p_shape_kw, dom_ridge=8.5, peer_wk=wk_dp, peer_wd_w=0.60, peer_we_w=0.55,
        )
        p_l = (yld_fut_rat**yl_elas) * _symmetric_mature_level(
            rl / ((yld_rat**yl_elas) * np.exp(sh_l[:n])),
            d, H, ar_w=0.0, wins=p_wins, wts=p_wts, util_pen=16.0,
        ) * np.exp(sh_l[n:])

        # ---------------------------------------------------------------------
        # FIX #2: Clean Month-End Repayment Ramp (DOM 22-31) + Shrunk pre_long1
        #         on tftocard_amt and consume_cat123
        # ---------------------------------------------------------------------
        # 3) tftocard_amt (ONLY channel with historical June/March bank-run de-stressing + 1M Shibor spread)
        rc = np.maximum(d["tftocard_amt"].to_numpy(dtype=np.float64), 1.0)
        cc = np.maximum(d["cap_card"].to_numpy(dtype=np.float64), 1.0)
        cs_adj = st_rat**0.78
        lc = np.log(cc) - np.log(cs_adj)
        stc = estimate_historical_card_stress(d, lc, march_scale=1.25)
        r_loc = 35
        sh_c, _ = _fit_channel_shape(
            d, fcal, lc - stc, False, "card_me",
            excl_jun=True, we_hl=17.5, wd_hl=85.0, wd_sh=0.84, we_sp=0.65,
            use_rf_wd=False, use_rf_we=True,
            dom_hl=160.0, dom_old_w=0.25, dom_ridge=6.0, me_ridge=14.0,
            dom_we_damp=1.00, loc_win=r_loc, post_we_drift=0.45, mp_prior_r=0.37,
            beta0_ramp=0.145, beta0_ge27=0.05, pl1_r_prior=-0.02, pl1_r_shrink=10.0,
        )
        dec_a = 0.50 if float(stc[-1]) > 0.10 else 0.0
        des_c = rc / (cs_adj * np.exp(stc + sh_c[:n]))
        r_c = _symmetric_mature_level(
            des_c, d, H, excl_jun=True, util_pen=util_pen,
            decay_w=dec_a, raw_dec=rc / (cs_adj * np.exp(sh_c[:n])),
        ) * np.exp(sh_c[n:])

        # 10% micro-ledger active-transactor count x conditional ticket anchor on tftocard
        uc = np.maximum(d["u_card"].to_numpy(dtype=np.float64), 0.5)
        sh_uc = _fit_simple_count_shape(d, fcal, np.log(uc / users), excl_jun=True)
        sh_tc = sh_c - sh_uc
        uc_fc = users_fut * _symmetric_mature_level(
            (uc / users) / np.exp(0.25 * stc + sh_uc[:n]),
            d, H, ar_w=0.06, excl_jun=True, util_pen=None,
        ) * np.exp(sh_uc[n:])
        tc_fc = _symmetric_mature_level(
            (rc / uc) / ((st_rat**0.45) * np.exp(0.75 * stc + sh_tc[:n])),
            d, H, ar_w=0.05, excl_jun=True, util_pen=util_pen,
            decay_w=dec_a, raw_dec=(rc / uc) / ((st_rat**0.45) * np.exp(sh_tc[:n])),
        ) * np.exp(sh_tc[n:])
        r_c = (r_c**0.90) * ((uc_fc * tc_fc) ** 0.10)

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
            r_c = r_c * np.exp(0.09 * np.clip(sh_sp, -1.0, 1.5) * np.exp(-h_arr / 14.0))

        # 4) tftobal_amt (flat DOM, high weekend ratio, NO June de-stressing)
        rt = np.maximum(d["tftobal_amt"].to_numpy(dtype=np.float64), 1.0)
        ct = np.maximum(d["cap_tobal"].to_numpy(dtype=np.float64), 1.0)
        sh_t, _ = _fit_channel_shape(
            d, fcal, np.log(ct) - 0.25 * np.log(st_rat), False, "tobal",
            is_retail=True, we_hl=26.0, wd_hl=115.0, wd_sh=0.80, we_sp=0.60,
            use_rf_wd=False, use_rf_we=True, dom_ridge=12.0, loc_win=r_loc,
            post_we_drift=0.25, mp_prior_r=0.20,
        )
        r_t = _symmetric_mature_level(
            rt / ((st_rat**0.25) * np.exp(sh_t[:n])), d, H,
            ar_w=0.18, wins=(14, 21, 35, 56), wts=(0.28, 0.34, 0.23, 0.15), util_pen=util_pen,
        ) * np.exp(sh_t[n:])

        # 5) consume_cat123 (per-active-user retail growth + clean month-end ramp DOM 22-31, NO June de-stressing)
        r1 = np.maximum(d["consume_cat123"].to_numpy(dtype=np.float64), 1.0)
        c1 = np.maximum(d["cap_c123"].to_numpy(dtype=np.float64), 1.0)
        sh_1, _ = _fit_channel_shape(
            d, fcal, np.log(c1 / users), False, "c123",
            is_retail=True, we_hl=26.0, wd_hl=115.0, wd_sh=0.85, we_sp=0.65,
            use_rf_wd=False, use_rf_we=True,
            dom_hl=160.0, dom_old_w=0.25, dom_ridge=3.5, me_ridge=12.0,
            dom_we_damp=0.95, loc_win=r_loc, post_we_drift=0.25, mp_prior_r=0.22,
            beta0_ramp=0.16, beta0_ge27=0.06,
        )
        r_1 = users_fut * _symmetric_mature_level(
            (r1 / users) / np.exp(sh_1[:n]), d, H, ar_w=0.15, util_pen=util_pen,
        ) * np.exp(sh_1[n:])

        # 6) category4 (causal 3-witness broad-retail step-change detector, NO June de-stressing)
        r4 = np.maximum(d["category4"].to_numpy(dtype=np.float64), 1.0)
        c4 = np.maximum(d["cap_c4"].to_numpy(dtype=np.float64), 1.0)
        sh_4, _ = _fit_channel_shape(
            d, fcal, np.log(r4), False, "c4",
            is_retail=True, we_hl=36.0, wd_hl=115.0, wd_sh=0.70, we_sp=0.45,
            use_rf_wd=False, use_rf_we=True, dom_ridge=16.0, loc_win=r_loc,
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

        # Mild balance-sheet net-flow coherence on bank-clearing purchase channel
        sh_approx = float(np.median(d["share_amt"].to_numpy(dtype=np.float64)[-7:]))
        obs_b = d["tBalance"].to_numpy(dtype=np.float64)
        slb = float(np.polyfit(np.arange(min(63, n)), obs_b[-min(63, n) :], 1)[0])
        net_bal = 0.55 * (slb * 20.0 * (1.0 - np.exp(-H / 20.0)) / H) + 0.45 * (
            (obs_b[-1] - obs_b[-min(29, n)]) / max(min(28, n - 1), 1)
        )
        r_clean_hist = rc * np.exp(-stc) + rt + r1 + r4
        nf = d["total_purchase_amt"].to_numpy(dtype=np.float64) - r_clean_hist
        net_fl = 0.55 * (0.55 * nf[-14:].mean() + 0.30 * nf[-28:].mean() + 0.15 * nf[-42:].mean())
        r4_base_mean = float((slow_c4 * np.exp(sh_4[n:])).mean())
        gap = (p_b.mean() + p_l.mean() + sh_approx) - (r_c.mean() + r_t.mean() + r_1.mean() + r4_base_mean) - 0.5 * (
            net_bal + net_fl
        )
        p_b = p_b * float(np.clip(1.0 - 0.14 * gap / max(float(p_b.mean()), 1.0), 0.86, 1.12))

        # Closed-loop stock feedback on tftocard over horizon
        cur_b = tbal_cur
        r_c_cl = np.empty(H, dtype=np.float64)
        for hi in range(H):
            sr = float(np.clip(cur_b / max(tbal_cur, 1.0), 0.80, 1.25))
            r_c_cl[hi] = r_c[hi] * (sr**0.22)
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
            "model_id": "r9_b1_7channel_fastdow_cn",
            "cutoff_date": str(cutoff.date()),
            "faq8_cutoff_agg_diff_fen": sim_final["faq8_cutoff_agg_diff_fen"],
            "faq8_cutoff_user_max_diff_fen": sim_final["faq8_cutoff_user_max_diff_fen"],
            "stock_conservation_max_err_fen": sim_final["stock_conservation_max_err_fen"],
            "cat4_break": c4_diag,
            "card_stress_max": float(stc.max()),
            "channel_means_10k": {c: float(np.mean(ch_fc[c]) / 1e6) for c in ALL_CHANNELS},
        }
        return out
