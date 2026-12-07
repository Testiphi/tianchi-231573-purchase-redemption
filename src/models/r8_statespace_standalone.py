"""Round 8 Workstream W31B — Paradigm 2 TRUE Standalone State-Space & SARIMAX/ETS Models.

STRICT ANTI-CLONE GUARANTEE:
  Zero imports from r6_decoupled_periodic, r7_decoupled_periodic_v2, r8_periodic_clean,
  or any other model family module in src/models/. Only canonical data/calendar/metrics
  utilities and native statsmodels state-space / Box-Jenkins / Holt-Winters libraries.

Models exported:
  1. `r8_c1_standalone_ucm_cn`:
     True native `statsmodels.tsa.statespace.structural.UnobservedComponents` Kalman Filter
     (local level + stochastic 7-day seasonal `seasonal=7, stochastic_seasonal=True` +
     stochastic 30.4375-day monthly harmonic `freq_seasonal` on Redeem + decoupled low-DOF
     Legendre/payday DOM + clean Chinese holiday & tiaoxiu exog excluding CNY outliers +
     unbiased symmetric multi-window reconciliation + historical-only quarter-end bank-run
     de-stressing + causal `category4` late-Aug structural break gate).
  2. `r8_c2_standalone_sarimax_ets_cn`:
     True native `statsmodels.tsa.statespace.sarimax.SARIMAX` (Box-Jenkins ARMAxSAR(1)_7
     with causal stationary macro exog `mfd_7daily_yield - Interest_1_M` and `log(yBalance)`)
     + linear-space Multiplicative Holt-Winters `ExponentialSmoothing(seasonal="mul")`
     + Robust `STL` + Damped Trend `ExponentialSmoothing` + Turnover-AUM compounding
     + econometric card-to-retail historical quarter-end de-stressing + causal `category4`
     structural break gate.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.statespace.structural import UnobservedComponents

from src.calendar_cn import build_calendar_df
from src.cv import PREDICTIONS
from src.data import ROOT, TARGETS
from src.metrics import score_pow15

warnings.filterwarnings("ignore")

MATURE_START = pd.Timestamp("2014-03-01")
POST_CNY_START = pd.Timestamp("2014-02-25")
CNY_MAKEUP_PRE = pd.Timestamp("2014-01-26")
CNY_MAKEUP_POST = pd.Timestamp("2014-02-08")
DAY = pd.Timedelta(days=1)

# Deterministic Chinese calendar lookup covering full training & September 2014 horizon.
CAL_FULL = build_calendar_df("2013-07-01", "2014-09-30").set_index("report_date")
CAL_COLS = [
    "report_date", "dow", "dom", "days_in_month", "dom_from_end", "is_weekend",
    "is_statutory_holiday", "holiday_len", "is_makeup_workday",
    "is_pre_holiday_workday_1", "is_pre_holiday_workday_2",
    "is_pre_long_holiday_1", "is_pre_long_holiday_2",
    "is_post_holiday_workday_1", "is_post_holiday_workday_2",
    "is_month_start", "is_month_end", "is_payday_exact", "is_payday_shifted",
    "workday_idx_from_month_end",
]

# Fields for self-contained causal category4 ledger break audit
_GATE_P_FIELDS = ("total_purchase_amt", "purchase_bal_amt", "purchase_bank_amt")
_GATE_R_FIELDS = ("category4", "consume_amt")
_GATE_FIELDS = (*_GATE_P_FIELDS, *_GATE_R_FIELDS)
_GATE_CAPS = {
    "total_purchase_amt": 20_000_000,
    "purchase_bal_amt": 20_000_000,
    "purchase_bank_amt": 20_000_000,
    "category4": 1_000_000,
    "consume_amt": 1_000_000,
}


# ======================================================================================
# 1. SELF-CONTAINED CAUSAL `category4` STRUCTURAL BREAK GATE (STRICTLY <= CUTOFF)
# ======================================================================================

class Category4LedgerGate:
    """Strictly causal structural-break detector reading user_balance_table.csv <= cutoff.

    Uses adjacent non-overlapping baseline z-tests (7d, 14d, 10k-capped 7d >= 3.0) on
    category4 and consume_amt witnesses PLUS a one-sided Page CUSUM (>= 5.0) on daily
    category4 volume, hedged by observed cohort balance capacity at cutoff.
    Activates strictly on 2014-08-31 -> 2014-09 (0 on all 15 historical CV folds),
    with 0.00 fen Purchase effect and clean historical de-surging to prevent double-counting.
    """

    def __init__(self, ledger_path: Path | None = None):
        self.path = ledger_path or (ROOT / "Purchase Redemption Data" / "user_balance_table.csv")
        self._rows: pd.DataFrame | None = None
        self._dates: np.ndarray | None = None
        self._cache: dict[pd.Timestamp, dict[str, Any]] = {}

    def _ensure_loaded(self) -> None:
        if self._rows is not None:
            return
        cols = ["report_date", "user_id", "tBalance", "total_redeem_amt", *_GATE_FIELDS]
        df = pd.read_csv(self.path, usecols=cols, engine="pyarrow")
        df["category4"] = df["category4"].fillna(0)
        df = df.sort_values("report_date", kind="stable", ignore_index=True)
        self._rows = df
        self._dates = df["report_date"].to_numpy()

    def _slice_window(self, cutoff: pd.Timestamp, days: int) -> pd.DataFrame:
        self._ensure_loaded()
        assert self._rows is not None and self._dates is not None
        lo_key = int((cutoff - (days - 1) * DAY).strftime("%Y%m%d"))
        hi_key = int((cutoff + DAY).strftime("%Y%m%d"))
        lo, hi = np.searchsorted(self._dates, [lo_key, hi_key])
        sub = self._rows.iloc[lo:hi]
        end_key = int(cutoff.strftime("%Y%m%d"))
        if sub.empty or int(sub["report_date"].iat[-1]) != end_key:
            raise ValueError(f"Ledger missing required cutoff date {end_key}")
        return sub

    @staticmethod
    def _window_ztest(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        base = values[-98:-14]
        k = len(base) // 7
        if k < 4:
            zeros = np.zeros(values.shape[1], dtype=float)
            return zeros, zeros
        base = base[-7 * k:]
        weeks = base.reshape(k, 7, -1).mean(axis=1)
        mu = base.mean(axis=0)
        se = np.maximum.reduce([
            weeks.std(axis=0, ddof=1),
            base.std(axis=0) / np.sqrt(7.0),
            0.028 * np.abs(mu),
            np.ones_like(mu),
        ])
        z7 = (values[-7:].mean(axis=0) - mu) / (se * np.sqrt(1.0 + 1.0 / k))
        z14 = (values[-14:].mean(axis=0) - mu) / (se * np.sqrt(0.65 + 1.0 / k))
        return z7, z14

    def signal(self, cutoff_date: pd.Timestamp | str) -> dict[str, Any]:
        cutoff = pd.Timestamp(cutoff_date)
        if cutoff in self._cache:
            return self._cache[cutoff]

        hist = self._slice_window(cutoff, 98)
        end_key = int(cutoff.strftime("%Y%m%d"))
        before_key = int((cutoff - 14 * DAY).strftime("%Y%m%d"))

        raw_daily = hist.groupby("report_date", sort=True)[list(_GATE_FIELDS)].sum()
        cap_s = pd.Series(_GATE_CAPS)
        cap_daily = hist[list(_GATE_FIELDS)].clip(upper=cap_s, axis=1).groupby(hist["report_date"]).sum()
        date_keys = pd.date_range(end=cutoff, periods=98).strftime("%Y%m%d").astype(int)
        mat = pd.concat([raw_daily, cap_daily.add_prefix("cap_")], axis=1).reindex(date_keys, fill_value=0.0)
        z7, z14 = self._window_ztest(mat.to_numpy(dtype=float))

        min_z = np.minimum.reduce([z7[:5], z14[:5], z7[5:]])
        confirmed = dict(zip(_GATE_FIELDS, min_z >= 3.0))
        p_confirmed = bool(all(confirmed[f] for f in _GATE_P_FIELDS))
        r_confirmed = bool(all(confirmed[f] for f in _GATE_R_FIELDS))

        # Balance capacity of active >=10k category4 cohort in the trailing 14 days
        late = hist[hist["report_date"] > before_key]
        cohort = late.loc[late["category4"] >= 1_000_000, "user_id"].unique()
        if len(cohort) > 0:
            open_bal = hist.loc[hist["report_date"] == before_key].set_index("user_id")["tBalance"].reindex(cohort)
            close_bal = hist.loc[hist["report_date"] == end_key].set_index("user_id")["tBalance"].reindex(cohort)
            retained = int(close_bal.fillna(0).ge(1_000_000).sum())
            frac_ge_10k = float(retained / len(cohort))
            open_sum = float(open_bal.sum())
            close_sum = float(close_bal.sum())
            rem_ratio = float(close_sum / open_sum) if open_sum > 0 else 0.0
        else:
            frac_ge_10k = 0.0
            rem_ratio = 0.0

        # One-sided Page CUSUM on daily category4 totals
        cat4_daily = raw_daily["category4"].reindex(date_keys, fill_value=0.0).to_numpy(dtype=float)
        cat4_cap200k = (
            hist["category4"].clip(upper=20_000_000).groupby(hist["report_date"]).sum()
            .reindex(date_keys, fill_value=0.0).to_numpy(dtype=float)
        )
        base_c4, rec_c4 = cat4_daily[:-14], cat4_daily[-14:]
        base_mean = float(base_c4.mean())
        base_cap_mean = float(cat4_cap200k[:-14].mean())
        sigma = max(float(base_c4.std(ddof=1)), 1.0)
        z_c4 = (rec_c4 - base_mean) / sigma
        cusum_path = [0.0]
        for obs in z_c4:
            cusum_path.append(max(0.0, cusum_path[-1] + float(obs) - 0.5))
        cusum_final = float(cusum_path[-1])
        cusum_start = int(np.flatnonzero(np.asarray(cusum_path) == 0.0)[-1])

        r_gate = float(cusum_final >= 5.0 and r_confirmed)
        used = rec_c4[cusum_start:]
        step_fen = float(max(0.0, used.mean() - base_mean)) if len(used) > 0 else 0.0
        hedge = float(np.clip(0.75 * frac_ge_10k + 0.25 * np.clip(rem_ratio, 0.0, 1.0), 0.0, 1.0))

        # Historical excess map (only populated when r_gate == 1.0) to prevent double-counting
        surge_excess_raw: dict[pd.Timestamp, float] = {}
        surge_excess_cap: dict[pd.Timestamp, float] = {}
        if r_gate > 0.0:
            rec_dates = pd.date_range(end=cutoff, periods=14)
            rec_cap = cat4_cap200k[-14:]
            for idx in range(cusum_start, 14):
                ex_raw = max(0.0, float(rec_c4[idx] - base_mean))
                ex_cap = max(0.0, float(rec_cap[idx] - base_cap_mean))
                if ex_raw > 0.0:
                    surge_excess_raw[rec_dates[idx]] = ex_raw
                if ex_cap > 0.0:
                    surge_excess_cap[rec_dates[idx]] = ex_cap

        sig = {
            "cutoff_date": str(cutoff.date()),
            "purchase_break_gate": int(p_confirmed),
            "redeem_break_gate": int(r_gate > 0.0),
            "r_confirmed": int(r_confirmed),
            "cusum": cusum_final,
            "cusum_start": cusum_start,
            "cohort_users": int(len(cohort)),
            "frac_ge_10k": frac_ge_10k,
            "remaining_bal_ratio": rem_ratio,
            "hedge": hedge,
            "step_fen": step_fen,
            "p_gate": 0.0,
            "r_gate": r_gate,
            "surge_excess_raw": surge_excess_raw,
            "surge_excess_cap": surge_excess_cap,
        }
        self._cache[cutoff] = sig
        return sig


_DEFAULT_GATE: Category4LedgerGate | None = None


def get_default_gate() -> Category4LedgerGate:
    global _DEFAULT_GATE
    if _DEFAULT_GATE is None:
        _DEFAULT_GATE = Category4LedgerGate()
    return _DEFAULT_GATE


def _desurge_train_for_break(train: pd.DataFrame, sig: dict[str, Any]) -> pd.DataFrame:
    """Strip confirmed late-cutoff category4 surge from historical Redeem before calm baseline fit."""
    if sig["r_gate"] <= 0.0 or not sig["surge_excess_raw"]:
        return train
    out = train.copy()
    dates = pd.DatetimeIndex(out["report_date"])
    ex_raw = np.array([sig["surge_excess_raw"].get(d, 0.0) for d in dates], dtype=float)
    ex_cap = np.array([sig["surge_excess_cap"].get(d, 0.0) for d in dates], dtype=float)
    out["total_redeem_amt"] = np.maximum(out["total_redeem_amt"].to_numpy(float) - ex_raw, 1e6)
    out["redeem_cap_200k"] = np.maximum(out["redeem_cap_200k"].to_numpy(float) - ex_cap, 1e6)
    if "consume_amt" in out.columns:
        out["consume_amt"] = np.maximum(out["consume_amt"].to_numpy(float) - ex_raw, 1e5)
    return out


def _break_step_path(future: pd.DataFrame, sig: dict[str, Any]) -> np.ndarray:
    retention = np.select(
        [future["is_statutory_holiday"].to_numpy(bool), future["is_workday"].to_numpy(bool)],
        [0.73, 1.00],
        default=0.90,
    )
    return sig["r_gate"] * sig["hedge"] * sig["step_fen"] * retention


# ======================================================================================
# 2. SHARED ROBUST LINEAR ALGEBRA, CALENDAR & MACRO UTILITIES
# ======================================================================================

def _robust_scale(x: np.ndarray, floor: float = 0.035) -> float:
    arr = np.asarray(x, dtype=float)
    if arr.size == 0:
        return floor
    med = np.median(arr)
    return max(floor, 1.4826 * float(np.median(np.abs(arr - med))))


def _huber_ridge(X: np.ndarray, y: np.ndarray, w: np.ndarray, P: np.ndarray,
                 n_iter: int = 6, k: float = 1.5) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    w = np.asarray(w, dtype=float)
    rob = np.ones(len(y), dtype=float)
    beta = np.zeros(X.shape[1], dtype=float)
    for _ in range(n_iter):
        xtw = X.T * (w * rob)
        beta = np.linalg.solve(xtw @ X + P, xtw @ y)
        res = y - X @ beta
        s = _robust_scale(res, floor=0.025)
        rob = np.minimum(1.0, k * s / np.maximum(np.abs(res), 1e-8))
    return beta


def _clean_outliers(y: np.ndarray, ref: np.ndarray, mult: float = 2.8) -> np.ndarray:
    res = y - ref
    med = np.median(res)
    s = _robust_scale(res, floor=0.03)
    return ref + med + np.clip(res - med, -mult * s, mult * s)


def _prepare_future_calendar(future_df: pd.DataFrame) -> pd.DataFrame:
    """Reconstruct deterministic future calendar strictly from dates; NEVER use future quarter-end."""
    f_dates = pd.DatetimeIndex(future_df["report_date"])
    future = CAL_FULL.loc[f_dates].reset_index()
    future["is_quarter_end_month"] = False
    return future


def _build_event_design(cal_df: pd.DataFrame, dow_ref: np.ndarray, side: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Hierarchical Chinese statutory holiday & tiaoxiu makeup design (excludes CNY outliers)."""
    dates = pd.DatetimeIndex(cal_df["report_date"])
    hol = cal_df["is_statutory_holiday"].to_numpy(bool)
    wknd = cal_df["is_weekend"].to_numpy(bool)
    hlen = cal_df["holiday_len"].to_numpy(int)
    dow = cal_df["dow"].to_numpy(int)

    mk = cal_df["is_makeup_workday"].to_numpy(bool)
    cny_mk1 = np.asarray(dates == CNY_MAKEUP_PRE, dtype=bool)
    cny_mk2 = np.asarray(dates == CNY_MAKEUP_POST, dtype=bool)
    mk_clean = mk & ~cny_mk1 & ~cny_mk2

    post1 = cal_df["is_post_holiday_workday_1"].to_numpy(bool)
    pre1 = cal_df["is_pre_holiday_workday_1"].to_numpy(bool)
    pre2 = cal_df["is_pre_holiday_workday_2"].to_numpy(bool)
    pre_l1 = cal_df["is_pre_long_holiday_1"].to_numpy(bool)
    pre_l2 = cal_df["is_pre_long_holiday_2"].to_numpy(bool)

    # Physical workday baseline shift strictly on clean makeup weekend workdays
    work_mean = float(np.mean(dow_ref[:5]))
    mk_shift = np.zeros(len(cal_df), dtype=float)
    mk_shift[mk_clean & wknd] = work_mean - dow_ref[dow[mk_clean & wknd]]

    # Yu'EBao T+1 physics: Purchase loses holiday yield on ALL pre_1; Redeem drops mainly on pre_long_1
    pre_short_col = pre1 if side == 0 else (pre1 & ~pre_l1)
    X = np.column_stack([
        hol & ~wknd,
        hol & wknd,
        hol & (hlen >= 7),
        hol & (hlen == 1),
        mk_clean,
        mk_clean & post1,
        mk_clean & (dow == 5),
        mk_clean & pre_l2,
        cny_mk1,
        cny_mk2,
        pre_short_col,
        pre2 & ~mk_clean,
        pre_l1,
        pre_l2 & ~wknd,
        post1 & ~mk_clean,
    ]).astype(float)
    pen = np.array([
        0.8, 1.0, 1.2, 2.5,
        1.8, 1.0, 1.5, 1.2, 0.4, 0.5,
        1.5, 1.8, 1.2, 1.5,
        2.5,
    ])
    return mk_shift, X, np.diag(pen)


def _align_future_makeup_shift(future: pd.DataFrame, ev_eff_fut: np.ndarray,
                               ev_resid_fut: np.ndarray, dow_final: np.ndarray) -> np.ndarray:
    dates = pd.DatetimeIndex(future["report_date"])
    mk_clean = (
        future["is_makeup_workday"].to_numpy(bool)
        & ~np.asarray(dates == CNY_MAKEUP_PRE, dtype=bool)
        & ~np.asarray(dates == CNY_MAKEUP_POST, dtype=bool)
    )
    wknd = future["is_weekend"].to_numpy(bool)
    dow = future["dow"].to_numpy(int)
    out = ev_eff_fut.copy()
    mask = mk_clean & wknd
    if mask.any():
        work_mean = float(np.mean(dow_final[:5]))
        out[mask] = (work_mean - dow_final[dow[mask]]) + ev_resid_fut[mask]
    return out


def _build_dom_basis(cal_df: pd.DataFrame, side: int, kind: str) -> tuple[np.ndarray, np.ndarray]:
    """Low-DOF decoupled DOM basis: orthogonal Legendre polynomials OR 3-harmonic Fourier + paydays."""
    dom = cal_df["dom"].to_numpy(int)
    dim = np.maximum(cal_df["days_in_month"].to_numpy(float), 28.0)
    dfe = cal_df["dom_from_end"].to_numpy(int)
    pay_cols = [
        (dom == 1).astype(float),
        (dom == 10).astype(float),
        (dom == 15).astype(float),
        (dom == 16).astype(float),
        cal_df["is_payday_exact"].to_numpy(float),
        cal_df["is_payday_shifted"].to_numpy(float),
        (dfe == 0).astype(float),
        (cal_df["workday_idx_from_month_end"].to_numpy() == 0).astype(float),
    ]
    pay_pens = [2.5, 3.2, 3.8, 3.8, 4.2, 5.2, 3.2, 3.8]

    if kind == "legendre":
        u = 2.0 * (dom - 1.0) / np.maximum(dim - 1.0, 1.0) - 1.0
        P1 = u
        P2 = 0.5 * (3.0 * u**2 - 1.0)
        P3 = 0.5 * (5.0 * u**3 - 3.0 * u)
        P4 = 0.125 * (35.0 * u**4 - 30.0 * u**2 + 3.0)
        X = np.column_stack([P1, P2, P3, P4, *pay_cols])
        sc = 1.0 if side == 0 else 2.0
        P = np.diag(sc * np.array([2.2, 2.8, 3.8, 5.0, *pay_pens]))
        return X, P
    elif kind == "fourier3":
        ang = 2.0 * np.pi * (dom - 1.0) / dim
        X = np.column_stack([
            np.sin(ang), np.cos(ang),
            np.sin(2.0 * ang), np.cos(2.0 * ang),
            np.sin(3.0 * ang), np.cos(3.0 * ang),
            *pay_cols,
        ])
        sc = 1.0 if side == 0 else 2.0
        P = np.diag(sc * np.array([2.2, 2.2, 3.2, 3.2, 4.8, 4.8, *pay_pens]))
        return X, P
    raise ValueError(f"Unknown DOM basis kind: {kind}")


def _estimate_calendar_effects(train: pd.DataFrame, future: pd.DataFrame, y_series: np.ndarray,
                               side: int, *, dom_kind: str, dom_halflife: float = 195.0,
                               event_halflife: float = 200.0):
    n = len(train)
    full_cal = pd.concat([train[CAL_COLS], future[CAL_COLS]], ignore_index=True)

    hol_tr = train["is_statutory_holiday"].to_numpy(bool)
    mk_tr = train["is_makeup_workday"].to_numpy(bool)
    pre1_tr = train["is_pre_holiday_workday_1"].to_numpy(bool)
    post1_tr = train["is_post_holiday_workday_1"].to_numpy(bool)
    ord_tr = ~hol_tr & ~mk_tr & ~pre1_tr & ~post1_tr
    dow_tr = train["dow"].to_numpy(int)
    age = np.arange(n - 1, -1, -1, dtype=float)
    dates_tr = pd.DatetimeIndex(train["report_date"])
    n_mat = int((dates_tr >= POST_CNY_START).sum())

    def roll_med(vals: np.ndarray) -> np.ndarray:
        return (
            pd.Series(vals).where(ord_tr)
            .rolling(29, center=True, min_periods=3).median()
            .interpolate(limit_direction="both").to_numpy()
        )

    def weighted_dow(resid: np.ndarray, halflife: float, pre_w: float) -> np.ndarray:
        w = np.exp2(-age / halflife) * np.where(dates_tr >= POST_CNY_START, 1.0, pre_w)
        out = np.zeros(7, dtype=float)
        for d in range(7):
            m = ord_tr & (dow_tr == d)
            if m.any():
                vals = resid[m]
                order = np.argsort(vals)
                wm = w[m][order]
                out[d] = float(np.interp(0.5 * wm.sum(), np.cumsum(wm) - 0.5 * wm, vals[order]))
        return out - out.mean()

    lvl0 = roll_med(y_series)
    dow_hist = weighted_dow(y_series - lvl0, 140.0, 1.0)
    pre_w = 0.30 if n_mat < 45 else 0.15
    dow_init = weighted_dow(y_series - lvl0, 50.0, pre_w)
    lvl = roll_med(y_series - dow_hist[dow_tr])

    mk_shift, X_ev, P_ev = _build_event_design(full_cal, dow_hist, side)
    detrended = y_series - lvl - dow_hist[dow_tr] - mk_shift[:n]
    w_ev = np.exp2(-age / event_halflife) * np.where(dates_tr >= "2013-09-01", 1.0, 0.35)
    beta_ev = _huber_ridge(X_ev[:n], detrended, w_ev, P_ev)
    ev_resid = X_ev @ beta_ev
    ev_eff = mk_shift + ev_resid

    X_dom, P_dom = _build_dom_basis(full_cal, side, kind=dom_kind)
    resid_dom = y_series - lvl - dow_init[dow_tr] - ev_eff[:n]
    early_w = 0.25 if side == 0 else 0.15
    w_dom = np.exp2(-age / dom_halflife) * np.where(dates_tr >= MATURE_START, 1.0, early_w)
    if side == 1:
        qend_h2 = train["is_quarter_end_month"].to_numpy(bool) & (train["dom"].to_numpy() >= 16)
        w_dom = w_dom * np.where(qend_h2, 0.20, 1.0)
    dom_mean = np.average(X_dom[:n][ord_tr], axis=0, weights=w_dom[ord_tr])
    X_dom_c = X_dom - dom_mean
    beta_dom = _huber_ridge(X_dom_c[:n][ord_tr], resid_dom[ord_tr], w_dom[ord_tr], P_dom)
    is_hol_all = full_cal["is_statutory_holiday"].to_numpy(bool)
    dom_eff = (X_dom_c @ beta_dom) * np.where(is_hol_all, 0.55, 1.0)

    lvl_clean = roll_med(y_series - dow_init[dow_tr] - ev_eff[:n] - dom_eff[:n])
    dow_init = weighted_dow(y_series - lvl_clean - ev_eff[:n] - dom_eff[:n], 50.0, pre_w)
    return ev_eff, ev_resid, dom_eff, dow_init, lvl_clean, ord_tr


def _yield_repricing_adjustment(train: pd.DataFrame) -> tuple[np.ndarray, float]:
    rate = np.maximum(train["mfd_7daily_yield"].to_numpy(float), 0.5)
    n = len(rate)
    if n < 35:
        return np.zeros(n, dtype=float), 0.0
    move = abs(float(np.log(np.median(rate[-7:]) / np.median(rate[-35:-28]))))
    strength = float(np.clip((move - 0.015) / 0.040, 0.0, 1.0)) * 0.95
    return strength * np.log(rate / rate[-1]), strength


def _damped_purchase_trend(res_mat: np.ndarray, age_mat: np.ndarray,
                           valid_mat: np.ndarray, yield_strength: float) -> float:
    if yield_strength < 0.05:
        return 0.0
    week_pts = []
    for k in range(6):
        m = valid_mat & ((age_mat // 7) == k)
        if m.sum() >= 3:
            week_pts.append((float(age_mat[m].mean()), float(np.median(res_mat[m]))))
    if len(week_pts) < 3:
        return 0.0
    ages, meds = np.array(week_pts).T
    i, j = np.triu_indices(len(week_pts), 1)
    slopes = (meds[i] - meds[j]) / (ages[j] - ages[i])
    slope = float(np.median(slopes))
    mad = float(np.median(np.abs(slopes - slope)))
    evidence = abs(slope) / (abs(slope) + mad + 0.0008)
    return float(np.clip(slope, -0.010, 0.010) * evidence * yield_strength)


def _estimate_whale_restore(train: pd.DataFrame, future: pd.DataFrame,
                            log_raw: np.ndarray, log_cap: np.ndarray, side: int,
                            use_mat: np.ndarray, ord_tr: np.ndarray, qend_h2_tr: np.ndarray,
                            whale_blend: float) -> np.ndarray:
    """Unbiased Huber-clipped whale restoration pooled by workday vs weekend."""
    n = len(train)
    h = len(future)
    age = np.arange(n - 1, -1, -1, dtype=float)
    delta = np.maximum(0.0, log_raw - log_cap)
    valid = use_mat & ord_tr & (age < 84.0) & (~qend_h2_tr if side == 1 else True)
    if valid.sum() < 14:
        valid = use_mat & ~train["is_statutory_holiday"].to_numpy(bool)
    w = np.exp2(-age / 75.0)

    def est(v: np.ndarray, wt: np.ndarray) -> float:
        if len(v) == 0:
            return 0.0
        if whale_blend <= 0.0:
            return float(np.median(v))
        return float((1.0 - whale_blend) * np.median(v) + whale_blend * np.average(np.minimum(v, 0.10), weights=wt))

    base = est(delta[valid], w[valid])
    work_tr = train["is_workday"].to_numpy(bool)
    work_fu = future["is_workday"].to_numpy(bool)
    work_all = np.r_[work_tr, work_fu]
    restore = np.full(n + h, base, dtype=float)
    for is_w in (False, True):
        m = valid & (work_tr == is_w)
        if m.sum() >= 5:
            e = est(delta[m], w[m])
            restore[work_all == is_w] = base + (m.sum() / (m.sum() + 8.0)) * (e - base)
    return restore


def _net_flow_reconcile(train: pd.DataFrame, out: np.ndarray, stress: np.ndarray,
                        use_mat_sum: int, strength: float) -> np.ndarray:
    """Clean historical AUM/net-flow conservation constraint on Redeem (never touches Purchase)."""
    n = len(train)
    if n < 56 or strength <= 0.0:
        return out
    net = train["total_purchase_amt"].to_numpy(float) - train["total_redeem_amt"].to_numpy(float) * np.exp(-stress)
    wk_net = net[-56:].reshape(8, 7).mean(axis=1)
    recent_net = float(np.average(wk_net[-3:], weights=(1.0, 2.0, 4.0)))
    bal = train["tBalance"].to_numpy(float)
    stress_amt = train["total_redeem_amt"].to_numpy(float) * (1.0 - np.exp(-stress))
    stock_net = float(((bal[-1] - bal[-29]) + stress_amt[-28:].sum()) / 28.0)
    net_prior = 0.35 * stock_net + 0.65 * recent_net
    implied_r = float(out[:, 0].mean()) - net_prior
    if implied_r > 0.0:
        noise = float(np.median(np.abs(np.diff(wk_net)))) / np.sqrt(2.0)
        unit = 0.12 * float(out[:, 1].mean())
        gain = strength * (unit**2) / (unit**2 + noise**2 + (0.5 * (stock_net - recent_net))**2)
        gain *= min(1.0, use_mat_sum / 42.0)
        ratio = float(np.clip(implied_r / float(out[:, 1].mean()), 0.80, 1.15))
        out = out.copy()
        out[:, 1] *= ratio**gain
    return out


# ======================================================================================
# 3. MODEL 2A: `r8_c1_standalone_ucm_cn` — TRUE NATIVE statsmodels UCM KALMAN FILTER
# ======================================================================================

def _estimate_ucm_qend_stress(train: pd.DataFrame, y_r_cap: np.ndarray, y_p_cap: np.ndarray,
                              *, max_h2: float = 0.33) -> np.ndarray:
    """Strictly historical-only workday quarter-end bank-run de-stressing on Redeem.
    NEVER touches future_df; preserves real Jun->Jul weekend redemption dynamics!
    """
    n = len(train)
    stress = np.zeros(n, dtype=float)
    dates = pd.DatetimeIndex(train["report_date"])
    qend = train["is_quarter_end_month"].to_numpy(bool)
    dom = train["dom"].to_numpy(int)
    dow = train["dow"].to_numpy(int)
    hol = train["is_statutory_holiday"].to_numpy(bool)
    mk = train["is_makeup_workday"].to_numpy(bool)
    wknd = train["is_weekend"].to_numpy(bool) & ~mk
    ord_mask = ~hol & ~mk
    ybal = np.log(np.maximum(train["yBalance"].to_numpy(float), 1.0))
    ym = dates.year * 100 + dates.month

    rp = y_r_cap - y_p_cap
    ry = y_r_cap - 0.80 * ybal

    nonq_rp, nonq_ry = [], []
    for m in np.unique(ym[~qend]):
        ix = (ym == m) & ord_mask
        h1, h2 = ix & (dom <= 15), ix & (dom >= 16)
        if h1.sum() >= 5 and h2.sum() >= 5:
            nonq_rp.append(float(np.median(rp[h2]) - np.median(rp[h1])))
            nonq_ry.append(float(np.median(ry[h2]) - np.median(ry[h1])))
    base_rp = float(np.median(nonq_rp)) if nonq_rp else 0.08
    base_ry = float(np.median(nonq_ry)) if nonq_ry else 0.0

    h2_ex, h2_n = {}, {}
    for m in np.unique(ym[qend]):
        ix_m = (ym == m)
        d_min, d_max = dates[ix_m].min(), dates[ix_m].max()
        h1 = ix_m & (dom <= 15) & ord_mask
        h2 = ix_m & (dom >= 16) & ord_mask
        if h2.sum() < 3:
            continue
        ests = []
        if h1.sum() >= 5:
            ref_rp = np.array([
                np.median(rp[h1 & (dow == d)]) if np.any(h1 & (dow == d)) else np.median(rp[h1])
                for d in range(7)
            ])
            ests.append(np.clip(float(np.median(rp[h2] - ref_rp[dow[h2]])) - base_rp, 0.0, 0.45))
            ref_ry = np.array([
                np.median(ry[h1 & (dow == d)]) if np.any(h1 & (dow == d)) else np.median(ry[h1])
                for d in range(7)
            ])
            ests.append(np.clip(float(np.median(ry[h2] - ref_ry[dow[h2]])) - base_ry, 0.0, 0.45))
        peers = ord_mask & ~qend & (dates >= d_min - 45 * DAY) & (dates <= d_max + 45 * DAY)
        if peers.sum() >= 10:
            ref_p = np.array([
                np.median(ry[peers & (dow == d)]) if np.any(peers & (dow == d)) else np.median(ry[peers])
                for d in range(7)
            ])
            ests.append(np.clip(float(np.median(ry[h2] - ref_p[dow[h2]])), 0.0, 0.45))
        if ests:
            h2_ex[m] = float(np.clip(0.60 * np.mean(ests) + 0.40 * np.max(ests), 0.0, max_h2))
            h2_n[m] = int(h2.sum())

    if not h2_ex:
        return stress
    pooled = float(np.median(list(h2_ex.values())))
    for m, ex in h2_ex.items():
        ix_m = (ym == m)
        cnt = h2_n[m]
        val = (cnt * ex + 4.0 * pooled) / (cnt + 4.0)
        ramp = np.where(dom >= 16, 1.0, np.where(dom >= 13, 0.25, 0.0))
        stress[ix_m & ~hol] = val * ramp[ix_m & ~hol]

        d_max = dates[ix_m].max()
        peers_after = ord_mask & ~qend & (dates > d_max) & (dates <= d_max + 45 * DAY)
        h1 = ix_m & (dom <= 15) & ord_mask
        if h1.sum() >= 5 and peers_after.sum() >= 10:
            ref_a = np.array([
                np.median(ry[peers_after & (dow == d)]) if np.any(peers_after & (dow == d)) else np.median(ry[peers_after])
                for d in range(7)
            ])
            e_h1 = float(np.clip(np.median(ry[h1] - ref_a[dow[h1]]), 0.0, 0.22))
            stress[ix_m & (dom <= 15) & ~hol] = np.maximum(
                stress[ix_m & (dom <= 15) & ~hol], 0.58 * e_h1
            )
    stress[wknd] = 0.0
    return stress


def _symmetric_level_anchor(res_arr: np.ndarray, valid_lvl: np.ndarray,
                            age_mat: np.ndarray, *, prior_scale: float) -> float:
    """Strictly symmetric q=0.50 multi-window log-median anchor + gentle pow15 utility."""
    prior = float(np.median(res_arr[valid_lvl]))
    ests, samples, masses = [], [], []
    for win, wt in ((14, 0.18), (31, 0.42), (63, 0.26), (91, 0.14)):
        blk = res_arr[valid_lvl & (age_mat < win)]
        if len(blk) >= 3:
            est = (len(blk) * float(np.median(blk)) + 7.0 * prior) / (len(blk) + 7.0)
            samples.extend(blk.tolist())
            masses.extend([wt / len(blk)] * len(blk))
        else:
            est = prior
        ests.append(est)
    anchor = float(np.average(ests, weights=(0.18, 0.42, 0.26, 0.14)))
    if prior_scale <= 0.0 or len(samples) < 6:
        return anchor
    samples_arr = np.asarray(samples, dtype=float)
    masses_arr = np.asarray(masses, dtype=float)
    masses_arr /= masses_arr.sum()
    grid = anchor + np.linspace(-0.14, 0.14, 57)
    diffs = grid[:, None] - samples_arr[None, :]
    util = sum(
        w * (score_pow15(np.abs(np.exp(diffs - off) - 1.0)) @ masses_arr)
        for w, off in ((0.25, -0.04), (0.50, 0.0), (0.25, 0.04))
    )
    prior_w = prior_scale * 14.0 / min(84.0, float(valid_lvl.sum()))
    obj = util - prior_w * ((grid - anchor) / 0.15) ** 2
    return float(grid[int(np.argmax(obj))])


def _fit_native_ucm(y_mat: np.ndarray, ref_mat: np.ndarray, exog_mat: np.ndarray,
                    exog_fut: np.ndarray, dow_mat: np.ndarray, dow_fut: np.ndarray,
                    dow_init: np.ndarray, ord_mat: np.ndarray, *,
                    s_grid: tuple[float, ...], l_grid: tuple[float, ...] = (0.003, 0.012, 0.040),
                    init_s_sd: float = 0.16, local_mask_s: float = 3.0,
                    mon_harmonics: int = 0, mon_var: float = 0.0006,
                    mon_init_sd: float = 0.065) -> dict[str, Any]:
    """Native statsmodels UnobservedComponents Kalman filter (local level + stochastic 7d seasonal
    + optional stochastic 30.4375d monthly harmonic cycle + exogenous calendar regressors).
    """
    base_res = y_mat - exog_mat - dow_init[dow_mat]
    origin = float(np.median(base_res))
    y_c = (y_mat - origin).copy()
    noise = _robust_scale(np.diff(base_res), floor=0.03) ** 2 / 2.0

    # Local-residual Kalman missing-observation masking (never uses global constant origin!)
    loc_err = y_mat - ref_mat
    s_loc = _robust_scale(loc_err[ord_mat] if ord_mat.sum() >= 10 else loc_err, floor=0.035)
    extreme = np.abs(loc_err) > local_mask_s * s_loc
    if extreme.sum() <= int(0.10 * len(y_c)):
        y_c[extreme] = np.nan

    use_mon = (mon_harmonics > 0) and (len(y_c) >= 65)
    freq_s = [{"period": 30.4375, "harmonics": mon_harmonics}] if use_mon else None
    model = UnobservedComponents(
        y_c,
        level="local level",
        seasonal=7,
        stochastic_seasonal=True,
        freq_seasonal=freq_s,
        stochastic_freq_seasonal=([True] if use_mon else None),
        exog=exog_mat[:, None],
    )
    if use_mon:
        m_dim = 2 * mon_harmonics
        init_state = np.r_[0.0, dow_init[(dow_mat[0] - np.arange(6)) % 7], np.zeros(m_dim)]
        init_cov = np.diag([0.35**2] + [init_s_sd**2] * 6 + [mon_init_sd**2] * m_dim)
    else:
        init_state = np.r_[0.0, dow_init[(dow_mat[0] - np.arange(6)) % 7]]
        init_cov = np.diag([0.35**2] + [init_s_sd**2] * 6)
    model.initialize_known(init_state, init_cov)
    model.loglikelihood_burn = 0

    best_sc, best_params = -np.inf, None
    for r in (0.65, 1.0, 1.35):
        for l in l_grid:
            for s in s_grid:
                params = (
                    [noise * r, noise * l, noise * s, noise * mon_var, 1.0]
                    if use_mon else [noise * r, noise * l, noise * s, 1.0]
                )
                try:
                    ll = float(model.loglike(params))
                except Exception:
                    continue
                if np.isfinite(ll) and ll > best_sc:
                    best_sc, best_params = ll, params

    if best_params is None:
        best_params = (
            [noise, l_grid[1] * noise, s_grid[0] * noise, noise * mon_var, 1.0]
            if use_mon else [noise, l_grid[1] * noise, s_grid[0] * noise, 1.0]
        )

    fitted = model.filter(best_params, cov_type="none")
    h = len(exog_fut)
    fc_zero = np.asarray(fitted.forecast(h, exog=np.zeros((h, 1))), dtype=float)

    if use_mon:
        st_end = fitted.filtered_state[:, -1]
        s_vec = list(st_end[1:7])
        seas_seq = []
        for _ in range(7):
            nxt = -sum(s_vec)
            seas_seq.append(nxt)
            s_vec = [nxt] + s_vec[:-1]
        seas_arr = np.asarray(seas_seq, dtype=float)
        seas_arr -= seas_arr.mean()
        by_dow = np.empty(7, dtype=float)
        by_dow[(dow_fut[0] + np.arange(7)) % 7] = seas_arr
        state_level = float(st_end[0] + origin)
        extra_fut = np.clip(fc_zero - st_end[0] - by_dow[dow_fut], -0.12, 0.12)
        hist_seas = fitted.predicted_state[1, :len(y_mat)].copy()
        for k in range(mon_harmonics):
            hist_seas = hist_seas + fitted.predicted_state[7 + 2 * k, :len(y_mat)]
    else:
        tail7 = fc_zero[-7:]
        state_level = float(tail7.mean() + origin)
        by_dow = np.empty(7, dtype=float)
        by_dow[dow_fut[-7:]] = tail7 - tail7.mean()
        extra_fut = np.zeros(h, dtype=float)
        hist_seas = fitted.predicted_state[1, :len(y_mat)].copy()

    pred_var = float(fitted.filtered_state_cov[0, 0, -1] + best_params[1] * (h + 1) * (2 * h + 1) / (6 * h))
    eff_days = float(best_params[0] / max(pred_var, 1e-8))
    return {
        "state_level": state_level,
        "by_dow": by_dow,
        "extra_fut": extra_fut,
        "hist_seas": hist_seas,
        "eff_days": eff_days,
        "params": [float(v) for v in best_params],
        "use_mon": use_mon,
    }


def r8_c1_standalone_ucm_cn(
    train_df: pd.DataFrame,
    future_df: pd.DataFrame,
    cutoff_date: pd.Timestamp | str,
    *,
    break_enabled: bool = True,
    gate: Category4LedgerGate | None = None,
) -> pd.DataFrame:
    """True standalone native statsmodels UnobservedComponents Kalman filter model."""
    cutoff = pd.Timestamp(cutoff_date)
    train_raw = train_df[train_df["report_date"] <= cutoff].sort_values("report_date").reset_index(drop=True)
    future = _prepare_future_calendar(future_df)

    ledger_gate = gate or get_default_gate()
    sig = ledger_gate.signal(cutoff)
    train = _desurge_train_for_break(train_raw, sig)

    n = len(train)
    dates_tr = pd.DatetimeIndex(train["report_date"])
    use_mat = np.asarray(dates_tr >= POST_CNY_START, dtype=bool)
    dow_tr = train["dow"].to_numpy(int)
    dow_fu = future["dow"].to_numpy(int)
    age = np.arange(n - 1, -1, -1, dtype=float)

    log_raw = np.log(train[list(TARGETS)].to_numpy(float))
    log_cap = np.log(train[["purchase_cap_200k", "redeem_cap_200k"]].to_numpy(float))
    stress = _estimate_ucm_qend_stress(train, log_cap[:, 1], log_cap[:, 0], max_h2=0.33)
    yield_adj, yield_str = _yield_repricing_adjustment(train)
    qend_h2_tr = train["is_quarter_end_month"].to_numpy(bool) & (train["dom"].to_numpy() >= 16)

    ybal = np.maximum(train["yBalance"].to_numpy(float), 1.0)
    tbal_end = float(max(train["tBalance"].iloc[-1], 1.0))
    lbal_tr = np.log(ybal / tbal_end)

    paths: list[np.ndarray] = []
    fit_meta: list[dict[str, Any]] = []
    for side in (0, 1):
        y_cap = log_cap[:, side] - (stress if side == 1 else 0.0)
        ev_eff, ev_resid, dom_eff, dow_init, lvl_ref, ord_tr = _estimate_calendar_effects(
            train, future, y_cap, side, dom_kind="legendre"
        )
        exog_all = ev_eff + dom_eff
        exog_tr, exog_fu = exog_all[:n], exog_all[n:]

        macro_adj = yield_adj if side == 0 else (0.35 * lbal_tr)
        y_mat_adj = y_cap[use_mat] - macro_adj[use_mat]
        ref_mat = (lvl_ref[use_mat] - macro_adj[use_mat]) + exog_tr[use_mat] + dow_init[dow_tr[use_mat]]
        y_mat_clean = _clean_outliers(y_mat_adj, ref_mat, mult=2.8)

        ucm = _fit_native_ucm(
            y_mat_clean, ref_mat, exog_tr[use_mat], exog_fu, dow_tr[use_mat], dow_fu,
            dow_init, ord_tr[use_mat],
            s_grid=((0.002, 0.010, 0.030) if side == 0 else (0.0005, 0.003, 0.015)),
            init_s_sd=0.16,
            mon_harmonics=(0 if side == 0 else 1),
            mon_var=0.0006,
            mon_init_sd=0.065,
        )
        wb = 0.25 if side == 0 else 0.16
        whale = _estimate_whale_restore(
            train, future, log_raw[:, side], log_cap[:, side], side,
            use_mat, ord_tr, qend_h2_tr, whale_blend=wb,
        )

        kalman_seas_hist = ucm["hist_seas"]
        cap_res = (y_cap[use_mat] - macro_adj[use_mat]) - exog_tr[use_mat] - kalman_seas_hist
        raw_res = (
            log_raw[use_mat, side] - (stress[use_mat] if side == 1 else 0.0) - macro_adj[use_mat]
            - exog_tr[use_mat] - kalman_seas_hist - whale[:n][use_mat]
        )

        ord_mat = ord_tr[use_mat]
        valid_lvl = ord_mat & (~qend_h2_tr[use_mat] if side == 1 else True)
        if valid_lvl.sum() < 10:
            valid_lvl = ord_mat
        age_mat = age[use_mat]

        tr_slope = 0.0
        if side == 0:
            tr_slope = _damped_purchase_trend(cap_res, age_mat, valid_lvl, yield_str)
            if abs(tr_slope) > 0.0:
                dur = 35.0 * (-np.expm1(-(np.minimum(age_mat, 42.0) + 10.0) / 35.0))
                cap_res = cap_res + tr_slope * dur
                raw_res = raw_res + tr_slope * dur

        ps = 3.5 if side == 0 else 1.6
        robust_lvl = (
            0.35 * _symmetric_level_anchor(cap_res, valid_lvl, age_mat, prior_scale=ps)
            + 0.65 * _symmetric_level_anchor(raw_res, valid_lvl, age_mat, prior_scale=ps)
        )
        kalman_lvl = ucm["state_level"] + tr_slope * 10.0
        if side == 1:
            w_k = 0.85 * min(1.0, int(use_mat.sum()) / 42.0)
        else:
            w_k = float(np.clip(0.45 * ucm["eff_days"] / (ucm["eff_days"] + 12.0), 0.15, 0.70))
            w_k *= min(1.0, int(use_mat.sum()) / 42.0)
        final_lvl = w_k * kalman_lvl + (1.0 - w_k) * robust_lvl

        ev_fu = _align_future_makeup_shift(future, ev_eff[n:], ev_resid[n:], ucm["by_dow"])
        pred_log = final_lvl + ucm["by_dow"][dow_fu] + ucm["extra_fut"] + ev_fu + dom_eff[n:] + whale[n:]
        paths.append(np.exp(pred_log))
        fit_meta.append({
            "kalman_weight": float(w_k),
            "kalman_level": float(kalman_lvl),
            "final_level": float(final_lvl),
            "eff_days": float(ucm["eff_days"]),
            "use_monthly_harmonic": bool(ucm["use_mon"]),
            "params": ucm["params"],
        })

    out = _net_flow_reconcile(train, np.column_stack(paths), stress, int(use_mat.sum()), strength=0.55)
    if break_enabled and sig["r_gate"] > 0.0:
        out = out.copy()
        out[:, 1] += _break_step_path(future, sig)

    res = pd.DataFrame(out, columns=PREDICTIONS)
    res.insert(0, "report_date", future["report_date"].to_numpy())
    res.attrs = {
        "model_id": "r8_c1_standalone_ucm_cn",
        "cutoff_date": str(cutoff.date()),
        "purchase_break_gate": sig["purchase_break_gate"],
        "redeem_break_gate": sig["redeem_break_gate"],
        "cusum": sig["cusum"],
        "hedge": sig["hedge"],
        "step_fen": sig["step_fen"],
        "break_enabled": bool(break_enabled),
        "fits": fit_meta,
    }
    return res


# ======================================================================================
# 4. MODEL 2B: `r8_c2_standalone_sarimax_ets_cn` — TRUE NATIVE SARIMAX + HW-ETS + STL
# ======================================================================================

def _estimate_card_qend_stress(train: pd.DataFrame, y_r_cap: np.ndarray,
                               *, max_h2: float = 0.36) -> np.ndarray:
    """Econometric historical-only bank-run de-stressing via card-to-retail ratio
    log(tftocard_amt / (consume_amt + tftobal_amt)) and card/yBalance turnover.
    Structurally independent of r8_c1's aggregate R/P estimator; NEVER touches future_df.
    """
    n = len(train)
    stress = np.zeros(n, dtype=float)
    dates = pd.DatetimeIndex(train["report_date"])
    qend = train["is_quarter_end_month"].to_numpy(bool)
    dom = train["dom"].to_numpy(int)
    dow = train["dow"].to_numpy(int)
    hol = train["is_statutory_holiday"].to_numpy(bool)
    mk = train["is_makeup_workday"].to_numpy(bool)
    wknd = train["is_weekend"].to_numpy(bool) & ~mk
    ord_mask = ~hol & ~mk
    ym = dates.year * 100 + dates.month

    card = np.maximum(train["tftocard_amt"].to_numpy(float), 1.0)
    retail = np.maximum((train["consume_amt"] + train["tftobal_amt"]).to_numpy(float), 1.0)
    share = card / (card + retail)
    log_cr = np.log(card / retail)
    ybal = np.log(np.maximum(train["yBalance"].to_numpy(float), 1.0))
    cy = np.log(card) - 0.85 * ybal
    ry = y_r_cap - 0.80 * ybal

    nonq_cr, nonq_cy = [], []
    for m in np.unique(ym[~qend]):
        ix = (ym == m) & ord_mask & ~wknd
        h1, h2 = ix & (dom <= 15), ix & (dom >= 16)
        if h1.sum() >= 4 and h2.sum() >= 4:
            nonq_cr.append(float(np.median(log_cr[h2]) - np.median(log_cr[h1])))
            nonq_cy.append(float(np.median(cy[h2]) - np.median(cy[h1])))
    base_cr = float(np.median(nonq_cr)) if nonq_cr else 0.05
    base_cy = float(np.median(nonq_cy)) if nonq_cy else 0.02

    h2_ex, h2_n = {}, {}
    for m in np.unique(ym[qend]):
        ix_m = (ym == m)
        d_min, d_max = dates[ix_m].min(), dates[ix_m].max()
        h1 = ix_m & (dom <= 15) & ord_mask & ~wknd
        h2 = ix_m & (dom >= 16) & ord_mask & ~wknd
        if h2.sum() < 3:
            continue
        ests = []
        if h1.sum() >= 4:
            sh = float(np.median(share[h1]))
            d_cr = float(np.clip(np.median(log_cr[h2]) - np.median(log_cr[h1]) - base_cr, 0.0, 0.75))
            d_cy = float(np.clip(np.median(cy[h2]) - np.median(cy[h1]) - base_cy, 0.0, 0.75))
            ests.append(float(np.log(1.0 + sh * (np.exp(d_cr) - 1.0))))
            ests.append(float(np.log(1.0 + sh * (np.exp(d_cy) - 1.0))))
        peers = ord_mask & ~wknd & ~qend & (dates >= d_min - 45 * DAY) & (dates <= d_max + 45 * DAY)
        if peers.sum() >= 8:
            sh = float(np.median(share[peers]))
            d_cy2 = float(np.clip(np.median(cy[h2]) - np.median(cy[peers]), 0.0, 0.75))
            ests.append(float(np.log(1.0 + sh * (np.exp(d_cy2) - 1.0))))
            ref_r = np.array([
                np.median(ry[peers & (dow == d)]) if np.any(peers & (dow == d)) else np.median(ry[peers])
                for d in range(7)
            ])
            ests.append(float(np.clip(np.median(ry[h2] - ref_r[dow[h2]]), 0.0, 0.45)))
        if ests:
            h2_ex[m] = float(np.clip(0.55 * np.mean(ests) + 0.45 * np.max(ests), 0.0, max_h2))
            h2_n[m] = int(h2.sum())

    if not h2_ex:
        return stress
    pooled = float(np.median(list(h2_ex.values())))
    for m, ex in h2_ex.items():
        ix_m = (ym == m)
        cnt = h2_n[m]
        val = (cnt * ex + 4.0 * pooled) / (cnt + 4.0)
        ramp = np.where(dom >= 16, 1.0, np.where(dom >= 13, 0.25, 0.0))
        stress[ix_m & ~hol] = val * ramp[ix_m & ~hol]

        d_max = dates[ix_m].max()
        peers_after = ord_mask & ~qend & (dates > d_max) & (dates <= d_max + 45 * DAY)
        h1 = ix_m & (dom <= 15) & ord_mask
        if h1.sum() >= 5 and peers_after.sum() >= 10:
            ref_a = np.array([
                np.median(ry[peers_after & (dow == d)]) if np.any(peers_after & (dow == d)) else np.median(ry[peers_after])
                for d in range(7)
            ])
            e_h1 = float(np.clip(np.median(ry[h1] - ref_a[dow[h1]]), 0.0, 0.22))
            stress[ix_m & (dom <= 15) & ~hol] = np.maximum(
                stress[ix_m & (dom <= 15) & ~hol], 0.58 * e_h1
            )
    stress[wknd] = 0.0
    return stress


def _fit_native_sarimax(y_decal: np.ndarray, dow_tr: np.ndarray, dow_fu: np.ndarray,
                        dow_init: np.ndarray, macro_tr: np.ndarray | None,
                        macro_fu: np.ndarray | None, h: int, *,
                        win: int = 84, a_ewm: float = 0.50) -> tuple[np.ndarray, np.ndarray, str]:
    """Native statsmodels SARIMAX(p,0,q)x(1,0,0,7) with causal stationary macro regressors."""
    n = len(y_decal)
    w = min(n, win)
    yw = y_decal[-w:]
    dw = dow_tr[-w:]

    rm28 = pd.Series(yw).rolling(28, min_periods=7).mean().to_numpy()
    ewm_l = 0.45 * rm28 + 0.55 * pd.Series(yw).ewm(halflife=16, adjust=True).mean().to_numpy()
    lag_l = np.r_[ewm_l[0], ewm_l[:-1]]
    y_stat = yw - lag_l

    D_tr = np.eye(7, dtype=float)[dw]
    D_tr = D_tr[:, :6] - D_tr[:, [6]]
    D_fu = np.eye(7, dtype=float)[dow_fu]
    D_fu = D_fu[:, :6] - D_fu[:, [6]]

    use_macro = (w >= 56) and (macro_tr is not None) and (macro_fu is not None)
    ex_tr = np.column_stack([D_tr, macro_tr[-w:]]) if use_macro else D_tr
    ex_fu = np.column_stack([D_fu, macro_fu]) if use_macro else D_fu

    cands = (
        [((1, 0, 1), (1, 0, 0, 7)), ((2, 0, 0), (1, 0, 0, 7)), ((1, 0, 0), (1, 0, 0, 7))]
        if w >= 35 else [((1, 0, 0), (0, 0, 0, 7))]
    )
    best_aicc, best_fc, best_dow, best_spec = np.inf, None, None, "fallback"
    for order, sorder in cands:
        try:
            mod = SARIMAX(
                y_stat, exog=ex_tr, order=order, seasonal_order=sorder,
                trend="n", enforce_stationarity=True, enforce_invertibility=True,
                concentrate_scale=True,
            )
            res = mod.fit(disp=False, maxiter=80, method="lbfgs")
            if not np.isfinite(res.llf):
                continue
            if use_macro and np.any(np.abs(res.params[6:6 + macro_tr.shape[1]]) > 0.25):
                continue
            fc = np.asarray(res.forecast(steps=h, exog=ex_fu), dtype=float)
            if (not np.isfinite(fc).all()) or np.max(np.abs(fc)) > 0.70:
                continue
            k = len(res.params) + 1
            aicc = -2.0 * res.llf + 2.0 * k + 2.0 * k * (k + 1) / max(w - k - 1, 1)
            if aicc < best_aicc:
                best_aicc, best_fc = aicc, fc
                b6 = np.asarray(res.params[:6], dtype=float)
                best_dow = np.r_[b6, -b6.sum()]
                best_spec = f"SARIMAX{order}x{sorder}"
        except Exception:
            continue

    if best_fc is None or best_dow is None:
        best_dow = dow_init.copy()
        best_fc = best_dow[dow_fu].copy()

    if w < 42:
        lam = w / (w + 18.0)
        adj_dow = lam * best_dow + (1.0 - lam) * dow_init
        adj_dow -= adj_dow.mean()
        best_fc = best_fc + (adj_dow - best_dow)[dow_fu]
        best_dow = adj_dow

    deseas = yw - best_dow[dw]
    a28 = float(np.median(deseas[-min(w, 28):]))
    a56 = float(np.median(deseas[-min(w, 56):]))
    lvl_anchor = a_ewm * float(ewm_l[-1]) + (1.0 - a_ewm) * (0.60 * a28 + 0.40 * a56)
    tail_mean = float(np.mean(best_fc[-7:]))
    return lvl_anchor + (best_fc - tail_mean), best_dow, best_spec


def _fit_native_hw_mul(y_decal: np.ndarray, dow_fu: np.ndarray, dow_init: np.ndarray, h: int,
                       *, al_bounds: tuple[float, float], ga_bounds: tuple[float, float]) -> tuple[np.ndarray, np.ndarray]:
    """Native statsmodels Multiplicative Holt-Winters Seasonal ETS in linear flow space."""
    n = len(y_decal)
    sc = float(np.median(y_decal))
    y_lin = np.exp(y_decal - sc)
    try:
        hwm = ExponentialSmoothing(
            y_lin, trend=None, seasonal="mul", seasonal_periods=7,
            initialization_method="estimated" if n >= 28 else "heuristic",
        )
        fitm = hwm.fit(optimized=True, use_brute=False)
        al = float(np.clip(fitm.params.get("smoothing_level", 0.05), al_bounds[0], al_bounds[1]))
        ga = float(np.clip(fitm.params.get("smoothing_seasonal", 0.16), ga_bounds[0], ga_bounds[1]))
        fc = np.log(np.maximum(
            np.asarray(hwm.fit(smoothing_level=al, smoothing_seasonal=ga, optimized=False).forecast(h), dtype=float),
            1e-6,
        )) + sc
    except Exception:
        hwm = ExponentialSmoothing(y_lin, trend=None, seasonal="mul", seasonal_periods=7, initialization_method="heuristic")
        fc = np.log(np.maximum(
            np.asarray(hwm.fit(smoothing_level=al_bounds[0], smoothing_seasonal=ga_bounds[0], optimized=False).forecast(h), dtype=float),
            1e-6,
        )) + sc

    tail7 = fc[-7:]
    by_dow = np.empty(7, dtype=float)
    by_dow[dow_fu[-7:]] = tail7 - tail7.mean()
    if n < 42:
        lam = n / (n + 18.0)
        adj_dow = lam * by_dow + (1.0 - lam) * dow_init
        adj_dow -= adj_dow.mean()
        fc = fc + (adj_dow - by_dow)[dow_fu]
        by_dow = adj_dow
    return fc, by_dow


def _fit_native_stl_ets(y_decal: np.ndarray, dow_tr: np.ndarray, dow_fu: np.ndarray,
                        dow_init: np.ndarray, h: int) -> tuple[np.ndarray, np.ndarray]:
    """Native statsmodels Robust STL + Damped Trend ExponentialSmoothing."""
    n = len(y_decal)
    seas_win = 11 if n >= 42 else 7
    stl = STL(y_decal, period=7, seasonal=seas_win, robust=True).fit()
    trend = np.asarray(stl.trend, dtype=float)
    seas = np.asarray(stl.seasonal, dtype=float)

    t_ets = ExponentialSmoothing(
        trend, trend="add", damped_trend=True, initialization_method="known",
        initial_level=float(trend[0]), initial_trend=0.0,
    ).fit(smoothing_level=0.10, smoothing_trend=0.012, damping_trend=0.70, optimized=False)
    t_med = float(np.median(trend[-min(n, 28):]))
    fc_tr = 0.40 * np.asarray(t_ets.forecast(h), dtype=float) + 0.60 * t_med

    rec = np.arange(n) >= max(0, n - 49)
    s_dow = np.array([
        float(np.median(seas[rec & (dow_tr == d)])) if np.any(rec & (dow_tr == d)) else 0.0
        for d in range(7)
    ])
    s_dow -= s_dow.mean()
    if n < 42:
        lam = n / (n + 18.0)
        s_dow = lam * s_dow + (1.0 - lam) * dow_init
        s_dow -= s_dow.mean()
    return fc_tr + s_dow[dow_fu], s_dow


def _fit_harmonic_cycle_resid(y_res_mat: np.ndarray, dates_mat: pd.DatetimeIndex,
                              dates_fut: pd.DatetimeIndex, *, shrink: float = 0.80) -> np.ndarray:
    """Damped 30.4375-day harmonic phase cycle estimated via Huber-EWLS on de-seasonalized residuals."""
    n = len(y_res_mat)
    if n < 60:
        return np.zeros(len(dates_fut), dtype=float)
    t0 = MATURE_START
    tm = (dates_mat - t0).days.to_numpy(float)
    tf = (dates_fut - t0).days.to_numpy(float)
    w_freq = 2.0 * np.pi / 30.4375
    Xm = np.column_stack([np.sin(w_freq * tm), np.cos(w_freq * tm)])
    Xf = np.column_stack([np.sin(w_freq * tf), np.cos(w_freq * tf)])
    age = np.arange(n - 1, -1, -1, dtype=float)
    w = np.exp2(-age / 75.0)
    beta = _huber_ridge(Xm, y_res_mat, w, np.diag([4.0, 4.0]))
    return np.clip(shrink * (Xf @ beta), -0.10, 0.10)


def r8_c2_standalone_sarimax_ets_cn(
    train_df: pd.DataFrame,
    future_df: pd.DataFrame,
    cutoff_date: pd.Timestamp | str,
    *,
    break_enabled: bool = True,
    gate: Category4LedgerGate | None = None,
) -> pd.DataFrame:
    """True standalone native statsmodels SARIMAX + Multiplicative Holt-Winters ETS + Damped STL-ETS
    + Turnover-AUM compounding model (zero symmetric_bayes_level, zero periodic-model imports).
    """
    cutoff = pd.Timestamp(cutoff_date)
    train_raw = train_df[train_df["report_date"] <= cutoff].sort_values("report_date").reset_index(drop=True)
    future = _prepare_future_calendar(future_df)

    ledger_gate = gate or get_default_gate()
    sig = ledger_gate.signal(cutoff)
    train = _desurge_train_for_break(train_raw, sig)

    n = len(train)
    h = len(future)
    dates_tr = pd.DatetimeIndex(train["report_date"])
    f_dates = pd.DatetimeIndex(future["report_date"])
    use_mat = np.asarray(dates_tr >= POST_CNY_START, dtype=bool)
    dow_tr = train["dow"].to_numpy(int)
    dow_fu = future["dow"].to_numpy(int)
    age = np.arange(n - 1, -1, -1, dtype=float)
    qend_h2_tr = train["is_quarter_end_month"].to_numpy(bool) & (train["dom"].to_numpy() >= 16)

    log_raw = np.log(train[list(TARGETS)].to_numpy(float))
    log_cap = np.log(train[["purchase_cap_200k", "redeem_cap_200k"]].to_numpy(float))
    stress = _estimate_card_qend_stress(train, log_cap[:, 1], max_h2=0.36)
    yield_adj, yield_str = _yield_repricing_adjustment(train)

    # Causal stationary macro features for SARIMAX exog (yield-SHIBOR spread & log balance)
    spread = (train["mfd_7daily_yield"] - train["Interest_1_M"]).to_numpy(float)
    spread_s = pd.Series(spread).ewm(span=7, adjust=False).mean().to_numpy()
    sp_base = float(np.median(spread_s[-min(n, 63):]))
    sp_tr = np.clip(spread_s - sp_base, -2.0, 2.0)
    sp_fu = sp_tr[-1] * (0.85 ** np.arange(1, h + 1, dtype=float))

    ybal = np.maximum(train["yBalance"].to_numpy(float), 1.0)
    tbal_end = float(max(train["tBalance"].iloc[-1], 1.0))
    lbal_tr = np.clip(np.log(ybal / tbal_end), -0.4, 0.4)
    lbal_fu = np.zeros(h, dtype=float)

    weights_by_side = ((0.45, 0.40, 0.15), (0.30, 0.60, 0.10))
    specs_used: list[str] = []

    def _run_stream(y_log: np.ndarray, side: int, st_v: np.ndarray,
                    y_adj: np.ndarray, bal_elas: float) -> tuple[np.ndarray, np.ndarray, str]:
        y_des = y_log - st_v
        dom_kind = "legendre" if side == 0 else "fourier3"
        dom_hl = 195.0 if side == 0 else 185.0
        ev_eff, ev_resid, dom_eff, dow_init, lvl_ref, ord_tr = _estimate_calendar_effects(
            train, future, y_des, side, dom_kind=dom_kind, dom_halflife=dom_hl
        )
        exog_all = ev_eff + dom_eff
        exog_tr = exog_all[:n]
        macro_adj = y_adj if side == 0 else (bal_elas * lbal_tr)
        y_mat_adj = y_des[use_mat] - macro_adj[use_mat]
        ref_mat = (lvl_ref[use_mat] - macro_adj[use_mat]) + exog_tr[use_mat] + dow_init[dow_tr[use_mat]]
        cm = 2.2 if side == 0 else 3.4
        y_mat_clean = _clean_outliers(y_mat_adj, ref_mat, mult=cm)
        y_decal = y_mat_clean - exog_tr[use_mat]

        if side == 0:
            tr_slope = _damped_purchase_trend(
                y_decal - dow_init[dow_tr[use_mat]], age[use_mat], ord_tr[use_mat], yield_str
            )
            if abs(tr_slope) > 0.0:
                dur = 35.0 * (-np.expm1(-(np.minimum(age[use_mat], 42.0) + 10.0) / 35.0))
                y_decal = y_decal + tr_slope * dur

        m_tr = sp_tr[use_mat][:, None] if side == 0 else np.column_stack([sp_tr[use_mat], lbal_tr[use_mat]])
        m_fu = sp_fu[:, None] if side == 0 else np.column_stack([sp_fu, lbal_fu])

        ws, wh, wl = weights_by_side[side]
        fs, ds, spec = _fit_native_sarimax(y_decal, dow_tr[use_mat], dow_fu, dow_init, m_tr, m_fu, h)
        ab = (0.03, 0.08) if side == 0 else (0.025, 0.055)
        gb = (0.08, 0.22) if side == 0 else (0.16, 0.36)
        fh, dh = _fit_native_hw_mul(y_decal, dow_fu, dow_init, h, al_bounds=ab, ga_bounds=gb)
        fl, dl = _fit_native_stl_ets(y_decal, dow_tr[use_mat], dow_fu, dow_init, h)

        fc_core = ws * fs + wh * fh + wl * fl
        dow_final = ws * ds + wh * dh + wl * dl
        dow_final -= dow_final.mean()

        harm_fu = np.zeros(h, dtype=float)
        if side == 1:
            res_h = y_decal - dow_final[dow_tr[use_mat]]
            res_h = res_h - float(np.median(res_h))
            harm_fu = _fit_harmonic_cycle_resid(res_h, dates_tr[use_mat], f_dates, shrink=0.80)

        ev_fu = _align_future_makeup_shift(future, ev_eff[n:], ev_resid[n:], dow_final)
        return fc_core + harm_fu + ev_fu + dom_eff[n:], ord_tr, spec

    # 1. Direct SARIMAX + Multiplicative Holt-Winters ETS + Damped STL-ETS
    agg_paths: list[np.ndarray] = []
    whales_fut: list[np.ndarray] = []
    for side in (0, 1):
        st_v = stress if side == 1 else np.zeros(n, dtype=float)
        fc_log, ord_tr, spec = _run_stream(log_cap[:, side], side, st_v, yield_adj, 0.40)
        specs_used.append(spec)
        wb = 0.23 if side == 0 else 0.04
        whale = _estimate_whale_restore(
            train, future, log_raw[:, side], log_cap[:, side], side,
            use_mat, ord_tr, qend_h2_tr, whale_blend=wb,
        )
        whales_fut.append(whale[n:])
        agg_paths.append(np.exp(fc_log + whale[n:]))
    out = np.column_stack(agg_paths)

    # 2. Turnover-rate (flow / yBalance) SARIMAX + HW-ETS recursively compounded through AUM (20% on Redeem)
    log_ybal = np.log(ybal)
    z0 = np.zeros(n, dtype=float)
    lr0, _, _ = _run_stream(log_cap[:, 0] - log_ybal, 0, z0, yield_adj, 0.0)
    lr1, _, _ = _run_stream(log_cap[:, 1] - log_ybal, 1, stress, z0, 0.0)
    rates = np.exp(np.column_stack([lr0, lr1]))
    aum_init = float(train["tBalance"].iloc[-1])
    aum = aum_init
    tflows = np.empty((h, 2), dtype=float)
    for t in range(h):
        p_t, r_t = rates[t, 0] * aum, rates[t, 1] * aum
        tflows[t, 0], tflows[t, 1] = p_t, r_t
        aum = max(0.5 * aum_init, aum + p_t - r_t)
    turn_r = tflows[:, 1] * np.exp(whales_fut[1])
    out[:, 1] = np.exp(0.80 * np.log(out[:, 1]) + 0.20 * np.log(turn_r))

    out = _net_flow_reconcile(train, out, stress, int(use_mat.sum()), strength=0.45)
    if break_enabled and sig["r_gate"] > 0.0:
        out = out.copy()
        out[:, 1] += _break_step_path(future, sig)

    res = pd.DataFrame(out, columns=PREDICTIONS)
    res.insert(0, "report_date", future["report_date"].to_numpy())
    res.attrs = {
        "model_id": "r8_c2_standalone_sarimax_ets_cn",
        "cutoff_date": str(cutoff.date()),
        "purchase_break_gate": sig["purchase_break_gate"],
        "redeem_break_gate": sig["redeem_break_gate"],
        "cusum": sig["cusum"],
        "hedge": sig["hedge"],
        "step_fen": sig["step_fen"],
        "break_enabled": bool(break_enabled),
        "sarimax_specs": specs_used,
    }
    return res
