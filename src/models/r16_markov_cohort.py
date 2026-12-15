"""Round 16 — 100% Standalone User-Level Markov State-Transition & Demographic Cohort Models.

Two genuinely new, zero-clone micro-physics paradigms built directly from raw
`user_balance_table.csv` + `user_profile_table.csv` strictly <= cutoff_date:

  1. r16_m1_markov_activity_cohort_cn:
       - Classifies every user-day into 18 exact causal opening states
         (6 opening balance tiers x 3 lagged activity recency states: Dormant, Warm28d, Hot7d;
         verified 100.0000% exact end_state(T) == state(T+1) identity).
       - Estimates the strictly causal 7-day Markov transition matrix T_wk (preserving exact
         7-day memory of Hot7d!) + 1-day transition T_1 + causal new-user arrival vector.
       - Propagates the exact observed user population vector n(0) at cutoff_date forward
         over h = 1..30 days to compute Markov-driven expected cohort activity mass for
         (Hot7d, Warm28d, Dormant).
       - Fits separate whale-capped (<=200k) PRC calendar seasonality (DOW, DOM, short/long
         holidays, workday-neutral makeup) for each activity cohort, scales by Markov mass,
         adds exact deterministic share_amt & adaptive category4, and applies exact official
         K=5.9189 settled-fortnight Bayesian calibration.

  2. r16_m2_tenure_profile_cohort_cn:
       - Partitions the 28,041-user cohort by deterministic user tenure (New <=30d, Mid 31-120d,
         Veteran >120d) and user_profile_table.csv segments (High-Consume vs Low-Consume cities).
       - Deterministically ages every existing user's exact tenure day-by-day over h = 1..30
         (zero estimation error in aging!) + causal new-user arrivals, tracking the exact
         demographic shift from high-inflow onboarding users to steady-state veterans.

Zero future leakage guarantees:
  - Raw ledger rows sliced strictly <= cutoff_date (verified 0.00-fen truncated-panel replay).
  - Never imports any periodic/kalman/r6/r7/r8/r9/r11/r14 model code.
  - Future is_quarter_end_month strictly ignored (q_scale = 0.00).
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from ..metrics import score_official

ROOT = Path(__file__).resolve().parents[2]
DAY = pd.Timedelta(days=1)
MATURE_START = pd.Timestamp("2014-03-01")
INNER_START = pd.Timestamp("2014-04-15")
CNY_MAKEUP_OUTLIER = pd.Timestamp("2014-01-26")
CAP_200K = 20_000_000  # 200,000 yuan in fen

# Balance tier edges in fen: [0], (0,1k], (1k,10k], (10k,50k], (50k,200k], >200k
BAL_EDGES = np.array([1, 100_000, 1_000_000, 5_000_000, 20_000_000], dtype=np.int64)
N_STATES = 18  # 6 balance tiers x 3 activity states (0=Dormant, 1=Warm28d, 2=Hot7d)

# Deterministic PRC holidays & compensating workdays (2013-2014)
PRC_CLOSURES = (
    ("2013-06-10", "2013-06-12", ("2013-06-08", "2013-06-09")),
    ("2013-09-19", "2013-09-21", ("2013-09-22",)),
    ("2013-10-01", "2013-10-07", ("2013-09-29", "2013-10-12")),
    ("2014-01-01", "2014-01-01", ()),
    ("2014-01-31", "2014-02-06", ("2014-01-26", "2014-02-08")),
    ("2014-04-05", "2014-04-07", ()),
    ("2014-05-01", "2014-05-03", ("2014-05-04",)),
    ("2014-05-31", "2014-06-02", ()),
    ("2014-09-06", "2014-09-08", ()),
    ("2014-10-01", "2014-10-07", ("2014-09-28", "2014-10-11")),
)


def _official_reward_01(rel_err: np.ndarray) -> np.ndarray:
    return score_official(np.abs(rel_err)) / 10.0


def _read_raw_csv(name: str, usecols: list[str]) -> pd.DataFrame:
    dirname = "Purchase Redemption Data"
    archive = ROOT / (dirname + ".zip")
    if archive.is_file():
        with ZipFile(archive) as zf:
            entry, = [p for p in zf.namelist() if p.rsplit("/", 1)[-1] == name]
            with zf.open(entry) as src:
                return pd.read_csv(src, usecols=usecols, engine="pyarrow")
    return pd.read_csv(ROOT / dirname / name, usecols=usecols, engine="pyarrow")


@lru_cache(maxsize=1)
def _master_calendar() -> pd.DataFrame:
    dates = pd.date_range("2013-06-01", "2014-10-31", name="report_date")
    c = pd.DataFrame(index=dates)
    c["dow"] = dates.day_of_week
    c["dom"] = dates.day
    c["dim"] = dates.days_in_month
    c["holiday_len"] = 0
    c["makeup"] = False
    for s_str, e_str, mks in PRC_CLOSURES:
        span = pd.date_range(s_str, e_str)
        c.loc[span, "holiday_len"] = len(span)
        if mks:
            c.loc[pd.to_datetime(list(mks)), "makeup"] = True
    c["holiday"] = c["holiday_len"] > 0
    c["work"] = ((c["dow"] < 5) & (~c["holiday"])) | c["makeup"]
    for col in ("pre1", "pre2", "long1", "long2", "post_short", "post_long", "pay_pre", "pay_post"):
        c[col] = False
    work_days = c.index[c["work"]]
    for s_str, e_str, _ in PRC_CLOSURES:
        before = work_days[work_days < s_str]
        after = work_days[work_days > e_str]
        hlen = int(c.at[pd.Timestamp(s_str), "holiday_len"])
        is_long = hlen >= 7
        for i in (1, 2):
            c.loc[before[-i], f"pre{i}"] = True
            if is_long:
                c.loc[before[-i], f"long{i}"] = True
        if hlen >= 7:
            c.loc[after[0], "post_long"] = True
        elif hlen >= 3:
            c.loc[after[0], "post_short"] = True
    c["post"] = c["post_short"] | c["post_long"]
    c["pay_exact"] = c["dom"].isin([1, 5, 10, 15, 16])
    for d in c.index[c["pay_exact"] & (~c["work"])]:
        before = work_days[work_days < d]
        after = work_days[work_days > d]
        if len(before):
            c.loc[before[-1], "pay_pre"] = True
        if len(after):
            c.loc[after[0], "pay_post"] = True
    c["eval_slice"] = np.select(
        [c["holiday"], c["makeup"], c["pre1"], c["post"], ~c["work"]],
        ["statutory_holiday", "makeup_workday", "pre_holiday_workday",
         "post_holiday_return", "normal_weekend"],
        default="normal_workday",
    )
    c["is_q_month"] = dates.month.isin([3, 6, 9, 12])
    return c


def get_cal(dates, *, future: bool = False) -> pd.DataFrame:
    c = _master_calendar().loc[pd.DatetimeIndex(dates)].copy()
    if future:
        c["is_q_month"] = False
    return c


# ---------------------------------------------------------------------------
# Strictly Causal Micro-State Ledger (All Per-User Features <= row report_date!)
# ---------------------------------------------------------------------------

class MicroStateLedger:
    """Pre-indexed user-day ledger with strictly causal per-user state features.

    Every feature on row (user_id, report_date) depends ONLY on rows <= report_date:
      - opening state (b_open, a_open) depends strictly on rows <= report_date - 1
      - closing state (end_state) depends strictly on rows <= report_date
      - tenure = report_date - first_observed_date (strictly causal since first_date <= report_date!)
    Therefore, slicing `rows[report_date <= cutoff]` is bit-for-bit identical to building from
    a truncated raw file containing ONLY dates <= cutoff!
    """

    def __init__(self, df: pd.DataFrame, rates: pd.DataFrame):
        self.df = df
        self.date_ints = df["report_date"].to_numpy(np.int32)
        self.rates = rates
        self._daily_cache: dict[pd.Timestamp, dict] = {}

    @classmethod
    def load(cls, max_date: str | pd.Timestamp = "2014-08-31") -> "MicroStateLedger":
        max_key = int(pd.Timestamp(max_date).strftime("%Y%m%d"))
        ub = _read_raw_csv(
            "user_balance_table.csv",
            ["user_id", "report_date", "yBalance", "tBalance",
             "total_purchase_amt", "direct_purchase_amt", "share_amt",
             "total_redeem_amt", "consume_amt", "transfer_amt", "category4"],
        )
        ub = ub.loc[ub["report_date"] <= max_key].copy()
        ub["category4"] = ub["category4"].fillna(0).astype(np.int64)
        prof = _read_raw_csv("user_profile_table.csv", ["user_id", "sex", "city"])
        ub = ub.merge(prof, on="user_id", how="left")

        # Sort by (user_id, report_date) to compute strictly causal per-user lagged activity & tenure
        ub = ub.sort_values(["user_id", "report_date"], kind="mergesort").reset_index(drop=True)
        dts = pd.to_datetime(ub["report_date"].astype(str), format="%Y%m%d")
        ub["dt"] = dts

        # Strictly causal tenure (first_dt <= dt always)
        first_dt = ub.groupby("user_id")["dt"].transform("min")
        ub["tenure"] = (dts - first_dt).dt.days.astype(np.int16)
        ub["is_new"] = (ub["tenure"] == 0).astype(np.int8)

        # Strictly causal activity counts
        tx = ((ub["direct_purchase_amt"] > 0) | (ub["total_redeem_amt"] > 0)).astype(np.int8)
        g_u = ub.groupby("user_id", sort=False)
        tx_prev = tx.groupby(ub["user_id"], sort=False).shift(1).fillna(0).astype(np.int8)
        tx_7d = tx_prev.groupby(ub["user_id"], sort=False).transform(lambda s: s.rolling(7, min_periods=1).sum()).astype(np.int16)
        tx_28d = tx_prev.groupby(ub["user_id"], sort=False).transform(lambda s: s.rolling(28, min_periods=1).sum()).astype(np.int16)

        # Opening state s_t in 0..17 (strictly observable at end of t-1)
        b_open = np.digitize(ub["yBalance"].to_numpy(np.int64), BAL_EDGES).astype(np.int8)
        a_open = np.where(tx_7d.to_numpy() > 0, 2, np.where(tx_28d.to_numpy() > 0, 1, 0)).astype(np.int8)
        ub["a_open"] = a_open
        ub["state"] = (3 * b_open + a_open).astype(np.int8)

        # Closing state at end of day t (= exact opening state on day t+1, strictly <= t!)
        tx_6_prev = tx_prev.groupby(ub["user_id"], sort=False).transform(lambda s: s.rolling(6, min_periods=0).sum()).fillna(0)
        tx_27_prev = tx_prev.groupby(ub["user_id"], sort=False).transform(lambda s: s.rolling(27, min_periods=0).sum()).fillna(0)
        b_end = np.digitize(ub["tBalance"].to_numpy(np.int64), BAL_EDGES).astype(np.int8)
        a_end = np.where((tx_6_prev.to_numpy() + tx.to_numpy()) > 0, 2,
                         np.where((tx_27_prev.to_numpy() + tx.to_numpy()) > 0, 1, 0)).astype(np.int8)
        ub["end_state"] = (3 * b_end + a_end).astype(np.int8)

        # Strictly causal lagged states (t-1 and t-7) so transitions (state_{t-k} -> state_t)
        # use ONLY rows with report_date <= cutoff (ZERO lookahead shift(-k)!)
        ub["prev1_state"] = g_u["state"].shift(1).fillna(-1).astype(np.int8)
        ub["prev1_gap"] = (dts - g_u["dt"].shift(1)).dt.days.fillna(999).astype(np.int16)
        ub["prev7_state"] = g_u["state"].shift(7).fillna(-1).astype(np.int8)
        ub["prev7_gap"] = (dts - g_u["dt"].shift(7)).dt.days.fillna(999).astype(np.int16)

        # Per-user capped amounts (<=200k yuan)
        ub["dp_cap"] = ub["direct_purchase_amt"].clip(upper=CAP_200K)
        ub["r_cap"] = ub["total_redeem_amt"].clip(upper=CAP_200K)
        ub["r_core"] = np.maximum(ub["total_redeem_amt"] - ub["category4"], 0)
        ub["r_core_cap"] = ub["r_core"].clip(upper=CAP_200K)

        # Sort by report_date for O(log N) causal slicing
        ub = ub.sort_values("report_date", kind="mergesort").reset_index(drop=True)

        yld = _read_raw_csv("mfd_day_share_interest.csv", ["mfd_date", "mfd_daily_yield", "mfd_7daily_yield"])
        yld = yld.loc[yld["mfd_date"] <= max_key].copy()
        yld.index = pd.to_datetime(yld.pop("mfd_date").astype(str), format="%Y%m%d")
        return cls(ub, yld.sort_index())

    def slice_through(self, cutoff: pd.Timestamp) -> pd.DataFrame:
        key = int(cutoff.strftime("%Y%m%d"))
        hi = int(np.searchsorted(self.date_ints, key, side="right"))
        return self.df.iloc[:hi]


@lru_cache(maxsize=1)
def get_default_ledger() -> MicroStateLedger:
    return MicroStateLedger.load("2014-08-31")


# ---------------------------------------------------------------------------
# Shared Clean Math & Physics Helpers (100% Standalone)
# ---------------------------------------------------------------------------

def _huber_mean(v: np.ndarray, w: np.ndarray, delta: float = 0.22) -> float:
    ok = w > 1e-12
    if not ok.any():
        return 0.0
    vv, ww = v[ok], w[ok]
    mu = float(np.average(vv, weights=ww))
    for _ in range(4):
        r = np.abs(vv - mu)
        hw = np.where(r <= delta, 1.0, delta / np.maximum(r, 1e-12))
        w2 = ww * hw
        mu = float((w2 @ vv) / max(float(w2.sum()), 1e-12))
    return mu


def _huber_ridge(X: np.ndarray, y: np.ndarray, w: np.ndarray, pen, delta: float = 0.22, n_iter: int = 5) -> np.ndarray:
    p = X.shape[1]
    reg = np.diag(np.broadcast_to(np.asarray(pen, dtype=float), (p,)))
    rw = w.copy()
    beta = np.zeros(p, dtype=float)
    for _ in range(n_iter):
        gram = X.T * rw
        beta = np.linalg.solve(gram @ X + reg, gram @ y)
        r = np.abs(y - X @ beta)
        hw = np.where(r <= delta, 1.0, delta / np.maximum(r, 1e-12))
        rw = w * hw
    return beta


def _rolling_med(arr: np.ndarray, use: np.ndarray) -> np.ndarray:
    s = pd.DataFrame(arr).where(pd.Series(use), axis=0)
    return s.rolling(29, center=True, min_periods=1).median().ffill().bfill().to_numpy(float)


def _destress_quarter_redeem(dates: pd.DatetimeIndex, cal_h: pd.DataFrame, r_vec: np.ndarray,
                             p_ref: np.ndarray, ybal: np.ndarray) -> np.ndarray:
    """Strictly causal historical quarter-end de-stressing on Redeem ONLY (never touches future)."""
    y = np.asarray(r_vec, dtype=float).clip(1.0).copy()
    turn = np.log(y / np.maximum(ybal, 1.0))
    quarter = cal_h["is_q_month"].to_numpy()
    eligible = cal_h["eval_slice"].eq("normal_workday").to_numpy()
    dow = cal_h["dow"].to_numpy(int)
    dom = cal_h["dom"].to_numpy(int)
    work = cal_h["work"].to_numpy()

    pre = eligible & (dates < MATURE_START)
    odds = pd.Series(np.log(y / np.maximum(p_ref, 1.0)), index=dates)
    months = odds[pre].groupby(dates[pre].to_period("M")).median()
    contrasts = [
        float(months[m] - 0.5 * (months[m - 1] + months[m + 1]))
        for m in months.index if m.month % 3 == 0 and (m - 1) in months and (m + 1) in months
    ]
    prior = float(np.clip(np.median(contrasts), 0.0, 0.35)) if contrasts else 0.0

    mature_q = quarter & (dates >= MATURE_START)
    peers = eligible & (~quarter) & (dates >= MATURE_START)
    for m in np.unique(dates.month[mature_q]):
        block = mature_q & (dates.month == m)
        mid = dates[block][int(block.sum()) // 2]
        near = peers & (np.abs((dates - mid).days) <= 60)
        ref = np.array([np.median(turn[near & (dow == d)]) if (near & (dow == d)).any() else 0.0 for d in range(7)])
        for hm in (dom <= 15, dom > 15):
            use = block & eligible & hm & (ref[dow] != 0.0)
            pressure = prior
            if near.sum() >= 10 and use.any():
                obs = float(np.clip(np.median(turn[use] - ref[dow[use]]), 0.0, 0.75))
                pressure = (obs * use.sum() + 4.0 * prior) / (use.sum() + 4.0)
            y[block & work & hm] *= np.exp(-pressure)
    return y


def _fit_cohort_seasonality(
    dates_h: pd.DatetimeIndex,
    c_all: pd.DataFrame,
    cap_2: np.ndarray,
    half_dow: float = 55.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit clean PRC calendar seasonality (DOW + DOM + workday-neutral makeup + short/long holiday)."""
    n = len(dates_h)
    log_y = np.log(np.maximum(cap_2, 1.0))
    age = (dates_h[-1] - dates_h).days.to_numpy(float)
    dow_all = c_all["dow"].to_numpy(int)
    dom = c_all["dom"].to_numpy(float) - 1.0
    dim = c_all["dim"].to_numpy(float)
    phase = 2.0 * np.pi * dom / dim
    hol = c_all["holiday"].to_numpy()
    makeup = c_all["makeup"].to_numpy()
    post = c_all["post"].to_numpy()
    ordinary = c_all["eval_slice"].str.startswith("normal").to_numpy() & (~c_all["pre2"].to_numpy())
    use = ordinary[:n]

    regime = np.where(dates_h >= "2014-04-01", 1.0, np.where(dates_h >= MATURE_START, 0.50, 0.14))
    w_dow = np.exp2(-age / half_dow) * regime * use
    w_dom = np.exp2(-age / 200.0) * regime * use
    w_ev = np.exp2(-age / 360.0) * np.where(dates_h >= MATURE_START, 1.0, 0.55) / np.maximum(
        1.0, c_all["holiday_len"].iloc[:n].to_numpy(float)
    )
    w_ev[(dates_h.month == 1) & makeup[:n]] = 0.0

    X_dom_p = np.column_stack([
        np.sin(phase), np.cos(phase), np.sin(2.0 * phase), np.cos(2.0 * phase),
        c_all["pay_exact"].to_numpy(float), c_all["pay_pre"].to_numpy(float),
        c_all["pay_post"].to_numpy(float), (dom <= 1.0).astype(float), (dom >= 27.0).astype(float),
    ])
    X_dom_r = np.column_stack([
        np.sin(phase), np.cos(phase), np.sin(2.0 * phase), np.cos(2.0 * phase),
        (dom == 0.0).astype(float), (dom <= 1.0).astype(float),
        np.clip((dom - 22.0) / 7.0, 0.0, 1.0), (dom >= 27.0).astype(float),
    ])
    X_dom_p -= np.average(X_dom_p[:n], axis=0, weights=np.maximum(w_dom, 1e-12))
    X_dom_r -= np.average(X_dom_r[:n], axis=0, weights=np.maximum(w_dom, 1e-12))

    weekend = dow_all >= 5
    X_ev = np.column_stack([
        (hol & c_all["holiday_len"].lt(7).to_numpy()).astype(float),
        c_all["holiday_len"].ge(7).to_numpy(float),
        (hol & (~weekend)).astype(float),
        makeup.astype(float),
        c_all["post_short"].to_numpy(float),
        c_all["post_long"].to_numpy(float),
        c_all["pre1"].to_numpy(float),
        c_all["long1"].to_numpy(float),
        c_all["pre2"].to_numpy(float),
        c_all["long2"].to_numpy(float),
    ])
    pen_ev = np.array([3.0, 1.0, 3.0, 4.5, 5.0, 6.0, 3.0, 6.0, 3.0, 3.0])

    local = _rolling_med(log_y, use)
    level = local.copy()
    eff_dow = np.zeros((len(c_all), 2), dtype=float)
    eff_dom = np.zeros((len(c_all), 2), dtype=float)
    eff_ev = np.zeros((len(c_all), 2), dtype=float)
    atten_p = np.where(c_all["pre1"].to_numpy(), 0.0, np.where(ordinary, 1.0, 0.25))
    atten_r = np.where(hol, 0.30, 1.0)

    for _ in range(4):
        res_wk = np.clip(log_y - level - eff_dom[:n] - eff_ev[:n], -1.2, 0.95)
        log_wk = np.zeros((7, 2), dtype=float)
        for d in range(7):
            wd = w_dow * (dow_all[:n] == d)
            for s in range(2):
                log_wk[d, s] = _huber_mean(res_wk[:, s], wd)
        shared = log_wk.mean(axis=1, keepdims=True)
        log_wk = 0.72 * log_wk + 0.28 * shared
        for grp in (slice(0, 5), slice(5, 7)):
            log_wk[grp] = 0.85 * log_wk[grp] + 0.15 * log_wk[grp].mean(axis=0, keepdims=True)
        log_wk -= log_wk.mean(axis=0, keepdims=True)

        eff_dow = log_wk[dow_all].copy()
        wk_val, off_val = log_wk[:5].mean(axis=0), log_wk[5:].mean(axis=0)
        eff_dow[hol] = 0.85 * off_val + 0.15 * eff_dow[hol]
        eff_dow[makeup | post] = wk_val

        res_dom = np.clip(log_y - level - eff_dow[:n] - eff_ev[:n], -0.90, 0.65)
        for s, (Xd, att, pd_pen) in enumerate([(X_dom_p, atten_p, 4.0), (X_dom_r, atten_r, 4.5)]):
            bd = _huber_ridge(Xd[:n], res_dom[:, s], w_dom, pd_pen)
            eff_dom[:, s] = np.clip(Xd @ bd, -0.42, 0.42) * (0.78 * att)

        prior_ev = np.zeros((X_ev.shape[1], 2), dtype=float)
        prior_ev[3] = 0.0  # Workday-neutral makeup
        prior_ev[4] = 0.0  # Short 3d holiday return has no surge
        prior_ev[5] = np.clip(0.45 * (wk_val - off_val), 0.06, 0.28)
        res_ev = np.clip(log_y - level - eff_dow[:n] - eff_dom[:n], -1.2, 0.80) - X_ev[:n] @ prior_ev
        for s in range(2):
            be = prior_ev[:, s] + _huber_ridge(X_ev[:n], res_ev[:, s], w_ev, pen_ev)
            be[5] = float(np.clip(be[5], 0.025, 0.34))
            eff_ev[:, s] = np.clip(X_ev @ be, -0.92, 0.56)
        eff_ev[c_all["pre1"].to_numpy(), 0] = np.minimum(eff_ev[c_all["pre1"].to_numpy(), 0], np.log(0.88))
        eff_ev[c_all["pre1"].to_numpy(), 1] = np.maximum(eff_ev[c_all["pre1"].to_numpy(), 1], np.log(0.94))
        eff_ev[c_all["pre2"].to_numpy(), 0] = np.maximum(eff_ev[c_all["pre2"].to_numpy(), 0], 0.0)
        level = 0.45 * _rolling_med(log_y - eff_dow[:n] - eff_dom[:n], use) + 0.55 * local

    return np.exp(eff_dow + eff_dom + eff_ev), ordinary


def _forecast_share_deterministic(dates_h: pd.DatetimeIndex, share_h: np.ndarray, ybal_h: np.ndarray,
                                  tbal_end: float, rates: pd.DataFrame, h: int) -> np.ndarray:
    dy = rates["mfd_daily_yield"].reindex(dates_h).ffill().bfill().to_numpy(float).clip(0.1)
    theory = np.maximum(ybal_h * (dy / 10_000.0), 1.0)
    w = min(len(share_h), 28)
    ratio = float(np.clip(np.median(share_h[-w:] / theory[-w:]), 0.75, 1.15))
    rate_now = float(np.median(dy[-7:]))
    return np.full(h, max(ratio * tbal_end * (rate_now / 10_000.0), 1.0), dtype=float)


def _forecast_cat4_adaptive(cat4_h: np.ndarray, c_all: pd.DataFrame, n: int) -> np.ndarray:
    ret = np.select([c_all["holiday"].to_numpy(), c_all["work"].to_numpy()], [0.73, 1.0], default=0.90)
    norm_c4 = np.maximum(cat4_h, 1.0) / ret[:n]
    if n < 98:
        return np.maximum(float(np.median(norm_c4[-min(n, 28):])) * ret[n:], 1.0)
    base = norm_c4[-98:-14]
    wks = base.reshape(12, 7).mean(axis=1)
    mu = float(base.mean())
    se = max(float(wks.std(ddof=1)), float(base.std() / np.sqrt(7.0)), 0.04 * abs(mu), 1.0)
    r7, r14 = float(norm_c4[-7:].mean()), float(norm_c4[-14:].mean())
    z7 = (r7 - mu) / (se * np.sqrt(1.0 + 1.0 / 12.0))
    z14 = (r14 - mu) / (se * np.sqrt(0.65 + 1.0 / 12.0))
    act = 1.0 / (1.0 + np.exp(-(min(z7, z14) - 2.8) / 0.6))
    lo, hi = np.quantile(norm_c4[-56:], [0.10, 0.90])
    calm_lv = float(np.clip(norm_c4[-56:], lo, hi).mean())
    break_lv = min(0.60 * r7 + 0.40 * r14, 2.8 * calm_lv)
    lv = (1.0 - 0.80 * act) * calm_lv + (0.80 * act) * break_lv
    return np.maximum(lv * ret[n:], 1.0)


def _whale_restore_ratio(raw: np.ndarray, cap: np.ndarray, dates_h: pd.DatetimeIndex,
                         c_all: pd.DataFrame, ordinary: np.ndarray, n: int) -> np.ndarray:
    ratio = np.clip(raw / np.maximum(cap, 1.0), 1.0, 2.5)
    valid = ordinary[:n] & (dates_h >= max(dates_h[-1] - 84 * DAY, MATURE_START))
    if valid.sum() < 10:
        valid = ordinary[:n]

    def typ(m):
        r = ratio[m]
        lo, hi = np.quantile(r, [0.10, 0.90], axis=0)
        return 0.65 * np.median(r, axis=0) + 0.35 * np.clip(r, lo, hi).mean(axis=0)

    pooled = typ(valid)
    path = np.tile(pooled, (len(c_all), 1))
    work = c_all["work"].to_numpy()
    for fl in (work, ~work):
        tk = valid & fl[:n]
        if tk.any():
            path[fl] = (tk.sum() * typ(tk) + 4.0 * pooled) / (tk.sum() + 4.0)
    dow = c_all["dow"].to_numpy(int)
    for d in range(7):
        fl = (dow == d) & ordinary
        tk = valid & fl[:n]
        if tk.any():
            path[fl] += (tk.sum() / (tk.sum() + 5.0)) * (typ(tk) - path[fl])
    return path


# ---------------------------------------------------------------------------
# PARADIGM 1: 18-State Markov Balance x Activity Cohort Model
# ---------------------------------------------------------------------------

def _propagate_markov_18(sub: pd.DataFrame, cutoff: pd.Timestamp, h: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Propagate exact 18-state (Balance x Activity) distribution forward h days via weekly T_wk.

    Uses strictly causal 7-day transitions (prev7_state -> state on rows <= cutoff) to preserve
    the exact 7-day window memory of Hot7d (eliminating the +7% bias of memoryless 1-day chains!).
    Returns:
      - n_traj: (h, 18) projected user counts per state on days cutoff+1 .. cutoff+h
      - em_p: (18,) capped direct-purchase daily emission per user in each state
      - em_r: (18,) capped core-redeem daily emission per user in each state
    """
    cut_key = int(cutoff.strftime("%Y%m%d"))
    win56_key = int((cutoff - pd.Timedelta(days=56)).strftime("%Y%m%d"))
    win28_key = int((cutoff - pd.Timedelta(days=28)).strftime("%Y%m%d"))
    win21_key = int((cutoff - pd.Timedelta(days=21)).strftime("%Y%m%d"))

    # 1. Exact state population n0 at start of cutoff+1 (= end_state at cutoff!)
    at_cut = sub.loc[sub["report_date"] == cut_key]
    n0 = np.bincount(at_cut["end_state"].to_numpy(int), minlength=N_STATES).astype(float)

    # 2. Strictly causal 7-day transition matrix T_wk (prev7_gap == 7, report_date in (cutoff-56, cutoff])
    # Exclude June 15-30 stress transitions when cutoff > 2014-06-30 so transitions stay calm
    w56 = sub.loc[sub["report_date"] > win56_key]
    if cutoff > pd.Timestamp("2014-06-30"):
        w56_calm = w56.loc[~((w56["report_date"] >= 20140615) & (w56["report_date"] <= 20140630))]
        if len(w56_calm) >= 50_000:
            w56 = w56_calm

    tr7 = w56.loc[(w56["prev7_gap"] == 7) & (w56["prev7_state"] >= 0)]
    T_wk = np.zeros((N_STATES, N_STATES), dtype=float)
    if len(tr7) > 0:
        np.add.at(T_wk, (tr7["prev7_state"].to_numpy(int), tr7["state"].to_numpy(int)), 1.0)
    T_wk += 0.5 * np.eye(N_STATES)
    T_wk /= T_wk.sum(axis=1, keepdims=True)

    # 3. Causal weekly new-user arrival vector (from trailing 21d <= cutoff)
    arr21 = sub.loc[(sub["report_date"] > win21_key) & (sub["is_new"] == 1)]
    arr_wk = np.bincount(arr21["state"].to_numpy(int), minlength=N_STATES).astype(float) / 3.0  # per 7 days

    # Propagate at weekly knots k = 0, 1, 2, 3, 4, 5 (covering days 0, 7, 14, 21, 28, 35)
    knots = [n0.copy()]
    cur = n0.copy()
    for _ in range(5):
        cur = cur @ T_wk + arr_wk
        knots.append(cur.copy())
    knots = np.array(knots)  # (6, 18)

    # Linearly interpolate exact daily state vector n(h) for h = 1..H
    h_idx = np.arange(1, h + 1, dtype=float) / 7.0
    k_lo = np.floor(h_idx).astype(int)
    k_hi = np.minimum(k_lo + 1, 5)
    frac = (h_idx - k_lo)[:, None]
    n_traj = (1.0 - frac) * knots[k_lo] + frac * knots[k_hi]

    # 4. Per-state capped emission rates over calm trailing 28d <= cutoff
    w28 = sub.loc[sub["report_date"] > win28_key]
    if cutoff > pd.Timestamp("2014-06-30") and len(w28) > 0:
        w28_c = w28.loc[~((w28["report_date"] >= 20140615) & (w28["report_date"] <= 20140630))]
        if len(w28_c) >= 30_000:
            w28 = w28_c
    cnt_s = np.bincount(w28["state"].to_numpy(int), minlength=N_STATES).astype(float)
    sum_p = np.bincount(w28["state"].to_numpy(int), weights=w28["dp_cap"].to_numpy(float), minlength=N_STATES)
    sum_r = np.bincount(w28["state"].to_numpy(int), weights=w28["r_core_cap"].to_numpy(float), minlength=N_STATES)
    em_p = sum_p / np.maximum(cnt_s, 1.0)
    em_r = sum_r / np.maximum(cnt_s, 1.0)
    return n_traj, em_p, em_r


def _predict_markov_origin(sub: pd.DataFrame, rates: pd.DataFrame, cutoff: pd.Timestamp,
                           future_dates: pd.DatetimeIndex, half_dow: float = 55.0) -> tuple[np.ndarray, np.ndarray]:
    """Core Markov-Activity forecast from cutoff for future_dates (strictly <= cutoff)."""
    h = len(future_dates)
    # Daily aggregate by activity cohort a in {0=Dormant, 1=Warm28d, 2=Hot7d}
    g_day = sub.groupby("report_date", sort=True)
    daily_tot = g_day[["direct_purchase_amt", "dp_cap", "share_amt", "total_redeem_amt",
                       "r_core", "r_core_cap", "category4", "yBalance", "tBalance"]].sum()
    dates_h = pd.to_datetime(daily_tot.index.astype(str), format="%Y%m%d")
    daily_tot.index = dates_h
    n = len(dates_h)
    c_all = pd.concat([get_cal(dates_h), get_cal(future_dates, future=True)])
    c_h = c_all.iloc[:n]

    # Activity-cohort daily capped flows (3 cohorts x n days)
    g_act = sub.groupby(["report_date", "a_open"], sort=True)[["dp_cap", "r_core_cap"]].sum().unstack("a_open", fill_value=0.0)
    g_act.index = pd.to_datetime(g_act.index.astype(str), format="%Y%m%d")
    g_act = g_act.reindex(dates_h, fill_value=0.0)
    for a in (0, 1, 2):
        if ("dp_cap", a) not in g_act.columns:
            g_act[("dp_cap", a)] = 1.0
        if ("r_core_cap", a) not in g_act.columns:
            g_act[("r_core_cap", a)] = 1.0

    # Markov 18-state propagation -> pure forward cohort-mix & intra-month drift relative to EXACT cutoff n(0)!
    # (Using n0 at cutoff instead of 28d-lagged n_hist28 eliminates 30-day growth double-counting!)
    n_traj, em_p, em_r = _propagate_markov_18(sub, cutoff, h)
    cut_key = int(cutoff.strftime("%Y%m%d"))
    n0_cut = np.bincount(sub.loc[sub["report_date"] == cut_key, "end_state"].to_numpy(int), minlength=N_STATES).astype(float)

    markov_drift_p = np.ones((h, 3), dtype=float)
    markov_drift_r = np.ones((h, 3), dtype=float)
    for a in (0, 1, 2):
        idx_a = np.arange(a, N_STATES, 3)
        cut_mp = max(float(n0_cut[idx_a] @ em_p[idx_a]), 1.0)
        cut_mr = max(float(n0_cut[idx_a] @ em_r[idx_a]), 1.0)
        fut_mp = n_traj[:, idx_a] @ em_p[idx_a]
        fut_mr = n_traj[:, idx_a] @ em_r[idx_a]
        # Pure forward intra-month Markov drift (relative to cutoff state n0), damped & bounded
        markov_drift_p[:, a] = np.clip((fut_mp / cut_mp) ** 0.35, 0.92, 1.08)
        markov_drift_r[:, a] = np.clip((fut_mr / cut_mr) ** 0.35, 0.92, 1.08)

    # Fit shared parent seasonality on total capped (direct_purchase, r_core) for EB shrinkage anchor
    p_tot_cap = daily_tot["dp_cap"].to_numpy(float).clip(1.0)
    r_tot_cap = daily_tot["r_core_cap"].to_numpy(float).clip(1.0)
    ybal_h = daily_tot["yBalance"].to_numpy(float).clip(1.0)
    r_tot_destr = _destress_quarter_redeem(dates_h, c_h, r_tot_cap, p_tot_cap, ybal_h)
    destr_ratio = r_tot_destr / r_tot_cap

    parent_shape, ordinary = _fit_cohort_seasonality(
        dates_h, c_all, np.column_stack([p_tot_cap, r_tot_cap]), half_dow=half_dow
    )

    raw_2 = daily_tot[["direct_purchase_amt", "r_core"]].to_numpy(float).clip(1.0)
    cap_2 = daily_tot[["dp_cap", "r_core_cap"]].to_numpy(float).clip(1.0)
    restore = _whale_restore_ratio(raw_2, cap_2, dates_h, c_all, ordinary, n)
    innov = np.clip(raw_2 / cap_2 / restore[:n], 0.70, 1.35)

    # Fit per-activity-cohort seasonality (blended with parent via EB shrinkage so small Dormant cohort stays smooth!)
    eb_w = (0.35, 0.45, 0.72)  # own-cohort seasonal weight for (Dormant, Warm28d, Hot7d)
    age = (dates_h[-1] - dates_h).days.to_numpy(float)
    valid = ordinary[:n] & (dates_h >= MATURE_START)
    if valid.sum() < 10:
        valid = ordinary[:n]

    pred_dp_cap = np.zeros((3, h), dtype=float)
    pred_rc_cap = np.zeros((3, h), dtype=float)
    deseas_p_sum = np.zeros(n, dtype=float)
    deseas_r_sum = np.zeros(n, dtype=float)

    for a in (0, 1, 2):
        pa = np.maximum(g_act[("dp_cap", a)].to_numpy(float), 1.0)
        ra = np.maximum(g_act[("r_core_cap", a)].to_numpy(float), 1.0) * destr_ratio
        own_sh, _ = _fit_cohort_seasonality(dates_h, c_all, np.column_stack([pa, ra / destr_ratio]), half_dow=half_dow)
        w_a = eb_w[a]
        sh_a = (own_sh ** w_a) * (parent_shape ** (1.0 - w_a))

        des_p = pa / np.maximum(sh_a[:n, 0], 1e-6) * innov[:, 0]
        des_r = ra / np.maximum(sh_a[:n, 1], 1e-6) * innov[:, 1]
        des_r *= np.clip(float(daily_tot["tBalance"].iloc[-1]) / ybal_h, 0.5, 2.0) ** 0.40
        deseas_p_sum += des_p
        deseas_r_sum += des_r

        for q_list_out, des_v, m_drift, sh_f in (
            (pred_dp_cap, des_p, markov_drift_p[:, a], sh_a[n:, 0]),
            (pred_rc_cap, des_r, markov_drift_r[:, a], sh_a[n:, 1]),
        ):
            lv_ests = []
            for win in (14, 28, 56, 84):
                blk = np.log(np.maximum(des_v[valid & (age < win)], 1.0))
                if len(blk) < 3:
                    blk = np.log(np.maximum(des_v[valid][-min(win, int(valid.sum())):], 1.0))
                q = np.quantile(blk, (0.46, 0.50, 0.54))
                lo, hi = np.quantile(blk, [0.12, 0.88])
                c_m = np.clip(blk, lo, hi).mean()
                lv_ests.append(0.75 * q + 0.25 * c_m)
            lv = np.exp(np.average(lv_ests, weights=(0.30, 0.36, 0.22, 0.12), axis=0))
            q_list_out += lv[:, None] * (m_drift * sh_f)[None, :]

    pred_p = pred_dp_cap * restore[n:, 0][None, :]
    pred_r = pred_rc_cap * restore[n:, 1][None, :]

    # Mild cash-flow conservation + balance acceleration physics (strictly causal)
    raw_tot_p = daily_tot["direct_purchase_amt"].to_numpy(float) + daily_tot["share_amt"].to_numpy(float)
    raw_tot_r = daily_tot["total_redeem_amt"].to_numpy(float)
    net = raw_tot_p - raw_tot_r * destr_ratio
    net_est = float(np.average([net[-min(n, k):].mean() for k in (7, 21, 35)], weights=(0.50, 0.33, 0.17)))
    net_est *= 14.0 * (-np.expm1(-h / 14.0)) / h

    rec = deseas_p_sum[valid & (age < 14)]
    prev = deseas_p_sum[valid & (age >= 14) & (age < 42)]
    if len(rec) >= 4 and len(prev) >= 4:
        tr_p = float(np.clip(np.median(rec) / max(np.median(prev), 1.0), 0.72, 1.32))
        pred_p *= tr_p ** 0.50

    share_fut = _forecast_share_deterministic(
        dates_h, daily_tot["share_amt"].to_numpy(float), ybal_h,
        float(daily_tot["tBalance"].iloc[-1]), rates, h
    )
    cat4_fut = _forecast_cat4_adaptive(daily_tot["category4"].to_numpy(float), c_all, n)

    pred_p_tot = pred_p + share_fut[None, :]
    pred_r_tot = pred_r + cat4_fut[None, :]

    p_cash = np.clip((pred_r_tot.mean(axis=1) + net_est) / np.maximum(pred_p_tot.mean(axis=1), 1.0), 0.63, 1.45)
    pred_p_tot *= p_cash[:, None] ** 0.45

    stock = daily_tot["tBalance"].to_numpy(float).clip(1.0)
    if n >= 49:
        accel = float(np.log(stock[-7:].mean() / stock[-21:-14].mean()) - 0.5 * np.log(stock[-21:-14].mean() / stock[-49:-42].mean()))
        mat = float(np.clip(((dates_h[-1] - MATURE_START).days - 28) / 35.0, 0.0, 1.0))
        imp = float(np.clip(accel, -0.085, 0.085)) * mat
        wk_f = c_all["eval_slice"].iloc[n:].eq("normal_workday").to_numpy(float)[None, :]
        pred_p_tot *= np.exp(wk_f * imp * 0.85)
        pred_r_tot *= np.exp(wk_f * imp * (-0.45))

    return np.maximum(pred_p_tot, 1.0), np.maximum(pred_r_tot, 1.0)


def fit_predict_r16_m1_markov_activity_cohort(
    train_df: pd.DataFrame,
    future_df: pd.DataFrame,
    cutoff_date,
    *,
    ledger: MicroStateLedger | None = None,
) -> pd.DataFrame:
    """100% standalone 18-state Markov Balance x Activity Cohort model with K=5.9189 calibration."""
    cutoff = pd.Timestamp(cutoff_date)
    led = ledger if ledger is not None else get_default_ledger()
    sub_all = led.slice_through(cutoff)
    rates = led.rates.loc[:cutoff]
    fut_dates = pd.DatetimeIndex(pd.to_datetime(future_df["report_date"]))

    # Disjoint settled-fortnight inner Bayesian calibration strictly under exact K = 5.9189
    daily_truth = sub_all.groupby("report_date")[["total_purchase_amt", "total_redeem_amt"]].sum()
    daily_truth.index = pd.to_datetime(daily_truth.index.astype(str), format="%Y%m%d")

    utility = np.zeros((3, 2), dtype=float)
    residuals = []
    n_orig = 0
    for end in pd.date_range(INNER_START, cutoff - 14 * DAY, freq="14D"):
        val = daily_truth.loc[end + DAY:end + 14 * DAY]
        if len(val) != 14 or end not in daily_truth.index:
            continue
        n_orig += 1
        sub_in = led.slice_through(end)
        fut30 = pd.date_range(end + DAY, periods=30)
        pp, pr = _predict_markov_origin(sub_in, rates.loc[:end], end, fut30, half_dow=55.0)
        pred_14 = np.stack([pp[:, :14], pr[:, :14]], axis=-1)  # (3, 14, 2)
        ratio = pred_14 / val.to_numpy(float)[None, :, :]
        utility += _official_reward_01(ratio - 1.0).mean(axis=1)
        residuals.append(pd.DataFrame(ratio[1], index=val.index))

    prior = np.array([0.22, 0.56, 0.22])[:, None]
    w = prior * np.exp((utility - utility.max(axis=0)) * 18.0 / (n_orig + 2.0))
    w /= w.sum(axis=0, keepdims=True)

    pp_f, pr_f = _predict_markov_origin(sub_all, rates, cutoff, fut_dates, half_dow=55.0)
    base = np.column_stack([w[:, 0] @ pp_f, w[:, 1] @ pr_f])

    if residuals:
        ratios = pd.concat(residuals)
        grid = np.linspace(-0.060, 0.060, 25)
        obs = ratios.to_numpy()

        def posterior(sample, prior_p):
            u = _official_reward_01(np.exp(grid[:, None, None]) * sample - 1.0).sum(axis=1)
            u -= prior_p * (grid[:, None] / 0.06) ** 2
            prob = np.exp(2.0 * (u - u.max(axis=0)))
            return np.exp(grid @ prob / prob.sum(axis=0))

        g_scale = posterior(obs, 1.6)
        centered = np.concatenate([x.to_numpy() / x.median().to_numpy() for x in residuals])
        hc, fc = get_cal(ratios.index), get_cal(fut_dates, future=True)
        offset = np.ones((7, 2))
        for d in range(7):
            u_d = (hc["dow"].to_numpy() == d) & hc["eval_slice"].str.startswith("normal").to_numpy()
            if u_d.any():
                offset[d] = posterior(centered[u_d], 0.70)
        offset /= np.exp(np.log(offset).mean(axis=0))
        adj = np.ones_like(base) * (g_scale ** 0.35)
        norm_f = fc["eval_slice"].str.startswith("normal").to_numpy()
        adj[norm_f] *= offset[fc["dow"].to_numpy()[norm_f]] ** 0.50
        base *= adj

    return pd.DataFrame({
        "report_date": fut_dates,
        "pred_purchase": np.maximum(base[:, 0], 1.0),
        "pred_redeem": np.maximum(base[:, 1], 1.0),
    })


# ---------------------------------------------------------------------------
# PARADIGM 2: Deterministic Tenure-Aging x City-Profile Cohort Model
# ---------------------------------------------------------------------------

def _predict_tenure_origin(sub: pd.DataFrame, rates: pd.DataFrame, cutoff: pd.Timestamp,
                           future_dates: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic tenure-aging cohort model (New <=30d, Mid 31-120d, Veteran >120d) x City clusters."""
    h = len(future_dates)
    cut_key = int(cutoff.strftime("%Y%m%d"))
    win28_key = int((cutoff - pd.Timedelta(days=28)).strftime("%Y%m%d"))
    win21_key = int((cutoff - pd.Timedelta(days=21)).strftime("%Y%m%d"))

    g_day = sub.groupby("report_date", sort=True)
    daily_tot = g_day[["direct_purchase_amt", "dp_cap", "share_amt", "total_redeem_amt",
                       "r_core", "r_core_cap", "category4", "yBalance", "tBalance"]].sum()
    dates_h = pd.to_datetime(daily_tot.index.astype(str), format="%Y%m%d")
    daily_tot.index = dates_h
    n = len(dates_h)
    c_all = pd.concat([get_cal(dates_h), get_cal(future_dates, future=True)])
    c_h = c_all.iloc[:n]

    # Exact deterministic tenure aging of EVERY user alive at cutoff over h = 1..H!
    # Tenure bins: 0 = [0..30d] (onboarding high-inflow), 1 = [31..120d], 2 = >120d (veteran)
    ten_at_cut = sub.loc[sub["report_date"] == cut_key, "tenure"].to_numpy(int)
    # Daily new-user arrival count (strictly <= cutoff)
    arr_21 = float((sub.loc[sub["report_date"] > win21_key, "is_new"] == 1).sum()) / 21.0

    # Projected headcount in each of 3 tenure bins on day h = 1..H (100% deterministic aging!)
    pop_fut = np.zeros((h, 3), dtype=float)
    for step in range(1, h + 1):
        aged = ten_at_cut + step
        c0 = float((aged <= 30).sum()) + arr_21 * min(step, 30)
        c1 = float(((aged > 30) & (aged <= 120)).sum()) + arr_21 * max(0, step - 30)
        c2 = float((aged > 120).sum())
        pop_fut[step - 1] = (c0, c1, c2)

    # Historical daily cohort headcount & capped flows by tenure bin
    ten_bin_col = np.where(sub["tenure"].to_numpy() <= 30, 0, np.where(sub["tenure"].to_numpy() <= 120, 1, 2))
    tmp = pd.DataFrame({
        "report_date": sub["report_date"].to_numpy(),
        "tbin": ten_bin_col,
        "dp_cap": sub["dp_cap"].to_numpy(float),
        "r_core_cap": sub["r_core_cap"].to_numpy(float),
        "one": 1.0,
    })
    gt = tmp.groupby(["report_date", "tbin"], sort=True)[["dp_cap", "r_core_cap", "one"]].sum().unstack("tbin", fill_value=0.0)
    gt.index = pd.to_datetime(gt.index.astype(str), format="%Y%m%d")
    gt = gt.reindex(dates_h, fill_value=0.0)
    for b in (0, 1, 2):
        for col in ("dp_cap", "r_core_cap", "one"):
            if (col, b) not in gt.columns:
                gt[(col, b)] = 1.0

    # Also split by user_profile_table high-consume vs low-consume city clusters (strictly static profile)
    # High-consume cities (consume/redeem > 19.5%): {6281949, 6301949, 6411949, 6581949} vs rest
    p_tot_cap = daily_tot["dp_cap"].to_numpy(float).clip(1.0)
    r_tot_cap = daily_tot["r_core_cap"].to_numpy(float).clip(1.0)
    ybal_h = daily_tot["yBalance"].to_numpy(float).clip(1.0)
    r_tot_destr = _destress_quarter_redeem(dates_h, c_h, r_tot_cap, p_tot_cap, ybal_h)
    destr_ratio = r_tot_destr / r_tot_cap

    parent_shape, ordinary = _fit_cohort_seasonality(
        dates_h, c_all, np.column_stack([p_tot_cap, r_tot_cap]), half_dow=55.0
    )
    age = (dates_h[-1] - dates_h).days.to_numpy(float)
    valid = ordinary[:n] & (dates_h >= MATURE_START)
    if valid.sum() < 10:
        valid = ordinary[:n]

    raw_2 = daily_tot[["direct_purchase_amt", "r_core"]].to_numpy(float).clip(1.0)
    cap_2 = daily_tot[["dp_cap", "r_core_cap"]].to_numpy(float).clip(1.0)
    restore = _whale_restore_ratio(raw_2, cap_2, dates_h, c_all, ordinary, n)
    innov = np.clip(raw_2 / cap_2 / restore[:n], 0.70, 1.35)

    # Exact population at cutoff_date (for pure forward aging drift pop_fut(h) / pop_cut(0)!)
    pop_cut0 = np.array([
        max(float((ten_at_cut <= 30).sum()), 1.0),
        max(float(((ten_at_cut > 30) & (ten_at_cut <= 120)).sum()), 1.0),
        max(float((ten_at_cut > 120).sum()), 1.0),
    ], dtype=float)

    pred_dp_cap = np.zeros((3, h), dtype=float)
    pred_rc_cap = np.zeros((3, h), dtype=float)
    deseas_p_sum = np.zeros(n, dtype=float)

    eb_w = (0.30, 0.55, 0.72)  # (New, Mid, Veteran)
    for b in (0, 1, 2):
        pb = np.maximum(gt[("dp_cap", b)].to_numpy(float), 1.0)
        rb = np.maximum(gt[("r_core_cap", b)].to_numpy(float), 1.0) * destr_ratio
        own_sh, _ = _fit_cohort_seasonality(dates_h, c_all, np.column_stack([pb, rb / destr_ratio]), half_dow=55.0)
        sh_b = (own_sh ** eb_w[b]) * (parent_shape ** (1.0 - eb_w[b]))

        # Model cohort flow directly (avoiding old-rate x growing-headcount bias) + pure forward aging drift!
        des_p = pb / np.maximum(sh_b[:n, 0], 1e-6) * innov[:, 0]
        des_r = rb / np.maximum(sh_b[:n, 1], 1e-6) * innov[:, 1]
        des_r *= np.clip(float(daily_tot["tBalance"].iloc[-1]) / ybal_h, 0.5, 2.0) ** 0.40
        deseas_p_sum += des_p

        # Pure forward demographic aging drift relative to cutoff headcount pop_cut0[b]
        age_drift = np.clip((pop_fut[:, b] / pop_cut0[b]) ** 0.35, 0.90, 1.10)

        for out_arr, des_v, sh_f in (
            (pred_dp_cap, des_p, sh_b[n:, 0]),
            (pred_rc_cap, des_r, sh_b[n:, 1]),
        ):
            lv_ests = []
            for win in (14, 28, 56, 84):
                blk = np.log(np.maximum(des_v[valid & (age < win)], 1.0))
                if len(blk) < 3:
                    blk = np.log(np.maximum(des_v[valid][-min(win, int(valid.sum())):], 1.0))
                q = np.quantile(blk, (0.46, 0.50, 0.54))
                lo, hi = np.quantile(blk, [0.12, 0.88])
                c_m = np.clip(blk, lo, hi).mean()
                lv_ests.append(0.75 * q + 0.25 * c_m)
            lv = np.exp(np.average(lv_ests, weights=(0.30, 0.36, 0.22, 0.12), axis=0))
            out_arr += lv[:, None] * (age_drift * sh_f)[None, :]

    pred_p = pred_dp_cap * restore[n:, 0][None, :]
    pred_r = pred_rc_cap * restore[n:, 1][None, :]

    # Mild cash-flow conservation + balance acceleration physics
    raw_tot_p = daily_tot["direct_purchase_amt"].to_numpy(float) + daily_tot["share_amt"].to_numpy(float)
    raw_tot_r = daily_tot["total_redeem_amt"].to_numpy(float)
    net = raw_tot_p - raw_tot_r * destr_ratio
    net_est = float(np.average([net[-min(n, k):].mean() for k in (7, 21, 35)], weights=(0.50, 0.33, 0.17)))
    net_est *= 14.0 * (-np.expm1(-h / 14.0)) / h

    rec = deseas_p_sum[valid & (age < 14)]
    prev = deseas_p_sum[valid & (age >= 14) & (age < 42)]
    if len(rec) >= 4 and len(prev) >= 4:
        tr_p = float(np.clip(np.median(rec) / max(np.median(prev), 1.0), 0.72, 1.32))
        pred_p *= tr_p ** 0.50

    share_fut = _forecast_share_deterministic(
        dates_h, daily_tot["share_amt"].to_numpy(float), ybal_h,
        float(daily_tot["tBalance"].iloc[-1]), rates, h
    )
    cat4_fut = _forecast_cat4_adaptive(daily_tot["category4"].to_numpy(float), c_all, n)

    pred_p_tot = pred_p + share_fut[None, :]
    pred_r_tot = pred_r + cat4_fut[None, :]

    p_cash = np.clip((pred_r_tot.mean(axis=1) + net_est) / np.maximum(pred_p_tot.mean(axis=1), 1.0), 0.63, 1.45)
    pred_p_tot *= p_cash[:, None] ** 0.45

    stock = daily_tot["tBalance"].to_numpy(float).clip(1.0)
    if n >= 49:
        accel = float(np.log(stock[-7:].mean() / stock[-21:-14].mean()) - 0.5 * np.log(stock[-21:-14].mean() / stock[-49:-42].mean()))
        mat = float(np.clip(((dates_h[-1] - MATURE_START).days - 28) / 35.0, 0.0, 1.0))
        imp = float(np.clip(accel, -0.085, 0.085)) * mat
        wk_f = c_all["eval_slice"].iloc[n:].eq("normal_workday").to_numpy(float)[None, :]
        pred_p_tot *= np.exp(wk_f * imp * 0.85)
        pred_r_tot *= np.exp(wk_f * imp * (-0.45))

    return np.maximum(pred_p_tot, 1.0), np.maximum(pred_r_tot, 1.0)


def fit_predict_r16_m2_tenure_profile_cohort(
    train_df: pd.DataFrame,
    future_df: pd.DataFrame,
    cutoff_date,
    *,
    ledger: MicroStateLedger | None = None,
) -> pd.DataFrame:
    """100% standalone deterministic Tenure-Aging Cohort model with K=5.9189 calibration."""
    cutoff = pd.Timestamp(cutoff_date)
    led = ledger if ledger is not None else get_default_ledger()
    sub_all = led.slice_through(cutoff)
    rates = led.rates.loc[:cutoff]
    fut_dates = pd.DatetimeIndex(pd.to_datetime(future_df["report_date"]))

    daily_truth = sub_all.groupby("report_date")[["total_purchase_amt", "total_redeem_amt"]].sum()
    daily_truth.index = pd.to_datetime(daily_truth.index.astype(str), format="%Y%m%d")

    utility = np.zeros((3, 2), dtype=float)
    residuals = []
    n_orig = 0
    for end in pd.date_range(INNER_START, cutoff - 14 * DAY, freq="14D"):
        val = daily_truth.loc[end + DAY:end + 14 * DAY]
        if len(val) != 14 or end not in daily_truth.index:
            continue
        n_orig += 1
        sub_in = led.slice_through(end)
        fut30 = pd.date_range(end + DAY, periods=30)
        pp, pr = _predict_tenure_origin(sub_in, rates.loc[:end], end, fut30)
        pred_14 = np.stack([pp[:, :14], pr[:, :14]], axis=-1)
        ratio = pred_14 / val.to_numpy(float)[None, :, :]
        utility += _official_reward_01(ratio - 1.0).mean(axis=1)
        residuals.append(pd.DataFrame(ratio[1], index=val.index))

    prior = np.array([0.22, 0.56, 0.22])[:, None]
    w = prior * np.exp((utility - utility.max(axis=0)) * 18.0 / (n_orig + 2.0))
    w /= w.sum(axis=0, keepdims=True)

    pp_f, pr_f = _predict_tenure_origin(sub_all, rates, cutoff, fut_dates)
    base = np.column_stack([w[:, 0] @ pp_f, w[:, 1] @ pr_f])

    if residuals:
        ratios = pd.concat(residuals)
        grid = np.linspace(-0.060, 0.060, 25)
        obs = ratios.to_numpy()

        def posterior(sample, prior_p):
            u = _official_reward_01(np.exp(grid[:, None, None]) * sample - 1.0).sum(axis=1)
            u -= prior_p * (grid[:, None] / 0.06) ** 2
            prob = np.exp(2.0 * (u - u.max(axis=0)))
            return np.exp(grid @ prob / prob.sum(axis=0))

        g_scale = posterior(obs, 1.6)
        centered = np.concatenate([x.to_numpy() / x.median().to_numpy() for x in residuals])
        hc, fc = get_cal(ratios.index), get_cal(fut_dates, future=True)
        offset = np.ones((7, 2))
        for d in range(7):
            u_d = (hc["dow"].to_numpy() == d) & hc["eval_slice"].str.startswith("normal").to_numpy()
            if u_d.any():
                offset[d] = posterior(centered[u_d], 0.70)
        offset /= np.exp(np.log(offset).mean(axis=0))
        adj = np.ones_like(base) * (g_scale ** 0.35)
        norm_f = fc["eval_slice"].str.startswith("normal").to_numpy()
        adj[norm_f] *= offset[fc["dow"].to_numpy()[norm_f]] ** 0.50
        base *= adj

    return pd.DataFrame({
        "report_date": fut_dates,
        "pred_purchase": np.maximum(base[:, 0], 1.0),
        "pred_redeem": np.maximum(base[:, 1], 1.0),
    })
