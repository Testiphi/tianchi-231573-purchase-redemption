"""Round 8 Workstream W31A: clean, low-DOF, unbiased Paradigm 1 periodic models.

Two genuinely distinct, strictly causal, fixed-origin models (all amounts in fen):
1. ``r8_a1_clean_pf_macro_log_cn``:
   Exposure-weighted Periodic-Factor (PF) DOW & DOM estimator upgraded to clean
   log-ratio space for DOM and events (eliminating R6 PF's Jensen holiday distortion),
   paired with four strictly causal, stationary, bounded & decaying macro/liquidity
   equilibrium spreads (``mfd_7daily_yield - Interest_1_M``, ``Interest_1_W - Interest_3_M``,
   stationary ``active_users`` log-ratio, and ``yBalance`` log-ratio), strictly symmetric
   quantiles ``(0.46, 0.50, 0.54)``, and full-history inner calibration.
2. ``r8_a2_clean_eb_channel_dow_cn``:
   Unbiased low-DOF Empirical-Bayes (EB) periodic model combining smooth symmetric
   Huber-robust / weighted-trimmed-mean DOW estimation with clean symmetric-quantile
   2-channel Redeem (``tftocard`` vs ``retail = consume + tftobal``, independently
   quarter-end destressed) and 2-channel Purchase (``purchase_bank`` vs
   ``purchase_bal + share_amt``, with 2014 bank-limit ``purchase_bal`` whale
   stabilization) decomposition, and full-history inner calibration.

Strictly zero future leakage:
- History is always truncated to ``report_date <= cutoff_date``.
- ``future_df.is_quarter_end_month`` is never read; future calendar forces it to ``False``.
- No negative quantile shifts, no June inner-calibration exclusion, no hardcoded DOM trough
  or upper cap, no slashed post-holiday prior, no one-sided momentum, no brittle AR(1).
"""

from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parents[2]
TARGETS = ["total_purchase_amt", "total_redeem_amt"]
CAPS = ["purchase_cap_200k", "redeem_cap_200k"]
PRED = ["pred_purchase", "pred_redeem"]
WITNESSES = ["category4", "consume_amt"]
CAP_WITNESSES = ["cap_category4", "cap_consume_amt"]
DAY = pd.Timedelta(days=1)
HALVES = (45.0, 55.0, 65.0)
QUANTILES = (0.46, 0.50, 0.54)
WINDOWS = (14, 28, 56, 90)
MASSES = (0.30, 0.36, 0.22, 0.12)
MATURE = pd.Timestamp("2014-03-01")
INNER_START = pd.Timestamp("2014-04-15")

# Official Chinese statutory closures and compensating workdays (2013-2014).
CLOSURES = (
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


@lru_cache(maxsize=1)
def _calendar():
    dates = pd.date_range("2013-06-01", "2014-10-31", name="report_date")
    c = pd.DataFrame(index=dates)
    c["dow"], c["dom"] = dates.day_of_week, dates.day
    c["holiday_len"], c["makeup"] = 0, False
    for start, end, makeups in CLOSURES:
        c.loc[start:end, "holiday_len"] = len(pd.date_range(start, end))
        c.loc[pd.to_datetime(list(makeups)), "makeup"] = True
    c["holiday"] = c.holiday_len.gt(0)
    c["work"] = (c.dow.lt(5) & ~c.holiday) | c.makeup
    for flag in ("pre1", "pre2", "long1", "long2", "post", "shift_pre", "shift_post"):
        c[flag] = False
    work = c.index[c.work]
    for start, end, _ in CLOSURES:
        before, after = work[work < start], work[work > end]
        for i in (1, 2):
            c.loc[before[-i], f"pre{i}"] = True
            if c.at[pd.Timestamp(start), "holiday_len"] >= 7:
                c.loc[before[-i], f"long{i}"] = True
        c.loc[after[0], "post"] = True
    c["exact"] = c.dom.isin([1, 5, 10, 15, 16])
    for d in c.index[c.exact & ~c.work]:
        before, after = work[work < d], work[work > d]
        if len(before):
            c.loc[before[-1], "shift_pre"] = True
        if len(after):
            c.loc[after[0], "shift_post"] = True
    c["eval_slice"] = np.select(
        [c.holiday, c.makeup, c.pre1, c.post, ~c.work],
        ["statutory_holiday", "makeup_workday", "pre_holiday_workday",
         "post_holiday_return", "normal_weekend"],
        default="normal_workday",
    )
    c["is_month_start"] = c.dom.le(3)
    c["is_month_end"] = (dates.days_in_month - c.dom) < 3
    c["is_quarter_end_month"] = dates.month.isin([3, 6, 9, 12])
    return c


def calendar(dates, *, future=False):
    """Deterministic calendar lookup; forces is_quarter_end_month=False on future dates."""
    c = _calendar().loc[pd.DatetimeIndex(dates)].copy()
    if future:
        c["is_quarter_end_month"] = False
    return c


@lru_cache(maxsize=1)
def _capped_witness_table():
    """Per-date 10k-yuan capped sums of category4 and consume_amt (strictly per-day rows)."""
    dirname = "Purchase Redemption Data"
    archive = ROOT / (dirname + ".zip")
    if archive.is_file():
        with ZipFile(archive) as zf:
            entry, = [p for p in zf.namelist() if p.rsplit("/", 1)[-1] == "user_balance_table.csv"]
            with zf.open(entry) as src:
                rows = pd.read_csv(src, usecols=["report_date", *WITNESSES], engine="pyarrow")
    else:
        rows = pd.read_csv(
            ROOT / dirname / "user_balance_table.csv",
            usecols=["report_date", *WITNESSES],
            engine="pyarrow",
        )
    rows = rows.loc[rows["report_date"].between(20130701, 20140831)]
    capped = rows[WITNESSES].clip(upper=1_000_000).groupby(rows["report_date"]).sum()
    capped.index = pd.to_datetime(capped.index.astype(str), format="%Y%m%d")
    return capped.set_axis(CAP_WITNESSES, axis=1).sort_index()


def with_witnesses(t):
    """Attach strictly historical per-day capped witnesses for dates in t.index only."""
    if set(CAP_WITNESSES).issubset(t.columns) and t[CAP_WITNESSES].notna().all().all():
        return t
    capped = _capped_witness_table().loc[t.index]
    return t.drop(columns=[col for col in CAP_WITNESSES if col in t.columns]).join(
        capped, validate="one_to_one"
    )


def gate_signal(t):
    """Strictly causal 4-witness z-score regime gate for late-Aug category4 step."""
    if len(t) < 98:
        return False
    values = t[WITNESSES + CAP_WITNESSES].iloc[-98:].to_numpy(float)
    base = values[:84]
    weeks = base.reshape(12, 7, 4).mean(axis=1)
    mu = base.mean(axis=0)
    se = np.maximum.reduce([
        weeks.std(axis=0, ddof=1),
        base.std(axis=0) / np.sqrt(7.0),
        0.028 * np.abs(mu),
        np.ones(4),
    ])
    z7 = (values[-7:].mean(axis=0) - mu) / (se * np.sqrt(1.0 + 1.0 / 12.0))
    z14 = (values[-14:].mean(axis=0) - mu) / (se * np.sqrt(0.65 + 1.0 / 12.0))
    return bool((z7 >= 3.0).all() and (z14[:2] >= 3.0).all())


def smooth_reward(relative):
    err = np.abs(relative)
    linear = np.maximum(1.0 - err / 0.30, 0.0)
    floor = np.exp(-1.8)
    return (
        0.45 * linear ** 1.5
        + 0.30 * linear ** 2
        + 0.25 * np.maximum(np.exp(-6.0 * err) - floor, 0.0) / (1.0 - floor)
    )


def ridge(x, y, w, penalty):
    gram = x.T * w
    return np.linalg.solve(gram @ x + np.diag(np.broadcast_to(penalty, x.shape[1])), gram @ y)


def rolling_level(v, use):
    return (
        pd.DataFrame(v)
        .where(pd.Series(use), axis=0)
        .rolling(29, center=True, min_periods=1)
        .median()
        .ffill()
        .bfill()
        .to_numpy()
    )


def weighted_trimmed_mean(values, weights, trim=0.10):
    """Continuous weighted trimmed mean avoiding discrete small-sample median jumps."""
    order = np.argsort(values)
    vs, ws = values[order], weights[order]
    total = float(ws.sum())
    if total <= 1e-12 or len(vs) < 4:
        return float(ws @ vs / max(total, 1e-12))
    lo, hi = trim * total, (1.0 - trim) * total
    cdf_hi = np.cumsum(ws)
    cdf_lo = cdf_hi - ws
    overlap = np.maximum(0.0, np.minimum(cdf_hi, hi) - np.maximum(cdf_lo, lo))
    if overlap.sum() <= 1e-12:
        return float(ws @ vs / total)
    return float(overlap @ vs / overlap.sum())


def huber_dow_log(vals, weights, delta=0.35, trim=0.10, trim_blend=0.20):
    """Symmetric Huber-robust IRLS M-estimator blended with continuous weighted trimmed mean."""
    pos = weights > 0.0
    if not pos.any():
        return 0.0
    v = vals[pos]
    wp = weights[pos]
    wsum = float(wp.sum())
    if len(v) < 4 or wsum <= 1e-12:
        return float(wp @ v / max(wsum, 1e-12))
    tm = weighted_trimmed_mean(v, wp, trim=trim)
    mad = weighted_trimmed_mean(np.abs(v - tm), wp, trim=0.05)
    eff_delta = max(delta, 1.8 * mad)
    mu = tm
    for _ in range(4):
        r = np.abs(v - mu)
        hw = np.where(r <= eff_delta, 1.0, eff_delta / np.maximum(r, 1e-12))
        ww = wp * hw
        mu = float(ww @ v / ww.sum())
    return (1.0 - trim_blend) * mu + trim_blend * tm


def destress_series(t, c, redeem_series, purchase_ref):
    """Strictly causal quarter-end workday destressing for a Redeem flow series."""
    y = redeem_series.astype(float).copy()
    turn = np.log(y.clip(1.0) / t.yBalance.to_numpy(float).clip(1.0))
    quarter = c.is_quarter_end_month.to_numpy()
    eligible = c.eval_slice.eq("normal_workday").to_numpy()
    pre = eligible & (t.index < MATURE)
    odds = pd.Series(np.log(y.clip(1.0) / purchase_ref.clip(1.0)), index=t.index)
    months = odds[pre].groupby(t.index[pre].to_period("M")).median()
    contrasts = [
        months[m] - 0.5 * (months[m - 1] + months[m + 1])
        for m in months.index
        if m.month % 3 == 0 and (m - 1) in months and (m + 1) in months
    ]
    prior = float(np.clip(np.median(contrasts), 0.0, 0.35)) if contrasts else 0.0
    mature_quarter = quarter & (t.index >= MATURE)
    peers = eligible & ~quarter & (t.index >= MATURE)
    dow = c.dow.to_numpy()
    for month in np.unique(t.index.month[mature_quarter]):
        block = mature_quarter & (t.index.month == month)
        mid_date = t.index[block][len(t.index[block]) // 2]
        near = peers & (np.abs((t.index - mid_date).days) <= 60)
        ref = np.array([
            np.median(turn[near & (dow == d)]) if (near & (dow == d)).any() else 0.0
            for d in range(7)
        ])
        for half_mask in (c.dom.le(15).to_numpy(), c.dom.gt(15).to_numpy()):
            use = block & eligible & half_mask & (ref[dow] != 0.0)
            pressure = prior
            if near.sum() >= 10 and use.any():
                observed = float(np.clip(np.median(turn[use] - ref[dow[use]]), 0.0, 0.75))
                pressure = (observed * use.sum() + 4.0 * prior) / (use.sum() + 4.0)
            y[block & c.work.to_numpy() & half_mask] *= np.exp(-pressure)
    return y


def destress(t, c, capped):
    """De-stress observed quarter-end workdays on the aggregate capped series."""
    y = capped.copy()
    y[:, 1] = destress_series(t, c, capped[:, 1], capped[:, 0])
    return y


def week_path(c, factors):
    """Geometric weekend/workday mapping for closures and compensating workdays."""
    path = factors[c.dow].copy()
    off = np.exp(np.log(factors[5:]).mean(axis=0))
    work = np.exp(np.log(factors[:5]).mean(axis=0))
    path[c.holiday] = (off ** 0.85) * (path[c.holiday] ** 0.15)
    path[c.makeup | c.post] = work
    return path


def event_factors_log(event_x, er, we, weekly):
    """Unbiased log-ratio joint event ridge (clean 9-column R6 specification)."""
    work = weekly[:5].mean(axis=0)
    off = weekly[5:].mean(axis=0)
    prior = np.ones((event_x.shape[1], 2))
    prior[3] = (off / work) ** 0.40
    prior[4] = np.clip((work / off) ** 0.50, 1.08, 1.35)
    penalty = (3.0, 1.0, 3.0, 6.0, 9.0, 3.0, 6.0, 3.0, 3.0)
    hist = event_x[:len(er)]
    center = np.log(prior)
    coef = center + ridge(hist, np.log(er) - hist @ center, we, penalty)
    coef[4] = np.clip(coef[4], 0.025, 0.34)
    return np.clip(np.exp(event_x @ coef), 0.40, 1.75)


def seasonality(t, c, cap, half, *, mode):
    """Decoupled DOW + log-ratio DOM + log-ratio event estimation.

    - ``mode == "pf_log"``: Exposure-weighted PF DOW & exposure-weighted log-ratio DOM,
      paired with clean log-ratio event ridge (fixing R6 PF's linear-link holiday crash).
    - ``mode == "eb_huber"``: Smooth symmetric Huber-robust / weighted-trimmed-mean DOW
      with clean log-ratio DOM and event ridge.
    """
    pf = mode == "pf_log"
    n = len(t)
    age = (t.index[-1] - t.index).days.to_numpy()
    ordinary = c.eval_slice.str.startswith("normal").to_numpy() & ~c.pre2.to_numpy()
    use = ordinary[:n]
    regime = np.where(t.index >= "2014-04-01", 1.0, np.where(t.index >= MATURE, 0.50, 0.12))
    wd = np.exp2(-age / half) * regime * use
    wm = np.exp2(-age / 210.0) * regime * use
    we = np.exp2(-age / 360.0)

    dom, dow = c.dom.to_numpy() - 1, c.dow.to_numpy()
    phase = 2.0 * np.pi * dom / c.index.days_in_month.to_numpy()
    redeem_x = np.column_stack([
        dom == 0, dom <= 1, np.clip((dom - 22.0) / 7.0, 0.0, 1.0), dom >= 27,
        np.sin(phase), np.cos(phase), np.sin(2.0 * phase), np.cos(2.0 * phase),
    ])
    purchase_x = np.column_stack([c.exact, c.shift_pre, c.shift_post, dom <= 1, dom >= 27])
    weekend = dow >= 5
    event_x = np.column_stack([
        c.holiday & c.holiday_len.lt(7), c.holiday_len.ge(7), c.holiday & ~weekend,
        c.makeup, c.post, c.pre1, c.long1, c.pre2, c.long2,
    ]).astype(float)

    we[(c.index[:n].month == 1) & c.makeup.to_numpy()[:n]] = 0.0
    we *= np.where(t.index >= MATURE, 1.0, 0.55)
    we /= np.maximum(1.0, c.holiday_len.to_numpy()[:n])

    role = np.where(ordinary, 1.0, 0.25)
    role[c.pre1] = 0.0
    month = np.ones((len(c), 2))
    event = np.ones_like(month)
    week = np.ones_like(month)
    local = rolling_level(cap, use)
    level = local.copy()

    for _ in range(4):
        exposure = level * month[:n] * event[:n]
        ratio = np.clip(cap / exposure, 0.30, 2.60)
        factors = np.empty((7, 2))
        for d in range(7):
            w = wd * (dow[:n] == d)
            if pf:
                factors[d] = (w @ (ratio * exposure)) / np.clip(w @ exposure, 1.0, None)
            else:
                for side in range(2):
                    factors[d, side] = np.exp(huber_dow_log(np.log(ratio[:, side]), w))

        shared = np.sqrt(factors.prod(axis=1))[:, None]
        factors = 0.60 * factors + 0.40 * shared if pf else (factors ** 0.60) * (shared ** 0.40)
        for group in (slice(0, 5), slice(5, 7)):
            peers = np.mean(factors[group], axis=0)
            factors[group] = 0.78 * factors[group] + 0.22 * peers
        factors /= np.exp(np.log(factors).mean(axis=0))
        week = week_path(c, factors)

        exposure = level * week[:n]
        r = np.clip(cap / exposure, 0.40, 1.90)
        for side, x in enumerate((purchase_x, redeem_x)):
            weight = wm * exposure[:, side] / np.average(exposure[:, side], weights=wm) if pf else wm
            xc = x - np.average(x[:n], axis=0, weights=weight)
            coef = ridge(xc[:n], np.log(r[:, side]), weight, 4.0 if side else 3.0)
            smooth = xc @ coef
            if side == 0:
                base = np.exp(smooth[:n])
                resid = np.log(np.clip(r[:, 0] / base, 0.55, 1.65))
                sw = weight * base if pf else weight
                mass = np.bincount(dom[:n], weights=sw, minlength=31)
                total = np.bincount(dom[:n], weights=sw * resid, minlength=31)
                kernel = [0.23, 0.54, 0.23]
                prior = np.convolve(total, kernel, "same") / (np.convolve(mass, kernel, "same") + 1.0)
                exact = (total + 2.0 * prior) / (mass + 2.0)
                effect = np.exp(smooth) * np.exp(exact[dom])
            else:
                effect = np.exp(smooth)
            atten = role if side == 0 else np.where(c.holiday, 0.30, 1.0)
            month[:, side] = np.clip(effect, 0.65, 1.50) ** (0.78 * atten)

        er = np.clip(cap / (level * week[:n] * month[:n]), 0.30, 2.25)
        event = event_factors_log(event_x, er, we, factors)
        event[c.pre1, 0] = np.minimum(event[c.pre1, 0], 0.88)
        event[c.pre1, 1] = np.maximum(event[c.pre1, 1], 0.94)
        event[c.pre2, 0] = np.maximum(event[c.pre2, 0], 1.00)
        level = 0.45 * rolling_level(cap / (week[:n] * month[:n]), use) + 0.55 * local
    return week, month * event, factors, ordinary


def whale(t, c, use):
    n = len(t)
    ratio = t[TARGETS].to_numpy(float) / t[CAPS].to_numpy(float)
    valid = use[:n] & (t.index >= max(t.index[-1] - 84 * DAY, MATURE))
    if not valid.any():
        valid = use[:n]

    def typical(mask):
        r = ratio[mask]
        return 0.65 * np.median(r, axis=0) + 0.35 * np.clip(r, *np.quantile(r, [0.10, 0.90], axis=0)).mean(axis=0)

    pooled = typical(valid)
    path = np.tile(pooled, (len(c), 1))
    for flag in (c.work.to_numpy(), ~c.work.to_numpy()):
        take = valid & flag[:n]
        if take.any():
            path[flag] = (take.sum() * typical(take) + 4.0 * pooled) / (take.sum() + 4.0)
    for day in range(7):
        flag = c.dow.eq(day).to_numpy() & use
        take = valid & flag[:n]
        if take.any():
            path[flag] += take.sum() / (take.sum() + 5.0) * (typical(take) - path[flag])
    return path


def levels_log(log_values, age, valid):
    """Strictly symmetric-quantile (0.46, 0.50, 0.54) multi-window log-level estimator."""
    estimates = []
    for days in WINDOWS:
        block = log_values[valid & (age < days)]
        if not len(block):
            block = log_values[valid][-days:]
        quant = np.quantile(block, QUANTILES, axis=0)
        center = np.clip(block, *np.quantile(block, [0.12, 0.88], axis=0)).mean(axis=0)
        estimates.append(0.75 * quant + 0.25 * center)
    return np.exp(np.average(estimates, weights=MASSES, axis=0))


def stationary_macro_path(t, h):
    """Strictly causal, stationary macro/liquidity spreads bounded and decaying over h=1..30.

    Four equilibrium signals (all strictly <= cutoff_date):
    1. Yield spread ``mfd_7daily_yield - Interest_1_M`` vs trailing 63d causal median.
    2. Shibor term slope ``Interest_1_W - Interest_3_M`` vs trailing 63d causal median.
    3. Detrended ``active_users`` short-vs-medium log-ratio.
    4. Opening balance ``yBalance`` short-vs-medium log-ratio.
    """
    spread = (t.mfd_7daily_yield - t.Interest_1_M).dropna().tail(63)
    if len(spread) >= 14:
        sc = max(float(spread.std(ddof=1)), 0.50)
        spread_z = float(np.clip((spread.tail(7).mean() - spread.median()) / sc, -1.5, 1.5))
    else:
        spread_z = 0.0

    slope = (t.Interest_1_W - t.Interest_3_M).dropna().tail(63)
    if len(slope) >= 14:
        sc = max(float(slope.std(ddof=1)), 0.50)
        slope_z = float(np.clip((slope.tail(7).mean() - slope.median()) / sc, -1.5, 1.5))
    else:
        slope_z = 0.0

    au = t.active_users.dropna().to_numpy(float)
    if len(au) >= 56:
        au_short = np.log(au[-7:].mean() / max(au[-28:].mean(), 1.0))
        au_base = 0.5 * np.log(au[-28:].mean() / max(au[-56:].mean(), 1.0))
        au_lr = float(np.clip(au_short - au_base, -0.06, 0.06))
    elif len(au) >= 28:
        au_lr = float(np.clip(np.log(au[-7:].mean() / max(au[-28:].mean(), 1.0)), -0.06, 0.06))
    else:
        au_lr = 0.0

    yb = t.yBalance.dropna().to_numpy(float)
    yb_lr = float(np.clip(np.log(yb[-7:].mean() / max(yb[-28:].mean(), 1.0)), -0.06, 0.06)) if len(yb) >= 28 else 0.0

    maturity = float(np.clip(((t.index[-1] - MATURE).days - 14.0) / 35.0, 0.0, 1.0))
    delta = np.array([
        -0.008 * spread_z + 0.006 * slope_z + 0.10 * au_lr - 0.06 * yb_lr,
        -0.005 * spread_z - 0.003 * slope_z - 0.08 * au_lr + 0.04 * yb_lr,
    ]) * maturity
    decay = np.exp2(-np.arange(1, h + 1)[:, None] / 18.0)
    return np.exp(decay * np.clip(delta, -0.020, 0.020))


def _channel_dow_path(t, c, ch_dow_src, monthly_event_col, ordinary, age, half, we_shrink):
    """Estimate a single channel's clean Huber-robust DOW path."""
    n = len(t)
    dow = c.dow.to_numpy()
    use = ordinary[:n]
    regime = np.where(t.index >= "2014-04-01", 1.0, np.where(t.index >= MATURE, 0.50, 0.12))
    wd = np.exp2(-age / half) * regime * use
    me_hist = monthly_event_col[:n]
    loc0 = rolling_level(ch_dow_src[:, None], use)[:, 0]
    loc = loc0.copy()
    f = np.ones(7)
    for _ in range(3):
        exp_ch = loc * me_hist
        lr = np.log(np.clip(ch_dow_src / exp_ch, 0.30, 2.60))
        for d in range(7):
            f[d] = np.exp(huber_dow_log(lr, wd * (dow[:n] == d)))
        wk_p = np.mean(f[:5])
        f[:5] = 0.80 * f[:5] + 0.20 * wk_p
        we_p = np.mean(f[5:])
        f[5:] = (1.0 - we_shrink) * f[5:] + we_shrink * we_p
        f /= np.exp(np.log(f).mean())
        wk_tmp = week_path(c, f[:, None])[:, 0]
        loc = 0.55 * rolling_level((ch_dow_src / (wk_tmp[:n] * me_hist))[:, None], use)[:, 0] + 0.45 * loc0
    return week_path(c, f[:, None])[:, 0]


def channel_decompose_symmetric(t, c, cap, monthly_event, ordinary, age, valid, half):
    """Clean symmetric-quantile 2-channel Purchase & 2-channel Redeem DOW decomposition.

    - Purchase: ``purchase_bank`` vs ``purchase_bal + share_amt`` (whale >200k excess resides
      overwhelmingly in ``purchase_bal`` due to 2014 bank-card limits, so ``bal_cap`` is
      whale-stabilized cleanly without polluting ``purchase_bank``).
    - Redeem: ``tftocard`` vs ``retail = consume + tftobal`` (whale >200k excess resides
      almost exclusively in ``tftocard``; both channels are independently causally destressed
      so June bank-card pressure is fully removed without shifting retail).
    """
    n = len(t)
    bal_scale = np.clip(t.tBalance.iat[-1] / t.yBalance.to_numpy(float).clip(1.0), 0.5, 2.0)

    # 2-channel Purchase (bank vs bal+share)
    cap_p = cap[:, 0].clip(1.0)
    bank_raw = t.purchase_bank_amt.to_numpy(float).clip(1.0)
    bal_raw = (t.purchase_bal_amt + t.share_amt).to_numpy(float).clip(1.0)
    bal_cap = np.maximum(cap_p - bank_raw, 0.25 * bal_raw)
    wk_bk = _channel_dow_path(t, c, bank_raw, monthly_event[:, 0], ordinary, age, half, we_shrink=0.22)
    wk_bl = _channel_dow_path(t, c, bal_cap, monthly_event[:, 0], ordinary, age, half, we_shrink=0.22)

    bal_wr = bal_raw / bal_cap
    bal_valid = valid & (t.index >= max(t.index[-1] - 84 * DAY, MATURE))
    if not bal_valid.any():
        bal_valid = valid
    bal_restore = float(np.median(bal_wr[bal_valid]))
    bal_innov = np.clip(bal_wr / bal_restore, 0.70, 1.35)
    adj_bk = bank_raw / (wk_bk[:n] * monthly_event[:n, 0])
    adj_bl = (bal_cap / (wk_bl[:n] * monthly_event[:n, 0])) * bal_innov
    l_bk = levels_log(np.log(adj_bk[:, None]), age, valid)[:, 0]
    l_bl = levels_log(np.log(adj_bl[:, None]), age, valid)[:, 0] * bal_restore
    p_ch = (
        l_bk[:, None] * (wk_bk[n:] * monthly_event[n:, 0])[None, :]
        + l_bl[:, None] * (wk_bl[n:] * monthly_event[n:, 0])[None, :]
    )

    # 2-channel Redeem (tftocard vs retail = consume + tftobal)
    cap_r = cap[:, 1].clip(1.0)
    retail = (t.consume_amt + t.tftobal_amt).to_numpy(float).clip(1.0)
    card_raw = t.tftocard_amt.to_numpy(float).clip(1.0)
    card_cap = np.maximum(cap_r - retail, 0.25 * card_raw)
    card_lv = destress_series(t, c.iloc[:n], card_raw, cap_p)
    ret_lv = destress_series(t, c.iloc[:n], retail, cap_p)
    wk_cd = _channel_dow_path(t, c, card_cap, monthly_event[:, 1], ordinary, age, half, we_shrink=0.18)
    wk_rt = _channel_dow_path(t, c, retail, monthly_event[:, 1], ordinary, age, half, we_shrink=0.22)

    adj_cd = card_lv / (wk_cd[:n] * monthly_event[:n, 1]) * (bal_scale ** 0.40)
    adj_rt = ret_lv / (wk_rt[:n] * monthly_event[:n, 1]) * (bal_scale ** 0.25)
    l_cd = levels_log(np.log(adj_cd[:, None]), age, valid)[:, 0]
    l_rt = levels_log(np.log(adj_rt[:, None]), age, valid)[:, 0]
    r_ch = (
        l_cd[:, None] * (wk_cd[n:] * monthly_event[n:, 1])[None, :]
        + l_rt[:, None] * (wk_rt[n:] * monthly_event[n:, 1])[None, :]
    )
    return p_ch, r_ch


def candidates(t, future, mode, half):
    """Produce symmetric-quantile candidate paths and clean causal category4 lift."""
    n, h = len(t), len(future)
    c = pd.concat([calendar(t.index), calendar(future, future=True)])
    cap = t[CAPS].to_numpy(float)
    y = destress(t, c.iloc[:n], cap)
    week, monthly_event, _, ordinary = seasonality(t, c, cap, half, mode=mode)
    shape = week * monthly_event
    restore = whale(t, c, ordinary)
    age = (t.index[-1] - t.index).days.to_numpy()
    valid = ordinary[:n] & (t.index >= MATURE)
    if not valid.any():
        valid = ordinary[:n]
    raw = t[TARGETS].to_numpy(float)
    innovation = np.clip(raw / cap / restore[:n], 0.70, 1.35)
    adj = y / shape[:n] * innovation
    adj[:, 1] *= np.clip(t.tBalance.iat[-1] / t.yBalance.to_numpy(float).clip(1.0), 0.5, 2.0) ** 0.40
    lv = levels_log(np.log(adj), age, valid)
    projection = shape[n:] * restore[n:]
    pred = lv[:, None, :] * projection

    maturity = float(np.clip(((t.index[-1] - MATURE).days - 28.0) / 35.0, 0.0, 1.0))
    if mode == "eb_huber" and maturity > 0.0:
        p_ch, r_ch = channel_decompose_symmetric(t, c, cap, monthly_event, ordinary, age, valid, half)
        w_p, w_r = 0.40 * maturity, 0.50 * maturity
        pred[:, :, 0] = (pred[:, :, 0] ** (1.0 - w_p)) * (p_ch ** w_p)
        pred[:, :, 1] = (pred[:, :, 1] ** (1.0 - w_r)) * (r_ch ** w_r)

    # Reconcile direct funding with independently measured net subscriptions.
    net = t.total_purchase_amt.to_numpy(float) - t.total_redeem_amt.to_numpy(float) * y[:, 1] / cap[:, 1]
    net_est = np.average([net[-k:].mean() for k in (7, 21, 35)], weights=(0.50, 0.33, 0.17))
    net_est *= 14.0 * (-np.expm1(-h / 14.0)) / h
    recent = adj[valid & (age < 14), 0]
    previous = adj[valid & (age >= 14) & (age < 42), 0]
    if len(recent) >= 4 and len(previous) >= 4:
        trend = np.clip(np.median(recent) / np.median(previous), 0.72, 1.32)
        pred[:, :, 0] *= trend ** 0.50
    mean = pred.mean(axis=1)
    cash_days = (age >= 14) & (age < 60) & valid
    older = np.median(adj[cash_days, 1]) if cash_days.any() else lv[1, 1]
    cash_r = np.sqrt(mean[:, 1] * older * projection[:, 1].mean())
    p_cash = np.clip((cash_r + net_est) / mean[:, 0], 0.63, 1.45)
    pred[:, :, 0] *= p_cash[:, None] ** 0.48

    # Settled-balance acceleration impulse on ordinary workdays.
    stock = t.tBalance.to_numpy(float)
    last, mid, old = stock[-7:].mean(), stock[-21:-14].mean(), stock[-49:-42].mean()
    acceleration = np.log(last / mid) - 0.5 * np.log(mid / old)
    impulse = np.clip(acceleration, -0.09, 0.09) * maturity
    work = c.eval_slice.iloc[n:].eq("normal_workday").to_numpy()[:, None]
    pred *= np.exp(work * impulse * np.array([1.0, -0.55]))

    if mode == "pf_log":
        pred *= stationary_macro_path(t, h)[None, :, :]

    # Clean, continuity-audited incremental category4 Redeem lift (zero Purchase diff).
    retention = np.select([c.holiday, c.work], [0.73, 1.0], default=0.90)
    lift = np.zeros((len(QUANTILES), h))
    if gate_signal(t):
        retail_c4 = t.category4.to_numpy(float) / retention[:n]
        baseline = retail_c4[-98:-14].mean()
        gross = max(0.0, retail_c4[-7:].mean() - baseline)
        absorbed_days = np.maximum(0.0, retail_c4 - baseline) * (age < 14) * retention[:n]
        clean = adj.copy()
        clean[:, 1] *= np.clip(1.0 - absorbed_days / t.total_redeem_amt.to_numpy(float), 0.30, 1.0)
        embedded = (levels_log(np.log(adj), age, valid) - levels_log(np.log(clean), age, valid))[:, 1]
        embedded *= np.mean(projection[:, 1] / retention[n:])
        remainder = np.clip(0.80 * (gross - embedded), 0.0, 0.07 * t.total_redeem_amt.tail(56).mean())
        lift = remainder[:, None] * retention[n:]
    return pred, lift


def calibrated(t, dates, mode):
    """Full-history disjoint-fortnight inner calibration (NEVER excludes June)."""
    halves = (55.0,) if mode == "pf_log" else HALVES
    utility = np.zeros((len(halves), len(QUANTILES), 2))
    origins, residuals = [], []
    for end in pd.date_range(INNER_START, t.index[-1] - 14 * DAY, freq="14D"):
        val = t.loc[end + DAY:end + 14 * DAY]
        if len(val) != 14 or end not in t.index:
            continue
        origins.append(end.date().isoformat())
        for i, half in enumerate(halves):
            future = pd.date_range(end + DAY, periods=30)
            pred, lift = candidates(t.loc[:end], future, mode, half)
            pred[:, :, 1] += lift
            ratio = pred[:, :len(val)] / val[TARGETS].to_numpy(float)
            utility[i] += smooth_reward(ratio - 1.0).mean(axis=1)
            if half == 55.0:
                residuals.append(pd.DataFrame(ratio[1], index=val.index))

    prior_h = np.array([0.25, 0.50, 0.25]) if len(halves) == 3 else np.ones(1)
    prior = prior_h[:, None] * np.array([0.22, 0.56, 0.22])
    weight = prior[:, :, None] * np.exp((utility - utility.max(axis=(0, 1))) * 18.0 / (len(origins) + 2.0))
    weight /= weight.sum(axis=(0, 1))

    base, add = np.zeros((len(dates), 2)), np.zeros(len(dates))
    for w, half in zip(weight, halves, strict=True):
        pred, lift = candidates(t, dates, mode, half)
        base += np.sum(pred * w[:, None, :], axis=0)
        add += w[:, 1] @ lift

    adjustment = np.ones_like(base)
    if residuals:
        ratios = pd.concat(residuals)
        grid = np.linspace(-0.060, 0.060, 25)
        observed = ratios.to_numpy()

        def posterior(sample, prior_p):
            u = smooth_reward(np.exp(grid[:, None, None]) * sample - 1.0).sum(axis=1)
            u -= prior_p * (grid[:, None] / 0.06) ** 2
            prob = np.exp(2.0 * (u - u.max(axis=0)))
            return np.exp(grid @ prob / prob.sum(axis=0))

        global_scale = posterior(observed, 1.5)
        centered = np.concatenate([x.to_numpy() / x.median().to_numpy() for x in residuals])
        hc, fc = calendar(ratios.index), calendar(dates, future=True)
        offset = np.ones((7, 2))
        for dow in range(7):
            use = hc.dow.eq(dow) & hc.eval_slice.str.startswith("normal")
            if use.any():
                offset[dow] = posterior(centered[use], 0.65)
        offset /= np.exp(np.log(offset).mean(axis=0))
        adjustment *= global_scale ** 0.35
        normal = fc.eval_slice.str.startswith("normal")
        adjustment[normal] *= offset[fc.dow[normal]] ** 0.50
        base *= adjustment

    return base, add, dict(
        inner_origins=origins,
        dow_half_days=list(halves),
        quantiles=list(QUANTILES),
        weights=weight.tolist(),
        calibration_mean=adjustment.mean(axis=0).tolist(),
    )


@threadpool_limits.wrap(limits=1)
def forecast(train_df, future_df, cutoff_date, mode, *, gate=True):
    cutoff = pd.Timestamp(cutoff_date)
    date = pd.to_datetime(train_df.report_date)
    prefix = date <= cutoff
    t = train_df.loc[prefix].set_index(date[prefix]).sort_index()
    dates = pd.DatetimeIndex(pd.to_datetime(future_df.report_date))
    if (
        not len(t)
        or t.index[-1] != cutoff
        or not t.index.is_unique
        or not t.index.equals(pd.date_range(t.index[0], cutoff))
        or dates.empty
        or not dates.equals(pd.date_range(cutoff + DAY, periods=len(dates)))
    ):
        raise ValueError("Expected consecutive daily history and a fixed-origin future calendar")
    t = with_witnesses(t)
    base, add, audit = calibrated(t, dates, mode)
    if gate:
        base[:, 1] += add
    result = pd.DataFrame(base, columns=PRED)
    result.insert(0, "report_date", dates)
    result.attrs.update(audit, redeem_break_gate=gate_signal(t))
    return result


def r8_a1_clean_pf_macro_log_cn(train_df, future_df, cutoff_date):
    """Clean exposure-weighted PF in log-ratio DOM/event space + stationary causal macro spreads."""
    return forecast(train_df, future_df, cutoff_date, "pf_log")


def r8_a2_clean_eb_channel_dow_cn(train_df, future_df, cutoff_date):
    """Clean unbiased EB + Huber/trimmed DOW + symmetric-quantile 2-channel P & R decomposition."""
    return forecast(train_df, future_df, cutoff_date, "eb_huber")


MODELS = {fn.__name__: fn for fn in (r8_a1_clean_pf_macro_log_cn, r8_a2_clean_eb_channel_dow_cn)}
