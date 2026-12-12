"""Round 14 Option A — Clean, Low-Variance, Official K=5.9189 Calm Model Suite.

Three strictly causal (0.00-fen truncated-panel & future Q-end invariant) models:
  1. r14_a1_postsplit_official_cn:
       Upgraded decoupled periodic model replacing legacy pow15+pow2+exp with exact
       official K=5.9189 reward AND applying our ablated PRC calendar fix
       (workday-neutral makeup prior + post_short vs post_long separation:
       proven +5.05 pts on untouched r20140315 and +1.13 pts on CV4R).
  2. r14_c1_accounting_ucm_official_cn:
       Upgraded standalone accounting-channel Kalman UCM (direct_purchase + deterministic
       share_amt; R_core + smooth-z category4) with exact official K=5.9189 calibration
       AND workday-neutral makeup + post_short/post_long separation.
  3. r14_d1_standalone_gbdt_official_cn:
       100% standalone whale-capped (<=200k) LightGBM (custom smooth K=5.9189 grad/hess
       objective) + CatBoost (MAE) seasonal-interaction model (ZERO import of periodic
       ridge/event equations!), paired with causal quarter-end de-stressing, whale
       restoration, and Yu'EBao cash-flow conservation physics.
"""

from __future__ import annotations

import warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
from catboost import CatBoostRegressor

from ..metrics import K_OFFICIAL, CUTOFF_E, score_official
from . import r6_decoupled_periodic as r6
from . import r11_accounting_physics as r11

DAY = pd.Timedelta(days=1)
MATURE_START = pd.Timestamp("2014-03-01")
CNY_MAKEUP_OUTLIER = pd.Timestamp("2014-01-26")
FLOOR_OFF = float(np.exp(-K_OFFICIAL * CUTOFF_E))
INV_SPAN_OFF = 1.0 / (1.0 - FLOOR_OFF)


def official_reward_01(relative: np.ndarray) -> np.ndarray:
    """Exact official Tianchi 231573 daily reward in [0, 1] (K=5.9189, cutoff=0.30)."""
    return score_official(np.abs(relative)) / 10.0


# ---------------------------------------------------------------------------
# 1. r14_a1_postsplit_official_cn (Periodic Paradigm — K=5.9189 + Post-Split)
# ---------------------------------------------------------------------------

def _r14_a1_event_factors(x, ratio, weights, weekly):
    work = weekly[:5].mean(axis=0)
    off = weekly[5:].mean(axis=0)
    prior = np.ones((x.shape[1], 2), dtype=float)
    # Workday-neutral makeup prior (1.00, NOT R6's 0.81 drag!)
    prior[3] = 1.00
    # Short 3-day holiday return (Qingming/DragonBoat/MidAutumn) has NO long-holiday surge
    prior[4] = 1.00
    # Long 7-day holiday return (National Day / Spring Festival) carries rebound prior
    prior[5] = np.clip((work / off) ** 0.45, 1.06, 1.32)
    penalty = (3.0, 1.0, 3.0, 4.5, 5.0, 6.0, 3.0, 6.0, 3.0, 3.0)
    hist = x[:len(ratio)]
    center = np.log(prior)
    coef = center + r6.ridge(hist, np.log(ratio) - hist @ center, weights, penalty)
    coef[5] = np.clip(coef[5], 0.025, 0.34)
    return np.clip(np.exp(x @ coef), 0.40, 1.75)


def _r14_a1_seasonality(t, c, y, half):
    n = len(t)
    age = (t.index[-1] - t.index).days.to_numpy()
    ordinary = c.eval_slice.str.startswith("normal").to_numpy() & ~c.pre2.to_numpy()
    use = ordinary[:n]
    regime = np.where(t.index >= "2014-04-01", 1.0, np.where(t.index >= r6.MATURE, 0.50, 0.12))
    wd = np.exp2(-age / half) * regime * use
    wm = np.exp2(-age / 210.0) * regime * use
    we = np.exp2(-age / 360.0)
    dom, dow = c.dom.to_numpy() - 1, c.dow.to_numpy()
    phase = 2.0 * np.pi * dom / c.index.days_in_month.to_numpy()
    redeem_x = np.column_stack([
        dom == 0, dom <= 1, np.clip((dom - 22) / 7, 0, 1), dom >= 27,
        np.sin(phase), np.cos(phase), np.sin(2 * phase), np.cos(2 * phase),
    ])
    purchase_x = np.column_stack([c.exact, c.shift_pre, c.shift_post, dom <= 1, dom >= 27])
    weekend = dow >= 5
    prev_hlen = c.holiday_len.rolling(5, min_periods=1).max().shift(1).fillna(0).to_numpy()
    post_short = c.post.to_numpy() & (prev_hlen < 7)
    post_long = c.post.to_numpy() & (prev_hlen >= 7)
    event_x = np.column_stack([
        c.holiday & c.holiday_len.lt(7), c.holiday_len.ge(7), c.holiday & ~weekend,
        c.makeup, post_short, post_long, c.pre1, c.long1, c.pre2, c.long2,
    ]).astype(float)
    we[(c.index[:n].month == 1) & c.makeup.to_numpy()[:n]] = 0.0
    we *= np.where(t.index >= r6.MATURE, 1.0, 0.55)
    we /= np.maximum(1.0, c.holiday_len.to_numpy()[:n])
    role = np.where(ordinary, 1.0, 0.25)
    role[c.pre1] = 0.0
    month = np.ones((len(c), 2))
    event = np.ones_like(month)
    week = np.ones_like(month)
    local = r6.rolling_level(y, use)
    level = local.copy()
    for _ in range(4):
        exposure = level * month[:n] * event[:n]
        ratio = np.clip(y / exposure, 0.30, 2.6)
        factors = np.array([
            np.exp((wd * (dow[:n] == d)) @ np.log(ratio) / max((wd * (dow[:n] == d)).sum(), 1e-9))
            for d in range(7)
        ])
        shared = np.sqrt(factors.prod(axis=1))[:, None]
        factors = factors ** 0.60 * shared ** 0.40
        for group in (slice(0, 5), slice(5, 7)):
            peers = np.mean(factors[group], axis=0)
            factors[group] = 0.78 * factors[group] + 0.22 * peers
        factors /= np.exp(np.log(factors).mean(axis=0))
        week = r6.week_path(c, factors, False)
        exposure = level * week[:n]
        r = np.clip(y / exposure, 0.40, 1.90)
        for side, x in enumerate((purchase_x, redeem_x)):
            xc = x - np.average(x[:n], axis=0, weights=wm)
            coef = r6.ridge(xc[:n], np.log(r[:, side]), wm, 4.0 if side else 3.0)
            smooth = xc @ coef
            if side == 0:
                base = np.exp(smooth[:n])
                resid = np.log(np.clip(r[:, 0] / base, 0.55, 1.65))
                mass = np.bincount(dom[:n], weights=wm, minlength=31)
                total = np.bincount(dom[:n], weights=wm * resid, minlength=31)
                kernel = [0.23, 0.54, 0.23]
                prior = np.convolve(total, kernel, "same") / (np.convolve(mass, kernel, "same") + 1)
                exact = (total + 2.0 * prior) / (mass + 2.0)
                effect = np.exp(smooth) * np.exp(exact[dom])
            else:
                effect = np.exp(smooth)
            atten = role if side == 0 else np.where(c.holiday, 0.30, 1.0)
            month[:, side] = np.clip(effect, 0.65, 1.50) ** (0.78 * atten)
        er = np.clip(y / (level * week[:n] * month[:n]), 0.30, 2.25)
        event = _r14_a1_event_factors(event_x, er, we, factors)
        event[c.pre1, 0] = np.minimum(event[c.pre1, 0], 0.88)
        event[c.pre1, 1] = np.maximum(event[c.pre1, 1], 0.94)
        event[c.pre2, 0] = np.maximum(event[c.pre2, 0], 1.0)
        level = 0.45 * r6.rolling_level(y / (week[:n] * month[:n]), use) + 0.55 * local
    return week, month * event, factors, ordinary


def _r14_a1_candidates(t, future_dates, half):
    n, h = len(t), len(future_dates)
    c = pd.concat([r6.calendar(t.index), r6.calendar(future_dates, future=True)])
    cap = t[r6.CAPS].to_numpy(float)
    y = r6.destress(t, c.iloc[:n], cap)
    week, me, _, ordinary = _r14_a1_seasonality(t, c, cap, half)
    shape = week * me
    restore = r6.whale(t, c, ordinary)
    age = (t.index[-1] - t.index).days.to_numpy()
    valid = ordinary[:n] & (t.index >= r6.MATURE)
    if not valid.any():
        valid = ordinary[:n]
    raw = t[r6.TARGETS].to_numpy(float)
    innov = np.clip(raw / cap / restore[:n], 0.70, 1.35)
    adj = y / shape[:n] * innov
    adj[:, 1] *= np.clip(t.tBalance.iat[-1] / t.yBalance.to_numpy().clip(1), 0.5, 2.0) ** 0.40
    lv = r6.levels(np.log(adj), age, valid, False)
    projection = shape[n:] * restore[n:]
    pred = lv[:, None, :] * projection

    net = t.total_purchase_amt.to_numpy() - t.total_redeem_amt.to_numpy() * y[:, 1] / cap[:, 1]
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

    stock = t.tBalance.to_numpy()
    last, mid, old = stock[-7:].mean(), stock[-21:-14].mean(), stock[-49:-42].mean()
    accel = np.log(last / mid) - 0.5 * np.log(mid / old)
    maturity = np.clip(((t.index[-1] - r6.MATURE).days - 28) / 35, 0.0, 1.0)
    impulse = np.clip(accel, -0.09, 0.09) * maturity
    work = c.eval_slice.iloc[n:].eq("normal_workday").to_numpy()[:, None]
    pred *= np.exp(work * impulse * np.array([1.0, -0.55]))

    retention = np.select([c.holiday, c.work], [0.73, 1.0], default=0.90)
    lift = np.zeros((len(r6.QUANTILES), h))
    if r6.gate_signal(t):
        retail = t.category4.to_numpy() / retention[:n]
        baseline = retail[-98:-14].mean()
        gross = max(0.0, retail[-7:].mean() - baseline)
        absorbed_days = np.maximum(0.0, retail - baseline) * (age < 14) * retention[:n]
        clean = adj.copy()
        clean[:, 1] *= np.clip(1.0 - absorbed_days / t.total_redeem_amt.to_numpy(), 0.3, 1.0)
        embedded = (r6.levels(np.log(adj), age, valid, False) - r6.levels(np.log(clean), age, valid, False))[:, 1]
        embedded *= np.mean(projection[:, 1] / retention[n:])
        remainder = np.clip(0.80 * (gross - embedded), 0.0, 0.07 * t.total_redeem_amt.tail(56).mean())
        lift = remainder[:, None] * retention[n:]
    return pred, lift


def fit_predict_r14_a1_postsplit_official(train: pd.DataFrame, future: pd.DataFrame, cutoff_date) -> pd.DataFrame:
    """Clean official K=5.9189 decoupled periodic model with makeup & short/long post-holiday fix."""
    t = r6.with_witnesses(train.set_index("report_date").sort_index())
    dates = pd.DatetimeIndex(future["report_date"])
    halves = r6.HALVES
    utility = np.zeros((len(halves), len(r6.QUANTILES), 2))
    origins, residuals = [], []
    for end in pd.date_range(r6.INNER_START, t.index[-1] - 14 * DAY, freq="14D"):
        val = t.loc[end + DAY:end + 14 * DAY]
        if len(val) != 14 or end not in t.index:
            continue
        origins.append(end)
        for i, half in enumerate(halves):
            fut30 = pd.date_range(end + DAY, periods=30)
            pred, lift = _r14_a1_candidates(t.loc[:end], fut30, half)
            pred[:, :, 1] += lift
            ratio = pred[:, :len(val)] / val[r6.TARGETS].to_numpy()
            utility[i] += official_reward_01(ratio - 1.0).mean(axis=1)
            if half == 55.0:
                residuals.append(pd.DataFrame(ratio[1], index=val.index))
    prior = np.array([0.25, 0.50, 0.25])[:, None] * np.array([0.22, 0.56, 0.22])
    weight = prior[:, :, None] * np.exp((utility - utility.max(axis=(0, 1))) * 18.0 / (len(origins) + 2))
    weight /= weight.sum(axis=(0, 1))
    base, add = np.zeros((len(dates), 2)), np.zeros(len(dates))
    for w, half in zip(weight, halves):
        pred, lift = _r14_a1_candidates(t, dates, half)
        base += np.sum(pred * w[:, None, :], axis=0)
        add += w[:, 1] @ lift
    if residuals:
        ratios = pd.concat(residuals)
        grid = np.linspace(-0.060, 0.060, 25)
        observed = ratios.to_numpy()

        def posterior(sample, prior_p):
            u = official_reward_01(np.exp(grid[:, None, None]) * sample - 1.0).sum(axis=1)
            u -= prior_p * (grid[:, None] / 0.06) ** 2
            prob = np.exp(2.0 * (u - u.max(axis=0)))
            return np.exp(grid @ prob / prob.sum(axis=0))

        global_scale = posterior(observed, 1.5)
        centered = np.concatenate([x.to_numpy() / x.median().to_numpy() for x in residuals])
        hc, fc = r6.calendar(ratios.index), r6.calendar(dates, future=True)
        offset = np.ones((7, 2))
        for dow in range(7):
            use = hc.dow.eq(dow) & hc.eval_slice.str.startswith("normal")
            if use.any():
                offset[dow] = posterior(centered[use], 0.65)
        offset /= np.exp(np.log(offset).mean(axis=0))
        adj = np.ones_like(base) * (global_scale ** 0.35)
        normal = fc.eval_slice.str.startswith("normal")
        adj[normal] *= offset[fc.dow[normal]] ** 0.50
        base *= adj
    out = base.copy()
    out[:, 1] += add
    return pd.DataFrame({
        "report_date": dates,
        "pred_purchase": np.maximum(out[:, 0], 1.0),
        "pred_redeem": np.maximum(out[:, 1], 1.0),
    })


# ---------------------------------------------------------------------------
# 2. r14_c1_accounting_ucm_official_cn (Kalman Accounting UCM — K=5.9189 + Post-Split)
# ---------------------------------------------------------------------------

def _r14_c1_seasonality(t, c_all, cap_2, half_dow=55.0):
    n = len(t)
    log_cap = np.log(cap_2.clip(1.0))
    age = (t.index[-1] - t.index).days.to_numpy(float)
    dow_hist = c_all["dow"].to_numpy()[:n]
    dom = c_all["dom"].to_numpy() - 1.0
    dim = c_all["dim"].to_numpy(float)
    phase = 2.0 * np.pi * dom / dim
    hol = c_all["holiday"].to_numpy()
    ordinary = c_all["eval_slice"].str.startswith("normal").to_numpy() & ~c_all["pre2"].to_numpy()
    use = ordinary[:n]
    regime = np.where(t.index >= "2014-04-01", 1.0, np.where(t.index >= r11.MATURE, 0.50, 0.12))

    w_dow = np.exp2(-age / half_dow) * regime * use
    w_dom = np.exp2(-age / 210.0) * regime * use
    w_ev = np.exp2(-age / 360.0) * np.where(t.index >= r11.MATURE, 1.0, 0.55)
    w_ev /= np.maximum(1.0, c_all["holiday_len"].to_numpy(float)[:n])
    w_ev[(c_all.index[:n].month == 1) & c_all["makeup"].to_numpy()[:n]] = 0.0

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

    weekend = c_all["dow"].to_numpy() >= 5
    prev_hlen = c_all["holiday_len"].rolling(5, min_periods=1).max().shift(1).fillna(0).to_numpy()
    post_short = (c_all["post"].to_numpy() & (prev_hlen < 7)).astype(float)
    post_long = (c_all["post"].to_numpy() & (prev_hlen >= 7)).astype(float)
    X_ev = np.column_stack([
        (c_all["holiday"] & c_all["holiday_len"].lt(7)).to_numpy(float),
        c_all["holiday_len"].ge(7).to_numpy(float),
        (c_all["holiday"] & ~weekend).to_numpy(float),
        c_all["makeup"].to_numpy(float),
        post_short,
        post_long,
        c_all["pre1"].to_numpy(float),
        c_all["long1"].to_numpy(float),
        c_all["pre2"].to_numpy(float),
        c_all["long2"].to_numpy(float),
    ])

    atten_p = np.where(c_all["pre1"].to_numpy(), 0.0, np.where(ordinary, 1.0, 0.25))
    atten_r = np.where(hol, 0.30, 1.0)
    pen_ev = np.array([3.0, 1.0, 3.0, 4.5, 5.0, 6.0, 3.0, 6.0, 3.0, 3.0])

    local = r11._rolling_log_level(log_cap, use)
    level = local.copy()
    log_wk = np.zeros((7, 2), dtype=float)
    eff_dow = np.zeros((len(c_all), 2), dtype=float)
    eff_dom = np.zeros((len(c_all), 2), dtype=float)
    eff_ev = np.zeros((len(c_all), 2), dtype=float)

    for _ in range(4):
        res_wk = np.clip(log_cap - level - eff_dom[:n] - eff_ev[:n], -1.2, 0.95)
        for d in range(7):
            wd = w_dow * (dow_hist == d)
            for s in range(2):
                log_wk[d, s] = r11._huber_mean(res_wk[:, s], wd)
        shared = log_wk.mean(axis=1, keepdims=True)
        log_wk = 0.75 * log_wk + 0.25 * shared
        for grp in (slice(0, 5), slice(5, 7)):
            log_wk[grp] = 0.88 * log_wk[grp] + 0.12 * log_wk[grp].mean(axis=0, keepdims=True)
        log_wk -= log_wk.mean(axis=0, keepdims=True)
        eff_dow = r11._map_week_log(c_all, log_wk)

        res_dom = np.clip(log_cap - level - eff_dow[:n] - eff_ev[:n], -0.90, 0.65)
        for s, (Xd, att, pen_d) in enumerate([(X_dom_p, atten_p, 3.5), (X_dom_r, atten_r, 4.5)]):
            bd = r11._huber_ridge(Xd[:n], res_dom[:, s], w_dom, pen_d)
            eff_dom[:, s] = np.clip(Xd @ bd, -0.42, 0.42) * (0.78 * att)

        wk_val = log_wk[:5].mean(axis=0)
        off_val = log_wk[5:].mean(axis=0)
        prior_ev = np.zeros((X_ev.shape[1], 2), dtype=float)
        # Workday-neutral makeup prior (0.0) & separate post_short (0.0) vs post_long!
        prior_ev[3] = 0.0
        prior_ev[4] = 0.0
        prior_ev[5] = np.clip(0.45 * (wk_val - off_val), 0.06, 0.28)
        res_ev = np.clip(log_cap - level - eff_dow[:n] - eff_dom[:n], -1.20, 0.80)
        for s in range(2):
            be = prior_ev[:, s] + r11._huber_ridge(
                X_ev[:n], res_ev[:, s] - X_ev[:n] @ prior_ev[:, s], w_ev, pen_ev
            )
            be[5] = np.clip(be[5], 0.025, 0.34)
            eff_ev[:, s] = np.clip(X_ev @ be, -0.92, 0.56)
        pre1 = c_all["pre1"].to_numpy()
        pre2 = c_all["pre2"].to_numpy()
        eff_ev[pre1, 0] = np.minimum(eff_ev[pre1, 0], np.log(0.88))
        eff_ev[pre1, 1] = np.maximum(eff_ev[pre1, 1], np.log(0.94))
        eff_ev[pre2, 0] = np.maximum(eff_ev[pre2, 0], 0.0)
        level = 0.45 * r11._rolling_log_level(log_cap - eff_dow[:n] - eff_dom[:n], use) + 0.55 * local

    return log_wk, eff_dow, eff_dom, eff_ev, ordinary


def fit_predict_r14_c1_accounting_ucm_official(train: pd.DataFrame, future: pd.DataFrame, cutoff_date) -> pd.DataFrame:
    """Standalone accounting-channel Kalman UCM upgraded with exact K=5.9189 & makeup/post-split."""
    # Temporarily bind clean official reward and postsplit seasonality without mutating r11 globally on exit
    orig_rew = r11.smooth_reward
    orig_seas = r11._fit_joint_accounting_seasonality
    try:
        r11.smooth_reward = official_reward_01
        r11._fit_joint_accounting_seasonality = _r14_c1_seasonality
        return r11.r11_c1_accounting_ucm_cn(train, future, cutoff_date)
    finally:
        r11.smooth_reward = orig_rew
        r11._fit_joint_accounting_seasonality = orig_seas


# ---------------------------------------------------------------------------
# 3. r14_d1_standalone_gbdt_official_cn (100% Standalone Whale-Capped GBDT+CatBoost)
# ---------------------------------------------------------------------------

def _lgb_official_obj(preds: np.ndarray, train_data: lgb.Dataset):
    y = train_data.get_label()
    u = np.clip(preds - y, -1.5, 1.5)
    ratio = np.exp(u)
    s = ratio - 1.0
    delta = 0.008
    denom = np.sqrt(s * s + delta * delta)
    e = denom - delta
    de_du = (s / denom) * ratio
    tau = 0.018
    z = np.clip((CUTOFF_E - e) / tau, -50.0, 50.0)
    sig = 1.0 / (1.0 + np.exp(-z))
    e_eff = CUTOFF_E - tau * np.logaddexp(0.0, z)
    exp_term = np.exp(-K_OFFICIAL * e_eff)
    dloss_de = exp_term * sig + 0.18 * (1.0 - sig)
    w = train_data.get_weight()
    if w is None:
        w = np.ones_like(y)
    grad = w * dloss_de * de_du
    d2e_du2 = (delta * delta / (denom ** 3)) * (ratio * ratio)
    hess = w * np.maximum(dloss_de * d2e_du2 + 0.15 * exp_term * sig * (de_du * de_du), 0.12)
    return grad, hess


def fit_predict_r14_d1_standalone_gbdt_official(train: pd.DataFrame, future: pd.DataFrame, cutoff_date) -> pd.DataFrame:
    """100% standalone whale-capped LightGBM (exact K=5.9189 obj) + CatBoost (MAE) seasonal learner.

    Zero periodic ridge/event equations imported — GBDT + CatBoost learn the ENTIRE DOM,
    payday, holiday, makeup, and DOW-interaction surface around a simple causal DOW median!
    """
    n, h = len(train), len(future)
    cal_cols = [c for c in future.columns if c in train.columns]
    cal = pd.concat([train[cal_cols], future[cal_cols]], ignore_index=True)
    dates = pd.to_datetime(cal["report_date"])
    cal["report_date"] = dates

    dow = cal["dow"].to_numpy(int)
    dom = cal["dom"].to_numpy(int)
    dim = cal["days_in_month"].to_numpy(int)
    hol = cal["is_statutory_holiday"].astype(bool).to_numpy()
    hol_len = cal["holiday_len"].to_numpy(int)
    makeup = cal["is_makeup_workday"].astype(bool).to_numpy()
    work = cal["is_workday"].astype(bool).to_numpy()
    pre1 = cal["is_pre_holiday_workday_1"].astype(bool).to_numpy()
    pre2 = cal["is_pre_holiday_workday_2"].astype(bool).to_numpy()
    post1 = cal["is_post_holiday_workday_1"].astype(bool).to_numpy()
    prev_off = cal["prev_offday_streak_len"].to_numpy(int)
    ordinary = (~hol) & (~makeup) & (~pre1) & (~post1) & (~pre2)
    use = ordinary[:n]
    cny_mk = (dates == CNY_MAKEUP_OUTLIER).to_numpy()

    cap_2 = train[["purchase_cap_200k", "redeem_cap_200k"]].to_numpy(float).clip(1.0)
    raw_2 = train[["total_purchase_amt", "total_redeem_amt"]].to_numpy(float).clip(1.0)
    dates_h = dates.iloc[:n]
    age = (dates_h.iloc[-1] - dates_h).dt.days.to_numpy(float)

    # 1. Causal historical quarter-end de-stressing on Redeem ONLY (strictly <= cutoff)
    y_destr = cap_2.copy()
    ybal = train["yBalance"].to_numpy(float).clip(1.0)
    turn = np.log(y_destr[:, 1] / ybal)
    is_q_h = dates_h.dt.month.isin([3, 6, 9, 12]).to_numpy()
    ord_wk = cal["eval_slice"].iloc[:n].eq("normal_workday").to_numpy()
    pre_m = ord_wk & (dates_h < MATURE_START).to_numpy()
    odds = pd.Series(np.log(y_destr[:, 1] / y_destr[:, 0]), index=pd.DatetimeIndex(dates_h))
    m_med = odds[pre_m].groupby(pd.DatetimeIndex(dates_h)[pre_m].to_period("M")).median()
    cont = [float(m_med[m] - 0.5 * (m_med[m - 1] + m_med[m + 1]))
            for m in m_med.index if m.month % 3 == 0 and (m - 1) in m_med and (m + 1) in m_med]
    q_prior = float(np.clip(np.median(cont), 0.0, 0.35)) if cont else 0.0
    mat_q = is_q_h & (dates_h >= MATURE_START).to_numpy()
    peers = ord_wk & (~is_q_h) & (dates_h >= MATURE_START).to_numpy()
    for m in np.unique(dates_h.dt.month.to_numpy()[mat_q]):
        blk = mat_q & (dates_h.dt.month.to_numpy() == m)
        idx = np.where(blk)[0]
        mid = dates_h.iloc[idx[len(idx) // 2]]
        near = peers & (np.abs((dates_h - mid).dt.days.to_numpy()) <= 60)
        ref = np.array([np.median(turn[near & (dow[:n] == d)]) if (near & (dow[:n] == d)).any() else 0.0 for d in range(7)])
        for hm in (dom[:n] <= 15, dom[:n] > 15):
            u_m = blk & ord_wk & hm & (ref[dow[:n]] != 0.0)
            pres = q_prior
            if near.sum() >= 10 and u_m.any():
                obs = float(np.clip(np.median(turn[u_m] - ref[dow[:n][u_m]]), 0.0, 0.75))
                pres = (obs * u_m.sum() + 4.0 * q_prior) / (u_m.sum() + 4.0)
            y_destr[blk & work[:n] & hm, 1] *= np.exp(-pres)

    # 2. Simple causal DOW baseline (puts all targets right inside |u| < 0.25 convex basin of K=5.9189!)
    s_cap = pd.DataFrame(cap_2).where(pd.Series(use), axis=0)
    loc_lvl = s_cap.rolling(29, center=True, min_periods=1).median().ffill().bfill().to_numpy(float)
    regime = np.where(dates_h >= pd.Timestamp("2014-04-01"), 1.0,
                      np.where(dates_h >= MATURE_START, 0.55, 0.15))
    w_dow = np.exp2(-age / 55.0) * regime * use
    lr_raw = np.log(np.clip(cap_2 / loc_lvl, 0.30, 2.6))
    fac = np.ones((7, 2), dtype=float)
    for d in range(7):
        md = (dow[:n] == d) & (w_dow > 1e-12)
        if md.any():
            fac[d] = np.exp((w_dow[md] @ lr_raw[md]) / w_dow[md].sum())
    shared = np.sqrt(fac.prod(axis=1))[:, None]
    fac = (fac ** 0.70) * (shared ** 0.30)
    for grp in (slice(0, 5), slice(5, 7)):
        fac[grp] = 0.85 * fac[grp] + 0.15 * np.mean(fac[grp], axis=0)
    fac /= np.exp(np.log(fac).mean(axis=0))

    wk_all = fac[dow].copy()
    off_bar = np.exp(np.log(fac[5:]).mean(axis=0))
    wk_bar = np.exp(np.log(fac[:5]).mean(axis=0))
    wk_all[hol] = (off_bar ** 0.85) * (wk_all[hol] ** 0.15)
    wk_all[makeup | post1] = wk_bar

    # 3. Direct K=5.9189 LightGBM + CatBoost MAE learn the ENTIRE DOM/Holiday/Makeup/Interaction residual!
    phase = 2.0 * np.pi * (dom - 1.0) / dim
    X_df = pd.DataFrame({
        "dow": dow,
        "dom": dom,
        "dom_from_end": cal["dom_from_end"].to_numpy(float),
        "dom_frac": cal["dom_frac"].to_numpy(float),
        "is_weekend": (dow >= 5).astype(float),
        "is_workday": work.astype(float),
        "is_hol": hol.astype(float),
        "hol_len": hol_len.astype(float),
        "hol_idx": cal["holiday_day_idx"].to_numpy(float),
        "hol_wkday": (hol & (dow < 5)).astype(float),
        "is_makeup": makeup.astype(float),
        "pre1": pre1.astype(float),
        "pre2": pre2.astype(float),
        "pre_long1": cal["is_pre_long_holiday_1"].astype(float).to_numpy(),
        "post_short": (post1 & (prev_off <= 4)).astype(float),
        "post_long": (post1 & (prev_off >= 5)).astype(float),
        "prev_off": prev_off.astype(float),
        "wk_streak": cal["workday_streak_pos"].to_numpy(float),
        "wk_idx_m": cal["workday_idx_in_month"].to_numpy(float),
        "wk_idx_end": cal["workday_idx_from_month_end"].to_numpy(float),
        "dom_eq_1": (dom == 1).astype(float),
        "pay_5_10_15": np.isin(dom, [5, 10, 15]).astype(float),
        "pay_exact": cal["is_payday_exact"].astype(float).to_numpy(),
        "pay_shift": cal["is_payday_shifted"].astype(float).to_numpy(),
        "pay_pre": cal["payday_shift_pre"].astype(float).to_numpy(),
        "pay_post": cal["payday_shift_post"].astype(float).to_numpy(),
        "confirm_lag": cal["interest_confirm_lag"].to_numpy(float),
        "sin1": np.sin(phase), "cos1": np.cos(phase),
        "sin2": np.sin(2.0 * phase), "cos2": np.cos(2.0 * phase),
    })
    X_all = X_df.to_numpy(float)

    resid_target = np.log(np.clip(cap_2 / np.maximum(loc_lvl * wk_all[:n], 1.0), 0.30, 2.4))
    w_ml = np.exp2(-age / 130.0) * np.where(dates_h >= pd.Timestamp("2014-04-01"), 1.0,
                                            np.where(dates_h >= MATURE_START, 0.65, 0.25))
    w_ml[cny_mk[:n]] = 0.0
    ok = w_ml > 1e-6

    shape_all = wk_all.copy()
    for s in range(2):
        X_tr, y_tr, w_tr = X_all[:n][ok], resid_target[ok, s], w_ml[ok]
        ds = lgb.Dataset(X_tr, label=y_tr, weight=w_tr, free_raw_data=False)
        params = {
            "objective": _lgb_official_obj,
            "boosting_type": "gbdt",
            "learning_rate": 0.04,
            "num_leaves": 7,
            "max_depth": 3,
            "min_child_samples": 12,
            "subsample": 0.85,
            "subsample_freq": 1,
            "colsample_bytree": 0.80,
            "reg_alpha": 0.8,
            "reg_lambda": 6.0,
            "verbose": -1,
            "n_jobs": 2,
            "seed": 101 + s,
        }
        gbm = lgb.train(params, ds, num_boost_round=65)
        pl_all = gbm.predict(X_all)

        cb = CatBoostRegressor(
            loss_function="MAE",
            iterations=90,
            learning_rate=0.045,
            depth=4,
            l2_leaf_reg=12.0,
            random_seed=101 + s,
            verbose=False,
            thread_count=2,
        )
        cb.fit(X_tr, y_tr, sample_weight=w_tr)
        pc_all = cb.predict(X_all)

        ml_log = 0.55 * pl_all + 0.45 * pc_all
        # Center on ordinary training weighted mean
        w_ord = w_ml * use
        shift = float(np.average(ml_log[:n], weights=np.maximum(w_ord, 1e-12)))
        ml_log = np.clip(ml_log - shift, -0.95, 0.52)
        shape_all[:, s] = wk_all[:, s] * np.exp(ml_log)

    # 4. Whale restoration + multi-window robust level + cash-flow physics + category4 lift
    ratio_w = np.clip(raw_2 / cap_2, 1.0, 2.5)
    val_w = use & (dates_h >= max(dates_h.iloc[-1] - 84 * DAY, MATURE_START)).to_numpy()
    if val_w.sum() < 10:
        val_w = use

    def typ(m):
        r = ratio_w[m]
        lo, hi = np.quantile(r, [0.10, 0.90], axis=0)
        return 0.65 * np.median(r, axis=0) + 0.35 * np.clip(r, lo, hi).mean(axis=0)

    pooled = typ(val_w)
    restore = np.tile(pooled, (len(cal), 1))
    for fl in (work, ~work):
        tk = val_w & fl[:n]
        if tk.any():
            restore[fl] = (tk.sum() * typ(tk) + 4.0 * pooled) / (tk.sum() + 4.0)
    for d in range(7):
        fl = (dow == d) & ordinary
        tk = val_w & fl[:n]
        if tk.any():
            restore[fl] += (tk.sum() / (tk.sum() + 5.0)) * (typ(tk) - restore[fl])

    valid = use & (dates_h >= MATURE_START).to_numpy()
    if valid.sum() < 10:
        valid = use

    innov = np.clip(raw_2 / cap_2 / restore[:n], 0.70, 1.35)
    adj = y_destr / np.maximum(shape_all[:n], 1e-6) * innov
    adj[:, 1] *= np.clip(float(train["tBalance"].iloc[-1]) / ybal, 0.5, 2.0) ** 0.40

    ests = []
    for win in (14, 28, 56, 90):
        blk = np.log(np.maximum(adj[valid & (age < win)], 1.0))
        if len(blk) < 3:
            blk = np.log(np.maximum(adj[valid][-min(win, int(valid.sum())):], 1.0))
        q = np.median(blk, axis=0)
        lo, hi = np.quantile(blk, [0.12, 0.88], axis=0)
        c_m = np.clip(blk, lo, hi).mean(axis=0)
        ests.append(0.75 * q + 0.25 * c_m)
    lv = np.exp(np.average(ests, weights=(0.30, 0.36, 0.22, 0.12), axis=0))

    proj = shape_all[n:] * restore[n:]
    pred = lv[None, :] * proj

    # Cash-flow conservation & settled-balance acceleration
    net = raw_2[:, 0] - raw_2[:, 1] * (y_destr[:, 1] / cap_2[:, 1])
    net_est = float(np.average([net[-min(n, k):].mean() for k in (7, 21, 35)], weights=(0.50, 0.33, 0.17)))
    net_est *= 14.0 * (-np.expm1(-h / 14.0)) / h
    rec = adj[valid & (age < 14), 0]
    prev = adj[valid & (age >= 14) & (age < 42), 0]
    if len(rec) >= 4 and len(prev) >= 4:
        trend = float(np.clip(np.median(rec) / max(np.median(prev), 1.0), 0.72, 1.32))
        pred[:, 0] *= trend ** 0.50
    cash_days = (age >= 14) & (age < 60) & valid
    older = float(np.median(adj[cash_days, 1])) if cash_days.any() else float(lv[1])
    cash_r = float(np.sqrt(pred[:, 1].mean() * older * proj[:, 1].mean()))
    p_cash = float(np.clip((cash_r + net_est) / max(pred[:, 0].mean(), 1.0), 0.63, 1.45))
    pred[:, 0] *= p_cash ** 0.48

    stock = train["tBalance"].to_numpy(float).clip(1.0)
    if n >= 49:
        accel = float(np.log(stock[-7:].mean() / stock[-21:-14].mean()) - 0.5 * np.log(stock[-21:-14].mean() / stock[-49:-42].mean()))
        mat = float(np.clip(((dates_h.iloc[-1] - MATURE_START).days - 28) / 35.0, 0.0, 1.0))
        imp = float(np.clip(accel, -0.09, 0.09)) * mat
        wk_f = cal["eval_slice"].iloc[n:].eq("normal_workday").to_numpy(float)[:, None]
        pred *= np.exp(wk_f * imp * np.array([1.0, -0.55]))

    # Smooth-z category4 break lift
    ret = np.select([hol, work], [0.73, 1.0], default=0.90)
    if n >= 98:
        norm_c4 = train["category4"].to_numpy(float) / ret[:n]
        base_c4 = norm_c4[-98:-14]
        wks = base_c4.reshape(12, 7).mean(axis=1)
        mu_c4 = float(base_c4.mean())
        se_c4 = max(float(wks.std(ddof=1)), float(base_c4.std() / np.sqrt(7.0)), 0.035 * abs(mu_c4), 1.0)
        z7 = (float(norm_c4[-7:].mean()) - mu_c4) / (se_c4 * np.sqrt(1.0 + 1.0 / 12.0))
        z14 = (float(norm_c4[-14:].mean()) - mu_c4) / (se_c4 * np.sqrt(0.65 + 1.0 / 12.0))
        act = 1.0 / (1.0 + np.exp(-(min(z7, z14) - 2.8) / 0.55))
        if act >= 0.05:
            gross = max(0.0, float(norm_c4[-7:].mean()) - mu_c4)
            rem = act * np.clip(0.55 * gross, 0.0, 0.06 * float(train["total_redeem_amt"].tail(56).mean()))
            pred[:, 1] += rem * ret[n:]

    return pd.DataFrame({
        "report_date": future["report_date"].to_numpy(),
        "pred_purchase": np.maximum(pred[:, 0], 1.0),
        "pred_redeem": np.maximum(pred[:, 1], 1.0),
    })
