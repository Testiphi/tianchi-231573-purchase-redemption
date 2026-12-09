"""Round 11 standalone accounting-channel physics models (r11_a1_accounting_huber_cn, r11_c1_accounting_ucm_cn).

100% independent of r6/r8/r9/r10 model code. Grounded in Yu'EBao accounting physics:
  1. Purchase = direct_purchase_amt (bank + balance inflow) + deterministic share_amt
     (yBalance * recent daily yield — ZERO artificial weekend/holiday dip on yield!).
  2. Redeem   = R_core (total_redeem_amt - category4, proportional to settled yBalance)
              + independent smooth-z adaptive category4 retail spending channel.
  3. Clean centered 7-day Huber DOW with mild paired-flow Bayes shrinkage (0.25) and
     minimal within-group shrinkage (0.10) — eliminates R6's heavy 0.40+0.22 double
     flattening while protecting small-sample early folds (m201405, r20140315).
  4. Universal Yu'EBao cash-flow identity (P ~ R + damped_net_flow) + settled-balance
     acceleration impulse + causal historical quarter-end destressing (0.00-fen future
     quarter-end flip invariance).
  5. Full-history disjoint 14-day settled-fortnight Bayesian calibration (June NEVER excluded).
"""

from functools import lru_cache

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.structural import UnobservedComponents
from threadpoolctl import threadpool_limits


TARGETS = ["total_purchase_amt", "total_redeem_amt"]
PRED = ["pred_purchase", "pred_redeem"]
DAY = pd.Timedelta(days=1)
MATURE = pd.Timestamp("2014-03-01")
INNER_START = pd.Timestamp("2014-04-15")
QUANTILES = (0.46, 0.50, 0.54)
WINDOWS = (14, 28, 56, 90)
MASSES = (0.30, 0.36, 0.22, 0.12)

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
def _calendar_table():
    dates = pd.date_range("2013-06-01", "2014-10-31", name="report_date")
    c = pd.DataFrame(index=dates)
    c["dow"] = dates.day_of_week
    c["dom"] = dates.day
    c["dim"] = dates.days_in_month
    c["holiday_len"] = 0
    c["makeup"] = False
    for start, end, makeups in CLOSURES:
        span = pd.date_range(start, end)
        c.loc[span, "holiday_len"] = len(span)
        if makeups:
            c.loc[pd.to_datetime(list(makeups)), "makeup"] = True
    c["holiday"] = c["holiday_len"] > 0
    c["work"] = ((c["dow"] < 5) & ~c["holiday"]) | c["makeup"]
    for col in ("pre1", "pre2", "long1", "long2", "post", "pay_exact", "pay_pre", "pay_post"):
        c[col] = False
    work_days = c.index[c["work"]]
    for start, end, _ in CLOSURES:
        before = work_days[work_days < start]
        after = work_days[work_days > end]
        is_long = int(c.at[pd.Timestamp(start), "holiday_len"]) >= 7
        for i in (1, 2):
            c.loc[before[-i], f"pre{i}"] = True
            if is_long:
                c.loc[before[-i], f"long{i}"] = True
        c.loc[after[0], "post"] = True
    c["pay_exact"] = c["dom"].isin([1, 5, 10, 15, 16])
    for d in c.index[c["pay_exact"] & ~c["work"]]:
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
    c["is_quarter_end_month"] = dates.month.isin([3, 6, 9, 12])
    return c


def get_calendar(dates, *, future=False):
    c = _calendar_table().loc[pd.DatetimeIndex(dates)].copy()
    if future:
        c["is_quarter_end_month"] = False
    return c


def smooth_reward(relative):
    err = np.abs(relative)
    linear = np.maximum(1.0 - err / 0.30, 0.0)
    floor = np.exp(-1.8)
    return (
        0.45 * linear ** 1.5
        + 0.30 * linear ** 2
        + 0.25 * np.maximum(np.exp(-6.0 * err) - floor, 0.0) / (1.0 - floor)
    )


def _destress_quarter_redeem(t, c_hist, r_series, p_ref):
    y = r_series.astype(float).copy()
    turn = np.log(y.clip(1.0) / t["yBalance"].to_numpy(float).clip(1.0))
    quarter = c_hist["is_quarter_end_month"].to_numpy()
    eligible = c_hist["eval_slice"].eq("normal_workday").to_numpy()

    pre = eligible & (t.index < MATURE)
    odds = pd.Series(np.log(y.clip(1.0) / p_ref.clip(1.0)), index=t.index)
    months = odds[pre].groupby(t.index[pre].to_period("M")).median()
    contrasts = [
        months[m] - 0.5 * (months[m - 1] + months[m + 1])
        for m in months.index
        if m.month % 3 == 0 and (m - 1) in months and (m + 1) in months
    ]
    prior = float(np.clip(np.median(contrasts), 0.0, 0.35)) if contrasts else 0.0

    mature_q = quarter & (t.index >= MATURE)
    peers = eligible & ~quarter & (t.index >= MATURE)
    dow = c_hist["dow"].to_numpy()
    for month in np.unique(t.index.month[mature_q]):
        block = mature_q & (t.index.month == month)
        mid = t.index[block][len(t.index[block]) // 2]
        near = peers & (np.abs((t.index - mid).days) <= 60)
        ref = np.array([
            np.median(turn[near & (dow == d)]) if (near & (dow == d)).any() else 0.0
            for d in range(7)
        ])
        for half_mask in (c_hist["dom"].le(15).to_numpy(), c_hist["dom"].gt(15).to_numpy()):
            use = block & eligible & half_mask & (ref[dow] != 0.0)
            pressure = prior
            if near.sum() >= 10 and use.any():
                obs = float(np.clip(np.median(turn[use] - ref[dow[use]]), 0.0, 0.75))
                pressure = (obs * use.sum() + 4.0 * prior) / (use.sum() + 4.0)
            y[block & c_hist["work"].to_numpy() & half_mask] *= np.exp(-pressure)
    return y


def _whale_restore(raw_s, cap_s, t, c_all, ordinary):
    n = len(t)
    ratio = np.clip(raw_s / np.maximum(cap_s, 1.0), 1.0, 2.5)
    valid = ordinary[:n] & (t.index >= max(t.index[-1] - 84 * DAY, MATURE))
    if valid.sum() < 10:
        valid = ordinary[:n]

    def typical(mask):
        r = ratio[mask]
        lo, hi = np.quantile(r, [0.10, 0.90])
        return 0.65 * float(np.median(r)) + 0.35 * float(np.clip(r, lo, hi).mean())

    pooled = typical(valid)
    path = np.full(len(c_all), pooled, dtype=float)
    for flag in (c_all["work"].to_numpy(), ~c_all["work"].to_numpy()):
        take = valid & flag[:n]
        if take.any():
            path[flag] = (take.sum() * typical(take) + 4.0 * pooled) / (take.sum() + 4.0)
    for d in range(7):
        flag = c_all["dow"].eq(d).to_numpy() & ordinary
        take = valid & flag[:n]
        if take.any():
            path[flag] += (take.sum() / (take.sum() + 5.0)) * (typical(take) - path[flag])
    return path


def _forecast_category4(t, c_all, n):
    """Smooth causal 2-timescale channel forecast for category4."""
    ret = np.select([c_all["holiday"], c_all["work"]], [0.73, 1.0], default=0.90)
    c4_hist = t["category4"].to_numpy(float).clip(1.0)
    norm_c4 = c4_hist / ret[:n]
    if n < 98:
        level = float(np.median(norm_c4[-min(n, 28):]))
        return level * ret[n:]
    base = norm_c4[-98:-14]
    weeks = base.reshape(12, 7).mean(axis=1)
    mu = float(base.mean())
    se = max(float(weeks.std(ddof=1)), float(base.std() / np.sqrt(7.0)), 0.04 * abs(mu), 1.0)
    recent7 = float(norm_c4[-7:].mean())
    recent14 = float(norm_c4[-14:].mean())
    z7 = (recent7 - mu) / (se * np.sqrt(1.0 + 1.0 / 12.0))
    z14 = (recent14 - mu) / (se * np.sqrt(0.65 + 1.0 / 12.0))
    act = 1.0 / (1.0 + np.exp(-(min(z7, z14) - 2.8) / 0.6))
    lo, hi = np.quantile(norm_c4[-56:], [0.10, 0.90])
    calm_lv = float(np.clip(norm_c4[-56:], lo, hi).mean())
    break_lv = min(0.60 * recent7 + 0.40 * recent14, 3.0 * calm_lv)
    level = (1.0 - 0.80 * act) * calm_lv + (0.80 * act) * break_lv
    return level * ret[n:]


def _map_week_log(c_all, log_wk_2):
    """Map (7, 2) centered log weekday effects cleanly onto holidays, makeups, and post-holiday days."""
    dow = c_all["dow"].to_numpy()
    path = log_wk_2[dow].copy()
    off = log_wk_2[5:].mean(axis=0)
    work = log_wk_2[:5].mean(axis=0)
    hol = c_all["holiday"].to_numpy()
    path[hol] = 0.85 * off + 0.15 * path[hol]
    path[(c_all["makeup"] | c_all["post"]).to_numpy()] = work
    return path


def _huber_mean(vals, weights, delta=0.28):
    pos = weights > 1e-12
    if not pos.any():
        return 0.0
    v, w = vals[pos], weights[pos]
    mu = float(np.average(v, weights=w))
    for _ in range(5):
        r = np.abs(v - mu)
        hw = np.where(r <= delta, 1.0, delta / np.maximum(r, 1e-12))
        ww = w * hw
        mu = float(ww @ v / max(float(ww.sum()), 1e-12))
    return mu


def _huber_ridge(x, y, w, pen, n_iter=5, delta=0.25):
    p = x.shape[1]
    reg = np.diag(np.broadcast_to(pen, p))
    rw = w.copy()
    beta = np.zeros(p, dtype=float)
    for _ in range(n_iter):
        gram = x.T * rw
        beta = np.linalg.solve(gram @ x + reg, gram @ y)
        r = np.abs(y - x @ beta)
        hw = np.where(r <= delta, 1.0, delta / np.maximum(r, 1e-12))
        rw = w * hw
    return beta


def _rolling_log_level(log_y, use):
    s = pd.DataFrame(log_y).where(pd.Series(use), axis=0)
    return s.rolling(29, center=True, min_periods=1).median().ffill().bfill().to_numpy()


def _levels_quantiles(log_adj_2, age, valid):
    """Multi-window symmetric quantile levels (3, 2) on log scale."""
    ests = []
    for d in WINDOWS:
        blk = log_adj_2[valid & (age < d)]
        if len(blk) < 3:
            blk = log_adj_2[valid][-d:]
        q = np.quantile(blk, QUANTILES, axis=0)
        lo, hi = np.quantile(blk, [0.12, 0.88], axis=0)
        c = np.clip(blk, lo, hi).mean(axis=0)
        ests.append(0.75 * q + 0.25 * c)
    return np.exp(np.average(ests, weights=MASSES, axis=0))


def _fit_joint_accounting_seasonality(t, c_all, cap_2, half_dow=55.0):
    """Joint paired-flow Huber seasonality on (direct_purchase_cap, R_core_cap)."""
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
    regime = np.where(t.index >= "2014-04-01", 1.0, np.where(t.index >= MATURE, 0.50, 0.12))

    w_dow = np.exp2(-age / half_dow) * regime * use
    w_dom = np.exp2(-age / 210.0) * regime * use
    w_ev = np.exp2(-age / 360.0) * np.where(t.index >= MATURE, 1.0, 0.55)
    w_ev /= np.maximum(1.0, c_all["holiday_len"].to_numpy(float)[:n])
    w_ev[(c_all.index[:n].month == 1) & c_all["makeup"].to_numpy()[:n]] = 0.0

    # Smooth 2-harmonic DOM + boundary/payday basis per side.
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
    X_ev = np.column_stack([
        (c_all["holiday"] & c_all["holiday_len"].lt(7)).to_numpy(float),
        c_all["holiday_len"].ge(7).to_numpy(float),
        (c_all["holiday"] & ~weekend).to_numpy(float),
        c_all["makeup"].to_numpy(float),
        c_all["post"].to_numpy(float),
        c_all["pre1"].to_numpy(float),
        c_all["long1"].to_numpy(float),
        c_all["pre2"].to_numpy(float),
        c_all["long2"].to_numpy(float),
    ])

    atten_p = np.where(c_all["pre1"].to_numpy(), 0.0, np.where(ordinary, 1.0, 0.25))
    atten_r = np.where(hol, 0.30, 1.0)
    pen_ev = np.array([3.0, 1.0, 3.0, 6.0, 9.0, 3.0, 6.0, 3.0, 3.0])

    local = _rolling_log_level(log_cap, use)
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
                log_wk[d, s] = _huber_mean(res_wk[:, s], wd)
        # Mild paired-flow Bayes shrinkage (0.25) + mild within-group shrinkage (0.12)
        # protects small early folds while keeping true Mon/Fri contrast sharper than R6!
        shared = log_wk.mean(axis=1, keepdims=True)
        log_wk = 0.75 * log_wk + 0.25 * shared
        for grp in (slice(0, 5), slice(5, 7)):
            log_wk[grp] = 0.88 * log_wk[grp] + 0.12 * log_wk[grp].mean(axis=0, keepdims=True)
        log_wk -= log_wk.mean(axis=0, keepdims=True)
        eff_dow = _map_week_log(c_all, log_wk)

        res_dom = np.clip(log_cap - level - eff_dow[:n] - eff_ev[:n], -0.90, 0.65)
        for s, (Xd, att, pen_d) in enumerate([(X_dom_p, atten_p, 3.5), (X_dom_r, atten_r, 4.5)]):
            bd = _huber_ridge(Xd[:n], res_dom[:, s], w_dom, pen_d)
            eff_dom[:, s] = np.clip(Xd @ bd, -0.42, 0.42) * (0.78 * att)

        wk_val = log_wk[:5].mean(axis=0)
        off_val = log_wk[5:].mean(axis=0)
        prior_ev = np.zeros((X_ev.shape[1], 2), dtype=float)
        prior_ev[3] = 0.40 * (off_val - wk_val)
        prior_ev[4] = np.clip(0.50 * (wk_val - off_val), 0.08, 0.30)
        res_ev = np.clip(log_cap - level - eff_dow[:n] - eff_dom[:n], -1.2, 0.80) - X_ev[:n] @ prior_ev
        for s in range(2):
            be = prior_ev[:, s] + _huber_ridge(X_ev[:n], res_ev[:, s], w_ev, pen_ev)
            be[4] = float(np.clip(be[4], 0.025, 0.34))
            eff_ev[:, s] = np.clip(X_ev @ be, -0.92, 0.56)
        eff_ev[c_all["pre1"].to_numpy(), 0] = np.minimum(eff_ev[c_all["pre1"].to_numpy(), 0], np.log(0.88))
        eff_ev[c_all["pre2"].to_numpy(), 0] = np.maximum(eff_ev[c_all["pre2"].to_numpy(), 0], 0.0)
        eff_ev[c_all["pre1"].to_numpy(), 1] = np.maximum(eff_ev[c_all["pre1"].to_numpy(), 1], np.log(0.94))
        level = 0.45 * _rolling_log_level(log_cap - eff_dow[:n] - eff_dom[:n], use) + 0.55 * local

    return log_wk, eff_dow, eff_dom, eff_ev, ordinary


def _kalman_weekly_state(t, c_all, cap_2, non_wk_2, log_wk_prior, ordinary):
    """Standalone local-level + stochastic 7-day seasonal UnobservedComponents filter."""
    n = len(t)
    use_mat = t.index >= MATURE
    if use_mat.sum() < 21:
        use_mat = np.ones(n, dtype=bool)
    idx = np.flatnonzero(use_mat)
    dow = c_all["dow"].to_numpy()
    eff_dow = _map_week_log(c_all, log_wk_prior)
    term_lv = np.empty(2, dtype=float)

    for s in range(2):
        obs = (np.log(cap_2[:, s].clip(1.0)) - non_wk_2[:n, s])[idx].copy()
        obs[~ordinary[:n][idx]] = np.nan
        resid0 = obs - log_wk_prior[dow[idx], s]
        center = float(np.nanmedian(resid0[:min(21, len(resid0))]))
        diffs = np.diff(resid0)
        mad_d = float(np.nanmedian(np.abs(diffs - np.nanmedian(diffs)))) if np.isfinite(diffs).any() else 0.12
        scale = max(0.09, 1.4826 * mad_d / np.sqrt(2.0))

        mod = UnobservedComponents(obs - center, level="local level", seasonal=7, stochastic_seasonal=True)
        init_seas = log_wk_prior[(dow[idx[0]] - np.arange(6)) % 7, s]
        mod.initialize_known(np.r_[0.0, init_seas], np.diag([0.35 ** 2] + [0.09 ** 2] * 6))
        mod.loglikelihood_burn = 0
        grid = [
            scale ** 2 * np.array([1.0, lv, wk])
            for lv in (0.012, 0.06)
            for wk in (0.0007, 0.0025, 0.008)
        ]
        best_p = max(grid, key=mod.loglike)
        fit = mod.filter(best_p, cov_type="none")

        ahead7 = np.asarray(fit.forecast(7), dtype=float)
        term_lv[s] = float(np.exp(center + ahead7.mean()))
        kalman_wk = np.empty(7, dtype=float)
        kalman_wk[(dow[n] + np.arange(7)) % 7] = ahead7 - ahead7.mean()
        fc_path = _map_week_log(c_all.iloc[n:], kalman_wk[:, None])[:, 0]

        w_eb = np.exp2(-np.arange(len(obs) - 1, -1, -1) / 55.0) * ordinary[idx]
        eff_days = (w_eb.sum() ** 2) / max(float(w_eb @ w_eb), 1e-12) / 7.0
        prior_v = best_p[0] / max(eff_days, 1.0)
        gain = prior_v / (prior_v + float(fit.predicted_state_cov[1, 1, -1]))
        eff_dow[n:, s] = (1.0 - gain) * eff_dow[n:, s] + gain * fc_path

        ok = ordinary[idx]
        st_wk = fit.predicted_state[1, :len(obs)][ok]
        hist_gain = prior_v / (prior_v + fit.predicted_state_cov[1, 1, :len(obs)][ok])
        eff_dow[idx[ok], s] = (1.0 - hist_gain) * eff_dow[idx[ok], s] + hist_gain * st_wk
    return eff_dow, term_lv


def _candidates(t, future_dates, *, use_kalman, half_dow=55.0):
    n, h = len(t), len(future_dates)
    c_hist = get_calendar(t.index, future=False)
    c_fut = get_calendar(future_dates, future=True)
    c_all = pd.concat([c_hist, c_fut])

    share_hist = t["share_amt"].to_numpy(float).clip(0.0)
    p_dir_raw = np.maximum(t["total_purchase_amt"].to_numpy(float) - share_hist, 1.0)
    p_dir_cap = np.maximum(t["purchase_cap_200k"].to_numpy(float) - share_hist, 1.0)

    c4_hist = t["category4"].to_numpy(float).clip(0.0)
    r_tot_raw = t["total_redeem_amt"].to_numpy(float).clip(1.0)
    r_core_raw = np.maximum(r_tot_raw - c4_hist, 0.25 * r_tot_raw)
    r_core_cap = np.maximum(
        t["redeem_cap_200k"].to_numpy(float) - np.minimum(c4_hist, 0.65 * t["redeem_cap_200k"].to_numpy(float)),
        1.0,
    )
    r_core_cap_ds = _destress_quarter_redeem(t, c_hist, r_core_cap, p_dir_cap)

    raw_2 = np.column_stack([p_dir_raw, r_core_raw])
    cap_2 = np.column_stack([p_dir_cap, r_core_cap])
    target_2 = np.column_stack([p_dir_cap, r_core_cap_ds])

    log_wk, eff_dow, eff_dom, eff_ev, ordinary = _fit_joint_accounting_seasonality(t, c_all, cap_2, half_dow=half_dow)
    non_wk = eff_dom + eff_ev
    term_lv = None
    if use_kalman:
        eff_dow, term_lv = _kalman_weekly_state(t, c_all, cap_2, non_wk, log_wk, ordinary)
        term_lv[1] *= float(np.median(r_core_cap_ds[-14:] / r_core_cap[-14:]))

    shape = np.exp(eff_dow + non_wk)
    wh = np.column_stack([
        _whale_restore(p_dir_raw, p_dir_cap, t, c_all, ordinary),
        _whale_restore(r_core_raw, r_core_cap, t, c_all, ordinary),
    ])

    age = (t.index[-1] - t.index).days.to_numpy(float)
    valid = ordinary[:n] & (t.index >= MATURE)
    if valid.sum() < 10:
        valid = ordinary[:n]
    innov = np.clip(raw_2 / cap_2 / wh[:n], 0.70, 1.35)
    adj = target_2 / shape[:n] * innov
    yb_hist = t["yBalance"].to_numpy(float).clip(1.0)
    bal_end = float(t["tBalance"].iat[-1])
    adj[:, 1] *= np.clip(bal_end / yb_hist, 0.5, 2.0) ** 0.42

    lv = _levels_quantiles(np.log(adj), age, valid)
    if term_lv is not None:
        lv = (lv ** 0.85) * (term_lv[None, :] ** 0.15)
    proj = shape[n:] * wh[n:]
    pred = lv[:, None, :] * proj

    # Add deterministic share_amt to Purchase and smooth causal category4 to Redeem!
    share_fut = bal_end * float(np.median(share_hist[-7:] / yb_hist[-7:]))
    c4_fut = _forecast_category4(t, c_all, n)
    pred[:, :, 0] += share_fut
    pred[:, :, 1] += c4_fut[None, :]

    # Universal Yu'EBao cash-flow identity (P ~ R + damped_net_flow) & momentum.
    ds_ratio = r_core_cap_ds / np.maximum(r_core_cap, 1.0)
    net = t["total_purchase_amt"].to_numpy(float) - t["total_redeem_amt"].to_numpy(float) * ds_ratio
    net_est = float(np.average([net[-k:].mean() for k in (7, 21, 35)], weights=(0.50, 0.33, 0.17)))
    net_est *= 14.0 * (-np.expm1(-h / 14.0)) / h

    rec = adj[valid & (age < 14), 0]
    prv = adj[valid & (age >= 14) & (age < 42), 0]
    if len(rec) >= 4 and len(prv) >= 4:
        trend = float(np.clip(np.median(rec) / np.median(prv), 0.72, 1.32))
        pred[:, :, 0] *= trend ** 0.50

    mean = pred.mean(axis=1)
    cash_days = (age >= 14) & (age < 60) & valid
    older_core = float(np.median(adj[cash_days, 1])) if cash_days.any() else float(lv[1, 1])
    older_tot = older_core * float(proj[:, 1].mean()) + float(c4_fut.mean())
    cash_r = np.sqrt(mean[:, 1] * max(older_tot, 1.0))
    p_cash = np.clip((cash_r + net_est) / np.maximum(mean[:, 0], 1.0), 0.63, 1.45)
    pred[:, :, 0] *= p_cash[:, None] ** 0.48

    # Settled-balance acceleration impulse on ordinary banking workdays.
    stock = t["tBalance"].to_numpy(float)
    maturity = float(np.clip(((t.index[-1] - MATURE).days - 28.0) / 35.0, 0.0, 1.0))
    if len(stock) >= 49 and maturity > 0.0:
        last, mid, old = stock[-7:].mean(), stock[-21:-14].mean(), stock[-49:-42].mean()
        acc = float(np.log(last / mid) - 0.5 * np.log(mid / old))
        imp = float(np.clip(acc, -0.09, 0.09)) * maturity
        work = c_fut["eval_slice"].eq("normal_workday").to_numpy(float)[:, None]
        pred *= np.exp(work * imp * np.array([1.0, -0.55]))

    return pred


def _calibrated(t, dates, *, use_kalman):
    """Full-history disjoint settled-fortnight Bayesian calibration (June NEVER excluded)."""
    halves = (55.0,) if use_kalman else (45.0, 55.0, 65.0)
    utility = np.zeros((len(halves), len(QUANTILES), 2), dtype=float)
    origins, residuals = [], []
    for end in pd.date_range(INNER_START, t.index[-1] - 14 * DAY, freq="14D"):
        val = t.loc[end + DAY:end + 14 * DAY]
        if len(val) != 14 or end not in t.index:
            continue
        origins.append(end.date().isoformat())
        for i, half in enumerate(halves):
            fut = pd.date_range(end + DAY, periods=30)
            pred = _candidates(t.loc[:end], fut, use_kalman=use_kalman, half_dow=half)
            ratio = pred[:, :len(val)] / val[TARGETS].to_numpy(float)
            utility[i] += smooth_reward(ratio - 1.0).mean(axis=1)
            if half == 55.0:
                residuals.append(pd.DataFrame(ratio[1], index=val.index))

    prior_h = np.array([0.25, 0.50, 0.25]) if len(halves) == 3 else np.ones(1)
    prior = prior_h[:, None] * np.array([0.22, 0.56, 0.22])
    weight = prior[:, :, None] * np.exp((utility - utility.max(axis=(0, 1))) * 18.0 / (len(origins) + 2.0))
    weight /= weight.sum(axis=(0, 1))

    base = np.zeros((len(dates), 2), dtype=float)
    for w, half in zip(weight, halves, strict=True):
        pred = _candidates(t, dates, use_kalman=use_kalman, half_dow=half)
        base += np.sum(pred * w[:, None, :], axis=0)

    adj = np.ones_like(base)
    if residuals:
        ratios = pd.concat(residuals)
        grid = np.linspace(-0.060, 0.060, 25)
        obs = ratios.to_numpy(float)

        def post(sample, pr):
            u = smooth_reward(np.exp(grid[:, None, None]) * sample - 1.0).sum(axis=1)
            u -= pr * (grid[:, None] / 0.06) ** 2
            prob = np.exp(2.0 * (u - u.max(axis=0)))
            return np.exp(grid @ prob / prob.sum(axis=0))

        g_scale = post(obs, 1.5)
        centered = np.concatenate([x.to_numpy(float) / x.median().to_numpy(float) for x in residuals])
        hc, fc = get_calendar(ratios.index), get_calendar(dates, future=True)
        offset = np.ones((7, 2), dtype=float)
        for d in range(7):
            u_m = hc["dow"].eq(d) & hc["eval_slice"].str.startswith("normal")
            if u_m.any():
                offset[d] = post(centered[u_m], 0.65)
        offset /= np.exp(np.log(offset).mean(axis=0))
        adj *= g_scale ** 0.35
        normal = fc["eval_slice"].str.startswith("normal").to_numpy()
        adj[normal] *= offset[fc["dow"].to_numpy()[normal]] ** 0.50
        base *= adj

    return base, dict(
        inner_origins=origins,
        weights=weight.tolist(),
        calibration_mean=adj.mean(axis=0).tolist(),
    )


@threadpool_limits.wrap(limits=1)
def forecast(train_df, future_df, cutoff_date, *, use_kalman):
    cutoff = pd.Timestamp(cutoff_date)
    d = pd.to_datetime(train_df["report_date"])
    t = train_df.loc[d <= cutoff].copy()
    t["report_date"] = pd.to_datetime(t["report_date"])
    t = t.set_index("report_date").sort_index()
    dates = pd.DatetimeIndex(pd.to_datetime(future_df["report_date"]))
    if (
        len(t) == 0
        or t.index[-1] != cutoff
        or not t.index.is_unique
        or not t.index.equals(pd.date_range(t.index[0], cutoff))
        or dates.empty
        or not dates.equals(pd.date_range(cutoff + DAY, periods=len(dates)))
    ):
        raise ValueError("Expected consecutive daily history and fixed-origin future dates")
    base, audit = _calibrated(t, dates, use_kalman=use_kalman)
    res = pd.DataFrame(base, columns=PRED)
    res.insert(0, "report_date", dates)
    res.attrs.update(audit)
    return res


def r11_c1_accounting_ucm_cn(train_df, future_df, cutoff_date):
    return forecast(train_df, future_df, cutoff_date, use_kalman=True)


MODELS = {
    r11_c1_accounting_ucm_cn.__name__: r11_c1_accounting_ucm_cn,
}
