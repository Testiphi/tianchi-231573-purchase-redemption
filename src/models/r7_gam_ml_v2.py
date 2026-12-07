"""Round 7 Wave W29B-GamML: Direct-Metric Cyclic P-Spline GAM v2 & Residual ML v2.

All monetary quantities are in fen. Strictly zero future leakage:
- History is truncated to ``<= cutoff_date``.
- ``future_df.is_quarter_end_month`` is always ignored / forced to ``False``.
- Completely self-contained on daily panel + read-only W29A utilities (no micro-ledger dependency).
"""

from __future__ import annotations

import hashlib
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

from . import r7_decoupled_periodic_v2 as ref
from .r7_decoupled_periodic_v2 import (
    CAPS,
    DAY,
    INNER_START,
    MATURE,
    PRED,
    TARGETS,
    calendar,
    gate_signal,
    rolling_level,
    smooth_reward,
    week_path,
    whale,
    with_witnesses,
)


LIMIT = 0.30
TAPER_START = 0.285
SMOOTH_EPS = 0.06
EXP_DEN = -np.expm1(-6.0 * LIMIT)

WINDOWS = (14, 28, 56, 90)
MASSES = (0.30, 0.36, 0.22, 0.12)
QUANTILES = (0.46, 0.50, 0.54)

FEATURES = (
    "dow",
    "dom_frac",
    "is_mon_late_dom",
    "event_code",
    "decay7",
    "decay14",
    "p_mom",
    "r_mom",
    "consume_share",
    "card_share",
    "yield_minus_1m",
    "week_minus_3m",
    "stock_velocity",
)
ALPHAS = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
ML_SEEDS = (29, 73, 137)


# ---------------------------------------------------------------------------
# Smooth C1 competition loss (0.45*pow15 + 0.30*pow2 + 0.25*exp) & derivatives
# ---------------------------------------------------------------------------

def _interior_reward(a):
    u = np.maximum(1.0 - a / LIMIT, 1e-12)
    tail = np.exp(-6.0 * a)
    val = 0.45 * u ** 1.5 + 0.30 * u * u + 0.25 * (tail - np.exp(-6.0 * LIMIT)) / EXP_DEN
    dval = -(0.675 * np.sqrt(u) + 0.60 * u) / LIMIT - 1.5 * tail / EXP_DEN
    return val, dval


def smooth_comp_loss(relative, eps=SMOOTH_EPS):
    """Bayes-smoothed C1 competition loss (1 - reward) and d(loss)/d(relative).

    Uses shifted pseudo-Huber distance ``a = sqrt(r^2 + eps^2) - eps`` so L(0)=0,
    matching the expected competition loss under ~8% daily noise (strictly convex
    for |r| <= 0.125, smoothly redescending M-estimator for larger errors).
    """
    r = np.asarray(relative, dtype=float)
    hyp = np.sqrt(r * r + eps * eps)
    a = hyp - eps
    da_dr = r / hyp

    val, dval = _interior_reward(np.minimum(a, TAPER_START))
    width = LIMIT - TAPER_START
    v0, d0 = _interior_reward(TAPER_START)
    a_coef = 3.0 * v0 + width * d0
    b_coef = -2.0 * v0 - width * d0
    t = np.clip((LIMIT - a) / width, 0.0, 1.0)
    edge = a >= TAPER_START
    reward = np.where(edge, t * t * (a_coef + b_coef * t), val)
    dreward_da = np.where(edge, np.where(a < LIMIT, -t * (2.0 * a_coef + 3.0 * b_coef * t) / width, 0.0), dval)

    loss = 1.0 - reward
    grad = -dreward_da * da_dr
    return loss, grad


def prepare_inputs(train_df, future_df, cutoff_date):
    cutoff = pd.Timestamp(cutoff_date)
    date = pd.to_datetime(train_df["report_date"])
    prefix = date <= cutoff
    t = train_df.loc[prefix].set_index(date[prefix]).sort_index()
    dates = pd.DatetimeIndex(pd.to_datetime(future_df["report_date"]), name="report_date")
    if (
        not len(t)
        or t.index[-1] != cutoff
        or not t.index.is_unique
        or not t.index.equals(pd.date_range(t.index[0], cutoff))
        or dates.empty
        or not dates.equals(pd.date_range(cutoff + DAY, periods=len(dates)))
    ):
        raise ValueError("Expected consecutive daily history and fixed-origin future calendar")
    t = with_witnesses(t)
    return t, dates


def card_pressure(t, c):
    """Bank-card quarter-end destressing ratio (strictly historical <= cutoff)."""
    pair = t[["purchase_bank_amt", "tftocard_amt"]].to_numpy(float).clip(1.0)
    return ref.destress(t, c.iloc[: len(t)], pair)[:, 1] / pair[:, 1]


def clean_targets(t, c, mode="blend"):
    """Historical quarter-end destressed flows for level estimation (strictly <= cutoff)."""
    raw = t[TARGETS].to_numpy(float)
    p_card = card_pressure(t, c)
    card_ratio = np.clip(1.0 - (1.0 - p_card) * t["tftocard_amt"].to_numpy(float) / raw[:, 1].clip(1.0), 0.30, 1.0)
    cap = t[CAPS].to_numpy(float)
    y_cap = ref.destress(t, c.iloc[: len(t)], cap)
    cap_ratio = np.clip(y_cap[:, 1] / cap[:, 1].clip(1.0), 0.30, 1.0)
    if mode == "card":
        ratio = card_ratio
    elif mode == "cap":
        ratio = cap_ratio
    else:
        ratio = (card_ratio ** 0.25) * (cap_ratio ** 0.75)
    out = raw.copy()
    out[:, 1] = np.maximum(out[:, 1] * ratio, 1.0)
    return out, p_card, ratio


def multiwindow_levels(values, age, valid, quantiles=QUANTILES, center_w=0.22):
    estimates = []
    for days in WINDOWS:
        block = values[valid & (age < days)]
        if not len(block):
            block = values[valid][-days:]
        quant = np.quantile(block, quantiles, axis=0)
        lo, hi = np.quantile(block, [0.12, 0.88], axis=0)
        center = np.clip(block, lo, hi).mean(axis=0)
        estimates.append((1.0 - center_w) * quant + center_w * center)
    return np.exp(np.average(estimates, weights=MASSES, axis=0))


def cyclic_bspline_basis(phase, n_knots):
    """Periodic cubic cardinal B-spline basis on [0, 1) with cyclic 2nd-diff penalty."""
    p = np.asarray(phase, dtype=float)[:, None] * n_knots
    d = np.abs((p - np.arange(n_knots)[None, :] + 0.5 * n_knots) % n_knots - 0.5 * n_knots)
    basis = (np.maximum(2.0 - d, 0.0) ** 3 - 4.0 * np.maximum(1.0 - d, 0.0) ** 3) / 6.0
    eye = np.eye(n_knots)
    diff2 = np.roll(eye, 1, axis=0) - 2.0 * eye + np.roll(eye, -1, axis=0)
    return basis, diff2.T @ diff2


def gam_lbfgs_fit(x_hist, ratio_hist, weights, penalty_mat, prior=None, init=None, bound=0.45, maxiter=35, free_intercept=False):
    """Minimize weighted symmetric log-space smooth competition loss + quadratic prior via L-BFGS-B.

    Optimizes exact smooth competition reward (0.45*pow15 + 0.30*pow2 + 0.25*exp) on
    log(fitted_ratio) = log(ratio_hist) + x @ beta (+ mu), eliminating asymmetric
    Jensen shrinkage on high-variance days while preserving redescending outlier robustness.
    """
    w = np.asarray(weights, dtype=float)
    w_sum = max(float(w.sum()), 1e-9)
    wn = w / w_sum
    k = x_hist.shape[1]
    p_mat = np.asarray(penalty_mat, dtype=float) / w_sum
    beta0 = np.zeros(k) if prior is None else np.asarray(prior, dtype=float)
    start = beta0 if init is None else np.asarray(init, dtype=float)
    log_r = np.log(np.clip(ratio_hist, 0.25, 4.00))

    if free_intercept:
        mu0 = -float(np.average(log_r, weights=wn))
        start_full = np.r_[np.clip(start, -bound * 0.95, bound * 0.95), np.clip(mu0, -0.45, 0.45)]
        bounds = [(-bound, bound)] * k + [(-0.55, 0.55)]
    else:
        start_full = np.clip(start, -bound * 0.95, bound * 0.95)
        bounds = [(-bound, bound)] * k

    def objective(theta):
        beta = theta[:k]
        mu = theta[k] if free_intercept else 0.0
        rel = log_r + x_hist @ beta + mu
        loss, grad_r = smooth_comp_loss(rel)
        hyp = np.sqrt(rel * rel + SMOOTH_EPS * SMOOTH_EPS)
        a = hyp - SMOOTH_EPS
        excess = np.maximum(a - TAPER_START, 0.0)
        if np.any(excess > 0.0):
            s = excess / 0.15
            loss = loss + 0.05 * np.log1p(s * s)
            grad_r = grad_r + 0.05 * (2.0 * s / (1.0 + s * s)) * (1.0 / 0.15) * (rel / hyp) * (a > TAPER_START)
        diff = beta - beta0
        val = float(wn @ loss + 0.5 * diff @ p_mat @ diff)
        wg = wn * grad_r
        grad_b = x_hist.T @ wg + p_mat @ diff
        if free_intercept:
            return val, np.r_[grad_b, float(wg.sum())]
        return val, grad_b

    res = minimize(
        objective,
        start_full,
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options={"maxiter": maxiter, "ftol": 1e-10},
    )
    return res.x[:k], int(res.nit)


# ---------------------------------------------------------------------------
# Model 1: r7_d1_spline_gam_v2 (Direct-Metric Cyclic P-Spline GAM)
# ---------------------------------------------------------------------------

def gam_seasonality(t, c, cap, half=55.0):
    """Orthogonal Direct-Metric Cyclic P-Spline GAM seasonality engine.

    Fits fast DOW (55d), cyclic cubic P-Spline DOM (210d) with Purchase payday knots
    {1, 5, 10, 15, 16} and June-protected low-DOF Redeem spline + DOM 18-22 smooth trough,
    and orthogonal Chinese holiday/makeup/post/pre terms via alternating L-BFGS-B backfitting
    directly optimizing the smooth competition reward (0.45*pow15 + 0.30*pow2 + 0.25*exp).
    """
    n = len(t)
    age = (t.index[-1] - t.index).days.to_numpy(float)
    ordinary = c.eval_slice.str.startswith("normal").to_numpy() & ~c.pre2.to_numpy()
    use = ordinary[:n]
    regime = np.where(t.index >= "2014-04-01", 1.0, np.where(t.index >= MATURE, 0.50, 0.10))

    q_shock = (t.index >= MATURE) & c.is_quarter_end_month.to_numpy()[:n] & (c.dom.to_numpy()[:n] >= 13)
    q_mid = q_shock & (c.dom.to_numpy()[:n] <= 24)

    wd_p = np.exp2(-age / half) * regime * use
    wd_r = wd_p * np.where(q_shock, 0.40, 1.0)
    wm_p = np.exp2(-age / 210.0) * regime * use
    wm_r = np.exp2(-age / 120.0) * regime * use * np.where(q_mid, 0.15, 1.0)

    we = np.exp2(-age / 360.0) * np.where(t.index >= MATURE, 1.0, 0.55)
    we[(c.index[:n].month == 1) & c.makeup.to_numpy()[:n]] = 0.0
    we /= np.maximum(1.0, c.holiday_len.to_numpy()[:n])

    dom0 = c.dom.to_numpy() - 1
    dom1 = c.dom.to_numpy()
    dow = c.dow.to_numpy()
    phase = dom0 / c.index.days_in_month.to_numpy(float)

    # Purchase DOM: smooth 10-knot cyclic cubic P-spline + pooled payday + individual payday knots {1,5,10,15}
    sp_p, pen_p = cyclic_bspline_basis(phase, 10)
    payday_knots = np.column_stack([
        c.exact.to_numpy(float),
        (dom1 == 1).astype(float),
        (dom1 == 5).astype(float),
        (dom1 == 10).astype(float),
        (dom1 == 15).astype(float),
        c.shift_pre.to_numpy(float),
        c.shift_post.to_numpy(float),
        (dom1 <= 2).astype(float),
        (dom1 >= 28).astype(float),
    ])
    dom_x_p = np.column_stack([sp_p, payday_knots])
    reg_dom_p0 = np.zeros((dom_x_p.shape[1], dom_x_p.shape[1]))
    reg_dom_p0[:10, :10] = 18.0 * pen_p + 2.5 * np.eye(10)
    reg_dom_p0[10:, 10:] = np.diag([2.2, 4.0, 5.5, 4.0, 4.0, 2.8, 2.8, 3.2, 3.2])

    # Redeem DOM: low-DOF 6-knot June-protected cyclic P-spline + crisp DOM 18-22 smooth trough + edges
    sp_r, pen_r = cyclic_bspline_basis(phase, 6)
    trough = np.exp(-0.5 * ((dom0 - 19.0) / 2.2) ** 2)
    ramp = np.clip((dom0 - 22.0) / 7.0, 0.0, 1.0)
    redeem_extra = np.column_stack([
        trough,
        (dom0 == 0).astype(float),
        (dom0 <= 1).astype(float),
        ramp,
        (dom0 >= 27).astype(float),
    ])
    dom_x_r = np.column_stack([sp_r, redeem_extra])
    reg_dom_r0 = np.zeros((dom_x_r.shape[1], dom_x_r.shape[1]))
    reg_dom_r0[:6, :6] = 6.0 * pen_r + 2.5 * np.eye(6)
    reg_dom_r0[6:, 6:] = np.diag([2.5, 4.0, 4.0, 3.5, 4.0])

    # Orthogonal Chinese holiday / makeup / post / pre-holiday event matrix
    weekend = dow >= 5
    mk_only = c.makeup & ~c.post
    mk_post = c.makeup & c.post
    post_only = c.post & ~c.makeup
    event_x = np.column_stack([
        c.holiday & c.holiday_len.lt(7),
        c.holiday_len.ge(7),
        c.holiday & ~weekend,
        mk_only,
        mk_post,
        post_only,
        c.pre1,
        c.long1,
        c.pre2,
        c.long2,
    ]).astype(float)

    role = np.where(ordinary, 1.0, 0.25)
    role[c.pre1.to_numpy()] = 0.0

    local = rolling_level(cap, use)
    level = local.copy()
    week = np.ones((len(c), 2))
    month = np.ones((len(c), 2))
    event = np.ones((len(c), 2))
    factors = np.ones((7, 2))
    dow_eye = np.eye(7)[dow[:n]]
    nit_total = 0

    for _ in range(3):
        # 1. Fast DOW (55d): Huber-regularized + Direct-Metric L-BFGS-B optimization
        exp_no_wk = level * month[:n] * event[:n]
        f_hub = np.ones((7, 2))
        for d in range(7):
            mask_d = (dow[:n] == d) & use
            for side, w_base in enumerate((wd_p, wd_r)):
                w_d = w_base * (dow[:n] == d)
                lr = np.log(np.clip(cap[:, side] / exp_no_wk[:, side].clip(1.0), 0.30, 2.60))
                if mask_d.sum() >= 5:
                    med = np.median(lr[mask_d])
                    lr = np.clip(lr, med - 0.28, med + 0.28)
                f_hub[d, side] = np.exp(w_d @ lr / max(float(w_d.sum()), 1e-9))

        # Target-asymmetric P-R sharing & structured week cohesion (free Mon P, free Sat/Sun R)
        shared = np.sqrt(f_hub.prod(axis=1))[:, None]
        sh = np.array([[0.38, 0.18]])
        f_hub = (f_hub ** (1.0 - sh)) * (shared ** sh)
        for side in range(2):
            wk_peers = np.mean(f_hub[:5, side])
            if side == 0:
                f_hub[0, 0] = 0.95 * f_hub[0, 0] + 0.05 * wk_peers
                f_hub[1:5, 0] = 0.78 * f_hub[1:5, 0] + 0.22 * wk_peers
            else:
                f_hub[:5, 1] = 0.78 * f_hub[:5, 1] + 0.22 * wk_peers
            we_peers = np.mean(f_hub[5:, side])
            we_sh = 0.22 if side == 0 else 0.08
            f_hub[5:, side] = (1.0 - we_sh) * f_hub[5:, side] + we_sh * we_peers
        f_hub /= np.exp(np.log(f_hub).mean(axis=0, keepdims=True))

        # Direct-metric competition-reward refinement anchored smoothly to f_hub
        for side, w_base in enumerate((wd_p, wd_r)):
            b0 = np.log(f_hub[:, side])
            ratio_wk = np.clip(exp_no_wk[:, side] / cap[:, side].clip(1.0), 0.30, 3.00)
            p_dow = 65.0 * max(float(w_base.sum()), 1.0) * np.eye(7)
            coef, nit = gam_lbfgs_fit(
                dow_eye, ratio_wk, w_base, p_dow, prior=b0, init=b0, bound=0.75, maxiter=20, free_intercept=True
            )
            nit_total += nit
            coef -= coef.mean()
            factors[:, side] = np.exp(coef)
        week = week_path(c, factors, False)

        # 2. Direct-metric Cyclic P-Spline DOM optimization (orthogonalized to level)
        exp_no_dom = level * week[:n] * event[:n]
        for side, dom_x, wm_s, reg0 in (
            (0, dom_x_p, wm_p, reg_dom_p0),
            (1, dom_x_r, wm_r, reg_dom_r0),
        ):
            xc = dom_x - np.average(dom_x[:n], axis=0, weights=wm_s)
            y_log = np.log(np.clip(cap[:, side] / exp_no_dom[:, side].clip(1.0), 0.40, 1.90))
            y_log = y_log - np.average(y_log, weights=wm_s)
            gram = xc[:n].T * wm_s
            b0 = np.linalg.solve(gram @ xc[:n] + reg0, gram @ y_log)
            ratio_dom = np.clip(exp_no_dom[:, side] / cap[:, side].clip(1.0), 0.40, 2.20)
            p_dom = 22.0 * (reg0 + 0.22 * max(float(wm_s.sum()), 1.0) * np.eye(xc.shape[1]))
            coef, nit = gam_lbfgs_fit(
                xc[:n], ratio_dom, wm_s, p_dom, prior=b0, init=b0, bound=0.35, maxiter=20, free_intercept=True
            )
            nit_total += nit
            effect = np.exp(xc @ coef)
            atten = role if side == 0 else np.where(c.holiday.to_numpy(), 0.30, 1.0)
            hi = 1.11 if side == 1 else 1.50
            month[:, side] = np.clip(effect, 0.65, hi) ** (0.80 * atten)

        # 3. Direct-metric Orthogonal Chinese Event optimization (domain-prior centered)
        work_lvl = factors[:5].mean(axis=0)
        off_lvl = factors[5:].mean(axis=0)
        prior = np.ones((event_x.shape[1], 2))
        prior[3] = (off_lvl / work_lvl) ** 0.40       # mk_only
        prior[4] = np.array([1.01, 1.18])             # mk_post
        prior[5] = np.array([1.07, 1.00])             # post_only
        log_prior = np.log(prior)
        ev_pen_ridge = np.array([3.0, 1.0, 3.0, 6.0, 5.0, 9.0, 3.0, 6.0, 3.0, 3.0])

        exp_no_ev = level * week[:n] * month[:n]
        ev_coefs = np.zeros((event_x.shape[1], 2))
        ev_mask = event_x[:n].sum(axis=1) > 0
        for side in (0, 1):
            ratio_ev = np.clip(exp_no_ev[:, side] / cap[:, side].clip(1.0), 0.30, 2.50)
            w_ev = we * ev_mask.astype(float)
            if w_ev.sum() > 0:
                y_ev = np.log(np.clip(cap[:, side] / exp_no_ev[:, side].clip(1.0), 0.30, 2.25))
                gram = event_x[:n].T * w_ev
                b0 = log_prior[:, side] + np.linalg.solve(
                    gram @ event_x[:n] + np.diag(ev_pen_ridge),
                    gram @ (y_ev - event_x[:n] @ log_prior[:, side]),
                )
                coef, nit = gam_lbfgs_fit(
                    event_x[:n],
                    ratio_ev,
                    w_ev,
                    np.diag(55.0 * ev_pen_ridge),
                    prior=b0,
                    init=b0,
                    bound=0.65,
                    maxiter=20,
                )
                nit_total += nit
                ev_coefs[:, side] = coef
            else:
                ev_coefs[:, side] = log_prior[:, side]

        ev_coefs[5] = np.clip(ev_coefs[5], -0.04, 0.14)
        event = np.clip(np.exp(event_x @ ev_coefs), 0.40, 1.75)
        event[c.pre1.to_numpy(), 0] = np.minimum(event[c.pre1.to_numpy(), 0], 0.88)
        event[c.pre1.to_numpy(), 1] = np.maximum(event[c.pre1.to_numpy(), 1], 0.94)
        event[c.pre2.to_numpy(), 0] = np.maximum(event[c.pre2.to_numpy(), 0], 1.00)

        level = 0.45 * rolling_level(cap / (week[:n] * month[:n]), use) + 0.55 * local

    return week, month * event, factors, ordinary, nit_total


def _gam_channel_redeem(t, c, y_card_r, cap_r, monthly_event_r, ordinary, age, valid, h, r_q_shift):
    """Two-channel Redeem forecast (bank-card vs retail+wallet) using direct-metric GAM DOW."""
    n = len(t)
    retail = (t["consume_amt"] + t["tftobal_amt"]).to_numpy(float).clip(1.0)
    card_raw = t["tftocard_amt"].to_numpy(float).clip(1.0)
    card_cap = np.maximum(cap_r - retail, 0.25 * card_raw)
    card_lv = card_raw * y_card_r

    dow = c.dow.to_numpy()
    dow_eye = np.eye(7)[dow[:n]]
    use = ordinary[:n]
    regime = np.where(t.index >= "2014-04-01", 1.0, np.where(t.index >= MATURE, 0.50, 0.12))
    q_shock = (t.index >= MATURE) & c.is_quarter_end_month.to_numpy()[:n] & (c.dom.to_numpy()[:n] >= 13)
    wd_c = np.exp2(-age / 55.0) * regime * use * np.where(q_shock, 0.35, 1.0)
    wd_r = np.exp2(-age / 55.0) * regime * use
    bal_scale = np.clip(t["tBalance"].iat[-1] / t["yBalance"].to_numpy(float).clip(1.0), 0.5, 2.0)

    total_fc = np.zeros((len(QUANTILES), h))
    qs_r = tuple(q + r_q_shift for q in QUANTILES)

    for is_card, ch_dow_src, ch_lv_src, w_d, b_el in (
        (True, card_cap, card_lv, wd_c, 0.40),
        (False, retail, retail, wd_r, 0.25),
    ):
        loc0 = rolling_level(ch_dow_src[:, None], use)[:, 0]
        loc = loc0.copy()
        f = np.ones(7)
        for _ in range(2):
            exp_ch = loc * monthly_event_r[:n]
            f_h = np.ones(7)
            for d in range(7):
                m_d = (dow[:n] == d) & use
                wd_day = w_d * (dow[:n] == d)
                lr = np.log(np.clip(ch_dow_src / exp_ch.clip(1.0), 0.30, 2.60))
                if m_d.sum() >= 5:
                    med = np.median(lr[m_d])
                    lr = np.clip(lr, med - 0.28, med + 0.28)
                f_h[d] = np.exp(wd_day @ lr / max(float(wd_day.sum()), 1e-9))
            wk_p = np.mean(f_h[:5])
            f_h[:5] = 0.80 * f_h[:5] + 0.20 * wk_p
            we_p = np.mean(f_h[5:])
            we_sh = 0.15 if is_card else 0.22
            f_h[5:] = (1.0 - we_sh) * f_h[5:] + we_sh * we_p
            f_h /= np.exp(np.log(f_h).mean())
            b0 = np.log(f_h)
            ratio = np.clip(exp_ch / ch_dow_src.clip(1.0), 0.30, 3.00)
            p_ch = 65.0 * max(float(w_d.sum()), 1.0) * np.eye(7)
            coef, _ = gam_lbfgs_fit(
                dow_eye, ratio, w_d, p_ch, prior=b0, init=b0, bound=0.70, maxiter=20, free_intercept=True
            )
            coef -= coef.mean()
            f = np.exp(coef)
            wk_tmp = week_path(c, f[:, None], False)[:, 0]
            loc = 0.55 * rolling_level((ch_dow_src / (wk_tmp[:n] * monthly_event_r[:n]))[:, None], use)[:, 0] + 0.45 * loc0

        wk = week_path(c, f[:, None], False)[:, 0]
        adj_ch = ch_lv_src / (wk[:n] * monthly_event_r[:n]) * (bal_scale ** b_el)
        lv = multiwindow_levels(np.log(adj_ch.clip(1.0)), age, valid, qs_r, center_w=0.18)
        total_fc += lv[:, None] * (wk[n:] * monthly_event_r[n:])[None, :]
    return total_fc


def _cat4_lift(t, c, adj, projection, age, valid, quantiles=QUANTILES, center_w=0.22):
    """Continuity-audited incremental category4 Redeem lift (0.0 Purchase diff)."""
    n = len(t)
    h = len(c) - n
    retention = np.select([c.holiday.to_numpy(), c.work.to_numpy()], [0.73, 1.0], default=0.90)
    lift = np.zeros((len(quantiles), h))
    if not gate_signal(t):
        return lift
    retail_c4 = t["category4"].to_numpy(float) / retention[:n]
    baseline = retail_c4[-98:-14].mean()
    gross = max(0.0, retail_c4[-7:].mean() - baseline)
    absorbed_days = np.maximum(0.0, retail_c4 - baseline) * (age < 14) * retention[:n]
    clean = adj[:, 1].copy()
    clean *= np.clip(1.0 - absorbed_days / t["total_redeem_amt"].to_numpy(float).clip(1.0), 0.30, 1.0)
    lv_with = multiwindow_levels(np.log(adj[:, 1:].clip(1.0)), age, valid, quantiles, center_w)[:, 0]
    lv_clean = multiwindow_levels(np.log(clean[:, None].clip(1.0)), age, valid, quantiles, center_w)[:, 0]
    embedded = (lv_with - lv_clean) * np.mean(projection[:, 1] / retention[n:])
    remainder = np.clip(0.72 * (gross - embedded), 0.0, 0.065 * t["total_redeem_amt"].tail(56).mean())
    lift = remainder[:, None] * retention[n:][None, :]
    return lift


def gam_candidates(t, future, half=55.0):
    """Generate quantile-indexed GAM candidate forecasts + incremental cat4 lift."""
    n, h = len(t), len(future)
    c = pd.concat([calendar(t.index), calendar(future, future=True)])
    cap = t[CAPS].to_numpy(float)
    week, monthly_event, factors, ordinary, nit_total = gam_seasonality(t, c, cap, half)
    shape = week * monthly_event
    restore = whale(t, c, ordinary)

    age = (t.index[-1] - t.index).days.to_numpy(float)
    valid = ordinary[:n] & (t.index >= MATURE)
    if valid.sum() < 5:
        valid = ordinary[:n]

    # Historical quarter-end destressing (strictly <= cutoff_date)
    clean_y, card_p, destr_ratio = clean_targets(t, c, mode="cap")
    raw = t[TARGETS].to_numpy(float)
    innovation = np.clip(raw / cap.clip(1.0) / restore[:n], 0.70, 1.35)
    cap_clean_r = cap[:, 1] * destr_ratio
    y_destr = np.column_stack([cap[:, 0], cap_clean_r])
    adj = y_destr / shape[:n] * innovation
    adj[:, 1] *= np.clip(t["tBalance"].iat[-1] / t["yBalance"].to_numpy(float).clip(1.0), 0.5, 2.0) ** 0.40

    r_q_shift = -0.025
    qs_r = tuple(q + r_q_shift for q in QUANTILES)
    lv_p = multiwindow_levels(np.log(adj[:, :1].clip(1.0)), age, valid, QUANTILES, center_w=0.25)
    lv_r = multiwindow_levels(np.log(adj[:, 1:].clip(1.0)), age, valid, qs_r, center_w=0.18)
    lv = np.concatenate([lv_p, lv_r], axis=1)

    projection = shape[n:] * restore[n:]
    pred = lv[:, None, :] * projection[None, :, :]

    # Blend two-channel GAM Redeem on mature horizons
    maturity = np.clip(((t.index[-1] - MATURE).days - 28.0) / 35.0, 0.0, 1.0)
    eff_w = 0.45 * maturity
    if eff_w > 0.0:
        ch_fc = _gam_channel_redeem(
            t, c, destr_ratio, cap[:, 1].clip(1.0), monthly_event[:, 1], ordinary, age, valid, h, r_q_shift
        )
        pred[:, :, 1] = (pred[:, :, 1] ** (1.0 - eff_w)) * (ch_fc ** eff_w)

    # Net-flow / cash-flow Purchase anchor + short-term Purchase trend
    net = clean_y[:, 0] - clean_y[:, 1]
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
    p_cash = np.clip((cash_r + net_est) / mean[:, 0].clip(1.0), 0.63, 1.45)
    pred[:, :, 0] *= p_cash[:, None] ** 0.48

    # Settled-balance acceleration impulse on ordinary workdays
    stock = t["tBalance"].to_numpy(float)
    last, mid, old = stock[-7:].mean(), stock[-21:-14].mean(), stock[-49:-42].mean()
    accel = np.log(last / mid) - 0.5 * np.log(mid / old)
    impulse = np.clip(accel, -0.09, 0.09) * maturity
    work = c.eval_slice.iloc[n:].eq("normal_workday").to_numpy()[:, None]
    pred *= np.exp(work * impulse * np.array([1.0, -0.55]))[None, :, :]

    # Ex-category4 Redeem cooling momentum
    r_ex4 = (t["total_redeem_amt"] - t["category4"]).to_numpy(float).clip(1.0)
    r_mom = np.log(r_ex4[-7:].mean() / r_ex4[-28:].mean())
    if r_mom < 0.0:
        decay = np.exp2(-np.arange(1, h + 1) / 21.0)
        pred[:, :, 1] *= np.exp(np.clip(0.28 * r_mom * maturity, -0.07, 0.0) * decay)[None, :]

    # Short-horizon AR(1) persistence (h=1..7)
    pred *= np.exp(ref.short_horizon_ar1(t, adj, valid, ordinary, h, scale=0.35)[None, :, :])

    lift = _cat4_lift(t, c, adj, projection, age, valid, QUANTILES, center_w=0.22)
    return pred, lift, nit_total


def gam_calibrated(t, dates):
    """Inner-origin direct-metric quantile + global/DOW calibration for GAM v2."""
    utility = np.zeros((len(QUANTILES), 2))
    origins, residuals = [], []
    for end in pd.date_range(INNER_START, t.index[-1] - 14 * DAY, freq="14D"):
        val = t.loc[end + DAY : end + 14 * DAY]
        if len(val) != 14 or end not in t.index:
            continue
        if (val.index >= "2014-06-11").any() and (val.index <= "2014-06-30").any():
            continue
        origins.append(end.date().isoformat())
        future = pd.date_range(end + DAY, periods=30)
        pred, lift, _ = gam_candidates(t.loc[:end], future, 55.0)
        pred[:, :, 1] += lift
        ratio = pred[:, : len(val)] / val[TARGETS].to_numpy(float)[None, :, :]
        utility += smooth_reward(ratio - 1.0).mean(axis=1)
        residuals.append(pd.DataFrame(ratio[1], index=val.index))

    prior = np.array([0.22, 0.56, 0.22])[:, None]
    weight = prior * np.exp((utility - utility.max(axis=0, keepdims=True)) * 18.0 / (len(origins) + 2.0))
    weight /= weight.sum(axis=0, keepdims=True)

    pred, lift, nit_total = gam_candidates(t, dates, 55.0)
    base = np.sum(pred * weight[:, None, :], axis=0)
    add = weight[:, 1] @ lift

    adjustment = np.ones_like(base)
    if residuals:
        ratios = pd.concat(residuals)
        grid = np.linspace(-0.060, 0.060, 25)
        observed = ratios.to_numpy()

        def posterior(sample, prior_p):
            u = smooth_reward(np.exp(grid[:, None, None]) * sample[None, :, :] - 1.0).sum(axis=1)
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

    audit = dict(
        inner_origins=origins,
        quantiles=list(QUANTILES),
        weights=weight.tolist(),
        calibration_mean=adjustment.mean(axis=0).tolist(),
        cyclic_knots=[10, 6],
        lbfgs_iterations=nit_total,
    )
    return base, add, audit


@threadpool_limits.wrap(limits=1)
def r7_d1_spline_gam_v2(train_df, future_df, cutoff_date, *, ledger=None, gate=True):
    t, dates = prepare_inputs(train_df, future_df, cutoff_date)
    base, add, audit = gam_calibrated(t, dates)
    if gate:
        base[:, 1] += add
    out = pd.DataFrame(base, columns=PRED)
    out.insert(0, "report_date", dates)
    out.attrs.update(audit, redeem_break_gate=gate_signal(t))
    return out


# ---------------------------------------------------------------------------
# Model 2: r7_d2_direct_metric_ml_v2 (12/13-Feature Direct-Metric Residual ML)
# ---------------------------------------------------------------------------

def _ml_anchor(t, dates):
    """Fast, strictly causal decoupled structural anchor (calendar + level + cash-flow + cat4).

    Intentionally excludes hand-tuned macro/AR(1)/cooling/inner-calibration heuristics so
    the Direct-Metric Residual ML ensemble learns those nonlinear dynamics end-to-end.
    """
    n, h = len(t), len(dates)
    c = pd.concat([calendar(t.index), calendar(dates, future=True)])
    cap = t[CAPS].to_numpy(float)
    week, monthly_event, _, ordinary = ref.seasonality(t, c, cap, 55.0, False)
    shape = week * monthly_event
    restore = whale(t, c, ordinary)

    age = (t.index[-1] - t.index).days.to_numpy(float)
    valid = ordinary[:n] & (t.index >= MATURE)
    if valid.sum() < 5:
        valid = ordinary[:n]

    clean_y, card_p, destr_ratio = clean_targets(t, c, mode="cap")
    raw = t[TARGETS].to_numpy(float)
    innovation = np.clip(raw / cap.clip(1.0) / restore[:n], 0.70, 1.35)
    cap_clean_r = cap[:, 1] * destr_ratio
    y_destr = np.column_stack([cap[:, 0], cap_clean_r])
    adj = y_destr / shape[:n] * innovation
    adj[:, 1] *= np.clip(t["tBalance"].iat[-1] / t["yBalance"].to_numpy(float).clip(1.0), 0.5, 2.0) ** 0.40

    lv_p = multiwindow_levels(np.log(adj[:, :1].clip(1.0)), age, valid, (0.50,), center_w=0.25)[0]
    lv_r = multiwindow_levels(np.log(adj[:, 1:].clip(1.0)), age, valid, (0.465,), center_w=0.18)[0]
    lv = np.array([lv_p[0], lv_r[0]])

    projection = shape[n:] * restore[n:]
    pred = lv[None, :] * projection

    # Two-channel Redeem anchor on mature origins
    maturity = np.clip(((t.index[-1] - MATURE).days - 28.0) / 35.0, 0.0, 1.0)
    eff_w = 0.45 * maturity
    if eff_w > 0.0:
        y_cap = np.column_stack([cap[:, 0], cap_clean_r])
        ch_fc = ref.channel_redeem(t, c, y_cap, cap, monthly_event, ordinary, age, valid, h, -0.030, False)[1]
        pred[:, 1] = (pred[:, 1] ** (1.0 - eff_w)) * (ch_fc ** eff_w)

    # Cash-flow net-subscription reconciliation + short-term Purchase trend
    net = clean_y[:, 0] - clean_y[:, 1]
    net_est = np.average([net[-k:].mean() for k in (7, 21, 35)], weights=(0.50, 0.33, 0.17))
    net_est *= 14.0 * (-np.expm1(-h / 14.0)) / h
    recent = adj[valid & (age < 14), 0]
    previous = adj[valid & (age >= 14) & (age < 42), 0]
    if len(recent) >= 4 and len(previous) >= 4:
        pred[:, 0] *= np.clip(np.median(recent) / np.median(previous), 0.72, 1.32) ** 0.50
    cash_days = (age >= 14) & (age < 60) & valid
    older = np.median(adj[cash_days, 1]) if cash_days.any() else lv[1]
    cash_r = np.sqrt(pred[:, 1].mean() * older * projection[:, 1].mean())
    p_cash = np.clip((cash_r + net_est) / max(pred[:, 0].mean(), 1.0), 0.63, 1.45)
    pred[:, 0] *= p_cash ** 0.48

    # Settled-balance acceleration impulse on ordinary workdays
    stock = t["tBalance"].to_numpy(float)
    last, mid, old = stock[-7:].mean(), stock[-21:-14].mean(), stock[-49:-42].mean()
    accel = np.log(last / mid) - 0.5 * np.log(mid / old)
    impulse = np.clip(accel, -0.09, 0.09) * maturity
    work = c.eval_slice.iloc[n:].eq("normal_workday").to_numpy()[:, None]
    pred *= np.exp(work * impulse * np.array([1.0, -0.55]))

    # Ex-category4 Redeem cooling momentum (captures post-shock normalization cleanly)
    r_ex4 = (t["total_redeem_amt"] - t["category4"]).to_numpy(float).clip(1.0)
    r_mom_raw = np.log(r_ex4[-7:].mean() / r_ex4[-28:].mean())
    if r_mom_raw < 0.0:
        decay = np.exp2(-np.arange(1, h + 1) / 21.0)
        pred[:, 1] *= np.exp(np.clip(0.28 * r_mom_raw * maturity, -0.07, 0.0) * decay)

    # Light short-horizon AR(1) anchor persistence (h=1..7)
    pred *= np.exp(ref.short_horizon_ar1(t, adj, valid, ordinary, h, scale=0.35))

    lift = _cat4_lift(t, c, adj, projection, age, valid, (0.50,), center_w=0.22)[0]
    x = _ml_features(t, dates, c, shape, adj, ordinary[:n])
    return pred, lift, x


def _ml_features(t, dates, c, shape, adj, ord_hist):
    """Build the 13 compact, strictly causal high-signal features."""
    n = len(t)
    h = np.arange(1, len(dates) + 1, dtype=float)
    f = c.iloc[n:]

    # Trailing 7d vs 28d deseasonalized momentum on ordinary days (ex-cat4 on Redeem)
    idx_ord = np.flatnonzero(ord_hist)
    recent_mask = ord_hist & (np.arange(n) >= n - 7)
    base_mask = ord_hist & (np.arange(n) >= n - 28)
    p_ser = adj[:, 0]
    r_ex4 = (t["total_redeem_amt"] - t["category4"]).to_numpy(float).clip(1.0) / shape[:n, 1]
    p_rec = p_ser[recent_mask] if recent_mask.sum() >= 2 else p_ser[idx_ord[-5:]]
    p_bas = p_ser[base_mask] if base_mask.sum() >= 5 else p_ser[idx_ord[-20:]]
    r_rec = r_ex4[recent_mask] if recent_mask.sum() >= 2 else r_ex4[idx_ord[-5:]]
    r_bas = r_ex4[base_mask] if base_mask.sum() >= 5 else r_ex4[idx_ord[-20:]]
    p_mom = float(np.clip(np.log(np.median(p_rec) / max(np.median(p_bas), 1e-6)), -0.35, 0.35))
    r_mom = float(np.clip(np.log(np.median(r_rec) / max(np.median(r_bas), 1e-6)), -0.35, 0.35))

    w = t.iloc[-28:]
    r_sum = max(float(w["total_redeem_amt"].sum()), 1.0)
    consume_share = float(w["consume_amt"].sum() / r_sum)
    card_share = float(w["tftocard_amt"].sum() / r_sum)
    yield_minus_1m = float((t["mfd_7daily_yield"] - t["Interest_1_M"]).iloc[-7:].mean())
    week_minus_3m = float((t["Interest_1_W"] - t["Interest_3_M"]).iloc[-7:].mean())
    stock_vel = float(np.clip(np.log(w["tBalance"].tail(7).mean() / max(w["tBalance"].mean(), 1.0)), -0.25, 0.25))

    dow = f.dow.to_numpy(float)
    dom_frac = (f.dom.to_numpy(float) - 1.0) / (f.index.days_in_month.to_numpy(float) - 1.0)
    is_mon_late = ((f.dow.to_numpy() == 0) & (f.dom.to_numpy() >= 23)).astype(float)
    event_code = np.select(
        [f.holiday.to_numpy(), f.pre1.to_numpy(), f.pre2.to_numpy(), f.makeup.to_numpy(), f.post.to_numpy()],
        [-2.0, -1.0, -0.5, 1.0, 2.0],
        default=0.0,
    )
    cols = [
        dow,
        dom_frac,
        is_mon_late,
        event_code,
        np.exp(-h / 7.0),
        np.exp(-h / 14.0),
        p_mom,
        r_mom,
        consume_share,
        card_share,
        yield_minus_1m,
        week_minus_3m,
        stock_vel,
    ]
    return np.column_stack(np.broadcast_arrays(*cols)).astype(float)


def ml_taper(x):
    """Horizon taper bounded in (0.35, 1.0] using exp(-h/14)."""
    return 0.35 + 0.65 * x[:, 5]


def ml_derivatives(raw, ratio, taper_w):
    """Exact Bayes-smoothed competition loss gradient and positive MM/IRLS Newton Hessian."""
    z = np.tanh(raw)
    scale = 0.10 * taper_w
    fitted = ratio * (1.0 + scale * z)
    prime = ratio * scale * (1.0 - z * z)
    rel = fitted - 1.0
    loss, grad_r = smooth_comp_loss(rel, eps=0.04)
    g = grad_r * prime
    # Positive MM/IRLS curvature majorizer + floor for stable Newton leaf updates
    mm_curv = np.abs(grad_r) / np.maximum(np.abs(rel), 0.025)
    h_floor = np.maximum(0.20 * (ratio * scale) ** 2, 0.006)
    h = np.maximum(mm_curv * (prime * prime), h_floor)
    return loss, g, h


class CatDirectMetric:
    """Stateless CatBoost direct-metric objective (safe for chunking & subsampling)."""

    def __init__(self, effective_taper=0.72):
        self.effective_taper = float(effective_taper)

    def calc_ders_range(self, approxes, targets, weights):
        a = np.asarray(approxes, dtype=float)
        y = np.asarray(targets, dtype=float)
        _, grad, hess = ml_derivatives(a, y, self.effective_taper)
        if weights is not None:
            w = np.asarray(weights, dtype=float)
            grad = grad * w
            hess = hess * w
        return list(zip(-grad, -hess))


def _ridge_design(x, center, sd):
    """Smooth nonlinear + interaction design derived strictly from the 13 input features."""
    z = np.clip((x - center) / sd, -3.0, 3.0)
    # Orthogonalize calendar encodings cleanly for Ridge
    ang = 2.0 * np.pi * x[:, 0] / 7.0
    is_hol = (x[:, 3] <= -1.5).astype(float)
    is_pre = ((x[:, 3] > -1.5) & (x[:, 3] < -0.2)).astype(float)
    is_ret = (x[:, 3] >= 0.5).astype(float)
    # Continuous scaled signals (indices 1,2,4..12)
    z_cont = z[:, [1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 12]]
    d7 = x[:, 4:5]
    d14 = x[:, 5:6]
    return np.column_stack([
        np.ones(len(x)),
        np.sin(ang),
        np.cos(ang),
        is_hol,
        is_pre,
        is_ret,
        z_cont,
        d7 * z[:, [6, 7, 12]],           # short-horizon momentum & stock velocity
        d14 * z[:, [8, 9, 10, 11]],      # medium-horizon shares & yield spreads
        x[:, 2] * z[:, 1],               # Monday late-DOM interaction
        np.sin(ang) * z[:, 1],           # DOW x DOM phase interaction
    ])


class ResidualEnsemble:
    """Low-variance 3-learner ensemble: Ridge-Interaction + depth-2 LightGBM + depth-2 CatBoost."""

    def __init__(self, x, ratio, sample_w):
        self.center = x.mean(axis=0)
        self.sd = np.maximum(x.std(axis=0), 0.05)
        tw = ml_taper(x)
        sw = np.asarray(sample_w, dtype=float)
        sw = sw / max(float(sw.mean()), 1e-9)

        # 1. Direct-metric Ridge-Interaction via L-BFGS-B
        design = _ridge_design(x, self.center, self.sd)
        n_obs = float(len(x))
        reg = 0.35 * np.ones(design.shape[1])
        reg[0] = 0.18

        def ridge_obj(beta):
            loss, grad, _ = ml_derivatives(design @ beta, ratio, tw)
            val = float((sw @ loss) / n_obs + 0.5 * (reg @ (beta * beta)))
            g_vec = (design.T @ (sw * grad)) / n_obs + reg * beta
            return val, g_vec

        self.beta = minimize(
            ridge_obj,
            np.zeros(design.shape[1]),
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": 55, "ftol": 1e-10},
        ).x

        # 2. Multi-seed depth-2 LightGBM + depth-2 CatBoost
        def lgb_obj(raw, dataset):
            _, g, h = ml_derivatives(raw, dataset.get_label(), tw)
            return g * sw, h * sw

        self.lgbs = []
        self.cats = []
        min_leaf = max(22, len(x) // 14)
        ds = lgb.Dataset(x, label=ratio, free_raw_data=False)
        for seed in ML_SEEDS:
            params = dict(
                objective=lgb_obj,
                num_leaves=4,
                max_depth=2,
                learning_rate=0.075,
                min_data_in_leaf=min_leaf,
                lambda_l2=6.0,
                verbosity=-1,
                feature_fraction=0.80,
                bagging_fraction=0.80,
                bagging_freq=1,
                num_threads=1,
                seed=seed,
                deterministic=True,
                force_col_wise=True,
            )
            self.lgbs.append(lgb.train(params, ds, num_boost_round=28))

            cat = CatBoostRegressor(
                loss_function=CatDirectMetric(float(tw.mean())),
                eval_metric="RMSE",
                iterations=28,
                depth=2,
                learning_rate=0.075,
                random_seed=seed,
                thread_count=1,
                allow_writing_files=False,
                verbose=False,
                l2_leaf_reg=6.0,
                boost_from_average=False,
                leaf_estimation_iterations=1,
                leaf_estimation_method="Newton",
                bootstrap_type="Bernoulli",
                subsample=0.80,
            )
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message=".*(optimize|numba|Numba).*")
                cat.fit(x, ratio, sample_weight=sw * (tw / max(float(tw.mean()), 1e-6)))
            self.cats.append(cat)

    def predict(self, x):
        ridge_raw = _ridge_design(x, self.center, self.sd) @ self.beta
        lgb_raw = np.mean([m.predict(x, num_threads=1) for m in self.lgbs], axis=0)
        cat_raw = np.mean([m.predict(x, thread_count=1) for m in self.cats], axis=0)
        raw = 0.35 * ridge_raw + 0.325 * lgb_raw + 0.325 * cat_raw
        return 0.10 * ml_taper(x) * np.tanh(raw)


class TrainingCache:
    """Strictly causal hash-keyed cache for settled expanding-origin blocks and ML fits."""

    def __init__(self):
        self.blocks = {}
        self.fits = {}

    def block(self, t, end):
        prefix = t.loc[:end]
        digest = hashlib.sha256(pd.util.hash_pandas_object(prefix).values.tobytes()).digest()
        key = (end, digest)
        if key not in self.blocks:
            dates = pd.date_range(end + DAY, periods=30)
            base, lift, x = _ml_anchor(prefix, dates)
            base_gated = base.copy()
            base_gated[:, 1] += lift
            self.blocks[key] = (x, base_gated, dates)
        return self.blocks[key]

    def fit(self, blocks, as_of_cutoff):
        xs = np.concatenate([b["x"] for b in blocks], axis=0)
        ratios = np.concatenate([b["ratio"] for b in blocks], axis=0)
        dates = pd.DatetimeIndex(np.concatenate([b["dates"] for b in blocks]))
        if dates.max() > as_of_cutoff:
            raise ValueError("Unsettled target date in ML training blocks")

        # Causal sample weighting: mature regime, recency decay, dedup overlapping dates,
        # downweight Spring Festival & historical quarter-end bank-run shocks on Redeem
        counts = pd.Series(dates).value_counts().reindex(dates).to_numpy(float)
        age = np.asarray((as_of_cutoff - dates).days, dtype=float)
        is_sf = (dates >= pd.Timestamp("2014-01-25")) & (dates <= pd.Timestamp("2014-02-10"))
        is_q_shock = ((dates.month == 3) | (dates.month == 6)) & (dates.day >= 13)
        base_w = np.exp2(-age / 110.0) * np.where(dates >= MATURE, 1.0, 0.20) * np.where(is_sf, 0.10, 1.0) / counts
        w_p = base_w.copy()
        w_r = base_w * np.where(is_q_shock, 0.02, 1.0)

        key = hashlib.sha256(
            xs.tobytes() + ratios.tobytes() + w_p.tobytes() + w_r.tobytes()
        ).digest()
        if key not in self.fits:
            self.fits[key] = (
                ResidualEnsemble(xs, ratios[:, 0], w_p),
                ResidualEnsemble(xs, ratios[:, 1], w_r),
            )
        return self.fits[key]


def ml_forecast(t, dates, gate, cache):
    cutoff = t.index[-1]
    base, lift, x_future = _ml_anchor(t, dates)

    # Build strictly settled 30-day expanding-origin training blocks every 7 days from 2014-02-01
    train_blocks = []
    for end in pd.date_range("2014-02-01", cutoff - 30 * DAY, freq="7D"):
        if end not in t.index:
            continue
        bx, b_fc, b_dates = cache.block(t, end)
        truth = t.loc[b_dates, TARGETS].to_numpy(float)
        train_blocks.append(dict(end=end, x=bx, ratio=b_fc / truth, dates=b_dates))

    # Inner validation strictly on settled mature origins >= 2014-04-15 (at least 14 settled days <= cutoff)
    val_gains_p, val_gains_r, val_weights_p, val_weights_r, val_origins = [], [], [], [], []
    val_base_p, val_base_r = [], []
    for end in pd.date_range(INNER_START, cutoff - 14 * DAY, freq="14D"):
        if end not in t.index:
            continue
        eligible = [b for b in train_blocks if b["dates"][-1] <= end]
        n_mat = sum(1 for b in eligible if b["dates"][-1] >= pd.Timestamp("2014-04-01"))
        if len(eligible) < 4 or n_mat < 2:
            continue
        vx, v_fc, v_dates = cache.block(t, end)
        settled_mask = v_dates <= cutoff
        if settled_mask.sum() < 14:
            continue
        s_dates = v_dates[settled_mask]
        s_x = vx[settled_mask]
        s_ratio = v_fc[settled_mask] / t.loc[s_dates, TARGETS].to_numpy(float)
        models = cache.fit(eligible, end)
        pred_delta = np.column_stack([m.predict(s_x) for m in models])

        # Recency weight on validation origins; Winsorize per-origin gains so no single block hijacks alpha
        w_orig = float(np.exp2(-(cutoff - end).days / 90.0)) * min(1.0, n_mat / 4.0)
        sp = np.array([float(smooth_reward(s_ratio[:, 0] * (1.0 + a * pred_delta[:, 0]) - 1.0).mean()) for a in ALPHAS])
        val_base_p.append(sp[0])
        val_gains_p.append(np.clip(sp - sp[0], -0.010, 0.010))
        val_weights_p.append(w_orig)

        # Exclude June bank-run target days from Redeem alpha validation distortion
        r_ok = s_dates.month != 6
        if r_ok.sum() >= 10:
            sr = np.array([float(smooth_reward(s_ratio[r_ok, 1] * (1.0 + a * pred_delta[r_ok, 1]) - 1.0).mean()) for a in ALPHAS])
            val_base_r.append(sr[0])
            val_gains_r.append(np.clip(sr - sr[0], -0.010, 0.010))
            val_weights_r.append(w_orig)
        val_origins.append(end.date().isoformat())

    alpha_p, alpha_r = 0.0, 0.0
    mean_scores_p, mean_scores_r = [], []
    if len(val_gains_p) >= 2:
        gain_p = np.average(val_gains_p, axis=0, weights=val_weights_p)
        base_p = float(np.average(val_base_p, weights=val_weights_p))
        mean_scores_p = (base_p + gain_p).tolist()
        pen_p = gain_p - 0.008 * (ALPHAS ** 2) / (len(val_gains_p) + 1.0)
        best_p = int(np.argmax(pen_p))
        if pen_p[best_p] > 2e-4:
            alpha_p = float(ALPHAS[best_p])
    if len(val_gains_r) >= 2:
        gain_r = np.average(val_gains_r, axis=0, weights=val_weights_r)
        base_r = float(np.average(val_base_r, weights=val_weights_r))
        mean_scores_r = (base_r + gain_r).tolist()
        pen_r = gain_r - 0.004 * (ALPHAS ** 2) / (len(val_gains_r) + 1.0)
        best_r = int(np.argmax(pen_r))
        if pen_r[best_r] > 2e-4:
            alpha_r = float(ALPHAS[best_r])

    delta = np.zeros_like(base)
    if train_blocks and (alpha_p > 0.0 or alpha_r > 0.0):
        final_models = cache.fit(train_blocks, cutoff)
        if alpha_p > 0.0:
            delta[:, 0] = final_models[0].predict(x_future)
        if alpha_r > 0.0:
            delta[:, 1] = final_models[1].predict(x_future)

    # Gate affects ONLY the smooth incremental category4 Redeem lift (0.0 Purchase diff)
    anchor_gated = base.copy()
    anchor_gated[:, 1] += lift
    pred = base.copy()
    pred[:, 0] += alpha_p * anchor_gated[:, 0] * delta[:, 0]
    pred[:, 1] += alpha_r * anchor_gated[:, 1] * delta[:, 1]
    if gate:
        pred[:, 1] += lift

    audit = dict(
        alpha_p=alpha_p,
        alpha_r=alpha_r,
        alpha_scores_p=mean_scores_p,
        alpha_scores_r=mean_scores_r,
        features=list(FEATURES),
        anchor=anchor_gated.tolist(),
        n_train_blocks=len(train_blocks),
        validation_origins=val_origins,
        redeem_break_gate=gate_signal(t),
    )
    return pred, audit


@threadpool_limits.wrap(limits=1)
def r7_d2_direct_metric_ml_v2(train_df, future_df, cutoff_date, *, ledger=None, gate=True, cache=None):
    t, dates = prepare_inputs(train_df, future_df, cutoff_date)
    pred, audit = ml_forecast(t, dates, gate, cache if cache is not None else TrainingCache())
    out = pd.DataFrame(pred, columns=PRED)
    out.insert(0, "report_date", dates)
    out.attrs.update(audit)
    return out


MODELS = {fn.__name__: fn for fn in (r7_d1_spline_gam_v2, r7_d2_direct_metric_ml_v2)}
