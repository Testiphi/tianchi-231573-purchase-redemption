"""Round 8 Workstream W31D — Paradigm 4 TRUE Standalone Direct-Metric GAM & Non-Linear ML/Neural Models.

ZERO CLONING / ZERO IMPORT OF PERIODIC OR MICRO-LEDGER ANCHORS:
This module is 100% self-contained and does NOT import r6_decoupled_periodic,
r7_decoupled_periodic_v2, r8_periodic_clean, r6_micro_ledger, or r7_gam_ml_v2.

Exports two strictly causal, deterministic standalone forecasters:
1. r8_d1_standalone_tv_pspline_gam_cn:
   True Standalone Time-Varying-DOW Penalized Cyclic P-Spline GAM trained via
   direct L-BFGS-B optimization of the smooth C1 competition reward on causal
   local-level-normalized daily flows, with centered bounded time-varying weekday
   splines, 10-knot cyclic cubic B-spline DOM + 4-knot weekend x DOM tensor-product
   spline, hierarchical Chinese holiday & tiaoxiu basis (excluding CNY 2014-01-26
   makeup outlier), historical-only outflow-stress indicator (strictly zero on
   future dates), and causal category4 late-August step add-back.

2. r8_d2_standalone_direct_gbdt_mlp_cn:
   True Standalone Multi-Horizon Direct-Metric LightGBM + CatBoost + 2-Stage
   Bounded-Gate SiLU Residual MLP trained strictly <= cutoff_date on causal
   rolling-origin blocks directly under the smooth C1 competition objective:
   - 5-seed extra_trees LightGBM (Huber warm-start -> custom smooth C1 grad/hess),
   - 5-seed SymmetricTree CatBoost (Huber warm-start -> custom Newton smooth C1),
   - 5-seed 2-stage bounded-gate SiLU Residual MLP (analytical backprop on exact
     hybrid smooth C1 loss, deterministic seeded L-BFGS-B),
   combined 0.35 LGB + 0.20 CatBoost + 0.45 SiLU Residual MLP with causal
   category4 step add-back.
"""

from __future__ import annotations

import warnings
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.preprocessing import SplineTransformer
from threadpoolctl import threadpool_limits
import lightgbm as lgb
from catboost import CatBoostRegressor, Pool

from src.calendar_cn import build_calendar_df

# ---------------------------------------------------------------------------
# Smooth C1 Competition Loss (C1-continuous at e = 0 and e = 0.30)
# ---------------------------------------------------------------------------
_C1_TAPER = 0.285
_C1_LIMIT = 0.30
_C1_EXP_DEN = -np.expm1(-6.0 * _C1_LIMIT)

_WORKDAY_AVG_OH = np.array([0.2, 0.2, 0.2, 0.2, 0.2, 0.0, 0.0], dtype=float)
_WEEKEND_AVG_OH = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.5], dtype=float)
_D2_SEEDS = (19, 43, 71, 103, 137)


def _c1_interior(e: np.ndarray):
    """Competition surrogate reward on [0, TAPER]: 0.45*(1-e/0.3)^1.5 + 0.30*(1-e/0.3)^2 + 0.25*exp."""
    u = 1.0 - e / _C1_LIMIT
    val = (
        0.45 * (u ** 1.5)
        + 0.30 * (u * u)
        + 0.25 * (np.exp(-6.0 * e) - np.exp(-6.0 * _C1_LIMIT)) / _C1_EXP_DEN
    )
    d = -(0.675 * np.sqrt(u) + 0.60 * u) / _C1_LIMIT - 1.5 * np.exp(-6.0 * e) / _C1_EXP_DEN
    dd = (0.3375 / np.sqrt(u) + 0.60) / (_C1_LIMIT ** 2) + 9.0 * np.exp(-6.0 * e) / _C1_EXP_DEN
    return val, d, dd


def smooth_c1_loss(z: np.ndarray, near: float = 0.015):
    """Negative smooth C1 competition reward wrt log-ratio error z = log(pred / true).

    Returns (loss, grad, hess) wrt z. Smoothly C1-rounded at |exp(z)-1| < near
    and cubically tapered to 0 across [TAPER, LIMIT].
    """
    z_clip = np.clip(z, -20.0, 20.0)
    ratio = np.exp(z_clip)
    r = ratio - 1.0
    a = np.abs(r)
    s = np.minimum(a / near, 1.0)
    e = a * s * (2.0 - s)
    de = np.sign(r) * (4.0 * s - 3.0 * s * s)
    dde = np.where(a < near, (4.0 - 6.0 * s) / near, 0.0)

    val, slope, curv = _c1_interior(np.minimum(e, _C1_TAPER))
    width = _C1_LIMIT - _C1_TAPER
    v_t, d_t, _ = _c1_interior(_C1_TAPER)
    A = 3.0 * v_t + width * d_t
    B = -2.0 * v_t - width * d_t
    u = np.clip((_C1_LIMIT - e) / width, 0.0, 1.0)
    edge = e >= _C1_TAPER
    val = np.where(edge, u * u * (A + B * u), val)
    slope = np.where(edge, -u * (2.0 * A + 3.0 * B * u) / width, slope)
    curv = np.where(edge, np.where(e < _C1_LIMIT, (2.0 * A + 6.0 * B * u) / (width ** 2), 0.0), curv)

    g = -slope * de * ratio
    h = -(curv * (de ** 2) + slope * dde) * (ratio ** 2) + g
    return -val, g, h


def _pseudo_huber(z: np.ndarray, delta: float = 0.05):
    u = z / delta
    sq = np.sqrt(1.0 + u * u)
    return 5.0 * delta * (sq - 1.0), 5.0 * u / sq


def _hybrid_c1_mlp(z: np.ndarray, c1_w: float = 0.55, delta: float = 0.055):
    v1, g1, _ = smooth_c1_loss(z, near=0.035)
    vh, gh = _pseudo_huber(z, delta=delta)
    return c1_w * v1 + (1.0 - c1_w) * vh, c1_w * g1 + (1.0 - c1_w) * gh


def _tree_c1_grad_hess(z: np.ndarray, c1_w: float = 0.50, delta: float = 0.20):
    gh = np.clip(z, -delta, delta)
    hh = np.ones_like(z)
    _, g1, h1 = smooth_c1_loss(z, near=0.03)
    gc = g1 / 25.0
    hc = np.clip(h1 / 25.0, 0.8, 4.0)
    g = c1_w * gc + (1.0 - c1_w) * gh
    h = np.clip(c1_w * hc + (1.0 - c1_w) * hh, 0.85, 4.0)
    return g, h


def _fit_c1_scalar(
    log_u: np.ndarray,
    w: np.ndarray,
    kappa: float = 40.0,
    c1_blend: float = 0.90,
    n_prox: int = 4,
) -> float:
    """Strictly causal scalar log-level estimator minimizing proximal smooth C1 loss."""
    wn = w / np.sum(w)
    init = float(np.median(log_u))

    def h_obj(x):
        v, g = _pseudo_huber(x[0] - log_u, delta=0.05)
        return float(wn @ v), np.array([float(wn @ g)])

    r0 = minimize(
        h_obj,
        np.array([init]),
        jac=True,
        method="L-BFGS-B",
        bounds=[(init - 0.30, init + 0.30)],
        options={"maxiter": 60},
    )
    c_ref = float(r0.x[0])
    if c1_blend <= 0.0 or n_prox <= 0:
        return c_ref

    for _ in range(n_prox):
        def c1_obj(x):
            c = x[0]
            v1, g1, _ = smooth_c1_loss(c - log_u, near=0.015)
            vh, gh = _pseudo_huber(c - log_u, delta=0.05)
            v = c1_blend * v1 + (1.0 - c1_blend) * vh
            g = c1_blend * g1 + (1.0 - c1_blend) * gh
            diff = c - c_ref
            return float(wn @ v + 0.5 * kappa * diff * diff), np.array([float(wn @ g + kappa * diff)])

        r1 = minimize(
            c1_obj,
            np.array([c_ref]),
            jac=True,
            method="L-BFGS-B",
            bounds=[(c_ref - 0.15, c_ref + 0.15)],
            options={"maxiter": 60},
        )
        c_ref = float(r1.x[0])
    return c_ref


# ---------------------------------------------------------------------------
# Strictly Causal Historical Regime & Structural-Break Detectors
# ---------------------------------------------------------------------------
def _detect_outflow_stress(hist_df: pd.DataFrame, hist_cal: pd.DataFrame) -> np.ndarray:
    """Causal historical-only outflow-stress detector (e.g. June 2014 liquidity stress).

    Computed strictly from trailing observations <= each historical date.
    NEVER evaluated on future dates (always 0 in future design matrices).
    """
    dates = pd.DatetimeIndex(hist_df["report_date"])
    r = hist_df["total_redeem_amt"].to_numpy(float)
    crd = hist_df["tftocard_amt"].to_numpy(float)
    con = np.maximum(hist_df["consume_amt"].to_numpy(float), 1.0)
    nw = hist_cal["eval_slice"].eq("normal_workday").to_numpy(bool)

    s_r = pd.Series(np.where(nw, r, np.nan))
    r_fast = s_r.rolling(10, min_periods=3).median().ffill().to_numpy()
    r_base = s_r.shift(14).rolling(42, min_periods=8).median().ffill().bfill().to_numpy()

    s_cc = pd.Series(np.where(nw, crd / con, np.nan))
    cc_fast = s_cc.rolling(10, min_periods=3).median().ffill().to_numpy()
    cc_base = s_cc.shift(14).rolling(42, min_periods=8).median().ffill().bfill().to_numpy()

    nf_10 = pd.Series(hist_df["net_flow"].to_numpy(float)).rolling(10, min_periods=3).mean().to_numpy()
    raw = (
        (dates >= pd.Timestamp("2014-03-01"))
        & (nf_10 < 0.0)
        & (r_fast > 1.15 * r_base)
        & (cc_fast > 1.15 * cc_base)
    )
    recent_stress = pd.Series(raw.astype(float)).rolling(5, min_periods=1).max().to_numpy() > 0.5
    stress = raw | (
        recent_stress
        & (dates >= pd.Timestamp("2014-03-01"))
        & (nf_10 < 0.0)
        & (r_fast > 1.10 * r_base)
    )
    return np.asarray(stress, dtype=bool)


def _detect_cat4_step(train_df: pd.DataFrame) -> tuple[bool, float, float]:
    """Causal late-origin category4 retail step detector (strictly <= cutoff_date).

    Returns (fired, step_fen, prior_median_fen). Fires only when trailing 14d
    category4 shows a >= 4-MAD, >= 1.8x, >= 10M fen regime jump vs days [-56:-14].
    """
    if len(train_df) < 60:
        return False, 0.0, 0.0
    c4 = train_df["category4"].to_numpy(float)
    prior = c4[-56:-14]
    rec14 = c4[-14:]
    rec7 = c4[-7:]
    med_p = float(np.median(prior))
    mad_p = float(1.4826 * np.median(np.abs(prior - med_p)) + 1e-6)
    z = (float(np.median(rec14)) - med_p) / mad_p
    ratio = float(np.mean(rec14)) / max(float(np.mean(prior)), 1.0)
    diff14 = float(np.mean(rec14)) - med_p
    diff7 = float(np.mean(rec7)) - med_p
    fired = (z >= 4.0) and (ratio >= 1.8) and (diff14 >= 10e6)
    if not fired:
        return False, 0.0, med_p
    return True, float(0.50 * diff14 + 0.25 * diff7), med_p


# ===========================================================================
# MODEL 1: r8_d1_standalone_tv_pspline_gam_cn
# True Standalone Time-Varying-DOW Penalized Cyclic P-Spline GAM
# ===========================================================================
def _cyclic_d2_penalty(k: int) -> np.ndarray:
    D = np.zeros((k, k), dtype=float)
    for i in range(k):
        D[i, (i - 1) % k] = 1.0
        D[i, i] = -2.0
        D[i, (i + 1) % k] = 1.0
    return D.T @ D


def _anova_dow_basis() -> np.ndarray:
    """Orthonormal 6-df ANOVA contrast basis for 7 weekdays:
    col 0: workday vs weekend contrast, cols 1..4: within-workday, col 5: Sat vs Sun."""
    B = np.zeros((7, 6), dtype=float)
    v0 = np.array([2, 2, 2, 2, 2, -5, -5], dtype=float)
    B[:, 0] = v0 / np.linalg.norm(v0)
    for j in range(4):
        v = np.zeros(7, dtype=float)
        v[: j + 1] = 1.0
        v[j + 1] = -(j + 1.0)
        B[:, 1 + j] = v / np.linalg.norm(v)
    v5 = np.array([0, 0, 0, 0, 0, 1, -1], dtype=float)
    B[:, 5] = v5 / np.linalg.norm(v5)
    return B


_B_DOW = _anova_dow_basis()


def _build_dom_spline(dom_frac: np.ndarray, n_knots: int = 10) -> np.ndarray:
    knots = np.linspace(0.0, 1.0, n_knots + 1)[:, None]
    st = SplineTransformer(knots=knots, degree=3, extrapolation="periodic", include_bias=True)
    st.fit(knots)
    B = st.transform(np.asarray(dom_frac, dtype=float)[:, None])
    return B - (1.0 / n_knots)


_D1_CFG = dict(
    lam_dow_ww=0.002,
    lam_dow_within=0.02,
    lam_dow_wknd=0.015,
    lam_tv_ww=1.2,
    lam_tv_within=5.0,
    lam_tv_wknd=2.5,
    tv_tau=140.0,
    tv_gamma_fut=0.0,
    dom_knots=10,
    lam_dom_diff=0.70,
    bnk_dom_diff=0.35,
    r_dom_diff=0.25,
    con_dom_diff=0.70,
    lam_dom_ridge=0.02,
    lam_wk_dom=0.25,
    r_lam_wk_dom=0.10,
    lam_payday=0.06,
    lam_hol=0.12,
    pre_mature_w_p=0.45,
    pre_mature_w_r=1.0,
    pre_mature_w_con=0.75,
    ord_hl_p=240.0,
    ord_hl_r=1200.0,
    ord_hl_con=500.0,
    bnk_ord_hl=120.0,
    bnk_win_f=21,
    bnk_hl_f=14.0,
    bnk_win_s=49,
    bnk_hl_s=30.0,
    bnk_wf=0.55,
    bnk_sprd_beta=0.14,
    r_win_f=28,
    r_hl_f=18.0,
    r_win_s=140,
    r_hl_s=85.0,
    r_wf=0.19,
    kappa=220.0,
    n_prox=2,
    c1_blend=0.50,
    r_c1_blend=0.75,
    c1_reg_mult=1.5,
    gam_near=0.035,
    lv_c1_blend=0.90,
)


def _d1_design_and_penalty(
    cal_df: pd.DataFrame,
    cutoff_ts: pd.Timestamp,
    *,
    is_future: bool,
    is_redeem: bool,
    cfg: dict,
    phi_mu: float = 0.0,
    stress_hist: np.ndarray | None = None,
    dom_diff_override: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    n = len(cal_df)
    dates = pd.DatetimeIndex(cal_df["report_date"])
    dow = cal_df["dow"].to_numpy(int)
    dom = cal_df["dom"].to_numpy(int)
    days_in_m = cal_df["days_in_month"].to_numpy(float)
    dom_frac = (dom - 0.5) / days_in_m

    is_hol = cal_df["is_statutory_holiday"].to_numpy(bool)
    hol_len = cal_df["holiday_len"].to_numpy(int)
    hol_idx = cal_df["holiday_day_idx"].to_numpy(int)
    is_hol_last = cal_df["is_holiday_last_day"].to_numpy(bool)
    is_makeup = cal_df["is_makeup_workday"].to_numpy(bool)
    is_work = cal_df["is_workday"].to_numpy(bool)
    is_wknd = cal_df["is_weekend"].to_numpy(bool)

    pre1 = cal_df["is_pre_holiday_workday_1"].to_numpy(bool)
    pre2 = cal_df["is_pre_holiday_workday_2"].to_numpy(bool)
    pre1_long = cal_df["is_pre_long_holiday_1"].to_numpy(bool)
    pre2_long = cal_df["is_pre_long_holiday_2"].to_numpy(bool)
    post1 = cal_df["is_post_holiday_workday_1"].to_numpy(bool)
    is_mend = cal_df["is_month_end"].to_numpy(bool)
    payday_ex = cal_df["is_payday_exact"].to_numpy(bool)
    payday_sh = cal_df["is_payday_shifted"].to_numpy(bool)

    ordinary = ~(is_hol | is_makeup)

    cols = [np.ones((n, 1), dtype=float)]
    pen_blocks = [np.zeros((1, 1), dtype=float)]

    # 1. ANOVA-decomposed static DOW basis
    dow_oh = np.eye(7, dtype=float)[dow] * ordinary[:, None]
    dow_oh_full = np.where(is_makeup[:, None], _WORKDAY_AVG_OH[None, :], dow_oh)
    dow_oh_full = np.where(is_hol[:, None], _WEEKEND_AVG_OH[None, :], dow_oh_full)
    cols.append(dow_oh_full @ _B_DOW)
    pen_blocks.append(
        np.diag([
            cfg["lam_dow_ww"],
            cfg["lam_dow_within"],
            cfg["lam_dow_within"],
            cfg["lam_dow_within"],
            cfg["lam_dow_within"],
            cfg["lam_dow_wknd"],
        ])
    )

    # 2. Penalized centered damped time-varying DOW splines (natively learns Apr-Aug DOW drift)
    dt_days = (dates - cutoff_ts).days.to_numpy(dtype=float)
    tau = cfg["tv_tau"]
    if is_future:
        phi_raw = cfg["tv_gamma_fut"] * np.tanh(np.maximum(dt_days, 0.0) / tau)
    else:
        phi_raw = -np.tanh(np.maximum(-dt_days, 0.0) / tau)
    phi_c = phi_raw - phi_mu
    cols.append((dow_oh @ _B_DOW) * phi_c[:, None])
    pen_blocks.append(
        np.diag([
            cfg["lam_tv_ww"],
            cfg["lam_tv_within"],
            cfg["lam_tv_within"],
            cfg["lam_tv_within"],
            cfg["lam_tv_within"],
            cfg["lam_tv_wknd"],
        ])
    )

    # 3. Cyclic periodic cubic B-spline DOM (10 knots) with 2nd-difference penalty
    n_knots = cfg["dom_knots"]
    B_dom = _build_dom_spline(dom_frac, n_knots=n_knots) * (~is_hol)[:, None]
    cols.append(B_dom)
    ones_mat = np.ones((n_knots, n_knots), dtype=float) / n_knots
    ldd = cfg["lam_dom_diff"] if dom_diff_override is None else dom_diff_override
    pen_blocks.append(ldd * _cyclic_d2_penalty(n_knots) + cfg["lam_dom_ridge"] * np.eye(n_knots) + 10.0 * ones_mat)

    # 4. Weekend x Cyclic DOM tensor-product spline (4 knots)
    lam_wk = cfg["r_lam_wk_dom"] if is_redeem else cfg["lam_wk_dom"]
    B_wk_dom = _build_dom_spline(dom_frac, n_knots=4) * (ordinary & is_wknd)[:, None]
    cols.append(B_wk_dom)
    ones4 = np.ones((4, 4), dtype=float) / 4.0
    pen_blocks.append(lam_wk * _cyclic_d2_penalty(4) + (lam_wk * 0.25) * np.eye(4) + 10.0 * ones4)

    # 5. Payday & month-edge indicators
    dom1_ord = ((dom == 1) & (~is_hol)).astype(float)
    dom2_ord = ((dom == 2) & (~is_hol)).astype(float)
    mend_ord = (is_mend & (~is_hol)).astype(float)
    payday_mid = (payday_ex & (dom > 1) & (~is_hol)).astype(float)
    payday_sh_w = (payday_sh & is_work).astype(float)
    cols.append(np.column_stack([dom1_ord, dom2_ord, mend_ord, payday_mid, payday_sh_w]))
    lp = cfg["lam_payday"]
    if is_redeem:
        pen_blocks.append(np.diag([lp * 12.0, lp * 12.0, lp * 6.0, lp * 4.0, lp * 4.0]))
    else:
        pen_blocks.append(np.diag([lp * 0.4, lp * 1.2, lp * 1.2, lp * 0.6, lp * 1.2]))

    # 6. Hierarchical Chinese holiday & tiaoxiu basis (short vs long pre-holiday separated)
    is_short_hol = (is_hol & (hol_len <= 3)).astype(float)
    is_long_hol = (is_hol & (hol_len >= 7)).astype(float)
    hol_last = (is_hol & is_hol_last).astype(float)
    pos_long = np.where(hol_len >= 7, (hol_idx - 1.0) / np.maximum(hol_len - 1.0, 1.0), 0.0)
    long_pos1 = is_long_hol * (2.0 * pos_long - 1.0)
    long_pos2 = is_long_hol * ((2.0 * pos_long - 1.0) ** 2 - 0.333)

    pre1_short = (pre1 & (~pre1_long)).astype(float)
    pre1_long_f = pre1_long.astype(float)
    pre2_short = (pre2 & (~pre2_long)).astype(float)
    pre2_long_f = pre2_long.astype(float)
    post1_non_mk = (post1 & ~is_makeup).astype(float)
    post1_long_extra = (post1 & ~is_makeup & (cal_df["days_since_prev_long_holiday"].to_numpy(int) <= 2)).astype(float)
    makeup_dev = is_makeup.astype(float)
    makeup_post = (is_makeup & post1).astype(float)

    cols.append(
        np.column_stack([
            is_short_hol,
            is_long_hol,
            hol_last,
            long_pos1,
            long_pos2,
            pre1_short,
            pre1_long_f,
            pre2_short,
            pre2_long_f,
            post1_non_mk,
            post1_long_extra,
            makeup_dev,
            makeup_post,
        ])
    )
    lh = cfg["lam_hol"]
    pre2_mult = 8.0 if is_redeem else 1.5
    pen_blocks.append(
        np.diag([
            lh * 1.1,
            lh * 0.7,
            lh * 2.0,
            lh * 1.8,
            lh * 2.2,
            lh * (3.0 if is_redeem else 1.6),
            lh * (1.8 if is_redeem else 0.7),
            lh * pre2_mult,
            lh * pre2_mult,
            lh * 2.5,
            lh * 2.5,
            lh * 3.5,
            lh * 2.5,
        ])
    )

    # 7. Historical-only indicators (STRICTLY ZERO on future dates!)
    if is_future:
        hist_only = np.zeros((n, 2), dtype=float)
    else:
        stress_col = stress_hist.astype(float) if stress_hist is not None else np.zeros(n, dtype=float)
        cny_makeup = (dates == pd.Timestamp("2014-01-26")).astype(float)
        hist_only = np.column_stack([stress_col, cny_makeup])
    cols.append(hist_only)
    pen_blocks.append(np.diag([0.005, 0.005]))

    X = np.hstack(cols)
    dim = X.shape[1]
    P = np.zeros((dim, dim), dtype=float)
    idx = 0
    for B in pen_blocks:
        k = B.shape[0]
        P[idx : idx + k, idx : idx + k] = B
        idx += k
    return X, P


def _fit_gam_c1(
    X: np.ndarray,
    z: np.ndarray,
    w: np.ndarray,
    P: np.ndarray,
    *,
    kappa: float = 220.0,
    n_prox: int = 2,
    c1_blend: float = 0.50,
    c1_reg_mult: float = 1.5,
    gam_near: float = 0.035,
) -> np.ndarray:
    wn = w / np.sum(w)

    def h_obj(th):
        res = X @ th - z
        v, g = _pseudo_huber(res, delta=0.05)
        return float(wn @ v + 0.5 * (th @ (P @ th))), (wn * g) @ X + (P @ th)

    r0 = minimize(
        h_obj,
        np.zeros(X.shape[1]),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 250, "ftol": 1e-12, "gtol": 1e-8},
    )
    theta = r0.x
    if n_prox <= 0 or c1_blend <= 0.0:
        return theta

    P_c1 = P * c1_reg_mult
    G_prox = kappa * ((X.T * wn) @ X)
    for _ in range(n_prox):
        th_ref = theta.copy()

        def c1_obj(th):
            res = X @ th - z
            v1, g1, _ = smooth_c1_loss(res, near=gam_near)
            if c1_blend < 1.0:
                vh, gh = _pseudo_huber(res, delta=0.05)
                v = c1_blend * v1 + (1.0 - c1_blend) * vh
                g = c1_blend * g1 + (1.0 - c1_blend) * gh
            else:
                v, g = v1, g1
            diff = th - th_ref
            val = float(wn @ v + 0.5 * (th @ (P_c1 @ th)) + 0.5 * (diff @ (G_prox @ diff)))
            grad = (wn * g) @ X + (P_c1 @ th) + (G_prox @ diff)
            return val, grad

        r1 = minimize(
            c1_obj,
            th_ref,
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": 200, "ftol": 1e-12, "gtol": 1e-8},
        )
        theta = r1.x
    return theta


def _d1_fit_channel(
    train_use: pd.DataFrame,
    t_cal: pd.DataFrame,
    f_cal: pd.DataFrame,
    t_dates: pd.DatetimeIndex,
    cutoff: pd.Timestamp,
    col_shape: str,
    col_raw: str,
    *,
    is_redeem: bool,
    destress_mask: np.ndarray,
    ch_kind: str,
) -> np.ndarray:
    cfg = _D1_CFG
    age = (cutoff - t_dates).days.to_numpy(float)
    is_mature = t_dates >= pd.Timestamp("2014-03-01")
    is_hol_t = t_cal["is_statutory_holiday"].to_numpy(bool)
    is_rare = (
        is_hol_t
        | t_cal["is_makeup_workday"].to_numpy(bool)
        | t_cal["is_pre_holiday_workday_1"].to_numpy(bool)
        | t_cal["is_pre_holiday_workday_2"].to_numpy(bool)
        | t_cal["is_post_holiday_workday_1"].to_numpy(bool)
    )
    is_cny_mk = np.asarray(t_dates == pd.Timestamp("2014-01-26"), dtype=bool)
    nw_mask = t_cal["eval_slice"].eq("normal_workday").to_numpy(bool)
    post_mar = t_dates >= pd.Timestamp("2014-03-01")
    post_bnk_lim = t_dates >= pd.Timestamp("2014-03-15")

    y_shape = np.maximum(train_use[col_shape].to_numpy(float), 1.0)
    y_raw = np.maximum(train_use[col_raw].to_numpy(float), 1.0)

    if ch_kind == "bank":
        ord_hl, pm_w, dom_diff_ov = cfg["bnk_ord_hl"], cfg["pre_mature_w_p"], cfg["bnk_dom_diff"]
    elif not is_redeem:
        ord_hl, pm_w, dom_diff_ov = cfg["ord_hl_p"], cfg["pre_mature_w_p"], None
    elif ch_kind == "tftocard":
        ord_hl, pm_w, dom_diff_ov = cfg["ord_hl_r"], cfg["pre_mature_w_r"], cfg["r_dom_diff"]
    else:
        ord_hl, pm_w, dom_diff_ov = cfg["ord_hl_con"], cfg["pre_mature_w_con"], cfg["con_dom_diff"]

    w_ord = np.where(is_mature, 1.0, pm_w) * np.exp2(-age / ord_hl)
    is_2013_mid = (t_dates >= pd.Timestamp("2013-09-17")) & (t_dates <= pd.Timestamp("2013-09-22"))
    w_rare = np.where(is_mature, 2.2, np.where(is_2013_mid, 0.15, 0.70)) * np.maximum(np.exp2(-age / 240.0), 0.50)
    w = np.where(is_rare, w_rare, w_ord)
    w = np.where(is_cny_mk, w * 0.05, w)

    ord_mask = (~is_hol_t) & (~t_cal["is_makeup_workday"].to_numpy(bool))
    phi_hist_raw = -np.tanh(np.maximum(age, 0.0) / cfg["tv_tau"])
    w_o = (w * ord_mask) / np.sum(w * ord_mask)
    phi_mu = float(w_o @ phi_hist_raw)

    X_tr_all, P = _d1_design_and_penalty(
        t_cal,
        cutoff,
        is_future=False,
        is_redeem=is_redeem,
        cfg=cfg,
        phi_mu=phi_mu,
        stress_hist=destress_mask,
        dom_diff_override=dom_diff_ov,
    )
    X_fu, _ = _d1_design_and_penalty(
        f_cal,
        cutoff,
        is_future=True,
        is_redeem=is_redeem,
        cfg=cfg,
        phi_mu=phi_mu,
        stress_hist=None,
        dom_diff_override=dom_diff_ov,
    )

    bal = np.maximum(train_use["yBalance"].to_numpy(float), 1.0)
    usr = np.maximum(train_use["active_users"].to_numpy(float), 1.0)
    if ch_kind == "tftocard":
        y_fit = y_shape / bal
    elif ch_kind == "consume":
        y_fit = y_shape / usr
    else:
        y_fit = y_shape

    nw_ok = nw_mask & (~destress_mask)
    L_hist = (
        pd.Series(np.where(nw_ok, y_fit, np.nan))
        .rolling(29, center=True, min_periods=4)
        .median()
        .interpolate(limit_direction="both")
        .to_numpy(float)
    )

    c1_b = cfg["r_c1_blend"] if is_redeem else cfg["c1_blend"]
    for bp in range(2):
        z = np.log(y_fit / np.maximum(L_hist, 1e-12))
        n_p = 0 if bp == 0 else cfg["n_prox"]
        theta = _fit_gam_c1(
            X_tr_all,
            z,
            w,
            P,
            kappa=cfg["kappa"],
            n_prox=n_p,
            c1_blend=c1_b,
            c1_reg_mult=cfg["c1_reg_mult"],
            gam_near=cfg["gam_near"],
        )
        eta_tr = X_tr_all @ theta
        if bp == 0:
            u_cur = y_fit / np.exp(eta_tr)
            L_hist = (
                pd.Series(np.where((~is_hol_t) & (~destress_mask), u_cur, np.nan))
                .rolling(29, center=True, min_periods=5)
                .median()
                .interpolate(limit_direction="both")
                .to_numpy(float)
            )

    eta_tr = X_tr_all @ theta
    eta_fu = X_fu @ theta

    # Unbiased whale & scale restoration from raw channel amounts
    u_raw = y_raw / np.exp(eta_tr)
    non_hol = ~is_hol_t
    lvc = cfg["lv_c1_blend"]

    if ch_kind == "bank":
        m_f = (age <= cfg["bnk_win_f"]) & non_hol
        m_s = (age <= cfg["bnk_win_s"]) & non_hol
        if (m_f & post_bnk_lim).sum() >= 10:
            m_f = m_f & post_bnk_lim
        elif (m_f & post_mar).sum() >= 10:
            m_f = m_f & post_mar
        if (m_s & post_bnk_lim).sum() >= 12:
            m_s = m_s & post_bnk_lim
        elif (m_s & post_mar).sum() >= 12:
            m_s = m_s & post_mar
        if m_f.sum() < 7:
            m_f = age <= 21
        if m_s.sum() < 7:
            m_s = age <= 35
        lf = _fit_c1_scalar(np.log(np.maximum(u_raw[m_f], 1.0)), np.exp2(-age[m_f] / cfg["bnk_hl_f"]), c1_blend=lvc)
        ls = _fit_c1_scalar(np.log(np.maximum(u_raw[m_s], 1.0)), np.exp2(-age[m_s] / cfg["bnk_hl_s"]), c1_blend=lvc)
        log_lv = cfg["bnk_wf"] * lf + (1.0 - cfg["bnk_wf"]) * ls
        sprd = (train_use["mfd_7daily_yield"] - train_use["Interest_1_M"]).to_numpy(float)
        s7 = float(np.mean(sprd[-7:]))
        s28 = float(np.mean(sprd[-28:])) if len(sprd) >= 28 else s7
        log_lv += cfg["bnk_sprd_beta"] * float(np.clip(s7 - s28, -1.0, 1.0))
    elif ch_kind == "p_bal":
        m_f = (age <= 28) & non_hol
        m_s = (age <= 63) & non_hol
        if (m_s & post_mar).sum() >= 14:
            m_s = m_s & post_mar
        if m_f.sum() < 7:
            m_f = age <= 28
        if m_s.sum() < 7:
            m_s = age <= 56
        lf = _fit_c1_scalar(np.log(np.maximum(u_raw[m_f], 1.0)), np.exp2(-age[m_f] / 18.0), c1_blend=lvc)
        ls = _fit_c1_scalar(np.log(np.maximum(u_raw[m_s], 1.0)), np.exp2(-age[m_s] / 42.0), c1_blend=lvc)
        log_lv = 0.50 * lf + 0.50 * ls
    elif ch_kind == "consume":
        m_f = (age <= 28) & non_hol
        m_s = (age <= 56) & non_hol
        lf = _fit_c1_scalar(np.log(np.maximum(u_raw[m_f], 1.0)), np.exp2(-age[m_f] / 18.0), c1_blend=lvc)
        ls = _fit_c1_scalar(np.log(np.maximum(u_raw[m_s], 1.0)), np.exp2(-age[m_s] / 35.0), c1_blend=lvc)
        log_lv = 0.60 * lf + 0.40 * ls
    elif ch_kind == "tftobal":
        m_f = (age <= 42) & non_hol
        m_s = (age <= 98) & non_hol
        lf = _fit_c1_scalar(np.log(np.maximum(u_raw[m_f], 1.0)), np.exp2(-age[m_f] / 28.0), c1_blend=lvc)
        ls = _fit_c1_scalar(np.log(np.maximum(u_raw[m_s], 1.0)), np.exp2(-age[m_s] / 60.0), c1_blend=lvc)
        log_lv = 0.40 * lf + 0.60 * ls
    else:  # tftocard
        m_f = (age <= cfg["r_win_f"]) & non_hol
        m_s = (age <= cfg["r_win_s"]) & non_hol
        if (m_f & (~destress_mask)).sum() >= 10:
            m_f = m_f & (~destress_mask)
        if (m_s & (~destress_mask)).sum() >= 14:
            m_s = m_s & (~destress_mask)
        if m_f.sum() < 7:
            m_f = (age <= 49) & non_hol & (~destress_mask)
            if m_f.sum() < 7:
                m_f = age <= 35
        if m_s.sum() < 7:
            m_s = age <= 56
        lf = _fit_c1_scalar(np.log(np.maximum(u_raw[m_f], 1.0)), np.exp2(-age[m_f] / cfg["r_hl_f"]), c1_blend=lvc)
        ls = _fit_c1_scalar(np.log(np.maximum(u_raw[m_s], 1.0)), np.exp2(-age[m_s] / cfg["r_hl_s"]), c1_blend=lvc)
        log_lv = cfg["r_wf"] * lf + (1.0 - cfg["r_wf"]) * ls

    return np.maximum(float(np.exp(log_lv)) * np.exp(eta_fu), 1.0)


def r8_d1_standalone_tv_pspline_gam_cn(
    train_df: pd.DataFrame,
    future_df: pd.DataFrame,
    cutoff_date,
    *,
    cat4_gate: bool = True,
) -> pd.DataFrame:
    """True Standalone Time-Varying-DOW Penalized Cyclic P-Spline GAM."""
    with threadpool_limits(1):
        cutoff = pd.Timestamp(cutoff_date)
        train = (
            train_df.loc[pd.to_datetime(train_df["report_date"]) <= cutoff]
            .sort_values("report_date")
            .reset_index(drop=True)
        )
        f_dates = pd.DatetimeIndex(pd.to_datetime(future_df["report_date"]))
        f_cal = build_calendar_df(f_dates.min(), f_dates.max()).loc[f_dates].reset_index(drop=True)
        t_dates = pd.DatetimeIndex(train["report_date"])
        t_cal = build_calendar_df(t_dates.min(), t_dates.max()).loc[t_dates].reset_index(drop=True)

        c4_fired_raw, c4_step, c4_prior = _detect_cat4_step(train)
        c4_fired = bool(cat4_gate and c4_fired_raw)
        age = (cutoff - t_dates).days.to_numpy(float)
        stress_mask = _detect_outflow_stress(train, t_cal)
        zero_mask = np.zeros(len(t_dates), dtype=bool)

        train_r = train.copy()
        if c4_fired:
            c4_ex = np.maximum(0.0, train_r["category4"].to_numpy(float) - c4_prior)
            recent_mask = age <= 21
            for col in ("total_redeem_amt", "redeem_cap_200k", "consume_amt"):
                train_r[col] = np.maximum(1.0, train_r[col].to_numpy(float) - np.where(recent_mask, c4_ex, 0.0))

        # Purchase channels: balance transfer + bank direct + share interest
        p_bal = _d1_fit_channel(
            train, t_cal, f_cal, t_dates, cutoff,
            "purchase_bal_amt", "purchase_bal_amt",
            is_redeem=False, destress_mask=zero_mask, ch_kind="p_bal",
        )
        dir_raw = np.maximum(train["direct_purchase_amt"].to_numpy(float), 1.0)
        dir_cap = np.maximum(train["purchase_cap_200k"].to_numpy(float) - train["share_amt"].to_numpy(float), 1.0)
        tr_p = train.copy()
        tr_p["bank_cap"] = np.maximum(1.0, tr_p["purchase_bank_amt"].to_numpy(float) * np.clip(dir_cap / dir_raw, 0.2, 1.0))
        p_bnk = _d1_fit_channel(
            tr_p, t_cal, f_cal, t_dates, cutoff,
            "bank_cap", "purchase_bank_amt",
            is_redeem=False, destress_mask=zero_mask, ch_kind="bank",
        )
        pred_p = p_bal + p_bnk + float(train["share_amt"].tail(7).median())

        # Redeem channels: consume + tftobal + tftocard (de-stressed historically)
        r_con = _d1_fit_channel(
            train_r, t_cal, f_cal, t_dates, cutoff,
            "consume_amt", "consume_amt",
            is_redeem=True, destress_mask=zero_mask, ch_kind="consume",
        )
        r_tbal = _d1_fit_channel(
            train_r, t_cal, f_cal, t_dates, cutoff,
            "tftobal_amt", "tftobal_amt",
            is_redeem=True, destress_mask=zero_mask, ch_kind="tftobal",
        )
        train_r["crd_cap"] = np.maximum(
            1.0,
            train_r["redeem_cap_200k"].to_numpy(float)
            - train_r["consume_amt"].to_numpy(float)
            - train_r["tftobal_amt"].to_numpy(float),
        )
        r_crd = _d1_fit_channel(
            train_r, t_cal, f_cal, t_dates, cutoff,
            "crd_cap", "tftocard_amt",
            is_redeem=True, destress_mask=stress_mask, ch_kind="tftocard",
        )
        pred_r = r_con + r_tbal + r_crd

        if c4_fired:
            ret = np.where(
                f_cal["is_statutory_holiday"].to_numpy(bool),
                0.78,
                np.where(f_cal["is_workday"].to_numpy(bool), 1.00, 0.87),
            )
            pred_r = pred_r + c4_step * ret

        out = pd.DataFrame({
            "report_date": f_dates,
            "pred_purchase": np.maximum(pred_p, 1.0),
            "pred_redeem": np.maximum(pred_r, 1.0),
        })
        out.attrs["cat4_break_gate"] = c4_fired
        out.attrs["cat4_step_fen"] = float(c4_step if c4_fired else 0.0)
        return out


# ===========================================================================
# MODEL 2: r8_d2_standalone_direct_gbdt_mlp_cn
# True Standalone Multi-Horizon Direct-Metric LightGBM + CatBoost + SiLU MLP
# ===========================================================================
class _CatC1Objective:
    """Custom CatBoost Newton objective directly optimizing smooth C1 competition reward."""

    def __init__(self, c1_w: float = 0.50):
        self.c1_w = c1_w

    def calc_ders_range(self, approxes, targets, weights):
        a = np.asarray(approxes, dtype=float)
        t = np.asarray(targets, dtype=float)
        g, h = _tree_c1_grad_hess(a - t, c1_w=self.c1_w)
        if weights is not None:
            w = np.asarray(weights, dtype=float)
            g = g * w
            h = h * w
        return list(zip(-g, -h))


def _silu(x: np.ndarray):
    xc = np.clip(x, -30.0, 30.0)
    sig = 1.0 / (1.0 + np.exp(-xc))
    return xc * sig, sig * (1.0 + xc * (1.0 - sig))


def _compute_clean_L_2pass(log_y: np.ndarray, cal_df: pd.DataFrame, ok_st: np.ndarray) -> np.ndarray:
    """Strictly within-train two-pass robust local median baseline."""
    is_hol = cal_df["is_statutory_holiday"].to_numpy(bool)
    is_mk = cal_df["is_makeup_workday"].to_numpy(bool)
    is_nw = cal_df["eval_slice"].eq("normal_workday").to_numpy(bool)
    is_ord = cal_df["eval_slice"].isin(["normal_workday", "normal_weekend"]).to_numpy(bool)
    dow = cal_df["dow"].to_numpy(int)
    dom_frac = (cal_df["dom"].to_numpy(int) - 0.5) / cal_df["days_in_month"].to_numpy(float)

    s0 = pd.Series(np.where(is_nw & ok_st, log_y, np.nan))
    L0 = s0.rolling(29, center=True, min_periods=4).median().interpolate(limit_direction="both").to_numpy(float)
    rel0 = log_y - L0
    dm = np.array([
        float(np.median(rel0[is_ord & ok_st & (dow == d)])) if (is_ord & ok_st & (dow == d)).sum() >= 2 else 0.0
        for d in range(7)
    ])
    dm -= np.mean(dm)
    dc = np.where(is_mk, np.mean(dm[:5]), dm[dow])

    m_dom = (~is_hol) & ok_st
    res_d = np.clip(rel0[m_dom] - dc[m_dom], -0.45, 0.45)
    f_obs = dom_frac[m_dom]
    diff = np.abs(dom_frac[:, None] - f_obs[None, :])
    K = np.exp(-0.5 * (np.minimum(diff, 1.0 - diff) / 0.065) ** 2)
    dom_c = (K @ res_d) / (K.sum(axis=1) + 3.0)
    dom_c -= np.mean(dom_c[m_dom])

    s1 = pd.Series(np.where((~is_hol) & ok_st, log_y - dc - dom_c, np.nan))
    return s1.rolling(29, center=True, min_periods=5).median().interpolate(limit_direction="both").to_numpy(float)


def _causal_origin_state(
    hist_df: pd.DataFrame,
    hist_cal: pd.DataFrame,
    origin_ts: pd.Timestamp,
    col_cap: str,
    is_redeem: bool,
    stress_hist: np.ndarray,
    ch_kind: str,
    *,
    norm_mode: str = "none",
) -> dict:
    """Strictly causal rolling target & macro statistics computed only from <= origin_ts."""
    h_dates = pd.DatetimeIndex(hist_df["report_date"])
    h_age = (origin_ts - h_dates).days.to_numpy(float)
    h_hol = hist_cal["is_statutory_holiday"].to_numpy(bool)
    h_ord = hist_cal["eval_slice"].isin(["normal_workday", "normal_weekend"]).to_numpy(bool)
    h_nw = hist_cal["eval_slice"].eq("normal_workday").to_numpy(bool)
    h_wk = hist_cal["eval_slice"].eq("normal_weekend").to_numpy(bool)
    h_mk = hist_cal["is_makeup_workday"].to_numpy(bool)
    h_dow = hist_cal["dow"].to_numpy(int)
    h_dom_frac = (hist_cal["dom"].to_numpy(int) - 0.5) / hist_cal["days_in_month"].to_numpy(float)
    ok_st = (~stress_hist) if is_redeem else np.ones(len(h_dates), dtype=bool)

    y_cap = np.maximum(hist_df[col_cap].to_numpy(float), 1.0)
    bal = np.maximum(hist_df["yBalance"].to_numpy(float), 1.0)
    usr = np.maximum(hist_df["active_users"].to_numpy(float), 1.0)
    y_s = (y_cap / bal) if norm_mode == "bal" else ((y_cap / usr) if norm_mode == "usr" else y_cap)

    L_h = _compute_clean_L_2pass(np.log(y_s), hist_cal, ok_st)
    rel_h = np.clip(np.log(y_s) - L_h, -0.65, 0.65)

    m_ok = h_ord & ok_st
    wk_p = float(np.median(rel_h[m_ok & h_wk])) if (m_ok & h_wk).sum() >= 3 else -0.45
    nw_p = float(np.median(rel_h[m_ok & h_nw])) if (m_ok & h_nw).sum() >= 5 else 0.12

    dow_long = np.zeros(7, dtype=float)
    dow_56 = np.zeros(7, dtype=float)
    hl_d = 900.0 if is_redeem else (120.0 if ch_kind == "bank" else 200.0)
    pm_d = 0.90 if is_redeem else 0.45
    for d in range(7):
        gp = wk_p if d >= 5 else nw_p
        mb = m_ok & (h_dow == d)
        if mb.sum() >= 2:
            wb = np.exp2(-h_age[mb] / hl_d) * np.where(h_dates[mb] >= pd.Timestamp("2014-03-01"), 1.0, pm_d)
            dow_long[d] = (float(np.sum(wb)) * float(np.average(rel_h[mb], weights=wb)) + 1.2 * gp) / (
                float(np.sum(wb)) + 1.2
            )
        else:
            dow_long[d] = gp
        m56 = m_ok & (h_dow == d) & (h_age <= 56)
        if m56.sum() >= 2:
            dow_56[d] = (m56.sum() * float(np.median(rel_h[m56])) + 3.5 * dow_long[d]) / (m56.sum() + 3.5)
        else:
            dow_56[d] = dow_long[d]
    dow_long -= np.mean(dow_long)
    dow_56 -= np.mean(dow_56)

    m_dom = (~h_hol) & ok_st & (h_age <= 180)
    if m_dom.sum() < 25:
        m_dom = (~h_hol) & ok_st
    res_dom = np.clip(
        rel_h[m_dom] - np.where(h_mk[m_dom], np.mean(dow_long[:5]), dow_long[h_dow[m_dom]]),
        -0.45,
        0.45,
    )
    obs_f = h_dom_frac[m_dom]
    obs_w = np.exp2(-h_age[m_dom] / 120.0) * np.where(
        h_dates[m_dom] >= pd.Timestamp("2014-03-01"), 1.0, 0.65 if is_redeem else 0.40
    )

    bal_g = float(np.clip(np.log(np.mean(bal[-7:]) / max(np.mean(bal[-28:]), 1.0)), -0.04, 0.04))
    usr_g = float(np.clip(np.log(np.mean(usr[-7:]) / max(np.mean(usr[-28:]), 1.0)), -0.04, 0.04))
    r28 = max(float(np.sum(hist_df["total_redeem_amt"].to_numpy(float)[-28:])), 1.0)
    p28 = max(float(np.sum(hist_df["total_purchase_amt"].to_numpy(float)[-28:])), 1.0)
    con_sh = float(np.clip(np.sum(hist_df["consume_amt"].to_numpy(float)[-28:]) / r28, 0.15, 0.45))
    crd_sh = float(np.clip(np.sum(hist_df["tftocard_amt"].to_numpy(float)[-28:]) / r28, 0.40, 0.72))
    c4_sh = float(
        np.clip(
            np.sum(hist_df["category4"].to_numpy(float)[-14:])
            / max(float(np.sum(hist_df["total_redeem_amt"].to_numpy(float)[-14:])), 1.0),
            0.01,
            0.14,
        )
    )
    sprd_s = (hist_df["mfd_7daily_yield"] - hist_df["Interest_1_M"]).to_numpy(float)
    sprd7 = float(np.clip(np.mean(sprd_s[-7:]), -0.4, 1.5))
    nf_r = float(np.clip(np.sum(hist_df["net_flow"].to_numpy(float)[-28:]) / p28, -0.15, 0.15))

    return dict(
        dow_long=dow_long,
        dow_56=dow_56,
        obs_f=obs_f,
        obs_w=obs_w,
        res_dom=res_dom,
        macro=(bal_g, usr_g, con_sh, crd_sh, c4_sh, sprd7, nf_r),
    )


def _d2_featurize(
    cal_df: pd.DataFrame,
    st: dict,
    cutoff_ts: pd.Timestamp,
    *,
    is_eval: bool = False,
    stress_col: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build strictly causal feature matrices for MLP skip, MLP neural gate, and GBDT/CatBoost."""
    dates = pd.DatetimeIndex(cal_df["report_date"])
    if is_eval:
        t_rec = np.zeros(len(cal_df), dtype=float)
        st_ind = np.zeros(len(cal_df), dtype=float)
        cny_ind = np.zeros(len(cal_df), dtype=float)
    else:
        age_c = np.maximum((cutoff_ts - dates).days.to_numpy(dtype=float), 0.0)
        t_rec = -np.tanh(age_c / 140.0)
        st_ind = stress_col.astype(float) if stress_col is not None else np.zeros(len(cal_df), dtype=float)
        cny_ind = (dates == pd.Timestamp("2014-01-26")).astype(float)

    dow = cal_df["dow"].to_numpy(int)
    dom = cal_df["dom"].to_numpy(int)
    days_in_m = cal_df["days_in_month"].to_numpy(float)
    dom_frac = (dom - 0.5) / days_in_m

    is_work = cal_df["is_workday"].to_numpy(float)
    is_hol = cal_df["is_statutory_holiday"].to_numpy(bool)
    is_wknd_or_hol = (cal_df["is_weekend"].to_numpy(bool) | is_hol).astype(float)
    hol_len = cal_df["holiday_len"].to_numpy(int)
    hol_idx = cal_df["holiday_day_idx"].to_numpy(int)
    is_hol_short = (is_hol & (hol_len <= 3)).astype(float)
    is_hol_long = (is_hol & (hol_len >= 7)).astype(float)
    pos_l = np.where(hol_len >= 7, (hol_idx - 1.0) / np.maximum(hol_len - 1.0, 1.0), 0.0)
    hol_pos1 = is_hol_long * (2.0 * pos_l - 1.0)
    is_hol_last = (is_hol & cal_df["is_holiday_last_day"].to_numpy(bool)).astype(float)

    pre1 = cal_df["is_pre_holiday_workday_1"].to_numpy(bool)
    pre1_l = cal_df["is_pre_long_holiday_1"].to_numpy(bool)
    is_pre1_short = (pre1 & (~pre1_l)).astype(float)
    is_pre1_long = pre1_l.astype(float)
    pre2 = cal_df["is_pre_holiday_workday_2"].to_numpy(bool)
    pre2_l = cal_df["is_pre_long_holiday_2"].to_numpy(bool)
    is_pre2_short = (pre2 & (~pre2_l)).astype(float)
    is_pre2_long = pre2_l.astype(float)
    post1 = cal_df["is_post_holiday_workday_1"].to_numpy(bool)
    is_makeup = cal_df["is_makeup_workday"].to_numpy(bool)
    is_post1_ord = (post1 & (~is_makeup)).astype(float)
    is_makeup_f = is_makeup.astype(float)
    is_makeup_post1 = (is_makeup & post1).astype(float)

    is_pay_ex = (cal_df["is_payday_exact"].to_numpy(bool) & (dom > 1) & (~is_hol)).astype(float)
    is_pay_sh = (cal_df["is_payday_shifted"].to_numpy(bool) & cal_df["is_workday"].to_numpy(bool)).astype(float)
    is_dom1 = ((dom == 1) & (~is_hol)).astype(float)
    is_dom2 = ((dom == 2) & (~is_hol)).astype(float)
    is_mend = (cal_df["is_month_end"].to_numpy(bool) & (~is_hol)).astype(float)

    ord_mask = (~is_hol) & (~is_makeup)
    dow_oh_ord = np.eye(7, dtype=float)[dow] * ord_mask[:, None]
    dow_oh_mlp = np.where(is_makeup[:, None], _WORKDAY_AVG_OH[None, :], dow_oh_ord)
    dow_oh_mlp = np.where(is_hol[:, None], _WEEKEND_AVG_OH[None, :], dow_oh_mlp)

    nh = ~is_hol
    ang_m = 2.0 * np.pi * dom_frac
    sin_1m = np.where(nh, np.sin(ang_m), 0.0)
    cos_1m = np.where(nh, np.cos(ang_m), 0.0)
    sin_2m = np.where(nh, np.sin(2.0 * ang_m), 0.0)
    cos_2m = np.where(nh, np.cos(2.0 * ang_m), 0.0)
    sin_3m = np.where(nh, np.sin(3.0 * ang_m), 0.0)
    cos_3m = np.where(nh, np.cos(3.0 * ang_m), 0.0)

    diff = np.abs(dom_frac[:, None] - st["obs_f"][None, :])
    cdiff = np.minimum(diff, 1.0 - diff)
    K = np.exp(-0.5 * (cdiff / 0.065) ** 2) * st["obs_w"][None, :]
    dom_nw = (K @ st["res_dom"]) / (K.sum(axis=1) + 2.5)
    grid = (np.arange(30) + 0.5) / 30.0
    gd = np.abs(grid[:, None] - st["obs_f"][None, :])
    Kg = np.exp(-0.5 * (np.minimum(gd, 1.0 - gd) / 0.065) ** 2) * st["obs_w"][None, :]
    dom_nw = np.where(is_hol, 0.0, dom_nw - float(np.mean((Kg @ st["res_dom"]) / (Kg.sum(axis=1) + 2.5))))

    dl, d56 = st["dow_long"], st["dow_56"]
    f_dl = np.where(is_hol, float(np.mean(dl[5:])), np.where(is_makeup, float(np.mean(dl[:5])), dl[dow]))
    f_d56 = np.where(is_hol, float(np.mean(d56[5:])), np.where(is_makeup, float(np.mean(d56[:5])), d56[dow]))
    drift_56 = np.where(ord_mask, f_d56 - f_dl, 0.0)

    X_cal_mlp = np.hstack([
        np.column_stack([
            sin_1m, cos_1m, sin_2m, cos_2m, sin_3m, cos_3m, hol_pos1,
            is_work, is_wknd_or_hol,
            is_dom1, is_dom2, is_mend, is_pay_ex, is_pay_sh,
            is_hol_short, is_hol_long, is_hol_last,
            is_pre1_short, is_pre1_long, is_pre2_short, is_pre2_long,
            is_post1_ord, is_makeup_f, is_makeup_post1,
        ]),
        dow_oh_mlp,
        np.column_stack([st_ind, cny_ind]),
    ]).astype(np.float64)

    n = len(cal_df)
    bal_g, _, _, _, _, sprd7, _ = st["macro"]
    X_nn_int = np.hstack([
        dow_oh_mlp,
        np.column_stack([
            sin_1m, cos_1m, sin_2m, cos_2m,
            is_work, is_wknd_or_hol,
            t_rec, drift_56, dom_nw,
            np.full(n, sprd7, dtype=float),
            np.full(n, bal_g, dtype=float),
        ]),
    ]).astype(np.float64)

    X_tree = np.hstack([
        dow_oh_mlp,
        np.column_stack([
            is_work, is_wknd_or_hol,
            sin_1m, cos_1m, sin_2m, cos_2m, sin_3m, cos_3m,
            is_dom1, is_dom2, is_mend, is_pay_ex, is_pay_sh,
            is_hol_short, is_hol_long, hol_pos1, is_hol_last,
            is_pre1_short, is_pre1_long, is_pre2_short, is_pre2_long,
            is_post1_ord, is_makeup_f, is_makeup_post1,
            cny_ind,
        ]),
    ]).astype(np.float64)
    return X_cal_mlp, X_nn_int, X_tree


def _fit_predict_silu_mlp(
    Xc_tr: np.ndarray,
    Xn_tr: np.ndarray,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    eval_pairs: list[tuple[np.ndarray, np.ndarray]],
    is_redeem: bool,
    *,
    seeds: tuple[int, ...] = _D2_SEEDS,
    h1: int = 14,
    h2: int = 8,
    gate_scale: float = 0.10,
    wd_hid: float = 0.004,
    wd_wo: float = 0.015,
    c1_w: float = 0.55,
    kappa_prox: float = 35.0,
) -> list[np.ndarray]:
    """2-Stage Bounded-Gate SiLU Residual MLP with exact analytical backprop on hybrid C1 loss."""
    n_cal = Xc_tr.shape[1]
    d_n = Xn_tr.shape[1]
    mu_n = np.zeros(d_n, dtype=float)
    sd_n = np.ones(d_n, dtype=float)
    mu_n[13:] = np.mean(Xn_tr[:, 13:], axis=0)
    sd_n[13:] = np.maximum(np.std(Xn_tr[:, 13:], axis=0), 1e-2)

    def _norm_n(X):
        Z = (X - mu_n) / sd_n
        Z[:, 13:] = np.clip(Z[:, 13:], -3.0, 3.0)
        return Z

    Zn_tr = _norm_n(Xn_tr)
    eval_zn = [_norm_n(Xn_e) for _, Xn_e in eval_pairs]

    n = len(Xc_tr)
    wn_full = w_tr / np.sum(w_tr)
    outs = [np.zeros(len(Xc_e), dtype=float) for Xc_e, _ in eval_pairs]

    wd_vec = np.zeros(n_cal, dtype=float)
    wd_vec[0:2] = 0.03 if not is_redeem else 0.04
    wd_vec[2:4] = 0.06 if not is_redeem else 0.08
    wd_vec[4:6] = 0.14 if not is_redeem else 0.18
    wd_vec[6] = 0.15
    wd_vec[7:9] = 0.004
    wd_vec[9:14] = (
        np.array([0.025, 0.08, 0.08, 0.04, 0.08])
        if not is_redeem
        else np.array([0.60, 0.60, 0.40, 0.25, 0.25])
    )
    wd_vec[14:24] = (
        np.array([0.11, 0.08, 0.18, 0.16, 0.08, 0.15, 0.15, 0.22, 0.30, 0.22])
        if not is_redeem
        else np.array([0.11, 0.08, 0.18, 0.28, 0.18, 0.80, 0.80, 0.22, 0.30, 0.22])
    )
    wd_vec[24:31] = 0.012
    wd_vec[31:33] = 0.005

    s1 = d_n * h1
    s2 = s1 + h1
    s3 = s2 + h1 * h2
    s4 = s3 + h2
    s5 = s4 + h2

    def unpack_nn(p):
        return (
            p[:s1].reshape(d_n, h1),
            p[s1:s2],
            p[s2:s3].reshape(h1, h2),
            p[s3:s4],
            p[s4:s5],
        )

    for seed in seeds:
        rng = np.random.default_rng(seed)
        keep = rng.random(n) < 0.88
        if keep.sum() < 40:
            keep = np.ones(n, dtype=bool)
        Xcb, Znb, yb, wb = Xc_tr[keep], Zn_tr[keep], y_tr[keep], wn_full[keep]
        wb = wb / np.sum(wb)

        # Stage 1: Direct proximal smooth C1 calendar skip
        XtW = Xcb.T * wb
        w_sk0 = np.linalg.solve(XtW @ Xcb + np.diag(wd_vec + 0.01), XtW @ np.clip(yb, -1.5, 1.5))
        b_o0 = float(wb @ (yb - Xcb @ w_sk0))
        q0 = np.concatenate([w_sk0, [b_o0]])

        def make_sk_obj(use_c1: bool, q_ref=None):
            def obj(q):
                ws, bo = q[:-1], q[-1]
                out = Xcb @ ws + bo
                if use_c1:
                    v, g_out = _hybrid_c1_mlp(out - yb, c1_w=c1_w)
                else:
                    v, g_out = _pseudo_huber(out - yb, delta=0.055)
                wg = wb * g_out
                val = float(wb @ v) + 0.5 * float(np.sum(wd_vec * ws * ws))
                grad = np.concatenate([Xcb.T @ wg + wd_vec * ws, [float(np.sum(wg))]])
                if q_ref is not None and kappa_prox > 0.0:
                    diff = q - q_ref
                    val += 0.5 * kappa_prox * float(np.sum(diff * diff))
                    grad += kappa_prox * diff
                return val, grad
            return obj

        rq1 = minimize(make_sk_obj(False), q0, jac=True, method="L-BFGS-B", options={"maxiter": 160, "ftol": 1e-12})
        q_cur = rq1.x
        for _ in range(2):
            rq2 = minimize(
                make_sk_obj(True, q_ref=q_cur),
                q_cur,
                jac=True,
                method="L-BFGS-B",
                options={"maxiter": 100, "ftol": 1e-12},
            )
            q_cur = rq2.x
        w_sk, b_o = q_cur[:-1], q_cur[-1]
        base_b = Xcb @ w_sk + b_o

        # Stage 2: Bounded-gate 2-layer SiLU neural residual
        W1_0 = rng.normal(0.0, 0.50 / np.sqrt(d_n), size=(d_n, h1))
        b1_0 = np.zeros(h1)
        W2_0 = rng.normal(0.0, 0.50 / np.sqrt(h1), size=(h1, h2))
        b2_0 = np.zeros(h2)
        w_o0 = rng.normal(0.0, 0.18 / np.sqrt(h2), size=h2)
        p0 = np.concatenate([W1_0.ravel(), b1_0, W2_0.ravel(), b2_0, w_o0])

        def nn_obj(p):
            W1, b1, W2, b2, w_o = unpack_nn(p)
            a1, da1 = _silu(Znb @ W1 + b1)
            a2, da2 = _silu(a1 @ W2 + b2)
            th = np.tanh(a2 @ w_o)
            out = base_b + gate_scale * th
            v, g_out = _hybrid_c1_mlp(out - yb, c1_w=c1_w)
            wg_raw = wb * g_out * gate_scale * (1.0 - th * th)
            reg = (
                0.5 * wd_hid * float(np.sum(W1 * W1) + np.sum(W2 * W2))
                + 0.5 * wd_wo * float(np.sum(w_o * w_o))
            )
            gw_o = a2.T @ wg_raw + wd_wo * w_o
            dz2 = np.outer(wg_raw, w_o) * da2
            gW2 = a1.T @ dz2 + wd_hid * W2
            gb2 = np.sum(dz2, axis=0)
            dz1 = (dz2 @ W2.T) * da1
            gW1 = Znb.T @ dz1 + wd_hid * W1
            gb1 = np.sum(dz1, axis=0)
            grad = np.concatenate([gW1.ravel(), gb1, gW2.ravel(), gb2, gw_o])
            return float(wb @ v) + reg, grad

        rn = minimize(nn_obj, p0, jac=True, method="L-BFGS-B", options={"maxiter": 100, "ftol": 1e-11})
        W1, b1, W2, b2, w_o = unpack_nn(rn.x)

        for j, ((Xc_e, _), Zn_e) in enumerate(zip(eval_pairs, eval_zn)):
            sk_e = Xc_e @ w_sk + b_o
            a1, _ = _silu(Zn_e @ W1 + b1)
            a2, _ = _silu(a1 @ W2 + b2)
            nn_e = gate_scale * np.tanh(a2 @ w_o)
            outs[j] += (sk_e + nn_e) / len(seeds)
    return outs


def _d2_fit_channel(
    train_use: pd.DataFrame,
    t_cal: pd.DataFrame,
    f_cal: pd.DataFrame,
    t_dates: pd.DatetimeIndex,
    cutoff: pd.Timestamp,
    col_cap: str,
    col_raw: str,
    *,
    is_redeem: bool,
    stress_all: np.ndarray,
    ch_kind: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    age_all = (cutoff - t_dates).days.to_numpy(float)
    is_hol_t = t_cal["is_statutory_holiday"].to_numpy(bool)
    post_mar = t_dates >= pd.Timestamp("2014-03-01")
    post_bnk_lim = t_dates >= pd.Timestamp("2014-03-15")
    ok_st = (~stress_all) if is_redeem else np.ones(len(t_dates), dtype=bool)

    y_cap = np.maximum(train_use[col_cap].to_numpy(float), 1.0)
    y_raw = np.maximum(train_use[col_raw].to_numpy(float), 1.0)
    bal = np.maximum(train_use["yBalance"].to_numpy(float), 1.0)
    usr = np.maximum(train_use["active_users"].to_numpy(float), 1.0)

    nm = "bal" if ch_kind == "tftocard" else ("usr" if ch_kind == "consume" else "none")
    y_for_stat = (y_cap / bal) if nm == "bal" else ((y_cap / usr) if nm == "usr" else y_cap)

    L_loc = _compute_clean_L_2pass(np.log(y_for_stat), t_cal, ok_st)
    y_stat = np.log(y_for_stat) - L_loc

    # Non-overlapping 14-day rolling causal origins (skipping initial 29-day launch transient)
    first_o = t_dates[0] + pd.Timedelta(days=29)
    blocks = list(pd.date_range(first_o, cutoff - pd.Timedelta(days=1), freq="14D"))
    Xc_p, Xn_p, Xt_p, y_p, d_p = [], [], [], [], []
    for idx_b, o in enumerate(blocks):
        nxt = blocks[idx_b + 1] if idx_b + 1 < len(blocks) else cutoff
        hm = t_dates <= o
        fm = (t_dates > o) & (t_dates <= nxt)
        if hm.sum() < 25 or fm.sum() == 0:
            continue
        st = _causal_origin_state(
            train_use.loc[hm], t_cal.loc[hm], o, col_cap, is_redeem, stress_all[hm], ch_kind, norm_mode=nm
        )
        Xc, Xn, Xt = _d2_featurize(
            t_cal.loc[fm], st, cutoff, is_eval=False, stress_col=stress_all[fm] if is_redeem else None
        )
        Xc_p.append(Xc)
        Xn_p.append(Xn)
        Xt_p.append(Xt)
        y_p.append(y_stat[fm])
        d_p.append(t_dates[fm])

    Xc_tr = np.vstack(Xc_p)
    Xn_tr = np.vstack(Xn_p)
    Xt_tr = np.vstack(Xt_p)
    y_tr = np.concatenate(y_p)
    all_td = pd.DatetimeIndex(np.concatenate(d_p))

    st_cut = _causal_origin_state(train_use, t_cal, cutoff, col_cap, is_redeem, stress_all, ch_kind, norm_mode=nm)
    Xc_te, Xn_te, Xt_te = _d2_featurize(f_cal, st_cut, cutoff, is_eval=True)
    rec_mask = age_all <= 140
    Xc_rec, Xn_rec, Xt_rec = _d2_featurize(t_cal.loc[rec_mask], st_cut, cutoff, is_eval=True)

    age_t = (cutoff - all_td).days.to_numpy(float)
    is_mat = np.asarray(all_td >= pd.Timestamp("2014-03-01"), dtype=bool)
    is_cny_mk = np.asarray(all_td == pd.Timestamp("2014-01-26"), dtype=bool)
    is_2013_mid = np.asarray(
        (all_td >= pd.Timestamp("2013-09-17")) & (all_td <= pd.Timestamp("2013-09-22")), dtype=bool
    )
    t_cal_idx = t_cal.set_index("report_date")
    is_hol_tr = t_cal_idx.loc[all_td, "is_statutory_holiday"].to_numpy(bool)
    is_rare_tr = (
        is_hol_tr
        | t_cal_idx.loc[all_td, "is_makeup_workday"].to_numpy(bool)
        | t_cal_idx.loc[all_td, "is_pre_holiday_workday_1"].to_numpy(bool)
        | t_cal_idx.loc[all_td, "is_pre_holiday_workday_2"].to_numpy(bool)
        | t_cal_idx.loc[all_td, "is_post_holiday_workday_1"].to_numpy(bool)
    )
    is_st_tr = pd.Series(stress_all, index=t_dates).loc[all_td].to_numpy(bool)

    thl = 1200.0 if is_redeem else (120.0 if ch_kind == "bank" else 240.0)
    pmw = 1.0 if is_redeem else 0.45
    w_ord = np.where(is_mat, 1.0, pmw) * np.exp2(-age_t / thl)
    w_rare = np.where(is_mat, 2.2, np.where(is_2013_mid, 0.15, 0.70)) * np.maximum(np.exp2(-age_t / 240.0), 0.50)
    w = np.where(is_rare_tr, w_rare, w_ord)
    w = np.where(is_cny_mk, w * 0.05, w)
    w_tree = np.where(is_st_tr & is_redeem, w * 0.05, w)
    w_tree = w_tree / np.mean(w_tree)
    w_mlp = w / np.mean(w)

    # Strictly within-train second-pass local median refinement
    wn = w_mlp / np.sum(w_mlp)
    wd_p = np.full(Xc_tr.shape[1], 0.05)
    XtW = Xc_tr.T * wn
    ws0 = np.linalg.solve(XtW @ Xc_tr + np.diag(wd_p), XtW @ np.clip(y_tr, -1.5, 1.5))
    eta_all = pd.Series(Xc_tr @ ws0, index=all_td).reindex(t_dates).fillna(0.0).to_numpy(float)
    u_clean = np.log(y_for_stat) - eta_all
    L_loc2 = (
        pd.Series(np.where((~is_hol_t) & ok_st, u_clean, np.nan))
        .rolling(29, center=True, min_periods=5)
        .median()
        .interpolate(limit_direction="both")
        .to_numpy(float)
    )
    y_tr = pd.Series(np.log(y_for_stat) - L_loc2, index=t_dates).loc[all_td].to_numpy(float)

    c1_tree = 0.50

    def lgb_c1_obj(preds, dataset):
        g, h = _tree_c1_grad_hess(preds - dataset.get_label(), c1_w=c1_tree)
        wt = dataset.get_weight()
        return (g * wt, h * wt) if wt is not None else (g, h)

    # Learner 1: 5-seed extra_trees LightGBM (Huber -> direct smooth C1)
    dt_tr = lgb.Dataset(
        Xt_tr.astype(np.float32),
        label=y_tr.astype(np.float32),
        weight=w_tree.astype(np.float32),
        params={"max_bin": 12, "feature_pre_filter": False},
        free_raw_data=False,
    )
    e_lgb_te = np.zeros(len(Xt_te), dtype=float)
    e_lgb_rec = np.zeros(len(Xt_rec), dtype=float)
    for seed in _D2_SEEDS:
        bp = dict(
            verbosity=-1,
            num_threads=1,
            deterministic=True,
            force_col_wise=True,
            seed=seed,
            extra_trees=True,
            max_depth=2,
            num_leaves=4,
            min_data_in_leaf=3,
            min_sum_hessian_in_leaf=0.5,
            lambda_l2=5.5,
            learning_rate=0.055,
            bagging_freq=1,
            bagging_fraction=0.85,
            feature_fraction=0.78,
            max_bin=12,
        )
        b1 = lgb.train({**bp, "objective": "huber", "alpha": 0.35}, dt_tr, num_boost_round=175)
        bst = lgb.train(
            {**bp, "objective": lgb_c1_obj, "learning_rate": 0.033},
            dt_tr,
            num_boost_round=60,
            init_model=b1,
        )
        e_lgb_te += bst.predict(Xt_te.astype(np.float32), raw_score=True, num_threads=1) / len(_D2_SEEDS)
        e_lgb_rec += bst.predict(Xt_rec.astype(np.float32), raw_score=True, num_threads=1) / len(_D2_SEEDS)

    # Learner 2: 5-seed SymmetricTree CatBoost (Huber -> custom Newton smooth C1)
    e_cat_te = np.zeros(len(Xt_te), dtype=float)
    e_cat_rec = np.zeros(len(Xt_rec), dtype=float)
    for seed in _D2_SEEDS:
        cb_kw = dict(
            eval_metric="RMSE",
            depth=3,
            l2_leaf_reg=10.0,
            grow_policy="SymmetricTree",
            bootstrap_type="Bernoulli",
            subsample=0.85,
            rsm=0.78,
            random_strength=3.0,
            random_seed=seed,
            learning_rate=0.055,
            verbose=False,
            thread_count=1,
            allow_writing_files=False,
            border_count=12,
        )
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Failed to import numba")
            cb1 = CatBoostRegressor(loss_function="Huber:delta=0.16", iterations=210, **cb_kw)
            cb1.fit(Xt_tr, y_tr, sample_weight=w_tree)
            p_tr = cb1.predict(Xt_tr, thread_count=1)
            p_te = cb1.predict(Xt_te, thread_count=1)
            p_rc = cb1.predict(Xt_rec, thread_count=1)
            pool2 = Pool(Xt_tr, label=y_tr, weight=w_tree, baseline=p_tr)
            cb2 = CatBoostRegressor(
                loss_function=_CatC1Objective(c1_w=c1_tree),
                iterations=60,
                leaf_estimation_method="Newton",
                leaf_estimation_iterations=1,
                **{**cb_kw, "learning_rate": 0.033},
            )
            cb2.fit(pool2)
            e_cat_te += (p_te + cb2.predict(Xt_te, thread_count=1)) / len(_D2_SEEDS)
            e_cat_rec += (p_rc + cb2.predict(Xt_rec, thread_count=1)) / len(_D2_SEEDS)

    # Learner 3: 5-seed 2-Stage Bounded-Gate SiLU Residual MLP
    e_mlp_te, e_mlp_rec = _fit_predict_silu_mlp(
        Xc_tr,
        Xn_tr,
        y_tr,
        w_mlp,
        [(Xc_te, Xn_te), (Xc_rec, Xn_rec)],
        is_redeem,
        seeds=_D2_SEEDS,
        h1=14,
        h2=8,
        gate_scale=0.10,
        wd_hid=0.004,
        wd_wo=0.015,
        c1_w=0.55,
        kappa_prox=35.0,
    )

    age_r = age_all[rec_mask]
    nh_r = ~is_hol_t[rec_mask]
    pm_r = post_mar[rec_mask]
    pbl_r = post_bnk_lim[rec_mask]
    st_r = stress_all[rec_mask]
    yr_r = y_raw[rec_mask]

    def restore(e_rec: np.ndarray, e_te: np.ndarray, *, is_tree: bool) -> np.ndarray:
        u_r = yr_r / np.exp(np.clip(e_rec, -2.5, 1.5))
        lp = 0.35 if is_tree else 0.70
        lr = 0.90
        if ch_kind == "bank":
            mf = (age_r <= 21) & nh_r
            ms = (age_r <= 49) & nh_r
            if (mf & pbl_r).sum() >= 10:
                mf = mf & pbl_r
            elif (mf & pm_r).sum() >= 10:
                mf = mf & pm_r
            if (ms & pbl_r).sum() >= 12:
                ms = ms & pbl_r
            elif (ms & pm_r).sum() >= 12:
                ms = ms & pm_r
            if mf.sum() < 7:
                mf = age_r <= 21
            if ms.sum() < 7:
                ms = age_r <= 35
            lf = _fit_c1_scalar(np.log(np.maximum(u_r[mf], 1.0)), np.exp2(-age_r[mf] / 14.0), c1_blend=lp)
            ls = _fit_c1_scalar(np.log(np.maximum(u_r[ms], 1.0)), np.exp2(-age_r[ms] / 30.0), c1_blend=lp)
            log_lv = 0.55 * lf + 0.45 * ls
            sprd = (train_use["mfd_7daily_yield"] - train_use["Interest_1_M"]).to_numpy(float)
            s7 = float(np.mean(sprd[-7:]))
            s28 = float(np.mean(sprd[-28:])) if len(sprd) >= 28 else s7
            log_lv += 0.14 * float(np.clip(s7 - s28, -1.0, 1.0))
            lv = float(np.exp(log_lv))
        elif ch_kind == "p_bal":
            mf = (age_r <= 28) & nh_r
            ms = (age_r <= 63) & nh_r
            if (ms & pm_r).sum() >= 14:
                ms = ms & pm_r
            lf = _fit_c1_scalar(np.log(np.maximum(u_r[mf], 1.0)), np.exp2(-age_r[mf] / 18.0), c1_blend=lp)
            ls = _fit_c1_scalar(np.log(np.maximum(u_r[ms], 1.0)), np.exp2(-age_r[ms] / 42.0), c1_blend=lp)
            lv = float(np.exp(0.50 * lf + 0.50 * ls))
        elif ch_kind == "consume":
            mf = (age_r <= 28) & nh_r
            ms = (age_r <= 56) & nh_r
            lf = _fit_c1_scalar(np.log(np.maximum(u_r[mf], 1.0)), np.exp2(-age_r[mf] / 18.0), c1_blend=lr)
            ls = _fit_c1_scalar(np.log(np.maximum(u_r[ms], 1.0)), np.exp2(-age_r[ms] / 35.0), c1_blend=lr)
            lv = float(np.exp(0.60 * lf + 0.40 * ls))
        elif ch_kind == "tftobal":
            mf = (age_r <= 42) & nh_r
            ms = (age_r <= 98) & nh_r
            lf = _fit_c1_scalar(np.log(np.maximum(u_r[mf], 1.0)), np.exp2(-age_r[mf] / 28.0), c1_blend=lr)
            ls = _fit_c1_scalar(np.log(np.maximum(u_r[ms], 1.0)), np.exp2(-age_r[ms] / 60.0), c1_blend=lr)
            lv = float(np.exp(0.40 * lf + 0.60 * ls))
        else:
            mf = (age_r <= 28) & nh_r
            ms = (age_r <= 140) & nh_r
            if (mf & (~st_r)).sum() >= 10:
                mf = mf & (~st_r)
            if (ms & (~st_r)).sum() >= 14:
                ms = ms & (~st_r)
            if mf.sum() < 7:
                mf = (age_r <= 49) & nh_r & (~st_r)
                if mf.sum() < 7:
                    mf = age_r <= 35
            if ms.sum() < 7:
                ms = age_r <= 56
            lf = _fit_c1_scalar(np.log(np.maximum(u_r[mf], 1.0)), np.exp2(-age_r[mf] / 18.0), c1_blend=lr)
            ls = _fit_c1_scalar(np.log(np.maximum(u_r[ms], 1.0)), np.exp2(-age_r[ms] / 85.0), c1_blend=lr)
            lv = float(np.exp(0.19 * lf + 0.81 * ls))
        return np.maximum(lv * np.exp(np.clip(e_te, -2.5, 1.5)), 1.0)

    return (
        restore(e_lgb_rec, e_lgb_te, is_tree=True),
        restore(e_cat_rec, e_cat_te, is_tree=True),
        restore(e_mlp_rec, e_mlp_te, is_tree=False),
    )


def r8_d2_standalone_direct_gbdt_mlp_cn(
    train_df: pd.DataFrame,
    future_df: pd.DataFrame,
    cutoff_date,
    *,
    cat4_gate: bool = True,
) -> pd.DataFrame:
    """True Standalone Multi-Horizon Direct-Metric LightGBM + CatBoost + SiLU Residual MLP."""
    with threadpool_limits(1):
        cutoff = pd.Timestamp(cutoff_date)
        train = (
            train_df.loc[pd.to_datetime(train_df["report_date"]) <= cutoff]
            .sort_values("report_date")
            .reset_index(drop=True)
        )
        f_dates = pd.DatetimeIndex(pd.to_datetime(future_df["report_date"]))
        f_cal = build_calendar_df(f_dates.min(), f_dates.max()).loc[f_dates].reset_index(drop=True)
        t_dates = pd.DatetimeIndex(train["report_date"])
        t_cal = build_calendar_df(t_dates.min(), t_dates.max()).loc[t_dates].reset_index(drop=True)

        c4_fired_raw, c4_step, c4_prior = _detect_cat4_step(train)
        c4_fired = bool(cat4_gate and c4_fired_raw)
        age_all = (cutoff - t_dates).days.to_numpy(float)
        stress_all = _detect_outflow_stress(train, t_cal)
        zero_st = np.zeros(len(t_dates), dtype=bool)

        train_r = train.copy()
        if c4_fired:
            c4_ex = np.maximum(0.0, train_r["category4"].to_numpy(float) - c4_prior)
            rm = age_all <= 21
            for col in ("total_redeem_amt", "redeem_cap_200k", "consume_amt"):
                train_r[col] = np.maximum(1.0, train_r[col].to_numpy(float) - np.where(rm, c4_ex, 0.0))

        pb_l, pb_c, pb_m = _d2_fit_channel(
            train, t_cal, f_cal, t_dates, cutoff,
            "purchase_bal_amt", "purchase_bal_amt",
            is_redeem=False, stress_all=zero_st, ch_kind="p_bal",
        )
        dir_raw = np.maximum(train["direct_purchase_amt"].to_numpy(float), 1.0)
        dir_cap = np.maximum(train["purchase_cap_200k"].to_numpy(float) - train["share_amt"].to_numpy(float), 1.0)
        tr_p = train.copy()
        tr_p["bank_cap"] = np.maximum(1.0, tr_p["purchase_bank_amt"].to_numpy(float) * np.clip(dir_cap / dir_raw, 0.2, 1.0))
        pk_l, pk_c, pk_m = _d2_fit_channel(
            tr_p, t_cal, f_cal, t_dates, cutoff,
            "bank_cap", "purchase_bank_amt",
            is_redeem=False, stress_all=zero_st, ch_kind="bank",
        )
        shr = float(train["share_amt"].tail(7).median())
        p_lgb, p_cat, p_mlp = pb_l + pk_l + shr, pb_c + pk_c + shr, pb_m + pk_m + shr

        rc_l, rc_c, rc_m = _d2_fit_channel(
            train_r, t_cal, f_cal, t_dates, cutoff,
            "consume_amt", "consume_amt",
            is_redeem=True, stress_all=zero_st, ch_kind="consume",
        )
        rb_l, rb_c, rb_m = _d2_fit_channel(
            train_r, t_cal, f_cal, t_dates, cutoff,
            "tftobal_amt", "tftobal_amt",
            is_redeem=True, stress_all=zero_st, ch_kind="tftobal",
        )
        train_r["crd_cap"] = np.maximum(
            1.0,
            train_r["redeem_cap_200k"].to_numpy(float)
            - train_r["consume_amt"].to_numpy(float)
            - train_r["tftobal_amt"].to_numpy(float),
        )
        rk_l, rk_c, rk_m = _d2_fit_channel(
            train_r, t_cal, f_cal, t_dates, cutoff,
            "crd_cap", "tftocard_amt",
            is_redeem=True, stress_all=stress_all, ch_kind="tftocard",
        )
        r_lgb, r_cat, r_mlp = rc_l + rb_l + rk_l, rc_c + rb_c + rk_c, rc_m + rb_m + rk_m

        if c4_fired:
            ret = np.where(
                f_cal["is_statutory_holiday"].to_numpy(bool),
                0.78,
                np.where(f_cal["is_workday"].to_numpy(bool), 1.00, 0.87),
            )
            r_lgb = r_lgb + c4_step * ret
            r_cat = r_cat + c4_step * ret
            r_mlp = r_mlp + c4_step * ret

        w_l, w_c, w_m = 0.35, 0.20, 0.45
        pred_p = w_l * p_lgb + w_c * p_cat + w_m * p_mlp
        pred_r = w_l * r_lgb + w_c * r_cat + w_m * r_mlp

        out = pd.DataFrame({
            "report_date": f_dates,
            "pred_purchase": np.maximum(pred_p, 1.0),
            "pred_redeem": np.maximum(pred_r, 1.0),
        })
        out.attrs["cat4_break_gate"] = c4_fired
        out.attrs["cat4_step_fen"] = float(c4_step if c4_fired else 0.0)
        return out
