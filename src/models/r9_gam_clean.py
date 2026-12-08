"""Round 9 Workstream W33D — Paradigm 4 Standalone Direct-Metric TV-P-Spline GAM (`r9_d1_tv_pspline_gam_clean_cn`).

100% STANDALONE / ZERO CLONING / ZERO IMPORT OF ANY OTHER MODEL MODULE:
This module is completely self-contained and imports ONLY standard scientific
libraries (numpy, pandas, scipy, sklearn, threadpoolctl) plus `src.calendar_cn`.
It does NOT import r6_decoupled_periodic, r7_decoupled_periodic_v2,
r8_periodic_clean, r6_micro_ledger, r7_gam_ml_v2, r8_gam_ml_standalone, or any
other model module.

Surgical upgrades over r8_d1_standalone_tv_pspline_gam_cn (all strictly <= cutoff_date):
1. Preserve r8_d1's post-June Redeem breakthrough intact:
   - Identical 10-knot cyclic cubic B-spline DOM, 4-knot weekend x DOM tensor-product
     spline, ANOVA + centered damped time-varying DOW, causal outflow-stress detector,
     28d/140d Redeem level stabilization, proximal C1 optimization (c1_blend=0.75),
     and causal late-origin category4 retail step add-back.
2. Purchase Early-Month Spline & Level Stabilization (Purchase ONLY):
   - Smoother 6-knot cyclic cubic B-spline DOM with stronger 2nd-difference penalty
     (eliminates 10-knot overfitting at DOM=1 and DOM=14).
   - Automated month-start (DOM=1) workday DOW attenuation toward average workday
     (prevents Friday DOM=1 under-prediction on 2014-08-01 and Monday DOM=1
     double-counting overshoot on 2014-09-01).
   - Phase-aligned multi-window (30d/70d) Purchase level estimator eliminating the
     21d/14hl mid-month vs month-end DOM phase-alias bias, paired with causal
     one-sided negative yield-Shibor spread and extreme 14d net-outflow damping
     (both strictly zero during calm regimes such as late August 2014).
3. Sparse Event Bayesian Ridge Calibration (excluding CNY 2014-01-26 outlier):
   - Isolates 1-day New Year's holiday (2014-01-01, hol_len=1) from 3-day short
     statutory holidays and hol_last, preventing Jan 1's 2.3x bank inflow spike
     from corrupting 3-day statutory holiday Purchase forecasts.
   - Cleanly separates non-post-holiday tiaoxiu makeup workdays (anchored to
     (work + off)/2 with strong ridge shrinkage) from post-holiday return days
     (anchored to full workday with shared post1 contrast and Bayesian ridge prior
     toward 1.08*work on tftocard T+1 bank-clearing backlog).
   - Regularizes Purchase 3-day statutory holiday contrasts toward weekend (off)
     with mild middle-day dip and partial DOM=1 overlap, and strengthens Redeem
     pre1_short ridge shrinkage so a single pre-Qingming day cannot distort
     subsequent pre-holiday workdays.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.preprocessing import SplineTransformer
from threadpoolctl import threadpool_limits

from src.calendar_cn import build_calendar_df

# ---------------------------------------------------------------------------
# Smooth C1 Competition Loss (C1-continuous at e = 0 and e = 0.30)
# ---------------------------------------------------------------------------
_C1_TAPER = 0.285
_C1_LIMIT = 0.30
_C1_EXP_DEN = -np.expm1(-6.0 * _C1_LIMIT)

_WORKDAY_AVG_OH = np.array([0.2, 0.2, 0.2, 0.2, 0.2, 0.0, 0.0], dtype=float)
_WEEKEND_AVG_OH = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.5], dtype=float)
_MAKEUP_MID_OH = 0.5 * (_WORKDAY_AVG_OH + _WEEKEND_AVG_OH)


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


# ---------------------------------------------------------------------------
# Penalized Cyclic P-Spline & Orthonormal ANOVA DOW Basis
# ---------------------------------------------------------------------------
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


# ---------------------------------------------------------------------------
# Clean Middle-of-Plateau Hyperparameters (Round 9 W33D)
# ---------------------------------------------------------------------------
_R9_D1_CFG = dict(
    # Static & time-varying DOW (Redeem 100% preserved from r8_d1)
    lam_dow_ww=0.002,
    lam_dow_within=0.02,
    lam_dow_wknd=0.015,
    lam_tv_ww=1.2,
    lam_tv_within=5.0,
    lam_tv_wknd=2.5,
    tv_tau=140.0,
    tv_gamma_fut=0.0,
    # Purchase DOM=1 workday DOW attenuation (automated payroll/billing inflows)
    p_dom1_dow_atten=0.80,
    # Cyclic DOM P-splines: Purchase clean 6-knot smooth; Redeem exact 10-knot preserved
    p_dom_knots=6,
    r_dom_knots=10,
    lam_dom_diff=2.10,
    bnk_dom_diff=1.60,
    r_dom_diff=0.25,
    con_dom_diff=0.70,
    p_dom_ridge=0.03,
    r_dom_ridge=0.02,
    lam_wk_dom=0.25,
    r_lam_wk_dom=0.10,
    # Payday & month-edge regularization
    lam_payday=0.06,
    p_dom1_mult=0.50,
    p_dom2_mult=1.2,
    p_mend_mult=1.2,
    p_pmid_mult=0.6,
    p_pshw_mult=1.2,
    p_dom1_on_shorthol=0.30,
    # Sparse holiday & tiaoxiu Bayesian ridge calibration
    lam_hol=0.12,
    p_short_hol_mu=0.0,
    p_short_hol_mult=10.0,
    p_hol_last_mult=5.0,
    p_short_mid_mu=-0.13,
    p_short_mid_mult=2.8,
    r_pre1_s_mult=18.0,
    mk_nonpost_mult=15.0,
    post1_crd_mu=float(np.log(1.08)),
    post1_crd_mult=4.0,
    post1_other_r_mu=0.0,
    post1_other_r_mult=6.0,
    post1_p_mu=0.03,
    post1_p_mult=12.0,
    # Historical sample weights (Redeem 100% preserved from r8_d1)
    pre_mature_w_p=0.45,
    pre_mature_w_r=1.0,
    pre_mature_w_con=0.75,
    ord_hl_p=240.0,
    ord_hl_r=1200.0,
    ord_hl_con=500.0,
    bnk_ord_hl=120.0,
    # Purchase level stabilization: phase-aligned 30d/70d + one-sided negative spread & extreme outflow
    bnk_win_f=30,
    bnk_hl_f=35.0,
    bnk_win_s=70,
    bnk_hl_s=60.0,
    bnk_wf=0.40,
    bal_win_f=30,
    bal_hl_f=35.0,
    bal_win_s=70,
    bal_hl_s=60.0,
    bal_wf=0.40,
    bnk_sneg_beta=0.12,
    bal_sneg_beta=0.035,
    bnk_nf14_beta=0.14,
    bal_nf14_beta=0.09,
    nf14_thresh=-0.25,
    # Redeem level estimation: 100% preserved from r8_d1
    r_win_f=28,
    r_hl_f=18.0,
    r_win_s=140,
    r_hl_s=85.0,
    r_wf=0.19,
    # Direct proximal smooth C1 optimizer
    kappa=220.0,
    n_prox=2,
    c1_blend=0.50,
    r_c1_blend=0.75,
    c1_reg_mult=1.5,
    gam_near=0.035,
    lv_c1_blend=0.90,
)


def _r9_design_and_penalty(
    cal_df: pd.DataFrame,
    cutoff_ts: pd.Timestamp,
    *,
    is_future: bool,
    is_redeem: bool,
    ch_kind: str,
    cfg: dict,
    phi_mu: float = 0.0,
    stress_hist: np.ndarray | None = None,
    dom_diff_override: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build GAM design matrix X, block-diagonal penalty P, and Bayesian prior mean mu_prior."""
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
    cols: list[np.ndarray] = []
    pen_blocks: list[np.ndarray] = []
    mu_blocks: list[np.ndarray] = []

    def add_block(C: np.ndarray, P_blk: np.ndarray, mu_blk: np.ndarray | None = None):
        cols.append(C)
        pen_blocks.append(P_blk)
        if mu_blk is None:
            mu_blocks.append(np.zeros(P_blk.shape[0], dtype=float))
        else:
            mu_blocks.append(np.asarray(mu_blk, dtype=float))

    # 0. Intercept
    add_block(np.ones((n, 1), dtype=float), np.zeros((1, 1), dtype=float))

    # 1. ANOVA-decomposed static DOW basis
    # Purchase DOM=1 workday inflows are largely calendar-day triggered (payroll/auto-transfer),
    # attenuating within-workday Mon..Fri variation.
    dow_oh = np.eye(7, dtype=float)[dow] * ordinary[:, None]
    if (not is_redeem) and cfg["p_dom1_dow_atten"] > 0.0:
        atten = cfg["p_dom1_dow_atten"]
        dom1_wk = (dom == 1) & ordinary & is_work
        dow_oh_use = np.where(
            dom1_wk[:, None],
            (1.0 - atten) * dow_oh + atten * _WORKDAY_AVG_OH[None, :],
            dow_oh,
        )
    else:
        dow_oh_use = dow_oh

    # Structural tiaoxiu anchors:
    # - Non-post makeup workdays -> (work + off)/2 midpoint
    # - Post-holiday return makeup workdays -> full workday average
    # - Statutory holidays -> weekend (off) average
    mk_nonpost = is_makeup & (~post1)
    mk_post = is_makeup & post1
    dow_oh_full = np.where(mk_nonpost[:, None], _MAKEUP_MID_OH[None, :], dow_oh_use)
    dow_oh_full = np.where(mk_post[:, None], _WORKDAY_AVG_OH[None, :], dow_oh_full)
    dow_oh_full = np.where(is_hol[:, None], _WEEKEND_AVG_OH[None, :], dow_oh_full)
    add_block(
        dow_oh_full @ _B_DOW,
        np.diag([
            cfg["lam_dow_ww"],
            cfg["lam_dow_within"],
            cfg["lam_dow_within"],
            cfg["lam_dow_within"],
            cfg["lam_dow_within"],
            cfg["lam_dow_wknd"],
        ]),
    )

    # 2. Penalized centered damped time-varying DOW splines
    dt_days = (dates - cutoff_ts).days.to_numpy(dtype=float)
    tau = cfg["tv_tau"]
    if is_future:
        phi_raw = cfg["tv_gamma_fut"] * np.tanh(np.maximum(dt_days, 0.0) / tau)
    else:
        phi_raw = -np.tanh(np.maximum(-dt_days, 0.0) / tau)
    phi_c = phi_raw - phi_mu
    add_block(
        (dow_oh_use @ _B_DOW) * phi_c[:, None],
        np.diag([
            cfg["lam_tv_ww"],
            cfg["lam_tv_within"],
            cfg["lam_tv_within"],
            cfg["lam_tv_within"],
            cfg["lam_tv_within"],
            cfg["lam_tv_wknd"],
        ]),
    )

    # 3. Cyclic periodic cubic B-spline DOM with 2nd-difference smoothness penalty
    # Purchase: clean 6-knot smooth spline; Redeem: exact 10-knot r8_d1 core preserved
    n_knots = cfg["r_dom_knots"] if is_redeem else cfg["p_dom_knots"]
    B_dom = _build_dom_spline(dom_frac, n_knots=n_knots) * (~is_hol)[:, None]
    ones_mat = np.ones((n_knots, n_knots), dtype=float) / n_knots
    ldd = cfg["lam_dom_diff"] if dom_diff_override is None else dom_diff_override
    ldr = cfg["r_dom_ridge"] if is_redeem else cfg["p_dom_ridge"]
    add_block(B_dom, ldd * _cyclic_d2_penalty(n_knots) + ldr * np.eye(n_knots) + 10.0 * ones_mat)

    # 4. Weekend x Cyclic DOM tensor-product spline (4 knots)
    lam_wk = cfg["r_lam_wk_dom"] if is_redeem else cfg["lam_wk_dom"]
    B_wk_dom = _build_dom_spline(dom_frac, n_knots=4) * (ordinary & is_wknd)[:, None]
    ones4 = np.ones((4, 4), dtype=float) / 4.0
    add_block(B_wk_dom, lam_wk * _cyclic_d2_penalty(4) + (lam_wk * 0.25) * np.eye(4) + 10.0 * ones4)

    # 5. Payday & month-edge indicators
    is_short_hol_3 = is_hol & (hol_len >= 2) & (hol_len <= 3)
    if (not is_redeem) and cfg["p_dom1_on_shorthol"] > 0.0:
        dom1_ord = ((dom == 1) & (~is_hol)).astype(float) + cfg["p_dom1_on_shorthol"] * (
            (dom == 1) & is_short_hol_3
        ).astype(float)
    else:
        dom1_ord = ((dom == 1) & (~is_hol)).astype(float)
    dom2_ord = ((dom == 2) & (~is_hol)).astype(float)
    mend_ord = (is_mend & (~is_hol)).astype(float)
    payday_mid = (payday_ex & (dom > 1) & (~is_hol)).astype(float)
    payday_sh_w = (payday_sh & is_work).astype(float)
    lp = cfg["lam_payday"]
    if is_redeem:
        p_pay = np.diag([lp * 12.0, lp * 12.0, lp * 6.0, lp * 4.0, lp * 4.0])
    else:
        p_pay = np.diag([
            lp * cfg["p_dom1_mult"],
            lp * cfg["p_dom2_mult"],
            lp * cfg["p_mend_mult"],
            lp * cfg["p_pmid_mult"],
            lp * cfg["p_pshw_mult"],
        ])
    add_block(np.column_stack([dom1_ord, dom2_ord, mend_ord, payday_mid, payday_sh_w]), p_pay)

    # 6. Hierarchical Chinese holiday & tiaoxiu basis with Bayesian ridge priors
    lh = cfg["lam_hol"]
    is_1day_hol = (is_hol & (hol_len == 1)).astype(float)
    is_short_hol = is_short_hol_3.astype(float)
    is_long_hol = (is_hol & (hol_len >= 7)).astype(float)
    hol_last = (is_hol & is_hol_last & (hol_len >= 2)).astype(float)
    pos_long = np.where(hol_len >= 7, (hol_idx - 1.0) / np.maximum(hol_len - 1.0, 1.0), 0.0)
    long_pos1 = is_long_hol * (2.0 * pos_long - 1.0)
    long_pos2 = is_long_hol * ((2.0 * pos_long - 1.0) ** 2 - 0.333)

    pre1_short = (pre1 & (~pre1_long)).astype(float)
    pre1_long_f = pre1_long.astype(float)
    pre2_short = (pre2 & (~pre2_long)).astype(float)
    pre2_long_f = pre2_long.astype(float)
    post1_all = post1.astype(float)
    post1_long_extra = (post1 & (cal_df["days_since_prev_long_holiday"].to_numpy(int) <= 2)).astype(float)
    makeup_nonpost = (is_makeup & (~post1)).astype(float)
    makeup_post_extra = (is_makeup & post1).astype(float)

    pre2_mult = 8.0 if is_redeem else 1.5
    short_mult = 1.1 if is_redeem else cfg["p_short_hol_mult"]
    last_mult = 2.0 if is_redeem else cfg["p_hol_last_mult"]
    pre1s_mult = cfg["r_pre1_s_mult"] if is_redeem else 1.6
    if not is_redeem:
        post1_mult, post1_mu = cfg["post1_p_mult"], cfg["post1_p_mu"]
    elif ch_kind == "tftocard":
        post1_mult, post1_mu = cfg["post1_crd_mult"], cfg["post1_crd_mu"]
    else:
        post1_mult, post1_mu = cfg["post1_other_r_mult"], cfg["post1_other_r_mu"]

    hol_list = [
        is_short_hol,
        is_long_hol,
        hol_last,
        long_pos1,
        long_pos2,
        pre1_short,
        pre1_long_f,
        pre2_short,
        pre2_long_f,
        post1_all,
        post1_long_extra,
        makeup_nonpost,
        makeup_post_extra,
        is_1day_hol,
    ]
    pen_list = [
        lh * short_mult,
        lh * 0.7,
        lh * last_mult,
        lh * 1.8,
        lh * 2.2,
        lh * pre1s_mult,
        lh * (1.8 if is_redeem else 0.7),
        lh * pre2_mult,
        lh * pre2_mult,
        lh * post1_mult,
        lh * 3.0,
        lh * cfg["mk_nonpost_mult"],
        lh * 12.0,
        0.05,
    ]
    mu_list = [0.0] * 14
    mu_list[9] = post1_mu
    if not is_redeem:
        mu_list[0] = cfg["p_short_hol_mu"]
        short_mid = (is_short_hol_3 & (hol_idx == 2) & (dom != 1)).astype(float)
        hol_list.append(short_mid)
        pen_list.append(lh * cfg["p_short_mid_mult"])
        mu_list.append(cfg["p_short_mid_mu"])

    add_block(np.column_stack(hol_list), np.diag(pen_list), np.asarray(mu_list, dtype=float))

    # 7. Historical-only indicators (STRICTLY ZERO on future dates!)
    if is_future:
        hist_only = np.zeros((n, 2), dtype=float)
    else:
        stress_col = stress_hist.astype(float) if stress_hist is not None else np.zeros(n, dtype=float)
        cny_makeup = (dates == pd.Timestamp("2014-01-26")).astype(float)
        hist_only = np.column_stack([stress_col, cny_makeup])
    add_block(hist_only, np.diag([0.005, 0.005]))

    X = np.hstack(cols)
    mu_prior = np.concatenate(mu_blocks)
    dim = X.shape[1]
    P = np.zeros((dim, dim), dtype=float)
    idx = 0
    for B in pen_blocks:
        k = B.shape[0]
        P[idx : idx + k, idx : idx + k] = B
        idx += k
    return X, P, mu_prior


def _fit_gam_c1(
    X: np.ndarray,
    z: np.ndarray,
    w: np.ndarray,
    P: np.ndarray,
    mu_prior: np.ndarray,
    *,
    kappa: float = 220.0,
    n_prox: int = 2,
    c1_blend: float = 0.50,
    c1_reg_mult: float = 1.5,
    gam_near: float = 0.035,
) -> np.ndarray:
    """Two-stage L-BFGS-B solver: pseudo-Huber warm start -> proximal smooth C1 refinement."""
    wn = w / np.sum(w)

    def h_obj(th):
        res = X @ th - z
        v, g = _pseudo_huber(res, delta=0.05)
        d_pr = th - mu_prior
        return float(wn @ v + 0.5 * (d_pr @ (P @ d_pr))), (wn * g) @ X + (P @ d_pr)

    r0 = minimize(
        h_obj,
        mu_prior.copy(),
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
            d_pr = th - mu_prior
            diff = th - th_ref
            val = float(wn @ v + 0.5 * (d_pr @ (P_c1 @ d_pr)) + 0.5 * (diff @ (G_prox @ diff)))
            grad = (wn * g) @ X + (P_c1 @ d_pr) + (G_prox @ diff)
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


def _r9_fit_channel(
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
    cfg = _R9_D1_CFG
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

    X_tr_all, P, mu_prior = _r9_design_and_penalty(
        t_cal,
        cutoff,
        is_future=False,
        is_redeem=is_redeem,
        ch_kind=ch_kind,
        cfg=cfg,
        phi_mu=phi_mu,
        stress_hist=destress_mask,
        dom_diff_override=dom_diff_ov,
    )
    X_fu, _, _ = _r9_design_and_penalty(
        f_cal,
        cutoff,
        is_future=True,
        is_redeem=is_redeem,
        ch_kind=ch_kind,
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
            mu_prior,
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

    if ch_kind in ("bank", "p_bal"):
        # Strictly causal one-sided liquidity-squeeze & extreme net-outflow stabilizers
        sprd = (train_use["mfd_7daily_yield"] - train_use["Interest_1_M"]).to_numpy(float)
        s7 = float(np.mean(sprd[-7:]))
        s28 = float(np.mean(sprd[-28:])) if len(sprd) >= 28 else s7
        s_neg = float(np.clip(min(s7 - s28, 0.0), -1.0, 0.0))

        nf14_sum = float(np.sum(train_use["net_flow"].to_numpy(float)[-14:]))
        p14_sum = float(np.sum(train_use["total_purchase_amt"].to_numpy(float)[-14:]))
        nf14_ratio = nf14_sum / max(p14_sum, 1.0)
        nf14_ex = float(np.clip(min(nf14_ratio - cfg["nf14_thresh"], 0.0), -0.50, 0.0))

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
            lf = _fit_c1_scalar(
                np.log(np.maximum(u_raw[m_f], 1.0)),
                np.exp2(-age[m_f] / cfg["bnk_hl_f"]),
                c1_blend=lvc,
            )
            ls = _fit_c1_scalar(
                np.log(np.maximum(u_raw[m_s], 1.0)),
                np.exp2(-age[m_s] / cfg["bnk_hl_s"]),
                c1_blend=lvc,
            )
            log_lv = cfg["bnk_wf"] * lf + (1.0 - cfg["bnk_wf"]) * ls
            log_lv += cfg["bnk_sneg_beta"] * s_neg + cfg["bnk_nf14_beta"] * nf14_ex
        else:  # p_bal
            m_f = (age <= cfg["bal_win_f"]) & non_hol
            m_s = (age <= cfg["bal_win_s"]) & non_hol
            if (m_s & post_mar).sum() >= 14:
                m_s = m_s & post_mar
            if m_f.sum() < 7:
                m_f = age <= 28
            if m_s.sum() < 7:
                m_s = age <= 56
            lf = _fit_c1_scalar(
                np.log(np.maximum(u_raw[m_f], 1.0)),
                np.exp2(-age[m_f] / cfg["bal_hl_f"]),
                c1_blend=lvc,
            )
            ls = _fit_c1_scalar(
                np.log(np.maximum(u_raw[m_s], 1.0)),
                np.exp2(-age[m_s] / cfg["bal_hl_s"]),
                c1_blend=lvc,
            )
            log_lv = cfg["bal_wf"] * lf + (1.0 - cfg["bal_wf"]) * ls
            log_lv += cfg["bal_sneg_beta"] * s_neg + cfg["bal_nf14_beta"] * nf14_ex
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
    else:  # tftocard (exact r8_d1 breakthrough core)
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


def r9_d1_tv_pspline_gam_clean_cn(
    train_df: pd.DataFrame,
    future_df: pd.DataFrame,
    cutoff_date,
    *,
    cat4_gate: bool = True,
) -> pd.DataFrame:
    """Round 9 Clean Standalone Direct-Metric TV-P-Spline GAM (`r9_d1_tv_pspline_gam_clean_cn`)."""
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
        p_bal = _r9_fit_channel(
            train, t_cal, f_cal, t_dates, cutoff,
            "purchase_bal_amt", "purchase_bal_amt",
            is_redeem=False, destress_mask=zero_mask, ch_kind="p_bal",
        )
        dir_raw = np.maximum(train["direct_purchase_amt"].to_numpy(float), 1.0)
        dir_cap = np.maximum(train["purchase_cap_200k"].to_numpy(float) - train["share_amt"].to_numpy(float), 1.0)
        tr_p = train.copy()
        tr_p["bank_cap"] = np.maximum(
            1.0,
            tr_p["purchase_bank_amt"].to_numpy(float) * np.clip(dir_cap / dir_raw, 0.2, 1.0),
        )
        p_bnk = _r9_fit_channel(
            tr_p, t_cal, f_cal, t_dates, cutoff,
            "bank_cap", "purchase_bank_amt",
            is_redeem=False, destress_mask=zero_mask, ch_kind="bank",
        )
        pred_p = p_bal + p_bnk + float(train["share_amt"].tail(7).median())

        # Redeem channels: consume + tftobal + tftocard (de-stressed historically)
        r_con = _r9_fit_channel(
            train_r, t_cal, f_cal, t_dates, cutoff,
            "consume_amt", "consume_amt",
            is_redeem=True, destress_mask=zero_mask, ch_kind="consume",
        )
        r_tbal = _r9_fit_channel(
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
        r_crd = _r9_fit_channel(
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
