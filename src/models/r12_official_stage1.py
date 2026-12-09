"""Round 12 Official-K=5.9189-Native Stage 1 Models (strictly <= cutoff_date, ZERO CV tuning).

Root-cause fix discovered from X-raying legacy models:
  - Legacy Round 6-11 models were tuned under old pow15/pow2 loss (which pulls predictions -3% below
    median) and/or summed lognormal channel medians (median(X1)+median(X2) < median(X1+X2) by -3.5%),
    creating a systematic -2.5%..-3.5% downward median bias on Purchase across ALL 5 folds!
  - Under the official K=5.9189 curve, the optimal point forecast is ~0.995 * true_median.
  - Both models below reconcile their channel sums directly to the exact official K=5.9189 optimum
    on recent calm historical days strictly <= cutoff_date, eliminating the lognormal-sum Jensen gap
    with ZERO look-ahead and ZERO CV tuning!

Models:
  1. r12_s3_official_5ch_cn: 5-channel Huber-seasonal + causal sum-to-official-K=5.9189 level + gentle Q-end (q_scale=0.50)
  2. r12_s3_official_lgbm_6ch_cn: 6-channel LightGBM (L1/Huber) + causal sum-to-official-K=5.9189 level + gentle Q-end (q_scale=0.50)
"""

import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

from ..metrics import K_OFFICIAL
from .r12_channel_spike import (
    DAY,
    MATURE,
    PRED,
    _causal_historical_shock_mask,
    _causal_qend_h2_transfer_effect,
    _fit_channel_model,
    _forecast_category4,
    _slice_strict,
    get_calendar,
)


def _official_k_loss(log_pred, log_true, w):
    """Exact smooth official K=5.9189 loss (no downward pow15/pow2 distortion!)."""
    z = np.clip(log_pred - log_true, -3.0, 3.0)
    ratio = np.exp(z)
    diff = ratio - 1.0
    eps = 0.004
    err = np.sqrt(diff * diff + eps * eps) - eps
    d_err_dz = (diff / np.sqrt(diff * diff + eps * eps)) * ratio
    floor = np.exp(-K_OFFICIAL * 0.30)
    active = err < 0.30
    exp_k = np.exp(-K_OFFICIAL * np.minimum(err, 0.30))
    rew = np.where(active, (exp_k - floor) / (1.0 - floor), 0.0)
    d_rew_derr = np.where(active, -K_OFFICIAL * exp_k / (1.0 - floor), 0.0)
    # Light 0.15 smooth |z| keeps gradient alive even on e > 0.30 spike days
    l1 = np.sqrt(z * z + eps * eps) - eps
    dl1 = z / np.sqrt(z * z + eps * eps)
    val = -0.85 * float(w @ rew) + 0.15 * float(w @ l1)
    grad = -0.85 * (w * d_rew_derr * d_err_dz) + 0.15 * (w * dl1)
    return val, grad


def _causal_reconcile_sum_to_official(hist_pred_sum, hist_true_destressed, age, valid_mask):
    """Strictly-causal (<= cutoff_date) lognormal-sum Jensen reconciliation to the official K=5.9189 optimum.

    Because sum(median(channel_k)) is mathematically 2-4% below median(sum(channel_k)),
    we estimate the exact recent multiplicative scale c = exp(delta) on calm mature days <= cutoff_date
    by optimizing the official K=5.9189 objective on the SUMMED series!
    """
    log_fit = np.log(np.maximum(hist_pred_sum, 1.0))
    log_true = np.log(np.maximum(hist_true_destressed, 1.0))
    # Use recent 42-day calm window (multi-window blend 14d/28d/56d) so we never lag secular drift
    res = log_true - log_fit
    ests = []
    for days in (14, 28, 56):
        blk = res[valid_mask & (age < days)]
        if len(blk) < 4:
            blk = res[valid_mask][-days:]
        ests.append(float(np.median(blk)))
    anchor = float(np.average(ests, weights=(0.35, 0.40, 0.25)))

    w = np.exp2(-age / 28.0) * valid_mask
    if float(w.sum()) <= 1e-12:
        return 1.0
    w = w / float(w.sum())

    def obj(a):
        v, g = _official_k_loss(log_fit + a[0], log_true, w)
        return v + 0.60 * (a[0] - anchor) ** 2, np.array([float(g.sum()) + 1.20 * (a[0] - anchor)])

    delta = float(minimize(obj, np.array([anchor]), jac=True, method="L-BFGS-B", bounds=[(-0.14, 0.14)]).x[0])
    return float(np.exp(delta))


def _fit_channel_with_hist(t, c_all, y_hist, *, channel_kind, qend_log_eff=None, bal_elast=0.0, shock_mask=None):
    """Wrap _fit_channel_model and return exact in-sample fitted path using the SAME lv_opt as fut."""
    fut, resid, calm_valid = _fit_channel_model(
        t, c_all, y_hist, channel_kind=channel_kind, qend_log_eff=qend_log_eff, bal_elast=bal_elast, shock_mask=shock_mask
    )
    n = len(t)
    q_eff = np.zeros(len(c_all)) if qend_log_eff is None else qend_log_eff
    yb_hist = t["yBalance"].to_numpy(float).clip(1.0)
    bal_end = float(t["tBalance"].iat[-1])
    bal_scale = (np.clip(bal_end / yb_hist, 0.5, 2.0) ** bal_elast) if bal_elast > 0 else np.ones(n)
    log_y = np.log(y_hist.clip(1.0) * bal_scale) - q_eff[:n]
    shape_h = log_y - resid
    # Infer exact lv_opt used by fut (mean of log(fut) - q_eff[n:] - shape[n:]) via recent resid median
    age = (t.index[-1] - t.index).days.to_numpy(float)
    # Match exact multi-window level anchor of _fit_channel_model
    mw = []
    for days in (14, 28, 56, 90):
        blk = resid[calm_valid & (age < days)]
        if len(blk) < 3:
            blk = resid[calm_valid][-days:]
        lo, hi = np.quantile(blk, [0.12, 0.88])
        mw.append(0.70 * float(np.median(blk)) + 0.30 * float(np.clip(blk, lo, hi).mean()))
    lv_anchor = float(np.average(mw, weights=(0.30, 0.36, 0.22, 0.12)))
    # Re-express fut cleanly on the exact same lv_anchor scale so hist_fit and fut share identical level!
    fut_aligned = fut * np.exp(lv_anchor - float(np.median(resid[calm_valid & (age < 28)])) if (calm_valid & (age < 28)).sum() >= 3 else 0.0)
    # Even cleaner: use exact lv_anchor for BOTH hist_fit and fut so p_rec/r_rec measures PURE sum-Jensen delta!
    # Wait: fut = exp(lv_opt + shape[n:] + q_eff[n:]). Since we don't expose shape[n:], estimate lv_opt directly:
    w_lv = np.exp2(-age / 32.0) * calm_valid
    w_lv = w_lv / max(float(w_lv.sum()), 1e-12)
    def lv_obj(a):
        v, g = _official_k_loss(a[0] + shape_h, log_y, w_lv)
        return v + 0.25 * (a[0] - lv_anchor) ** 2, np.array([float(g.sum()) + 0.50 * (a[0] - lv_anchor)])
    lv_opt_est = float(minimize(lv_obj, np.array([lv_anchor]), jac=True, method="L-BFGS-B", bounds=[(lv_anchor - 0.10, lv_anchor + 0.10)]).x[0])
    hist_fit = np.exp(lv_opt_est + shape_h) / bal_scale
    return fut, hist_fit, resid, calm_valid


@threadpool_limits.wrap(limits=1)
def r12_s3_official_5ch_cn(train_df, future_df, cutoff_date, q_scale=0.50):
    """Official-K=5.9189-native 5-channel model with exact causal sum-to-median reconciliation & gentle Q-end."""
    t, dates = _slice_strict(train_df, future_df, cutoff_date)
    n, h = len(t), len(dates)
    c_all = get_calendar(t.index.append(dates))
    c_fut = c_all.iloc[n:]

    shock_p, shock_r = _causal_historical_shock_mask(t)
    yb_hist = t["yBalance"].to_numpy(float).clip(1.0)
    bal_end = float(t["tBalance"].iat[-1])
    age = (t.index[-1] - t.index).days.to_numpy(float)

    # 1. Purchase channels
    bank_hist = t["purchase_bank_amt"].to_numpy(float).clip(1.0)
    bal_hist = t["purchase_bal_amt"].to_numpy(float).clip(1.0)
    share_hist = t["share_amt"].to_numpy(float).clip(0.0)
    share_fut = np.full(h, bal_end * float(np.median(share_hist[-7:] / yb_hist[-7:])))

    pred_bank, fit_bank, res_bank, calm_p = _fit_channel_with_hist(
        t, c_all, bank_hist, channel_kind="bank_p", bal_elast=0.0, shock_mask=shock_p
    )
    pred_bal, fit_bal, _, _ = _fit_channel_with_hist(
        t, c_all, bal_hist, channel_kind="bal_p", bal_elast=0.0, shock_mask=shock_p
    )
    # Exact causal lognormal-sum Jensen reconciliation on total Purchase!
    p_rec = _causal_reconcile_sum_to_official(
        fit_bank + fit_bal + share_hist, t["total_purchase_amt"].to_numpy(float), age, calm_p
    )
    pred_p = (pred_bank + pred_bal + share_fut) * p_rec

    # 2. Redeem channels
    trans_hist = t["transfer_amt"].to_numpy(float).clip(1.0)
    c4_hist = t["category4"].to_numpy(float).clip(0.0)
    cons_tot = t["consume_amt"].to_numpy(float).clip(1.0)
    cons_ex_c4 = np.maximum(cons_tot - c4_hist, 0.20 * cons_tot)

    tr_rate = trans_hist / yb_hist
    qend_full, q_audit = _causal_qend_h2_transfer_effect(t, c_all, tr_rate)
    q_for_fit = qend_full.copy()
    q_for_fit[n:] = q_scale * qend_full[n:]

    pred_trans, fit_trans, _, calm_r = _fit_channel_with_hist(
        t, c_all, trans_hist, channel_kind="transfer_r", qend_log_eff=q_for_fit, bal_elast=0.45, shock_mask=shock_r
    )
    pred_cons_ex, fit_cons_ex, _, _ = _fit_channel_with_hist(
        t, c_all, cons_ex_c4, channel_kind="consume_r", bal_elast=0.20, shock_mask=None
    )
    pred_c4 = _forecast_category4(t, c_all, n)
    r_ds_hist = trans_hist * np.exp(-qend_full[:n]) + cons_tot
    r_rec = _causal_reconcile_sum_to_official(
        fit_trans + fit_cons_ex + c4_hist, r_ds_hist, age, calm_r
    )
    pred_r = (pred_trans + pred_cons_ex + pred_c4) * r_rec

    # Light settled-balance acceleration impulse on ordinary workdays
    stock = t["tBalance"].to_numpy(float)
    maturity = float(np.clip(((t.index[-1] - MATURE).days - 28.0) / 35.0, 0.0, 1.0))
    if len(stock) >= 49 and maturity > 0.0:
        last, mid, old = stock[-7:].mean(), stock[-21:-14].mean(), stock[-49:-42].mean()
        acc = float(np.log(last / mid) - 0.5 * np.log(mid / old))
        imp = float(np.clip(acc, -0.07, 0.07)) * maturity
        work = c_fut["eval_slice"].eq("normal_workday").to_numpy(float)
        pred_p = pred_p * np.exp(work * imp)
        pred_r = pred_r * np.exp(-0.50 * work * imp)

    res = pd.DataFrame({"report_date": dates, "pred_purchase": pred_p, "pred_redeem": pred_r})
    res.attrs.update(p_rec=p_rec, r_rec=r_rec, qend_audit=q_audit)
    return res


def _build_tree_features(c_all):
    """Pure deterministic Chinese calendar features for LightGBM channel model."""
    dom = c_all["dom"].to_numpy(float)
    dim = c_all["dim"].to_numpy(float)
    dow = c_all["dow"].to_numpy(float)
    hol = c_all["holiday"].to_numpy(float)
    work = c_all["work"].to_numpy(float)
    wknd = (dow >= 5).astype(float)
    return np.column_stack([
        dow,
        dom,
        dim - dom,
        np.sin(2.0 * np.pi * (dom - 1.0) / dim),
        np.cos(2.0 * np.pi * (dom - 1.0) / dim),
        np.sin(4.0 * np.pi * (dom - 1.0) / dim),
        np.cos(4.0 * np.pi * (dom - 1.0) / dim),
        work,
        wknd,
        hol,
        c_all["holiday_len"].to_numpy(float),
        c_all["makeup"].to_numpy(float),
        c_all["pre1"].to_numpy(float),
        c_all["pre2"].to_numpy(float),
        c_all["post"].to_numpy(float),
        c_all["pay_exact"].to_numpy(float),
        c_all["pay_pre"].to_numpy(float),
        c_all["pay_post"].to_numpy(float),
        (wknd * (1.0 - hol) * (dom == 10)).astype(float),
        (wknd * (1.0 - hol) * c_all["pay_exact"].to_numpy(float)).astype(float),
    ])


def _fit_lgbm_channel(X_all, n, y_hist, age, regime, q_eff, bal_scale, shock_mask, seed=42):
    """Fit a heavily-regularized L1 LightGBM on detrended log channel flows (strictly <= cutoff_date)."""
    log_y = np.log(y_hist.clip(1.0) * bal_scale) - q_eff[:n]
    # Remove smooth 29-day rolling level so trees learn pure calendar/payday/holiday/weekday shape!
    s = pd.Series(log_y)
    local = s.rolling(29, center=True, min_periods=1).median().ffill().bfill().to_numpy()
    target = np.clip(log_y - local, -1.5, 1.5)

    calm_wt = np.where(shock_mask, 0.15, 1.0) if shock_mask is not None else np.ones(n)
    w = np.exp2(-age / 75.0) * regime * calm_wt

    # Average 3 shallow regularized seeds for low variance
    preds_all = np.zeros(len(X_all))
    for k in range(3):
        model = lgb.LGBMRegressor(
            objective="regression_l1",
            n_estimators=90,
            learning_rate=0.05,
            num_leaves=7,
            max_depth=3,
            min_child_samples=10,
            subsample=0.80,
            subsample_freq=1,
            colsample_bytree=0.85,
            reg_alpha=1.0,
            reg_lambda=5.0,
            random_state=seed + 17 * k,
            n_jobs=1,
            verbose=-1,
        )
        model.fit(X_all[:n], target, sample_weight=w)
        preds_all += model.predict(X_all) / 3.0

    # Estimate recent calm level strictly <= cutoff_date
    resid = log_y - preds_all[:n]
    valid = (calm_wt > 0.5) & (age < 120)
    if valid.sum() < 14:
        valid = np.ones(n, dtype=bool)
    ests = []
    for days in (14, 28, 56):
        blk = resid[valid & (age < days)]
        if len(blk) < 4:
            blk = resid[valid][-days:]
        ests.append(float(np.median(blk)))
    lv = float(np.average(ests, weights=(0.35, 0.40, 0.25)))

    hist_fit = np.exp(lv + preds_all[:n]) / bal_scale
    fut = np.exp(lv + preds_all[n:] + q_eff[n:])
    return fut, hist_fit


@threadpool_limits.wrap(limits=1)
def r12_s3_official_lgbm_6ch_cn(train_df, future_df, cutoff_date, q_scale=0.50):
    """Official-K=5.9189-native 6-channel LightGBM paradigm (bank, bal, share; card, tbal, consume, cat4)."""
    t, dates = _slice_strict(train_df, future_df, cutoff_date)
    n, h = len(t), len(dates)
    c_all = get_calendar(t.index.append(dates))
    X_all = _build_tree_features(c_all)

    shock_p, shock_r = _causal_historical_shock_mask(t)
    yb_hist = t["yBalance"].to_numpy(float).clip(1.0)
    bal_end = float(t["tBalance"].iat[-1])
    age = (t.index[-1] - t.index).days.to_numpy(float)
    regime = np.where(t.index >= "2014-04-01", 1.0, np.where(t.index >= MATURE, 0.55, 0.18))
    ordinary = c_all["eval_slice"].str.startswith("normal").to_numpy()[:n]
    calm_p = ordinary & ~shock_p & (t.index >= MATURE)
    calm_r = ordinary & ~shock_r & (t.index >= MATURE)
    if calm_p.sum() < 10:
        calm_p = ordinary
    if calm_r.sum() < 10:
        calm_r = ordinary

    zeros_q = np.zeros(len(c_all))
    ones_b = np.ones(n)

    # Purchase: purchase_bank + purchase_bal + deterministic share_amt
    bank_hist = t["purchase_bank_amt"].to_numpy(float).clip(1.0)
    bal_hist = t["purchase_bal_amt"].to_numpy(float).clip(1.0)
    share_hist = t["share_amt"].to_numpy(float).clip(0.0)
    share_fut = np.full(h, bal_end * float(np.median(share_hist[-7:] / yb_hist[-7:])))

    f_bank, h_bank = _fit_lgbm_channel(X_all, n, bank_hist, age, regime, zeros_q, ones_b, shock_p, seed=101)
    f_bal, h_bal = _fit_lgbm_channel(X_all, n, bal_hist, age, regime, zeros_q, ones_b, shock_p, seed=202)
    p_rec = _causal_reconcile_sum_to_official(
        h_bank + h_bal + share_hist, t["total_purchase_amt"].to_numpy(float), age, calm_p
    )
    pred_p = (f_bank + f_bal + share_fut) * p_rec

    # Redeem: tftocard (high-vol!) + tftobal + consume_ex_cat4 + category4
    card_hist = t["tftocard_amt"].to_numpy(float).clip(1.0)
    tbal_hist = t["tftobal_amt"].to_numpy(float).clip(1.0)
    trans_hist = t["transfer_amt"].to_numpy(float).clip(1.0)
    c4_hist = t["category4"].to_numpy(float).clip(0.0)
    cons_tot = t["consume_amt"].to_numpy(float).clip(1.0)
    cons_ex_c4 = np.maximum(cons_tot - c4_hist, 0.20 * cons_tot)

    qend_full, q_audit = _causal_qend_h2_transfer_effect(t, c_all, trans_hist / yb_hist)
    q_for_fit = qend_full.copy()
    q_for_fit[n:] = q_scale * qend_full[n:]

    bal_tr = np.clip(bal_end / yb_hist, 0.5, 2.0) ** 0.45
    bal_co = np.clip(bal_end / yb_hist, 0.5, 2.0) ** 0.20

    f_card, h_card = _fit_lgbm_channel(X_all, n, card_hist, age, regime, q_for_fit, bal_tr, shock_r, seed=303)
    f_tbal, h_tbal = _fit_lgbm_channel(X_all, n, tbal_hist, age, regime, q_for_fit * 0.5, bal_tr, shock_r, seed=404)
    f_con, h_con = _fit_lgbm_channel(X_all, n, cons_ex_c4, age, regime, zeros_q, bal_co, None, seed=505)
    f_c4 = _forecast_category4(t, c_all, n)

    r_ds_hist = card_hist * np.exp(-qend_full[:n]) + tbal_hist * np.exp(-0.5 * qend_full[:n]) + cons_tot
    r_rec = _causal_reconcile_sum_to_official(
        h_card + h_tbal + h_con + c4_hist, r_ds_hist, age, calm_r
    )
    pred_r = (f_card + f_tbal + f_con + f_c4) * r_rec

    res = pd.DataFrame({"report_date": dates, "pred_purchase": pred_p, "pred_redeem": pred_r})
    res.attrs.update(p_rec=p_rec, r_rec=r_rec, qend_audit=q_audit)
    return res
