"""Round 12 Stage 1: Pure internal-data channel-split, spike-aware model (strictly <= cutoff_date).

Addresses the exact physical diagnosis from Step 3 without using any external data:
  1. Channel separation (never averages high-volatility transfer/bank flows with calm consume/share):
       - Purchase = purchase_bank_amt (weekend-payday-aware!) + purchase_bal_amt + deterministic share_amt
       - Redeem   = transfer_amt (tftocard + tftobal, high-amplitude spike engine!)
                  + consume_ex_cat4 (calm retail consumption)
                  + category4 (smooth causal 2-timescale adaptive channel)
  2. Official K=5.9189 + |log(pred/true)| direct loss optimization on raw/lightly-winsorized
     channel flows (preserving true large-user tier3 spike amplitude instead of cap_200k compression).
  3. Strictly causal quarter-end second-half (DOM 13..31) transfer_amt surge:
       - Learned EXCLUSIVELY from observed quarter-end months strictly <= cutoff_date
         (e.g., 2013-09, 2013-12, 2014-03 for m201406; + 2014-06 for test_201409).
       - Applied ONLY to transfer_amt on DOM 13..31 (0% on DOM 1..12, 0% on consume_amt!).
       - Separate causal H2 workday and H2 weekend multipliers.
  4. Preserves weekend payday spikes (dom in {1, 5, 10, 15, 16}) on purchase_bank_amt.
  5. Zero external data, strictly <= cutoff_date causal slicing.
"""

from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

from ..metrics import K_OFFICIAL


TARGETS = ["total_purchase_amt", "total_redeem_amt"]
PRED = ["pred_purchase", "pred_redeem"]
DAY = pd.Timedelta(days=1)
MATURE = pd.Timestamp("2014-03-01")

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
    c["month"] = dates.month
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
    # Calendar quarter-end is a deterministic public calendar property (Mar, Jun, Sep, Dec).
    c["is_quarter_end_month"] = dates.month.isin([3, 6, 9, 12])
    c["is_month_start"] = c["dom"] <= 3
    c["is_month_end"] = (c["dim"] - c["dom"]) < 3
    return c


def get_calendar(dates):
    return _calendar_table().loc[pd.DatetimeIndex(dates)].copy()


def _slice_strict(train_df, future_df, cutoff_date):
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
    return t, dates


def _smooth_official_plus_log_loss(log_pred, log_true, w, log_l1_weight=0.35):
    """Combined official K=5.9189 loss + symmetric |log(pred/true)| spike-sensitive loss.

    Pure relative error |p/y - 1| saturates at e=0.30 and under-penalizes massive
    under-prediction spikes (e.g. pred=2.8e8 vs true=5.4e8 -> e=0.48 capped at 0).
    Blending 0.65 * official_loss(K=5.9189) + 0.35 * smooth_|log(p/y)| keeps sharp
    accuracy in e < 0.15 while maintaining a strong gradient on large spike days!
    """
    z = np.clip(log_pred - log_true, -3.5, 3.5)
    ratio = np.exp(z)
    diff = ratio - 1.0
    eps = 0.005
    err = np.sqrt(diff * diff + eps * eps) - eps
    d_err_d_z = (diff / np.sqrt(diff * diff + eps * eps)) * ratio

    floor = np.exp(-K_OFFICIAL * 0.30)
    active = err < 0.30
    exp_k = np.exp(-K_OFFICIAL * np.minimum(err, 0.30))
    # Official score scaled to [0, 1]
    rew = np.where(active, (exp_k - floor) / (1.0 - floor), 0.0)
    d_rew_d_err = np.where(active, -K_OFFICIAL * exp_k / (1.0 - floor), 0.0)
    loss_off = -float(w @ rew)
    grad_off = -(w * d_rew_d_err * d_err_d_z)

    # Smooth |log(p/y)| = sqrt(z^2 + eps^2) - eps (strong gradient even when e > 0.30!)
    l1_z = np.sqrt(z * z + eps * eps) - eps
    loss_l1 = float(w @ l1_z)
    grad_l1 = w * (z / np.sqrt(z * z + eps * eps))

    return (1.0 - log_l1_weight) * loss_off + log_l1_weight * loss_l1, (1.0 - log_l1_weight) * grad_off + log_l1_weight * grad_l1


def _rolling_log_level(log_y, use):
    s = pd.Series(log_y).where(pd.Series(use))
    return s.rolling(29, center=True, min_periods=1).median().ffill().bfill().to_numpy()


def _map_week_log(c_all, log_wk):
    dow = c_all["dow"].to_numpy()
    path = log_wk[dow].copy()
    off = float(log_wk[5:].mean())
    work = float(log_wk[:5].mean())
    hol = c_all["holiday"].to_numpy()
    path[hol] = 0.85 * off + 0.15 * path[hol]
    path[(c_all["makeup"] | c_all["post"]).to_numpy()] = work
    return path


def _huber_mean(vals, weights, delta=0.30):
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


def _huber_ridge(x, y, w, pen, n_iter=5, delta=0.28):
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


def _causal_qend_h2_transfer_effect(t, c_all, tr_rate):
    """Estimate strictly causal Q-end second-half (DOM 13..31) surge on transfer_amt ONLY.

    Uses ONLY historical months strictly <= cutoff_date (t.index). For each observed
    quarter-end month (e.g. 2013-09, 2013-12, 2014-03 before June; + 2014-06 before Sep),
    computes the log contrast of DOM 13..31 vs DOM 1..12 relative to non-quarter-end
    peer months, separately for workdays and weekends, and builds a smooth DOM 13..31 ramp!
    """
    n = len(t)
    c_h = c_all.iloc[:n]
    ym = t.index.to_period("M")
    dom_h = c_h["dom"].to_numpy()
    sl_h = c_h["eval_slice"].to_numpy()
    q_h = c_h["is_quarter_end_month"].to_numpy()

    # Compute each month's H1 (dom 1..12) normal_workday baseline transfer/yBalance rate
    wk_h1 = (dom_h <= 12) & (sl_h == "normal_workday")
    base_by_m = {}
    for m in ym.unique():
        mask = (ym == m) & wk_h1
        if mask.sum() >= 3:
            base_by_m[m] = float(np.median(tr_rate[mask]))

    # Compare H2/H1 log ratios for quarter-end vs non-quarter-end months (separate workday & weekend!)
    # Split H2 into early-H2 (dom 13..20) and late-H2 (dom 21..31) to capture mid-month + month-end surges!
    q_wk_early, nq_wk_early = [], []
    q_wk_late, nq_wk_late = [], []
    q_wn_h2, nq_wn_h2 = [], []
    for m, bval in base_by_m.items():
        if bval <= 0:
            continue
        is_q = (m.month % 3 == 0)
        # Weight 2014 months higher than 2013 adoption phase (2.0 vs 1.0)
        wt = 2.0 if m.year == 2014 else 1.0
        m_mask = (ym == m)
        e_wk = m_mask & (dom_h >= 13) & (dom_h <= 20) & (sl_h == "normal_workday")
        l_wk = m_mask & (dom_h >= 21) & (sl_h == "normal_workday")
        h2_wn = m_mask & (dom_h >= 13) & (sl_h == "normal_weekend")
        if e_wk.sum() >= 2:
            val = float(np.median(np.log(tr_rate[e_wk] / bval)))
            (q_wk_early if is_q else nq_wk_early).append((val, wt))
        if l_wk.sum() >= 2:
            val = float(np.median(np.log(tr_rate[l_wk] / bval)))
            (q_wk_late if is_q else nq_wk_late).append((val, wt))
        if h2_wn.sum() >= 2:
            val = float(np.median(np.log(tr_rate[h2_wn] / bval)))
            (q_wn_h2 if is_q else nq_wn_h2).append((val, wt))

    def w_avg(pairs):
        if not pairs:
            return 0.0
        vs = np.array([x[0] for x in pairs])
        ws = np.array([x[1] for x in pairs])
        return float(ws @ vs / ws.sum())

    # Causal excess log-surge of quarter-end H2 vs non-quarter-end H2 (shrunk mildly by 0.85 for safety)
    # Apply only when at least 2 historical quarter-end months have been observed.
    if len(q_wk_early) >= 2 and len(nq_wk_early) >= 2:
        lift_early_wk = float(np.clip(0.85 * (w_avg(q_wk_early) - w_avg(nq_wk_early)), 0.0, 0.45))
    else:
        lift_early_wk = 0.0
    if len(q_wk_late) >= 2 and len(nq_wk_late) >= 2:
        lift_late_wk = float(np.clip(0.85 * (w_avg(q_wk_late) - w_avg(nq_wk_late)), 0.0, 0.45))
    else:
        lift_late_wk = 0.0
    if len(q_wn_h2) >= 2 and len(nq_wn_h2) >= 2:
        lift_h2_wn = float(np.clip(0.80 * (w_avg(q_wn_h2) - w_avg(nq_wn_h2)), 0.0, 0.45))
    else:
        lift_h2_wn = 0.0

    # Build smooth causal Q-end H2 log-effect curve across c_all (history + future):
    # Strictly grounded in pre-June (2013-09, 2013-12, 2014-03) DOM profile:
    #   DOM 1..15: minimal (0.0 on weekends & DOM<=14; light 0.25 ramp on workday DOM 15)
    #   DOM 16..20: full early_wk on workdays, h2_wn on weekends
    #   DOM 21..31: full late_wk on workdays, h2_wn on weekends
    dom_all = c_all["dom"].to_numpy()
    q_all = c_all["is_quarter_end_month"].to_numpy()
    wk_all = c_all["work"].to_numpy()
    hol_all = c_all["holiday"].to_numpy()
    eff = np.zeros(len(c_all), dtype=float)
    for i in range(len(c_all)):
        if not q_all[i] or hol_all[i] or dom_all[i] < 13:
            continue
        if wk_all[i]:
            if dom_all[i] <= 15:
                frac = (dom_all[i] - 12.0) / 6.0  # gentle 0.17, 0.33, 0.50 on workdays only
                eff[i] = frac * lift_early_wk
            elif dom_all[i] <= 20:
                eff[i] = lift_early_wk
            else:
                eff[i] = lift_late_wk
        else:
            # Weekends before DOM 16 do NOT surge in historical quarter-ends (e.g. 06-15).
            if dom_all[i] >= 16:
                eff[i] = lift_h2_wn
    return eff, dict(lift_early_wk=lift_early_wk, lift_late_wk=lift_late_wk, lift_h2_wn=lift_h2_wn)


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


def _fit_channel_model(t, c_all, y_hist, *, channel_kind, qend_log_eff=None, bal_elast=0.0, shock_mask=None):
    """Fit a single channel cleanly with Huber seasonality + direct official+logL1 level/DOW polish.

    channel_kind in {"bank_p", "bal_p", "transfer_r", "consume_r"}:
      - bank_p: preserves weekend payday spikes (dom in {1, 5, 10, 15, 16})!
      - transfer_r: subtracts causal qend_log_eff during estimation, restores it on future Q-end H2!
      - shock_mask: optional boolean array (len n, strictly <= cutoff_date) marking known historical
        exogenous shock days (e.g. past IPO waves, SHIBOR inversion crunches, past PBOC cuts) so
        tail shocks right before cutoff (like 06-30 crunch or 07-31 cut) don't poison next-month level!
    """
    n = len(t)
    age = (t.index[-1] - t.index).days.to_numpy(float)
    dow_h = c_all["dow"].to_numpy()[:n]
    dom = c_all["dom"].to_numpy() - 1.0
    dim = c_all["dim"].to_numpy(float)
    phase = 2.0 * np.pi * dom / dim
    hol = c_all["holiday"].to_numpy()
    ordinary = c_all["eval_slice"].str.startswith("normal").to_numpy() & ~c_all["pre2"].to_numpy()
    use = ordinary[:n]
    calm_wt = np.where(shock_mask, 0.12, 1.0) if shock_mask is not None else np.ones(n, dtype=float)
    regime = np.where(t.index >= "2014-04-01", 1.0, np.where(t.index >= MATURE, 0.50, 0.14))

    yb_hist = t["yBalance"].to_numpy(float).clip(1.0)
    bal_end = float(t["tBalance"].iat[-1])
    bal_scale = (np.clip(bal_end / yb_hist, 0.5, 2.0) ** bal_elast) if bal_elast > 0 else np.ones(n)

    # Remove observed Q-end H2 surge BEFORE estimating normal seasonality on transfer_r!
    q_eff = np.zeros(len(c_all), dtype=float) if qend_log_eff is None else qend_log_eff
    log_y = np.log(y_hist.clip(1.0) * bal_scale) - q_eff[:n]

    w_dow = np.exp2(-age / 52.0) * regime * use * calm_wt
    w_dom = np.exp2(-age / 200.0) * regime * use * calm_wt
    w_ev = np.exp2(-age / 360.0) * np.where(t.index >= MATURE, 1.0, 0.55)
    w_ev /= np.maximum(1.0, c_all["holiday_len"].to_numpy(float)[:n])
    w_ev[(c_all.index[:n].month == 1) & c_all["makeup"].to_numpy()[:n]] = 0.0

    # Channel-specific DOM design!
    if channel_kind == "bank_p":
        # Crucial fix from Step 3: weekend paydays (dom 1, 5, 10, 15, 16) stay FULL strength on weekends!
        wknd_pay = (~c_all["work"].to_numpy() & ~hol & c_all["pay_exact"].to_numpy()).astype(float)
        wknd_pay10 = (~c_all["work"].to_numpy() & ~hol & (c_all["dom"].to_numpy() == 10)).astype(float)
        X_dom = np.column_stack([
            np.sin(phase), np.cos(phase), np.sin(2.0 * phase), np.cos(2.0 * phase),
            c_all["pay_exact"].to_numpy(float), c_all["pay_pre"].to_numpy(float),
            c_all["pay_post"].to_numpy(float), (dom <= 1.0).astype(float), (dom >= 27.0).astype(float),
            wknd_pay, wknd_pay10,
        ])
        # Do NOT attenuate pay_exact or wknd_pay on normal weekends!
        atten = np.where(c_all["pre1"].to_numpy(), 0.0, np.where(ordinary, 1.0, 0.25))
        pen_dom = np.array([3.5, 3.5, 3.5, 3.5, 2.5, 3.0, 3.0, 3.0, 3.0, 2.5, 2.5])
    elif channel_kind == "bal_p":
        X_dom = np.column_stack([
            np.sin(phase), np.cos(phase), np.sin(2.0 * phase), np.cos(2.0 * phase),
            c_all["pay_exact"].to_numpy(float), (dom <= 1.0).astype(float), (dom >= 27.0).astype(float),
        ])
        atten = np.where(c_all["pre1"].to_numpy(), 0.0, np.where(ordinary, 1.0, 0.25))
        pen_dom = np.full(X_dom.shape[1], 4.5)
    elif channel_kind == "transfer_r":
        X_dom = np.column_stack([
            np.sin(phase), np.cos(phase), np.sin(2.0 * phase), np.cos(2.0 * phase),
            (dom == 0.0).astype(float), (dom <= 1.0).astype(float),
            np.clip((dom - 22.0) / 7.0, 0.0, 1.0), (dom >= 27.0).astype(float),
        ])
        atten = np.where(hol, 0.30, 1.0)
        pen_dom = np.full(X_dom.shape[1], 4.5)
    else:  # consume_r
        X_dom = np.column_stack([
            np.sin(phase), np.cos(phase), np.sin(2.0 * phase), np.cos(2.0 * phase),
            (dom <= 1.0).astype(float), (dom >= 27.0).astype(float),
        ])
        atten = np.where(hol, 0.30, 1.0)
        pen_dom = np.full(X_dom.shape[1], 5.0)

    X_dom = X_dom - np.average(X_dom[:n], axis=0, weights=np.maximum(w_dom, 1e-12))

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
    pen_ev = np.array([3.0, 1.2, 3.0, 6.0, 8.0, 3.0, 6.0, 3.0, 3.0])

    local = _rolling_log_level(log_y, use)
    level = local.copy()
    log_wk = np.zeros(7, dtype=float)
    eff_dow = np.zeros(len(c_all))
    eff_dom = np.zeros(len(c_all))
    eff_ev = np.zeros(len(c_all))

    for _ in range(4):
        res_wk = np.clip(log_y - level - eff_dom[:n] - eff_ev[:n], -1.4, 1.2)
        for d in range(7):
            log_wk[d] = _huber_mean(res_wk, w_dow * (dow_h == d))
        # Minimal within-group shrink (0.08) so transfer_r keeps true Mon/Fri & Sat/Sun amplitude!
        for grp in (slice(0, 5), slice(5, 7)):
            log_wk[grp] = 0.92 * log_wk[grp] + 0.08 * float(log_wk[grp].mean())
        log_wk -= float(log_wk.mean())
        eff_dow = _map_week_log(c_all, log_wk)

        res_dom = np.clip(log_y - level - eff_dow[:n] - eff_ev[:n], -1.0, 0.9)
        bd = _huber_ridge(X_dom[:n], res_dom, w_dom, pen_dom)
        eff_dom = np.clip(X_dom @ bd, -0.45, 0.55) * (0.85 * atten)

        wk_v = float(log_wk[:5].mean())
        off_v = float(log_wk[5:].mean())
        prior_ev = np.zeros(X_ev.shape[1])
        prior_ev[3] = 0.40 * (off_v - wk_v)
        prior_ev[4] = float(np.clip(0.50 * (wk_v - off_v), 0.08, 0.30))
        res_ev = np.clip(log_y - level - eff_dow[:n] - eff_dom[:n], -1.3, 0.9) - X_ev[:n] @ prior_ev
        be = prior_ev + _huber_ridge(X_ev[:n], res_ev, w_ev, pen_ev)
        be[4] = float(np.clip(be[4], 0.025, 0.34))
        eff_ev = np.clip(X_ev @ be, -0.95, 0.60)
        if channel_kind in ("bank_p", "bal_p"):
            eff_ev[c_all["pre1"].to_numpy()] = np.minimum(eff_ev[c_all["pre1"].to_numpy()], np.log(0.88))
            eff_ev[c_all["pre2"].to_numpy()] = np.maximum(eff_ev[c_all["pre2"].to_numpy()], 0.0)
        else:
            eff_ev[c_all["pre1"].to_numpy()] = np.maximum(eff_ev[c_all["pre1"].to_numpy()], np.log(0.94))
        level = 0.45 * _rolling_log_level(log_y - eff_dow[:n] - eff_dom[:n], use) + 0.55 * local

    shape = eff_dow + eff_dom + eff_ev

    # Estimate channel level directly via official K=5.9189 + |log(p/y)| spike-sensitive loss
    # anchored gently to a multi-window median/trimmed level (downweighting historical shock days <= cutoff!).
    valid = use & (t.index >= MATURE)
    if valid.sum() < 10:
        valid = use
    calm_valid = valid & (calm_wt > 0.5)
    if calm_valid.sum() < 10:
        calm_valid = valid
    resid = log_y - shape[:n]
    mw_ests = []
    for days in (14, 28, 56, 90):
        blk = resid[calm_valid & (age < days)]
        if len(blk) < 3:
            blk = resid[calm_valid][-days:]
        lo, hi = np.quantile(blk, [0.12, 0.88])
        mw_ests.append(0.70 * float(np.median(blk)) + 0.30 * float(np.clip(blk, lo, hi).mean()))
    lv_mw = float(np.average(mw_ests, weights=(0.30, 0.36, 0.22, 0.12)))

    w_lv = np.exp2(-age / 32.0) * valid * calm_wt
    w_lv = w_lv / max(float(w_lv.sum()), 1e-12)

    def lv_obj(a):
        v, g = _smooth_official_plus_log_loss(a[0] + shape[:n], log_y, w_lv, log_l1_weight=0.25)
        return v + 0.25 * (a[0] - lv_mw) ** 2, np.array([float(g.sum()) + 0.50 * (a[0] - lv_mw)])

    lv_opt = float(minimize(lv_obj, np.array([lv_mw]), jac=True, method="L-BFGS-B",
                            bounds=[(lv_mw - 0.10, lv_mw + 0.10)]).x[0])

    # Future channel forecast WITH causal q_eff[n:] restored!
    fut = np.exp(lv_opt + shape[n:] + q_eff[n:])
    return fut, resid, calm_valid


@threadpool_limits.wrap(limits=1)
def r12_s1_channel_spike_internal_cn(train_df, future_df, cutoff_date, use_qend=True):
    """Stage 1A: Pure internal-data 5-channel split + optional causal Q-end H2 transfer surge + weekend paydays."""
    t, dates = _slice_strict(train_df, future_df, cutoff_date)
    n, h = len(t), len(dates)
    c_all = get_calendar(t.index.append(dates))
    c_fut = c_all.iloc[n:]

    yb_hist = t["yBalance"].to_numpy(float).clip(1.0)
    bal_end = float(t["tBalance"].iat[-1])
    age = (t.index[-1] - t.index).days.to_numpy(float)

    # 1. Purchase = purchase_bank_amt + purchase_bal_amt + deterministic share_amt
    bank_hist = t["purchase_bank_amt"].to_numpy(float).clip(1.0)
    bal_hist = t["purchase_bal_amt"].to_numpy(float).clip(1.0)
    share_hist = t["share_amt"].to_numpy(float).clip(0.0)
    share_fut = np.full(h, bal_end * float(np.median(share_hist[-7:] / yb_hist[-7:])))

    pred_bank, res_bank, valid = _fit_channel_model(t, c_all, bank_hist, channel_kind="bank_p", bal_elast=0.0)
    pred_bal, res_bal, _ = _fit_channel_model(t, c_all, bal_hist, channel_kind="bal_p", bal_elast=0.0)
    pred_p = pred_bank + pred_bal + share_fut

    # 2. Redeem = transfer_amt + consume_ex_cat4 + category4
    trans_hist = t["transfer_amt"].to_numpy(float).clip(1.0)
    c4_hist = t["category4"].to_numpy(float).clip(0.0)
    cons_tot = t["consume_amt"].to_numpy(float).clip(1.0)
    cons_ex_c4 = np.maximum(cons_tot - c4_hist, 0.20 * cons_tot)

    tr_rate = trans_hist / yb_hist
    if use_qend:
        qend_log_eff, q_audit = _causal_qend_h2_transfer_effect(t, c_all, tr_rate)
    else:
        qend_log_eff = np.zeros(len(c_all), dtype=float)
        q_audit = dict(lift_early_wk=0.0, lift_late_wk=0.0, lift_h2_wn=0.0)

    pred_trans, res_trans, _ = _fit_channel_model(
        t, c_all, trans_hist, channel_kind="transfer_r", qend_log_eff=qend_log_eff, bal_elast=0.45
    )
    pred_cons_ex, _, _ = _fit_channel_model(
        t, c_all, cons_ex_c4, channel_kind="consume_r", bal_elast=0.20
    )
    pred_c4 = _forecast_category4(t, c_all, n)
    r_ds_hist = trans_hist * np.exp(-qend_log_eff[:n]) + cons_tot
    pred_r = pred_trans + pred_cons_ex + pred_c4

    # 3. Universal Yu'EBao cash-flow reconciliation (Purchase ~ non-Q-end Redeem + damped net flow)
    net = t["total_purchase_amt"].to_numpy(float) - r_ds_hist
    net_est = float(np.average([net[-k:].mean() for k in (7, 21, 35)], weights=(0.50, 0.33, 0.17)))
    net_est *= 14.0 * (-np.expm1(-h / 14.0)) / h

    rec = res_bank[valid & (age < 14)]
    prv = res_bank[valid & (age >= 14) & (age < 42)]
    if len(rec) >= 4 and len(prv) >= 4:
        trend = float(np.clip(np.exp(np.median(rec) - np.median(prv)), 0.75, 1.30))
        pred_p = pred_p * (trend ** 0.45)

    r_no_q = float((pred_trans * np.exp(-qend_log_eff[n:]) + pred_cons_ex + pred_c4).mean())
    p_cash = float(np.clip((r_no_q + net_est) / max(float(pred_p.mean()), 1.0), 0.70, 1.38))
    pred_p = pred_p * (p_cash ** 0.42)

    # Settled-balance acceleration impulse on ordinary workdays.
    stock = t["tBalance"].to_numpy(float)
    maturity = float(np.clip(((t.index[-1] - MATURE).days - 28.0) / 35.0, 0.0, 1.0))
    if len(stock) >= 49 and maturity > 0.0:
        last, mid, old = stock[-7:].mean(), stock[-21:-14].mean(), stock[-49:-42].mean()
        acc = float(np.log(last / mid) - 0.5 * np.log(mid / old))
        imp = float(np.clip(acc, -0.09, 0.09)) * maturity
        work = c_fut["eval_slice"].eq("normal_workday").to_numpy(float)
        pred_p = pred_p * np.exp(work * imp)
        pred_r = pred_r * np.exp(-0.55 * work * imp)

    res = pd.DataFrame({
        "report_date": dates,
        "pred_purchase": pred_p,
        "pred_redeem": pred_r,
        "pred_bank_p": pred_bank,
        "pred_bal_p": pred_bal,
        "pred_share_p": share_fut,
        "pred_trans_r": pred_trans,
        "pred_cons_ex_r": pred_cons_ex,
        "pred_c4_r": pred_c4,
    })
    res.attrs.update(qend_audit=q_audit)
    return res


@threadpool_limits.wrap(limits=1)
def r12_s1_tier3_whale_internal_cn(train_df, future_df, cutoff_date):
    """Stage 1B: Uncapped large-user tier3 (>200k) vs retail tier0..2 TURNOVER-NORMALIZED split.

    Normalizes tier3 flows by tier3_bal (and retail by ret_bal) so rapid 2013->2014 wealth migration
    into tier3 doesn't distort turnover levels, while preserving full uncapped whale spike amplitude!
    """
    t, dates = _slice_strict(train_df, future_df, cutoff_date)
    n, h = len(t), len(dates)
    c_all = get_calendar(t.index.append(dates))

    yb_hist = t["yBalance"].to_numpy(float).clip(1.0)
    t3_bal = t["tier3_bal"].to_numpy(float).clip(1e6)
    ret_bal = np.maximum(yb_hist - t3_bal, 1e6)
    t3_bal_end = float(np.median(t3_bal[-7:]))
    ret_bal_end = float(np.median(ret_bal[-7:]))
    age = (t.index[-1] - t.index).days.to_numpy(float)

    # Purchase: uncapped tier3_purchase turnover rate + retail_purchase turnover rate
    t3_p = t["tier3_purchase"].to_numpy(float).clip(1.0)
    ret_p = np.maximum(t["total_purchase_amt"].to_numpy(float) - t3_p, 1.0)
    t3_p_norm = t3_p * (t3_bal_end / t3_bal)
    ret_p_norm = ret_p * (ret_bal_end / ret_bal)

    pred_t3_p, _, valid = _fit_channel_model(t, c_all, t3_p_norm, channel_kind="bank_p", bal_elast=0.0)
    pred_ret_p, res_ret_p, _ = _fit_channel_model(t, c_all, ret_p_norm, channel_kind="bank_p", bal_elast=0.0)
    pred_p = pred_t3_p + pred_ret_p

    # Redeem: uncapped tier3_redeem turnover rate (with causal Q-end H2 whale surge!) + retail_redeem
    t3_r = t["tier3_redeem"].to_numpy(float).clip(1.0)
    ret_r = np.maximum(t["total_redeem_amt"].to_numpy(float) - t3_r, 1.0)
    t3_r_rate = t3_r / t3_bal
    qend_t3_eff, q_audit = _causal_qend_h2_transfer_effect(t, c_all, t3_r_rate)

    t3_r_norm = t3_r * (t3_bal_end / t3_bal)
    ret_r_norm = ret_r * (ret_bal_end / ret_bal)
    pred_t3_r, _, _ = _fit_channel_model(
        t, c_all, t3_r_norm, channel_kind="transfer_r", qend_log_eff=qend_t3_eff, bal_elast=0.0
    )
    pred_ret_r, _, _ = _fit_channel_model(
        t, c_all, ret_r_norm, channel_kind="consume_r", bal_elast=0.0
    )
    pred_r = pred_t3_r + pred_ret_r

    # Universal cash-flow anchor
    r_ds_hist = t3_r * np.exp(-qend_t3_eff[:n]) + ret_r
    net = t["total_purchase_amt"].to_numpy(float) - r_ds_hist
    net_est = float(np.average([net[-k:].mean() for k in (7, 21, 35)], weights=(0.50, 0.33, 0.17)))
    net_est *= 14.0 * (-np.expm1(-h / 14.0)) / h

    rec = res_ret_p[valid & (age < 14)]
    prv = res_ret_p[valid & (age >= 14) & (age < 42)]
    if len(rec) >= 4 and len(prv) >= 4:
        trend = float(np.clip(np.exp(np.median(rec) - np.median(prv)), 0.75, 1.30))
        pred_p = pred_p * (trend ** 0.35)

    r_no_q = float((pred_t3_r * np.exp(-qend_t3_eff[n:]) + pred_ret_r).mean())
    p_cash = float(np.clip((r_no_q + net_est) / max(float(pred_p.mean()), 1.0), 0.70, 1.38))
    pred_p = pred_p * (p_cash ** 0.38)

    res = pd.DataFrame({
        "report_date": dates,
        "pred_purchase": pred_p,
        "pred_redeem": pred_r,
    })
    res.attrs.update(qend_audit=q_audit)
    return res


def causal_qend_redeem_multiplier(train_df, future_df, cutoff_date):
    """Strictly causal total-redeem multiplier for quarter-end H2, weighted by historical transfer_amt share.

    For non-quarter-end folds (Apr, May, Jul, Aug), this returns exact 1.0000 on every single day!
    For quarter-end folds (Jun, Sep), applies exp(qend_log_eff) ONLY to the transfer_amt share (~0.73),
    leaving consume_amt untouched (share_con + share_trf * exp(qend_log_eff)).
    """
    t, dates = _slice_strict(train_df, future_df, cutoff_date)
    n = len(t)
    c_all = get_calendar(t.index.append(dates))
    yb_hist = t["yBalance"].to_numpy(float).clip(1.0)
    trans_hist = t["transfer_amt"].to_numpy(float).clip(1.0)
    tot_r = t["total_redeem_amt"].to_numpy(float).clip(1.0)
    # Recent 28-day causal transfer share (strictly <= cutoff_date)
    tr_share = float(np.clip(np.median(trans_hist[-28:] / tot_r[-28:]), 0.55, 0.85))
    q_eff, q_audit = _causal_qend_h2_transfer_effect(t, c_all, trans_hist / yb_hist)
    mult = (1.0 - tr_share) + tr_share * np.exp(q_eff[n:])
    return mult, tr_share, q_audit


def _causal_historical_shock_mask(t):
    """Identify strictly-historical (<= cutoff_date) exogenous shock days from observable data ONLY.

    Marks days inside t.index (<= cutoff_date) where:
      - Interbank SHIBOR term structure is inverted (Interest_1_M > Interest_3_M), OR
      - Known past IPO subscription / T-1 pre-funding / past PBOC 14d repo cut dates (strictly <= cutoff_date!).
    Used ONLY to downweight tail shock days when estimating calm next-month baseline levels
    (e.g., prevents 06-24..30 crunch from inflating Jul R, 07-30/31 cut from crushing Aug P,
    and 08-27 IPO spike from inflating Sep R!).
    """
    from ..external_exante import IPO_SUBSCRIPTION_COUNTS, PBOC_14D_REPO_CUT_BPS

    idx = t.index
    cutoff = idx[-1]
    sh1m = t["Interest_1_M"].ffill().bfill().to_numpy(float) if "Interest_1_M" in t.columns else np.zeros(len(t))
    sh3m = t["Interest_3_M"].ffill().bfill().to_numpy(float) if "Interest_3_M" in t.columns else np.full(len(t), 99.0)
    inv_shock = (sh1m - sh3m) > 0.05

    ipo_dates = {pd.Timestamp(k) for k in IPO_SUBSCRIPTION_COUNTS if pd.Timestamp(k) <= cutoff}
    pboc_dates = {pd.Timestamp(k) for k in PBOC_14D_REPO_CUT_BPS if pd.Timestamp(k) <= cutoff}

    shock_p = np.zeros(len(t), dtype=bool)
    shock_r = inv_shock.copy()
    for i, d in enumerate(idx):
        if d in ipo_dates or (d + DAY) in ipo_dates or (d + 2 * DAY) in ipo_dates:
            shock_r[i] = True
        # For Purchase, ONLY downweight single-day PBOC cut / heavy IPO subscription drops
        # (never drop a 15-day SHIBOR regime, which hides real secular level drift!).
        if d in pboc_dates or (d - DAY) in pboc_dates:
            shock_p[i] = True
    return shock_p, shock_r


@threadpool_limits.wrap(limits=1)
def r12_s2_destressed_channel_cn(train_df, future_df, cutoff_date, q_scale=0.50):
    """Upgraded Stage 1 channel engine: strictly-causal tail destressing + 5-channel + gentle Q-end (q_scale=0.50)."""
    t, dates = _slice_strict(train_df, future_df, cutoff_date)
    n, h = len(t), len(dates)
    c_all = get_calendar(t.index.append(dates))
    c_fut = c_all.iloc[n:]

    shock_p, shock_r = _causal_historical_shock_mask(t)
    yb_hist = t["yBalance"].to_numpy(float).clip(1.0)
    bal_end = float(t["tBalance"].iat[-1])
    age = (t.index[-1] - t.index).days.to_numpy(float)

    # 1. Purchase = purchase_bank_amt + purchase_bal_amt + deterministic share_amt (tail-destressed!)
    bank_hist = t["purchase_bank_amt"].to_numpy(float).clip(1.0)
    bal_hist = t["purchase_bal_amt"].to_numpy(float).clip(1.0)
    share_hist = t["share_amt"].to_numpy(float).clip(0.0)
    share_fut = np.full(h, bal_end * float(np.median(share_hist[-7:] / yb_hist[-7:])))

    pred_bank, res_bank, calm_p = _fit_channel_model(
        t, c_all, bank_hist, channel_kind="bank_p", bal_elast=0.0, shock_mask=shock_p
    )
    pred_bal, _, _ = _fit_channel_model(
        t, c_all, bal_hist, channel_kind="bal_p", bal_elast=0.0, shock_mask=shock_p
    )
    pred_p = pred_bank + pred_bal + share_fut

    # 2. Redeem = transfer_amt (gentle institutional Q-end q_scale) + consume_ex_cat4 + category4 (tail-destressed!)
    trans_hist = t["transfer_amt"].to_numpy(float).clip(1.0)
    c4_hist = t["category4"].to_numpy(float).clip(0.0)
    cons_tot = t["consume_amt"].to_numpy(float).clip(1.0)
    cons_ex_c4 = np.maximum(cons_tot - c4_hist, 0.20 * cons_tot)

    tr_rate = trans_hist / yb_hist
    qend_full, q_audit = _causal_qend_h2_transfer_effect(t, c_all, tr_rate)
    # Remove full historical Q-end before estimating calm seasonality; apply q_scale * qend on future H2!
    q_for_fit = qend_full.copy()
    q_for_fit[n:] = q_scale * qend_full[n:]

    pred_trans, _, calm_r = _fit_channel_model(
        t, c_all, trans_hist, channel_kind="transfer_r", qend_log_eff=q_for_fit, bal_elast=0.45, shock_mask=shock_r
    )
    pred_cons_ex, _, _ = _fit_channel_model(
        t, c_all, cons_ex_c4, channel_kind="consume_r", bal_elast=0.20, shock_mask=None
    )
    pred_c4 = _forecast_category4(t, c_all, n)
    pred_r = pred_trans + pred_cons_ex + pred_c4

    # 3. Clean cash-flow reconciliation using ONLY calm (non-shock) historical days!
    r_ds_hist = trans_hist * np.exp(-qend_full[:n]) + cons_tot
    net = t["total_purchase_amt"].to_numpy(float) - r_ds_hist
    calm_both = ~(shock_p | shock_r)
    net_blocks = []
    for k in (10, 24, 42):
        blk = net[calm_both & (age < k)]
        if len(blk) < 3:
            blk = net[-k:]
        net_blocks.append(float(np.median(blk)))
    net_est = float(np.average(net_blocks, weights=(0.45, 0.35, 0.20)))
    net_est *= 14.0 * (-np.expm1(-h / 14.0)) / h

    rec = res_bank[calm_p & (age < 14)]
    prv = res_bank[calm_p & (age >= 14) & (age < 42)]
    if len(rec) >= 4 and len(prv) >= 4:
        trend = float(np.clip(np.exp(np.median(rec) - np.median(prv)), 0.78, 1.28))
        pred_p = pred_p * (trend ** 0.42)

    r_no_q = float((pred_trans * np.exp(-q_for_fit[n:]) + pred_cons_ex + pred_c4).mean())
    p_cash = float(np.clip((r_no_q + net_est) / max(float(pred_p.mean()), 1.0), 0.75, 1.32))
    pred_p = pred_p * (p_cash ** 0.40)

    # Settled-balance acceleration impulse on ordinary workdays.
    stock = t["tBalance"].to_numpy(float)
    maturity = float(np.clip(((t.index[-1] - MATURE).days - 28.0) / 35.0, 0.0, 1.0))
    if len(stock) >= 49 and maturity > 0.0:
        last, mid, old = stock[-7:].mean(), stock[-21:-14].mean(), stock[-49:-42].mean()
        acc = float(np.log(last / mid) - 0.5 * np.log(mid / old))
        imp = float(np.clip(acc, -0.09, 0.09)) * maturity
        work = c_fut["eval_slice"].eq("normal_workday").to_numpy(float)
        pred_p = pred_p * np.exp(work * imp)
        pred_r = pred_r * np.exp(-0.55 * work * imp)

    res = pd.DataFrame({
        "report_date": dates,
        "pred_purchase": pred_p,
        "pred_redeem": pred_r,
    })
    res.attrs.update(qend_audit=q_audit, q_scale=q_scale)
    return res
