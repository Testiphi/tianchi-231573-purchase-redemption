"""Fixed-origin Round 7 W29A decoupled periodic forecasts (EB v2 and PF+Macro v2).

All monetary inputs and forecasts are in fen. Strictly zero future leakage:
history is truncated to ``<= cutoff_date`` and ``future_df.is_quarter_end_month``
is always ignored/forced to ``False``.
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
HALVES = (45., 55., 65.)
QUANTILES = (.46, .50, .54)
WINDOWS = (14, 28, 56, 90)
MASSES = (.30, .36, .22, .12)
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
    """Per-day 10k-yuan capped sums of category4 and consume_amt (strictly per-date rows)."""
    dirname = "Purchase Redemption Data"
    archive = ROOT / (dirname + ".zip")
    if archive.is_file():
        with ZipFile(archive) as zf:
            entry, = [p for p in zf.namelist() if p.rsplit("/", 1)[-1] == "user_balance_table.csv"]
            with zf.open(entry) as src:
                rows = pd.read_csv(src, usecols=["report_date", *WITNESSES], engine="pyarrow")
    else:
        rows = pd.read_csv(ROOT / dirname / "user_balance_table.csv",
                           usecols=["report_date", *WITNESSES], engine="pyarrow")
    rows = rows.loc[rows["report_date"].between(20130701, 20140831)]
    capped = rows[WITNESSES].clip(upper=1_000_000).groupby(rows["report_date"]).sum()
    capped.index = pd.to_datetime(capped.index.astype(str), format="%Y%m%d")
    return capped.set_axis(CAP_WITNESSES, axis=1).sort_index()


def with_witnesses(t):
    """Attach strictly historical per-day capped witnesses for dates in t.index only."""
    if set(CAP_WITNESSES).issubset(t.columns) and t[CAP_WITNESSES].notna().all().all():
        return t
    capped = _capped_witness_table().loc[t.index]
    return t.drop(columns=[c for c in CAP_WITNESSES if c in t.columns]).join(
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
        base.std(axis=0) / np.sqrt(7),
        0.028 * np.abs(mu),
        np.ones(4),
    ])
    z7 = (values[-7:].mean(axis=0) - mu) / (se * np.sqrt(1. + 1. / 12.))
    z14 = (values[-14:].mean(axis=0) - mu) / (se * np.sqrt(0.65 + 1. / 12.))
    return bool((z7 >= 3.).all() and (z14[:2] >= 3.).all())


def smooth_reward(relative):
    err = np.abs(relative)
    linear = np.maximum(1. - err / 0.30, 0.)
    floor = np.exp(-1.8)
    return 0.45 * linear ** 1.5 + 0.30 * linear ** 2 + 0.25 * np.maximum(np.exp(-6. * err) - floor, 0.) / (1. - floor)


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


def destress(t, c, capped):
    """De-stress observed quarter-end workdays using historical non-quarter peers."""
    y = capped.copy()
    turn = np.log(y[:, 1] / t.yBalance.to_numpy(float).clip(1.))
    quarter = c.is_quarter_end_month.to_numpy()
    eligible = c.eval_slice.eq("normal_workday").to_numpy()
    pre = eligible & (t.index < MATURE)
    odds = pd.Series(np.log(capped[:, 1] / capped[:, 0]), index=t.index)
    months = odds[pre].groupby(t.index[pre].to_period("M")).median()
    contrasts = [
        months[m] - 0.5 * (months[m - 1] + months[m + 1])
        for m in months.index
        if m.month % 3 == 0 and m - 1 in months and m + 1 in months
    ]
    prior = np.clip(np.median(contrasts), 0., 0.35) if contrasts else 0.
    mature_quarter = quarter & (t.index >= MATURE)
    peers = eligible & ~quarter & (t.index >= MATURE)
    dow = c.dow.to_numpy()
    for month in np.unique(t.index.month[mature_quarter]):
        block = mature_quarter & (t.index.month == month)
        mid_date = t.index[block][len(t.index[block]) // 2]
        near = peers & (np.abs((t.index - mid_date).days) <= 60)
        ref = np.array([
            np.median(turn[near & (dow == d)]) if (near & (dow == d)).any() else 0.
            for d in range(7)
        ])
        for half_mask in (c.dom.le(15).to_numpy(), c.dom.gt(15).to_numpy()):
            use = block & eligible & half_mask & (ref[dow] != 0)
            pressure = prior
            if near.sum() >= 10 and use.any():
                observed = np.clip(np.median(turn[use] - ref[dow[use]]), 0., 0.75)
                pressure = (observed * use.sum() + 4. * prior) / (use.sum() + 4.)
            y[block & c.work.to_numpy() & half_mask, 1] *= np.exp(-pressure)
    return y


def week_path(c, factors, arithmetic):
    path = factors[c.dow].copy()
    average = np.mean if arithmetic else lambda v, axis: np.exp(np.log(v).mean(axis=axis))
    off = average(factors[5:], axis=0)
    path[c.holiday] = off ** 0.85 * path[c.holiday] ** 0.15
    path[c.makeup | c.post] = average(factors[:5], axis=0)
    return path


def seasonality(t, c, cap, half, arithmetic):
    """Decoupled DOW + DOM + orthogonal holiday/makeup/post estimation.

    W29A scientific upgrades:
    - Huber-clipped DOW ratios + mature quarter-end bank-run downweighting for Redeem DOW.
    - Target-asymmetric P-R sharing & reduced Mon Purchase / Sat-Sun Redeem over-shrinkage.
    - Smooth DOM 18-22 trough basis, mid-June downweighting, and bounded Redeem DOM upper cap.
    - Orthogonal pure-makeup, reopening-makeup (makeup & post), and pure-post event columns.
    """
    n = len(t)
    age = (t.index[-1] - t.index).days.to_numpy()
    ordinary = c.eval_slice.str.startswith("normal").to_numpy() & ~c.pre2.to_numpy()
    use = ordinary[:n]
    regime = np.where(t.index >= "2014-04-01", 1., np.where(t.index >= MATURE, 0.50, 0.12))
    wd = np.exp2(-age / half) * regime * use
    wm = np.exp2(-age / 120.) * regime * use
    we = np.exp2(-age / 360.)

    dom, dow = c.dom.to_numpy() - 1, c.dow.to_numpy()
    phase = 2. * np.pi * dom / c.index.days_in_month.to_numpy()
    trough = np.exp(-0.5 * ((dom - 19.0) / 2.2) ** 2)
    redeem_x = np.column_stack([
        dom == 0, dom <= 1, np.clip((dom - 22.) / 7., 0., 1.), dom >= 27, trough,
        np.sin(phase), np.cos(phase), np.sin(2. * phase), np.cos(2. * phase),
    ])
    purchase_x = np.column_stack([c.exact, c.shift_pre, c.shift_post, dom <= 1, dom >= 27])

    weekend = dow >= 5
    mk_only = c.makeup & ~c.post
    mk_post = c.makeup & c.post
    post_only = c.post & ~c.makeup
    event_x = np.column_stack([
        c.holiday & c.holiday_len.lt(7), c.holiday_len.ge(7), c.holiday & ~weekend,
        mk_only, mk_post, post_only, c.pre1, c.long1, c.pre2, c.long2,
    ]).astype(float)

    we[(c.index[:n].month == 1) & c.makeup.to_numpy()[:n]] = 0.
    we *= np.where(t.index >= MATURE, 1., 0.55)
    we /= np.maximum(1., c.holiday_len.to_numpy()[:n])

    role = np.where(ordinary, 1., 0.25)
    role[c.pre1] = 0.
    month = np.ones((len(c), 2))
    event = np.ones_like(month)
    week = np.ones_like(month)
    local = rolling_level(cap, use)
    level = local.copy()
    pf = arithmetic

    q_shock = (t.index >= MATURE) & c.is_quarter_end_month.to_numpy()[:n] & (c.dom.to_numpy()[:n] >= 13)
    q_mid = q_shock & (c.dom.to_numpy()[:n] <= 24)
    wd_r = wd.copy()
    wd_r[q_shock] *= 0.40

    for _ in range(4):
        exposure = level * month[:n] * event[:n]
        ratio = np.clip(cap / exposure, 0.30, 2.60)
        factors = np.empty((7, 2))
        for d in range(7):
            mask_d = (dow[:n] == d) & use
            for side, w_base in enumerate((wd, wd_r)):
                w = w_base * (dow[:n] == d)
                if pf:
                    r_col = ratio[:, side].copy()
                    if mask_d.sum() >= 5:
                        med = np.median(r_col[mask_d])
                        r_col = np.clip(r_col, med * np.exp(-0.28), med * np.exp(0.28))
                    f = (w @ (r_col * exposure[:, side])) / max(w @ exposure[:, side], 1.)
                else:
                    lr = np.log(ratio[:, side])
                    if mask_d.sum() >= 5:
                        med = np.median(lr[mask_d])
                        lr = np.clip(lr, med - 0.28, med + 0.28)
                    f = np.exp(w @ lr / max(w.sum(), 1.e-9))
                factors[d, side] = f

        shared = np.sqrt(factors.prod(axis=1))[:, None]
        sh = np.array([[0.40, 0.20]])
        factors = (1. - sh) * factors + sh * shared if pf else factors ** (1. - sh) * shared ** sh
        for side in range(2):
            wk_peers = np.mean(factors[0:5, side])
            if side == 0:
                # Preserve Monday Purchase bank-deposit backlog instead of dragging toward Friday.
                factors[0, 0] = 0.95 * factors[0, 0] + 0.05 * wk_peers
                factors[1:5, 0] = 0.78 * factors[1:5, 0] + 0.22 * wk_peers
            else:
                factors[0:5, 1] = 0.78 * factors[0:5, 1] + 0.22 * wk_peers
            we_peers = np.mean(factors[5:7, side])
            we_sh = 0.22 if side == 0 else 0.08
            factors[5:7, side] = (1. - we_sh) * factors[5:7, side] + we_sh * we_peers
        factors /= np.exp(np.log(factors).mean(axis=0))

        week = week_path(c, factors, pf)
        exposure = level * week[:n]
        r = np.clip(cap / exposure, 0.40, 1.90)
        for side, x in enumerate((purchase_x, redeem_x)):
            wm_s = wm.copy()
            if side == 1:
                wm_s[q_mid] *= 0.15
            weight = wm_s * exposure[:, side] / np.average(exposure[:, side], weights=wm_s) if pf else wm_s
            xc = x - np.average(x[:n], axis=0, weights=weight)
            coef = ridge(xc[:n], np.log(r[:, side]), weight, 4. if side else 3.)
            smooth = xc @ coef
            if side == 0:
                base = np.exp(smooth[:n])
                resid = np.log(np.clip(r[:, 0] / base, 0.55, 1.65))
                mass = np.bincount(dom[:n], weights=weight, minlength=31)
                total = np.bincount(dom[:n], weights=weight * resid, minlength=31)
                kernel = [0.23, 0.54, 0.23]
                prior = np.convolve(total, kernel, "same") / (np.convolve(mass, kernel, "same") + 1.)
                exact = (total + 2. * prior) / (mass + 2.)
                effect = np.exp(smooth) * np.exp(exact[dom])
            else:
                effect = np.exp(smooth)
            atten = role if side == 0 else np.where(c.holiday, 0.30, 1.)
            hi_bound = 1.11 if side == 1 else 1.50
            month[:, side] = np.clip(effect, 0.65, hi_bound) ** (0.78 * atten)

        er = np.clip(cap / (level * week[:n] * month[:n]), 0.30, 2.25)
        work = factors[:5].mean(axis=0)
        off = factors[5:].mean(axis=0)
        prior = np.ones((event_x.shape[1], 2))
        prior[3] = (off / work) ** 0.40        # pure makeup (e.g. 09-29, 10-12, 02-08, 09-28)
        prior[4] = np.array([1.00, 1.15])      # reopening makeup (makeup & post: 09-22, 05-04)
        prior[5] = np.array([1.07, 1.03])      # pure post-holiday return (04-08, 06-03, 09-09)
        penalty = (3., 1., 3., 6., 5., 9., 3., 6., 3., 3.)
        hist = event_x[:len(er)]
        center = np.log(prior)
        coef = center + ridge(hist, np.log(er) - hist @ center, we, penalty)
        coef[5] = np.clip(coef[5], -0.02, 0.14)
        event = np.clip(np.exp(event_x @ coef), 0.40, 1.75)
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
            path[flag] = (take.sum() * typical(take) + 4. * pooled) / (take.sum() + 4.)
    for day in range(7):
        flag = c.dow.eq(day).to_numpy() & use
        take = valid & flag[:n]
        if take.any():
            path[flag] += take.sum() / (take.sum() + 5.) * (typical(take) - path[flag])
    return path


def multiwindow_levels(values, age, valid, quantiles, center_w, arithmetic):
    estimates = []
    for days in WINDOWS:
        block = values[valid & (age < days)]
        if not len(block):
            block = values[valid][-days:]
        quant = np.quantile(block, quantiles, axis=0)
        center = np.clip(block, *np.quantile(block, [0.12, 0.88], axis=0)).mean(axis=0)
        estimates.append((1. - center_w) * quant + center_w * center)
    blend = np.average(estimates, weights=MASSES, axis=0)
    return blend if arithmetic else np.exp(blend)


def channel_redeem(t, c, y, cap, monthly_event, ordinary, age, valid, h, r_q_shift, pf):
    """Two-channel Redeem decomposition: bank-card (tftocard) vs retail+wallet (consume+tftobal).

    DOW is estimated strictly on un-destressed capped channel amounts (preserving weekend ratios);
    quarter-end destressing applies only to bank-card level.
    """
    n = len(t)
    cap_r = cap[:, 1].clip(1.)
    retail = (t.consume_amt + t.tftobal_amt).to_numpy(float).clip(1.)
    card_raw = t.tftocard_amt.to_numpy(float).clip(1.)
    card_cap = np.maximum(cap_r - retail, 0.25 * card_raw)
    dr = y[:, 1] / cap_r
    card_lv_src = card_raw * dr

    dow = c.dow.to_numpy()
    use = ordinary[:n]
    regime = np.where(t.index >= "2014-04-01", 1., np.where(t.index >= MATURE, 0.50, 0.12))
    q_shock = (t.index >= MATURE) & c.is_quarter_end_month.to_numpy()[:n] & (c.dom.to_numpy()[:n] >= 13)
    wd_c = np.exp2(-age / 55.) * regime * use * np.where(q_shock, 0.35, 1.0)
    wd_r = np.exp2(-age / 55.) * regime * use
    bal_scale = np.clip(t.tBalance.iat[-1] / t.yBalance.to_numpy(float).clip(1.), 0.5, 2.0)

    total_fc = np.zeros((len(QUANTILES), h))
    qs_r = tuple(q + r_q_shift for q in QUANTILES)
    cw = 0.14 if pf else 0.18

    for is_card, ch_dow_src, ch_lv, w_d, b_el in (
        (True, card_cap, card_lv_src, wd_c, 0.40),
        (False, retail, retail, wd_r, 0.25),
    ):
        loc0 = rolling_level(ch_dow_src[:, None], use)[:, 0]
        loc = loc0.copy()
        f = np.ones(7)
        for _ in range(3):
            exp_ch = loc * monthly_event[:n, 1]
            rat = np.clip(ch_dow_src / exp_ch, 0.30, 2.60)
            for d in range(7):
                m = (dow[:n] == d) & use
                w = w_d * (dow[:n] == d)
                if pf:
                    v = rat.copy()
                    if m.sum() >= 5:
                        med = np.median(v[m])
                        v = np.clip(v, med * np.exp(-0.28), med * np.exp(0.28))
                    f[d] = (w @ (v * exp_ch)) / max(w @ exp_ch, 1.)
                else:
                    v = np.log(rat)
                    if m.sum() >= 5:
                        med = np.median(v[m])
                        v = np.clip(v, med - 0.28, med + 0.28)
                    f[d] = np.exp(w @ v / max(w.sum(), 1.e-9))
            wk_p = np.mean(f[:5])
            f[:5] = 0.80 * f[:5] + 0.20 * wk_p
            we_p = np.mean(f[5:])
            we_sh = 0.15 if is_card else 0.22
            f[5:] = (1. - we_sh) * f[5:] + we_sh * we_p
            f /= np.exp(np.log(f).mean())
            wk_tmp = week_path(c, f[:, None], pf)[:, 0]
            loc = 0.55 * rolling_level((ch_dow_src / (wk_tmp[:n] * monthly_event[:n, 1]))[:, None], use)[:, 0] + 0.45 * loc0

        wk = week_path(c, f[:, None], pf)[:, 0]
        adj_ch = ch_lv / (wk[:n] * monthly_event[:n, 1]) * (bal_scale ** b_el)
        lv = multiwindow_levels(adj_ch if pf else np.log(adj_ch), age, valid, qs_r, cw, pf)
        total_fc += lv[:, None] * (wk[n:] * monthly_event[n:, 1])[None, :]
    return total_fc


def macro_path(t, h):
    """Stationary causal liquidity/spread and activity adjustment for PF+Macro v2."""
    spread = (t.mfd_7daily_yield - t.Interest_1_M).dropna().tail(63)
    spread_z = np.clip((spread.tail(7).mean() - spread.median()) / 1.5, -0.5, 0.5) if len(spread) >= 14 else 0.
    slope = (t.Interest_1_W - t.Interest_3_M).dropna().tail(63)
    slope_z = np.clip((slope.tail(7).mean() - slope.median()) / 1.5, -0.5, 0.5) if len(slope) >= 14 else 0.
    au = t.active_users.dropna().to_numpy(float)
    au_m = np.clip(np.log(au[-7:].mean() / max(au[-28:].mean(), 1.)), -0.08, 0.08) if len(au) >= 28 else 0.
    yb = t.yBalance.dropna().to_numpy(float)
    yb_m = np.clip(np.log(yb[-7:].mean() / max(yb[-28:].mean(), 1.)), -0.08, 0.08) if len(yb) >= 28 else 0.
    r_tot = t.total_redeem_amt.to_numpy(float).clip(1.)
    cons_sh = t.consume_amt.to_numpy(float) / r_tot
    cons_d = np.clip(cons_sh[-7:].mean() - cons_sh[-35:].mean(), -0.05, 0.05) if len(cons_sh) >= 35 else 0.

    delta = np.array([
        0.010 * spread_z - 0.008 * slope_z + 0.06 * au_m + 0.02 * yb_m,
        -0.010 * spread_z + 0.012 * slope_z + 0.03 * yb_m - 0.06 * cons_d,
    ])
    decay = np.exp2(-np.arange(1, h + 1)[:, None] / 18.)
    return 1. + decay * np.clip(delta, -0.015, 0.015)


def short_horizon_ar1(t, adj, valid, ordinary, h, scale=0.35):
    """Causal ridge-shrunk AR(1) short-horizon persistence over h=1..7."""
    n = len(t)
    out = np.zeros((h, 2))
    if not (ordinary[n - 1] and t.index[-1].month != 6):
        return out
    log_adj = np.log(adj)
    ok = valid & (t.index.month != 6)
    base_loc = (
        pd.DataFrame(log_adj, index=t.index)
        .where(pd.Series(ok, index=t.index), axis=0)
        .rolling(28, min_periods=7)
        .median()
        .shift(1)
        .ffill()
        .bfill()
        .to_numpy()
    )
    res = np.clip(log_adj - base_loc, -0.35, 0.35)
    pair = ok[:-1] & ok[1:]
    if pair.sum() < 15:
        return out
    rx, ry = res[:-1][pair], res[1:][pair]
    phi = np.clip((rx * ry).sum(axis=0) / ((rx * rx).sum(axis=0) + 0.35), 0., 0.45)
    term = np.clip(res[-1], -0.25, 0.25)
    hs = np.arange(1, h + 1)[:, None]
    return (phi[None, :] ** hs) * term[None, :] * (hs <= 7) * scale


def candidates(t, future, kind, half, state=None, var_fn=None):
    pf = kind == "pf"
    n, h = len(t), len(future)
    c = pd.concat([calendar(t.index), calendar(future, future=True)])
    cap = t[CAPS].to_numpy(float)
    y = destress(t, c.iloc[:n], cap)
    week, monthly_event, factors, ordinary = seasonality(t, c, cap, half, pf)

    filtered = None
    if state is not None:
        week, filtered = state(t, c, cap, monthly_event, factors, ordinary)
        filtered[1] *= np.median(y[-14:, 1] / cap[-14:, 1])

    shape = week * monthly_event
    restore = whale(t, c, ordinary)
    age = (t.index[-1] - t.index).days.to_numpy()
    valid = ordinary[:n] & (t.index >= MATURE)
    if not valid.any():
        valid = ordinary[:n]
    raw = t[TARGETS].to_numpy(float)
    innovation = np.clip(raw / cap / restore[:n], 0.70, 1.35)
    adj = y / shape[:n] * innovation
    adj[:, 1] *= np.clip(t.tBalance.iat[-1] / t.yBalance.to_numpy(float).clip(1.), 0.5, 2.0) ** 0.40

    link = (lambda v: v) if pf else np.log
    r_q_shift = -0.045 if pf else -0.025
    r_cw = 0.12 if pf else 0.18
    qs_r = tuple(q + r_q_shift for q in QUANTILES)
    if pf:
        qs_p = tuple(q - 0.015 for q in QUANTILES)
        lv_p = multiwindow_levels(adj[:, :1], age, valid, qs_p, 0.20, True)
    else:
        lv_p = multiwindow_levels(np.log(adj[:, :1]), age, valid, QUANTILES, 0.25, False)
    lv_r = multiwindow_levels(link(adj[:, 1:]), age, valid, qs_r, r_cw, pf)
    lv = np.concatenate([lv_p, lv_r], axis=1)

    if filtered is not None:
        fw = np.array([[0.04, 0.15]])
        lv = (lv ** (1. - fw)) * (filtered[None, :] ** fw)

    projection = shape[n:] * restore[n:]
    pred = lv[:, None, :] * projection

    maturity = np.clip(((t.index[-1] - MATURE).days - 28.) / 35., 0., 1.)
    ch_blend = 0.50 if kind == "ucm" else 0.45
    eff_w = ch_blend * maturity
    if eff_w > 0.:
        ch_fc = channel_redeem(t, c, y, cap, monthly_event, ordinary, age, valid, h, r_q_shift, pf)
        pred[:, :, 1] = (pred[:, :, 1] ** (1. - eff_w)) * (ch_fc ** eff_w)

    # Reconcile Purchase level with net-flow anchor and short-term trend.
    net = t.total_purchase_amt.to_numpy(float) - t.total_redeem_amt.to_numpy(float) * y[:, 1] / cap[:, 1]
    net_est = np.average([net[-k:].mean() for k in (7, 21, 35)], weights=(0.50, 0.33, 0.17))
    net_est *= 14. * (-np.expm1(-h / 14.)) / h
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

    if pf:
        pred *= macro_path(t, h)

    # Ex-category4 Redeem cooling momentum (captures post-shock mean reversion without Aug break double-count).
    r_ex4 = (t.total_redeem_amt - t.category4).to_numpy(float).clip(1.)
    r_mom = np.log(r_ex4[-7:].mean() / r_ex4[-28:].mean())
    if r_mom < 0.:
        decay = np.exp2(-np.arange(1, h + 1) / 21.0)
        pred[:, :, 1] *= np.exp(np.clip(0.28 * r_mom * maturity, -0.07, 0.0) * decay)

    # Short-horizon persistence (h=1..7): bivariate VAR(1) for UCM, diagonal AR(1) for EB/PF.
    if var_fn is not None:
        pred *= np.exp(var_fn(t, adj, valid, ordinary, h)[None, :, :])
    else:
        pred *= np.exp(short_horizon_ar1(t, adj, valid, ordinary, h, scale=0.35)[None, :, :])

    # Clean, continuity-audited incremental category4 Redeem lift (zero Purchase diff).
    retention = np.select([c.holiday, c.work], [0.73, 1.0], default=0.90)
    lift = np.zeros((len(QUANTILES), h))
    if gate_signal(t):
        retail_c4 = t.category4.to_numpy(float) / retention[:n]
        baseline = retail_c4[-98:-14].mean()
        gross = max(0., retail_c4[-7:].mean() - baseline)
        absorbed_days = np.maximum(0., retail_c4 - baseline) * (age < 14) * retention[:n]
        clean = adj.copy()
        clean[:, 1] *= np.clip(1. - absorbed_days / t.total_redeem_amt.to_numpy(float), 0.30, 1.0)
        embedded = (
            multiwindow_levels(link(adj[:, 1:]), age, valid, QUANTILES, 0.25, pf)
            - multiwindow_levels(link(clean[:, 1:]), age, valid, QUANTILES, 0.25, pf)
        )[:, 0]
        embedded *= np.mean(projection[:, 1] / retention[n:])
        remainder = np.clip(0.80 * (gross - embedded), 0., 0.07 * t.total_redeem_amt.tail(56).mean())
        lift = remainder[:, None] * retention[n:]
    return pred, lift


def calibrated(t, dates, kind, state, var_fn):
    halves = HALVES if kind == "eb" else (55.,)
    utility = np.zeros((len(halves), len(QUANTILES), 2))
    origins, residuals = [], []
    for end in pd.date_range(INNER_START, t.index[-1] - 14 * DAY, freq="14D"):
        val = t.loc[end + DAY:end + 14 * DAY]
        if len(val) != 14 or end not in t.index:
            continue
        # Exclude late-June bank-run validation fortnights from inner calibration.
        if (val.index >= "2014-06-11").any() and (val.index <= "2014-06-30").any():
            continue
        origins.append(end.date().isoformat())
        for i, half in enumerate(halves):
            future = pd.date_range(end + DAY, periods=30)
            pred, lift = candidates(t.loc[:end], future, kind, half, state, var_fn)
            pred[:, :, 1] += lift
            ratio = pred[:, :len(val)] / val[TARGETS].to_numpy(float)
            utility[i] += smooth_reward(ratio - 1.).mean(axis=1)
            if half == 55.:
                residuals.append(pd.DataFrame(ratio[1], index=val.index))

    prior_h = np.array([0.25, 0.50, 0.25]) if len(halves) == 3 else np.ones(1)
    prior = prior_h[:, None] * np.array([0.22, 0.56, 0.22])
    weight = prior[:, :, None] * np.exp((utility - utility.max(axis=(0, 1))) * 18. / (len(origins) + 2.))
    weight /= weight.sum(axis=(0, 1))

    base, add = np.zeros((len(dates), 2)), np.zeros(len(dates))
    for w, half in zip(weight, halves, strict=True):
        pred, lift = candidates(t, dates, kind, half, state, var_fn)
        base += np.sum(pred * w[:, None, :], axis=0)
        add += w[:, 1] @ lift

    adjustment = np.ones_like(base)
    if residuals:
        ratios = pd.concat(residuals)
        grid = np.linspace(-0.060, 0.060, 25)
        observed = ratios.to_numpy()

        def posterior(sample, prior_p):
            u = smooth_reward(np.exp(grid[:, None, None]) * sample - 1.).sum(axis=1)
            u -= prior_p * (grid[:, None] / 0.06) ** 2
            prob = np.exp(2. * (u - u.max(axis=0)))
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
def forecast(train_df, future_df, cutoff_date, kind, state=None, var_fn=None, *, gate=True):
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
    base, add, audit = calibrated(t, dates, kind, state, var_fn)
    if gate:
        base[:, 1] += add
    result = pd.DataFrame(base, columns=PRED)
    result.insert(0, "report_date", dates)
    result.attrs.update(audit, redeem_break_gate=gate_signal(t))
    return result


def r7_a1_decoupled_eb_v2(train_df, future_df, cutoff_date):
    return forecast(train_df, future_df, cutoff_date, "eb")


def r7_a2_decoupled_pf_macro_v2(train_df, future_df, cutoff_date):
    return forecast(train_df, future_df, cutoff_date, "pf")


MODELS = {fn.__name__: fn for fn in (r7_a1_decoupled_eb_v2, r7_a2_decoupled_pf_macro_v2)}
