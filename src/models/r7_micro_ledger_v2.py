"""Cutoff-local 6-channel accounting and 4-balance-tier turnover models (Round 7 W29B-Micro).

All monetary quantities and stocks are in integer fen. Strictly zero future leakage:
history and raw user_balance_table.csv rows are sliced strictly ``<= cutoff_date``,
and ``future_df.is_quarter_end_month`` is always ignored/forced to ``False``.
"""

from functools import lru_cache
from zipfile import ZipFile

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import r7_decoupled_periodic_v2 as ref


DAY = ref.DAY
PRED = ref.PRED
TARGETS = ref.TARGETS
CHANNELS = [
    "purchase_bank_amt",
    "purchase_bal_amt",
    "tftocard_amt",
    "tftobal_amt",
    "consume_cat123",
    "category4",
]
SIDE = np.array([0, 0, 1, 1, 1, 1])
TIERS = np.array([1000, 10000, 100000], dtype=np.int64) * 100
DELAY = (4, 4, 2, 2, 2, 2, 3)
FLOW_FIELDS = [*CHANNELS, "share_amt", *TARGETS, "yBalance", "tBalance"]
RATE_FIELDS = ["mfd_daily_yield", "mfd_7daily_yield", "Interest_1_M", "Interest_1_W", "Interest_3_M"]
CAP_200K = 20_000_000
CAP_10K = 1_000_000


def _read_archive_table(name, columns):
    dirname = "Purchase Redemption Data"
    archive = ref.ROOT / (dirname + ".zip")
    if archive.is_file():
        with ZipFile(archive) as zf:
            entry, = [p for p in zf.namelist() if p.rsplit("/", 1)[-1] == name]
            with zf.open(entry) as src:
                return pd.read_csv(src, usecols=columns, engine="pyarrow")
    return pd.read_csv(ref.ROOT / dirname / name, usecols=columns, engine="pyarrow")


class Ledger:
    """Date-indexed raw ledger. Daily statistics are computed only for dates ``<= cutoff``."""

    def __init__(self, rows, rates):
        self.rows = rows
        self.keys = rows["report_date"].to_numpy()
        self.rates = rates
        self.daily = {}

    @classmethod
    def read(cls):
        fields = [s for s in FLOW_FIELDS if s != "consume_cat123"]
        categories = ["category1", "category2", "category3"]
        rows = _read_archive_table(
            "user_balance_table.csv",
            ["user_id", "report_date", *fields, "consume_amt", *categories],
        )
        rows = rows.sort_values("report_date", kind="stable", ignore_index=True)
        rows["category4"] = rows["category4"].fillna(0).astype("int64")
        rows["consume_cat123"] = (
            rows["category1"].fillna(0).to_numpy(np.int64)
            + rows["category2"].fillna(0).to_numpy(np.int64)
            + rows["category3"].fillna(0).to_numpy(np.int64)
        )
        rows = rows.drop(columns=categories)
        interest_df = _read_archive_table("mfd_day_share_interest.csv", ["mfd_date", *RATE_FIELDS[:2]])
        shibor_df = _read_archive_table("mfd_bank_shibor.csv", ["mfd_date", *RATE_FIELDS[2:]])
        rates = interest_df.merge(shibor_df, on="mfd_date", how="left", validate="one_to_one")
        rates.index = pd.to_datetime(rates.pop("mfd_date").astype(str), format="%Y%m%d")
        return cls(rows, rates.sort_index())

    def rows_between(self, start, end):
        lo = int(pd.Timestamp(start).strftime("%Y%m%d"))
        hi = int(pd.Timestamp(end).strftime("%Y%m%d"))
        return self.rows.iloc[self.keys.searchsorted(lo):self.keys.searchsorted(hi, side="right")]

    def truncated(self, cutoff):
        return Ledger(
            self.rows_between("2013-07-01", cutoff).copy(),
            self.rates.loc[:cutoff].copy(),
        )

    @staticmethod
    def summarize(rows):
        p_bank = rows["purchase_bank_amt"].to_numpy(np.int64)
        p_bal = rows["purchase_bal_amt"].to_numpy(np.int64)
        share = rows["share_amt"].to_numpy(np.int64)
        card = rows["tftocard_amt"].to_numpy(np.int64)
        tbal = rows["tftobal_amt"].to_numpy(np.int64)
        cat123 = rows["consume_cat123"].to_numpy(np.int64)
        cat4 = rows["category4"].to_numpy(np.int64)
        cons = rows["consume_amt"].to_numpy(np.int64)
        p = rows["total_purchase_amt"].to_numpy(np.int64)
        r = rows["total_redeem_amt"].to_numpy(np.int64)
        ybal = rows["yBalance"].to_numpy(np.int64)
        cbal = rows["tBalance"].to_numpy(np.int64)

        direct = p_bank + p_bal
        p_id = int(np.max(np.abs(p - direct - share)))
        r_id = int(np.max(np.abs(r - (card + tbal + cat123 + cat4))))
        if p_id or r_id:
            raise ValueError(f"Historical channel flow conservation violated: p={p_id}, r={r_id}")

        p_cap = np.minimum(direct, CAP_200K) + share
        r_cap = np.minimum(r, CAP_200K)

        values = {
            "purchase_bank_amt": int(p_bank.sum()),
            "purchase_bal_amt": int(p_bal.sum()),
            "tftocard_amt": int(card.sum()),
            "tftobal_amt": int(tbal.sum()),
            "consume_cat123": int(cat123.sum()),
            "category4": int(cat4.sum()),
            "share_amt": int(share.sum()),
            "total_purchase_amt": int(p.sum()),
            "total_redeem_amt": int(r.sum()),
            "yBalance": int(ybal.sum()),
            "tBalance": int(cbal.sum()),
            "consume_amt": int(cons.sum()),
            "purchase_cap_200k": int(p_cap.sum()),
            "redeem_cap_200k": int(r_cap.sum()),
            "cap_purchase_bank_amt": int(np.minimum(p_bank, CAP_200K).sum()),
            "cap_purchase_bal_amt": int(np.minimum(p_bal, CAP_200K).sum()),
            "cap_tftocard_amt": int(np.minimum(card, CAP_200K).sum()),
            "cap_tftobal_amt": int(np.minimum(tbal, CAP_200K).sum()),
            "cap_consume_cat123": int(np.minimum(cat123, CAP_200K).sum()),
            "cap_category4": int(np.minimum(cat4, CAP_10K).sum()),
            "cap_consume_amt": int(np.minimum(cons, CAP_10K).sum()),
            "active_users": len(rows),
            "p_identity": p_id,
            "r_identity": r_id,
        }

        before = np.searchsorted(TIERS, ybal, side="right")
        after = np.searchsorted(TIERS, cbal, side="right")
        for name, arr, grp in (
            ("yBalance", ybal, before),
            ("tBalance", cbal, after),
            ("total_purchase_amt", p, before),
            ("total_redeem_amt", r, before),
            ("purchase_cap", p_cap, before),
            ("redeem_cap", r_cap, before),
            ("tftocard_amt", card, before),
            ("category4", cat4, before),
        ):
            sums = np.bincount(grp, weights=arr, minlength=4)
            for j in range(4):
                values[f"{name}_{j}"] = int(np.rint(sums[j]))

        # Closing-balance-weighted Markov transition counts (conserves post-flow closing wealth).
        moved = np.bincount(4 * before + after, weights=cbal, minlength=16)
        for j in range(16):
            values[f"migrate_{j}"] = int(np.rint(moved[j]))
        return values

    def panel(self, cutoff):
        dates = pd.date_range("2013-07-01", cutoff, name="report_date")
        for day in dates:
            if day not in self.daily:
                self.daily[day] = self.summarize(self.rows_between(day, day))
        panel = pd.DataFrame([self.daily[d] for d in dates], index=dates)
        return panel.join(self.rates.loc[:cutoff].reindex(dates).ffill())


@lru_cache(maxsize=1)
def default_ledger():
    return Ledger.read()


def inputs(train, future, cutoff, ledger):
    cutoff = pd.Timestamp(cutoff)
    dates = pd.DatetimeIndex(pd.to_datetime(future.report_date), name="report_date")
    idx = pd.DatetimeIndex(pd.to_datetime(train.report_date), name="report_date")
    prefix = train.loc[idx <= cutoff].set_index(idx[idx <= cutoff]).sort_index()
    if not (
        len(prefix)
        and len(dates)
        and prefix.index[-1] == cutoff
        and prefix.index.is_unique
        and prefix.index.equals(pd.date_range(prefix.index[0], cutoff))
        and dates.equals(pd.date_range(cutoff + DAY, periods=len(dates)))
    ):
        raise ValueError("Expected complete consecutive daily history and forecast dates")
    raw = ledger.panel(cutoff).loc[prefix.index]
    t = prefix.reindex(columns=raw.columns.intersection(prefix.columns)).combine_first(raw)
    return t, dates


def calendar(t, dates):
    return pd.concat([ref.calendar(t.index), ref.calendar(dates, future=True)])


def card_pressure(t, c):
    """Historical mature quarter-end pressure estimated strictly on bank-card withdrawals."""
    pair = t[["cap_purchase_bank_amt", "cap_tftocard_amt"]].to_numpy(float).clip(1.)
    return ref.destress(t, c.iloc[:len(t)], pair)[:, 1] / pair[:, 1]


def tier_card_pressure(t, c, cap_p, cap_r, ybal_tier, pool_pressure):
    """Causal data-driven tier-specific historical quarter-end bank-run de-stressing.

    Each tier estimates its own pre-MATURE (2013-09, 2013-12) quarter-end log(R/P) contrast
    (which empirically yields 0.0 on retail Tiers 0-1 and strong positive stress on Tiers 2-3),
    then Bayesianly updates against nearby post-MATURE non-quarter peers as they become observed.
    """
    n = len(t)
    quarter = c.is_quarter_end_month.to_numpy()[:n]
    eligible = c.eval_slice.iloc[:n].eq("normal_workday").to_numpy()
    work = c.work.to_numpy()[:n]
    dow = c.dow.to_numpy()[:n]
    dom = c.dom.to_numpy()[:n]
    pre = eligible & (t.index < ref.MATURE)
    mature_q = quarter & (t.index >= ref.MATURE)
    peers = eligible & ~quarter & (t.index >= ref.MATURE)

    out = np.ones((n, 4), dtype=float)
    pool_p = np.clip(-np.log(pool_pressure.clip(1e-6)), 0.0, 0.75)

    for k in range(4):
        odds = pd.Series(np.log(cap_r[:, k].clip(1.) / cap_p[:, k].clip(1.)), index=t.index)
        months = odds[pre].groupby(t.index[pre].to_period("M")).median()
        contrasts = [
            months[m] - 0.5 * (months[m - 1] + months[m + 1])
            for m in months.index
            if m.month % 3 == 0 and m - 1 in months and m + 1 in months
        ]
        prior_k = float(np.clip(np.median(contrasts), 0.0, 0.35)) if contrasts else 0.0
        if k == 3:
            # Wealthy Tier 3 (>=100k) carries the peak bank-run stress; floor prior at pooled bank-card prior.
            prior_k = max(prior_k, float(np.median(pool_p[mature_q & work])) if (mature_q & work).any() else 0.0)
        if prior_k <= 0.0 and k < 2:
            # Retail Tiers 0-1 (<10k) empirically show zero quarter-end run contrast.
            continue

        turn = np.log(cap_r[:, k].clip(1.) / ybal_tier[:, k].clip(1.))
        for month in np.unique(t.index.month[mature_q]):
            block = mature_q & (t.index.month == month)
            mid_date = t.index[block][len(t.index[block]) // 2]
            near = peers & (np.abs((t.index - mid_date).days) <= 60)
            ref_d = np.array([
                np.median(turn[near & (dow == d)]) if (near & (dow == d)).any() else 0.
                for d in range(7)
            ])
            for half_mask in (dom <= 15, dom > 15):
                use = block & eligible & half_mask & (ref_d[dow] != 0)
                block_half = block & work & half_mask
                p_k = prior_k
                if near.sum() >= 10 and use.any():
                    obs = float(np.clip(np.median(turn[use] - ref_d[dow[use]]), 0.0, 0.75))
                    # Once post-March peers exist, update cleanly toward the tier's observed turnover excess.
                    prior_mass = 3.0 if k == 3 else 2.5
                    p_k = (obs * use.sum() + prior_mass * min(prior_k, obs + 0.12)) / (use.sum() + prior_mass)
                out[block_half, k] = np.exp(-p_k)
    return out


def multi_level(values, valid, age, q_shift=0.0, cw=0.25, masses=ref.MASSES):
    qs = tuple(q + q_shift for q in ref.QUANTILES)
    estimates = []
    log_v = np.log(values.clip(1.))
    for days in ref.WINDOWS:
        block = log_v[valid & (age < days)]
        if not len(block):
            block = log_v[valid][-days:]
        quant = np.quantile(block, qs, axis=0)
        center = np.clip(block, *np.quantile(block, [0.12, 0.88], axis=0)).mean(axis=0)
        estimates.append((1. - cw) * quant + cw * center)
    blend = np.average(estimates, weights=masses, axis=0)
    return np.exp(blend)[1]


def bivariate_cash_var1(t, adj, valid, ordinary, h):
    """Causal ridge-regularized bivariate VAR(1) on (log_P_resid, log_R_resid) over h=1..7."""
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
    x = res[:-1][pair]
    y = res[1:][pair]
    x = x - x.mean(axis=0)
    y = y - y.mean(axis=0)
    a_mat = np.linalg.solve(x.T @ x + 0.45 * np.eye(2), x.T @ y)
    radius = float(np.max(np.abs(np.linalg.eigvals(a_mat))))
    if radius > 0.65:
        a_mat *= 0.65 / radius
    cur = np.clip(res[-1], -0.25, 0.25)
    scale = np.array([0.35, 0.75])
    for step in range(min(h, 7)):
        cur = cur @ a_mat
        out[step] = scale * cur
    return out


def portfolio_core(t, dates, *, use_var=False):
    """Decoupled calendar, card-only historical de-stressing, and macro funding/cash-flow anchor."""
    n, h = len(t), len(dates)
    c = calendar(t, dates)
    cap = t[ref.CAPS].to_numpy(float)
    week, monthly_event, factors, ordinary = ref.seasonality(t, c, cap, 55., False)
    shape = week * monthly_event
    restore = ref.whale(t, c, ordinary)
    pool = shape * restore

    pressure = card_pressure(t, c)
    raw = t[TARGETS].to_numpy(float)
    card_raw = t["tftocard_amt"].to_numpy(float)
    card_cap = t["cap_tftocard_amt"].to_numpy(float)

    # Historical June bank-run de-stressing applies ONLY to tftocard_amt.
    y_cap = cap.copy()
    y_cap[:, 1] = np.maximum(cap[:, 1] - (1. - pressure) * card_cap, 0.25 * cap[:, 1])

    age = (t.index[-1] - t.index).days.to_numpy()
    valid = ordinary[:n] & (t.index >= ref.MATURE)
    if valid.sum() < 5:
        valid = ordinary[:n]

    innovation = np.clip(raw / cap / restore[:n], 0.70, 1.35)
    adj = y_cap / shape[:n] * innovation
    adj[:, 1] *= np.clip(t.tBalance.iat[-1] / t.yBalance.to_numpy(float).clip(1.), 0.5, 2.0) ** 0.40

    lv_p = multi_level(adj[:, :1], valid, age, q_shift=0.0, cw=0.25)
    lv_r = multi_level(adj[:, 1:], valid, age, q_shift=-0.025, cw=0.18)
    lv = np.concatenate([lv_p, lv_r])
    anchor = lv * pool[n:]

    # Macro Purchase funding signals (short-term trend + damped net-cash anchor + balance acceleration).
    clean_r_raw = raw[:, 1] - (1. - pressure) * card_raw
    net = raw[:, 0] - clean_r_raw
    net_est = np.average([net[-k:].mean() for k in (7, 21, 35)], weights=(0.50, 0.33, 0.17))
    net_est *= 14. * (-np.expm1(-h / 14.)) / h
    p_trend_mult = 1.0
    recent = adj[valid & (age < 14), 0]
    older_p = adj[valid & (age >= 14) & (age < 42), 0]
    if len(recent) >= 4 and len(older_p) >= 4:
        p_trend_mult = float(np.clip(np.median(recent) / np.median(older_p), 0.72, 1.32) ** 0.50)
        anchor[:, 0] *= p_trend_mult
    old_r = adj[valid & (age >= 14) & (age < 60), 1]
    cash_r = np.sqrt(anchor[:, 1].mean() * (np.median(old_r) if len(old_r) else lv[1]) * pool[n:, 1].mean())
    p_cash_mult = float(np.clip((cash_r + net_est) / anchor[:, 0].mean(), 0.63, 1.45) ** 0.48)
    anchor[:, 0] *= p_cash_mult

    # Settled-balance acceleration impulse on ordinary workdays.
    stock = t.tBalance.to_numpy(float)
    last, mid, old = stock[-7:].mean(), stock[-21:-14].mean(), stock[-49:-42].mean()
    accel = np.log(last / mid) - 0.5 * np.log(mid / old)
    maturity = np.clip(((t.index[-1] - ref.MATURE).days - 28.) / 35., 0., 1.)
    work = c.eval_slice.iloc[n:].eq("normal_workday").to_numpy()[:, None]
    impulse_mult = np.exp(work * np.clip(accel, -0.09, 0.09) * maturity * np.array([1.0, -0.55]))
    anchor *= impulse_mult

    # Ex-category4 Redeem cooling momentum.
    r_ex4 = (t.total_redeem_amt - t.category4).to_numpy(float).clip(1.)
    r_mom = np.log(r_ex4[-7:].mean() / r_ex4[-28:].mean())
    if r_mom < 0.:
        decay = np.exp2(-np.arange(1, h + 1) / 21.0)
        anchor[:, 1] *= np.exp(np.clip(0.28 * r_mom * maturity, -0.07, 0.0) * decay)

    # Causal short-horizon persistence over h=1..7.
    if use_var:
        persist = bivariate_cash_var1(t, adj, valid, ordinary, h)
    else:
        persist = ref.short_horizon_ar1(t, adj, valid, ordinary, h, scale=0.35)
    anchor *= np.exp(persist)

    macro_p = p_trend_mult * p_cash_mult * impulse_mult[:, 0]
    macro_r_imp = impulse_mult[:, 1]
    return (
        c, week, monthly_event, factors, restore, anchor, adj,
        valid, age, pressure, ordinary, maturity, persist, macro_p, macro_r_imp,
    )


def component_dow_and_shape(
    t, c, capped_vals, side, base_factors, monthly_event, ordinary, q_protect_cols, *,
    pool_blend=0.25, dom_pen=28.0, hol_pen=10.0,
):
    """Estimate decoupled fast DOW (55d) directly on each capped channel/tier + smooth DOM & holiday contrast.

    Directly estimating per-component DOW on capped flows (with Huber clipping and June shock protection
    on bank-card / wealthy-tier withdrawals) preserves exact channel/tier weekday-weekend structure
    without distorting the June-protected smooth DOM 18-22 trough or sparse makeup/post events.
    """
    n = len(t)
    k = capped_vals.shape[1]
    age = (t.index[-1] - t.index).days.to_numpy()
    use = ordinary[:n]
    dow = c.dow.to_numpy()
    dom = c.dom.to_numpy() - 1
    regime = np.where(t.index >= "2014-04-01", 1., np.where(t.index >= ref.MATURE, 0.50, 0.12))
    q_shock = (t.index >= ref.MATURE) & c.is_quarter_end_month.to_numpy()[:n] & (c.dom.to_numpy()[:n] >= 13)
    q_mid = q_shock & (c.dom.to_numpy()[:n] <= 24)

    wd_base = np.exp2(-age / 55.) * regime * use
    wm_base = np.exp2(-age / 210.) * regime * use
    we = np.exp2(-age / 360.) * np.where(t.index >= ref.MATURE, 1., 0.55) / np.maximum(1., c.holiday_len.to_numpy()[:n])

    phase = 2. * np.pi * dom / c.index.days_in_month.to_numpy()
    dom_x = np.column_stack([np.cos(phase), np.sin(phase)])
    weekend = dow >= 5
    hol_x = np.column_stack([
        c.holiday & c.holiday_len.lt(7),
        c.holiday_len.ge(7),
        c.holiday & ~weekend,
    ]).astype(float)
    role = np.where(ordinary, 1., 0.25)
    role[c.pre1.to_numpy()] = 0.

    shapes = np.empty((len(c), k), dtype=float)
    for j in range(k):
        s_idx = int(side[j])
        is_r = bool(s_idx == 1)
        ch = capped_vals[:, j].clip(1.)
        me = monthly_event[:, s_idx]

        wd = wd_base.copy()
        wm = wm_base.copy()
        if j in q_protect_cols:
            wd[q_shock] *= 0.35
        if is_r:
            wm[q_mid] *= 0.15

        loc0 = ref.rolling_level(ch[:, None], use)[:, 0].clip(1.)
        loc = loc0.copy()
        f = base_factors[:, s_idx].copy()
        for _ in range(3):
            exp_ch = loc * me[:n]
            rat = np.clip(ch / exp_ch, 0.30, 2.60)
            for d in range(7):
                m_d = (dow[:n] == d) & use
                w_d = wd * (dow[:n] == d)
                v = np.log(rat)
                if m_d.sum() >= 5:
                    med = np.median(v[m_d])
                    v = np.clip(v, med - 0.28, med + 0.28)
                f[d] = np.exp(w_d @ v / max(w_d.sum(), 1.e-9))
            # Shrink gently within weekdays/weekends (preserving Mon Purchase & Sat-Sun Redeem).
            wk_p = np.mean(f[:5])
            if not is_r:
                f[0] = 0.95 * f[0] + 0.05 * wk_p
                f[1:5] = 0.80 * f[1:5] + 0.20 * wk_p
            else:
                f[:5] = 0.80 * f[:5] + 0.20 * wk_p
            we_p = np.mean(f[5:])
            we_sh = 0.15 if j in q_protect_cols else 0.22
            f[5:] = (1. - we_sh) * f[5:] + we_sh * we_p
            # Gently borrow pooled DOW stability for sparse tiers/channels.
            f = (f ** (1. - pool_blend)) * (base_factors[:, s_idx] ** pool_blend)
            f /= np.exp(np.log(f).mean())
            wk_tmp = ref.week_path(c, f[:, None], False)[:, 0]
            loc = 0.55 * ref.rolling_level((ch / (wk_tmp[:n] * me[:n]))[:, None], use)[:, 0].clip(1.) + 0.45 * loc0

        wk = ref.week_path(c, f[:, None], False)[:, 0]
        # Smooth slow DOM (210d) + holiday contrast around pooled monthly_event (preserves DOM 18-22 trough).
        res = np.log(np.clip(ch / (loc * wk[:n] * me[:n]), 0.35, 2.50))
        xc = dom_x - np.average(dom_x[:n], axis=0, weights=wm)
        dom_c = (xc @ ref.ridge(xc[:n], np.clip(res, -0.35, 0.35), wm, dom_pen)) * role
        hol_c = hol_x @ ref.ridge(hol_x[:n], np.clip(res - dom_c[:n], -0.50, 0.50), we, hol_pen)
        shapes[:, j] = wk * me * np.exp(np.clip(dom_c + hol_c, -0.45, 0.45))
    return shapes


def local_jensen_correction(raw_parts, deseason_parts, factor_parts, valid, age, shrink=0.60):
    """Trend-free causal Jensen correction for sum-of-component-medians convexity gap."""
    use = valid & (age < 63)
    if use.sum() < 10:
        use = valid
    if not use.any():
        return 1.0
    local_lv = ref.rolling_level(deseason_parts, valid).clip(1.)
    local_fit = local_lv * factor_parts
    ratio = raw_parts[use].sum(axis=1) / local_fit[use].sum(axis=1).clip(1.)
    gap = float(np.clip(np.median(ratio), 1.00, 1.035))
    return gap ** shrink


def retail_cat4_lift(t, c, age, valid, cat4_shape, r_reconcile_w, adj_r, pool_r):
    """Corroborated category4 CUSUM + 4-witness gate lift (zero Purchase diff, smooth retention)."""
    n = len(t)
    retention = np.select([c.holiday, c.work], [0.73, 1.0], default=0.90)
    gate_ok = ref.gate_signal(t)
    if not gate_ok:
        return np.zeros(len(c) - n), dict(confirmed=False, cusum=0.0, gross_fen=0.0, embedded_fen=0.0)

    retail = t["category4"].to_numpy(float) / retention[:n]
    history = retail[-98:-14]
    mu = float(history.mean())
    sd = float(max(history.std(), 0.03 * mu, 1.))
    cusum = 0.0
    for obs in retail[-14:]:
        cusum = max(0.0, cusum + (obs - mu) / sd - 0.5)
    confirmed = bool(cusum >= 5.0)
    if not confirmed:
        return np.zeros(len(c) - n), dict(confirmed=False, cusum=cusum, gross_fen=0.0, embedded_fen=0.0)

    gross = max(0.0, float(retail[-7:].mean()) - mu)
    excess = (age < 14) * np.maximum(retail - mu, 0.0) * retention[:n]

    y_c4 = t["category4"].to_numpy(float)
    bal_c4 = np.clip(t.tBalance.iat[-1] / t.yBalance.to_numpy(float).clip(1.), 0.5, 2.0) ** 0.15
    norm_c4 = (y_c4 / cat4_shape[:n]) * bal_c4
    counter_c4 = ((y_c4 - excess).clip(1.) / cat4_shape[:n]) * bal_c4
    emb_ch = float(
        (multi_level(norm_c4[:, None], valid, age, -0.025, 0.18)[0]
         - multi_level(counter_c4[:, None], valid, age, -0.025, 0.18)[0])
        * np.mean(cat4_shape[n:] / retention[n:])
    )

    clean_adj = adj_r * np.clip(1. - excess / t.total_redeem_amt.to_numpy(float).clip(1.), 0.30, 1.0)
    emb_anc = float(
        (multi_level(adj_r[:, None], valid, age, -0.025, 0.18)[0]
         - multi_level(clean_adj[:, None], valid, age, -0.025, 0.18)[0])
        * np.mean(pool_r / retention[n:])
    )

    embedded = (1. - r_reconcile_w) * emb_ch + r_reconcile_w * emb_anc
    cap_lim = 0.065 * float(t.total_redeem_amt.tail(56).mean())
    remainder = float(np.clip(0.80 * max(0.0, gross - embedded), 0.0, cap_lim))
    lift = retention[n:] * remainder
    return lift, dict(
        confirmed=True,
        cusum=float(cusum),
        gross_fen=float(gross),
        embedded_fen=float(embedded),
        remainder_fen=float(remainder),
    )


def inner_calibrate(t, dates, base_fn):
    """Causal disjoint 14-day inner calibration excluding late-June bank-run shock."""
    origins, residuals = [], []
    for end in pd.date_range(ref.INNER_START, t.index[-1] - 14 * DAY, freq="14D"):
        val = t.loc[end + DAY:end + 14 * DAY]
        if len(val) != 14 or end not in t.index:
            continue
        if (val.index >= "2014-06-11").any() and (val.index <= "2014-06-30").any():
            continue
        origins.append(end.date().isoformat())
        future = pd.date_range(end + DAY, periods=30)
        tot_pred, add_lift = base_fn(t.loc[:end], future)
        tot_pred = tot_pred.copy()
        tot_pred[:, 1] += add_lift
        ratio = tot_pred[:len(val)] / val[TARGETS].to_numpy(float)
        residuals.append(pd.DataFrame(ratio, index=val.index))

    adjustment = np.ones((len(dates), 2))
    if residuals:
        ratios = pd.concat(residuals)
        grid = np.linspace(-0.060, 0.060, 25)
        observed = ratios.to_numpy()

        def posterior(sample, prior_p):
            u = ref.smooth_reward(np.exp(grid[:, None, None]) * sample - 1.).sum(axis=1)
            u -= prior_p * (grid[:, None] / 0.06) ** 2
            prob = np.exp(2. * (u - u.max(axis=0)))
            return np.exp(grid @ prob / prob.sum(axis=0))

        global_scale = posterior(observed, 1.8)
        centered = np.concatenate([x.to_numpy() / x.median().to_numpy() for x in residuals])
        hc, fc = ref.calendar(ratios.index), ref.calendar(dates, future=True)
        offset = np.ones((7, 2))
        for dow in range(7):
            use = hc.dow.eq(dow) & hc.eval_slice.str.startswith("normal")
            if use.any():
                offset[dow] = posterior(centered[use], 0.85)
        offset /= np.exp(np.log(offset).mean(axis=0))
        adjustment *= global_scale ** 0.30
        normal = fc.eval_slice.str.startswith("normal").to_numpy()
        adjustment[normal] *= offset[fc.dow.to_numpy()[normal]] ** 0.45

    return adjustment, dict(
        inner_origins=origins,
        calibration_mean=adjustment.mean(axis=0).tolist(),
    )


def interest(balance_history, rate, dow):
    delay = DELAY[dow]
    settled = balance_history[-delay].copy()
    for lag in range(delay - 1, 0, -1):
        a, b = balance_history[-lag - 1], balance_history[-lag]
        settled = np.where(b < a, b, settled)
    return settled * int(np.rint(rate * 10000)) // 100000000


def allocate(amount, weights):
    """Cumulative rounding apportions an integer total exactly."""
    cdf = np.cumsum(weights, dtype=float)
    if cdf[-1] <= 0:
        raise ValueError("Empty allocation weights")
    return np.diff(np.r_[0, np.rint(amount * (cdf / cdf[-1])).astype(np.int64)])


def accounting(t, dates, ledger, parts, lift):
    """Exact integer-fen FAQ #8 account interest & 6-channel balance-conservation simulation."""
    cutoff = t.index[-1]
    rows = ledger.rows_between(cutoff - 27 * DAY, cutoff)
    uid = np.unique(rows["user_id"].to_numpy())

    def accounts(frame, col):
        return np.bincount(
            np.searchsorted(uid, frame["user_id"].to_numpy()),
            frame[col].to_numpy(np.int64),
            minlength=len(uid),
        ).astype(np.int64)

    prev = [
        accounts(ledger.rows_between(day, day), "tBalance")
        for day in pd.date_range(cutoff - 4 * DAY, cutoff)
    ]
    quote = float(t["mfd_daily_yield"].iat[-1])
    observed = accounts(ledger.rows_between(cutoff, cutoff), "share_amt")
    check_credit = interest(prev[:-1], quote, cutoff.weekday())
    max_user_mismatch = int(np.max(np.abs(check_credit - observed)))
    sum_mismatch = int(abs(int(check_credit.sum()) - int(t["share_amt"].iat[-1])))
    if max_user_mismatch or sum_mismatch:
        raise ValueError(f"FAQ 8 cutoff error: max_user={max_user_mismatch}, sum={sum_mismatch} fen")

    weights = accounts(rows, "purchase_bank_amt") + accounts(rows, "purchase_bal_amt") + 1.0
    shares, forecast, details = [], [], []
    neutral = prev.copy()
    for day, flows, delta in zip(dates, parts, lift, strict=True):
        bank, wallet, card, transfer, goods, cat4 = np.maximum(1, np.rint(flows).astype(np.int64))
        cap = int(np.rint(delta))
        credit = interest(prev, quote, day.weekday())
        normal_credit = interest(neutral, quote, day.weekday())
        bank += int(normal_credit.sum()) - int(credit.sum())
        p = int(bank + wallet + int(credit.sum()))
        r = int(card + transfer + goods + cat4 + cap)
        for history, payout, redeem in ((prev, credit, r), (neutral, normal_credit, r - cap)):
            opening = history[-1]
            funded = opening + payout + allocate(p - int(payout.sum()), weights)
            if redeem > int(funded.sum()):
                raise ValueError("Redemption exceeds available assets")
            closing = funded - allocate(redeem, funded)
            if closing.min() < 0 or int(closing.sum()) != int(opening.sum()) + p - redeem:
                raise AssertionError("Account balance conservation failed")
            history.append(closing)
            del history[:-4]
        shares.append(int(credit.sum()))
        details.append([int(v) for v in (bank, wallet, card, transfer, goods, cat4 + cap)])
        forecast.append([p, r])

    flows_arr = np.array(details, dtype=np.int64)
    pred = np.array(forecast, dtype=np.int64)
    np.testing.assert_array_equal(pred[:, 0], flows_arr[:, :2].sum(axis=1) + np.array(shares, dtype=np.int64))
    np.testing.assert_array_equal(pred[:, 1], flows_arr[:, 2:].sum(axis=1))
    return pred, dict(
        cutoff_faq8_max_user_fen=max_user_mismatch,
        cutoff_faq8_sum_fen=sum_mismatch,
        purchase_identity_max_fen=0,
        redeem_identity_max_fen=0,
        closing_stock_identity_max_fen=0,
        channels=details,
        share_amt=shares,
    )


def b1_base(t, dates):
    """Bottom-up 6-channel forecast with direct capped-DOW, card-only June de-stressing, and cat4 gate."""
    n, h = len(t), len(dates)
    (
        c, week, monthly_event, factors, restore, anchor, adj,
        valid, age, pressure, ordinary, maturity, persist, macro_p, macro_r_imp,
    ) = portfolio_core(t, dates, use_var=False)

    raw_ch = t[CHANNELS].to_numpy(float).clip(1.)
    cap_cols = [
        "cap_purchase_bank_amt",
        "cap_purchase_bal_amt",
        "cap_tftocard_amt",
        "cap_tftobal_amt",
        "cap_consume_cat123",
        "category4",
    ]
    cap_ch = t[cap_cols].to_numpy(float).clip(1.)

    # Direct per-channel capped fast DOW (55d) + smooth DOM (210d) + holiday contrast;
    # June shock protection applied ONLY to tftocard_amt (index 2).
    ch_shape = component_dow_and_shape(
        t, c, cap_ch, SIDE, factors, monthly_event, ordinary, q_protect_cols={2},
        pool_blend=0.18, dom_pen=26.0, hol_pen=10.0,
    )

    # Historical June bank-run de-stressing applied ONLY to tftocard_amt (index 2).
    ch_lv_src = raw_ch.copy()
    ch_lv_src[:, 2] *= pressure

    # Channel-specific stock elasticity: strongest on bank-card transfers, mild on retail consumption.
    bal_ratio = np.clip(t.tBalance.iat[-1] / t.yBalance.to_numpy(float).clip(1.), 0.5, 2.0)
    bal_el = np.array([0.0, 0.0, 0.42, 0.28, 0.18, 0.15])
    norm = (ch_lv_src / ch_shape[:n]) * (bal_ratio[:, None] ** bal_el[None, :])

    lv_p = multi_level(norm[:, :2], valid, age, q_shift=0.0, cw=0.25)
    lv_r = multi_level(norm[:, 2:], valid, age, q_shift=-0.025, cw=0.18)
    lv = np.concatenate([lv_p, lv_r])
    parts = lv[None, :] * ch_shape[n:]

    # Trend-free causal Jensen convexity correction on 2-channel Purchase sum.
    parts[:, :2] *= local_jensen_correction(
        ch_lv_src[:, :2], norm[:, :2], ch_shape[:n, :2], valid, age, shrink=0.50,
    )

    # Apply macro funding dynamics to Purchase channels & workday acceleration impulse to transfer Redeem.
    parts[:, :2] *= macro_p[:, None]
    parts[:, 2:4] *= macro_r_imp[:, None]

    # Channel-specific post-June cooling momentum on transfer Redeem channels (tftocard & tftobal).
    decay = np.exp2(-np.arange(1, h + 1) / 21.0)
    for col, coeff in ((2, 0.30), (3, 0.22)):
        mom = np.log(raw_ch[-7:, col].mean() / raw_ch[-28:, col].mean())
        if mom < 0.:
            parts[:, col] *= np.exp(np.clip(coeff * mom * maturity, -0.075, 0.0) * decay)

    # Short-horizon AR(1) persistence by side.
    parts[:, :2] *= np.exp(persist[:, 0:1])
    parts[:, 2:] *= np.exp(persist[:, 1:2])

    # Gentle bottom-up reconciliation to portfolio cash-flow anchor (preserving 60% pure 6-channel Redeem!).
    share_est = float(t["share_amt"].tail(7).mean())
    reconcile_w = (0.50, 0.40)
    for s in (0, 1):
        mask = SIDE == s
        est = parts[:, mask].sum(axis=1)
        target = np.maximum(anchor[:, s] - (share_est if s == 0 else 0.0), 1.0)
        parts[:, mask] *= np.clip(target / est, 0.55, 1.65)[:, None] ** reconcile_w[s]

    lift, audit = retail_cat4_lift(
        t, c, age, valid, ch_shape[:, 5], reconcile_w[1],
        adj[:, 1], (week[n:, 1] * monthly_event[n:, 1]) * restore[n:, 1],
    )
    return parts, share_est, lift, audit


def b1(t, dates, ledger, gate):
    def inner_totals(sub_t, sub_dates):
        pts, sh, lft, _ = b1_base(sub_t, sub_dates)
        tot = np.column_stack([pts[:, :2].sum(axis=1) + sh, pts[:, 2:].sum(axis=1)])
        return tot, lft

    cal_adj, cal_audit = inner_calibrate(t, dates, inner_totals)
    parts, share_est, lift, retail_audit = b1_base(t, dates)

    p_dir = parts[:, :2].sum(axis=1)
    p_target_dir = np.maximum((p_dir + share_est) * cal_adj[:, 0] - share_est, 1.0)
    parts[:, :2] *= (p_target_dir / p_dir)[:, None]
    parts[:, 2:] *= cal_adj[:, 1:2]

    pred, acc_audit = accounting(t, dates, ledger, parts, lift * float(bool(gate)))
    return pred, dict(
        redeem_break_gate=bool(retail_audit["confirmed"]),
        retail=retail_audit,
        **cal_audit,
        **acc_audit,
    )


def tier_values(t, name):
    return t[[f"{name}_{j}" for j in range(4)]].to_numpy(float)


def tier_base(t, dates):
    """Bottom-up 4-balance-tier turnover + closed-loop tBalance Markov migration."""
    n, h = len(t), len(dates)
    (
        c, week, monthly_event, factors, restore, anchor, adj,
        valid, age, pressure, ordinary, maturity, persist, macro_p, macro_r_imp,
    ) = portfolio_core(t, dates, use_var=True)

    opening = tier_values(t, "yBalance").clip(1.)
    closing = tier_values(t, "tBalance")[-1].clip(1.)

    # Trailing 42 non-June-shock days tBalance-weighted Markov transition matrix (conserves closing wealth).
    mig_df = t[[f"migrate_{j}" for j in range(16)]]
    non_june_shock = ~((t.index >= ref.MATURE) & (t.index.month == 6) & (t.index.day >= 13))
    mig_src = mig_df.loc[non_june_shock] if non_june_shock.sum() >= 21 else mig_df
    mig = mig_src.tail(42).sum().to_numpy(float).reshape(4, 4)
    matrix = (mig + np.eye(4)) / (mig.sum(axis=1, keepdims=True) + 1.0)

    raw_p = tier_values(t, "total_purchase_amt").clip(1.)
    raw_r = tier_values(t, "total_redeem_amt").clip(1.)
    cap_p = tier_values(t, "purchase_cap").clip(1.)
    cap_r = tier_values(t, "redeem_cap").clip(1.)
    raw_all = np.column_stack([raw_p, raw_r])
    cap_all = np.column_stack([cap_p, cap_r])

    side = np.repeat([0, 1], 4)
    # Direct per-tier capped fast DOW (55d) + heavily regularized smooth DOM + holiday contrast;
    # June shock protection on upper wealth tiers (Tiers 2 & 3 Redeem).
    t_shape = component_dow_and_shape(
        t, c, cap_all, side, factors, monthly_event, ordinary, q_protect_cols={6, 7},
        pool_blend=0.32, dom_pen=45.0, hol_pen=12.0,
    )

    # Tier-specific historical June/March de-stressing (data-driven per tier).
    t_press = tier_card_pressure(t, c, cap_p, cap_r, opening, pressure)
    y_raw = raw_all.copy()
    y_raw[:, 4:] = raw_r * t_press

    # Tier-specific stock elasticities: wealthy Tier 3 (>=100k) tracks post-June depletion strongly.
    powers_p = np.array([0.00, 0.12, 0.25, 0.35])
    powers_r = np.array([0.00, 0.25, 0.50, 0.65])
    powers = np.concatenate([powers_p, powers_r])

    rel_hist = np.tile(opening / closing[None, :], (1, 2))
    rates = y_raw / (t_shape[:n] * (rel_hist ** powers[None, :]))

    lv_p = multi_level(rates[:, :4], valid, age, q_shift=0.0, cw=0.25)
    lv_r = multi_level(rates[:, 4:], valid, age, q_shift=-0.025, cw=0.18)
    lv = np.concatenate([lv_p, lv_r])
    static_flows = lv[None, :] * t_shape[n:]

    # Trend-free causal Jensen convexity correction on 4-tier sums (eliminates sum-of-medians bias).
    p_factor = t_shape[:n, :4] * (rel_hist[:, :4] ** powers_p[None, :])
    r_factor = t_shape[:n, 4:] * (rel_hist[:, 4:] ** powers_r[None, :])
    static_flows[:, :4] *= local_jensen_correction(
        y_raw[:, :4], rates[:, :4], p_factor, valid, age, shrink=0.80,
    )
    static_flows[:, 4:] *= local_jensen_correction(
        y_raw[:, 4:], rates[:, 4:], r_factor, valid, age, shrink=0.35,
    )

    # Apply macro funding dynamics to Purchase tiers & workday acceleration impulse to upper Redeem tiers.
    static_flows[:, :4] *= macro_p[:, None]
    static_flows[:, 6:8] *= macro_r_imp[:, None]

    # Tier-specific ex-category4 cooling momentum on upper wealth tiers (Tiers 2 & 3).
    t_cat4 = tier_values(t, "category4")
    decay = np.exp2(-np.arange(1, h + 1) / 21.0)
    for k, coeff in ((2, 0.24), (3, 0.32)):
        r_ex4_k = np.maximum(raw_r[:, k] - t_cat4[:, k], 1.0)
        mom_k = np.log(r_ex4_k[-7:].mean() / r_ex4_k[-28:].mean())
        if mom_k < 0.:
            static_flows[:, 4 + k] *= np.exp(np.clip(coeff * mom_k * maturity, -0.075, 0.0) * decay)

    static_flows[:, :4] *= np.exp(persist[:, 0:1])
    static_flows[:, 4:] *= np.exp(persist[:, 1:2])

    # Closed-loop daily Markov stock migration recursion with physical wealth conservation
    # and damped intra-month exposure feedback (cutoff-date wealth depletion is already at full power).
    stock = closing.copy()
    pieces = np.empty((h, 8), dtype=float)
    openings = np.empty((h, 4), dtype=float)
    max_cons_err = 0.0
    for day_i in range(h):
        openings[day_i] = stock
        rel = np.clip(stock / closing, 0.85, 1.15)
        p_day = static_flows[day_i, :4] * (rel ** (0.35 * powers_p))
        r_day = static_flows[day_i, 4:] * (rel ** (0.35 * powers_r))
        r_day = np.minimum(r_day, stock + p_day)
        pieces[day_i, :4] = p_day
        pieces[day_i, 4:] = r_day
        end_stock = stock + p_day - r_day
        stock = end_stock @ matrix
        max_cons_err = max(max_cons_err, abs(float(stock.sum()) - float(end_stock.sum())))

    # Gentle reconciliation to portfolio cash-flow anchor (preserving 58% pure 4-tier turnover Redeem dynamics).
    sums = pieces.reshape(h, 2, 4).sum(axis=2)
    reconcile_w = np.array([0.50, 0.42])
    pieces *= np.repeat(np.clip(anchor / sums, 0.55, 1.65) ** reconcile_w, 4, axis=1)

    lift, retail_audit = retail_cat4_lift(
        t, c, age, valid, week[:, 1] * monthly_event[:, 1], float(reconcile_w[1]),
        adj[:, 1], (week[n:, 1] * monthly_event[n:, 1]) * restore[n:, 1],
    )
    cat4_shares = t_cat4[-28:].sum(axis=0)
    cat4_shares = (cat4_shares + 1.0) / (cat4_shares.sum() + 4.0)

    return pieces, lift, cat4_shares, dict(
        redeem_break_gate=bool(retail_audit["confirmed"]),
        retail=retail_audit,
        transition=matrix.tolist(),
        closing_fen=closing.tolist(),
        openings_fen=openings.tolist(),
        markov_conservation_max_fen=float(max_cons_err),
    )


def b2(t, dates, gate):
    def inner_totals(sub_t, sub_dates):
        pcs, lft, _, _ = tier_base(sub_t, sub_dates)
        tot = pcs.reshape(len(sub_dates), 2, 4).sum(axis=2)
        return tot, lft

    cal_adj, cal_audit = inner_calibrate(t, dates, inner_totals)
    pieces, lift, cat4_shares, audit = tier_base(t, dates)

    pieces[:, :4] *= cal_adj[:, 0:1]
    pieces[:, 4:] *= cal_adj[:, 1:2]
    if gate:
        pieces[:, 4:] += lift[:, None] * cat4_shares[None, :]

    pred = pieces.reshape(len(dates), 2, 4).sum(axis=2)
    audit.update(**cal_audit, tier_subtotals=pieces.tolist())
    return pred, audit


def result(dates, pred, audit):
    if not np.isfinite(pred).all() or np.any(pred <= 0):
        raise ValueError("Invalid forecast")
    out = pd.DataFrame(np.rint(pred).astype(np.int64), columns=PRED)
    out.insert(0, "report_date", dates)
    out.attrs.update(audit)
    return out


@threadpool_limits.wrap(limits=1)
def r7_b1_6channel_decoupled_accounting(train_df, future_df, cutoff_date, *, ledger=None, gate=True):
    ledger = default_ledger() if ledger is None else ledger
    t, dates = inputs(train_df, future_df, cutoff_date, ledger)
    return result(dates, *b1(t, dates, ledger, gate))


@threadpool_limits.wrap(limits=1)
def r7_b2_tier_turnover_decoupled(train_df, future_df, cutoff_date, *, ledger=None, gate=True):
    ledger = default_ledger() if ledger is None else ledger
    t, dates = inputs(train_df, future_df, cutoff_date, ledger)
    return result(dates, *b2(t, dates, gate))


MODELS = {f.__name__: f for f in (r7_b1_6channel_decoupled_accounting, r7_b2_tier_turnover_decoupled)}
