"""Fixed-origin, decoupled purchase and redemption forecasts. Amounts are in fen."""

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

# Published closure spans and compensating workdays for the competition period.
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
         "post_holiday_return", "normal_weekend"], default="normal_workday")
    c["is_month_start"] = c.dom.le(3)
    c["is_month_end"] = (dates.days_in_month - c.dom) < 3
    c["is_quarter_end_month"] = dates.month.isin([3, 6, 9, 12])
    return c


def calendar(dates, *, future=False):
    # Date is the only required input. In particular, never copy a supplied target.
    c = _calendar().loc[pd.DatetimeIndex(dates)].copy()
    if future:
        c["is_quarter_end_month"] = False
    return c


def archive_table(name, columns):
    with ZipFile(ROOT / "Purchase Redemption Data.zip") as archive:
        entry, = [p for p in archive.namelist() if p.rsplit("/", 1)[-1] == name]
        with archive.open(entry) as source:
            return pd.read_csv(source, usecols=columns, engine="pyarrow")


def gate_signal(t):
    """Round 4 ledger_at_origin, restricted to its two redemption witnesses."""
    if len(t) < 98:
        return False
    values = t[WITNESSES + CAP_WITNESSES].iloc[-98:].to_numpy(float)
    base = values[:84]
    weeks = base.reshape(12, 7, 4).mean(axis=1)
    mu = base.mean(axis=0)
    se = np.maximum.reduce([weeks.std(axis=0, ddof=1), base.std(axis=0)/np.sqrt(7),
                            .028*abs(mu), np.ones(4)])
    z7 = (values[-7:].mean(axis=0)-mu)/(se*np.sqrt(1+1/12))
    z14 = (values[-14:].mean(axis=0)-mu)/(se*np.sqrt(.65+1/12))
    return bool((z7 >= 3).all() and (z14[:2] >= 3).all())


def with_witnesses(t):
    if set(CAP_WITNESSES).issubset(t.columns):
        return t
    rows = archive_table("user_balance_table.csv", ["report_date", *WITNESSES])
    dates = t.index.strftime("%Y%m%d").astype(int)
    rows = rows[rows.report_date.isin(dates)]
    capped = rows[WITNESSES].clip(upper=1_000_000).groupby(rows.report_date).sum()
    capped.index = pd.to_datetime(capped.index.astype(str))
    return t.join(capped.set_axis(CAP_WITNESSES, axis=1), validate="one_to_one")


def smooth_reward(relative):
    err = np.abs(relative)
    linear = np.maximum(1-err/.30, 0.)
    floor = np.exp(-1.8)
    return .45*linear**1.5 + .30*linear**2 + .25*np.maximum(np.exp(-6*err)-floor, 0)/(1-floor)


def ridge(x, y, w, penalty):
    gram = x.T*w
    return np.linalg.solve(gram @ x + np.diag(np.broadcast_to(penalty, x.shape[1])), gram @ y)


def rolling_level(v, use):
    return (pd.DataFrame(v).where(pd.Series(use), axis=0)
            .rolling(29, center=True, min_periods=1).median().ffill().bfill().to_numpy())


def destress(t, c, capped):
    """De-stress observed quarter workdays; old R/P contrasts remove adoption growth."""
    y = capped.copy()
    turn = np.log(y[:, 1]/t.yBalance.to_numpy().clip(1))
    quarter = c.is_quarter_end_month.to_numpy()
    eligible = c.eval_slice.eq("normal_workday").to_numpy()
    pre = eligible & (t.index < MATURE)
    odds = pd.Series(np.log(capped[:, 1]/capped[:, 0]), index=t.index)
    months = odds[pre].groupby(t.index[pre].to_period("M")).median()
    contrasts = [months[m]-.5*(months[m-1]+months[m+1]) for m in months.index
                 if m.month % 3 == 0 and m-1 in months and m+1 in months]
    prior = np.clip(np.median(contrasts), 0., .35) if contrasts else 0.
    mature_quarter = quarter & (t.index >= MATURE)
    peers = eligible & ~quarter & (t.index >= MATURE)
    dow = c.dow.to_numpy()
    for month in np.unique(t.index.month[mature_quarter]):
        block = mature_quarter & (t.index.month == month)
        near = peers & (abs((t.index-t.index[block][len(t.index[block])//2]).days) <= 60)
        ref = np.array([np.median(turn[near & (dow == d)]) if (near & (dow == d)).any()
                        else 0. for d in range(7)])
        for half in (c.dom.le(15).to_numpy(), c.dom.gt(15).to_numpy()):
            use = block & eligible & half & (ref[dow] != 0)
            pressure = prior
            if near.sum() >= 10 and use.any():
                observed = np.clip(np.median(turn[use]-ref[dow[use]]), 0., .75)
                pressure = (observed*use.sum()+4*prior)/(use.sum()+4)
            y[block & c.work.to_numpy() & half, 1] *= np.exp(-pressure)
    return y


def week_path(c, factors, arithmetic):
    path = factors[c.dow].copy()
    average = np.mean if arithmetic else lambda v, axis: np.exp(np.log(v).mean(axis=axis))
    # During a short closure part of the normal weekday ordering survives.
    off = average(factors[5:], axis=0)
    path[c.holiday] = off**.85 * path[c.holiday]**.15
    path[c.makeup | c.post] = average(factors[:5], axis=0)
    return path


def event_factors(x, ratio, weights, weekly, pf):
    """One joint event design, including both the makeup offset and return boost."""
    work = weekly[:5].mean(axis=0)
    off = weekly[5:].mean(axis=0)
    prior = np.ones((x.shape[1], 2))
    # Weekend offices recover part of normal weekday traffic. Some missed
    # business returns on the first working day after a statutory closure.
    prior[3] = (off/work)**.40
    prior[4] = np.clip((work/off)**.50, 1.08, 1.35)
    penalty = (3., 1., 3., 6., 9., 3., 6., 3., 3.)
    hist = x[:len(ratio)]
    if pf:
        factor = prior.copy()
        for _ in range(3):
            for col, mass in enumerate(penalty):
                mask = hist[:, col] > 0
                # Expected arithmetic amount with this factor held at unity.
                expected = np.exp(hist[mask] @ np.log(factor))/factor[col]
                w = weights[mask]
                factor[col] = (w @ ratio[mask]+mass*prior[col])/(w @ expected+mass)
        factor[4] = np.clip(factor[4], 1.025, 1.40)
        coef = np.log(factor)
    else:
        center = np.log(prior)
        coef = center+ridge(hist, np.log(ratio)-hist@center, weights, penalty)
        coef[4] = np.clip(coef[4], .025, .34)
    return np.clip(np.exp(x @ coef), .40, 1.75)


def seasonality(t, c, y, half, arithmetic):
    n = len(t)
    age = (t.index[-1]-t.index).days.to_numpy()
    ordinary = c.eval_slice.str.startswith("normal").to_numpy() & ~c.pre2.to_numpy()
    use = ordinary[:n]
    regime = np.where(t.index >= "2014-04-01", 1., np.where(t.index >= MATURE, .50, .12))
    wd = np.exp2(-age/half)*regime*use
    wm = np.exp2(-age/210)*regime*use
    we = np.exp2(-age/360)
    dom, dow = c.dom.to_numpy()-1, c.dow.to_numpy()
    phase = 2*np.pi*dom/c.index.days_in_month.to_numpy()
    redeem_x = np.column_stack([dom == 0, dom <= 1, np.clip((dom-22)/7, 0, 1), dom >= 27,
                                np.sin(phase), np.cos(phase), np.sin(2*phase), np.cos(2*phase)])
    purchase_x = np.column_stack([c.exact, c.shift_pre, c.shift_post, dom <= 1, dom >= 27])
    weekend = dow >= 5
    event_x = np.column_stack([c.holiday & c.holiday_len.lt(7), c.holiday_len.ge(7), c.holiday & ~weekend,
                               c.makeup, c.post, c.pre1, c.long1, c.pre2, c.long2]).astype(float)
    # The pre-Spring-Festival makeup is a migration outlier for the pooled offset.
    we[(c.index[:n].month == 1) & c.makeup.to_numpy()[:n]] = 0.
    # Give each historical closure one block of evidence. Sparse old day types
    # borrow the contemporary weekend/workday level through their ridge prior.
    we *= np.where(t.index >= MATURE, 1., .55)
    we /= np.maximum(1., c.holiday_len.to_numpy()[:n])
    role = np.where(ordinary, 1., .25)
    role[c.pre1] = 0.
    month = np.ones((len(c), 2))
    event = np.ones_like(month)
    week = np.ones_like(month)
    local = rolling_level(y, use)
    level = local.copy()
    pf = arithmetic
    link = (lambda r: r-1.) if pf else np.log
    inv = (lambda v: 1.+v) if pf else np.exp
    for _ in range(4):
        # PF averages actual amounts over their fitted exposure. EB averages log residuals.
        exposure = level*month[:n]*event[:n]
        ratio = np.clip(y/exposure, .30, 2.6)
        factors = []
        for d in range(7):
            w = wd*(dow[:n] == d)
            if pf:
                f = (w @ (ratio*exposure))/(w @ exposure).clip(1)
            else:
                f = np.exp(w @ np.log(ratio)/max(w.sum(), 1.e-9))
            factors.append(f)
        factors = np.array(factors)
        # Both flows follow the same business week. Borrow part of the paired
        # weekday contrast before estimating their separate monthly effects.
        shared = np.sqrt(factors.prod(axis=1))[:, None]
        factors = .60*factors+.40*shared if pf else factors**.60*shared**.40
        for group in (slice(0, 5), slice(5, 7)):
            peers = np.mean(factors[group], axis=0)
            factors[group] = .78*factors[group]+.22*peers
        factors /= np.exp(np.log(factors).mean(axis=0))
        week = week_path(c, factors, pf)
        exposure = level*week[:n]
        r = np.clip(y/exposure, .40, 1.90)
        for side, x in enumerate((purchase_x, redeem_x)):
            weight = wm*exposure[:, side]/np.average(exposure[:, side], weights=wm) if pf else wm
            xc = x - np.average(x[:n], axis=0, weights=weight)
            coef = ridge(xc[:n], link(r[:, side]), weight, 4. if side else 3.)
            smooth = xc @ coef
            if side == 0:
                base = inv(smooth[:n])
                resid = link(np.clip(r[:, 0]/base, .55, 1.65))
                sw = weight*base if pf else weight
                mass = np.bincount(dom[:n], weights=sw, minlength=31)
                total = np.bincount(dom[:n], weights=sw*resid, minlength=31)
                kernel = [.23, .54, .23]
                prior = np.convolve(total, kernel, "same")/(np.convolve(mass, kernel, "same")+1)
                exact = (total+2.*prior)/(mass+2.)
                effect = inv(smooth)*inv(exact[dom])
            else:
                effect = inv(smooth)
            atten = role if side == 0 else np.where(c.holiday, .30, 1.)
            month[:, side] = np.clip(effect, .65, 1.50)**(.78*atten)
        er = np.clip(y/(level*week[:n]*month[:n]), .30, 2.25)
        event = event_factors(event_x, er, we, factors, pf)
        event[c.pre1, 0] = np.minimum(event[c.pre1, 0], .88)
        event[c.pre1, 1] = np.maximum(event[c.pre1, 1], .94)
        event[c.pre2, 0] = np.maximum(event[c.pre2, 0], 1.)
        level = .45*rolling_level(y/(week[:n]*month[:n]), use)+.55*local
    return week, month*event, factors, ordinary


def whale(t, c, use):
    n = len(t)
    ratio = t[TARGETS].to_numpy()/t[CAPS].to_numpy()
    valid = use[:n] & (t.index >= max(t.index[-1]-84*DAY, MATURE))
    if not valid.any():
        valid = use[:n]
    def typical(mask):
        r = ratio[mask]
        return .65*np.median(r, axis=0)+.35*np.clip(r, *np.quantile(r, [.10, .90], axis=0)).mean(axis=0)
    pooled = typical(valid)
    path = np.tile(pooled, (len(c), 1))
    for flag in (c.work.to_numpy(), ~c.work.to_numpy()):
        take = valid & flag[:n]
        if take.any():
            path[flag] = (take.sum()*typical(take)+4*pooled)/(take.sum()+4)
    for day in range(7):
        flag = c.dow.eq(day).to_numpy() & use
        take = valid & flag[:n]
        if take.any():
            path[flag] += take.sum()/(take.sum()+5)*(typical(take)-path[flag])
    return path


def levels(values, age, valid, pf):
    # A small winsorized-mean component makes the central estimate less sensitive
    # to the exact rank of one day in the shortest window.
    estimates = []
    for days in WINDOWS:
        block = values[valid & (age < days)]
        if not len(block):
            block = values[valid][-days:]
        quant = np.quantile(block, QUANTILES, axis=0)
        center = np.clip(block, *np.quantile(block, [.12, .88], axis=0)).mean(axis=0)
        estimates.append(.75*quant+.25*center)
    blend = np.average(estimates, weights=MASSES, axis=0)
    return blend if pf else np.exp(blend)


def macro_path(t, h):
    def change(col, lag):
        a = t[col].dropna().to_numpy()
        if len(a) < lag+7:
            return 0.
        return np.median(a[-7:])/max(np.median(a[-lag-7:-lag]), 1.e-8)-1.
    drop = np.clip(-change("mfd_7daily_yield", 30), -.20, .20)
    active = np.clip(change("active_users", 28), -.15, .15)
    stock = np.clip(change("yBalance", 21), -.15, .15)
    rates = t.Interest_1_M.dropna().tail(63)
    excess = (rates.tail(7).mean()/rates.median()-1) if len(rates) else 0.
    delta = np.array([-.22*drop+.15*active, .15*drop+.08*np.clip(excess, -.3, .3)+.16*stock])
    return 1+np.exp2(-np.arange(1, h+1)[:, None]/35)*np.clip(delta, -.035, .035)


def candidates(t, future, kind, half, state=None):
    pf = kind == "pf"
    n, h = len(t), len(future)
    c = pd.concat([calendar(t.index), calendar(future, future=True)])
    cap = t[CAPS].to_numpy(float)
    y = destress(t, c.iloc[:n], cap)
    # Historical quarter pressure is a level adjustment. Using adjusted amounts
    # for weekly estimation would spuriously raise ordinary weekend factors.
    week, monthly_event, factors, ordinary = seasonality(t, c, cap, half, pf)
    filtered = None
    if state is not None:
        week, filtered = state(t, c, cap, monthly_event, factors, ordinary)
        filtered[1] *= np.median(y[-14:, 1]/cap[-14:, 1])
    shape = week*monthly_event
    restore = whale(t, c, ordinary)
    age = (t.index[-1]-t.index).days.to_numpy()
    valid = ordinary[:n] & (t.index >= MATURE)
    if not valid.any():
        valid = ordinary[:n]
    raw = t[TARGETS].to_numpy()
    innovation = np.clip(raw/cap/restore[:n], .70, 1.35)
    adj = y/shape[:n]*innovation
    adj[:, 1] *= np.clip(t.tBalance.iat[-1]/t.yBalance.to_numpy().clip(1), .5, 2.)**.40
    link = (lambda v: v) if pf else np.log
    lv = levels(link(adj), age, valid, pf)
    if filtered is not None:
        lv = lv**.85 * filtered**.15
    projection = shape[n:]*restore[n:]
    pred = lv[:, None, :]*projection
    # Reconcile direct funding with independently measured net subscriptions.
    # Dampen the net-flow estimate beyond the observed week.
    net = t.total_purchase_amt.to_numpy() - t.total_redeem_amt.to_numpy()*y[:, 1]/cap[:, 1]
    net_est = np.average([net[-k:].mean() for k in (7, 21, 35)], weights=(.50, .33, .17))
    net_est *= 14*(-np.expm1(-h/14))/h
    recent = adj[valid & (age < 14), 0]
    previous = adj[valid & (age >= 14) & (age < 42), 0]
    if len(recent) >= 4 and len(previous) >= 4:
        trend = np.clip(np.median(recent)/np.median(previous), .72, 1.32)
        pred[:, :, 0] *= trend**.50
    mean = pred.mean(axis=1)
    # Smooth the cash-flow anchor across a second timescale. All four windows
    # (including the latest fortnight) still enter both direct flow levels.
    cash_days = (age >= 14) & (age < 60) & valid
    older = np.median(adj[cash_days, 1]) if cash_days.any() else lv[1, 1]
    cash_r = np.sqrt(mean[:, 1]*older*projection[:, 1].mean())
    p_cash = np.clip((cash_r+net_est)/mean[:, 0], .63, 1.45)
    pred[:, :, 0] *= p_cash[:, None]**.48
    # An accelerating change in settled balances moves the funding and redemption
    # sides in opposite directions. Apply it to ordinary banking days only.
    stock = t.tBalance.to_numpy()
    last, mid, old = stock[-7:].mean(), stock[-21:-14].mean(), stock[-49:-42].mean()
    acceleration = np.log(last/mid)-.5*np.log(mid/old)
    maturity = np.clip(((t.index[-1]-MATURE).days-28)/35, 0., 1.)
    impulse = np.clip(acceleration, -.09, .09)*maturity
    work = c.eval_slice.iloc[n:].eq("normal_workday").to_numpy()[:, None]
    pred *= np.exp(work*impulse*np.array([1., -.55]))
    if pf:
        pred *= macro_path(t, h)
    # Reprice the same multi-window estimator with and without the recent excess.
    # The observed fortnight remains in both fits. Remove its absorbed part before
    # projecting the remaining retail step.
    retention = np.select([c.holiday, c.work], [.73, 1.], default=.90)
    lift = np.zeros((len(QUANTILES), h))
    if gate_signal(t):
        retail = t.category4.to_numpy()/retention[:n]
        baseline = retail[-98:-14].mean()
        # Attribute only the category4 step to this channel. Wallet movements
        # already enter the observed overall level as a separate component.
        gross = max(0., retail[-7:].mean()-baseline)
        absorbed_days = np.maximum(0., retail-baseline)*(age < 14)*retention[:n]
        clean = adj.copy()
        clean[:, 1] *= np.clip(1-absorbed_days/t.total_redeem_amt.to_numpy(), .3, 1)
        embedded = (levels(link(adj), age, valid, pf) - levels(link(clean), age, valid, pf))[:, 1]
        embedded *= np.mean(projection[:, 1]/retention[n:])
        remainder = np.clip(.80*(gross-embedded), 0., .07*t.total_redeem_amt.tail(56).mean())
        lift = remainder[:, None]*retention[n:]
    return pred, lift


def calibrated(t, dates, kind, state):
    halves = HALVES if kind == "eb" else (55.,)
    utility = np.zeros((len(halves), len(QUANTILES), 2))
    origins, residuals = [], []
    for end in pd.date_range(INNER_START, t.index[-1]-14*DAY, freq="14D"):
        # Disjoint, fully settled fortnights. Issue a full calendar-month forecast
        # at every inner origin so its cash-flow damping matches the outer horizon.
        val = t.loc[end+DAY:end+14*DAY]
        if len(val) != 14 or end not in t.index:
            continue
        origins.append(end.date().isoformat())
        for i, half in enumerate(halves):
            future = pd.date_range(end+DAY, periods=30)
            pred, lift = candidates(t.loc[:end], future, kind, half, state)
            pred[:, :, 1] += lift
            ratio = pred[:, :len(val)]/val[TARGETS].to_numpy()
            utility[i] += smooth_reward(ratio-1).mean(axis=1)
            if half == 55.:
                residuals.append(pd.DataFrame(ratio[1], index=val.index))
    # Finite evidence gently shifts mass around a neutral median and a 55-day DOW.
    prior_h = np.array([.25, .50, .25]) if len(halves) == 3 else np.ones(1)
    prior = prior_h[:, None]*np.array([.22, .56, .22])
    weight = prior[:, :, None]*np.exp((utility-utility.max(axis=(0, 1)))*18/(len(origins)+2))
    weight /= weight.sum(axis=(0, 1))
    base, add = np.zeros((len(dates), 2)), np.zeros(len(dates))
    for w, half in zip(weight, halves, strict=True):
        pred, lift = candidates(t, dates, kind, half, state)
        base += np.sum(pred*w[:, None, :], axis=0)
        add += w[:, 1] @ lift
    adjustment = np.ones_like(base)
    if residuals:
        ratios = pd.concat(residuals)
        # Only settled forecasts inform the target level and the weekday adjustment.
        # The latter uses within-fortnight ratios to avoid learning a level shift twice.
        grid = np.linspace(-.060, .060, 25)
        observed = ratios.to_numpy()
        def posterior(sample, prior):
            utility = smooth_reward(np.exp(grid[:, None, None])*sample-1).sum(axis=1)
            utility -= prior*(grid[:, None]/.06)**2
            prob = np.exp(2*(utility-utility.max(axis=0)))
            return np.exp(grid @ prob/prob.sum(axis=0))
        global_scale = posterior(observed, 1.5)
        centered = np.concatenate([x.to_numpy()/x.median().to_numpy() for x in residuals])
        hc, fc = calendar(ratios.index), calendar(dates, future=True)
        offset = np.ones((7, 2))
        for dow in range(7):
            use = hc.dow.eq(dow) & hc.eval_slice.str.startswith("normal")
            if use.any():
                offset[dow] = posterior(centered[use], .65)
        offset /= np.exp(np.log(offset).mean(axis=0))
        adjustment *= global_scale**.35
        normal = fc.eval_slice.str.startswith("normal")
        adjustment[normal] *= offset[fc.dow[normal]]**.50
        base *= adjustment
    return base, add, dict(inner_origins=origins, dow_half_days=list(halves),
                           quantiles=list(QUANTILES), weights=weight.tolist(),
                           calibration_mean=adjustment.mean(axis=0).tolist())


@threadpool_limits.wrap(limits=1)
def forecast(train_df, future_df, cutoff_date, kind, state=None, *, gate=True):
    cutoff = pd.Timestamp(cutoff_date)
    date = pd.to_datetime(train_df.report_date)
    prefix = date <= cutoff
    t = train_df.loc[prefix].set_index(date[prefix]).sort_index()
    dates = pd.DatetimeIndex(pd.to_datetime(future_df.report_date))
    if (not len(t) or t.index[-1] != cutoff or not t.index.is_unique or
            not t.index.equals(pd.date_range(t.index[0], cutoff)) or
            dates.empty or not dates.equals(pd.date_range(cutoff+DAY, periods=len(dates)))):
        raise ValueError("Expected consecutive daily history and a fixed-origin future calendar")
    t = with_witnesses(t)
    base, add, audit = calibrated(t, dates, kind, state)
    if gate:
        base[:, 1] += add
    result = pd.DataFrame(base, columns=PRED)
    result.insert(0, "report_date", dates)
    result.attrs.update(audit, redeem_break_gate=gate_signal(t))
    return result


def r6_a1_decoupled_eb_cn(train_df, future_df, cutoff_date):
    return forecast(train_df, future_df, cutoff_date, "eb")


def r6_a2_decoupled_pf_macro_cn(train_df, future_df, cutoff_date):
    return forecast(train_df, future_df, cutoff_date, "pf")


MODELS = {fn.__name__: fn for fn in (r6_a1_decoupled_eb_cn, r6_a2_decoupled_pf_macro_cn)}
