"""Round 3B. All amounts and additive corrections are in fen.

Each Binding belongs to one immutable panel. Public functions construct a fresh
binding. Prior-origin fits, including tree labels, use the same calendar filter
as the outer forecast. Candidate order breaks ties when a signal has no support.
"""
from dataclasses import dataclass, replace
from itertools import product

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.calendar_cn import CALENDAR_COLUMNS
from src.cv import PREDICTIONS
from src.data import TARGETS
from src.metrics import score_exp, score_lin, score_pow15
from src.models import family_c_stat_ts as ts
from src.models import r2_surgical_noqend as surgical
from src.models import wave35_champions as w35
from src.models import wave35_gbdt_comp as trees
from src.models import wave3_adaptive_dow as w3

IDS = {"a1": "r3_a1_pf_holiday_regime_pow15", "a2": "r3_a2_surgical_w35_pow15_break",
       "c1": "r3_c1_sarimax_cat4_break_pow15", "d1": "r3_d1_gbdt_cat4_pow15_bag"}
FAMILIES = dict(a1="r3_pf_holiday", a2="r3_surgical_break",
                c1="r3_sarimax_break", d1="r3_gbdt_break")
DAY = pd.Timedelta(days=1)
CATS = ["category1", "category2", "category3", "category4"]
MICRO = ("cat4_ratio_14_60", "cat4_zscore_7_60", "consume_share_14d", "tftobal_ratio_14_60",
         "tier1_bal_growth_30d", "active_users_growth_30d", "new_users_ratio_14_60",
         "p_turn_14d", "r_turn_14d", "yield_drop_30d", "shibor_1m_excess")


def focus(pred, truth):
    error = np.abs(pred / truth - 1.)
    return 30 * (.50 * score_pow15(error) + .25 * score_lin(error) + .25 * score_exp(error))


def calendar(frame):
    return frame.loc[:, CALENDAR_COLUMNS].assign(is_quarter_end_month=False).reset_index(drop=True)


def _ew(x, span):
    return x.ewm(span=span, adjust=True).mean()


def _z(x):
    weekly = x.rolling(7).mean()
    ref = weekly.iloc[-67:-7]
    center = ref.median()
    sigma = max(1.4826 * (ref - center).abs().median(), .035 * abs(center), 1e-8)
    return float((weekly.iat[-1] - center) / sigma)


def _ramp(x):
    t = np.clip(x, 0., 1.)
    return t * t * (3 - 2*t)


class Signal:
    def __init__(self, train):
        self.train = train
        per_user = train[[*CATS, "consume_amt", "consume_users"]].div(train.active_users, axis=0)
        self.z = {c: _z(per_user[c]) for c in per_user}
        joint = min(self.z["category4"], self.z["consume_amt"])
        breadth = min(max(self.z["category1"], self.z["category2"]), self.z["consume_users"])
        self.gate = float(_ramp((joint - 2.5) / 2) * _ramp(breadth))
        self.steps = {}

    def step(self, span):
        """Fast cutoff estimate versus 60-day EWMA before the recent week.

        A falling transfer-to-balance flow offsets consumption growth. New-user
        volume is priced at the historical ticket of a newly arrived user.
        """
        if span not in self.steps:
            t = self.train
            x = t[["consume_amt", "tftobal_amt", "purchase_bal_amt", "new_users", "active_users"]]
            fast, ref = _ew(x, span).iloc[-1], _ew(x, 60).iloc[-8]
            delta = fast - ref
            other_p = (t.total_purchase_amt - t.purchase_bal_amt - t.new_users_purchase).tail(31).mean()
            ticket = t.new_users_purchase.tail(60).sum() / max(t.new_users.tail(60).sum(), 1.)
            p = (delta.purchase_bal_amt + other_p * delta.active_users / ref.active_users
                 + delta.new_users * ticket)
            self.steps[span] = np.array([p, delta.consume_amt + delta.tftobal_amt])
        return self.steps[span]

    def features(self):
        t = self.train
        a, b, prior = t.iloc[-14:], t.iloc[-60:], t.iloc[-37:-30]
        ratio = lambda col: a[col].mean() / max(b[col].mean(), 1.)
        growth = lambda col: t[col].tail(7).mean() / max(prior[col].mean(), 1.) - 1.
        return dict(zip(MICRO, (ratio("category4"), _z(t.category4),
                                a.consume_amt.sum()/a.total_redeem_amt.sum(), ratio("tftobal_amt"),
                                growth("tier1_bal"), growth("active_users"), ratio("new_users"),
                                a.total_purchase_amt.sum()/a.yBalance.sum(),
                                a.total_redeem_amt.sum()/a.yBalance.sum(),
                                prior.mfd_7daily_yield.mean()-t.mfd_7daily_yield.tail(7).mean(),
                                t.Interest_1_M.tail(7).mean()-t.Interest_1_M.iloc[-90:-7].median())))


def _events(cal):
    return np.select([cal.is_statutory_holiday, cal.is_makeup_workday, cal.is_pre_long_holiday_1,
                      cal.is_pre_long_holiday_2, cal.is_pre_holiday_workday_1,
                      cal.is_post_holiday_workday_1, cal.is_post_holiday_workday_2],
                     ["holiday", "makeup", "long_eve", "long_eve2", "eve", "return", "return2"],
                     default="ordinary")


class Periodic:
    """Multiplicative DOW x shrunk DOM, fitted separately to five cash flows."""
    def __init__(self, t, future, half):
        n = len(t)
        c = pd.concat([t[list(CALENDAR_COLUMNS)], future], ignore_index=True)
        self.future = future
        self.signal = Signal(t)
        # One pseudo-closure at the ordinary-day scale prevents seven holiday
        # days of one long closure from masquerading as independent evidence.
        self.closures = int(t.is_holiday_last_day.sum())
        age = np.arange(n-1, -1, -1)
        self.x = x = np.column_stack((t.total_purchase_amt-t.purchase_bal_amt, t.purchase_bal_amt,
                                      t.total_redeem_amt-t.consume_amt-t.tftobal_amt,
                                      t.tftobal_amt, t.consume_amt)).clip(1.)
        events = _events(c)
        plain = events[:n] == "ordinary"
        dow, dom = c.dow.to_numpy(), c.dom.to_numpy()
        ordinary_work = plain & (dow[:n] < 5)
        work_rows = pd.Series(ordinary_work)
        local = pd.DataFrame(x).where(work_rows, axis=0).rolling(
            29, center=True, min_periods=2).median().ffill().bfill().to_numpy()
        rel = (x/local).clip(.15, 3.)
        weights = np.exp2(-age/half) * plain
        weekday = np.array([np.average(rel[(dow[:n] == d) & plain], axis=0,
                                        weights=weights[(dow[:n] == d) & plain]) for d in range(7)])
        weekday /= weekday[:5].mean(axis=0)
        shape = weekday[dow].copy()
        # Fit DOM on detrended ordinary days. Downweight historical months with
        # a large within-month purchase drawdown (including the March crash).
        monthly = t.report_date.dt.to_period("M")
        p = pd.Series(local[:, :2].sum(axis=1))
        drawdown = p.groupby(monthly).transform("last") / p.groupby(monthly).transform("first")
        dom_mass = weights * np.exp(-8 * np.maximum(0., .91-drawdown.to_numpy()))
        adj = (rel/shape[:n]).clip(.45, 1.8)
        terms = []
        for d in range(1, 32):
            kernel = np.maximum(0., 1 - np.abs(dom[:n]-d)/2)
            wt = dom_mass * kernel
            terms.append((wt @ adj + 4.) / (wt.sum() + 4.))
        shape *= np.asarray(terms)[dom-1]
        # Sparse holiday analogues borrow from comparable calendar types.
        # Use contemporaneous prior workdays to price historical event ratios.
        prior = pd.DataFrame(x).where(work_rows, axis=0).shift().rolling(
            28, min_periods=5).median().to_numpy()
        valid = np.isfinite(prior).all(axis=1)
        ratios = (x / np.where(np.isfinite(prior), prior, 1.)).clip(.12, 3.)
        recency = np.exp2(-age/210)
        for key in np.unique(events[events != "ordinary"]):
            mask = events == key
            rows = mask[:n] & valid
            for i in np.flatnonzero(mask):
                if key == "holiday":
                    prior_shape = weekday[5:].mean(axis=0)
                    match = (c.holiday_name.iloc[:n].to_numpy() == c.holiday_name.iat[i])
                    pos = (c.holiday_day_idx.iloc[:n].to_numpy() == c.holiday_day_idx.iat[i])
                    duration = c.holiday_len.iloc[:n].to_numpy() == c.holiday_len.iat[i]
                    wt = recency * rows * duration * (1 + match + .5*pos)
                else:
                    prior_shape = (weekday[dow[i]] + weekday[:5].mean(axis=0))/2
                    wt = recency * rows
                shape[i] = (wt @ ratios + 3 * prior_shape) / (wt.sum() + 3)
        self.shape = shape[n:]
        self.adjusted = x/shape[:n]
        self.base = self.adjusted[-31:].mean(axis=0)
        self.fast = self.adjusted[-14:].mean(axis=0)
        # Current weekend/Friday retention, measured relative to same-window
        # Mon-Thu ordinary workdays. A short closure borrows the weekend change.
        self.retention = np.ones_like(self.shape)
        recent = (age < 14) & plain
        peers = recent & (dow[:n] < 4)
        for hist, ahead in ((dow[:n] >= 5, (future.is_weekend & ~future.is_workday)
                                      | future.is_statutory_holiday),
                            (dow[:n] == 4, (future.dow == 4) & ~future.is_statutory_holiday)):
            sample = recent & hist
            if sample.sum() >= 2 and peers.sum() >= 3:
                ratio = self.adjusted[sample].mean(axis=0) / self.adjusted[peers].mean(axis=0)
                self.retention[ahead] = np.exp(np.log(ratio).clip(-.30,.30)*sample.sum()/(sample.sum()+3))
        # Estimate how much a weekend change transfers to a statutory holiday.
        # Each completed closure contributes one observation, independently of
        # its length. The cutoff's holiday never contributes an outcome.
        for length in future.loc[future.is_statutory_holiday, "holiday_len"].unique():
            xx, yy = [], []
            for i in np.flatnonzero(t.is_holiday_first_day & t.holiday_len.eq(length)):
                if i < 28 or i+length > n:
                    continue
                pre = np.arange(i-28,i)
                we = pre[plain[pre] & (dow[pre]>=5)]
                wd = pre[plain[pre] & (dow[pre]<5)]
                if len(we)>=2 and len(wd)>=5:
                    xx.append(np.log(rel[we].mean(axis=0)/rel[wd].mean(axis=0)))
                    yy.append(np.log(ratios[i:i+length].mean(axis=0)))
            beta = .5
            if len(xx)>=2:
                centered = np.asarray(xx)-np.mean(xx,axis=0)
                cov = (centered*(np.asarray(yy)-np.mean(yy,axis=0))).sum(axis=0)
                beta = np.clip((cov+.02)/(np.square(centered).sum(axis=0)+.04),0.,1.)
            self.retention[future.holiday_len.eq(length)] **= beta
        self.drift = np.clip(np.log(t.active_users.tail(7).mean()/t.active_users.iloc[-37:-30].mean()),
                             -.10, .10) * np.minimum(np.arange(1, len(future)+1)/30, 1.)

    def forecast(self, span, weight, calm):
        base = self.shape*(self.base+calm*(self.fast-self.base))
        gate = self.signal.gate
        # A continuing rise within the latest fortnight provides a causal
        # slope. Compare complete weeks to avoid confounding DOW with level.
        last_week = self.adjusted[-7:].mean(axis=0)
        weekly_trend = (last_week-self.fast).clip(-.15*self.fast, .15*self.fast)
        level = self.base + weight*(self.fast-self.base) + weekly_trend
        level[4] = _ew(pd.Series(self.adjusted[:,4]), span).iat[-1]
        # Funded-balance growth is already in the faster component level.
        # Carry only the remaining user/ticket step into the PF projection.
        extra_p = self.signal.step(span)[0] - (level[1]-self.base[1])
        fast = self.shape*level*self.retention-base
        base[:, :2] *= 1+.25*self.drift[:,None]
        fast[:, :2] += (.5*base[:, :2] * self.drift[:, None] + extra_p
                         * self.shape[:, :2] * self.base[:2]/self.base[:2].sum()) * .5
        def totals(parts):
            return np.column_stack([parts[:, :2].sum(axis=1), parts[:, 2:].sum(axis=1)])
        return totals(base), gate*totals(fast)


@dataclass
class Menu:
    names: list
    base: np.ndarray
    delta: np.ndarray

    def chosen(self, choices, enabled):
        sides = [self.base[j, :, s] + (self.delta[j, :, s] if enabled else 0.)
                 for s, j in enumerate(choices)]
        return np.column_stack(sides).clip(1.)


def _menu(rows):
    names, base, delta = zip(*rows)
    return Menu(list(names), np.stack(base), np.stack(delta))


def _retention(f, weekend, holiday):
    return np.select([f.is_statutory_holiday, f.is_workday], [holiday, 1.], default=weekend)


def _native_origin(t, f):
    o, factors, _ = w35._setup(t, f, t.report_date.iat[-1])
    eligible = o.mature[:o.n] & o.ordinary[:o.n]
    if o.mature[:o.n].sum() < 14 or len(np.unique(o.dow[:o.n][eligible])) < 7:
        # A just-started historical regime has too few complete weekday cycles
        # to estimate seven cohort contrasts or fit seasonal AR innovations.
        o.mature = (o.cal.report_date > t.report_date.iat[-1]-56*DAY).to_numpy()
    return o, factors


def _tier_native(t, f, ledger):
    o, factors = _native_origin(t,f)
    return o, factors, w35._cohorts(o, ledger, False)


def _core_sarimax(t, f, o, level_span):
    core = np.maximum(1., (t.total_redeem_amt-t.consume_amt).to_numpy())
    logs = np.log(core)
    x, xf, _, level = ts._calendar_prior(t, f, logs, "sarimax")
    premium = o.premium(np.column_stack((np.log(t.total_purchase_amt), logs)))
    x = x + o.quarter[:o.n]*premium
    use = o.mature[:o.n]
    y = ts._clean(logs[use], (x+level)[use])
    smooth = _ew(pd.Series(y-x[use]), level_span).to_numpy()
    ar = ts._sarimax(y-np.r_[smooth[0], smooth[:-1]], x[use], xf, True, {})
    return np.exp(smooth[-1]+ar)


def _blocks(t):
    """Four disjoint settled blocks, with a half-month at mid-month cutoffs."""
    cutoff = t.report_date.iat[-1]
    first = t.report_date.iat[0] + 120*DAY
    starts = pd.date_range(first, cutoff, freq="MS")
    blocks = []
    for start in starts:
        end = start + pd.offsets.MonthEnd(0)
        if end > cutoff:
            end = start + 14*DAY
        if end <= cutoff:
            blocks.append((start-DAY, end))
    return blocks[-4:]


def _break_blocks(t):
    """Disjoint settled challenges, including a new transition in the final week."""
    edges = (28, 21, 14, 7, 4, 2, 1, 0)
    for days, next_days in zip(edges, edges[1:]):
        n = len(t)-days
        if n >= 100 and Signal(t.iloc[:n]).gate > 0:
            yield t.report_date.iat[n-1], t.report_date.iat[len(t)-next_days-1]


class Binding:
    def __init__(self, kind, ledger=None):
        if kind not in IDS:
            raise ValueError(f"Unknown Round 3B model {kind}")
        self.kind, self.ledger = kind, ledger
        if kind == "a2" and self.ledger is None:
            self.ledger = surgical._input_ledgers("tier")
        self.menus, self.choices, self.tier_history = {}, {}, {}
        self.tree_paths, self.tree_labels = {}, {}
        self.tree_evidence = {}
        self.anchor = Binding("a1") if kind == "d1" else None

    def _tier(self, t, f, signal):
        o, factors, native = _tier_native(t, f, self.ledger)
        cfg = w35.CANDIDATES["tier"][w35.SELECTED["tier"]]
        batches = []
        for origin, n, known in w3._settled_blocks(o):
            key = (origin, len(known))
            if key not in self.tier_history:
                inner, mult, fit = _tier_native(t.iloc[:n], calendar(known), self.ledger)
                self.tier_history[key] = fit(cfg, np.zeros(len(known)), mult)[PREDICTIONS].to_numpy()
            batches.append((origin, known, {cfg: self.tier_history[key]}))
        feedback = w3._feedback(o, cfg, batches)
        late, _ = surgical._calendar_signals(o, f)
        late = late * f.eval_slice.isin(w3.ORDINARY).to_numpy()
        retention = _retention(f, .88, .72)
        # Preserve the empirically higher retention of balance-funded weekend purchases.
        normal = t[t.eval_slice.isin(w3.ORDINARY)].tail(60)
        bal = normal.groupby(normal.is_weekend).purchase_bal_amt.mean()
        recent = t.tail(14)
        fast_bal = recent[recent.eval_slice.isin(w3.ORDINARY)].groupby("is_weekend").purchase_bal_amt.mean()
        typical = bal[True]/bal[False]
        retention_p = typical + signal.gate*(fast_bal.get(True,bal[True])/fast_bal.get(False,bal[False])-typical)
        p_ret = _retention(f, np.clip(retention_p, .45, 1.1), .72)
        ret = np.column_stack([p_ret, retention])
        rows = []
        backbone = native(cfg, feedback, factors)[PREDICTIONS].to_numpy()
        for qp, qr in ((.51, .45), (.53, .48), (.55, .50)):
            path = backbone if (qp,qr)==(cfg.q_purchase,cfg.q_redeem) else native(
                replace(cfg, q_purchase=qp, q_redeem=qr), feedback, factors)[PREDICTIONS].to_numpy()
            for damp, scale, span in product((.5, 0., 1.), (1., 1.02, .985), (7, 5, 10)):
                calibrated = path * scale
                calibrated[:, 0] *= np.exp(late*damp)
                # The native whale/yield calibration is the calm-regime model.
                # Only reprice its scale and quantiles as evidence accumulates.
                base = backbone + signal.gate*(calibrated-backbone)
                rows.append((dict(q_P=qp, q_R=qr, late_dom=damp, scale=scale, span=span),
                             base, ret * signal.step(span) * signal.gate))
        return _menu(rows)

    def _state(self, t, f, signal):
        o, factors = _native_origin(t,f)
        cfg = replace(w35.CANDIDATES["sarimax"][w35.SELECTED["sarimax"]], half_life=56)
        parent = w35._sarimax(o)(cfg, np.zeros(len(f)), factors)[PREDICTIONS].to_numpy()
        pf = Periodic(t, f, 42)
        retail = pf.base[-1]*pf.shape[:, -1]
        rare = f.eval_slice.isin(["statutory_holiday", "pre_holiday_workday"]).to_numpy()
        # Rare-day core is the C2/R2_S4 total less the predicted slow retail
        # component. Adding back fast retail preserves the calm event forecast.
        ret = _retention(f, .87, .71)
        history_ret = _retention(t, .87, .71)
        # Include any unclassified consumption so the four-category sum
        # reconciles exactly at the observed cutoff.
        parts = t[CATS].assign(unclassified=t.consume_amt-t[CATS].sum(axis=1)).div(history_ret, axis=0)
        evidence = np.array([_ramp(abs(signal.z[c])/2.5) for c in CATS] + [0.])
        slow = parts.tail(31).mean().to_numpy()
        rows = []
        for core_span in (35, 21):
            core = _core_sarimax(t, f, o, core_span)
            base = np.column_stack([parent[:, 0], core+retail])
            base[rare] = parent[rare]
            for span, scale, mix in product((7, 5, 10), (1., .975, 1.025), (1., .75)):
                fast = _ew(parts, span).iloc[-1].to_numpy()
                retail_step = (fast-slow) @ evidence
                delta = np.column_stack([signal.step(span)[0]*ret, retail_step*ret])
                shape = base.copy()
                shape[~rare] *= scale
                rows.append((dict(span=span, core_span=core_span, scale=scale, retail_weight=mix),
                             shape, signal.gate*mix*delta))
        return _menu(rows)

    def menu(self, t, f):
        key = (t.report_date.iat[-1], len(f))
        if key not in self.menus:
            if self.kind == "a1":
                rows = []
                for half in (42, 70):
                    pf = Periodic(t, f, half)
                    for span, weight, calm in product((7, 5, 10), (.75, 1.), (.20,.35)):
                        base, step = pf.forecast(span, weight, calm)
                        for scale, pool in product((.96, .94, .985, 1.), (True,False)):
                            event_scale = (pf.closures+scale)/(pf.closures+1)
                            factor = np.where(f.is_statutory_holiday & (not pool),event_scale,scale)[:,None]
                            rows.append((dict(half=half, span=span, fast_weight=weight, calm_weight=calm,
                                              scale=scale, pool_holiday_scale=pool), base*factor, step*factor))
                menu = _menu(rows)
            elif self.kind == "a2":
                menu = self._tier(t, f, Signal(t))
            else:
                menu = self._state(t, f, Signal(t))
            self.menus[key] = menu
        return self.menus[key]

    def parameters(self, t):
        cutoff = t.report_date.iat[-1]
        if cutoff not in self.choices:
            scores = []
            blocks = _blocks(t)
            for origin, end in blocks:
                known = t[t.report_date.between(origin+DAY, end)]
                m = self.menu(t[t.report_date <= origin], calendar(known))
                scores.append(focus(m.base+m.delta, known[list(TARGETS)].to_numpy()).mean(axis=1))
            if scores:
                avg = np.mean(scores, axis=0)
                choices = avg.argmax(axis=0)
                points = avg[choices, np.arange(2)].tolist()
            else:
                choices, points = [0, 0], []
            challenges = list(_break_blocks(t))
            active_scores = []
            for origin, end in challenges:
                known = t[t.report_date.between(origin+DAY, end)]
                m = self.menu(t[t.report_date <= origin], calendar(known))
                active_scores.append(focus(m.base+m.delta, known[list(TARGETS)].to_numpy()).mean(axis=1))
            challenge_points = []
            if active_scores:
                event_score = np.average(active_scores, axis=0, weights=[(b-a).days for a,b in challenges])
                mixed = (event_score + avg)/2 if scores else event_score
                def slow_params(params):
                    return {k:v for k,v in params.items() if k not in ("span","fast_weight","retail_weight")}
                for side in range(2):
                    fixed = slow_params(m.names[choices[side]])
                    ids = [i for i,name in enumerate(m.names)
                           if self.kind=="a2" or slow_params(name) == fixed]
                    choices[side] = max(ids, key=lambda i: mixed[i,side])
                    challenge_points.append(float(event_score[choices[side],side]))
                if scores:
                    points = avg[choices,np.arange(2)].tolist()
            self.choices[cutoff] = choices, dict(blocks=[(str(a.date()), str(b.date())) for a,b in blocks],
                selected_focus_PR=points, break_blocks=[(str(a.date()), str(b.date())) for a,b in challenges],
                break_focus_PR=challenge_points)
        return self.choices[cutoff]

    def _anchor_block(self, t, f, enabled):
        cutoff = t.report_date.iat[-1]
        m = self.anchor.menu(t, f)
        choices, _ = self.anchor.parameters(t)
        anchor = m.chosen(choices, enabled)
        signal = Signal(t)
        micro = signal.features()
        if not enabled and signal.gate:
            # Neutralize just the detected change against a pre-transition
            # two-week reference, retaining the same feature definitions.
            earlier = Signal(t.iloc[:-14]).features()
            for col in MICRO:
                micro[col] += signal.gate*(earlier[col]-micro[col])
        x = f[["dow","dom","dom_from_end","is_workday","is_statutory_holiday","is_makeup_workday",
               "is_pre_long_holiday_1","is_pre_long_holiday_2","is_post_holiday_workday_1",
               "is_pre_holiday_workday_1"]].astype(float).assign(horizon=np.arange(1,len(f)+1), **micro)
        x[["log_anchor_P", "log_anchor_R"]] = np.log(anchor)
        return x, anchor

    def _residual(self, t, f, enabled):
        key = (t.report_date.iat[-1], len(f), enabled)
        if key not in self.tree_paths:
            xf, anchor = self._anchor_block(t, f, enabled)
            xs, ys, masses, spans = [], [], [], []
            gate = Signal(t).gate
            # Complete non-overlapping origin+1 ... origin+28 blocks. Each
            # label is a surprise against the calibrated anchor at that origin.
            for end in range(112+28, len(t)+1, 28):
                n = end-28
                label_key = (t.report_date.iat[n-1], enabled)
                if label_key not in self.tree_labels:
                    known = t.iloc[n:end]
                    x, prior = self._anchor_block(t.iloc[:n], calendar(known), enabled)
                    y = np.log(known[list(TARGETS)].to_numpy()/prior).clip(-.55, .55)
                    self.tree_labels[label_key] = x, y, Signal(t.iloc[:n]).gate
                x, y, historical_gate = self.tree_labels[label_key]
                # On ordinary origins a break-affected residual is a poor
                # training label. Its weight rises with the current evidence.
                if historical_gate and gate == 0.:
                    continue
                masses.append(gate if historical_gate else 1.)
                spans.append((str(t.report_date.iat[n-1].date()),str(t.report_date.iat[end-1].date())))
                xs.append(x)
                ys.append(y)
            resid = np.zeros_like(anchor)
            if len(xs) >= 2:
                x, y = pd.concat(xs,ignore_index=True), np.vstack(ys)
                # Match the user-adoption rate as well as recency. A rapidly
                # growing early portfolio has very different anchor residuals.
                growth = np.array([block.active_users_growth_30d.iat[0] for block in xs])
                dispersion = max(.03, 1.4826*np.median(abs(growth-np.median(growth))))
                similarity = 1/(1+((growth-xf.active_users_growth_30d.iat[0])/dispersion)**2)
                weights = np.repeat(similarity*np.asarray(masses),28)
                weights *= np.exp2(-np.arange(len(y)-1, -1, -1)/100)
                # Bayesian block bootstrap keeps the 28 horizons of each
                # residual origin together and retains scarce holiday labels.
                bags = []
                for seed in (237, 419):
                    draws = np.random.default_rng(seed).exponential(size=len(xs))
                    bag = weights*np.repeat(draws,28)
                    bags.append((seed,bag/bag.mean()))
                for side in range(2):
                    estimates = [trees._tree(engine, seed, x, y[:,side], bag, xf, objective)
                                 for seed, bag in bags
                                 for engine, objective in (("lgbm",None), ("catboost",None),
                                                           ("xgb","reg:pseudohubererror"))]
                    resid[:,side] = np.mean(estimates, axis=0).clip(-.35,.35)
            self.tree_paths[key] = anchor, resid
            self.tree_evidence[key] = spans
        return self.tree_paths[key]

    def _tree(self, t, f, enabled):
        grid = np.array([0., .15, .35, .60, 1.])
        scores = []
        blocks = _blocks(t)
        for origin, end in blocks:
            known = t[t.report_date.between(origin+DAY, end)]
            anchor, resid = self._residual(t[t.report_date <= origin], calendar(known), True)
            path = anchor*np.exp(grid[:,None,None]*resid)
            scores.append(focus(path, known[list(TARGETS)].to_numpy()).mean(axis=1))
        avg = np.mean(scores, axis=0) if scores else np.zeros((len(grid),2))
        idx = avg.argmax(axis=0)
        alpha = grid[idx]
        anchor, resid = self._residual(t, f, enabled)
        spans = self.tree_evidence[t.report_date.iat[-1],len(f),enabled]
        return anchor*np.exp(alpha*resid), dict(alpha_PR=alpha.tolist(), anchor_focus_PR=avg[0].tolist(),
                 selected_focus_PR=avg[idx,np.arange(2)].tolist(),
                 blocks=[(str(a.date()),str(b.date())) for a,b in blocks],
                 training_blocks=len(spans), residual_label_spans=spans, micro_features=list(MICRO))

    def __call__(self, train, future, cutoff, *, enabled=True):
        cutoff = pd.Timestamp(cutoff)
        t = train.loc[train.report_date <= cutoff].sort_values("report_date", ignore_index=True)
        f = calendar(future)
        if (len(t) < 100 or t.report_date.iat[-1] != cutoff or
                not pd.DatetimeIndex(t.report_date).equals(pd.date_range(t.report_date.iat[0],cutoff)) or
                not pd.DatetimeIndex(f.report_date).equals(pd.date_range(cutoff+DAY,periods=len(f)))):
            raise ValueError("Expected daily history and consecutive forecast dates after cutoff")
        with threadpool_limits(limits=1):
            if self.kind == "d1":
                amounts, audit = self._tree(t, f, enabled)
            else:
                m = self.menu(t, f)
                choices, receipt = self.parameters(t)
                amounts = m.chosen(choices, enabled)
                audit = dict(**receipt, P=m.names[choices[0]], R=m.names[choices[1]])
        out = pd.DataFrame(amounts, columns=PREDICTIONS)
        out.insert(0, "report_date", f.report_date)
        sig = Signal(t)
        out.attrs.update(**audit, gate=sig.gate, z=sig.z, nominal_step7_PR_fen=(sig.gate*sig.step(7)).tolist())
        return out


def r3_a1_pf_holiday_regime_pow15(train, future, cutoff):
    return Binding("a1")(train, future, cutoff)


def r3_a2_surgical_w35_pow15_break(train, future, cutoff):
    return Binding("a2")(train, future, cutoff)


def r3_c1_sarimax_cat4_break_pow15(train, future, cutoff):
    return Binding("c1")(train, future, cutoff)


def r3_d1_gbdt_cat4_pow15_bag(train, future, cutoff):
    return Binding("d1")(train, future, cutoff)


MODELS = {fn.__name__: fn for fn in (r3_a1_pf_holiday_regime_pow15, r3_a2_surgical_w35_pow15_break,
                                     r3_c1_sarimax_cat4_break_pow15, r3_d1_gbdt_cat4_pow15_bag)}
