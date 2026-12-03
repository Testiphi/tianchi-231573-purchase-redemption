"""Fixed-origin Round 2D. All calendar interventions are on copies of forecast dates."""
from dataclasses import dataclass, field, replace
from functools import partial

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.calendar_cn import CALENDAR_COLUMNS
from src.cv import PREDICTIONS
from src.data import TARGETS
from src.metrics import WEIGHTS, score_exp, score_pow2
from src.models import family_a_periodic as periodic
from src.models import family_d_gbdt as treecal
from src.models import family_e_linear_kernel as spline
from src.models import wave2_super_periodic as eb
from src.models import wave35_champions as w
from src.models import wave35_gbdt_comp as b
from src.models import wave3_adaptive_dow as dow
from src.models.wave2_super_ts_micro import Origin

KINDS = ("a1", "tier", "city", "sarimax", "gam", "comp", "gbdt")
IDS = dict(zip(KINDS, ("r2_s1_eb_noqend_surgical", "r2_s2_tier_noqend_surgical",
    "r2_s3_city_noqend_surgical", "r2_s4_sarimax_noqend_surgical",
    "r2_s5_gam_noqend_surgical", "r2_s6_comp_noqend_surgical", "r2_s7_gbdt_noqend_surgical")))
FAMILIES = dict(zip(KINDS, ("r2_surgical_eb", "r2_surgical_tier", "r2_surgical_city",
    "r2_surgical_ts", "r2_surgical_gam", "r2_surgical_comp", "r2_surgical_gbdt")))
ENGINES = ("lgbm", "catboost", "xgb")
DAY = pd.Timedelta(days=1)


def clean_future(future):
    return future.loc[:, CALENDAR_COLUMNS].assign(is_quarter_end_month=False)


@dataclass(frozen=True)
class Policy:
    full_month: bool = False
    dow_weight: float = 0.
    late_dom: float = 0.
    retail_floor: bool = False
    qp: float | None = None
    qr: float | None = None
    alpha: tuple[float, float] | None = None
    departure: float = 0.


PURE = Policy()


def _windows(o, adjusted, q, full):
    rows = o.mature[:o.n] & o.ordinary[:o.n]
    windows = (31, 60, 90, o.n) if full else (21, 35, 63, o.n)
    return sum(mass * np.quantile(adjusted[-n:][rows[-n:]], q, axis=0)
               for n, mass in zip(windows, (.30, .25, .20, .25)))


def _eb_level(o, adjusted, use, cfg, full):
    h = np.arange(1, len(o.future) + 1)
    near = .2 + .25 * np.exp(-h / 14)
    result = np.zeros((len(h), 2))
    windows = (31, 31, 60, o.n) if full else (21, 28, 49, o.n)
    for i, (n, mass) in enumerate(zip(windows, (near, .25, .25, .5-near))):
        sample = adjusted[-n:][use[-n:]]
        qs = (.5, .5) if i == 3 else (cfg.q_purchase, cfg.q_redeem)
        result += np.asarray(mass).reshape(-1, 1) * [np.quantile(y, q) for y, q in zip(sample.T, qs)]
    return result


def _calendar_signals(o, future):
    """Changes in within-month log shape, with calendar-matched comparisons at origin."""
    train = o.train
    eligible = train.eval_slice.isin(dow.ORDINARY).to_numpy()
    purchase = np.log(train.purchase_cap_200k)
    local = purchase.where(eligible).rolling(31, center=True, min_periods=5).median()
    residual = purchase-local
    start = train.report_date >= periodic.MATURE
    weekly = residual[eligible & start].groupby(train.dow).median()
    residual = residual - train.dow.map(weekly)
    phase = spline._spline(o.cal.dom_frac, 1., 7)
    design = np.column_stack([phase, o.cal.is_month_end])
    age = np.arange(o.n-1, -1, -1)
    use = eligible & start & np.isfinite(residual)
    def curve(weights):
        x = design[:o.n][use]
        weighted = x.T * weights[use]
        beta = np.linalg.solve(weighted @ x + 4*np.eye(x.shape[1]),
                               weighted @ residual[use].clip(-.4, .4).to_numpy())
        return design[o.n:] @ beta
    after = train.report_date.ge("2014-04-01").to_numpy()
    weights = np.exp2(-age/120)
    delta = np.zeros(len(future))
    if (use & after).sum() >= 14:
        delta = np.clip(curve(weights * np.where(after, 1., .1)) - curve(weights), 0., .12)
        delta *= np.clip((future.dom.to_numpy()-20)/5, 0., 1.)
    signals = np.log(train[["active_users", "consume_amt"]]).rolling(7, min_periods=1).median()
    growth = (signals.tail(14).median() - signals.iloc[-45:-31].median()).clip(0., .25)
    uplift = min(.045, .30*growth.active_users + .12*growth.consume_amt)
    return delta, uplift


def _input_ledgers(kind):
    if kind == "comp":
        return b.RawCaps.read()
    if kind in ("tier", "city"):
        from src.run_wave25_b import LedgerCache, _load_rows
        return LedgerCache(*_load_rows())
    return None


def _departure_delta(train, future, control):
    """Shrink comparable departures toward a normal workday at the current exposure."""
    effect = np.zeros(len(future))
    eligible = future.is_pre_holiday_workday_1 & future.is_workday & ~future.is_makeup_workday
    if not eligible.any():
        return effect
    work = train[train.eval_slice.eq("normal_workday")]
    events = train[train.is_pre_holiday_workday_1 & train.is_workday & ~train.is_makeup_workday]
    for i in np.flatnonzero(eligible):
        target = future.iloc[i]
        evidence = []
        for row in events[events.is_pre_long_holiday_1 == target.is_pre_long_holiday_1].itertuples():
            prior = work[work.report_date.between(row.report_date-31*DAY, row.report_date-DAY)]
            if len(prior) >= 7:
                evidence.append(np.log(row.total_purchase_amt / prior.total_purchase_amt.median()))
        if evidence:
            recent = work[work.report_date > train.report_date.iat[-1]-31*DAY]
            # Four ordinary-day pseudo-observations stabilize the two long closures.
            analogue = recent.total_purchase_amt.median()*np.exp(sum(evidence)/(len(evidence)+4))
            effect[i] = np.clip(np.log(analogue/control.pred_purchase.iat[i]), -.22, .22)
    return effect


class FamilyOrigin:
    """The native paths, stress offsets and inner feedback are fitted once per origin."""
    def __init__(self, kind, train, future, cutoff, ledger, cache):
        self.kind = kind
        self.future = clean_future(future)
        self.control = w.MODELS_BY_KIND[kind](train, self.future, cutoff, ledger=ledger, cache=cache)
        self.departure = _departure_delta(train, self.future, self.control)
        self.o, self.factors, _ = w._setup(train, self.future, cutoff)
        o = self.o
        self.cfg = replace(w.CANDIDATES[kind][w.SELECTED[kind]], half_life=self.control.attrs["half_life"])
        self.late, self.floor = _calendar_signals(o, self.future)
        self.ordinary = self.future.eval_slice.isin(dow.ORDINARY).to_numpy()
        self.feedback = np.zeros(len(future))
        strength = {"tier": 1., "city": 1., "a1": .5, "sarimax": 0., "gam": 1.}[kind]
        if strength:
            batches = [(origin, known, cache[kind, origin, len(known)])
                       for origin, _, known in dow._settled_blocks(o)]
            self.feedback = strength * dow._feedback(o, self.cfg, batches)
        if kind in ("tier", "city"):
            self.native = w._cohorts(o, ledger, kind == "city")
            self.original_anchor = o.anchor
        else:
            logs = dow._logs(o.train, dow.CAPS)
            if kind == "a1":
                cal = periodic._Calendar(o.cal)
                shape = eb._holiday_calendar(o.cal, cal, logs, periodic._eb_shape(cal, logs, len(o.cal), 0))
                update = w._dow(o, logs-shape[:o.n], self.cfg)
                self.dow_delta = dow._weekday_update(o, logs-shape[:o.n], 45)[o.n:] - update[o.n:]
                premium, _ = eb._quarter_profile(o.cal, cal, logs-shape[:o.n], "profile")
                shape[:, 1] += premium
                self.adjusted = logs-shape[:o.n]
                rate = np.log(o.train.mfd_7daily_yield).rolling(7, min_periods=1).median().to_numpy()
                self.adjusted[:, 0] -= .65*(rate-rate[-1])
                self.use = o.mature[:o.n] & cal.normal[:o.n]
            elif kind == "gam":
                cal = periodic._Calendar(o.cal)
                pooled, _ = eb._quarter_profile(o.cal, cal, logs, "workday")
                shape = w.unified._gam_shape(o, logs-o.macro((.95, .08), pooled)[:o.n])
                premium, _ = eb._quarter_profile(o.cal, cal, logs-shape[:o.n], "profile")
                self.adjusted = logs-o.macro((.95, .08), premium)[:o.n]-shape[:o.n]
                self.dow_delta = dow._weekday_update(o, self.adjusted, 45)[o.n:]
            else:
                _, capped, _, macro, _, _ = w.unified._cap_inputs(o)
                residual = capped-macro[:o.n]
                shape = np.column_stack([w.state._state_calendar(o, y)[0] for y in residual.T])
                shape += w._dow(o, residual-shape[:o.n], self.cfg)
                self.adjusted = residual-shape[:o.n]
                self.dow_delta = dow._weekday_update(o, self.adjusted, 45)[o.n:]
            self.base_level = self.level(self.cfg, False)

    def level(self, cfg, full):
        if self.kind == "a1":
            return _eb_level(self.o, self.adjusted, self.use, cfg, full)
        return np.array([_windows(self.o, y, q, full)
                         for y, q in zip(self.adjusted.T, (cfg.q_purchase, cfg.q_redeem))])

    def forecast(self, policy):
        if policy == PURE:
            return self.control
        cfg = replace(self.cfg, q_purchase=policy.qp or self.cfg.q_purchase,
                      q_redeem=policy.qr or self.cfg.q_redeem)
        change = np.zeros((len(self.future), 2))
        change[:, 0] = policy.late_dom*self.late + policy.retail_floor*self.floor
        if self.kind in ("tier", "city"):
            if policy.dow_weight:
                cfg = replace(cfg, half_life=45, dow_weight=policy.dow_weight)
            self.o.anchor = (partial(_windows, self.o, full=True) if policy.full_month else self.original_anchor)
            change *= self.ordinary[:, None]
            change[:, 0] += policy.departure*self.departure
            return self.native(cfg, self.feedback, self.factors * np.exp(change))
        change += policy.dow_weight*self.dow_delta
        delta_level = self.level(cfg, policy.full_month)-self.base_level
        change += (.72 if self.kind == "sarimax" else 1.) * delta_level
        # Retain the parent's special-day forecast, including C2 and pre-long departures.
        change *= self.ordinary[:, None]
        change[:, 0] += policy.departure*self.departure
        return self.o.result(self.control[PREDICTIONS].to_numpy()*np.exp(change))


class ComponentOrigin:
    def __init__(self, train, future, cutoff, ledger):
        self.o = o = Origin(train, clean_future(future), cutoff)
        self.flows, evidence = b._component_paths(o, ledger)
        # A historical feedback block retains its own calendar even when it coincides
        # with an outer validation origin. Never share masked and unmasked paths.
        self.anchor = np.exp(b._anchor(o, b.Cache()))
        self.control = b._simulate(o, self.flows, self.anchor)
        self.departure = _departure_delta(o.train, o.future, self.control)
        self.level_sample(ledger, evidence)
        self.late, self.floor = _calendar_signals(o, o.future)
        # Component-specific change in Friday/weekend shape, after removing local level.
        names = list(b.comp.COMPONENTS)
        frame = o.train
        r = np.log(frame[names].astype(float).clip(lower=1))
        ordinary = o.ordinary[:o.n]
        residual = r - r.where(ordinary[:, None].repeat(5, axis=1)).rolling(31, center=True, min_periods=4).median()
        mature = frame.report_date.ge(periodic.MATURE)
        self.dow_delta = np.zeros_like(self.flows)
        for j, name in enumerate(names):
            s = residual[name]
            for d in range(7):
                valid = ordinary & mature & (frame.dow == d)
                recent = s[valid & (frame.report_date > cutoff-56*DAY)].dropna()
                if len(recent):
                    delta = (recent.median()-s[valid].median())*len(recent)/(len(recent)+4)
                    self.dow_delta[o.future.dow == d, j] = np.clip(delta, -.15, .15)

    def level_sample(self, ledger, evidence):
        """Rebuild the five original de-seasonalized component levels from the prefix."""
        o = self.o
        t = o.train[o.train.report_date >= b.comp.CARD_START]
        frame = pd.concat([t[list(CALENDAR_COLUMNS)], o.future], ignore_index=True)
        cal = b._calendar_without_departure(frame)
        n = len(t)
        logs = np.log(t[list(b.comp.COMPONENTS)].to_numpy(float))
        caps = ledger.through(t.report_date.iat[-1]).loc[t.date_int, b.CAP_NAMES]
        logs[:, [0, 1, 4]] = np.log(caps.to_numpy(float))
        turn = logs - np.log(t.yBalance.to_numpy())[:, None]
        age = np.arange(n-1, -1, -1)
        shape = b.comp._eb_shape(cal, turn-periodic._local_level(turn, cal, centered=False), age)
        for j in (3, 4):
            bins = evidence["quarter_log_effects"][b.comp.COMPONENTS[j]]
            shape[:, j] += b._gate(frame)*np.where(cal.dom < 10, *bins)
        shape, _ = b._holiday_adjust(frame, cal, logs, shape)
        rate = np.log(t.mfd_7daily_yield.rolling(7, min_periods=1).median().to_numpy())
        users = np.log(t.nonzero_bal_users.rolling(7, min_periods=1).median().to_numpy())
        adjusted = logs-shape[:n]+(rate[-1]-rate)[:, None]*b.comp.ELASTICITY
        adjusted[:, 2] += users[-1]-users
        self.use = cal.normal[:n] & (cal.mature[:n] == cal.mature[n-1])
        old, recent = self.use & (age >= 14) & (age < 42), self.use & (age < 14)
        slopes = np.zeros(5)
        if min(old.sum(), recent.sum()) >= 5:
            cap = np.array([.002, .002, .006, .002, .002])
            daily = (np.median(adjusted[recent], axis=0)-np.median(adjusted[old], axis=0)) / (
                age[old].mean()-age[recent].mean())
            slopes = cap*np.tanh(daily/cap)*[.42, .42, .90, .35, .35]
        self.adjusted = adjusted + np.minimum(age, 42)[:, None]*slopes
        self.native_level = self.level(PURE)

    def level(self, policy):
        n = len(self.use)
        windows = (31, 31, 60, n) if policy.full_month else (21, 28, 49, n)
        qs = (policy.qp or .46, policy.qp or .46, policy.qr or .50, policy.qr or .47, policy.qr or .47)
        level = np.zeros(5)
        for window, weight in zip(windows, (.31, .27, .25, .17)):
            keep = self.use[-window:]
            values = self.adjusted[-window:][keep] if keep.any() else self.adjusted[self.use]
            level += weight*np.array([np.quantile(y, q) for q, y in zip(qs, values.T)])
        return level

    def forecast(self, policy):
        if policy == PURE:
            return self.control
        mask = self.o.ordinary[self.o.n:, None]
        change = policy.dow_weight*self.dow_delta + self.level(policy)-self.native_level
        change[:, :2] += (policy.late_dom*self.late + policy.retail_floor*self.floor)[:, None]
        if policy.retail_floor:
            change[:, 2] += self.floor
        flows = self.flows*np.exp(change*mask)
        departure = np.exp(policy.departure*self.departure)
        flows[:, :2] *= departure[:, None]
        anchor = self.anchor.copy()
        anchor[:, 0] *= departure*np.exp((policy.late_dom*self.late + policy.retail_floor*self.floor)*mask[:, 0])
        return b._simulate(self.o, flows, anchor)


def _fit_bag(x, y, dates, origin, block):
    age = (origin-dates).days.to_numpy()
    freq = pd.Series(dates).map(pd.Series(dates).value_counts()).to_numpy()
    weights = np.exp2(-age/100.) * np.where(dates >= b.MATURE, 1., .20)/freq
    weights /= weights.mean()
    result = []
    for engine in ENGINES:
        objectives = ("reg:pseudohubererror", "reg:absoluteerror") if engine == "xgb" else (None,)
        sides = []
        for v in y.T:
            estimates = [b._tree(engine, seed, x, v, weights, block.x, obj)
                         for seed in b.SEEDS for obj in objectives]
            sides.append(np.mean(estimates, axis=0))
        result.append(np.clip(np.column_stack(sides), -.35, .35))
    return np.array(result)


@dataclass
class TreeState:
    legacy: b.Cache = field(default_factory=b.Cache)
    clean: b.Cache = field(default_factory=b.Cache)
    legacy_alpha: dict = field(default_factory=dict)

    def old_alpha(self, train):
        cutoff = train.report_date.iat[-1]
        if cutoff not in self.legacy_alpha:
            result = []
            for engine in ENGINES:
                scores = []
                for origin in pd.date_range("2014-01-03", cutoff-14*DAY, freq="28D")[-3:]:
                    n = train.report_date.searchsorted(origin, side="right")
                    known = train.iloc[n:n+min(28, (cutoff-origin).days)]
                    if origin < b.MATURE:
                        known = known[known.report_date < b.MATURE]
                    if len(known) >= 14:
                        a, r = b._path(engine, train.iloc[:n], known, self.legacy)
                        truth = known[list(TARGETS)].to_numpy()
                        scores.append([30*b.score_lin(abs(a*np.exp(v*r)/truth-1)).mean(axis=0) for v in b.ALPHAS])
                gain = np.asarray(scores)-np.asarray(scores)[:, [0], :]
                result.append(b.ALPHAS[(gain.mean(axis=0)-gain.std(axis=0)/np.sqrt(len(gain))).argmax(axis=0)])
            self.legacy_alpha[cutoff] = np.asarray(result)[:, None, :]
        return self.legacy_alpha[cutoff]

    def block(self, train, future):
        key = (train.report_date.iat[-1], len(future))
        if key not in self.clean.blocks:
            o = Origin(train, clean_future(future), key[0])
            log_anchor = b._unfed(o, self.clean).copy()
            batches = []
            for origin, n, known in dow._settled_blocks(o):
                inner = Origin(train.iloc[:n], clean_future(known), origin)
                batches.append((origin, known, {dow.DEFAULT: np.exp(b._unfed(inner, self.clean))}))
            if batches:
                log_anchor[:, 0] += .5*dow._feedback(o, dow.DEFAULT, batches)
            self.clean.blocks[key] = b.Block(_tree_features(train, o.future), np.exp(log_anchor))
        return self.clean.blocks[key]

    def clean_rows(self, train):
        xs, ys, dates = [], [], []
        cutoff = train.report_date.iat[-1]
        for start in pd.date_range(b.FIRST_BLOCK, cutoff-DAY, freq="14D"):
            end = min(start+30*DAY, cutoff, b.MATURE-DAY if start < b.MATURE else cutoff)
            n = train.report_date.searchsorted(start, side="right")
            known = train.iloc[n:n+(end-start).days]
            if len(known):
                block = self.block(train.iloc[:n], known)
                xs.append(block.x)
                ys.append(np.clip(np.log(known[list(TARGETS)].to_numpy()/block.anchor), -.35, .35))
                dates.extend(known.report_date)
        return np.vstack(xs), np.vstack(ys), pd.DatetimeIndex(dates)


def _tree_features(train, future, *, legacy_layout=False):
    # Only 73 live covariates. Old fitted trees require 76 positions: reinsert three
    # literal zeros at the serialization boundary, independent of every calendar field.
    index = treecal.CAL_FEATURES.index("is_quarter_end_month")
    calendar = np.delete(treecal._calendar_features(future.assign(is_quarter_end_month=False)), index, axis=1)
    lag = future.interest_confirm_lag
    extra = np.column_stack([lag, lag*future.is_statutory_holiday, future.is_payday_shifted,
                             future.dow*future.is_payday_shifted])
    if legacy_layout:
        calendar = np.insert(calendar, index, 0., axis=1)
        extra = np.column_stack([extra, np.zeros((len(future), 2))])
    x = np.column_stack([calendar, extra, np.arange(1, len(future)+1),
                         np.tile(b.parent._state(train)[-1], (len(future), 1))])
    return np.ascontiguousarray(x, dtype=np.float32)


class TreeOrigin:
    def __init__(self, train, future, cutoff, state):
        self.future = clean_future(future)
        # Keep the official legacy training-label and validation-calendar paths exactly as fitted.
        o = Origin(train, self.future, cutoff)
        old = b.Block(_tree_features(train, self.future, legacy_layout=True), np.exp(b._anchor(o, b.Cache())))
        old_fits = _fit_bag(*b._training_rows(train, state.legacy), cutoff, old)
        amount = (old.anchor*np.exp(state.old_alpha(train)*old_fits)).mean(axis=0)
        self.control = self.frame(amount)
        self.departure = _departure_delta(train, self.future, self.control)
        fresh = state.block(train, self.future)
        self.anchor = fresh.anchor
        self.residual = _fit_bag(*state.clean_rows(train), cutoff, fresh)

    def frame(self, amount):
        frame = pd.DataFrame(amount, columns=PREDICTIONS)
        frame.insert(0, "report_date", self.future.report_date.to_numpy())
        return frame

    def forecast(self, policy):
        if policy == PURE:
            return self.control
        amount = self.control[PREDICTIONS].to_numpy(copy=True) if policy.alpha is None else (
            self.anchor*np.exp(np.asarray(policy.alpha)*self.residual)).mean(axis=0)
        amount[:, 0] *= np.exp(policy.departure*self.departure)
        return self.frame(amount)


def _stages(kind):
    if kind == "gbdt":
        grid = (0., .125, .35, .65, 1.)
        return [("alpha", [(p, r) for p in grid for r in grid]), ("departure", (.5, 1.))]
    stages = [("full_month", (True,))]
    stages += [("dow_weight", (.35, .75)), ("late_dom", (.5, 1.)), ("retail_floor", (True,))]
    stages += [("qp", (.50, .54, .58)), ("qr", (.45, .49, .52))]
    if kind != "sarimax":  # keep the C2 holiday anchor
        stages += [("departure", (.5, 1.))]
    return stages


def _settled_spans(train, kind):
    cutoff = train.report_date.iat[-1]
    # Disjoint, fixed, completed blocks. June is eligible just like the other months.
    starts = [pd.Timestamp("2014-03-16"), *pd.date_range("2014-04-01", cutoff, freq="MS")]
    if kind == "gbdt":
        starts = [pd.Timestamp("2014-02-01"), *starts]
    spans = [(s-DAY, s+pd.offsets.MonthEnd(0)) for s in starts if s+pd.offsets.MonthEnd(0) <= cutoff]
    return spans[-4:]


class Binding:
    """Private caches for one immutable panel and ledger. A public direct call is fresh."""
    def __init__(self, kind, ledger=None):
        self.kind = kind
        self.ledger = ledger if ledger is not None else _input_ledgers(kind)
        self.cache = {}
        self.trees = TreeState() if kind == "gbdt" else None
        self.origins = {}
        self.choices = {}

    def origin(self, train, future):
        cutoff = train.report_date.iat[-1]
        key = (cutoff, len(future))
        if key not in self.origins:
            if self.kind == "gbdt":
                obj = TreeOrigin(train, future, cutoff, self.trees)
            elif self.kind == "comp":
                obj = ComponentOrigin(train, future, cutoff, self.ledger)
            else:
                obj = FamilyOrigin(self.kind, train, future, cutoff, self.ledger, self.cache)
            self.origins[key] = obj
        return self.origins[key]

    def select(self, train):
        cutoff = train.report_date.iat[-1]
        if cutoff in self.choices:
            return self.choices[cutoff]
        batches = []
        spans = _settled_spans(train, self.kind)
        for start, end in spans:
            known = train[train.report_date.between(start+DAY, end)]
            assert known.report_date.iat[-1] == end <= cutoff
            model = self.origin(train[train.report_date <= start], known[list(CALENDAR_COLUMNS)])
            batches.append((model, known[list(TARGETS)].to_numpy()))
        scores = {}
        def score(policy):
            if policy not in scores:
                values = []
                for origin, truth in batches:
                    error = abs(origin.forecast(policy)[PREDICTIONS].to_numpy()/truth-1)
                    values.append(float((15*(score_exp(error)+score_pow2(error)).mean(axis=0)) @ WEIGHTS))
                scores[policy] = np.array(values)
            return scores[policy]
        policy, audit = PURE, []
        if batches:
            for name, options in _stages(self.kind):
                prior = score(policy)
                candidates = [replace(policy, **{name: v}) for v in options]
                best = max(candidates, key=lambda p: score(p).mean())
                change = score(best)-prior
                # A paired standard-error hurdle limits setting churn on short, noisy histories.
                hurdle = max(.35, change.std()/np.sqrt(len(change)))
                # The tree's residual amplitude is an explicit score optimization,
                # including zero residual and the untouched pure-control competitor.
                accept = (change.mean() > 1e-10 if name == "alpha"
                          else len(batches) >= 2 and change.mean() > hurdle)
                holiday_check = None
                if name == "departure" and self.kind != "comp":
                    # Independent settled long-holiday challenge, scored with the year-end
                    # analog available on Jan 25. Keep its purchase correction only if safe.
                    origin = pd.Timestamp("2014-01-25")
                    known = train[train.report_date.between(origin+DAY, "2014-01-30")]
                    jan = self.origin(train[train.report_date <= origin], known[list(CALENDAR_COLUMNS)])
                    actual = known[TARGETS[0]].iat[-1]
                    def holiday_score(p):
                        e = abs(jan.forecast(p).pred_purchase.iat[-1]/actual-1)
                        return float(15*(score_exp(e)+score_pow2(e)))
                    holiday_check = holiday_score(best)-holiday_score(policy)
                    accept = accept and holiday_check >= 0.
                for candidate in candidates:
                    audit.append(dict(stage=name, value=getattr(candidate, name),
                                      base=float(prior.mean()), score=float(score(candidate).mean()),
                                      fold_scores=score(candidate).tolist(), winner=candidate == best,
                                      winner_jan30_P_steep_gain=holiday_check,
                                      accepted=bool(accept and candidate == best)))
                if accept:
                    policy = best
            assert score(policy).mean() >= score(PURE).mean()
        receipt = dict(spans=[(str(s.date()), str(e.date())) for s, e in spans],
                       pure=float(score(PURE).mean()) if batches else None,
                       selected=float(score(policy).mean()) if batches else None, stages=audit)
        self.choices[cutoff] = policy, receipt
        return policy, receipt

    def __call__(self, train, future, cutoff):
        o = Origin(train, clean_future(future), cutoff)
        native = self.origin(o.train, o.future)
        policy, audit = self.select(o.train)
        result = native.forecast(policy).copy()
        result.attrs.update(policy=policy.__dict__, inner=audit)
        return result


def _public(kind, train_df, future_df, cutoff_date, *, ledger=None):
    with threadpool_limits(limits=1):
        return Binding(kind, ledger)(train_df, future_df, cutoff_date)


MODELS = {}
for _kind, _name in IDS.items():
    _fn = partial(_public, _kind)
    _fn.__name__ = _name
    globals()[_name] = MODELS[_name] = _fn
