"""Fixed-origin periodic forecasts in fen. The only future inputs are calendar fields."""

from dataclasses import dataclass
from functools import partial

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

from .. import data, metrics
from ..calendar_cn import CALENDAR_COLUMNS
from ..cv import PREDICTIONS
from ..ensemble_round4_final import DAY, FIELDS, ledger_at_origin
from . import family_a_periodic as calendar_eb
from . import r2_macro_periodic as periodic
from . import wave2_super_periodic as pooled_eb
from .r2_surgical_noqend import clean_future


IDS = dict(eb="r5_a1_eb_fastdow_cn", macro="r5_a2_macro_stress_cn",
           glm="r5_a3_convex_steep_glm_cn", pf="r5_a4_adaptive_pf_cn")
FAMILIES = dict(eb="r5_fast_periodic_eb", macro="r5_fast_periodic_macro",
                glm="r5_direct_metric_glm", pf="r5_adaptive_pf")
CAPS = ["purchase_cap_200k", "redeem_cap_200k"]
QUANTILES = np.array([.46, .40, .52])
RIDGES = (.10, .60, 2.4, 12., 60.)
REGIME = pd.Timestamp("2014-03-01")
INNER_START = pd.Timestamp("2013-10-15")
EVENTS = ("short_holiday", "long_holiday", "makeup_pre_sun", "makeup_post_sun",
          "makeup_sat", "pre_long_1", "pre_long_2", "pre_short_1", "post_holiday_1")


def reward(pred, truth):
    err = np.abs(pred / truth - 1.)
    return 30 * (.5 * metrics.score_pow15(err) + .25 * metrics.score_pow2(err)
                 + .25 * metrics.score_exp(err))


def event_type(cal):
    return np.select([cal.is_statutory_holiday & (cal.holiday_len < 7), cal.holiday_len >= 7,
                      cal.is_makeup_sun & ~cal.is_post_holiday_workday_1,
                      cal.is_makeup_sun & cal.is_post_holiday_workday_1, cal.is_makeup_sat,
                      cal.is_pre_long_holiday_1, cal.is_pre_long_holiday_2,
                      cal.is_pre_holiday_workday_1, cal.is_post_holiday_workday_1],
                     EVENTS, default="ordinary")


class GateLedger:
    """Index the input once. Every signal and cohort balance sees a 98-day prefix slice."""

    def __init__(self):
        cols = ["report_date", "user_id", "tBalance", "total_redeem_amt", *FIELDS]
        with data._table_source() as open_table, open_table("user_balance_table.csv") as src:
            self.rows = pd.read_csv(src, usecols=cols, engine="pyarrow").sort_values(
                "report_date", kind="stable", ignore_index=True)
        self.dates = self.rows.report_date.to_numpy()
        self.cache = {}

    def at(self, cutoff):
        if cutoff not in self.cache:
            first, last = [int(d.strftime("%Y%m%d")) for d in (cutoff-97*DAY, cutoff)]
            lo = self.dates.searchsorted(first)
            hi = self.dates.searchsorted(last, side="right")
            _, self.cache[cutoff] = ledger_at_origin(self.rows.iloc[lo:hi], cutoff)
        return self.cache[cutoff]


def _retention(cal):
    return np.select([cal.is_statutory_holiday, cal.is_workday], [.73, 1.], default=.90)


def break_adjustment(t, future, cap):
    # Price the terminal week and the 12 reference weeks at the same workday scale.
    # A decline in transfers to the wallet offsets the increase in retail outflow.
    retail = t[["category4", "tftobal_amt"]].div(_retention(t), axis=0)
    delta = retail.iloc[-7:].mean() - retail.iloc[-98:-14].mean()
    net = max(0., delta.category4 + min(0., delta.tftobal_amt))
    share = (cap["users_bal_ge_10k"] + 7.) / (cap["cohort_users"] + 10.)
    r = cap["redeem_break_gate"] * share * net
    p_ref = t.total_purchase_amt.iloc[-98:-14].mean()
    p = cap["purchase_break_gate"] * max(0., t.total_purchase_amt.tail(7).mean()-p_ref)
    lift = np.column_stack([np.full(len(future), p), r * _retention(future)])
    return lift, dict(**cap, cat4_step_fen=float(delta.category4),
                      wallet_offset_fen=float(min(0., delta.tftobal_amt)), net_cat4_fen=float(net),
                      capacity_share=float(share), purchase_lift_fen=float(p), redeem_work_lift_fen=float(r))


def raw_scale(t, cal, ordinary, age, core):
    """Paired daily raw/capped log differences, pooled by day type then by weekday."""
    ratios = np.log(t[list(data.TARGETS)].to_numpy()/core)
    use = ordinary & (age < 70)
    regime = t.report_date.ge(REGIME).to_numpy()
    if (use & regime).sum() >= 10:
        use &= regime
    pooled = np.median(ratios[use], axis=0)
    all_work = cal.is_workday.to_numpy()
    scale = np.empty((len(cal), 2))
    for work in (False, True):
        rows = use & (all_work[:len(t)] == work)
        n = rows.sum()
        prior = (n*np.median(ratios[rows], axis=0)+7*pooled)/(n+7) if n else pooled
        scale[all_work == work] = prior
    regular = event_type(cal) == "ordinary"
    for day in range(7):
        rows = use & t.dow.eq(day).to_numpy()
        n = rows.sum()
        where = cal.dow.eq(day).to_numpy() & regular
        if n:
            scale[where] += n/(n+5)*(np.median(ratios[rows], axis=0)-scale[where])
    return np.exp(scale)


class PeriodicOrigin(periodic.Origin):
    def __init__(self, t, f):
        self.full_cal = pd.concat([t[list(CALENDAR_COLUMNS)], f], ignore_index=True)
        self.events = event_type(self.full_cal)
        capped = t[CAPS].to_numpy(float, copy=True)
        logs = np.log(capped)
        cal = calendar_eb._Calendar(self.full_cal)
        self.level_calendar = calendar_eb._eb_shape(cal, logs, len(self.full_cal), 0)
        self.level_calendar = pooled_eb._holiday_calendar(self.full_cal, cal, logs, self.level_calendar)
        offset, _ = pooled_eb._quarter_profile(self.full_cal, cal, logs-self.level_calendar[:len(t)],
                                                "profile")
        assert not offset[len(t):].any()
        self.level_calendar[:, 1] += offset
        self.quarter = np.exp(offset[:len(t)])
        # Allow ordinary raw/cap differences to inform seasonality. The cap limits
        # even an arbitrarily large single ticket to a bounded log-ratio influence.
        ratio = np.log(t[list(data.TARGETS)].to_numpy()/capped)
        bounded = capped*np.exp(np.clip(ratio, 0., .20))
        core = t.copy()
        core[list(data.TARGETS)] = bounded
        super().__init__(core, f)
        self.train = t  # macro uses the original consume share and account balances
        self.normal = self.events[:self.n] == "ordinary"
        self.level = periodic._local_level(self.y, self.normal)
        self.ratio = np.clip(self.y/self.level, .12, 3.)
        self.scale = raw_scale(t, self.full_cal, self.normal, self.age, capped)
        self.shape_scale = raw_scale(t, self.full_cal, self.normal, self.age, bounded)

    def shape(self, half, pf):
        # Keep R2's empirical-Bayes DOM convolution or its PF ratio of sums,
        # including the partial pooling by holiday length and name.
        shape = self.calendar_shape(half, pf)
        c, n = self.full_cal, self.n
        if pf:
            # A DOM seen only once has little information about its weekday mix.
            # Pool its ratio-of-sums estimate toward the convolved calendar prior.
            mass = np.bincount(self.dom[:n], weights=np.exp2(-self.age/half)*self.normal*self.mature,
                               minlength=32)[self.dom, None]
            shape = (mass*shape + 2.*self.calendar_shape(half, False))/(mass+2.)
        key = (np.isin(self.dom, [1, 5, 10, 15]) | c.is_month_end.to_numpy())
        weight = np.exp2(-self.age/half) * self.normal * np.where(self.march_on, 1., .18)
        residual = np.clip(self.ratio/shape[:n], .45, 1.8)
        dow = self.weekday(half, pf)
        work_reference = dow[:4].mean(axis=0)
        for day in (4, 5, 6):
            mask = key & (self.dow == day) & (self.events == "ordinary")
            w = weight * mask[:n]
            gain = (w @ residual + 5.)/(w.sum()+5.)
            ceiling = np.maximum(1., np.sqrt(work_reference/dow[day]))
            shape[mask] *= np.clip(gain, 1., ceiling)
        # Makeups inherit the pooled makeup estimate. The additional residual
        # distinguishes returns from Sunday departures and Saturday workdays.
        residual = np.clip(self.ratio/shape[:n], .35, 2.1)
        for name in ("makeup_pre_sun", "makeup_post_sun", "makeup_sat", "pre_long_2"):
            mask = self.events == name
            w = np.exp2(-self.age/420) * mask[:n]
            shape[mask] *= (w @ residual + 2.)/(w.sum()+2.)
        return shape

    def features(self):
        c = self.full_cal
        ordinary = (self.events == "ordinary")[:, None]
        terms = [np.eye(7)[self.dow], .5*np.eye(31)[self.dom-1], c.is_month_start,
                 c.is_month_end, c.is_payday_exact, c.payday_shift_pre, c.payday_shift_post,
                 c.workday_idx_in_month == 1, c.workday_idx_from_month_end == 0]
        key = np.isin(self.dom, [1, 5, 10, 15]) | c.is_month_end.to_numpy()
        terms += [key & (self.dow == d) for d in (4, 5, 6)]
        events = np.column_stack([self.events == e for e in EVENTS])
        context = self.glm_features()[:, -4:]  # R2's prefix-only, horizon-decaying regime inputs
        return np.column_stack([ordinary*np.column_stack(terms), events, context])


@dataclass
class Design:
    candidates: np.ndarray  # half-life x quantile x horizon x target, including break
    local_prior: dict
    features: np.ndarray
    local_weight: np.ndarray
    truth: np.ndarray
    lift: np.ndarray
    audit: dict


def design(t, f, kind, cap):
    o = PeriodicOrigin(t, f)
    lift, audit = break_adjustment(t, f, cap)
    n = len(t)
    raw = t[list(data.TARGETS)].to_numpy()
    # Use a calm level for a gated target; the incremental break then enters once.
    use = o.normal & (o.march_on if o.march_on.sum() >= 7 else (o.age < 56))
    before_break = [o.age >= 14 if gate else np.ones(n, bool)
                    for gate in (cap["purchase_break_gate"], cap["redeem_break_gate"])]
    reference = np.exp(o.level_calendar[n:]) * o.scale[n:]
    # Compare a purchase-level estimate with a second accounting estimate:
    # calm redemption plus damped daily change in the observed account stock.
    # Reconcile a calm redemption prior with a calm flow budget. Only the
    # realized historical outflow attributable to the quarter is removed.
    flow = t.net_flow + t.total_redeem_amt*(1.-1./o.quarter)
    fast_net = flow.tail(7).mean()
    mid_net = flow.tail(21).mean()
    # A fast-decelerating adoption wave should not be extrapolated at the
    # mean of its previous five weeks. Confirm the direction in both windows.
    slow_net = flow.tail(35).mean()
    moves = [fast_net-mid_net, mid_net-slow_net]
    terminal = fast_net + (np.sign(moves[0])*min(map(abs, moves)) if np.prod(moves) > 0 else 0.)
    net = .5*terminal + .3*mid_net + .2*slow_net
    net *= 14./len(f) * -np.expm1(-len(f)/14.)
    audit["damped_net_flow_fen"] = float(net)
    cal_adjusted = np.log(t[CAPS].to_numpy()) - o.level_calendar[:n]
    if not o.march_on.any():
        # In the adoption regime, compare historical tickets at the cutoff's
        # exposure. Only the trailing growth observed at that inner origin
        # projects active accounts and redeemable stock into its horizon.
        exposure = t[["active_users", "yBalance"]].rolling(7, min_periods=1).mean().to_numpy()
        growth = np.log(exposure[-1]/exposure[-29]).clip(-.35, .65)
        cal_adjusted += np.log(exposure[-1]/exposure) + .5*growth
    cash_reference = use & (o.age >= 14) & (o.age < 60)
    if cash_reference.sum() < 5:
        cash_reference = o.normal & (o.age >= 14) & (o.age < 60)
    implied = (reference[:, 1].mean() * np.exp(np.quantile(cal_adjusted[cash_reference, 1], QUANTILES))
               + net)
    candidates, local = [], {}
    for half in periodic.HALF_LIVES:
        shape = o.shape(half, kind == "pf")
        fs = shape[n:] * o.shape_scale[n:]
        fs /= fs.mean(axis=0)
        adjusted = cal_adjusted.copy()
        if kind == "macro":
            hist, future, shift, macro = o.macro(shape, True)
            adjusted[:, 1] -= np.log(hist)
            fs *= np.column_stack([np.full(len(f), shift), future])
            audit[f"macro_{half}"] = macro
        levels = np.zeros((len(QUANTILES), 2))
        for j in range(2):
            clean = use & before_break[j]
            if clean.sum() < 5:
                clean = use
            for window, mass in ((21, .35), (35, .25), (60, .20), (n, .20)):
                sample = adjusted[(o.age < window) & clean, j]
                if not len(sample):
                    sample = adjusted[clean, j][-window:]
                levels[:, j] += mass * np.quantile(sample, QUANTILES)
        levels = np.exp(levels) * reference.mean(axis=0)
        # A declining ticket size can move faster than a 35-day level.
        # Dampen the observed two-fortnight change at the forecast origin.
        eligible = o.normal & before_break[0]
        recent = adjusted[(o.age < 14) & eligible, 0]
        previous = adjusted[(o.age >= 14) & (o.age < 35) & eligible, 0]
        trend = (np.median(recent)-np.median(previous)) if len(recent) and len(previous) else 0.
        direct = levels[:, 0] * np.exp(.5*np.clip(trend, -.35, .35))
        # Both estimates refer to the unbroken book. The gated cash-flow lift
        # is added afterwards and cannot generate an ungated purchase lift.
        levels[:, 0] = np.sqrt(direct * np.clip(implied, .60*direct, 1.5*direct))
        candidates.append(levels[:, None, :] * fs + lift)
        local[half] = o.level * shape[:n] * o.shape_scale[:n]
    audit["historical_quarter_workdays_adjusted"] = int((o.quarter != 1.).sum())
    age_weight = np.exp2(-o.age/55.) * np.where(o.march_on, 1., .20)
    return Design(np.stack(candidates), local, o.features(), age_weight, raw, lift, audit)


# Smooth normalized score as a function of unsigned relative error.
EPS, LIMIT, TAIL = .012, .30, .03


def _raw(a):
    p = np.maximum(0., 1.-a/LIMIT)
    ex, floor = np.exp(-6*a), np.exp(-6*LIMIT)
    s = .5*p**1.5 + .25*p*p + .25*(ex-floor)/(1.-floor)
    ds = -.75*np.sqrt(p)/LIMIT - .5*p/LIMIT - 1.5*ex/(1.-floor)
    return s, ds


_S0, _D0 = _raw(EPS)
_ST, _DT = _raw(LIMIT-TAIL)
_C, _D = 3*_ST+TAIL*_DT, -2*_ST-TAIL*_DT
# Upper bound on reward'' across the interior, the cubic tail and the flat exterior.
# The quadratic center is concave in error and needs no curvature compensation.
CURVATURE = max(.375/(LIMIT**2*np.sqrt(TAIL/LIMIT)) + .5/LIMIT**2
                + 9*np.exp(-6*EPS)/(1.-np.exp(-6*LIMIT)),
                2*_C/TAIL**2, (2*_C+6*_D)/TAIL**2, 0.)


def smooth_loss(relative):
    a = np.abs(relative)
    score, deriv = _raw(a)
    center = _S0 + _D0*(a*a-EPS**2)/(2*EPS)
    u = np.clip((LIMIT-a)/TAIL, 0., 1.)
    tail = u*u*(_C+_D*u)
    score = np.select([a < EPS, a >= LIMIT-TAIL], [center, tail], default=score)
    deriv = np.select([a < EPS, a >= LIMIT-TAIL], [_D0*a/EPS, -u*(2*_C+3*_D*u)/TAIL],
                      default=deriv)
    return (_S0-_D0*EPS/2)-score, -np.sign(relative)*deriv


def glm_objective(b, x, ratio, offset, weights, penalty):
    relative = ratio*(1.+x@b)+offset-1.
    loss, grad = smooth_loss(relative)
    pb = penalty@b
    return weights@loss + .5*b@pb, x.T@(weights*ratio*grad) + pb


def centered_features(x, baseline):
    # Separate the two target means before fitting the calendar correction.
    # A future block consequently preserves its own quantile level exactly.
    centers = (baseline.T@x)/baseline.sum(axis=0)[:, None]
    return x[:, None, :] - centers


def glm_fit(x, truth, prior, weights, lifts, ridge):
    weights = weights/weights.sum()
    params = []
    for j in range(2):
        features = x[:, j]
        offset = lifts[:, j]/truth[:, j]
        ratio = (prior[:, j]-lifts[:, j])/truth[:, j]
        # A linear relative correction makes the data Hessian bounded below by
        # -CURVATURE * the weighted Gram matrix. Adding that matrix and ridge*I
        # makes the entire penalized objective strongly convex on the box.
        gram = (features.T * (weights*ratio**2)) @ features
        penalty = CURVATURE*gram + ridge*np.eye(features.shape[1])
        result = minimize(glm_objective, np.zeros(features.shape[1]),
                          args=(features, ratio, offset, weights, penalty),
                          jac=True, method="L-BFGS-B", bounds=[(-.06, .06)]*features.shape[1],
                          options=dict(maxiter=400, ftol=1e-12, gtol=1e-8))
        if not result.success:
            raise RuntimeError(result.message)
        params.append(result.x)
    return np.column_stack(params)


def glm_prediction(pred, lift, x, beta):
    features = centered_features(x, pred-lift)
    delta = np.einsum("ntf,ft->nt", features, beta)
    return pred + (pred-lift)*delta


def blocks(t):
    cutoff = t.report_date.iat[-1]
    spans = []
    months = pd.date_range(INNER_START.replace(day=1), cutoff, freq="MS")
    starts = sorted([*(months-DAY), *(months+14*DAY)])
    for start in starts:
        if start < INNER_START or start+14*DAY > cutoff:
            continue
        # Preserve a settled two-week calm block if extending it to four weeks
        # would cross a quarter boundary. Origins match deployment month-ends
        # and mid-month cutoffs.
        n = t.report_date.searchsorted(start, side="right")
        longer = t.iloc[n:n+28]
        length = 14 if (len(longer) < 28 or (longer.is_quarter_end_month.any()
                        and not longer.iloc[:14].is_quarter_end_month.any())) else 28
        end = start+length*DAY
        known = t.iloc[n:n+length]
        assert len(known) == length and start < end == known.report_date.iat[-1] <= cutoff
        spans.append((start, t.iloc[:n], known))
    # Calibration for a calm forecast favors settled non-quarter, mature regimes.
    calm = [s for s in spans if not s[2].is_quarter_end_month.any()]
    mature = [s for s in calm if s[0] >= REGIME]
    return (mature or calm or spans)[-6:]


class Binding:
    """One evaluator per immutable input panel. New public calls have fresh fit caches."""

    def __init__(self, kind, ledger):
        self.kind, self.ledger = kind, ledger
        self.inner_designs, self.inner_priors, self.inner_ridges = {}, {}, {}
        self.audits = {}

    def inner(self, origin, past, known):
        key = (origin, len(known))
        if key not in self.inner_designs:
            self.inner_designs[key] = design(past, clean_future(known), self.kind, self.ledger.at(origin))
        return self.inner_designs[key]

    def select(self, t):
        spans = blocks(t)
        scores = np.zeros((2, len(QUANTILES), 2))
        mass = 0.
        for origin, past, known in spans:
            d = self.inner(origin, past, known)
            age = (t.report_date.iat[-1] - known.report_date.iat[-1]).days
            w = (len(known)/28.) * np.exp2(-age/55.)
            scores += w * reward(d.candidates, known[list(data.TARGETS)].to_numpy()).mean(axis=2)
            mass += w
        scores /= mass or 1.
        q_by_half = scores.argmax(axis=1)
        best = scores.max(axis=1) @ metrics.WEIGHTS
        h = int(best.argmax())
        return h, q_by_half[h], spans, scores

    def base(self, t, d):
        h, q, spans, scores = self.select(t)
        pred = np.column_stack([d.candidates[h, q[j], :, j] for j in range(2)])
        meta = dict(half_life=periodic.HALF_LIVES[h], quantiles=QUANTILES[q].tolist(),
                    inner_blocks=[[str(s.date()), str(k.report_date.iat[-1].date())]
                                  for s, _, k in spans], inner_target_scores=scores.tolist())
        return pred, meta, spans

    def training(self, t, d, half, spans):
        n = len(t)
        xs = [centered_features(d.features[:n], d.local_prior[half])]
        ys, ps, ws = [d.truth], [d.local_prior[half]], []
        lifts = [np.zeros_like(d.truth)]
        ws.append(d.local_weight/d.local_weight.sum()*(.7 if spans else 1.))
        for origin, past, known in spans:
            inner = self.inner(origin, past, known)
            key = (origin, len(known))
            if key not in self.inner_priors:
                self.inner_priors[key] = self.base(past, inner)[0]
            xs.append(centered_features(inner.features[len(past):], self.inner_priors[key]-inner.lift))
            ys.append(known[list(data.TARGETS)].to_numpy())
            ps.append(self.inner_priors[key])
            lifts.append(inner.lift)
            ws.append(np.full(len(known), .3/len(spans)/len(known)))
        return tuple(np.concatenate(a) for a in (xs, ys, ps, ws, lifts))

    def glm(self, t, d, pred, meta, spans):
        block_scores = []
        for origin, past, known in spans:
            key = (origin, len(known))
            if key not in self.inner_ridges:
                inner = self.inner(origin, past, known)
                ip, im, old = self.base(past, inner)
                train = self.training(past, inner, im["half_life"], old)
                pts = []
                for ridge in RIDGES:
                    b = glm_fit(*train, ridge)
                    trial = glm_prediction(ip, inner.lift, inner.features[len(past):], b)
                    pts.append(reward(trial, known[list(data.TARGETS)].to_numpy()).mean(0)@metrics.WEIGHTS)
                self.inner_ridges[key] = np.array(pts)
            block_scores.append(self.inner_ridges[key])
        points = np.mean(block_scores, axis=0) if spans else np.zeros(len(RIDGES))
        best = int(points.argmax()) if spans else len(RIDGES)-1
        if len(spans) >= 2:
            # Same paired one-standard-error rule as the parent R2 GLM.
            # Sparse, correlated calendar effects need evidence to move the prior.
            gaps = np.asarray(block_scores)[:, [best]]-np.asarray(block_scores)
            se = gaps.std(axis=0, ddof=1)/np.sqrt(len(spans))
            best = int(np.flatnonzero(gaps.mean(axis=0) <= se+1.e-12)[-1])
        ridge = RIDGES[best]
        beta = glm_fit(*self.training(t, d, meta["half_life"], spans), ridge)
        meta.update(ridge=ridge, ridge_candidates=list(RIDGES), inner_ridge_scores=points.tolist(),
                    max_abs_coefficient=float(np.abs(beta).max()))
        # Keep the independently gated additive component in its native fen scale.
        return glm_prediction(pred, d.lift, d.features[len(t):], beta)

    def __call__(self, train, future, cutoff):
        cutoff = pd.Timestamp(cutoff)
        t = train.loc[train.report_date <= cutoff].sort_values("report_date", ignore_index=True)
        f = clean_future(future).sort_values("report_date", ignore_index=True)
        if (not pd.DatetimeIndex(t.report_date).equals(pd.date_range(t.report_date.iat[0], cutoff))
                or not len(f) or not pd.DatetimeIndex(f.report_date).equals(
                    pd.date_range(cutoff+DAY, periods=len(f)))):
            raise ValueError("Expected a settled prefix and an adjacent, contiguous calendar horizon")
        with threadpool_limits(limits=1):
            d = design(t, f, self.kind, self.ledger.at(cutoff))
            pred, meta, spans = self.base(t, d)
            if self.kind == "glm":
                pred = self.glm(t, d, pred, meta, spans)
        out = f[["report_date"]].copy()
        out[PREDICTIONS] = pred
        self.audits[str(cutoff.date())] = dict(**d.audit, **meta)
        return out


def _public(kind, train, future, cutoff):
    return Binding(kind, GateLedger())(train, future, cutoff)


MODELS = {}
for _kind, _name in IDS.items():
    _fn = partial(_public, _kind)
    _fn.__name__ = _name
    globals()[_name] = MODELS[_name] = _fn
