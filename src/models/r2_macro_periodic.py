"""Fixed-origin arithmetic periodic forecasts for Round 2A. Amounts stay in fen."""

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from ..cv import PREDICTIONS
from ..data import TARGETS
from ..metrics import WEIGHTS, score_exp, score_pow2


HALF_LIVES = (45, 60)
CAL = ("report_date", "dow", "dom", "dom_from_end", "is_weekend", "is_workday",
       "holiday_name", "holiday_len", "is_statutory_holiday", "is_makeup_workday",
       "is_post_holiday_workday_1", "is_pre_holiday_workday_1", "is_pre_long_holiday_1",
       "workday_idx_in_month", "workday_idx_from_month_end", "payday_shift_pre", "payday_shift_post")
PAYDAYS = (1, 10, 15, 20, 25)


def _group_sums(group, values, weights, size):
    result = np.zeros((size, values.shape[1]))
    np.add.at(result, group, values * weights[:, None])
    return result


def _huber_mean(values, weights, width):
    """Arithmetic Huber location, with a fixed relative influence threshold per side."""
    avg = np.average(values, weights=weights, axis=0)
    radius = avg * width
    for _ in range(12):
        shift = np.average(np.clip(values - avg, -radius, radius), weights=weights, axis=0)
        avg += shift
        if np.all(np.abs(shift) < 1e-7 * avg):
            break
    return avg


def _event(cal):
    return np.select([cal.is_statutory_holiday, cal.is_makeup_workday, cal.is_pre_long_holiday_1,
                      cal.is_pre_holiday_workday_1, cal.is_post_holiday_workday_1],
                     ["holiday", "makeup", "long_eve", "eve", "return"], default="ordinary")


def _local_level(values, ordinary):
    # Only used inside the origin's training prefix. A centered reference removes
    # adoption growth from old holiday analogues. Rare days cannot set their own base.
    frame = pd.DataFrame(values).where(pd.Series(ordinary), axis=0)
    return frame.rolling(29, center=True, min_periods=1).mean().ffill().bfill().to_numpy()


class Origin:
    def __init__(self, train, future):
        self.train = train
        self.n = len(train)
        self.cal = pd.concat([train[list(CAL)], future[list(CAL)]], ignore_index=True)
        self.h = np.arange(1, len(future) + 1)
        self.age = (train.report_date.iloc[-1] - train.report_date).dt.days.to_numpy()
        self.y = train[list(TARGETS)].to_numpy(float)
        self.dow = self.cal.dow.to_numpy(int)
        self.dom = self.cal.dom.to_numpy(int)
        self.event = _event(self.cal)
        self.normal = self.event[:self.n] == "ordinary"
        self.mature = train.report_date.ge("2014-04-01").to_numpy()
        self.march_on = train.report_date.ge("2014-03-01").to_numpy()
        self.level = _local_level(self.y, self.normal)
        self.ratio = self.y / self.level
        # Mature stock is the offset for redemption turnover. The current stock
        # is held fixed across the entire horizon (no recursive observed balance).
        self.stock = train.yBalance.to_numpy(float).clip(1)
        self.exposure = np.column_stack([np.ones(self.n), self.stock / self.stock[-1]])
        # Give March limited mass while the mature segment accumulates. Before
        # April use a short, current-level estimate through the structural break.
        if self.mature.sum() < 14:
            self.level_weights = np.exp2(-self.age / 8.) * self.march_on
        else:
            self.level_weights = np.exp2(-self.age / 45.) * (self.mature + .12 * self.march_on)
        if self.level_weights.sum() == 0:
            self.level_weights = np.exp2(-self.age / 10.)

    def weekday(self, half, pf):
        groups = self.dow[:self.n]
        w = np.exp2(-self.age / half) * self.normal
        w *= np.where(self.mature, 1., np.where(self.march_on, .50, .18))
        if pf:
            # Daily arithmetic amounts on a common exposure basis. Pre-break
            # adoption volumes have a different scale and do not set PF bases.
            w *= self.march_on if self.march_on.sum() >= 14 else 1.
            amounts = self.y / self.exposure
            values = amounts / np.average(amounts, weights=w, axis=0)
        else:
            values = self.ratio
        sums = _group_sums(groups, values, w, 7)
        mass = np.bincount(groups, weights=w, minlength=7)
        # Shrink each weekday to its weekday/weekend peers.
        peers = (np.arange(7) >= 5).astype(int)
        peer_avg = _group_sums(peers, sums, np.ones(7), 2) / np.maximum(
            np.bincount(peers, weights=mass), 1e-9)[:, None]
        dow = (sums + 1.5 * peer_avg[peers]) / (mass[:, None] + 1.5)
        return dow / dow.mean(axis=0)

    def calendar_shape(self, half, pf):
        dow = self.weekday(half, pf)
        shape = dow[self.dow].copy()
        # A holiday receives the weekend reference and a makeup day receives
        # the workday reference before we estimate its historical residual.
        shape[self.event == "holiday"] = dow[5:].mean(axis=0)
        shape[self.event == "makeup"] = dow[:5].mean(axis=0)
        reference = shape.copy()
        group = self.dom[:self.n]
        w = np.exp2(-self.age / half) * self.normal * self.mature
        if pf:
            # Classic PF takes a ratio of sums, accounting for the mix of
            # weekdays observed on each DOM. Smooth sparse/missing dates to one.
            amounts = self.y / self.exposure
            avg = np.average(amounts, weights=w, axis=0) if w.any() else amounts[-1]
            numer = _group_sums(group, amounts / avg, w, 32)
            denom = _group_sums(group, shape[:self.n], w, 32)
            dom_factor = (numer + 2.) / (denom + 2.)
            shape *= dom_factor[self.dom]
        else:
            dom_term = (.5 + .5 * (self.cal.dom <= 10).to_numpy())  # damp late-month structure
            adjusted = self.ratio / shape[:self.n]
            # Month edges and payday effects are fitted first. The smoothed DOM
            # residual cannot duplicate their full effect when counts are small.
            for mask in (self.dom <= 3, self.cal.dom_from_end.to_numpy() <= 2,
                         np.isin(self.dom, PAYDAYS)):
                wm = w * mask[:self.n]
                effect = (wm @ adjusted + 7.) / (wm.sum() + 7.)
                shape[mask] *= effect
                adjusted[mask[:self.n]] /= effect
            sums = _group_sums(group, adjusted - 1., w, 32)
            mass = np.bincount(group, weights=w, minlength=32)
            kernel = [.20, .60, .20]
            smooth = np.column_stack([np.convolve(s, kernel, "same") for s in sums.T])
            factor = smooth / (np.convolve(mass, kernel, "same") + 2.5)[:, None]
            shape *= 1. + dom_term[:, None] * factor[self.dom]

        # A DOM effect measured on ordinary dates has limited relevance during
        # a closure. Pool its exceptional-day application toward the DOW analog.
        exceptional = self.event != "ordinary"
        shape[exceptional] = .25 * shape[exceptional] + .75 * reference[exceptional]
        residual = self.ratio / shape[:self.n]
        # Old holiday residuals use a local, contemporaneous scale. Split the
        # short statutory block by holiday name, sharing strength when sparse.
        for label, prior in (("holiday", 2.), ("makeup", 2.), ("return", 3.),
                             ("eve", 3.), ("long_eve", 4.)):
            mask = self.event == label
            idx = mask[:self.n]
            w_event = np.where(self.march_on, 1., .75) * idx
            factor = (w_event @ residual + prior) / (w_event.sum() + prior)
            if label == "holiday":
                long = self.cal.holiday_len.to_numpy() >= 7
                for name in self.cal.loc[mask, "holiday_name"].unique():
                    specific = mask & self.cal.holiday_name.eq(name).to_numpy()
                    # Pool same-length closures first. Each closure contributes
                    # one block of evidence, including Mid-Autumn in 2013.
                    regime_mass = np.where(self.march_on, 1., .35)
                    pooled = w_event * regime_mass * (long[:self.n] == long[specific][0])
                    pooled /= self.cal.holiday_len.to_numpy()[:self.n].clip(1)
                    common = (pooled @ residual + 1.) / (pooled.sum() + 1.)
                    w_name = pooled * specific[:self.n]
                    shape[specific] *= (w_name @ residual + 3. * common) / (w_name.sum() + 3.)
            else:
                shape[mask] *= factor
        return shape

    def macro(self, shape, use_momentum):
        t = self.train
        rate = t.mfd_7daily_yield
        stress = np.column_stack([
            (rate.shift(30) - rate).clip(lower=0).fillna(0),
            (t.Interest_1_M.rolling(10, min_periods=1).mean() - 4.35).clip(lower=0).fillna(0)])
        # Estimate contemporaneous turnover conditional on the two stress
        # measures. Shrink to zero and require a nonnegative stress elasticity.
        w = np.exp2(-self.age / 65.) * self.normal * self.march_on
        target = self.y[:, 1] / (self.exposure[:, 1] * shape[:self.n, 1])
        coef = np.zeros(2)
        if w.sum() >= 10:
            mean = np.average(target, weights=w)
            x = stress - np.average(stress, weights=w, axis=0)
            y = np.clip(target / mean - 1., -.65, .65)
            def loss(b):
                err = x @ b - y
                return .5 * ((w * err) @ err + 12. * (b @ b)), x.T @ (w * err) + 12. * b
            fit = minimize(loss, coef, jac=True, method="L-BFGS-B", bounds=[(0., .6)] * 2)
            if not fit.success:
                raise RuntimeError(fit.message)
            coef = fit.x
        historical = 1. + stress @ coef
        # Only the origin's observed stress persists, decaying toward calm.
        future = 1. + (stress[-1] @ coef) * np.exp2(-self.h / 14.)
        users = t.active_users.rolling(14, min_periods=14).mean()
        share = t.consume_amt.rolling(14).sum() / t.total_redeem_amt.rolling(14).sum()
        momentum = np.column_stack([users / users.shift(28) - 1., share - share.shift(28)])
        momentum = np.nan_to_num(momentum).clip(-.5, .5)
        # Weekly origins with a fully settled 14-day outcome. Each target is
        # the change from its preceding 28-day deseasonalized arithmetic mean.
        p = self.y[:, 0] / shape[:self.n, 0]
        origins = np.arange(self.n - 15, 42, -7)
        origins = origins[self.mature[origins-27]]
        beta = np.zeros(2)
        if len(origins) >= 3:
            x = momentum[origins]
            change = np.array([p[i+1:i+15].mean() / p[i-27:i+1].mean() - 1. for i in origins])
            beta = np.linalg.solve(x.T @ x + .75 * np.eye(2), x.T @ change.clip(-.3, .3))
        p_shift = float(np.clip(momentum[-1] @ beta, -.04, .04)) if use_momentum else 0.
        audit = dict(yield_drop_30d_pp=stress[-1, 0], shibor_1m_excess_pp=stress[-1, 1],
                     yield_coef=coef[0], shibor_coef=coef[1], redemption_stress_at_origin=historical[-1]-1.,
                     users_momentum=momentum[-1, 0], consume_share_momentum=momentum[-1, 1],
                     users_coef=beta[0], consume_coef=beta[1], applied_purchase_shift=p_shift)
        return historical, future, 1. + p_shift, audit

    def forecast(self, kind, half, momentum=False, objective="steep", calibration=None, ridge=.36):
        pf = kind == "pf"
        shape = self.calendar_shape(half, pf)
        future_shape = shape[self.n:].copy()
        if kind == "macro":
            historical, future, p_factor, audit = self.macro(shape, momentum)
            shape[:self.n, 1] *= historical
            future_shape[:, 1] *= future
            future_shape[:, 0] *= p_factor
        else:
            audit = {}
        unscaled = self.y / (shape[:self.n] * self.exposure)
        w = self.level_weights * self.normal
        level = _huber_mean(unscaled, w, np.array([.60, .25]))
        if pf:
            # Preserve the PF arithmetic DOM bases. Anchor part of the purchase
            # level to recent business at the current active-user count.
            users = self.train.active_users.to_numpy(float)
            recent = w * np.exp2(-self.age / 18.)
            per_user = np.average(unscaled[:, 0] / users, weights=recent)
            level[0] = .82 * level[0] + .18 * per_user * users[-7:].mean()
        path = future_shape * level
        if kind == "glm":
            # Local-level residuals supply calendar evidence; settled month-ahead
            # residuals expose the fit to the error distribution at deployment.
            history = self.glm_features()
            x0, y0, p0, w0, g0 = calibration.training(self, half)
            recent = np.exp2(-self.age/half) * np.where(self.mature, 1., .17*self.march_on)
            if not recent.any():
                recent = np.exp2(-self.age/half)
            x = np.vstack([history[:self.n], x0])
            truth = np.vstack([self.y, y0])
            prior = np.vstack([self.level * shape[:self.n], p0])
            weights = np.r_[.8*recent/recent.sum(), .2*w0/w0.sum()]
            work = self.cal.is_workday.to_numpy(int)
            group = np.r_[work[:self.n], g0]
            for j in range(2):
                path[:, j] *= _fit_glm(x, history[self.n:], truth[:, j], prior[:, j],
                                       weights, group, work[self.n:], objective, ridge)
        return path, audit

    def glm_features(self):
        cal = self.cal
        dom = cal.dom.to_numpy()
        event = self.event
        cols = [np.eye(7)[self.dow]]
        dom_terms = [np.isin(dom, PAYDAYS), dom <= 3, cal.dom_from_end.to_numpy() <= 2,
                     cal.workday_idx_in_month == 1, cal.workday_idx_from_month_end == 0,
                     cal.payday_shift_pre, cal.payday_shift_post, .6*np.eye(31)[dom-1]]
        for k in (1, 2):
            phase = 2. * np.pi * k * (dom - 1.) / 31.
            dom_terms.extend([.6 * np.sin(phase), .6 * np.cos(phase)])
        dom_features = np.column_stack(dom_terms) * cal.report_date.ge("2014-04-01").to_numpy()[:, None]
        cols.append(dom_features)
        regular = np.column_stack(cols)
        regular[event != "ordinary"] = 0.
        cols = [regular]
        cols.extend([event == e for e in ("holiday", "makeup", "return", "eve", "long_eve")])
        # Learn whether an unusual current level persists over a forecast month.
        # Context coefficients see only fixed-origin forecast examples: local
        # smoothed historical levels are unsuitable labels for persistence.
        adjusted = self.y / self.exposure
        change = adjusted[-14:].mean(axis=0) / adjusted[-42:-14].mean(axis=0) - 1.
        rate = self.train.mfd_7daily_yield
        stress = [max(0., rate.iat[-31] - rate.iat[-1]),
                  max(0., self.train.Interest_1_M.tail(10).mean() - 4.35)]
        context = np.r_[change, stress].clip(-1., 1.)
        persistence = np.exp2(-self.h/21.)[:, None] * context
        cols.append(np.vstack([np.zeros((self.n, len(context))), persistence]))
        return np.column_stack(cols)


class Calibration:
    """Caches settled training forecasts only within one outer invocation."""

    def __init__(self):
        self.blocks = {}

    def training(self, outer, half):
        t = outer.train
        cutoff = t.report_date.iloc[-1]
        dates = pd.date_range("2013-11-01", cutoff - pd.Timedelta(days=28), freq="14D")
        rows = []
        for origin in dates:
            key = (origin, half)
            if key not in self.blocks:
                n = t.report_date.searchsorted(origin, side="right")
                known = t.iloc[n:n+28]
                inner = Origin(t.iloc[:n], known)
                prior, _ = inner.forecast("eb", half)
                self.blocks[key] = (inner.glm_features()[inner.n:], known[list(TARGETS)].to_numpy(),
                                    prior, known.report_date.to_numpy(), known.is_workday.to_numpy(int))
            rows.append(self.blocks[key])
        x, truth, prior, days, group = (np.concatenate(part) for part in zip(*rows))
        age = (cutoff.to_datetime64() - days) / np.timedelta64(1, "D")
        mature = days >= np.datetime64("2014-04-01")
        weights = np.exp2(-age / half) * np.where(mature, 1., .20)
        return x, truth, prior, weights, group


def _loss_curve(relative, objective):
    """Normalized losses and d(loss)/d(relative error), including both joins."""
    a = np.abs(relative)
    if objective == "l1":
        return a, np.sign(relative)
    if objective == "huber":
        delta = .12
        return np.where(a <= delta, a*a/(2*delta), a-delta/2), np.clip(relative/delta, -1., 1.)
    eps = .012
    # C1 interpolation joins |r| exactly at eps and preserves the 30% cutoff.
    t = np.minimum(a / eps, 1.)
    error = np.where(a < eps, eps * (2*t*t - t**3), a)
    slope = (4*t - 3*t*t) * np.sign(relative)
    if objective != "steep":
        raise ValueError(f"Unknown GLM objective {objective!r}")
    power = np.maximum(0., 1. - error/.30)
    ex = np.exp(-6.*error)
    floor = np.exp(-1.8)
    raw = .5 * (np.maximum(0., ex-floor) / (1.-floor) + power**2)
    deriv = np.where(error < .30, -.5 * (6.*ex/(1.-floor) + 2.*power/.30), 0.)
    u = np.clip((.30-error)/.012, 0., 1.)
    taper = u*u*(3.-2.*u)
    d_taper = -6.*u*(1.-u)/.012
    # Scale by the common near-origin slope for comparable regularization
    # across the steep, Huber and absolute-error ablation objectives.
    scale = .5 * (6./(1.-floor) + 2./.30)
    return (1.-raw*taper)/scale, -(deriv*taper + raw*d_taper)*slope/scale


def _glm_objective(b, x, ratio, weights, norm_weights, group, objective, ridge):
    gain = np.exp(x @ b)
    mass = np.bincount(group, weights=norm_weights * gain)
    normalized = gain / mass[group]
    relative = ratio * normalized - 1.
    loss, derivative = _loss_curve(relative, objective)
    influence = weights * derivative * (relative + 1.)
    group_influence = np.bincount(group, weights=influence)
    centered = influence - norm_weights * normalized * group_influence[group]
    grad = x.T @ centered + ridge*b
    return weights @ loss + .5*ridge*(b@b), grad


def _fit_glm(x, future_x, truth, prior, weights, group, future_group, objective, ridge):
    weights = weights / weights.sum()
    norm = weights * prior
    norm /= np.bincount(group, weights=norm)[group]
    # L1 has a kink at each exact hit. Use a box-constrained subgradient
    # solve for that control, keeping the same features, bounds and penalty.
    method = "SLSQP" if objective == "l1" else "L-BFGS-B"
    options = {"ftol": 1e-11, "maxiter": 500}
    if method == "L-BFGS-B":
        options["gtol"] = 1e-8
        options["ftol"] = 1e-12
    fit = minimize(_glm_objective, np.zeros(x.shape[1]), args=(x, prior/truth, weights,
                   norm, group, objective, ridge), jac=True, method=method,
                   bounds=[(-.20, .20)]*x.shape[1], options=options)
    if not fit.success:
        raise RuntimeError(f"GLM {objective}: {fit.message}")
    denominator = np.bincount(group, weights=norm * np.exp(x @ fit.x))
    return np.exp(future_x @ fit.x) / denominator[future_group]


def _forecast(kind, train, future, cutoff, objective="steep"):
    train = train.loc[train.report_date <= pd.Timestamp(cutoff)].sort_values("report_date").reset_index(drop=True)
    future = future.loc[:, CAL]
    choices = [(half, m, ridge) for half in HALF_LIVES
               for m in ((False, True) if kind == "macro" else (False,))
               for ridge in ((.16, .65, 1.8) if kind == "glm" else (.36,))]
    block_scores = []
    blocks = []
    calibration = Calibration() if kind == "glm" else None
    # Boundaries are relative to this origin. Every complete 28-day block
    # settles before cutoff. Prefer recent mature blocks when available.
    for lag in (84, 56, 28):
        n = len(train) - lag
        if n < 56 or train.report_date.iat[n-1] < pd.Timestamp("2014-02-01"):
            continue
        valid = train.iloc[n:n+28]
        inner = Origin(train.iloc[:n], valid)
        truth = valid[list(TARGETS)].to_numpy()
        scores = []
        for k, (half, momentum, ridge) in enumerate(choices):
            pred, _ = inner.forecast(kind, half, momentum, objective, calibration, ridge)
            error = abs(pred/truth-1.)
            scores.append(30. * ((.5*score_exp(error) + .5*score_pow2(error)).mean(axis=0) @ WEIGHTS))
        block_scores.append(scores)
        blocks.append((str(inner.train.report_date.iloc[-1].date()), str(valid.report_date.iloc[-1].date())))
    points = np.mean(block_scores, axis=0) if blocks else np.zeros(len(choices))
    best = int(np.argmax(points))
    if kind == "glm" and len(blocks) >= 2:
        # Paired one-standard-error rule. A few settled months cannot reliably
        # distinguish nearby steep scores. Prefer stronger shrinkage when tied.
        gaps = points[best] - points
        paired = np.asarray(block_scores)[:, [best]] - block_scores
        eligible = np.flatnonzero(gaps <= paired.std(axis=0, ddof=1)/np.sqrt(len(blocks)) + 1e-12)
        best = max(eligible, key=lambda j: (choices[j][2], points[j]))
    half, momentum, ridge = choices[best]
    prediction, audit = Origin(train, future).forecast(kind, half, momentum, objective, calibration, ridge)
    result = pd.DataFrame(prediction, columns=PREDICTIONS)
    result.insert(0, "report_date", future.report_date.to_numpy())
    result.attrs["fit"] = dict(half_life=half, momentum=momentum, blocks=blocks,
                              ridge=ridge if kind == "glm" else None,
                              inner_scores={f"{h}d_m{int(m)}_l{l}": float(s)
                                            for (h, m, l), s in zip(choices, points)}, **audit)
    return result


def r2_a1_unbiased_eb_noqend(train, future, cutoff):
    return _forecast("eb", train, future, cutoff)


def r2_a2_macro_yield_eb(train, future, cutoff):
    return _forecast("macro", train, future, cutoff)


def r2_a3_convex_metric_arith_glm(train, future, cutoff, *, objective="steep"):
    return _forecast("glm", train, future, cutoff, objective)


def r2_a4_adaptive_pf_holiday(train, future, cutoff):
    return _forecast("pf", train, future, cutoff)


MODELS = {f.__name__: f for f in (r2_a1_unbiased_eb_noqend, r2_a2_macro_yield_eb,
                                  r2_a3_convex_metric_arith_glm, r2_a4_adaptive_pf_holiday)}
