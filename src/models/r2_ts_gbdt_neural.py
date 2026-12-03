"""W20C fixed-origin forecasts. Values stay in fen until the reporting boundary."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from scipy.interpolate import BSpline
from scipy.optimize import least_squares
from statsmodels.tsa.statespace.sarimax import SARIMAX
from threadpoolctl import threadpool_limits
from xgboost import XGBRegressor

from ..cv import PREDICTIONS
from ..data import TARGETS
from ..metrics import WEIGHTS, score_exp, score_pow2
from .family_c_stat_ts import BREAK, _local_reference, c2_sarimax_log_exog
from .wave35_champions import holiday_evidence


EVENTS = ["is_statutory_holiday", "is_makeup_workday", "is_pre_holiday_workday_1",
          "is_pre_holiday_workday_2", "is_post_holiday_workday_1", "is_post_holiday_workday_2",
          "is_pre_long_holiday_1", "is_pre_long_holiday_2"]
TREE_CAL = ["dow", "dom", "workday_idx_in_month", "workday_idx_from_month_end",
            "is_payday_exact", "is_payday_shifted", "interest_confirm_lag", *EVENTS]
CAL = ["report_date", "days_in_month", "holiday_len", "is_workday", "is_weekend",
       "is_month_end", "eval_slice", *TREE_CAL]
HISTORY = [*TARGETS, "consume_amt", "active_users", "yBalance", "mfd_7daily_yield", "Interest_1_M",
           "top5_purchase", "top5_redeem"]
REGIME = ["recent_consume_share", "active_users_growth_30d", "p_turn_recent", "r_turn_recent",
          "yield_drop_30d", "shibor_1m_excess"]
SEEDS = (11, 29, 47, 73, 101, 137, 173)


def _score(pred, truth):
    e = np.abs(pred / truth - 1)
    return float(15 * (score_exp(e) + score_pow2(e)).mean(axis=0) @ WEIGHTS)


def _ridge(x, y, w, penalty, huber=False):
    """Independent symmetric Huber IRLS (or ordinary arithmetic ridge) per flow."""
    result = []
    for target in y.T:
        weight = w.copy()
        for _ in range(5 if huber else 1):
            xtw = x.T * weight
            beta = np.linalg.solve(xtw @ x + np.diag(penalty), xtw @ target)
            if huber:
                err = np.abs(target - x @ beta)
                weight = w * np.minimum(1., .16 / np.maximum(err, 1e-9))
        result.append(beta)
    return np.stack(result, axis=1)


def _inner_origins(n):
    # Three settled, nonoverlapping direct 30-day forecasts; indices are exclusive.
    return (n - 90, n - 60, n - 30)


class Panel:
    """One immutable outer history and an explicit future calendar allowlist."""

    def __init__(self, train, future, cutoff):
        cutoff = pd.Timestamp(cutoff)
        train = train.loc[train.report_date <= cutoff, CAL + HISTORY].sort_values("report_date")
        self.n = len(train)
        self.cal = pd.concat([train[CAL], future[CAL]], ignore_index=True)
        self.dates = pd.DatetimeIndex(self.cal.report_date)
        if (self.n < 200 or self.dates[self.n - 1] != cutoff or
                not self.dates.equals(pd.date_range(self.dates[0], periods=len(self.dates)))):
            raise ValueError("Expected at least 200 consecutive observed days followed by the horizon")
        self.y = train[list(TARGETS)].to_numpy(float)
        self.hist = train[HISTORY].reset_index(drop=True)
        self.dow = self.cal.dow.to_numpy(int)
        self.weekend = self.dow >= 5
        self.work = self.cal.is_workday.to_numpy(bool)
        self.normal = self.cal.eval_slice.isin(["normal_workday", "normal_weekend"]).to_numpy()
        self.mature = self.dates >= "2014-03-01"
        dom = self.cal.dom.to_numpy()
        phase = (dom - 1) / self.cal.days_in_month.to_numpy()
        self.harmonics = np.column_stack([fn(k * 2 * np.pi * phase)
                                          for k in (1, 2) for fn in (np.sin, np.cos)])
        knots = np.r_[np.zeros(4), [.2, .4, .6, .8], np.ones(4)]
        self.spline = BSpline.design_matrix(phase, knots, 3).toarray()
        self.spline -= self.spline.mean(axis=1, keepdims=True)
        self.edges = np.column_stack([dom == 1, dom == 2, dom == self.cal.days_in_month,
                                      self.cal.workday_idx_in_month == 1,
                                      self.cal.workday_idx_from_month_end == 0])
        holiday = self.cal.is_statutory_holiday.to_numpy()
        self.events = np.column_stack([holiday & ~self.weekend, holiday & self.weekend,
                                       self.cal.holiday_len >= 7, self.cal[EVENTS[1:]]]).astype(float)
        self.pay = self.cal[["is_payday_exact", "is_payday_shifted"]].to_numpy(float)
        self.tree_cal = self.cal[TREE_CAL].to_numpy(float)
        self.role = self.dow.copy()
        makeup = self.cal.is_makeup_workday.to_numpy(bool)
        self.role[holiday & ~self.weekend] = 6
        self.role[makeup] = np.where(self.cal.is_post_holiday_workday_1[makeup], 0, 4)
        self.neural_cal = np.column_stack([np.eye(7)[self.dow], self.harmonics, self.events, self.pay, self.edges,
                                           self.tree_cal[:, 2:4] / 20.])
        self._levels = {}

    def cycle_start(self, n, months):
        # Match the full month-position mix even for a midmonth forecast origin.
        end = self.dates[n - 1] + pd.Timedelta(days=1)
        start = self.dates.searchsorted(end - pd.DateOffset(months=months))
        since_break = self.dates.searchsorted("2014-03-01")
        return max(start, since_break) if n - since_break >= 28 else start

    def levels(self, n):
        """Raw arithmetic group levels with partially pooled fast weekday effects."""
        if n in self._levels:
            return self._levels[n]
        fast = np.arange(self.cycle_start(n, 1), n)
        slow = np.arange(self.cycle_start(n, 2), n)
        past28 = np.arange(max(0, n - 28), n)
        groups, weekday = [], np.empty((7, 2))
        for weekend in (False, True):
            fast_group = fast[self.normal[fast] & (self.weekend[fast] == weekend)]
            slow_group = slow[self.normal[slow] & (self.weekend[slow] == weekend)]
            group = self.y[fast_group].mean(axis=0)
            slow_level = self.y[slow_group].mean(axis=0)
            idx28 = past28[self.normal[past28] & (self.weekend[past28] == weekend)]
            groups.append(self.y[idx28].mean(axis=0))
            # Purchase can have a few large retail inflow days. Pool two complete
            # cycles for its level while preserving the faster group-normalized DOW.
            level = np.array([slow_level[0], group[1]])
            for d in ((5, 6) if weekend else range(5)):
                f = fast_group[self.dow[fast_group] == d]
                s = slow_group[self.dow[slow_group] == d]
                prior = (self.y[s].sum(axis=0) + 3 * slow_level) / (len(s) + 3)
                weekday[d] = level * (self.y[f].sum(axis=0) / group + prior / slow_level) / (len(f) + 1)
        self._levels[n] = weekday, np.stack(groups)
        return self._levels[n]

    def regime(self, n):
        h = self.hist.iloc[:n]
        last = h.iloc[-28:]
        recent, previous = h.iloc[-30:], h.iloc[-60:-30]
        turnover = last[list(TARGETS)].sum().to_numpy() / last.yBalance.sum()
        # Rates in percentage points. Compare trailing weekly means a month apart.
        rate = h.mfd_7daily_yield
        drop = rate.iloc[-37:-30].mean() - rate.iloc[-7:].mean()
        shibor = h.Interest_1_M.iloc[-7:].mean() - h.Interest_1_M.iloc[-90:-7].median()
        return np.array([last.consume_amt.sum() / last.total_redeem_amt.sum(),
                         recent.active_users.mean() / previous.active_users.mean() - 1,
                         *turnover, drop, shibor])


def _seasonal(p, n, kind, half):
    """Fit slow event effects across regimes and fast weekday contrasts near the origin."""
    y = np.log(p.y[:n])
    ordinary, dow = p.normal[:n], p.dow[:n]
    level = np.column_stack([_local_reference(col, dow, ordinary)[0] for col in y.T])
    target = y - level
    days_ago = np.arange(n - 1, -1, -1)
    weekday = np.eye(7)[p.role]
    # Statutory weekday closures use their own effect, as do weekend closures.
    x = np.column_stack([weekday, p.events])
    weight = np.exp2(-days_ago / 150)
    beta = _ridge(x[:n], target, weight, [1.] * 7 + [1., 1., 3., 1.5, 2., 3., 2., 3., 6., 8.], True)
    shape = p.events @ beta[7:]
    basis = p.spline if kind == "gam" else p.harmonics
    # Separate pre-March DOM coefficients. The mature regime has its own shrunk shape.
    x = np.column_stack([weekday, basis * (~p.mature)[:, None], basis * p.mature[:, None], p.pay, p.edges])
    weight = np.exp2(-days_ago / half)
    penalty = np.r_[[1.] * 7, [3.] * basis.shape[1], [6.] * basis.shape[1], 6., 6., [2.] * 5]
    prior = np.zeros((x.shape[1], 2))
    prior[:7] = beta[:7]
    delta = _ridge(x[:n], target - shape[:n] - x[:n] @ prior, weight, penalty, True)
    # Dampen the monthly profile after the regime change, most strongly for purchase.
    start = 7 + basis.shape[1]
    delta[start:start + basis.shape[1]] *= [.55, .8]
    shape = shape + x @ (prior + delta)
    # Update DOW on a full recent cycle after removing the slow calendar shape.
    recent = np.arange(p.cycle_start(n, 1), n)
    residual = target - shape[:n]
    for d in range(7):
        use = recent[ordinary[recent] & (dow[recent] == d)]
        typical = recent[ordinary[recent] & ((dow[recent] >= 5) == (d >= 5))]
        correction = (residual[use].sum(axis=0) - len(use) * residual[typical].mean(axis=0)) / (len(use) + 2)
        shape[p.role == d] += correction
    return shape


def _state(y, exog, future):
    """Conditional AR(1) x SAR(1)[7] estimation, then exact state-space filtering."""
    r = y - exog
    def innovations(ab):
        a, b = ab
        errors = r[8:] - a * r[7:-1] - b * r[1:-7] + a * b * r[:-8]
        return np.r_[errors, .45 * ab]
    ab = least_squares(innovations, [.1, .1], bounds=(-.85, .85), loss="soft_l1", f_scale=.18).x
    model = SARIMAX(y, exog=exog[:, None], order=(1, 0, 0), seasonal_order=(1, 0, 0, 7),
                    concentrate_scale=True)
    fit = model.filter(np.r_[1., ab], cov_type="none")
    return fit.fittedvalues, fit.forecast(len(future), exog=future[:, None])


def _special_ts(p, n, end):
    """Retain the original C2 point forecasts on the rare calendar slices."""
    train = pd.concat([p.cal.iloc[:n], p.hist.iloc[:n]], axis=1)
    future = p.cal.iloc[n:end]
    projected = c2_sarimax_log_exog(train, future, p.dates[n-1])[PREDICTIONS].to_numpy(copy=True)
    long1 = future.is_pre_long_holiday_1.to_numpy()
    long2 = (future.is_pre_long_holiday_2 & ~future.is_makeup_workday).to_numpy()
    if long1.any() or long2.any():
        evidence = holiday_evidence(train, p.dates[n-1])
        projected[long1] *= np.exp(evidence["long1_log"])
        projected[long2] *= np.exp(evidence["long2_log"])
    return projected


def _stat_path(p, n, end, kind, half, cycles, special):
    shape = _seasonal(p, n, kind, half)
    logs = np.log(p.y[:n])
    adjusted = logs - shape[:n]
    local = pd.DataFrame(adjusted).ewm(halflife=10).mean().shift(1).to_numpy(copy=True)
    local[0] = adjusted[0]
    # A local constant over the calibration window makes the empirical mean respond
    # to the last observed level. It is also the level used throughout the forecast.
    starts = [p.cycle_start(n, cycles), p.cycle_start(n, 1)]
    origin_level = np.array([adjusted[start:, j].mean() for j, start in enumerate(starts)])
    for j, start in enumerate(starts):
        local[start:, j] = origin_level[j]
    hist_log = shape[:n] + local
    next_log = shape[n:end] + origin_level
    if kind == "sarimax":
        start = max(0, n - 140)
        for j in range(2):
            hist_log[start:, j], next_log[:, j] = _state(logs[start:, j], hist_log[start:, j], next_log[:, j])
    factors = []
    for work in (False, True):
        factor = []
        for j, start in enumerate(starts):
            idx = np.arange(start, n)
            use = idx[p.work[idx] == work]
            factor.append(float(np.mean(p.y[use, j] / np.exp(hist_log[use, j]))))
        next_log[p.work[n:end] == work] += np.log(factor)
        factors.append(factor)
    pred = np.exp(next_log)
    audit = dict(ordinary_off_work=factors)
    rare = p.cal.eval_slice.iloc[n:end].isin(["statutory_holiday", "pre_holiday_workday"]).to_numpy()
    if kind == "sarimax" and rare.any() and n - p.dates.searchsorted(BREAK) >= 14:
        if (n, end) not in special:
            special[n, end] = _special_ts(p, n, end)
        pred[rare] = special[n, end][rare]
        audit["preserved_c2_days"] = int(rare.sum())
    return pred, audit


def _stat(p, kind):
    candidates = [(half, cycles) for half in (21, 42) for cycles in (1, 2, 3)]
    scores = []
    special = {}
    for half, cycles in candidates:
        preds, truth = [], []
        for n in _inner_origins(p.n):
            preds.append(_stat_path(p, n, n + 30, kind, half, cycles, special)[0])
            truth.append(p.y[n:n + 30])
        scores.append(_score(np.vstack(preds), np.vstack(truth)))
    i = int(np.argmax(scores))
    half, cycles = candidates[i]
    pred, factors = _stat_path(p, p.n, len(p.cal), kind, half, cycles, special)
    return pred, dict(half_life=half, purchase_cycles=cycles, redeem_cycles=1, smear_off_work=factors,
                      candidates=candidates, inner_scores=scores)


@dataclass
class Block:
    origin: int
    dates: np.ndarray
    anchor: np.ndarray
    skip: np.ndarray
    tree: np.ndarray
    seq: np.ndarray
    regime: np.ndarray


class DirectHistory:
    """Feature blocks retain both origin and label date for purged rolling fits."""

    def __init__(self, p):
        self.p = p
        # Each historical ratio uses a weekday reference available the day before.
        # No expanding-origin anchor calls see labels that they will forecast.
        self.first = 35
        ref = np.array([p.levels(i)[0][p.role[i]] for i in range(self.first, p.n)])
        self.ratio = p.y[self.first:] / ref
        self.x = np.column_stack([p.events, p.harmonics, p.pay, p.edges])
        self.blocks = [self.block(n, min(n + 30, p.n)) for n in range(91, p.n, 7)]

    def block(self, n, end):
        p = self.p
        dates = np.arange(n, end)
        weekday, groups = p.levels(n)
        base = weekday[p.role[dates]]
        # Fit arithmetic ratio contrasts against contemporaneous ordinary dates.
        # Removing the local growth level stops early adoption from becoming a holiday effect.
        idx = np.arange(self.first, n)
        ratios = self.ratio[:n - self.first]
        normal_ratios = pd.DataFrame(ratios).where(p.normal[idx, None] * np.ones((1, 2), bool))
        center = normal_ratios.rolling(29, center=True, min_periods=2).mean().bfill().ffill().to_numpy()
        target = ratios / center - 1
        weight = np.exp2(-(n - 1 - idx) / 100)
        beta = _ridge(self.x[idx], target, weight, [2., 1., 3., 2., 3., 4., 2., 3., 7., 9.,
                                                     7., 7., 7., 7., 6., 6., 2., 2., 2., 2., 2.], True)
        beta[10:14] *= [.45, .75] if p.mature[n - 1] else 1.
        anchor = base * (1. + np.clip(self.x[dates] @ beta, -.65, .65))
        regime = p.regime(n)
        horizon = ((dates - n + 1) / 30.)[:, None]
        tree = np.column_stack([p.tree_cal[dates], horizon, np.tile(regime, (len(dates), 1))])
        # The neural skip uses fresh arithmetic weekday levels and the event prior.
        # The network estimates remaining calendar shape and horizon effects directly.
        skip = base * (1. + np.clip(p.events[dates] @ beta[:10], -.65, .65))
        history = np.r_[np.log(groups.ravel() / 1e8), regime * [3., 3., 10., 10., 1., 1.]]
        seq = np.column_stack([p.neural_cal[dates], horizon, horizon**2,
                               np.tile(history, (len(dates), 1))])
        return Block(n, dates, anchor, skip, tree, seq, regime)

    def training(self, n, kind):
        blocks = [b for b in self.blocks if b.origin < n]
        dates = np.concatenate([b.dates for b in blocks])
        use = dates < n
        dates = dates[use]
        x = np.vstack([getattr(b, kind) for b in blocks])[use]
        anchor = np.vstack([b.anchor if kind == "tree" else b.skip for b in blocks])[use]
        # Overlapping horizons share one observed label's total weight.
        weights = np.exp2(-(n - 1 - dates) / 75) / np.bincount(dates)[dates]
        if self.p.mature[n - 1]:
            weights *= np.where(self.p.mature[dates], 1., .25)
        result = x, self.p.y[dates] / anchor, weights / weights.mean()
        if kind == "seq":
            origins = np.concatenate([np.full(len(b.dates), b.origin) for b in blocks])[use]
            return (*result, _GroupCenter(self.p, dates, origins, anchor))
        return result


def _tree_update(history, block, macro):
    x, ratio, weights = history.training(block.origin, "tree")
    xf = block.tree
    if not macro:
        x, xf = x[:, :-2], xf[:, :-2]
    updates = []
    for j in range(2):
        # Fit the raw prior-origin residual; bound the deployed arithmetic update.
        target = ratio[:, j] - 1
        engines = (
            LGBMRegressor(n_estimators=40, num_leaves=7, max_depth=3, learning_rate=.045,
                          min_child_samples=25, reg_lambda=8, subsample=.85, subsample_freq=1,
                          colsample_bytree=.85, random_state=23, verbosity=-1, n_jobs=1),
            CatBoostRegressor(iterations=45, depth=3, learning_rate=.045, l2_leaf_reg=12,
                              loss_function="Huber:delta=0.20", random_seed=43, thread_count=1,
                              allow_writing_files=False, verbose=False),
            XGBRegressor(n_estimators=40, max_depth=3, learning_rate=.045, reg_lambda=12,
                         subsample=.8, colsample_bytree=.85, tree_method="hist", n_jobs=1,
                         random_state=67, objective="reg:pseudohubererror", huber_slope=.2,
                         base_score=0.),
        )
        predictions = []
        for engine in engines:
            engine.fit(x, target, sample_weight=weights)
            if isinstance(engine, LGBMRegressor):
                predictions.append(engine.booster_.predict(xf, num_threads=1))
            else:
                predictions.append(engine.predict(xf))
        updates.append(np.mean(predictions, axis=0))
    update = np.clip(np.column_stack(updates), -.25, .25)
    # Trees learn conditional purchase shape without reducing the recent arithmetic
    # group level in response to an earlier declining regime. Bound after centering.
    for off in (False, True):
        idx = block.dates
        mask = history.p.normal[idx] & (history.p.weekend[idx] == off)
        if mask.any():
            u = update[mask, 0]
            u -= np.average(u, weights=block.anchor[mask, 0])
            update[mask, 0] = u / max(1., np.max(np.abs(u)) / .25)
    return update


def _macro_safe(p, block, base, candidate):
    # At a calm origin a stress feature can qualify only if it does not lift
    # mean redemptions (all days and workdays from DOM 10) over its paired ablation.
    drop, excess = block.regime[-2:]
    if drop > .30 or excess > .60:
        return True
    work10 = p.work[block.dates] & (p.tree_cal[block.dates, 1] >= 10)
    return all(candidate[use, 1].mean() <= base[use, 1].mean()
               for use in (np.ones(len(work10), bool), work10) if use.any())


def _macro_audit(p, block, base, deployed, best_without, selected):
    work10 = p.work[block.dates] & (p.tree_cal[block.dates, 1] >= 10)
    def uplift(mask):
        return float(100 * (deployed[mask, 1].mean() / base[mask, 1].mean() - 1))
    return dict(yield_drop_pp=float(block.regime[-2]), shibor_excess_pp=float(block.regime[-1]),
                best_no_macro_inner_score=float(best_without), selected_inner_gain=float(selected-best_without),
                deployed_r_uplift_pct=uplift(np.ones(len(work10), bool)),
                deployed_wdR10_uplift_pct=uplift(work10) if work10.any() else None)


def _trees(p):
    history = DirectHistory(p)
    validation = [history.block(n, n + 30) for n in _inner_origins(p.n)]
    final = history.block(p.n, len(p.cal))
    blocks = validation + [final]
    updates = [[_tree_update(history, b, macro) for b in blocks] for macro in (False, True)]
    truth = np.vstack([p.y[b.dates] for b in validation])
    anchor = np.vstack([b.anchor for b in validation])
    candidates = []
    for macro in (False, True):
        for alpha in np.linspace(0., 1., 9):
            preds = []
            for i, b in enumerate(blocks):
                base = b.anchor * (1 + alpha * updates[0][i])
                pred = b.anchor * (1 + alpha * updates[int(macro)][i])
                preds.append(pred if _macro_safe(p, b, base, pred) else base)
            score = _score(np.vstack(preds[:-1]), truth)
            candidates.append((score, float(alpha), macro, preds))
    score, alpha, macro, preds = max(candidates, key=lambda row: row[0])
    delta = np.log(np.vstack(preds[:-1]) / anchor)
    error = np.log(truth / anchor)
    corr = [float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 1e-12 else None
            for a, b in zip(delta.T, error.T)]
    raw = np.log1p(np.vstack(updates[int(macro)][:-1]))
    raw_corr = [float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 1e-12 else None
                for a, b in zip(raw.T, error.T)]
    neutral_score = _score(anchor, truth)
    base = final.anchor * (1 + alpha * updates[0][-1])
    macro_audit = _macro_audit(p, final, base, preds[-1], max(s for s, _, m, _ in candidates if not m), score)
    return preds[-1], dict(alpha=alpha, macro_selected=macro, macro_used=bool(macro and alpha and
                           np.any(preds[-1] != base)), macro_audit=macro_audit,
                           inner_score=score, anchor_score=neutral_score, inner_gain=score-neutral_score,
                           update_vs_anchor_log_error_corr=corr, undamped_update_log_error_corr=raw_corr,
                           candidates=[(s, a, m) for s, a, m, _ in candidates])


class _GroupCenter:
    """Preserve each origin's arithmetic ordinary-workday and weekend skip totals."""

    def __init__(self, p, dates, origins, amounts):
        self.use = p.normal[dates]
        keys = origins[self.use] * 2 + p.weekend[dates[self.use]]
        _, self.ids = np.unique(keys, return_inverse=True)
        self.weight = amounts[self.use].copy()
        for j in range(2):
            total = np.bincount(self.ids, weights=self.weight[:, j])
            self.weight[:, j] /= total[self.ids]

    def apply(self, values, backward=False):
        out = values.copy()
        for j in range(2):
            v, w = values[self.use, j], self.weight[:, j]
            offsets = np.bincount(self.ids, weights=v if backward else v*w)
            out[self.use, j] -= offsets[self.ids] * (w if backward else 1.)
        return out


def _smooth_gradient(ratio, truth):
    """d negative half-exp/half-pow2 (unit score) / d arithmetic skip ratio."""
    relative = ratio / truth - 1.
    absolute = np.sqrt(relative**2 + .012**2)
    e = absolute - .012
    floor = np.exp(-1.8)
    exponential = np.exp(-6 * e)
    a = (exponential - floor) / (1 - floor)
    linear = 1 - e / .3
    # Smooth positive parts at the common zero-score boundary.
    da = .5 * (1 + a / np.sqrt(a*a + .01**2))
    root = np.sqrt(linear**2 + .01**2)
    positive = .5 * (linear + root)
    dlinear = .5 * (1 + linear / root)
    slope = .5 * (da * 6 * exponential / (1 - floor) + 2 * positive * dlinear / .3)
    return slope * relative / (absolute * truth)


def _net_path(training, block, p, seed, macro, epochs, eval_steps):
    """Full-batch analytical backpropagation through a bounded direct residual MLP."""
    x, truth, weights, train_center = training
    xf = block.seq
    if not macro:
        x, xf = x[:, :-2], xf[:, :-2]
    mean = np.average(x, axis=0, weights=weights)
    scale = np.maximum(.30, np.sqrt(np.average((x - mean)**2, axis=0, weights=weights)))
    x, xf = (np.clip((matrix - mean) / scale, -4., 4.) for matrix in (x, xf))
    target_center = _GroupCenter(p, block.dates, np.full(len(xf), block.origin), block.skip)
    rng = np.random.default_rng(seed)
    hidden = 10
    params = [rng.normal(0, .45 / np.sqrt(x.shape[1]), (x.shape[1], hidden)),
              np.zeros(hidden), rng.normal(0, .025, (hidden, 2)), np.zeros(2)]
    moments = [np.zeros_like(v) for v in params]
    variances = [np.zeros_like(v) for v in params]
    mass = weights[:, None] * WEIGHTS / weights.sum()

    def forward(features, center):
        w1, b1, w2, b2 = params
        h = np.tanh(features @ w1 + b1)
        v = np.tanh(h @ w2 + b2)
        return h, v, 1 + center.apply(.22 * v)

    paths = {}
    for epoch in range(1, epochs + 1):
        h, v, ratio = forward(x, train_center)
        grad = train_center.apply(mass * _smooth_gradient(ratio, truth), backward=True)
        dz = .22 * (1 - v*v) * grad
        dh = (dz @ params[2].T) * (1 - h*h)
        gradients = [x.T @ dh, dh.sum(axis=0), h.T @ dz, dz.sum(axis=0)]
        for k, g in enumerate(gradients):
            if k in (0, 2):
                g += .025 * params[k]
            moments[k] = .9 * moments[k] + .1 * g
            variances[k] = .99 * variances[k] + .01 * g*g
            params[k] -= .009 * (moments[k] / (1 - .9**epoch)) / (
                np.sqrt(variances[k] / (1 - .99**epoch)) + 1e-8)
        if epoch in eval_steps:
            paths[epoch] = block.skip * forward(xf, target_center)[2]
    return paths


def _sequence(p):
    history = DirectHistory(p)
    validation = [history.block(n, n + 30) for n in _inner_origins(p.n)]
    final = history.block(p.n, len(p.cal))
    steps = (2, 4, 8, 16, 28, 44)
    # Collect the actual bag at every early-stopping checkpoint on purged origins.
    # Labels of all seven training sets end before the first validation label.
    scores = []
    bags = []
    truth = np.vstack([p.y[b.dates] for b in validation])
    for macro in (False, True):
        folds = []
        for block in validation:
            training = history.training(block.origin, "seq")
            paths = [_net_path(training, block, p, seed, macro, steps[-1], steps) for seed in SEEDS]
            folds.append({e: np.mean([path[e] for path in paths], axis=0) for e in steps})
        bags.append(folds)
        for e in steps:
            validated = [f[e] for f in folds]
            if macro:
                validated = [v if _macro_safe(p, b, base[e], v) else base[e]
                             for b, base, v in zip(validation, bags[0], validated)]
            scores.append((_score(np.vstack(validated), truth), e, macro))
    score, epoch, macro = max(scores, key=lambda row: row[0])
    training = history.training(p.n, "seq")

    def refit(use_macro):
        paths = [_net_path(training, final, p, seed, use_macro, epoch, [epoch]) for seed in SEEDS]
        return np.mean([path[epoch] for path in paths], axis=0)

    base = refit(False)
    pred = refit(True) if macro else base
    used = macro and _macro_safe(p, final, base, pred)
    deployed = pred if used else base
    macro_audit = _macro_audit(p, final, base, deployed, max(s for s, _, m in scores if not m), score)
    return deployed, dict(epoch=epoch, seeds=SEEDS, macro_selected=macro, macro_audit=macro_audit,
                          macro_used=bool(used), inner_score=score, candidates=scores)


def _predict(train, future, cutoff, kind):
    panel = Panel(train, future, cutoff)
    with threadpool_limits(limits=1):
        if kind == "tree":
            values, audit = _trees(panel)
        elif kind == "seq":
            values, audit = _sequence(panel)
        else:
            values, audit = _stat(panel, kind)
    result = pd.DataFrame(values, columns=PREDICTIONS)
    result.insert(0, "report_date", panel.dates[panel.n:])
    audit["inner_origins"] = [str(panel.dates[i - 1].date()) for i in _inner_origins(panel.n)]
    result.attrs["inner_selection"] = audit
    return result


def r2_c1_sarimax_unbiased_noqend(train_df, future_df, cutoff_date):
    return _predict(train_df, future_df, cutoff_date, "sarimax")


def r2_e1_spline_gam_convex_noqend(train_df, future_df, cutoff_date):
    return _predict(train_df, future_df, cutoff_date, "gam")


def r2_d1_gbdt_convex_resid_blend(train_df, future_df, cutoff_date):
    return _predict(train_df, future_df, cutoff_date, "tree")


def r2_g1_seq_direct_convex_net(train_df, future_df, cutoff_date):
    return _predict(train_df, future_df, cutoff_date, "seq")


MODELS = {fn.__name__: (family, fn) for family, fn in (
    ("r2_stat_ts", r2_c1_sarimax_unbiased_noqend),
    ("r2_spline_gam", r2_e1_spline_gam_convex_noqend),
    ("r2_gbdt", r2_d1_gbdt_convex_resid_blend),
    ("r2_neural_seq", r2_g1_seq_direct_convex_net),
)}
