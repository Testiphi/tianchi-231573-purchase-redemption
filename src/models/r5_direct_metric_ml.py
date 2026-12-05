"""W25C. Positive, fixed-origin structural forecasts with bounded learned corrections."""

from dataclasses import dataclass
from hashlib import sha256
import random

import numpy as np
import pandas as pd

from src.cv import PREDICTIONS
from src.data import TARGETS
from src.metrics import WEIGHTS


IDS = {"gbdt": "r5_d1_gbdt_direct_metric_resid", "neural": "r5_d2_neural_direct_metric_resid"}
LIMIT = .22
TREE_SEEDS = (19, 43, 71, 109, 157)
NET_SEEDS = tuple(401 + 17 * i for i in range(15))
NEAR_ZERO, TAPER, CUTOFF = .015, .285, .30
CAP_EXP = np.exp(-6 * CUTOFF)
CAL = (
    "dow", "dom", "dom_from_end", "dom_frac", "is_weekend", "is_workday",
    "is_month_start", "is_month_end", "is_payday_exact", "is_payday_shifted",
    "dom_x_weekend", "workday_idx_in_month", "workday_idx_from_month_end",
    "is_statutory_holiday", "holiday_len", "holiday_day_idx", "is_makeup_pre_sun",
    "is_makeup_post_sun", "is_makeup_sat", "is_pre_holiday_workday_1",
    "is_pre_long_holiday_1", "is_pre_long_holiday_2", "is_post_holiday_workday_1",
    "dom_sin", "dom_cos", "dom_sin2", "dom_cos2", "dow_sin", "dow_cos",
)
CONTEXT = (
    "consume_share", "cat4_share", "cat4_z7", "active_users_growth_28d", "yield_drop_30d",
    "shibor_1m_excess", "shibor_1w_excess", "purchase_turnover", "redeem_turnover",
    "top5_purchase_ratio", "top5_redeem_ratio", "recent_we_wd_ratio_p", "recent_we_wd_ratio_r",
    *(f"momentum_{window}d_{side}" for window in (7, 14, 28) for side in ("p", "r")),
)
CAL_HISTORY = ("phase_residual_p", "phase_residual_r", "phase_x_day_residual_p", "phase_x_day_residual_r")
FEATURES = (*CAL, "h", *CONTEXT, *CAL_HISTORY)
DOM_INPUT = tuple(FEATURES.index(s) for s in (
    "dom", "dom_from_end", "dom_frac", "is_month_start", "is_month_end", "is_payday_exact",
    "is_payday_shifted", "workday_idx_in_month", "workday_idx_from_month_end",
    "dom_sin", "dom_cos", "dom_sin2", "dom_cos2"))
DAY_INPUT = tuple(FEATURES.index(s) for s in (
    "dow", "is_weekend", "is_workday", "holiday_len", "holiday_day_idx", "is_makeup_pre_sun",
    "is_makeup_post_sun", "is_makeup_sat", "is_pre_holiday_workday_1", "is_pre_long_holiday_1",
    "is_pre_long_holiday_2", "is_post_holiday_workday_1", "dow_sin", "dow_cos"))


def _interior(e, xp=np):
    u = 1 - e / CUTOFF
    return .5 * u ** 1.5 + .25 * u ** 2 + .25 * (xp.exp(-6 * e) - CAP_EXP) / (1 - CAP_EXP)


def _slope(e):
    u = 1 - e / CUTOFF
    return -(.75 * np.sqrt(u) + .5 * u) / CUTOFF - 1.5 * np.exp(-6 * e) / (1 - CAP_EXP)


# Cubic Hermite bridge from the unmodified curve/slope at .285 to (0, 0) at .30.
SPAN = CUTOFF - TAPER
END_VALUE = _interior(TAPER)
END_TANGENT = -SPAN * _slope(TAPER)
BRIDGE_A, BRIDGE_B = 3 * END_VALUE - END_TANGENT, END_TANGENT - 2 * END_VALUE


def _smooth_error(a):
    t = (a / NEAR_ZERO).clip(0, 1)
    return a * (2 * t - t * t)


def smooth_score(log_ratio, xp=np):
    """Unit score. Identical NumPy/Torch graph for training and inner selection."""
    e = _smooth_error(abs(xp.expm1(log_ratio)))
    t = ((CUTOFF - e) / SPAN).clip(0, 1)
    return xp.where(e < TAPER, _interior(e.clip(0, TAPER), xp), t * t * (BRIDGE_A + BRIDGE_B * t))


def loss_derivatives(raw, label):
    """Exact first/second raw-margin derivatives before the Newton Hessian floor."""
    b = np.tanh(raw / LIMIT)
    log_ratio = LIMIT * b - label  # label = log(truth / frozen anchor)
    r = np.expm1(log_ratio)
    a = abs(r)
    e = _smooth_error(a)
    t = (a / NEAR_ZERO).clip(0, 1)
    de = np.sign(r) * (4 * t - 3 * t * t)
    dde = np.where(a < NEAR_ZERO, (4 - 6 * t) / NEAR_ZERO, 0.)
    z = e.clip(0, TAPER)
    ds = _slope(z)
    dds = (.375 / np.sqrt(1 - z / CUTOFF) + .5) / CUTOFF ** 2 + 9 * np.exp(-6*z)/(1-CAP_EXP)
    u = ((CUTOFF - e) / SPAN).clip(0, 1)
    ds = np.where(e < TAPER, ds, -(2 * BRIDGE_A * u + 3 * BRIDGE_B * u*u) / SPAN)
    dds = np.where(e < TAPER, dds, np.where(e < CUTOFF, (2*BRIDGE_A + 6*BRIDGE_B*u)/SPAN**2, 0.))
    link = 1 - b*b
    dr = (r + 1) * link
    ddr = dr * (link - 2 * b / LIMIT)
    g = -ds * de * dr
    h = -dds * (de * dr)**2 - ds * (dde * dr**2 + de * ddr)
    return g, h


def _calendar(frame):
    c = frame.copy(deep=False)
    pre = c.days_to_next_holiday < c.days_since_prev_holiday
    phase = 2 * np.pi * (c.dom - 1) / c.days_in_month
    week = 2 * np.pi * c.dow / 7
    c = c.assign(dom_x_weekend=(c.is_payday_exact | c.is_month_end) & (c.dow >= 4),
                 is_makeup_pre_sun=c.is_makeup_sun & pre, is_makeup_post_sun=c.is_makeup_sun & ~pre,
                 dom_sin=np.sin(phase), dom_cos=np.cos(phase), dom_sin2=np.sin(2*phase),
                 dom_cos2=np.cos(2*phase), dow_sin=np.sin(week), dow_cos=np.cos(week))
    event = np.select([c.is_statutory_holiday & (c.holiday_len >= 7), c.is_statutory_holiday,
                       c.is_makeup_pre_sun, c.is_makeup_post_sun, c.is_makeup_sat,
                       c.is_pre_long_holiday_1, c.is_pre_long_holiday_2, c.is_pre_holiday_workday_1,
                       c.is_post_holiday_workday_1], np.arange(1, 10), default=0)
    return c[list(CAL)].to_numpy(float), event


# Relative to a typical Mon–Thu. Sparse holiday classes borrow three days of prior mass.
EVENT_PRIOR = np.log([[1., 1.], [.55, .49], [.61, .54], [.84, .87], [.94, 1.0],
                      [.87, .91], [.81, .83], [.94, .97], [.83, .86], [1.03, 1.08]])
WEEK_PRIOR = np.log([[1.04, 1.05], [1.02, 1.02], [1., 1.], [.99, .99],
                     [.84, .87], [.65, .60], [.64, .62]])


def _context(t):
    def recent(s, days=7):
        return s.rolling(days, min_periods=1).mean()

    def ratio(a, b):
        return recent(a) / recent(b).clip(lower=1.)

    cat = recent(t.category4 / t.active_users)
    prior = cat.shift(7).rolling(60, min_periods=7)
    center = prior.median()
    mad = prior.apply(lambda v: np.median(np.abs(v - np.median(v))), raw=True)
    z = (cat - center) / np.maximum(1.4826 * mad, .035 * center).clip(lower=1e-8)
    users = recent(t.active_users)
    rate = recent(t.mfd_7daily_yield)
    def excess(s):
        return recent(s) - s.shift(7).rolling(60, min_periods=7).median()

    components = [ratio(t.consume_amt, t.total_redeem_amt), ratio(t.category4, t.total_redeem_amt),
                  z.clip(-12, 12), users/users.shift(28)-1, rate.shift(30)-rate,
                  excess(t.Interest_1_M), excess(t.Interest_1_W), ratio(t.total_purchase_amt, t.tBalance),
                  ratio(t.total_redeem_amt, t.tBalance), ratio(t.top5_purchase, t.total_purchase_amt),
                  ratio(t.top5_redeem, t.total_redeem_amt)]
    return pd.concat(components, axis=1).fillna(0.).to_numpy(float)


@dataclass
class Origin:
    dow: np.ndarray
    dom: np.ndarray
    event: np.ndarray
    level: np.ndarray
    local_level: np.ndarray
    redeem_step: float
    context: np.ndarray
    phase_effect: np.ndarray
    interaction: np.ndarray


class History:
    """n always means the number of observed days available at a specific origin."""
    def __init__(self, train, future, cutoff):
        t = train.loc[train.report_date <= cutoff].sort_values("report_date", ignore_index=True)
        if t.report_date.iat[-1] != cutoff or not future.report_date.iloc[0] == cutoff + pd.Timedelta(days=1):
            raise ValueError("Origin does not meet the forecast horizon")
        calendar_fields = [s for s in CAL if s not in {
            "dom_x_weekend", "is_makeup_pre_sun", "is_makeup_post_sun",
            "dom_sin", "dom_cos", "dom_sin2", "dom_cos2", "dow_sin", "dow_cos"}]
        fields = ["report_date", "is_makeup_sun", "days_to_next_holiday", "days_since_prev_holiday",
                  "days_in_month", *calendar_fields]
        c = pd.concat([t[fields], future[fields]], ignore_index=True)
        self.dates = pd.DatetimeIndex(c.report_date)
        if not self.dates.equals(pd.date_range(self.dates[0], periods=len(c))):
            raise ValueError("Expected consecutive calendar days")
        self.cal, self.event = _calendar(c)
        self.dow = c.dow.to_numpy(int)
        self.dom = c.dom.to_numpy(int) - 1
        self.phase = np.select([c.dom_from_end == 0, c.dom_from_end <= 2, c.dom == 1,
            c.dom <= 3, c.is_payday_exact, c.is_payday_shifted], np.arange(1, 7), default=0)
        self.day_type = np.select([c.is_statutory_holiday, c.is_makeup_sun | c.is_makeup_sat,
            self.event != 0, c.dow >= 5, c.dow == 4, c.dow == 0], np.arange(1, 7), default=0)
        self.n = len(t)
        self.y = np.log(t[list(TARGETS)].to_numpy(float))
        normal = (self.event[:self.n] == 0) & (self.dow[:self.n] < 4)
        # One-sided local workday level; even a historical row never consumes a later flow.
        local = pd.DataFrame(self.y).where(pd.Series(normal), axis=0).rolling(21, min_periods=1).median()
        local = local.fillna(pd.DataFrame(self.y).expanding().median())
        self.relative = (self.y - local.to_numpy()).clip(-1.2, 1.2)
        self.context = _context(t)
        self.consume = t.consume_amt.to_numpy(float)
        self.mature = np.asarray(self.dates[:self.n] >= "2014-03-01")
        self.june = np.asarray((self.dates[:self.n] >= "2014-06-01") & (self.dates[:self.n] <= "2014-06-30"))
        self.origins = {}
        self.batches = {}

    def origin(self, n):
        if n in self.origins:
            return self.origins[n]
        if n < 56 or n > self.n:
            raise ValueError("Insufficient or unsettled anchor history")
        dow, dom, event = self.dow[:n], self.dom[:n], self.event[:n]
        observed = self.y[:n]
        age = np.arange(n-1, -1, -1)
        mature = np.where(self.mature[:n] == self.mature[n-1], 1., .32)
        weights = np.exp2(-age/45) * mature * (event == 0)
        rel = self.relative[:n]
        weekday = np.stack([(weights[dow == k] @ rel[dow == k] + 1.5*WEEK_PRIOR[k])
                            / (weights[dow == k].sum()+1.5) for k in range(7)])
        weekday -= weekday[:4].mean(axis=0)
        # Adjacent DOMs share half an observation. Four log-neutral pseudo-days regularize the fit.
        residual = (rel - weekday[dow]).clip(-.35, .35)
        w = np.exp2(-age/90) * mature * (event == 0)
        mass = np.bincount(dom, weights=w, minlength=31)
        dom_sum = np.stack([np.bincount(dom, weights=w*s, minlength=31) for s in residual.T], axis=1)
        kernel = [.5, 1., .5]
        dom_terms = np.stack([np.convolve(s, kernel, "same") for s in dom_sum.T], axis=1)
        # Remove common drift in the local detrending denominator before fitting DOM.
        center = dom_sum.sum(axis=0) / max(w.sum(), 1.)
        mass = np.convolve(mass, kernel, "same")[:, None]
        dom_terms = (dom_terms - mass*center) / (mass+4)
        event_terms = EVENT_PRIOR.copy()
        for k in range(1, len(event_terms)):
            mask = event == k
            wk = np.exp2(-age[mask]/160)
            event_terms[k] = (wk @ (rel[mask]-dom_terms[dom[mask]]) + 3*EVENT_PRIOR[k]) / (wk.sum()+3)
        shape = np.where((event == 0)[:, None], weekday[dow], event_terms[event]) + dom_terms[dom]
        adj = observed - shape
        # Estimate June's realized abnormal level against preceding ordinary May days.
        # Strip only from observed June rows; no forecast month or Q-end code enters the level.
        june = self.june[:n]
        if june.any():
            left = np.flatnonzero(june)[0]
            post = june & (event == 0)
            if post.any():
                premium = np.median(adj[post], axis=0) - np.median(adj[left-35:left], axis=0)
                premium = np.clip(premium, [-.13, 0.], [.13, .37]) * post.sum() / (post.sum()+7.)
                adj[june] -= premium
        levels = []
        for span in (14, 28, 56):
            # Target-specific quantiles shrink towards the symmetric median in short windows.
            q = .5 + (np.array([.52, .44])-.5) * span/(span+10)
            levels.append([np.quantile(adj[-span:, j], q[j]) for j in range(2)])
        level = np.array([.33, .47, .20]) @ levels
        context = self.context[n-1]
        gate = np.clip((context[2]-2.)/3., 0, 1)
        change = self.consume[n-7:n].mean() - self.consume[n-49:n-7].mean()
        step = gate * np.clip(change / np.exp(level[1]), 0., .20) * .65
        # Weekend retention and 7/14/28-day growth are frozen at this origin.
        plain = (event == 0) & (age < 28)
        we, wd = plain & (dow >= 5), plain & (dow < 5)
        retention = np.exp(np.median(observed[we], axis=0)-np.median(observed[wd], axis=0))
        ratios = [np.exp((np.median(adj[-s:], axis=0)-np.median(adj[-2*s:-s], axis=0)).clip(-1,1))
                  for s in (7, 14, 28)]
        # Residual target encodings are fitted *again* at each sample's own issue date.
        # Shrink sparse joint cells to the corresponding month-phase estimate.
        dw = np.exp2(-age/65) * mature
        centered = (rel-shape).clip(-.30, .30)
        centered -= np.average(centered, axis=0, weights=dw)
        def grouped(keys, size):
            mass = np.bincount(keys, weights=dw, minlength=size)[:,None]
            sums = np.column_stack([np.bincount(keys, weights=dw*s, minlength=size) for s in centered.T])
            return sums, mass
        phase = self.phase[:n]
        sums, mass = grouped(phase, 7)
        phase_effect = sums/(mass+5)
        sums, mass = grouped(phase*7+self.day_type[:n], 49)
        interaction = (sums-mass*np.repeat(phase_effect, 7, axis=0))/(mass+6)
        result = Origin(weekday, dom_terms, event_terms, level, np.median(adj[-10:], axis=0),
                        float(step), np.concatenate([context, retention, *ratios]), phase_effect, interaction)
        self.origins[n] = result
        return result

    def rows(self, n, count, local=False, offset=0):
        origin = self.origin(n)
        ix = np.arange(n+offset, n+offset+count)
        event = self.event[ix]
        shape = np.where((event == 0)[:, None], origin.dow[self.dow[ix]], origin.event[event])
        level = origin.local_level if local else origin.level
        base = shape + origin.dom[self.dom[ix]] + level
        retention = np.where(self.cal[ix, CAL.index("is_statutory_holiday")], .72,
                             np.where(self.cal[ix, CAL.index("is_workday")], 1., .88))
        base[:, 1] += np.log1p(origin.redeem_step * retention)
        phase = self.phase[ix]
        x = np.column_stack([self.cal[ix], ix-n+1, np.broadcast_to(origin.context, (count, len(CONTEXT))),
                             origin.phase_effect[phase], origin.interaction[phase*7+self.day_type[ix]]])
        return x, base, ix

    def similarity(self, issues, n):
        """Origin-to-origin similarity, never the regime on a later label date."""
        # User growth, yield change, cat4 intensity, and both flows' 14-day momentum.
        cols = [CONTEXT.index(s) for s in ("active_users_growth_28d", "yield_drop_30d", "cat4_z7",
                                           "momentum_14d_p", "momentum_14d_r")]
        query = self.origin(n).context[cols]
        states = np.stack([self.origin(int(k)).context[cols] for k in np.unique(issues)])
        z = (states-query)/np.array([.15, .50, 3., .22, .22])
        w = 1/(1+np.square(z).sum(axis=1))
        return w[np.searchsorted(np.unique(issues), issues)]

    def training(self, n):
        batches, ends = [], []
        def collect(k, count, local, offset=0):
            key = (k, count, local, offset)
            if key not in self.batches:
                x, base, ix = self.rows(k, count, local, offset)
                self.batches[key] = (x, self.y[ix]-base, ix)
            batches.append(self.batches[key])
            ends.append(local)

        for k in range(56, n):
            collect(k, 1, True)
        # A 7/14/28-day stride aliases h with DOW. Cycle all weekdays, and add
        # the operational month-start and mid-month issues as exact DOM analogues.
        possible = np.arange(56, n-27)
        anchored = possible[np.isin(self.dom[possible], [0, 15])]
        block_starts = np.union1d(np.arange(56, n-27, 13), anchored)
        for k in block_starts:
            collect(k, 28, False)
            # H29/30 enter as a pair only when both have settled.
            if k+30 <= n:
                collect(k, 2, False, 28)
        x, label, ix = (np.concatenate(parts) for parts in zip(*batches))
        if ix.max() >= n:
            raise ValueError("Training response crosses forecast origin")
        local = np.repeat(ends, [len(b[2]) for b in batches])
        # Each observed day gets one unit of mass per source, regardless of block overlap.
        repeats = np.bincount(ix[~local], minlength=n)
        mass = np.where(local, .55, .45/np.maximum(repeats[ix], 1))
        issues = ix-x[:, FEATURES.index("h")].astype(int)+1
        regime = np.where(self.mature[issues-1] == self.mature[n-1], 1., .12)
        mass *= np.exp2(-(n-1-ix)/90) * regime * self.similarity(issues, n)
        return x, label, mass/mass.mean(), dict(local_rows=int(local.sum()), block_rows=int((~local).sum()),
            blocks_28=len(block_starts), block_first_dow_counts=np.bincount(self.dow[block_starts], minlength=7).tolist(),
            max_training_label=str(self.dates[ix.max()].date()))


def _trees(x, labels, mass, query):
    import lightgbm as lgb
    import xgboost as xgb
    from catboost import CatBoostRegressor

    def objective(raw, dataset):
        grad, hess = loss_derivatives(raw, dataset.get_label())
        w = dataset.get_weight()
        return w*grad, w*np.maximum(hess, 12.)

    total = np.zeros((len(query), 2))
    dq = xgb.DMatrix(query, nthread=1)
    for side, label in enumerate(labels.T):
        lset = lgb.Dataset(x, label=label, weight=mass, free_raw_data=False,
                           params={"max_bin": 31, "feature_pre_filter": False})
        xset = xgb.DMatrix(x, label=label, weight=mass, nthread=1)
        sensitivity = abs(loss_derivatives(np.zeros_like(label), label)[0])
        cat_weight = mass * (.12 + sensitivity / max(sensitivity.mean(), .01))
        for i, seed in enumerate(TREE_SEEDS):
            depth = 3 + i % 2
            params = dict(objective=objective, verbosity=-1, num_threads=1, deterministic=True,
                          force_col_wise=True, seed=seed, feature_fraction_seed=seed, bagging_seed=seed,
                          feature_fraction=.7, max_depth=depth, num_leaves=2**depth, max_bin=31,
                          min_data_in_leaf=20, min_sum_hessian_in_leaf=5, lambda_l2=10,
                          learning_rate=.075, bagging_fraction=.85, bagging_freq=1)
            light = lgb.train(params, lset, num_boost_round=32)
            lraw = light.predict(query, raw_score=True, num_threads=1)
            booster = xgb.train(dict(tree_method="hist", max_bin=31, max_depth=depth,
                         nthread=1, seed=seed, subsample=.85, colsample_bytree=.7, reg_lambda=10.,
                         min_child_weight=220., eta=.075, base_score=0., disable_default_eval_metric=True),
                         xset, num_boost_round=32, obj=objective)
            xraw = booster.predict(dq, output_margin=True)
            # CatBoost's permitted approximation: direct metric sensitivity at the anchor
            # weights clipped log-ratio regression, with a small floor for saturated observations.
            cat = CatBoostRegressor(iterations=45, depth=depth, learning_rate=.055, l2_leaf_reg=10.,
                    rsm=.7, loss_function="RMSE", boost_from_average=False, random_seed=seed,
                    grow_policy="Depthwise", min_data_in_leaf=20, thread_count=1, verbose=False,
                    allow_writing_files=False, border_count=31)
            cat.fit(x, label.clip(-LIMIT, LIMIT), sample_weight=cat_weight)
            cpred = cat.predict(query, thread_count=1).clip(-LIMIT, LIMIT)
            total[:, side] += (LIMIT * (np.tanh(lraw/LIMIT) + np.tanh(xraw/LIMIT)) + cpred)
    return total / (3*len(TREE_SEEDS))


def _networks(x, labels, mass, query):
    import torch
    from torch import nn

    class CalendarNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.dom = nn.Linear(len(DOM_INPUT), 12)
            self.day = nn.Linear(len(DAY_INPUT), 12)
            self.hidden = nn.Sequential(nn.Linear(x.shape[1]+12, 48), nn.LayerNorm(48), nn.SiLU(),
                    nn.Dropout(.25), nn.Linear(48, 24), nn.LayerNorm(24), nn.SiLU(), nn.Dropout(.25))
            self.output = nn.Linear(24, 2)
            nn.init.normal_(self.output.weight, std=.015)
            nn.init.zeros_(self.output.bias)

        def forward(self, data):
            interaction = torch.tanh(self.dom(data[:, DOM_INPUT])) * torch.sigmoid(self.day(data[:, DAY_INPUT]))
            hidden = self.hidden(torch.cat([data, interaction], dim=1))
            return LIMIT * torch.tanh(self.output(hidden))

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    # All moments are fitted on the authorized training rows, with their training mass.
    mean = np.average(x, axis=0, weights=mass)
    std = np.sqrt(np.average((x-mean)**2, axis=0, weights=mass)).clip(.006)
    tensor = lambda a: torch.as_tensor(a, dtype=torch.float32, device="cpu")
    tx, tq = (tensor(((a-mean)/std).clip(-5, 5)) for a in (x, query))
    labels, probs, sides = tensor(labels), tensor(mass/mass.sum()), tensor(WEIGHTS)
    result = np.zeros((len(query), 2))
    for seed in NET_SEEDS:
        torch.manual_seed(seed)
        net = CalendarNet()
        opt = torch.optim.AdamW(net.parameters(), lr=.003, weight_decay=.01)
        epochs = 28
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=.00025)
        # Probability-proportional sampling optimizes the recency/maturity-weighted loss.
        for _ in range(epochs):
            ids = torch.multinomial(probs, min(160, len(x)), replacement=True)
            delta = net(tx[ids])
            loss = ((1-smooth_score(delta-labels[ids], torch) + 1.5*delta.square()) * sides).sum(1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2.)
            opt.step()
            sched.step()
        net.eval()
        with torch.no_grad():
            result += net(tq).double().numpy()
    return result / len(NET_SEEDS)


class Forecaster:
    """Memoize only identical training + query bytes; audit passes use entirely fresh instances."""
    def __init__(self, family):
        self.family = family
        self.cache = {}
        self.receipts = {}
        self.controls = {}

    def raw(self, history, n, count):
        x, label, weight, counts = history.training(n)
        query, base, ix = history.rows(n, count)
        digest = sha256()
        for arr in (x, label, weight, query):
            digest.update(str(arr.shape).encode())
            digest.update(np.ascontiguousarray(arr).view(np.uint8))
        key = digest.digest()
        if key not in self.cache:
            random.seed(251573)
            np.random.seed(251573)
            fit = _trees if self.family == "gbdt" else _networks
            correction = fit(x, label, weight, query)
            if not np.isfinite(correction).all() or (abs(correction) > LIMIT).any():
                raise ValueError("Invalid bounded correction")
            self.cache[key] = correction
        return base, self.cache[key], ix, counts

    def __call__(self, train, future, cutoff):
        hist = History(train, future, cutoff)
        n = hist.n
        # Four disjoint 28-day validation blocks. Each unshrunk bag is refitted on
        # its own earlier history, including a separately fitted neural standardizer.
        possible = np.arange(112, n-27)
        # Match calendar position (e.g. month-start or day 16) without forcing
        # a common weekday. Each historical block has 28 fully realized labels.
        wanted_dom = np.minimum(hist.dates[n].day, hist.dates[possible].days_in_month)
        origins = possible[hist.dates[possible].day == wanted_dom][-4:]
        grid = np.linspace(0., 1., 21)
        scores = np.zeros((len(grid), 2))
        details = []
        weight_sum = 0.
        for k in origins:
            base, delta, ix, counts = self.raw(hist, k, 28)
            if ix[-1] >= n:
                raise ValueError("Unsettled inner validation block")
            logs = (base-hist.y[ix])[None, :, :] + grid[:, None, None]*delta
            # Adoption-period validation does not identify shrinkage in the mature regime.
            # When no comparable block has settled the score is tied, choosing zero.
            weight = (float(hist.mature[k-1] == hist.mature[n-1]) * np.exp2(-(n-28-k)/42)
                      * hist.similarity(np.array([k]), n)[0])
            scores += weight * smooth_score(logs).mean(axis=1)
            weight_sum += weight
            details.append(dict(origin=str(hist.dates[k-1].date()), end=str(hist.dates[ix[-1]].date()),
                                calibration_weight=float(weight), **counts))
        base, delta, _, counts = self.raw(hist, n, len(future))
        # The 45/55 objective separates by target. First maximum favors less shrinkage risk at ties.
        alpha = grid[np.argmax(scores * WEIGHTS, axis=0)]
        base_fen = np.exp(base)
        forecast = base_fen * np.exp(delta * alpha)
        key = f"{cutoff.date()}/{len(future)}"
        self.controls[key] = base_fen
        self.receipts[key] = dict(alpha_PR=alpha.tolist(), inner_blocks=details, **counts,
            grid=grid.tolist(), inner_scores_PR=(scores / (weight_sum or 1.)).tolist(),
            max_abs_delta_PR=np.max(abs(delta), axis=0).tolist())
        out = pd.DataFrame(forecast, columns=PREDICTIONS)
        return out.assign(report_date=future.report_date.to_numpy())
