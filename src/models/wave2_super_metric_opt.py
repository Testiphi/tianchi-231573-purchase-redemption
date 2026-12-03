"""Direct proxy-score forecasters. All monetary quantities, including interest, are fen."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.sparse import block_diag
from scipy.special import expit

from src.calendar_cn import build_calendar_df
from src.cv import PREDICTIONS
from src.data import TARGETS
from src.metrics import WEIGHTS
from src.models.family_a_periodic import MATURE, _Calendar, _eb_shape, _inputs, _quarter_redemption


COMPONENTS = ("purchase_bal_amt", "purchase_bank_amt", "consume_amt", "tftobal_amt", "tftocard_amt")
CAPS = ("purchase_cap_200k", "redeem_cap_200k")
MLP_SEEDS = tuple(range(12))
BASIS_SEEDS = tuple(range(8))
LOOKBACK = 14
CAP = 0.3
TEMPERATURE = 0.015
CAP_SCALE = TEMPERATURE * np.logaddexp(0., CAP / TEMPERATURE)


def _metric(z, weight):
    """z = log(prediction / truth). Derivative includes the relative-error denominator."""
    ratio = np.exp(z)
    r = np.expm1(z)
    radius = np.hypot(0.008, r)
    absolute = radius - 0.008
    tail = np.exp(-5. * absolute)
    margin = (CAP - absolute) / TEMPERATURE
    capped_loss = 1. - TEMPERATURE * np.logaddexp(0., margin) / CAP_SCALE
    # Pseudo-Huber is symmetric in log space, including beyond the zero-score boundary.
    log_radius = np.hypot(0.16, z)
    loss = 0.40 * (1. - tail) + 0.60 * capped_loss + 0.22 * (log_radius - 0.16)
    slope = (2. * tail + 0.60 * expit(margin) / CAP_SCALE) * (r / radius) * ratio
    # Penalize systematic signed relative error on historical origin/target pairs.
    bias = weight @ r
    return (weight @ loss + 0.5 * 3. * bias**2,
            weight * (slope + 0.22 * z / log_radius + 3. * bias * ratio))


def _fit(objective, start, iterations=160):
    result = minimize(objective, start, jac=True, method="L-BFGS-B",
                      options={"maxiter": iterations, "maxcor": 10, "ftol": 2e-9, "gtol": 1e-5})
    if not np.isfinite(result.fun) or not np.isfinite(result.x).all() or (
            not result.success and result.status != 1):
        raise FloatingPointError(f"L-BFGS-B failed: {result.message}")
    return result.x


def _basis(cal, frame):
    # Family A's canonical weekly/DOM/event columns; preserve their original scaling.
    quarter = cal.quarter_end & frame["is_workday"].to_numpy(bool)
    weekly = np.column_stack([np.ones(len(frame)), cal.x[:, :16]])
    monthly = np.column_stack([cal.x[:, 16:37], quarter])
    events = np.column_stack([cal.x[:, 37:], frame["is_post_holiday_workday_2"],
                              frame["is_pre_holiday_workday_2"], frame["is_holiday_last_day"]])
    return (weekly, monthly, events), quarter


def _macro_history(history):
    yields = history["mfd_7daily_yield"].ffill()
    shibor = history["Interest_1_M"].ffill()
    users = np.log(history["active_users"].rolling(7, min_periods=1).mean())
    return np.clip(np.column_stack([(yields - 5.) / 2., (shibor - 5.) / 2.,
                                    yields.diff(14).fillna(0.) / 0.5,
                                    shibor.diff(14).fillna(0.), users.diff(21).fillna(0.) / 0.12]),
                   -3., 3.)


def _shape(cal, logs, stop):
    if logs.shape[1] == 2:
        return _eb_shape(cal, logs, stop, 0)
    # Reuse the original two-column EB estimator for each component independently.
    return np.column_stack([_eb_shape(cal, logs[:, :2], stop, 0),
                            _eb_shape(cal, logs[:, 2:4], stop, 0),
                            _eb_shape(cal, logs[:, [0, 4]], stop, 0)[:, 1]])


def _origin_prior(history, cal, yields, quarter, work, end, stop, mode):
    """Fit both shape and deseasonalized level anew using rows strictly before end."""
    past = history.iloc[:end]
    raw = past[list(TARGETS)].to_numpy()
    cols = COMPONENTS if mode == "g3" else CAPS if mode == "g2" else TARGETS
    values = past[list(cols)].to_numpy()
    logs = np.log(values)
    shape = _shape(cal, logs, stop)
    if mode == "g3":
        # Combine transfer/consumption deseasonalizations on their actual fen scale.
        deseasoned = np.exp(logs - shape[:end])
        pair = np.log(np.column_stack([deseasoned[:, :2].sum(1), deseasoned[:, 2:].sum(1)]))
        redeem = slice(2, 5)
    else:
        pair = logs - shape[:end]
        redeem = slice(1, 2)
    shape[:, redeem] += _quarter_redemption(cal, pair) * quarter[:stop, None]
    adjusted = logs - shape[:end]
    mature = cal.mature[end - 1]
    normal = cal.normal[:end] & (cal.mature[:end] == mature)
    # Mature levels use the 21/28/49/all-normal-day A1 shrinkage. Ramp-era
    # pseudo-origins normalize by opening AUM before borrowing earlier days.
    elasticity = np.zeros(logs.shape[1])
    elasticity[:2 if mode == "g3" else 1] = 0.65
    adjusted += np.log(yields[end - 1] / yields[:end, None]) * elasticity
    if not mature:
        adjusted += np.log(past["tBalance"].iloc[-1] / past["yBalance"].to_numpy())[:, None]
    windows = [21, 28, 49, end] if mature else [14, 21, 28, 42]
    levels = [np.quantile(adjusted[-win:][normal[-win:]], q, axis=0)
              for win, q in zip(windows, [0.45, 0.45, 0.45, 0.5])
              if normal[-win:].any()]
    level = np.mean(levels, axis=0)
    base = level + shape[:stop]
    if mode == "g2":
        # Restore the typical whale contribution by work/off role at this origin.
        keep = normal & (np.arange(end) >= end - 70)
        ratios = np.log(raw / values)
        center = np.median(ratios[keep], axis=0)
        for role in (False, True):
            mask = keep & (work[:end] == role)
            count = mask.sum()
            lift = center if not count else (count * np.median(ratios[mask], axis=0) + 7 * center) / (count + 7)
            base[work[:stop] == role] += lift
    # The short-lived purchase shock is estimated from two nonoverlapping windows.
    recent, prev = adjusted[-14:][normal[-14:]], adjusted[-28:-14][normal[-28:-14]]
    if mature and min(len(recent), len(prev)) >= 7:
        change = np.clip(0.35 * (np.median(recent, axis=0) - np.median(prev, axis=0)), -0.06, 0.06)
        h = np.arange(1, stop - end + 1)
        p = 2 if mode == "g3" else 1
        base[end:, :p] += (-np.expm1(-h / 7.))[:, None] * change[:p]
    observed = np.log(raw) if mode == "g2" else logs
    lookback = np.clip(observed[-LOOKBACK:] - base[end-LOOKBACK:end], -0.7, 0.7)
    return base[end:], lookback


def _share_rates(history, dow):
    """Origin-only interest curve, with a shrunk weekday settlement factor."""
    h = len(dow)
    opening = history["yBalance"].to_numpy()
    daily_yield = history["mfd_daily_yield"].to_numpy()
    log_yield = np.log(daily_yield[-49:])
    level = 0.5 * (np.median(log_yield[-3:]) + pd.Series(log_yield).ewm(span=14, adjust=False).mean().iloc[-1])
    slope = 0.
    if len(log_yield) >= 42:
        fast = (np.median(log_yield[-7:]) - np.median(log_yield[-21:-14])) / 14
        slow = (np.median(log_yield[-7:]) - np.median(log_yield[-42:-28])) / 31.5
        slope = 0.0035 * np.tanh((0.4 * fast + 0.6 * slow) / 0.0035)
    rates = np.exp(level + slope * (1. - 0.94 ** np.arange(1, h+1)) / 0.06)
    empirical = history["share_amt"].to_numpy()[2:] / (opening[:-2] * daily_yield[2:] / 1e4)
    keep = np.arange(len(empirical)) >= len(empirical) - 70
    keep &= history["report_date"].ge(MATURE).to_numpy()[2:] == (history["report_date"].iloc[-1] >= MATURE)
    weekday = history["dow"].to_numpy()[2:]
    center = np.median(empirical[keep])
    factors = np.full(7, center)
    for d in range(7):
        vals = empirical[keep & (weekday == d)]
        if len(vals):
            factors[d] = (len(vals) * np.median(vals) + center) / (len(vals) + 1.)
    return rates * factors[dow] / 1e4


def _interest_ledger(history, dow):
    """Affine form of share[h] = rate[h] * opening[h-2].

    Closing = opening + direct purchases + share - redemptions. The strictly
    lower triangular matrix is also the exact Jacobian w.r.t. direct net flows.
    """
    h = len(dow)
    rates = _share_rates(history, dow)
    balance = float(history["tBalance"].iloc[-1])
    opening = history["yBalance"].to_numpy()
    initial = np.full(h, balance)
    initial[:min(h, 2)] = opening[-2:][:min(h, 2)]
    constant = np.empty(h)
    matrix = np.zeros((h, h))
    accrued = 0.
    sensitivity = np.zeros(h)
    for day in range(h):
        if day >= 3:
            accrued += constant[day - 3]
            sensitivity += matrix[day - 3]
            sensitivity[day - 3] += 1.
        constant[day] = rates[day] * (initial[day] + accrued)
        matrix[day] = rates[day] * sensitivity
    return constant, matrix


@dataclass
class _Design:
    x: np.ndarray
    blocks: tuple
    state: np.ndarray
    backcast: tuple
    history: np.ndarray
    origin: np.ndarray
    base: np.ndarray
    penalty: np.ndarray
    interest: object
    remittance: object
    cutoffs: object = None


def _assemble(records, basis, macro, dates, mode):
    ends, stops, bases, histories, ledgers = zip(*records)
    days = np.concatenate([np.arange(end, stop) for end, stop in zip(ends, stops)])
    origin = np.repeat(np.arange(len(ends)), np.subtract(stops, ends))
    blocks = tuple(b[days] for b in basis)
    # A full 30-day calendar is known at each origin. Identify level and shape
    # separately so a ramp-era level miss cannot reset the entire mature month.
    # A weak fitted intercept allows a residual log-level correction.
    means = [np.stack([b[end:end+30].mean(axis=0) for end in ends]) for b in basis]
    blocks = tuple(block - mean[origin] for block, mean in zip(blocks, means))
    blocks[0][:, 0] = 0.1
    # Center the extra quarter contrast among workdays only. The actual
    # redemption premium in the EB prior and this correction both vanish off duty.
    work = basis[0][:, 15]
    quarter_mix = means[1][:, -1] / np.maximum(means[0][:, 15], 1e-8)
    blocks[1][:, -1] = basis[1][days, -1] - work[days] * quarter_mix[origin]
    x = np.column_stack(blocks)
    # The EB forecast supplies a prior shape. Fit departures most freely on
    # special dates, with stronger priors for sparsely observed DOM coefficients.
    penalty = np.repeat([2.5, 4.5, 0.28], [b.shape[1] for b in blocks])
    penalty[0] = 9.
    past = np.array(ends)[:, None] + np.arange(-LOOKBACK, 0)
    design = _Design(x, blocks, macro[np.array(ends) - 1], tuple(b[past] for b in basis),
                     np.stack(histories), origin, np.vstack(bases), penalty, None, None,
                     dates[np.array(ends) - 1])
    if mode == "g3":
        constant, matrix = zip(*ledgers)
        design.interest = np.concatenate(constant)
        design.remittance = block_diag(matrix, format="csr")
        design.remittance.eliminate_zeros()
    return design, days


def _prepare(train, future, cutoff, mode):
    if mode == "g3":
        # Before September 2013 the card-transfer series has structural zeros.
        train = train.loc[train["report_date"] >= pd.Timestamp("2013-09-01")]
    future = future.sort_values("report_date", ignore_index=True)
    if future.empty or not pd.DatetimeIndex(future["report_date"]).equals(
            pd.date_range(pd.Timestamp(cutoff) + pd.Timedelta(days=1), periods=len(future))):
        raise ValueError("Expected consecutive dates immediately after the cutoff")
    requested = len(future)
    if requested < 30:
        pad = build_calendar_df(future["report_date"].iloc[-1] + pd.Timedelta(days=1),
                                pd.Timestamp(cutoff) + pd.Timedelta(days=30))
        future = pd.concat([future, pad], ignore_index=True)
    history, future, cal, yields = _inputs(train, future, cutoff)
    fields = ["is_workday", "is_post_holiday_workday_2", "is_pre_holiday_workday_2", "is_holiday_last_day"]
    frame = pd.concat([history[fields], future[fields]], ignore_index=True)
    basis, quarter = _basis(cal, frame)
    work = frame["is_workday"].to_numpy(bool)
    macro = _macro_history(history)
    n = len(history)
    dates = cal.dates
    # Fixed calendar grid independent of the outer origin. Each target can
    # occur at several horizons, with its total training weight conserved.
    inner_dates = pd.date_range("2013-09-16", dates[n-1], freq="10D")
    ends = dates[:n].searchsorted(inner_dates, side="right")
    records = []
    regime_start = dates.searchsorted(MATURE)
    for end in [*ends[ends < n], n]:
        test = end == n
        if end < LOOKBACK or (not test and regime_start <= end < regime_start + 10):
            continue
        stop = n + requested if test else min(n, end + (30 if end > regime_start else 14))
        if not test and end <= regime_start:
            stop = min(stop, regime_start)
        if stop <= end:
            continue
        base, lookback = _origin_prior(history, cal, yields, quarter, work, end, stop, mode)
        ledger = _interest_ledger(history.iloc[:end], cal.dow[end:stop]) if mode == "g3" else None
        records.append((end, stop, base, lookback, ledger))
    data, days = _assemble(records[:-1], basis, macro, dates, mode)
    test, _ = _assemble(records[-1:], basis, macro, dates, mode)
    age = (dates[n-1] - dates[days]).days.to_numpy()
    normal, mature = cal.normal[days], cal.mature[days]
    weight = np.where(mature, 1., np.where(normal, 0.14, 0.70))
    weight *= np.exp2(-age / np.where(normal, 120., 360.)) * np.where(normal, 1., 1.6)
    weight /= np.bincount(days)[days]
    truth = history.iloc[days][list(TARGETS)].to_numpy()
    components = history.iloc[days][list(COMPONENTS)].to_numpy() if mode == "g3" else None
    return data, test, weight / weight.sum(), truth, components, dates[n:n+requested]


def _linear_objective(par, x, offset, weight, penalty):
    loss, slope = _metric(offset + x @ par, weight)
    return loss + 0.5 * penalty @ par**2, x.T @ slope + penalty * par


def _huber_init(x, z, weight, penalty):
    """Individual fixed-scale Huber fits, solved by IRLS about each component's EB prior."""
    par = np.zeros(x.shape[1])
    for _ in range(40):
        residual = z - x @ par
        w = weight * np.minimum(1., 0.18 / np.maximum(np.abs(residual), 1e-12))
        weighted = x.T * w
        updated = np.linalg.solve(weighted @ x + np.diag(0.05 * penalty), weighted @ z)
        if np.max(np.abs(updated - par)) < 1e-7:
            return updated
        par = updated
    return par


def _component_paths(par, x, base, interest, remittance):
    paths = np.exp(base + x @ par.reshape(x.shape[1], 5))
    direct, redeem = paths[:, :2].sum(axis=1), paths[:, 2:].sum(axis=1)
    share = interest + remittance @ (direct - redeem)
    return paths, share, np.column_stack([direct + share, redeem])


def _component_objective(par, data, truth, weight, center):
    paths, _, totals = _component_paths(par, data.x, data.base, data.interest, data.remittance)
    loss = 0.
    slopes = []
    for j, importance in enumerate(WEIGHTS):
        daily_loss, grad = _metric(np.log(totals[:, j] / truth[:, j]), weight)
        loss += importance * daily_loss
        slopes.append(importance * grad / totals[:, j])
    p, r = slopes
    carry = data.remittance.T @ p
    flow_grad = paths * np.column_stack([p + carry] * 2 + [r - carry] * 3)
    delta = par.reshape(center.shape) - center
    ridge = (0.30 + 0.23 * data.penalty[:, None]) * delta
    return loss + 0.5 * np.sum(delta * ridge), (data.x.T @ flow_grad + ridge).ravel()


class _MLP:
    def __init__(self, data, seed):
        rng = np.random.default_rng(seed)
        p = data.x.shape[1]
        self.calendar_width = p - 1
        self.shape = (p - 1 + data.state.shape[1], 20)
        self.split = np.cumsum([p, np.prod(self.shape), 20])
        # Seeded directions give each member its own nonlinear basis. All
        # hidden weights, biases, output weights and skip coefficients are fitted.
        self.directions = rng.normal(0., 0.85 / np.sqrt(self.shape[0]), self.shape)
        self.start = np.r_[np.zeros(self.split[-1]), rng.normal(0., 0.015, 20)]
        self.penalty = np.r_[data.penalty, np.repeat([0.18, 0.30, 0.55], [self.directions.size, 20, 20])]

    def forward(self, par, x, context):
        skip, w, bias, out = np.split(par, self.split)
        w = self.directions + w.reshape(self.shape)
        macro = context[:, self.calendar_width:]
        neutral = np.tanh(macro @ w[self.calendar_width:] + bias)
        hidden = np.tanh(context @ w + bias)
        # Contrast to the same origin at neutral calendar values. Macro context
        # modulates day-specific responses while retaining the yield-adjusted level.
        return x @ skip + (hidden - neutral) @ out, hidden, neutral, out

    def objective(self, par, x, context, offset, weight):
        eta, hidden, neutral, out = self.forward(par, x, context)
        loss, slope = _metric(eta + offset, weight)
        hidden_grad = (slope[:, None] * out) * (1. - hidden**2)
        neutral_grad = (slope[:, None] * out) * (1. - neutral**2)
        w_grad = context.T @ hidden_grad
        w_grad[self.calendar_width:] -= context[:, self.calendar_width:].T @ neutral_grad
        grad = np.r_[x.T @ slope, w_grad.ravel(), (hidden_grad - neutral_grad).sum(axis=0),
                     (hidden-neutral).T @ slope]
        return loss + 0.5 * self.penalty @ par**2, grad + self.penalty * par


class _BasisNet:
    """Sequential N-BEATS blocks with shared forecast/backcast coefficients.

    At an origin each head sees the remaining 14-day historical residual. Its
    historical basis reconstruction is subtracted before the next stack runs.
    The last head learns an unrestricted residual on a short horizon basis.
    """
    def __init__(self, data, seed):
        rng = np.random.default_rng(seed)
        self.widths = [b.shape[1] for b in data.blocks] + [4]
        self.inputs = LOOKBACK + data.state.shape[1]
        self.hidden = 8
        self.directions, starts, penalties, self.cuts = [], [], [], []
        for width, decay in zip(self.widths, (2.5, 4.5, 0.28, 2.8)):
            d, h = self.inputs, self.hidden
            self.directions.append(rng.normal(0, 0.65 / np.sqrt(d), (d, h)))
            starts.append(np.r_[np.zeros(width + d*h + h), rng.normal(0, 0.012, h*width)])
            penalties.append(np.repeat([decay, 0.40, 0.50, decay + 0.3], [width, d*h, h, h*width]))
            self.cuts.append(np.cumsum([width, d*h, h]))
        penalties[0][0] = 9.
        self.ends = np.cumsum([len(s) for s in starts])[:-1]
        self.start, self.penalty = np.concatenate(starts), np.concatenate(penalties)

    @staticmethod
    def residual_basis(data):
        starts = np.flatnonzero(np.r_[True, np.diff(data.origin) != 0])
        h = (np.arange(len(data.x)) - starts[data.origin] + 1) / 30.
        month = np.arange(1, 31) / 30.
        return np.column_stack([np.full(len(h), 0.1), h - month.mean(), h*h - np.mean(month**2),
                                np.sin(np.pi * h) - np.mean(np.sin(np.pi * month))])

    def forward(self, par, data, side):
        residual = data.history[:, :, side]
        layers = []
        eta = np.zeros(len(data.x))
        for i, values in enumerate(np.split(par, self.ends)):
            bias_theta, w, bias, projection = np.split(values, self.cuts[i])
            w = self.directions[i] + w.reshape(self.inputs, self.hidden)
            projection = projection.reshape(self.hidden, self.widths[i])
            inputs = np.column_stack([residual, data.state])
            hidden = np.tanh(inputs @ w + bias)
            theta = bias_theta + hidden @ projection
            forecast = data.blocks[i] if i < 3 else self.residual_basis(data)
            eta += np.einsum("ij,ij->i", theta[data.origin], forecast)
            if i < 3:
                residual = residual - np.einsum("ohk,ok->oh", data.backcast[i], theta)
            layers.append((inputs, hidden, projection, w, forecast))
        return eta, layers

    def objective(self, par, data, side, offset, weight):
        eta, layers = self.forward(par, data, side)
        loss, slope = _metric(eta + offset, weight)
        residual_grad = np.zeros_like(data.history[:, :, side])
        starts = np.flatnonzero(np.r_[True, np.diff(data.origin) != 0])
        grads = []
        for i in reversed(range(len(layers))):
            inputs, hidden, projection, w, forecast = layers[i]
            theta_grad = np.add.reduceat(slope[:, None] * forecast, starts, axis=0)
            if i < 3:
                theta_grad -= np.einsum("oh,ohk->ok", residual_grad, data.backcast[i])
            g = (theta_grad @ projection.T) * (1. - hidden**2)
            grads.append(np.r_[theta_grad.sum(axis=0), (inputs.T @ g).ravel(), g.sum(axis=0),
                               (hidden.T @ theta_grad).ravel()])
            residual_grad += g @ w[:LOOKBACK].T
        return loss + 0.5 * self.penalty @ par**2, np.concatenate(grads[::-1]) + self.penalty * par


def _context(d):
    return np.column_stack([d.x[:, 1:], d.state[d.origin]])


def _predict(mode, train, future, cutoff):
    d, f, wt, truth, individual, dates = _prepare(train, future, cutoff, mode)
    diagnostics = None
    if mode == "g3":
        center = np.column_stack([_huber_init(d.x, z, wt, d.penalty)
                                  for z in (np.log(individual) - d.base).T])
        par = _fit(lambda w: _component_objective(w, d, truth, wt, center), center.ravel())
        components, share, values = _component_paths(par, f.x, f.base, f.interest, f.remittance)
        diagnostics = np.column_stack([components, share])
        if not np.isfinite(diagnostics).all() or np.any(diagnostics <= 0.):
            raise FloatingPointError("Invalid component or simulated interest forecast")
    else:
        offsets = d.base - np.log(truth)
        columns = []
        for j, offset in enumerate(offsets.T):
            start = np.zeros(d.x.shape[1])
            if mode == "g1":
                fit = _fit(lambda w: _linear_objective(w, d.x, offset, wt, d.penalty), start)
                eta = f.x @ fit
            else:
                members = []
                if mode == "g2":
                    ctx, test_ctx = _context(d), _context(f)
                    for seed in MLP_SEEDS:
                        mlp = _MLP(d, seed)
                        fit = _fit(lambda w: mlp.objective(w, d.x, ctx, offset, wt), mlp.start)
                        members.append(mlp.forward(fit, f.x, test_ctx)[0])
                else:
                    for seed in BASIS_SEEDS:
                        net = _BasisNet(d, seed)
                        fit = _fit(lambda w: net.objective(w, d, j, offset, wt), net.start)
                        members.append(net.forward(fit, f, j)[0])
                eta = np.mean(members, axis=0)
            columns.append(np.exp(f.base[:, j] + eta))
        values = np.column_stack(columns)
    if not np.isfinite(values).all() or (values <= 0.).any():
        raise FloatingPointError("Nonpositive or nonfinite aggregate forecast")
    out = pd.DataFrame(values, columns=PREDICTIONS)
    out.insert(0, "report_date", dates)
    if diagnostics is not None:
        out.attrs["components"] = diagnostics.tolist()
    return out


def w2_g1_metric_loglinear_v2(train_df, future_df, cutoff_date):
    return _predict("g1", train_df, future_df, cutoff_date)


def w2_g2_metric_residual_mlp_v2(train_df, future_df, cutoff_date):
    return _predict("g2", train_df, future_df, cutoff_date)


def w2_g3_metric_end2end_comp(train_df, future_df, cutoff_date):
    return _predict("g3", train_df, future_df, cutoff_date)


def w2_g4_metric_nbeats_v2(train_df, future_df, cutoff_date):
    return _predict("g4", train_df, future_df, cutoff_date)


MODELS = {f.__name__: f for f in (
    w2_g1_metric_loglinear_v2, w2_g2_metric_residual_mlp_v2,
    w2_g3_metric_end2end_comp, w2_g4_metric_nbeats_v2,
)}


def check_gradients():
    """Central differences on every parameter of four nonzero analytic objectives."""
    rng = np.random.default_rng(1753)
    n, groups = 21, 3
    origin = np.repeat(np.arange(groups), n // groups)
    calendar = build_calendar_df("2014-04-01", "2014-04-21")
    production, _ = _basis(_Calendar(calendar), calendar)
    blocks = tuple(rng.normal(0., 0.45, b.shape) for b in production)
    x = np.column_stack(blocks)
    back = tuple(rng.normal(0., 0.4, (groups, LOOKBACK, b.shape[1])) for b in blocks)
    blocks_jac = [np.tril(rng.uniform(0.001, 0.025, (7, 7)), -3) for _ in range(groups)]
    d = _Design(x, blocks, rng.normal(0., 0.4, (groups, 5)), back,
                rng.normal(0., 0.15, (groups, LOOKBACK, 2)), origin,
                rng.normal(1., 0.2, (n, 5)), rng.uniform(0.25, 1., x.shape[1]),
                rng.uniform(0.1, 0.3, n), block_diag(blocks_jac, format="csr"))
    w = rng.uniform(0.5, 2., n)
    w /= w.sum()
    error = np.log1p(np.resize([0., -0.28, 0.28, -0.30, 0.30, -0.32, 0.32, -0.55, 0.85], n))
    results = {}

    def verify(name, par, objective):
        analytic = objective(par)[1]
        numeric = np.empty_like(par)
        for i in range(len(par)):
            step = np.zeros_like(par)
            step[i] = 1e-6
            numeric[i] = (objective(par + step)[0] - objective(par - step)[0]) / 2e-6
        diff = float(np.max(np.abs(analytic - numeric)))
        if not diff < 1e-5:
            raise AssertionError(f"{name} failed its gradient check: {diff}")
        results[name] = {"parameters_checked": len(par), "max_diff": diff}

    par = rng.normal(0., 0.1, x.shape[1])
    offset = error - x @ par
    verify("g1", par, lambda v: _linear_objective(v, x, offset, w, d.penalty))

    mlp = _MLP(d, 3)
    par = mlp.start + rng.normal(0., 0.04, len(mlp.start))
    context = _context(d)
    offset = error - mlp.forward(par, x, context)[0]
    verify("g2", par, lambda v: mlp.objective(v, x, context, offset, w))

    center = rng.normal(0., 0.08, (x.shape[1], 5))
    par = center.ravel() + rng.normal(0., 0.06, center.size)
    _, _, totals = _component_paths(par, x, d.base, d.interest, d.remittance)
    truth = totals / np.exp(np.column_stack([error, error[::-1]]))
    verify("g3", par, lambda v: _component_objective(v, d, truth, w, center))

    net = _BasisNet(d, 2)
    par = net.start + rng.normal(0., 0.04, len(net.start))
    offset = error - net.forward(par, d, 1)[0]
    verify("g4", par, lambda v: net.objective(v, d, 1, offset, w))
    return results
