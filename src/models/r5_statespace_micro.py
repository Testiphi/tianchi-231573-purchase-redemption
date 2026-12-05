"""Fixed-origin calendar, state-space and micro-ledger forecasts in integer fen."""

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.structural import UnobservedComponents
from threadpoolctl import threadpool_limits

from src import data
from src.cv import PREDICTIONS
from src.ensemble_round4_final import FIELDS, ledger_at_origin
from src.metrics import score_pow15
from src.models import family_c_stat_ts as ts
from src.models import wave2_super_periodic as periodic
from src.models.family_a_periodic import _Calendar
from src.models.r2_components_cohorts import _net_prior
from src.models.wave2_super_ts_micro import Origin
from src.models.wave35_gbdt_comp import _project_rate
from src.models.wave3_adaptive_dow import _migrate
from src.run_wave25_b import LedgerCache, RAW_FIELDS


IDS = {
    "ucm": ("r5_c1_ucm_stochastic_cn", "r5_statespace_ucm"),
    "sarimax": ("r5_c2_sarimax_fastdow_cn", "r5_statespace_sarimax"),
    "ledger": ("r5_b1_7channel_fastdow_cat4", "r5_channel_ledger"),
    "city": ("r5_b2_city_behavioral_fastdow", "r5_micro_cohort"),
}
CAPS = ["purchase_cap_200k", "redeem_cap_200k"]
CHANNELS = ["purchase_bal_amt", "purchase_bank_amt", "consume_cat123", "category4",
            "tftobal_amt", "tftocard_amt"]
SIDE = np.array([0, 0, 1, 1, 1, 1])
DAY = pd.Timedelta(days=1)
DELAYS = (4, 4, 2, 2, 2, 2, 3)


class Ledger:
    """Store indexed source rows. Every financial computation receives a bounded prefix."""

    def __init__(self, rows, profiles):
        self.rows = rows.sort_values("report_date", kind="stable", ignore_index=True)
        self.dates = self.rows.report_date.to_numpy()
        self.cohorts = LedgerCache(self.rows, profiles)
        self.signals = {}

    @classmethod
    def read(cls):
        base = data.ROOT / "Purchase Redemption Data"
        cols = sorted(set(RAW_FIELDS) | set(FIELDS))
        rows = pd.read_csv(base / "user_balance_table.csv", usecols=cols, engine="pyarrow")
        rows = rows.fillna({"category4": 0}).astype("int32")
        profiles = pd.read_csv(base / "user_profile_table.csv", usecols=["user_id", "city"])
        return cls(rows, profiles)

    def window(self, cutoff, days):
        keys = [int(d.strftime("%Y%m%d")) for d in (cutoff - (days-1)*DAY, cutoff + DAY)]
        lo, hi = self.dates.searchsorted(keys)
        rows = self.rows.iloc[lo:hi]
        if rows.empty or rows.report_date.iat[-1] != int(cutoff.strftime("%Y%m%d")):
            raise ValueError(f"Missing ledger at {cutoff.date()}")
        return rows

    def signal(self, cutoff):
        if cutoff not in self.signals:
            hist = self.window(cutoff, 98)
            _, capacity = ledger_at_origin(hist, cutoff)
            c = hist.groupby("report_date").category4.sum().to_numpy(float)
            # One-sided Page CUSUM on deviations from the pre-fortnight reference.
            # Accumulate a sustained change; one large ticket alone cannot open the gate.
            base, recent = c[:-14], c[-14:]
            sigma = max(base.std(ddof=1), 1.)
            z = (recent-base.mean())/sigma
            path = [0.]
            for observed in z:
                path.append(max(0., path[-1] + observed - .5))
            start = int(np.flatnonzero(np.asarray(path) == 0.)[-1])
            gate = float(path[-1] >= 5 and capacity["redeem_break_gate"] == 1)
            used = recent[max(start, 7):]
            step = max(0., used.mean()-base.mean()) if len(used) else 0.
            retained = np.clip(capacity["remaining_bal_ratio"] or 0., 0., 1.)
            hedge = float(np.clip(.75*capacity["frac_ge_10k"] + .25*retained, 0., 1.))
            self.signals[cutoff] = dict(**capacity, cusum=float(path[-1]), cusum_start=start,
                p_gate=0., r_gate=gate, hedge=hedge, step_fen=float(step))
        return self.signals[cutoff]


def _break_path(future, signal):
    retention = np.select([future.is_statutory_holiday, future.is_workday], [.73, 1.], default=.90)
    return signal["r_gate"] * signal["hedge"] * signal["step_fen"] * retention


class Calendar:
    def __init__(self, o):
        self.o = o
        c = o.cal
        self.age = np.arange(o.n-1, -1, -1)
        self.use = o.mature[:o.n] & o.ordinary[:o.n]
        self.cal = _Calendar(c)
        self.dom = c.dom.to_numpy()
        exact = np.eye(31)[self.dom-1]
        # Adjacent days borrow part of the exact-day coefficient; month edges do not wrap.
        smooth = exact.copy()
        smooth[:, 1:] += .24*exact[:, :-1]
        smooth[:, :-1] += .24*exact[:, 1:]
        edge = np.column_stack([c.is_month_start, c.is_month_end, c.is_payday_exact,
                                c.is_payday_shifted, c.workday_idx_from_month_end.eq(0)])
        self.month = np.column_stack([smooth, edge, smooth*c.is_weekend.to_numpy()[:, None]])
        self.penalty = np.r_[[3.]*31, [5.]*5, [9.]*31]
        # True on the return Sunday even when another closure starts the following week.
        post = c.is_post_holiday_workday_1
        self.event = np.column_stack([c.is_makeup_sun & ~post, c.is_makeup_sun & post,
            c.is_makeup_sat, c.is_pre_long_holiday_1, c.is_pre_long_holiday_2,
            c.is_statutory_holiday & c.holiday_len.lt(7),
            c.is_statutory_holiday & c.holiday_len.ge(7)])

    def shape(self, series, half=45, *, ucm=False):
        """Cross-regime holiday and monthly priors conditional on the local weekly level."""
        o, n = self.o, self.o.n
        history, future, weekly, level = ts._calendar_prior(o.train, o.future, series, "ucm")
        shape = np.r_[history, future]
        hist_dow = o.dow[:n]
        detrended = series - level - history - weekly[hist_dow]
        mass = np.exp2(-self.age/240)
        events = ts._ridge(self.event[:n], detrended, mass, [1.2, 1.2, 1.5, 2., 2., 3., 3.])
        shape += self.event @ events
        residual = series - level - shape[:n] - weekly[hist_dow]
        month_mass = np.exp2(-self.age/150)*np.where(o.train.report_date.ge("2014-04-01"), 1., .22)
        eligible = o.ordinary[:n]
        x = self.month - np.average(self.month[:n][eligible], axis=0, weights=month_mass[eligible])
        beta = ts._ridge(x[:n][eligible], residual[eligible], month_mass[eligible], self.penalty)
        shape += (x @ beta)*np.where(o.ordinary, 1., .40)
        if not ucm:
            # Re-estimate each weekday from its own last observations after removing DOM.
            remaining = series - level - shape[:n]
            w = np.exp2(-self.age/half)*np.where(o.mature[:n], 1., .20)
            for day in range(7):
                rows = eligible & (hist_dow == day)
                vals = remaining[rows]
                order = np.argsort(vals)
                mass = w[rows][order]
                fast = np.interp(.5*mass.sum(), np.cumsum(mass)-.5*mass, vals[order])
                weekly[day] = (mass.sum()*fast + 2*weekly[day])/(mass.sum()+2)
            shape += weekly[o.dow]
        return shape, weekly, level

    def stress(self, purchase, redeem):
        # Only train may carry a quarter-end flag. Estimate the workday premium
        # from completed historical quarterly months and their observed neighbors.
        pair = np.column_stack([purchase, redeem])
        premium, _ = periodic._quarter_profile(self.o.cal, self.cal, pair, "profile")
        if premium[self.o.n:].any():
            raise AssertionError("Future stress offset")
        o, n = self.o, self.o.n
        historical = premium[:n].copy()
        # An early quarter-month prefix is not evidence of a late-month run.
        # Compare the *observed* half-month's withdrawal turnover to ordinary
        # workdays in nearby non-quarter months, matched on actual weekday.
        dates = o.train.report_date
        ordinary = o.ordinary[:n] & o.work[:n]
        quarter = o.train.is_quarter_end_month.to_numpy()
        turnover = redeem - .8*np.log(np.maximum(o.train.yBalance.to_numpy(), 1.))
        for month in np.unique(o.month[quarter & o.mature[:n]]):
            ix = quarter & (o.month == month)
            peers = ordinary & ~quarter & o.mature[:n] & dates.between(
                dates[ix].min()-42*DAY, dates[ix].max()+42*DAY)
            if peers.sum() < 8:
                continue
            ref = np.array([np.median(turnover[peers & (o.dow[:n] == d)])
                            if np.any(peers & (o.dow[:n] == d)) else np.median(turnover[peers])
                            for d in range(7)])
            for half in (self.dom[:n] <= 15, self.dom[:n] > 15):
                obs = ix & half & ordinary
                if not obs.any():
                    continue
                excess = np.clip(np.median(turnover[obs]-ref[o.dow[:n][obs]]), 0., .65)
                mask = ix & half & o.work[:n]
                # Historical evidence from this half-month competes with the
                # pooled contrast across closures. Both need ordinary-day support.
                historical[mask] += obs.sum()/(obs.sum()+10)*(excess-historical[mask])
        return historical

    def level(self, residual, side):
        """Posterior predictive level with target-specific quantile priors and pow15 utility."""
        adjusted = residual.copy()
        if side == 0:
            # Restate historical funding at the *observed* quote only during
            # sustained repricing. A flat terminal quote implies no yield drag.
            rate = self.o.train.mfd_7daily_yield.to_numpy()
            move = np.log(np.median(rate[-7:])/np.median(rate[-35:-28]))
            repricing = np.clip((abs(move)-.025)/.045, 0., 1.)
            adjusted -= repricing*np.log(rate/rate[-1])
            # Estimate the moving funding level, conditional on this normalization,
            # from independent seven-day blocks. A short regime borrows the preceding
            # weeks for slope only. Shrink unstable slopes towards a flat forecast.
            week = []
            for i in range(6):
                ids = ((self.age//7 == i) & self.o.ordinary[:self.o.n]
                       & self.o.train.report_date.ge(ts.BREAK).to_numpy())
                if ids.sum() >= 3:
                    week.append((self.age[ids].mean(), np.median(adjusted[ids])))
            age, median = np.array(week).T
            i, j = np.triu_indices(len(week), 1)
            slopes = (median[i]-median[j])/(age[j]-age[i])
            slope = np.median(slopes)
            noise = np.median(abs(slopes-slope))
            evidence = abs(slope)/(abs(slope)+noise+.0005)
            trend = np.clip(slope, -.013, .013)*evidence
            # As two complete blocks accumulate the trend becomes identifiable.
            # For longer histories, damp the extrapolation beyond the first month.
            duration = np.minimum(self.age, 42)+10
            if len(week) >= 4:
                duration = 42*(-np.expm1(-duration/42))
            adjusted += trend*duration
        sample = adjusted[self.use]
        q = (.48, .44)[side]
        prior = np.quantile(sample, q)
        estimates = []
        samples, masses = [], []
        for window, weight in zip((14, 31, 63, 91), (.18, .42, .26, .14)):
            block = adjusted[self.use & (self.age < window)]
            support = len(block)
            estimates.append((support*np.quantile(block, q) + 7*prior)/(support+7))
            samples.extend(block)
            masses.extend([weight/support]*support)
        anchor = np.average(estimates, weights=(.18, .42, .26, .14))
        # A continuous distribution of possible future log flows, centered at
        # each historical innovation. Quadrature smooths the finite-sample reward.
        grid = anchor + np.linspace(-.18, .18, 73)
        errors = grid[:, None]-np.array(samples)
        utility = sum(w*(score_pow15(abs(np.exp(errors-offset)-1)) @ masses)
                      for w, offset in ((.25, -.04), (.5, 0.), (.25, .04)))
        prior_mass = 14 / min(84, len(sample))
        return grid[np.argmax(utility-prior_mass*((grid-anchor)/.15)**2)]

    def whale(self, raw, capped):
        """Paired same-date log excess with weekday and day-type partial pooling."""
        o = self.o
        delta = raw - capped
        valid = self.use & (self.age < 77)
        base = np.median(delta[valid])
        restore = np.full(len(o.cal), base)
        for work in (False, True):
            rows = valid & (o.work[:o.n] == work)
            if rows.any():
                restore[o.work == work] = (rows.sum()*np.median(delta[rows])+5*base)/(rows.sum()+5)
        for day in range(7):
            rows = valid & (o.dow[:o.n] == day)
            mask = o.ordinary & (o.dow == day)
            if rows.any():
                restore[mask] += rows.sum()/(rows.sum()+6)*(np.median(delta[rows])-restore[mask])
        return restore


def _ucm(logs, shape, cal, weekly, background):
    o, n = cal.o, cal.o.n
    use = o.train.report_date.ge(ts.BREAK).to_numpy()
    dow, exog = o.dow[:n][use], shape[:n][use]
    y = ts._clean(logs[use], background[use]+exog+weekly[dow])
    center = np.median(y-exog-weekly[dow])
    model = UnobservedComponents(y-center, level="local level", seasonal=7,
                                 stochastic_seasonal=True, exog=exog[:, None])
    model.initialize_known(np.r_[0., weekly[(dow[0]-np.arange(6)) % 7]],
                           np.diag([.35**2] + [.12**2]*6))
    model.loglikelihood_burn = 0
    noise = ts._scale(np.diff(y-exog-weekly[dow]))**2 / 2
    grid = [[noise*r, noise*l, noise*s, 1.] for r in (.65, 1.25)
            for l in (.004, .025, .12) for s in (.0002, .002, .012)]
    params = max(grid, key=model.loglike)
    fitted = model.filter(params, cov_type="none")
    # The local level is a random walk. Separate its constant forecast from
    # the terminal seasonal state before estimating a robust origin level.
    seasonal = fitted.forecast(7, exog=np.zeros((7, 1)))
    state_level = float(seasonal.mean()+center)
    seasonal -= seasonal.mean()
    by_day = np.empty(7)
    by_day[(o.dow[n]+np.arange(7)) % 7] = seasonal
    # Predictive variance of the horizon-average local level under a random
    # walk. The variance ratio expresses the filter's precision in daily observations.
    h = len(o.future)
    variance = fitted.filtered_state_cov[0, 0, -1]+params[1]*(h+1)*(2*h+1)/(6*h)
    effective_days = float(params[0]/variance)
    seasonal_path = np.r_[weekly[o.dow[:n]], by_day[o.dow[n:]]]
    # A historical Monday must use the seasonal expectation *before* that
    # Monday's observation. Using today's weekly cycle to undo all earlier
    # weekdays would push seasonal drift into the multi-window level estimates.
    seasonal_path[np.flatnonzero(use)] = fitted.predicted_state[1, :len(y)]
    return shape+seasonal_path, dict(process_variances=params[:3], terminal_log_level=state_level,
                                     state_effective_days=effective_days)


def _state(cal, kind):
    o, n = cal.o, cal.o.n
    t = o.train
    raw = np.log(t[list(data.TARGETS)].to_numpy(float))
    capped = np.log(t[CAPS].to_numpy(float))
    stress = cal.stress(*capped.T)
    paths, fits = [], []
    for side, observed in enumerate(capped.T):
        logs = observed - side*stress
        shape, weekly, background = cal.shape(logs, half=(45, 60)[side], ucm=kind=="ucm")
        if kind == "ucm":
            shape, fit = _ucm(logs, shape, cal, weekly, background)
            innovation = 0.
        else:
            use = t.report_date.ge(ts.BREAK).to_numpy()
            x = shape[:n][use]
            clean = ts._clean(logs[use], background[use]+x)
            local = pd.Series(clean-x).ewm(halflife=12).mean().to_numpy()
            fit = {}
            projected = ts._sarimax(clean-np.r_[local[0], local[:-1]], x, shape[n:], True, fit)
            innovation = projected-shape[n:]
        # Same-day capped/raw reconstruction, plus the typical raw residual not
        # captured by the median ticket. No future yield multiplier enters the level.
        whale = cal.whale(raw[:, side], observed)
        residual = logs-shape[:n]
        raw_residual = raw[:, side]-side*stress-shape[:n]-whale[:n]
        if side == 1:
            # Cash-out capacity tracks funded balances, including migrations after
            # a drawdown. Restate historical turnover at the known closing stock.
            exposure = .45*np.log(t.yBalance.to_numpy()/t.tBalance.iat[-1])
            residual -= exposure
            raw_residual -= exposure
        level = .35*cal.level(residual, side)+.65*cal.level(raw_residual, side)
        if kind == "ucm" and side == 1:
            effective_days = fit["state_effective_days"]
            mass = effective_days/(effective_days+cal.use.sum())
            level += mass*(fit["terminal_log_level"]-level)
            fit["level_prior_weight"] = float(mass)
        paths.append(np.exp(level + shape[n:] + innovation + whale[n:]))
        fits.append(fit)
    result = np.column_stack(paths)
    if kind == "sarimax":
        rare = o.future.eval_slice.isin(["statutory_holiday", "pre_holiday_workday"]).to_numpy()
        if rare.any():
            # Refit the historical C2 rare-day prior on this prefix; shrink the
            # upgraded event path toward its raw-flow counterpart.
            clean_train = t.assign(total_redeem_amt=t.total_redeem_amt*np.exp(-stress),
                                   top5_redeem=t.top5_redeem*np.exp(-stress))
            parent = ts.c2_sarimax_log_exog(clean_train, o.future, t.report_date.iat[-1])
            result[rare] = np.exp(.70*np.log(parent.loc[rare, PREDICTIONS]) + .30*np.log(result[rare]))
    # Independent AUM and settled net-flow measurements constrain the redemption
    # level. Reconcile once before adding the category4 break to prevent feedback.
    net = t.total_purchase_amt.to_numpy()-t.total_redeem_amt.to_numpy()*np.exp(-stress)
    stock_net = _net_prior(t, len(o.future))
    weekly_net = net[-56:].reshape(8, 7).mean(axis=1)
    recent_net = np.average(weekly_net[-3:], weights=(1, 2, 4))
    net_prior = .35*stock_net+.65*recent_net
    implied = result[:, 0].mean() - net_prior
    noise = np.median(abs(np.diff(weekly_net)))/np.sqrt(2.)
    unit = .12*result[:, 1].mean()
    gain = unit**2/(unit**2+noise**2+(.5*(stock_net-recent_net))**2)
    # The eight-week net estimator spans two regimes at the earliest origins.
    # Discount its precision by the fraction observed under the current regime.
    gain *= min(1., o.mature[:n].sum()/56)
    ratio = np.clip(implied/result[:, 1].mean(), .82, 1.18)
    result[:, 1] *= ratio**gain
    fits[1].update(net_prior_fen=float(net_prior), net_gain=float(gain),
                   net_scale=float(ratio**gain))
    return result, fits


def _sum_scale(cal, log_expected, observed, side):
    """Correct the sum of conditional medians using settled aggregate residuals."""
    expected = np.column_stack(log_expected)
    history = pd.DataFrame(observed).clip(lower=1)
    residuals = np.log(history)-expected
    rolling = residuals.where(pd.Series(cal.use), axis=0).rolling(
        31, center=True, min_periods=4).median()
    fitted = np.exp(expected+rolling).sum(axis=1, min_count=observed.shape[1])
    keep = cal.use & np.isfinite(fitted) & (cal.age < 84)
    ratios = np.log(observed[keep].sum(axis=1)/fitted[keep].to_numpy())
    # The multi-window levels already contain an asymmetric quantile. Estimate
    # only the additional median-of-sums correction in this stage.
    q = (.48, .44)[side]
    typical_individual = residuals[keep].sub(rolling[keep]).quantile(q).median()
    return np.exp(np.clip(np.quantile(ratios, q)-typical_individual, -.13, .20))


def _pooled_sum(cal, direct=False):
    """Estimate a second measurement of the sum before rounding and compounding."""
    o, n = cal.o, cal.o.n
    t = o.train
    raw = t[list(data.TARGETS)].to_numpy(copy=True)
    capped = t[CAPS].to_numpy(copy=True)
    if direct:
        raw[:, 0] -= t.share_amt.to_numpy()
        capped[:, 0] -= t.share_amt.to_numpy()
    y, c = np.log(raw), np.log(capped)
    premium = cal.stress(*c.T)
    means = []
    for side in (0, 1):
        shape = cal.shape(c[:, side]-side*premium)[0]
        whale = cal.whale(y[:, side], c[:, side])
        residual = y[:, side]-side*premium-shape[:n]-whale[:n]
        # Group activity and stock migration already supply the fast level in
        # the itemized model. The independent measurement uses full-month windows.
        anchor = 0.
        for window, weight in ((31, .50), (63, .30), (91, .20)):
            obs = residual[cal.use & (cal.age < window)]
            anchor += weight*np.quantile(obs, (.47, .44)[side])
        means.append(np.exp(anchor+shape[n:]+whale[n:]).mean())
    return np.array(means)


def _channel_paths(cal):
    o, n = cal.o, cal.o.n
    t = o.train.assign(consume_cat123=o.train[["category1", "category2", "category3"]].sum(axis=1))
    raw = t[CHANNELS].to_numpy(dtype=np.int64)
    np.testing.assert_array_equal(raw[:, :2].sum(axis=1)+t.share_amt, t[data.TARGETS[0]])
    np.testing.assert_array_equal(raw[:, 2:].sum(axis=1), t[data.TARGETS[1]])
    logs = np.log(np.maximum(raw, 1))
    paths, past = [], []
    for j, side in enumerate(SIDE):
        stress = cal.stress(np.log(t.total_purchase_amt), logs[:, j]) if side else 0.
        y = logs[:, j]-stress
        shape = cal.shape(y)[0]
        level = cal.level(y - shape[:n], side)
        paths.append(np.exp(level + shape[n:]))
        past.append(shape[:n]+stress)
    paths = np.column_stack(paths)
    pooled = _pooled_sum(cal, direct=True)
    for side in (0, 1):
        mask = SIDE == side
        cols = [p for p, keep in zip(past, mask) if keep]
        paths[:, mask] *= _sum_scale(cal, cols, raw[:, mask], side)
        # The pooled estimator is slow after a funding shock. Its precision
        # increases with the number of settled post-break monthly cycles.
        weight = .5*min(1., cal.use.sum()/91)
        paths[:, mask] *= (pooled[side]/paths[:, mask].sum(axis=1).mean())**weight
    return np.rint(paths).astype("int64")


def _alloc(total, weights):
    """Integer pro-rata allocation with deterministic largest-remainder rounding."""
    shares = total*(weights/weights.sum())
    floor = shares.astype("int64")
    extra = int(total-floor.sum())
    if extra:
        floor[np.argsort(floor-shares, kind="stable")[:extra]] += 1
    return floor


def _interest(closes, dow, rate):
    delay = DELAYS[dow]
    effective = closes[-delay].copy()
    for previous, current in zip(closes[-delay:-1], closes[1-delay:]):
        effective = np.where(current < previous, current, effective)
    return effective * int(round(rate*10_000)) // 100_000_000


class Accounts:
    """Simulate account balances for FAQ 8; only fund-flow allocations are estimated."""
    def __init__(self, ledger, train):
        cutoff = train.report_date.iat[-1]
        rows = ledger.window(cutoff, 35)
        users, pos = np.unique(rows.user_id.to_numpy(), return_inverse=True)
        keys = rows.report_date.to_numpy()
        days = train.date_int.tail(5).to_numpy()
        self.closes = []
        for day in days:
            at = keys == day
            balance = np.zeros(len(users), dtype="int64")
            balance[pos[at]] = rows.tBalance.to_numpy()[at]
            self.closes.append(balance)
        self.history_error = int(abs(int(_interest(self.closes[:-1], train.dow.iat[-1],
            train.mfd_daily_yield.iat[-1]).sum())-int(train.share_amt.iat[-1])))
        if self.history_error:
            raise AssertionError(f"FAQ interest reconstruction differs by {self.history_error} fen")
        self.closes = self.closes[-4:]
        self.purchase = np.bincount(pos, weights=rows.direct_purchase_amt)
        self.redeem = np.bincount(pos, weights=rows.total_redeem_amt)

    def simulate(self, o, channels, rates, fixed_purchase=None):
        closes = list(self.closes)
        amounts = channels.copy()
        credits, stocks, totals = [], [], []
        for h, (row, rate, dow) in enumerate(zip(amounts, rates, o.future.dow, strict=True)):
            credit = _interest(closes, dow, rate)
            share = int(credit.sum())
            if fixed_purchase is not None:
                # Offset the change in compounded interest in bank funding, keeping
                # the calibrated purchase path exactly independent of the retail break.
                row[1] = fixed_purchase[h]-share-row[0]
            p = int(row[0]+row[1]+share)
            r = int(row[2:].sum())
            if row.min() < 0:
                raise ValueError("Negative channel")
            available = closes[-1]+credit+_alloc(p-share, self.purchase)
            out = np.minimum(available, _alloc(r, self.redeem))
            short = r-int(out.sum())
            if short:
                remaining = available-out
                if remaining.sum() < short:
                    raise ValueError("Redemptions exceed available stock")
                out += _alloc(short, remaining)
            close = available-out
            if close.min() < 0 or close.sum() != closes[-1].sum()+p-r:
                raise AssertionError("Account balances failed to reconcile")
            stocks.append(int(close.sum()))
            closes = [*closes[1:], close]
            credits.append(share)
            totals.append((p, r))
        return np.array(totals), amounts, np.array(credits), stocks


def _cash(cal, ledger, change):
    o = cal.o
    channels = _channel_paths(cal)
    accounts = Accounts(ledger, o.train)
    rates = _project_rate(o.train, len(o.future))
    calm, parts, share, stocks = accounts.simulate(o, channels, rates)
    actual = calm
    if change.any():
        channels[:, 3] += np.rint(change).astype("int64")
        actual, parts, share, stocks = accounts.simulate(o, channels, rates, calm[:, 0])
    np.testing.assert_array_equal(actual[:, 0], calm[:, 0])
    np.testing.assert_array_equal(actual[:, 0], parts[:, :2].sum(axis=1)+share)
    np.testing.assert_array_equal(actual[:, 1], parts[:, 2:].sum(axis=1))
    np.testing.assert_array_equal(actual[:, 1]-calm[:, 1], np.rint(change))
    return actual, dict(accounting_max_diff_fen=0, faq_cutoff_diff_fen=accounts.history_error,
        daily_components_fen={k: v.tolist() for k, v in zip(CHANNELS, parts.T)},
        share_amt_fen=share.tolist(), closing_stock_fen=stocks)


def _cohort_paths(cal, ledger):
    o, n = cal.o, cal.o.n
    t = o.train
    pref = ledger.cohorts.through(t.report_date.iat[-1])
    stock = pref.transitions[-1].sum(axis=0)
    trans = pref.transitions[-42:].sum(axis=0)
    matrix = trans/trans.sum(axis=1, keepdims=True)
    powers = np.array([0., .30, .50, .60])
    portfolio = np.log(t[["purchase_cap_200k", "redeem_cap_500k"]].to_numpy())
    premium = cal.stress(*portfolio.T)
    shared = [cal.shape(portfolio[:, s]-s*premium)[0] for s in (0, 1)]
    outputs = []
    for is_tier, groups in ((False, pref.cities), (True, pref.tiers)):
        totals = groups.groupby(level=0).sum().reindex(t.date_int)
        np.testing.assert_array_equal(totals[list(data.TARGETS)], t[list(data.TARGETS)])
        forecasts, actual, hist_shapes = [], [], []
        for key, group in groups.groupby(level=1, sort=True):
            g = group.droplevel(1).reindex(t.date_int, fill_value=0)
            values = g[list(data.TARGETS)].to_numpy(float)
            capped = np.log(np.maximum(g[["purchase_cap_200k", "redeem_cap_500k"]].to_numpy(), 1))
            raw = np.log(np.maximum(values, 1.))
            power = powers[key] if is_tier else .45
            end = stock[key] if is_tier else g.tBalance.iat[-1]
            exposure = power*np.log(np.maximum(g.yBalance.to_numpy(), 1.)/max(end, 1.))
            path, history = [], []
            for s in (0, 1):
                local_stress = .5*(premium+cal.stress(*capped.T)) if s else 0.
                y = capped[:, s]-local_stress-exposure
                individual = cal.shape(y)[0]
                # Partial pooling of the less populated cohort holiday and DOM cells.
                shape = shared[s]+np.where(o.ordinary, .68, .30)*(individual-shared[s])
                whale = cal.whale(raw[:, s], capped[:, s])
                level = cal.level(raw[:, s]-whale[:n]-shape[:n]-exposure-local_stress, s)
                path.append(np.exp(level+shape[n:]+whale[n:]))
                history.append(shape[:n]+whale[:n]+exposure+local_stress)
            forecasts.append(np.column_stack(path))
            hist_shapes.append(history)
            actual.append(values)
        paths = np.stack(forecasts, axis=1)
        for s in (0, 1):
            scale = _sum_scale(cal, [v[s] for v in hist_shapes],
                               np.column_stack([v[:, s] for v in actual]), s)
            paths[:, :, s] *= scale
        if is_tier:
            _migrate(paths, stock.copy(), matrix, powers)
        outputs.append(paths.sum(axis=1))
    merged = .55*outputs[0]+.45*outputs[1]
    pooled = _pooled_sum(cal)
    weight = .5*min(1., cal.use.sum()/91)
    merged *= (pooled/merged.mean(axis=0))**weight
    return merged, dict(city_count=pref.cities.index.get_level_values(1).nunique(),
        tier_count=len(stock), city_weight=.55, tier_weight=.45)


class Forecast:
    def __init__(self, kind, ledger):
        self.kind, self.ledger = kind, ledger

    def __call__(self, train, future, cutoff, *, break_enabled=True):
        o = Origin(train, future.assign(is_quarter_end_month=False), cutoff)
        cal = Calendar(o)
        sig = self.ledger.signal(pd.Timestamp(cutoff))
        change = _break_path(o.future, sig)*float(break_enabled)
        with threadpool_limits(limits=1):
            if self.kind == "ledger":
                values, details = _cash(cal, self.ledger, change)
            else:
                if self.kind == "city":
                    values, details = _cohort_paths(cal, self.ledger)
                else:
                    values, fits = _state(cal, self.kind)
                    details = dict(state_fits=fits)
                values[:, 1] += change
        result = o.result(np.rint(values).astype("int64"))
        result.attrs.update(signal=sig, **details)
        return result


def _predict(kind, train, future, cutoff, ledger):
    return Forecast(kind, ledger if ledger is not None else Ledger.read())(train, future, cutoff)


def r5_c1_ucm_stochastic_cn(train, future, cutoff, *, ledger=None):
    return _predict("ucm", train, future, cutoff, ledger)


def r5_c2_sarimax_fastdow_cn(train, future, cutoff, *, ledger=None):
    return _predict("sarimax", train, future, cutoff, ledger)


def r5_b1_7channel_fastdow_cat4(train, future, cutoff, *, ledger=None):
    return _predict("ledger", train, future, cutoff, ledger)


def r5_b2_city_behavioral_fastdow(train, future, cutoff, *, ledger=None):
    return _predict("city", train, future, cutoff, ledger)


MODELS = {f.__name__: f for f in (r5_c1_ucm_stochastic_cn, r5_c2_sarimax_fastdow_cn,
    r5_b1_7channel_fastdow_cat4, r5_b2_city_behavioral_fastdow)}
