"""Cutoff-local state-space, spline and bottom-up flow forecasts in fen."""

import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor

from src.calendar_cn import CALENDAR_COLUMNS
from src.cv import PREDICTIONS
from src.data import TARGETS
from src.models import family_a_periodic as periodic
from src.models import family_c_stat_ts as ts
from src.models import family_e_linear_kernel as gam


SIDES = ("purchase", "redeem")
CAPS = ["purchase_cap_200k", "redeem_cap_200k"]
TIER_LIMITS = [0, 500_000, 5_000_000]  # fen; upper edge belongs to the lower tier


class Origin:
    def __init__(self, train_df, future_df, cutoff):
        cutoff = pd.Timestamp(cutoff)
        self.train = train_df.loc[train_df.report_date <= cutoff].sort_values(
            "report_date", ignore_index=True)
        self.future = future_df[list(CALENDAR_COLUMNS)].sort_values("report_date", ignore_index=True)
        dates = pd.DatetimeIndex(self.train.report_date)
        if (dates.empty or self.future.empty or dates[-1] != cutoff
                or not dates.equals(pd.date_range(dates[0], cutoff))
                or not pd.DatetimeIndex(self.future.report_date).equals(
                    pd.date_range(cutoff + pd.Timedelta(days=1), periods=len(self.future)))):
            raise ValueError("Expected contiguous daily history through cutoff and subsequent calendar")
        self.n = len(dates)
        self.cal = pd.concat([self.train[list(CALENDAR_COLUMNS)], self.future], ignore_index=True)
        self.dow = self.cal.dow.to_numpy(int)
        self.ordinary = self.cal.eval_slice.isin(["normal_workday", "normal_weekend"]).to_numpy()
        self.mature = self.cal.report_date.ge(periodic.MATURE).to_numpy()
        self.work = self.cal.is_workday.to_numpy(bool)
        self.quarter = (self.work & self.cal.is_quarter_end_month.to_numpy(bool)).astype(float)
        self.month = (self.train.year * 12 + self.train.month - 1).to_numpy()
        observed_yield = self.train.mfd_7daily_yield.ffill().to_numpy(float)
        if not (np.isfinite(observed_yield) & (observed_yield > 0)).all():
            raise ValueError("Need positive historical seven-day yields")
        # Forecast log yield equals the last observed log yield at every horizon.
        self.log_yield = np.r_[np.log(observed_yield / observed_yield[-1]),
                               np.zeros(len(self.future))]

    def premium(self, logs):
        """Redemption contrast on ordinary business days of adjacent months.

        Use redemption/purchase before the growth break. Require both neighbors
        there so that the growing user base cannot itself create a premium.
        """
        total, mass = 0., .40
        for mature in (False, True):
            use = self.ordinary[:self.n] & self.work[:self.n] & (self.mature[:self.n] == mature)
            series = logs[:, 1] if mature else logs[:, 1] - logs[:, 0]
            months = {}
            for month in np.unique(self.month[use]):
                values = series[use & (self.month == month)]
                if len(values) >= 6:
                    months[month] = (np.median(values), min(1., len(values) / 16.))
            for month, (quarter, size) in months.items():
                if month % 3 != 2:
                    continue
                neighbors = [months[i] for i in (month - 1, month + 1) if i in months]
                if len(neighbors) < (1 if mature else 2):
                    continue
                weight = size * min(s for _, s in neighbors) * (1. if mature else .55)
                total += weight * np.clip(quarter - np.mean([v for v, _ in neighbors]), -.42, .42)
                mass += weight
        return total / mass

    def macro(self, elasticity, premium):
        offsets = self.log_yield[:, None] * np.asarray(elasticity)
        offsets[:, 1] += premium * self.quarter
        return offsets

    def anchor(self, deseasonal, q=.5):
        """Log level at origin yield, shrunk across ordinary mature-day windows."""
        rows = np.flatnonzero(self.mature[:self.n] & self.ordinary[:self.n])
        if not len(rows):
            raise ValueError("Need observed ordinary days in the mature regime")
        level = 0.
        for window, weight in ((21, .30), (35, .25), (63, .20), (self.n, .25)):
            ids = rows[rows >= self.n - window]
            level += weight * np.quantile(deseasonal[ids if len(ids) else rows], q, axis=0)
        return level

    def result(self, amounts, details=None):
        if not (np.isfinite(amounts) & (amounts > 0)).all():
            raise FloatingPointError("Invalid forecast amount")
        result = pd.DataFrame(amounts, columns=PREDICTIONS)
        result.insert(0, "report_date", self.future.report_date)
        if details:
            result = result.assign(**details)
        return result


def _state_calendar(origin, logs):
    """C2 event contrasts plus mature ordinary-day weekday and DOM residuals."""
    n, cal = origin.n, origin.cal
    history, future, weekly, level = ts._calendar_prior(origin.train, origin.future, logs, "sarimax")
    shape = np.r_[history, future]
    ordinary = origin.ordinary[:n]
    # Conditional on the observed local level, update weekday and month-position
    # effects. Earlier observations supply weak priors for short mature folds.
    dow = np.eye(7)[origin.dow]
    dom = cal.dom.to_numpy()
    angle = 2 * np.pi * (dom - 1) / cal.days_in_month.to_numpy()
    x = np.column_stack([dow, np.sin(angle), np.cos(angle), np.sin(2*angle),
                         np.cos(2*angle), np.eye(31)[dom-1], cal.is_payday_shifted])
    weights = np.exp2(-np.arange(n-1, -1, -1) / 100) * np.where(origin.mature[:n], 1., .12)
    center = np.average(x[:n][ordinary], axis=0, weights=weights[ordinary])
    x -= center
    response = logs - level - history
    beta = ts._ridge(x[:n][ordinary], response[ordinary] - np.median(response[ordinary]),
                     weights[ordinary], [1.2]*7 + [5.]*4 + [7.]*31 + [6.])
    shape += (x @ beta) * origin.ordinary

    # A returning makeup Sunday borrows Monday, a pre-holiday makeup day
    # borrows Friday. Learn remaining makeup contrasts from both regimes.
    makeup = cal.is_makeup_workday.to_numpy()
    post = cal.is_post_holiday_workday_1.to_numpy()
    role = np.where(post, 0, 4)
    normal = origin.ordinary[:n] & origin.mature[:n]
    typical = np.array([np.median(shape[:n][normal & (origin.dow[:n] == day)])
                        if np.any(normal & (origin.dow[:n] == day)) else weekly[day]
                        for day in range(7)])
    for returning in (False, True):
        group = makeup & (post == returning)
        support = group[:n]
        analogue = typical[role[group]]
        correction = 0.
        if support.any():
            residual = logs[support] - level[support] - typical[role[:n][support]]
            correction = np.clip(np.median(residual), -.35, .35) * support.sum() / (support.sum()+4)
        shape[group] = analogue + correction
    return shape, weekly, level


def _state_model(train_df, future_df, cutoff_date, kalman):
    o = Origin(train_df, future_df, cutoff_date)
    raw = np.log(o.train[list(TARGETS)].to_numpy(float))
    macro = o.macro((.95, .08), o.premium(raw))
    logs = raw - macro[:o.n]
    use = o.train.report_date.ge(ts.BREAK).to_numpy()
    dow = o.dow[:o.n][use]
    amounts = []
    for side in range(2):
        shape, weekly, level = _state_calendar(o, logs[:, side])
        x, ahead = shape[:o.n][use], shape[o.n:]
        reference = level[use] + x
        observed = logs[use, side]
        clean = ts._clean(observed, reference)
        concentration = (o.train["top5_" + SIDES[side]] / o.train[TARGETS[side]]).to_numpy()[use]
        clean = ts._winsor_whales(clean, reference, concentration)
        # Recover the ordinary median after winsorization without undoing
        # individual clipped innovations.
        ordinary = o.ordinary[:o.n][use]
        clean += np.median((observed - clean)[ordinary])
        anchor = o.anchor(logs[:, side] - shape[:o.n], q=.48)
        if kalman:
            # The weekly state is initialized with the ordinary weekday prior.
            # Seven zero-exog steps isolate its complete cycle and local level.
            cycle = ts._ucm(clean, x - weekly[dow], np.zeros(7), dow, weekly, {})
            state_level = cycle.mean()
            seasonal = np.resize(cycle - state_level, len(ahead))
            projection = .72*anchor + .28*state_level + seasonal + ahead - weekly[o.dow[o.n:]]
        else:
            local = pd.Series(clean - x).ewm(halflife=12, adjust=True).mean().to_numpy()
            lag = np.r_[local[0], local[:-1]]
            error = ts._sarimax(clean - lag, x, ahead, True, {})
            projection = .72*anchor + .28*local[-1] + error
        amounts.append(np.exp(projection + macro[o.n:, side]))
    pred = np.column_stack(amounts)
    if not kalman:
        # Preserve the separately validated C2 rare-event state. Sparse closure
        # observations do not identify a new yield elasticity. Only a change
        # into a quarter-end workday adds liquidity to its pre-holiday path.
        rare = o.future.eval_slice.isin(["statutory_holiday", "pre_holiday_workday"]).to_numpy()
        if rare.any():
            event = ts.c2_sarimax_log_exog(o.train, o.future, cutoff_date)[PREDICTIONS].to_numpy(copy=True)
            entering = not o.train.is_quarter_end_month.iloc[-1]
            event[:, 1] *= np.exp(macro[o.n:, 1] * entering)
            pred[rare] = event[rare]
    return o.result(pred)


def w2_c1_sarimax_qend_yield(train_df, future_df, cutoff_date):
    return _state_model(train_df, future_df, cutoff_date, kalman=False)


def w2_c2_kalman_ucm_qend_yield(train_df, future_df, cutoff_date):
    return _state_model(train_df, future_df, cutoff_date, kalman=True)


def _cap_rescale(o, raw_logs, capped_logs, shape, elasticity, capped_premium):
    """Map a typical capped flow to a typical uncapped flow at cutoff yield.

    The median individual-day uplift can be zero even if the raw conditional
    median moves: a whale need not arrive on the same rank-order day. Estimate
    both medians on matching rows and shrink the work/off contrasts.
    """
    raw_premium = o.premium(raw_logs)
    raw_macro = o.macro(elasticity, raw_premium)
    capped_macro = o.macro(elasticity, capped_premium)
    raw = raw_logs - shape[:o.n] - raw_macro[:o.n]
    capped = capped_logs - shape[:o.n] - capped_macro[:o.n]
    use = o.ordinary[:o.n] & o.mature[:o.n] & (np.arange(o.n) >= o.n - 70)
    pooled = o.anchor(raw, .48) - o.anchor(capped, .48)
    output = np.tile(pooled, (len(o.future), 1))
    for work in (False, True):
        group = use & (o.work[:o.n] == work)
        if group.any():
            mass = group.sum()
            uplift = np.median(raw[group], axis=0) - np.median(capped[group], axis=0)
            output[o.work[o.n:] == work] = (mass*uplift + 7*pooled)/(mass+7)
    return output + raw_macro[o.n:] - capped_macro[o.n:]


def w2_e1_spline_gam_qend_whale(train_df, future_df, cutoff_date):
    o = Origin(train_df, future_df, cutoff_date)
    capped = o.train[CAPS].to_numpy(float)
    raw = o.train[list(TARGETS)].to_numpy(float)
    capped_logs = np.log(capped)
    elasticity = (.95, .08)
    premium = o.premium(capped_logs)
    macro = o.macro(elasticity, premium)
    logs = capped_logs - macro[:o.n]
    # Periodic cubic B-splines for weekday, month and weekend/month interaction.
    # A makeup day starts at its ordinary workday analogue on the weekly spline.
    frame = o.cal.copy()
    makeup = frame.is_makeup_workday
    frame.loc[makeup, "dow"] = np.where(frame.loc[makeup, "is_post_holiday_workday_1"], 0, 4)
    frame.loc[makeup, "is_weekend"] = False
    week = gam._spline(frame.dow, 7., 7)
    month = gam._spline(frame.dom_frac, 1., 7)
    weekend = frame.is_weekend.to_numpy()[:, None]
    # A regime-specific weekly term lets the long growth period inform the month
    # spline without forcing its different weekday pattern onto the mature regime.
    x = np.column_stack([week, week * ~o.mature[:, None], month, month * weekend,
                         frame.is_month_end, frame.is_payday_shifted, frame.dom == 1,
                         np.eye(31)[frame.dom.to_numpy()-1] * .45])
    levels = [ts._local_reference(col, o.dow[:o.n], o.ordinary[:o.n])[0] for col in logs.T]
    y = logs - np.column_stack(levels)
    ordinary = o.ordinary[:o.n] & ~ts._events(o.train).any(axis=1)
    # The sampled weekly spline has only seven phases. Shrink its coefficients
    # toward the ordinary-day profile of the current regime, rather than a flat
    # week. Fit the smooth monthly and weekly deviations about that prior.
    weekly = np.zeros((len(o.cal), 2))
    role = frame.dow.to_numpy(int)
    all_week = np.array([np.median(y[ordinary & (o.dow[:o.n] == d)], axis=0) for d in range(7)])
    for regime in (False, True):
        rows = ordinary & (o.mature[:o.n] == regime)
        for d in range(7):
            group = rows & (o.dow[:o.n] == d)
            estimate = all_week[d]
            if group.any():
                count = group.sum()
                estimate = (count*np.median(y[group], axis=0) + 4*estimate)/(count+4)
            weekly[(o.mature == regime) & (role == d)] = estimate
    weight = np.where(o.mature[:o.n], 1., .30)[ordinary]
    design = x[:o.n][ordinary]
    deviations = y[ordinary] - weekly[:o.n][ordinary]
    shape = weekly + .60 * gam._quantile_predict(design, deviations, weight, x, alpha=.004)
    events = ts._events(o.cal)
    # A makeup worker already receives the returning/pre-holiday workday
    # analogue in the spline. Estimate the remaining makeup contrast once.
    events[makeup.to_numpy(), 4:] = 0
    event_weights = np.exp2(-np.arange(o.n - 1, -1, -1) / 180)
    for side in range(2):
        fit = HuberRegressor(epsilon=1.35, alpha=8., max_iter=350)
        fit.fit(design, deviations[:, side], sample_weight=weight)
        shape[:, side] += .40 * fit.predict(x)
        # Fit sparse contrasts after the ordinary-day spline. Pre-holiday and
        # statutory contrasts share information across the growth break.
        residual = y[:, side] - shape[:o.n, side]
        for regime in (False, True):
            rows = o.mature[:o.n] == regime
            residual[rows] -= np.median(residual[ordinary & rows])
        beta = ts._ridge(events[:o.n], residual, event_weights, [2, 2, 4, 5, 3, 4, 3, 4])
        shape[:, side] += events @ beta
    level = o.anchor(logs - shape[:o.n], q=.48)
    uplift = _cap_rescale(o, np.log(raw), capped_logs, shape, elasticity, premium)
    return o.result(np.exp(level + shape[o.n:] + macro[o.n:] + uplift))


def _sum_calibration(o, residuals, values):
    """Median historical aggregate / sum of conditional cohort medians.

    Reconstruct each training day's expected cohort flow using its own local
    level. This recovers the median/aggregation gap without projecting totals.
    """
    use = o.ordinary[:o.n] & o.mature[:o.n]
    expected = np.zeros_like(values[0])
    for resid, value in zip(residuals, values):
        local = pd.DataFrame(resid)
        local.loc[~use] = np.nan
        local = local.rolling(35, min_periods=3, center=True).median().to_numpy()
        expected += value * np.exp(np.clip(local - resid, -12., 12.))
    use &= np.isfinite(expected).all(axis=1) & (expected > 0).all(axis=1)
    ratios = np.sum(values, axis=0)[use] / expected[use]
    return np.clip(np.median(ratios[-63:], axis=0), .88, 1.20)


def _tier_stocks(ledger, o):
    rows = ledger.through(o.train.report_date.iloc[-1])
    # The transition probabilities are balance weighted, not head-count weighted.
    recent = rows.loc[rows.report_date >= o.train.date_int.iloc[-42]]
    source = np.searchsorted(TIER_LIMITS, recent.yBalance.to_numpy())
    target = np.searchsorted(TIER_LIMITS, recent.tBalance.to_numpy())
    weights = recent.tBalance.to_numpy(float)
    matrix = np.bincount(4*source+target, weights=weights, minlength=16).reshape(4, 4)
    matrix /= matrix.sum(axis=1, keepdims=True)
    last = recent.report_date.to_numpy() == o.train.date_int.iloc[-1]
    stock = np.bincount(target[last], weights=weights[last], minlength=4)
    if stock.sum() != o.train.tBalance.iloc[-1] or not np.isfinite(matrix).all():
        raise ValueError("Invalid cutoff tier balances or migrations")
    return stock, matrix


def w2_f1_tier_bottomup_qend(train_df, future_df, cutoff_date, *, ledger):
    o = Origin(train_df, future_df, cutoff_date)
    cal = periodic._Calendar(o.cal)
    stock, migration = _tier_stocks(ledger, o)
    reference = np.maximum(stock, 1.)
    asset_power = np.array([0., .30, .50, .60])
    values, residuals, paths = [], [], []
    total_logs = np.log(o.train[list(TARGETS)].to_numpy())
    pooled = o.premium(total_logs)
    shared = np.column_stack([_state_calendar(o, y)[0] for y in total_logs.T])
    ordinary = o.ordinary[:o.n] & o.mature[:o.n]
    for k in range(4):
        flows = o.train[[f"tier{k}_{side}" for side in SIDES]].to_numpy(float)
        balance = o.train[f"tier{k}_bal"].to_numpy(float)
        logs = np.log(np.maximum(flows, 1.)) - asset_power[k]*np.log(np.maximum(balance, 1.)/reference[k])[:, None]
        macro = np.zeros((len(o.cal), 2))
        if k >= 2:
            # Liquidity and yield sensitivity are concentrated in large balances.
            # Pool noisy cohort contrasts toward the same-fold portfolio estimate.
            local = o.premium(logs)
            premium = (.55*pooled + .45*local) * (.60 if k == 2 else 1.22)
            macro = o.macro((.78 if k == 2 else 1.35, .08), premium)
        normalized = logs - macro[:o.n]
        shape = periodic._eb_shape(cal, normalized, len(o.cal), profile=1)
        # Shrink sparse tier-specific holiday factors toward the cross-regime
        # portfolio calendar. Align each prior with that tier's ordinary DOW.
        deviation = shape[:o.n] - shared[:o.n]
        by_day = np.array([np.median(deviation[ordinary & (o.dow[:o.n] == d)], axis=0)
                           for d in range(7)])
        prior = shared + by_day[o.dow]
        for event in np.unique(cal.event[~cal.normal]):
            days = cal.event == event
            mass = np.sum(days[:o.n] * np.where(o.mature[:o.n], 1., .35))
            shape[days] += 5./(5.+mass) * (prior[days] - shape[days])
        residual = normalized - shape[:o.n]
        paths.append(np.exp(o.anchor(residual, .49) + shape[o.n:] + macro[o.n:]))
        residuals.append(residual)
        values.append(flows)
    if not np.array_equal(np.sum(values, axis=0), o.train[list(TARGETS)].to_numpy()):
        raise ValueError("Opening-tier flows do not reconcile to panel")
    paths = np.stack(paths, axis=1) * _sum_calibration(o, residuals, values)
    openings = np.empty(paths.shape[:2])
    for i, daily in enumerate(paths):
        openings[i] = stock
        daily *= (np.maximum(stock, 1.)/reference)[:, None] ** asset_power[:, None]
        daily[:, 1] = np.minimum(daily[:, 1], stock + daily[:, 0])
        close = stock + daily[:, 0] - daily[:, 1]
        stock = close @ migration
        if (stock < 0).any() or not np.isclose(stock.sum(), close.sum()):
            raise FloatingPointError("Tier migration failed to conserve closing AUM")
    details = {f"tier{k}_{side}": paths[:, k, j] for k in range(4) for j, side in enumerate(SIDES)}
    details.update({f"tier{k}_opening": openings[:, k] for k in range(4)})
    return o.result(paths.sum(axis=1), details)


def w2_f2_city_bottomup_qend(train_df, future_df, cutoff_date, *, ledger):
    o = Origin(train_df, future_df, cutoff_date)
    rows = ledger.through(pd.Timestamp(cutoff_date))
    city = rows.user_id.map(ledger.cities)
    if city.isna().any():
        raise ValueError("Unmapped historical city")
    fields = [*TARGETS, "yBalance", "tBalance"]
    grouped = rows.groupby([rows.report_date, city.rename("city")], sort=True)[fields].sum()
    total = grouped.groupby(level=0).sum().reindex(o.train.date_int)
    if not np.array_equal(total.to_numpy(), o.train[fields].to_numpy()):
        raise ValueError("Historical city flows or balances do not reconcile")
    logs = np.log(total[list(TARGETS)].to_numpy(float))
    macro = o.macro((.95, .08), o.premium(logs))
    # All cities share the holiday/makeup contrasts; ordinary weekday and
    # within-month deviations have city-specific, zero-centered ridge priors.
    shared = np.column_stack([_state_calendar(o, y)[0] for y in (logs-macro[:o.n]).T])
    role = periodic._Calendar(o.cal).role_dow
    angle = 2*np.pi*o.cal.dom_frac.to_numpy()
    x = np.column_stack([np.eye(7)[role], np.sin(angle), np.cos(angle),
                         np.sin(2*angle), np.cos(2*angle), o.cal.is_month_end])
    use = o.ordinary[:o.n]
    weight = np.where(o.mature[:o.n], 1., .25) * np.exp2(-np.arange(o.n-1, -1, -1)/120)
    values, residuals, paths, codes = [], [], [], []
    for code, block in grouped.groupby(level="city"):
        block = block.droplevel("city").reindex(o.train.date_int, fill_value=0)
        flows = block[list(TARGETS)].to_numpy(float)
        share = np.log(np.maximum(flows, 1.)) - logs
        typical = pd.DataFrame(share).rolling(35, center=True, min_periods=1).median().to_numpy()
        beta = np.column_stack([ts._ridge(x[:o.n][use], y[use], weight[use], np.full(x.shape[1], 15.))
                                for y in (share-typical).T])
        shape = shared + x @ beta
        # Estimate local turnover with partial AUM elasticity. Tomorrow's known
        # city opening is the cutoff close; hold it frozen for longer horizons.
        open_ratio = np.maximum(block.yBalance.to_numpy(), 1.) / max(block.tBalance.iloc[-1], 1.)
        local = np.log(np.maximum(flows, 1.)) - .45*np.log(open_ratio)[:, None]
        residual = local - shape[:o.n] - macro[:o.n]
        paths.append(np.exp(o.anchor(residual, .49) + shape[o.n:] + macro[o.n:]))
        values.append(flows)
        residuals.append(residual)
        codes.append(code)
    paths = np.stack(paths, axis=1) * _sum_calibration(o, residuals, values)
    details = {f"city_{code}_{side}": paths[:, k, j] for k, code in enumerate(codes)
               for j, side in enumerate(SIDES)}
    return o.result(paths.sum(axis=1), details)


MODELS = {fn.__name__: fn for fn in (
    w2_c1_sarimax_qend_yield, w2_c2_kalman_ucm_qend_yield, w2_e1_spline_gam_qend_whale,
    w2_f1_tier_bottomup_qend, w2_f2_city_bottomup_qend,
)}
