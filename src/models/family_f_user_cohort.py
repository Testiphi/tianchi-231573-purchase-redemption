"""Cutoff-frozen user, balance-tier, recurring-date and city forecasts in fen."""

import numpy as np
import pandas as pd
from scipy.linalg import solve

from src.calendar_cn import CALENDAR_COLUMNS
from src.data import TARGETS


MATURE = pd.Timestamp("2014-03-01")
P, R = TARGETS
DIRECT = "direct_purchase_amt"
SIDES = ("purchase", "redeem")


class MicroLedger:
    """Keep the raw rows date-ordered so every callback reads a prefix by date."""

    def __init__(self, rows, profiles):
        self.rows = rows.sort_values("report_date", kind="stable", ignore_index=True)
        self.dates = self.rows["report_date"].to_numpy()
        self.cities = profiles.set_index("user_id", verify_integrity=True)["city"]

    def through(self, cutoff):
        end = self.dates.searchsorted(int(pd.Timestamp(cutoff).strftime("%Y%m%d")), side="right")
        return self.rows.iloc[:end]


class CalendarFit:
    """Huber fits of detrended log ratios with separate ridge priors by feature.

    Fitting uses only the observed prefix, including the rolling normalization.
    The shape and the recent, deseasonalized level are estimated separately.
    """

    def __init__(self, train, future):
        cal = pd.concat([train[list(CALENDAR_COLUMNS)], future[list(CALENDAR_COLUMNS)]],
                        ignore_index=True)
        self.n = n = len(train)
        self.dates = pd.DatetimeIndex(cal.report_date)
        self.h = np.arange(1, len(future) + 1)
        age = np.arange(n - 1, -1, -1)
        dow, dom = cal.dow.to_numpy(int), cal.dom.to_numpy(int)
        holiday, makeup = cal.is_statutory_holiday.to_numpy(), cal.is_makeup_workday.to_numpy()
        weekend, work = dow >= 5, cal.is_workday.to_numpy()
        early = self.dates < MATURE
        pre = cal.is_pre_holiday_workday_1.to_numpy()
        post = cal.is_post_holiday_workday_1.to_numpy()
        special = holiday | makeup | pre | post | cal.is_pre_long_holiday_2.to_numpy()
        self.ordinary = ~special[:n]
        self.weights = np.where(special[:n], .92 ** (age / 110), .5 ** (age / 130))
        self.weights *= np.where(early[:n] & ~special[:n], .30, 1.)
        phase = 2 * np.pi * (dom - 1) / cal.days_in_month.to_numpy()
        # A common workday coefficient transfers information from ordinary days
        # to rare holidays and makeup weekends. Exact DOMs have a stronger prior.
        self.x = np.column_stack([
            np.ones(len(cal)), np.eye(7)[dow], work * 1.8, (cal.workday_streak_pos == 1),
            np.sin(phase), np.cos(phase), .65 * np.sin(2 * phase), .65 * np.cos(2 * phase),
            cal.is_month_start, cal.is_month_end, cal.dom_from_end == 0, cal.is_payday_exact,
            .48 * np.eye(31)[dom - 1], holiday * 1.5, holiday & weekend, cal.holiday_len >= 7,
            makeup * 1.35, cal.is_makeup_sun, pre, post, cal.is_pre_long_holiday_1,
            cal.is_pre_long_holiday_2, cal.is_post_holiday_workday_2,
            early, early & weekend,
        ])

    def fit(self, values, *, prior=None, ridge=2.8, drift=.20, smear=0.0):
        """Forecast a positive rate or level. A pooled coefficient prior is optional."""
        n = self.n
        logs = np.log(np.maximum(np.asarray(values, dtype=float), 1e-12))
        # Fit calendar effects around a prior-days' local normal level. An
        # intercept absorbs the small lag of the trailing baseline during growth.
        base = pd.Series(np.where(self.ordinary, logs, np.nan)).shift(1)
        base = base.rolling(27, min_periods=7).median().to_numpy()
        valid = np.isfinite(base) & np.isfinite(logs)
        y = logs[valid] - base[valid]
        x = self.x[:n][valid]
        w = self.weights[valid]
        center = np.zeros(x.shape[1]) if prior is None else prior
        penalty = np.full(x.shape[1], ridge)
        penalty[0] = .05
        coef = center.copy()
        for _ in range(7):
            residual = y - x @ coef
            scale = max(.045, 1.4826 * np.median(np.abs(residual - np.median(residual))))
            weight = w * np.minimum(1., 1.35 * scale / np.maximum(abs(residual), 1e-9))
            weighted = x.T * weight
            gram = weighted @ x
            gram.flat[::len(coef) + 1] += penalty
            coef = solve(gram, weighted @ y + penalty * center, assume_a="pos")
        shape = self.x @ coef
        adjusted = logs - shape[:n]
        keep = np.isfinite(adjusted) & self.ordinary
        mature = self.dates[:n] >= MATURE
        if np.sum(keep & mature) >= 8:
            keep &= mature
        history = adjusted[keep]
        recent = history[-24:]
        medium = history[-52:]
        level = .67 * np.median(recent) + .33 * np.median(medium)
        slope = 0.
        if len(history) >= 35:
            ids = np.flatnonzero(keep)
            step = np.median(ids[-12:]) - np.median(ids[-35:-23])
            slope = np.clip((np.median(history[-12:]) - np.median(history[-35:-23])) / step,
                            -.007, .007)
        # When summing volatile cohorts, recover a portion of the mean/median
        # gap with bounded empirical residuals; a single whale cannot set it.
        ratios = np.exp(np.clip(medium - np.median(medium), -1.5, 1.5))
        correction = np.mean(np.clip(ratios, *np.quantile(ratios, [.08, .92])))
        level += smear * np.log(correction)
        forecast = np.exp(level + drift * slope * _damped(self.h) + shape[n:])
        return forecast, coef


def _damped(h):
    return (1 - .965 ** np.asarray(h)) / (1 - .965)


def _stock(history, opening, steps, damping=1.):
    """Project from the exact origin with a damped recent log-stock trend."""
    log = np.log(np.maximum(np.asarray(history, dtype=float), 1.))
    slope = np.clip((np.median(log[-7:]) - np.median(log[-35:-28])) / 28, -.006, .006)
    return float(opening) * np.exp(damping * slope * _damped(steps))


def _inputs(train_df, future_df, cutoff):
    train = train_df.loc[train_df.report_date <= cutoff].sort_values("report_date", ignore_index=True)
    future = future_df.loc[:, list(CALENDAR_COLUMNS)].sort_values("report_date", ignore_index=True)
    if train.empty or train.report_date.iloc[-1] != cutoff or future.report_date.iloc[0] <= cutoff:
        raise ValueError("Expected observed cutoff and strictly future calendar dates")
    return train, future, CalendarFit(train, future)


def _frame(future, purchase, redeem, diagnostics):
    return pd.DataFrame(dict(report_date=future.report_date.to_numpy(), pred_purchase=purchase,
                             pred_redeem=redeem, **diagnostics))


def f1_user_count_x_ticket(train_df, future_df, cutoff_date):
    train, future, cal = _inputs(train_df, future_df, cutoff_date)
    active = _stock(train.active_users, train.active_users.iloc[-1], cal.h)
    details = {"active_users": active}
    flows = []
    for side, amount in zip(SIDES, (DIRECT, R)):
        users = train[side + "_users"]
        rate, _ = cal.fit(users / train.active_users, drift=.65)
        ticket, _ = cal.fit(train[amount] / users.clip(lower=1), drift=.25)
        count = active * np.clip(rate, 0., 1.)
        details[side + "_users"], details[side + "_ticket"] = count, ticket
        flows.append(count * ticket)
    direct, redeem = flows
    yield_at_origin = train.mfd_daily_yield.dropna().tail(7).median()
    lagged = train.yBalance.shift(2) * train.mfd_daily_yield / 10_000
    conversion, _ = cal.fit(train.share_amt / lagged.where(lagged > 0), drift=0.)
    openings = train.yBalance.iloc[-2:].to_list()
    closing = float(train.tBalance.iloc[-1])
    shares = []
    for h, factor in enumerate(conversion):
        share = openings[-2] * yield_at_origin * factor / 10_000
        shares.append(share)
        openings.append(closing)
        closing += direct[h] + share - redeem[h]
        if closing <= 0:
            raise ValueError("Simulated aggregate balance became nonpositive")
    details["share_amt"] = shares
    return _frame(future, direct + shares, redeem, details)


def _exposure(balance, users, elasticity):
    return np.maximum(balance, 1.) ** elasticity * np.maximum(users, 1.) ** (1 - elasticity)


def f2_balance_tier_bottomup(train_df, future_df, cutoff_date, *, ledger):
    # Skip the initial census: subsequent first observations all have zero opening balance.
    train, future, cal = _inputs(train_df.loc[train_df.report_date > pd.Timestamp("2013-07-01")],
                                 future_df, cutoff_date)
    raw = ledger.through(cutoff_date)
    closing = raw.loc[raw.report_date == train.date_int.iloc[-1], "tBalance"].to_numpy()
    tier = np.searchsorted([0, 500_000, 5_000_000], closing, side="left")
    balances = np.bincount(tier, weights=closing, minlength=4)
    users = np.bincount(tier, minlength=4)
    if balances.sum() != train.tBalance.iloc[-1]:
        raise ValueError("Tier closing balances must reconcile with cutoff AUM")
    arrivals, _ = cal.fit(train.new_users, drift=.4)
    new_ticket, _ = cal.fit(train.new_users_purchase / train.new_users.clip(lower=1), smear=.60)
    new_flow = arrivals * new_ticket
    details = {"new_users": arrivals, "new_users_purchase": new_flow}
    totals = np.zeros((2, len(future)))
    for k in range(4):
        prefix = f"tier{k}_"
        members = train[prefix + "users"].to_numpy()
        opening = train[prefix + "bal"].to_numpy()
        if k:
            member_path = _stock(members, users[k], cal.h - 1, damping=.50)
            balance_path = _stock(opening, balances[k], cal.h - 1, damping=.50)
            details[prefix + "opening_balance"] = balance_path
        else:
            member_path, _ = cal.fit(members)
        for j, side in enumerate(SIDES):
            amount = train[prefix + side].to_numpy()
            if k == 0 and j == 0:
                # Split first-day buyers once, then add their projected flow once.
                returning = members - train.new_users.to_numpy()
                if (amount < train.new_users_purchase).any() or (returning < 0).any():
                    raise ValueError("New-user cohort does not fit within tier zero")
                exposure, _ = cal.fit(returning)
                rate = (amount - train.new_users_purchase) / np.maximum(returning, 1)
            elif k == 0:
                rate, exposure = amount / np.maximum(members, 1), member_path
            else:
                elasticity = (.62, .78, .90)[k - 1]
                rate = amount / _exposure(opening, members, elasticity)
                exposure = _exposure(balance_path, member_path, elasticity)
            path, _ = cal.fit(rate, ridge=5.5 if k == 3 else 2.8, smear=.65, drift=.12)
            value = path * exposure
            if k == 0 and j == 0:
                value += new_flow
            details[prefix + side] = value
            totals[j] += value
    return _frame(future, *totals, details)


def _scheduled_dom(events, closings, dates, origin, side):
    """Expected amount by DOM with zeros for missed opportunities in the denominator."""
    start = (origin.to_period("M") - 5).start_time
    eligible = dates[(dates >= start) & (dates <= origin)]
    def month_weight(month_id):
        age = origin.year * 12 + origin.month - month_id
        return .83 ** age * np.where(month_id < MATURE.year * 12 + MATURE.month, .55, 1.)

    month_id = eligible.year * 12 + eligible.month
    if len(np.unique(month_id)) < 3:
        return np.zeros(32)
    opportunity = np.bincount(eligible.day, weights=month_weight(month_id), minlength=32)
    sub = events.loc[events.report_date.between(int(start.strftime("%Y%m%d")),
                                                int(origin.strftime("%Y%m%d")))].copy()
    weight = month_weight(sub.month_id.to_numpy())
    sub["weighted_amt"] = weight * sub.amount
    sub["weight"] = weight
    pairs = sub.groupby(["user_id", "dom"], sort=False).agg(
        months=("month_id", "nunique"), mass=("weight", "sum"),
        total=("weighted_amt", "sum"), typical=("amount", "median"))
    pairs = pairs.loc[pairs.months >= 3]
    if pairs.empty:
        return np.zeros(32)
    dom = pairs.index.get_level_values("dom").to_numpy()
    # Pull a noisy mean toward the pair's own median and give one missed
    # opportunity of prior mass to the estimated monthly occurrence probability.
    mean = pairs.total / pairs.mass
    ticket = .65 * np.minimum(mean, 2.5 * pairs.typical) + .35 * pairs.typical
    expected = ticket * pairs.mass / (opportunity[dom] + 1.)
    if side == "redeem":
        balances = closings.reindex(pairs.index.get_level_values("user_id"), fill_value=0).to_numpy()
        # Allow for an intervening deposit during the forecast month.
        expected *= .40 + .60 * np.minimum(1., balances / np.maximum(ticket, 1.))
    return np.bincount(dom, weights=expected, minlength=32)


def _origin_anomaly(events, closing_rows, dates, origin, targets, side):
    past = dates[dates <= origin]
    day = int(origin.strftime("%Y%m%d"))
    closings = closing_rows.loc[closing_rows.report_date == day].set_index("user_id").tBalance
    schedule = _scheduled_dom(events, closings, past, origin, side)
    exposure = past[-183:]
    dow_center = np.bincount(exposure.dayofweek, weights=schedule[exposure.day], minlength=7)
    dow_center /= np.maximum(np.bincount(exposure.dayofweek, minlength=7), 1)
    return schedule[targets.day], schedule[targets.day] - dow_center[targets.dayofweek]


def f3_recurring_schedule_hybrid(train_df, future_df, cutoff_date, *, ledger):
    train, future, cal = _inputs(train_df, future_df, cutoff_date)
    raw = ledger.through(cutoff_date)
    dates = pd.DatetimeIndex(train.report_date)
    months = dates.to_period("M")
    origins = []
    for month in months.unique()[3:]:
        indices = np.flatnonzero(months == month)
        origins.append((dates[indices[0]] - pd.Timedelta(days=1), indices))
    future_dates = pd.DatetimeIndex(future.report_date)
    close_dates = [int(o.strftime("%Y%m%d")) for o, _ in origins] + [train.date_int.iloc[-1]]
    closes = raw.loc[raw.report_date.isin(close_dates), ["report_date", "user_id", "tBalance"]]
    details, forecasts = {}, []
    for side, driver, target in zip(SIDES, (DIRECT, R), TARGETS):
        events = raw.loc[raw[driver] > 0, ["user_id", "report_date", driver]].rename(columns={driver: "amount"})
        events["dom"] = events.report_date % 100
        events["month_id"] = events.report_date // 10_000 * 12 + events.report_date // 100 % 100
        # Each training month's residual uses schedules frozen before its first
        # day. Retrospectively labeling the whole training set would inflate the signal.
        historical = np.zeros(len(train))
        for origin, indices in origins:
            _, historical[indices] = _origin_anomaly(events, closes, dates, origin, dates[indices], side)
        scheduled, anomaly = _origin_anomaly(events, closes, dates, cutoff_date, future_dates, side)
        gain = .75
        core, _ = cal.fit(train[target] - gain * historical, ridge=3.8, drift=.15)
        control, _ = cal.fit(train[target], ridge=3.8, drift=.15)
        details.update({side + "_schedule": scheduled, side + "_offset": gain * anomaly,
                        side + "_core": core, side + "_no_schedule": control})
        forecasts.append(np.maximum(1., core + gain * anomaly))
    return _frame(future, *forecasts, details)


def f4_city_cohort_bottomup(train_df, future_df, cutoff_date, *, ledger):
    train, future, cal = _inputs(train_df, future_df, cutoff_date)
    raw = ledger.through(cutoff_date)
    codes = raw.user_id.map(ledger.cities)
    if codes.isna().any():
        raise ValueError("Observed user without a city profile")
    city = raw.groupby([raw.report_date, codes.rename("city")], sort=True)[[P, R, "yBalance", "tBalance"]].sum()
    daily = city.groupby(level=0).sum().reindex(train.date_int)
    if not np.array_equal(daily[[P, R, "yBalance", "tBalance"]].to_numpy(),
                          train[[P, R, "yBalance", "tBalance"]].to_numpy()):
        raise ValueError("City totals must reconcile with the fold's observed daily panel")
    # Partial AUM elasticity tempers noisy changes in the local turnover denominator.
    elasticity = .60
    global_exposure = np.maximum(daily.yBalance.to_numpy(), 1.) ** elasticity
    priors = [cal.fit(train[target] / global_exposure)[1] for target in TARGETS]
    totals = np.zeros((2, len(future)))
    details = {}
    for code, block in city.groupby(level="city"):
        block = block.droplevel("city").reindex(train.date_int, fill_value=0)
        aum = block.yBalance.to_numpy()
        opening = _stock(aum, block.tBalance.iloc[-1], cal.h - 1, damping=.40)
        for j, (side, target) in enumerate(zip(SIDES, TARGETS)):
            rate = block[target].to_numpy() / np.maximum(aum, 1.) ** elasticity
            path, _ = cal.fit(rate, prior=priors[j], ridge=16., drift=.15, smear=.85)
            flow = path * opening ** elasticity
            totals[j] += flow
            details[f"city_{code}_{side}"] = flow
    return _frame(future, *totals, details)


MODELS = {fn.__name__: fn for fn in (f1_user_count_x_ticket, f2_balance_tier_bottomup,
                                      f3_recurring_schedule_hybrid, f4_city_cohort_bottomup)}
