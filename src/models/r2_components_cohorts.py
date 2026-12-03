"""Round 2B fixed-origin structural forecasts. All input and output amounts are fen."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pcsv
import pyarrow.dataset as ds

from src.data import AMOUNTS, ROOT, TARGETS
from src.models.family_b_components import COMPONENTS
from src.models.wave35_gbdt_comp import _confirmation_factors, _project_rate


DATA_DIR = ROOT / "Purchase Redemption Data"
BALANCE_PATH = DATA_DIR / "user_balance_table.csv"
RAW_SCHEMA = pa.schema([(key, pa.int64()) for key in ("user_id", "report_date", *AMOUNTS)])
CAP_FIELDS = ("purchase_bal_amt", "purchase_bank_amt", "tftocard_amt")
FLOW_FIELDS = [*TARGETS, "purchase_cap_200k", "redeem_cap_500k", "users"]
CALENDAR_FIELDS = [
    "report_date", "dow", "dom", "days_in_month", "dom_from_end", "is_statutory_holiday",
    "is_makeup_workday", "is_post_holiday_workday_1", "is_pre_holiday_workday_1",
    "is_pre_long_holiday_1", "is_pre_long_holiday_2", "is_payday_exact", "is_payday_shifted",
    "workday_idx_in_month", "workday_idx_from_month_end",
]
MATURE = pd.Timestamp("2014-03-01")
DOM_START = pd.Timestamp("2014-04-01")


@dataclass
class Prefix:
    components: pd.DataFrame
    tiers: pd.DataFrame
    cities: pd.DataFrame


class RawLedger:
    """The scanner returns only eligible rows. Cache daily summaries by exact cutoff and source."""

    def __init__(self, path=BALANCE_PATH):
        fmt = ds.CsvFileFormat(read_options=pcsv.ReadOptions(block_size=8 << 20),
                               convert_options=pcsv.ConvertOptions(column_types=RAW_SCHEMA))
        self.dataset = ds.dataset(str(Path(path)), schema=RAW_SCHEMA, format=fmt)
        profiles = pd.read_csv(DATA_DIR / "user_profile_table.csv", usecols=["user_id", "city"])
        self.city = profiles.set_index("user_id", verify_integrity=True).city
        self.prefixes = {}

    def through(self, cutoff):
        key = int(pd.Timestamp(cutoff).strftime("%Y%m%d"))
        if key in self.prefixes:
            return self.prefixes[key]
        cols = ["report_date", "user_id", "yBalance", *TARGETS, "direct_purchase_amt",
                "share_amt", *CAP_FIELDS]
        batches = self.dataset.to_batches(columns=cols, filter=ds.field("report_date") <= key,
                                          batch_size=180_000, batch_readahead=1)
        parts, tiers, cities = [], [], []
        for batch in batches:
            if not batch.num_rows:
                continue
            rows = batch.to_pandas()
            day = rows.report_date
            if day.max() > key:
                raise ValueError("Raw scanner returned a later date than requested")
            capped = rows[list(CAP_FIELDS)].clip(upper=[20_000_000, 20_000_000, 50_000_000], axis=1)
            parts.append(capped.groupby(day).sum())
            tier = np.searchsorted([0, 500_000, 5_000_000], rows.yBalance)
            city = rows.user_id.map(self.city)
            if city.isna().any():
                raise ValueError("Missing city for an observed user")
            rows["purchase_cap_200k"] = rows.direct_purchase_amt.clip(upper=20_000_000) + rows.share_amt
            rows["redeem_cap_500k"] = rows.total_redeem_amt.clip(upper=50_000_000)
            rows["users"] = 1
            for bucket, label, dest in ((tier, "tier", tiers), (city, "city", cities)):
                grouped = rows[FLOW_FIELDS].groupby([day, pd.Index(bucket, name=label)], sort=False).sum()
                dest.append(grouped)

        def combine(frames):
            grouped = pd.concat(frames)
            return grouped.groupby(level=grouped.index.names).sum()

        prefix = Prefix(combine(parts), combine(tiers), combine(cities))
        if prefix.components.index[-1] != key:
            raise ValueError("Missing raw cutoff day")
        self.prefixes[key] = prefix
        return prefix


def _split(train, future, cutoff):
    cutoff = pd.Timestamp(cutoff)
    history = train.loc[train.report_date.between("2013-09-01", cutoff)].sort_values(
        "report_date", ignore_index=True)
    future = future[CALENDAR_FIELDS].sort_values("report_date", ignore_index=True)
    if not pd.DatetimeIndex(history.report_date).equals(pd.date_range("2013-09-01", cutoff)):
        raise ValueError("Need a complete ledger through the cutoff")
    if not len(future) or not pd.DatetimeIndex(future.report_date).equals(
            pd.date_range(cutoff + pd.Timedelta(days=1), periods=len(future))):
        raise ValueError("Need consecutive dates immediately following the cutoff")
    return history, future


def active_user_path(train, horizon):
    """Local linear growth, anchored at the observed count, with decaying increments."""
    counts = train.active_users.to_numpy(float)[-28:]
    t = np.arange(len(counts))
    slope = np.polyfit(t, counts, 1, w=np.exp2((t-t[-1])/18))[0]
    h = np.arange(1, horizon+1)
    return np.maximum(1., counts[-1] + slope * 65 * -np.expm1(-h/65))


class Calendar:
    """Shared calendar design; only past observations enter the seasonal estimates."""

    def __init__(self, train, future):
        frame = pd.concat([train[CALENDAR_FIELDS], future[CALENDAR_FIELDS]], ignore_index=True)
        self.n = len(train)
        self.h = np.arange(1, len(future)+1)
        self.age = np.arange(self.n-1, -1, -1)
        self.mature = train.report_date.ge(MATURE).to_numpy()
        self.dom_regime = frame.report_date.ge(DOM_START).to_numpy()
        dow = frame.dow.to_numpy(int)
        holiday = frame.is_statutory_holiday.to_numpy(bool)
        makeup = frame.is_makeup_workday.to_numpy(bool)
        post = frame.is_post_holiday_workday_1.to_numpy(bool)
        self.role = np.where(holiday & (dow < 5), 6, dow)
        self.role[makeup] = np.where(post[makeup], 0, 4)
        self.role[post & ~makeup & (dow < 5)] = 0
        self.event = np.select([
            holiday & (dow < 5), holiday, makeup & post, makeup,
            frame.is_pre_long_holiday_1, frame.is_pre_long_holiday_2,
            frame.is_pre_holiday_workday_1, post], np.arange(1, 9), 0)
        phase = 2*np.pi*(frame.dom.to_numpy()-1)/frame.days_in_month
        self.dom = np.column_stack([
            np.sin(phase), np.cos(phase), np.sin(2*phase), np.cos(2*phase),
            frame.dom <= 3, frame.dom_from_end <= 2, frame.dom.eq(1),
            frame.is_payday_exact, frame.is_payday_shifted,
            frame.dom.eq(10), frame.dom.eq(15) | frame.dom.eq(16),
            frame.workday_idx_in_month.eq(1), frame.workday_idx_from_month_end.eq(0),
        ])


def _shape(cal, values):
    """Fit relative DOW means, damped April-onward DOM/payday terms, then holiday residuals."""
    n, age = cal.n, cal.age
    # Centered denominators are computed separately within each *training* regime.
    # They are used to fit recurring calendar effects, never as forecast anchors.
    background = np.empty_like(values)
    for regime in (cal.mature, ~cal.mature):
        if regime.any():
            local = pd.DataFrame(values[regime])
            background[regime] = local.rolling(29, center=True, min_periods=1).mean()
    ratio = values / np.maximum(background, 1e-9)
    ordinary = cal.event[:n] == 0
    w = np.exp2(-age/52) * np.where(cal.mature, 1., .22) * ordinary
    days = []
    for day in range(7):
        mass = w * (cal.role[:n] == day)
        days.append((mass @ ratio + .45) / (mass.sum()+.45))
    season = np.asarray(days)[cal.role]
    dom_w = np.exp2(-age/48) * cal.dom_regime[:n] * ordinary
    x = cal.dom[:n]
    residual = ratio / np.maximum(season[:n], .05) - 1
    # A common zero prior damps noisy month-position effects at sparse origins.
    beta = np.linalg.solve((x.T*dom_w) @ x + np.eye(x.shape[1])*4,
                           (x.T*dom_w) @ residual)
    season *= 1 + np.clip(.72 * (cal.dom @ beta), -.16, .16) * cal.dom_regime[:, None]

    relative = ratio / np.maximum(season[:n], .05)
    # Holiday analogues remain informative across regimes after local normalization.
    event_weight = np.exp2(-age/365)
    for code in range(1, 9):
        mass = event_weight * (cal.event[:n] == code)
        prior = 2.5 if code in (5, 6) else 1.5
        change = mass @ (relative-1) / (mass.sum()+prior)
        bound = .24 if code in (5, 6) else .50
        season[cal.event == code] *= 1 + np.clip(change, -bound, bound)
    return np.maximum(season, .05)


def _arithmetic_path(cal, values, *, half_life, trend_strength=0., trend_cap=.003):
    """Smear seasonal predictions back to the weighted arithmetic volume of each series."""
    season = _shape(cal, values)
    n, age = cal.n, cal.age
    mature = cal.mature
    weight = np.exp2(-age/np.asarray(half_life).reshape(-1, 1)).T * mature[:, None]
    # Compare two complete four-week windows, within the last 70 days. Slopes
    # are fractions of level per day and flatten both with slope size and horizon.
    adjusted = values / season[:n]
    old, new = (age >= 42) & (age < 70) & mature, (age < 28) & mature
    if old.sum() < 14:
        new = (age < 10) & mature
        old = (age >= 10) & (age < 38) & mature
    slope = np.zeros(values.shape[1])
    if old.sum() >= 5:
        ratio = adjusted[new].mean(axis=0) / np.maximum(adjusted[old].mean(axis=0), 1e-9)
        slope = trend_strength * trend_cap * np.tanh((ratio-1) / ((age[old].mean()-age[new].mean())*trend_cap))
    history_trend = 1 - slope * np.minimum(age[:, None], 42)
    future_trend = 1 + slope * (25 * -np.expm1(-cal.h[:, None]/25))
    # Ratio of volume sums implements arithmetic multiplicative-residual calibration
    # independently per channel/cohort; no quantile target or log back-transform.
    level = (weight*values).sum(axis=0) / (weight*season[:n]*history_trend).sum(axis=0)
    return season[n:] * level * future_trend


def _purchase_exposure(train, future):
    """Use repricing to weight buying-power changes; calm rates favor a per-member level."""
    users = train.active_users.to_numpy(float)
    future_users = active_user_path(train, len(future))
    # Translate level estimates to the origin's deposit yield. Extend only the
    # observed smooth trend, damping the continuation after two weeks.
    y = train.mfd_7daily_yield.rolling(7, min_periods=1).mean().to_numpy()
    h = np.arange(1, len(future)+1)
    change = np.log(y[-1]/y[-29])
    slope = np.clip(change/28, -.004, .004)
    projected_y = y[-1] * np.exp(slope * 14 * -np.expm1(-h/14))
    account_size = train.yBalance.to_numpy()/users
    future_size = train.tBalance.iat[-1]/future_users
    unit = (account_size/account_size[-1])**.50 * y/y[-1]
    future_unit = (future_size/account_size[-1])**.50 * projected_y/y[-1]
    # The trailing one-month change must exceed the ordinary noise in weekly
    # quotes to extrapolate buying-power drift. No stress premium on withdrawals.
    repricing = float(np.clip((abs(change)-.02)/.04, 0., 1.))
    return unit**repricing, future_unit**repricing, repricing


def _net_prior(train, horizon):
    """Damp the trailing two-month balance trend and the gap to a three-week local mean."""
    stock = train.tBalance.to_numpy()
    slope = np.polyfit(np.arange(63), stock[-63:], 1)[0]
    h = np.arange(1, horizon+1)
    trend = slope * 20 * -np.expm1(-h/20)
    reversion = (np.mean(stock[-21:])-stock[-1]) * -np.expm1(-h/21)
    return (trend[-1] + reversion[-1]) / horizon


def _redeem_scale(train, purchase, redeem):
    """Shrink the horizon net towards independently estimated balance growth.

    Update the noisy transfer outflow. Preserve relative day-to-day shocks and
    return the reconciled flows to the forward ledger.
    """
    net = _net_prior(train, len(purchase))
    target = purchase.mean() - net
    return 1 + .80*np.clip(target/redeem.mean()-1, -.40, .40)


def _restore(cal, raw, capped, *, per_dow):
    """Ratio of matched arithmetic sums. Shrink DOW to weekday/Sat/Sun, then to portfolio days."""
    w = np.exp2(-cal.age/42) * cal.mature * (cal.event[:cal.n] == 0)
    excess = raw - capped
    pooled = (w @ excess) / np.maximum(w @ capped, 1.)
    role = cal.role
    coarse = np.minimum(2, np.maximum(0, role-4))

    def rate(mask, prior, strength):
        mass = w * mask
        denom = mass @ capped
        pseudo = strength * (w @ capped) / w.sum()
        return (mass @ excess + pseudo * prior) / np.maximum(denom+pseudo, 1.)

    coarse_rates = [rate(coarse[:cal.n] == k, pooled, 4) for k in range(3)]
    rates = []
    for day in range(7):
        prior = coarse_rates[max(0, day-4)]
        rates.append(rate(role[:cal.n] == day, prior, 5) if per_dow else prior)
    return 1 + np.asarray(rates)[role[cal.n:]]


def _simulate(train, future, paths):
    rates = _project_rate(train, len(future))
    factors = _confirmation_factors(train)
    pending = train.direct_purchase_amt.tail(3).astype("int64").tolist()
    closing = int(train.tBalance.iat[-1])
    rows = []
    for flows, rate, dow in zip(paths, rates, future.dow, strict=True):
        opening = closing
        delay = (4, 4, 2, 2, 2, 2, 3)[dow]
        outstanding = sum(pending[1-delay:])
        eligible = opening - outstanding
        share = round(eligible * rate * factors.at[dow] / 10_000)
        bal, bank, retail, wallet, card = map(int, np.rint(flows))
        purchase, redeem = bal + bank + share, retail + wallet + card
        closing = opening + purchase - redeem
        if min(closing, eligible, share, bal, bank, retail, wallet, card) <= 0:
            raise ValueError("Invalid simulated cash flow or balance")
        rows.append([bal, bank, retail, wallet, card, share, opening, closing, outstanding,
                     eligible, rate, factors.at[dow], purchase, redeem])
        pending.append(bal + bank)
    out = pd.DataFrame(rows, columns=[*COMPONENTS, "share_amt", "yBalance", "tBalance",
                                      "pending_direct_purchase", "eligible_balance", "mfd_daily_yield",
                                      "share_weekday_factor", "pred_purchase", "pred_redeem"])
    out.insert(0, "report_date", future.report_date)
    return out


def r2_b1_comp_retail_vs_transfer(train_df, future_df, cutoff_date, *, ledger=None):
    train, future = _split(train_df, future_df, cutoff_date)
    cal = Calendar(train, future)
    prefix = (ledger or RawLedger()).through(cutoff_date)
    caps = prefix.components.loc[train.date_int, list(CAP_FIELDS)].to_numpy(float)
    users = train.active_users.to_numpy()
    projected = active_user_path(train, len(future))
    raw = train[list(COMPONENTS)].to_numpy(float)
    values = raw.copy()
    values[:, [0, 1, 4]] = caps
    # Purchase and retail are exposed to the growing installed user base.
    # Wallet/card levels refer to the recent aggregate flow in those channels.
    exposure = np.array([1, 1, 1, 0, 0])
    per_unit = values / users[:, None]**exposure
    hist_unit, fut_unit, repricing = _purchase_exposure(train, future)
    per_unit[:, :2] /= hist_unit[:, None]
    flows = _arithmetic_path(cal, per_unit, half_life=[21-7*repricing, 21-10*repricing, 16, 18, 16],
                             trend_strength=np.array([.45*repricing, .70*repricing, .8, 0., .65]),
                             trend_cap=np.array([.005, .008, .008, .003, .005]))
    flows *= projected[:, None]**exposure
    flows[:, :2] *= fut_unit[:, None]
    flows[:, :2] *= _restore(cal, raw[:, :2], caps[:, :2], per_dow=True)
    flows[:, 4:] *= _restore(cal, raw[:, 4:], caps[:, 2:], per_dow=False)
    est_purchase = flows[:, :2].sum(axis=1) + train.share_amt.tail(7).mean()
    redeem = flows[:, 2:].sum(axis=1)
    required = (_redeem_scale(train, est_purchase, redeem)-1)*redeem.mean()
    flows[:, 4] *= max(.5, 1 + required/flows[:, 4].mean())
    return _simulate(train, future, flows)


def _cohort_forecast(train_df, future_df, cutoff_date, ledger, kind):
    train, future = _split(train_df, future_df, cutoff_date)
    cal = Calendar(train, future)
    prefix = (ledger or RawLedger()).through(cutoff_date)
    groups = prefix.tiers if kind == "tier" else prefix.cities
    keys = groups.index.get_level_values(kind).unique()
    if len(keys) != (4 if kind == "tier" else 7):
        raise ValueError("Missing expected cohort")
    index = pd.MultiIndex.from_product([train.date_int, keys], names=groups.index.names)
    values = groups.reindex(index, fill_value=0)[FLOW_FIELDS].to_numpy(float).reshape(len(train), len(keys), -1)
    np.testing.assert_array_equal(values.sum(axis=1), train[[*FLOW_FIELDS[:-1], "active_users"]])
    raw, capped = values[:, :, :2], values[:, :, 2:4]
    counts = values[:, :, 4]
    # Project membership shares separately from activity per member. Tier zero
    # represents new/empty accounts and its membership moves with daily arrivals.
    recent_share = counts[-14:].sum(axis=0) / counts[-14:].sum()
    future_counts = active_user_path(train, len(future))[:, None] * recent_share
    per_member = capped / np.maximum(counts[:, :, None], 1.)
    hist_unit, fut_unit, repricing = _purchase_exposure(train, future)
    per_member[:, :, 0] /= hist_unit[:, None]
    per_member = per_member.reshape(len(train), -1)
    life = np.tile([21-7*repricing, 14], len(keys))
    strength = np.tile([.55*repricing, .55], len(keys))
    forecast = _arithmetic_path(cal, per_member, half_life=life, trend_strength=strength, trend_cap=.006)
    restored = _restore(cal, raw.reshape(len(train), -1), capped.reshape(len(train), -1),
                        per_dow=kind == "city")
    flows = (forecast * restored).reshape(len(future), len(keys), 2) * future_counts[:, :, None]
    flows[:, :, 0] *= fut_unit[:, None]
    flows[:, :, 1] *= _redeem_scale(train, flows[:, :, 0].sum(axis=1), flows[:, :, 1].sum(axis=1))
    out = future[["report_date"]].copy()
    for j, side in enumerate(("purchase", "redeem")):
        parts = [f"{kind}_{key}_{side}" for key in keys]
        out[parts] = flows[:, :, j]
        out[f"pred_{side}"] = out[parts].sum(axis=1)
    return out


def r2_f1_tier_unbiased_noqend(train_df, future_df, cutoff_date, *, ledger=None):
    return _cohort_forecast(train_df, future_df, cutoff_date, ledger, "tier")


def r2_f2_city_unbiased_noqend(train_df, future_df, cutoff_date, *, ledger=None):
    return _cohort_forecast(train_df, future_df, cutoff_date, ledger, "city")


def r2_f3_user_activity_retail_mix(train_df, future_df, cutoff_date):
    train, future = _split(train_df, future_df, cutoff_date)
    cal = Calendar(train, future)
    observed = train[["total_purchase_amt", "consume_amt", "transfer_amt"]].to_numpy(float)
    per_user = observed / train.active_users.to_numpy()[:, None]
    hist_unit, fut_unit, repricing = _purchase_exposure(train, future)
    per_user[:, 0] /= hist_unit
    # The typical balance available for transfer changes as the population
    # grows. Estimate transfer per user at the cutoff's observed balance per user.
    balance_per_user = train.yBalance.to_numpy() / train.active_users.to_numpy()
    per_user[:, 2] /= balance_per_user
    paths = _arithmetic_path(cal, per_user, half_life=[21-9*repricing, 16, 16],
                             trend_strength=np.array([.60*repricing, .8, 0.]),
                             trend_cap=np.array([.006, .008, .003]))
    paths[:, 0] *= fut_unit
    out = future[["report_date"]].copy()
    out["active_users_hat"] = active_user_path(train, len(future))
    paths[:, 2] *= train.tBalance.iat[-1] / out.active_users_hat.to_numpy()
    out[["p_per_user", "consume_per_user", "transfer_per_user"]] = paths
    out["pred_purchase"] = out.active_users_hat * out.p_per_user
    out["pred_redeem"] = out.active_users_hat * (out.consume_per_user + out.transfer_per_user)
    return out


MODELS = {fn.__name__: (fn, family) for fn, family in (
    (r2_b1_comp_retail_vs_transfer, "r2_components"),
    (r2_f1_tier_unbiased_noqend, "r2_tier_bottomup"),
    (r2_f2_city_unbiased_noqend, "r2_city_bottomup"),
    (r2_f3_user_activity_retail_mix, "r2_user_activity"),
)}
