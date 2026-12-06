"""Cutoff-local seven-channel forecasts. All money and stock in the ledger is in fen."""

from functools import lru_cache
from contextlib import contextmanager
from contextvars import ContextVar
from hashlib import blake2b
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
DAY = pd.Timedelta(days=1)
TARGET = ["total_purchase_amt", "total_redeem_amt"]
PRED = ["pred_purchase", "pred_redeem"]
CHANNEL = [
    "purchase_bal_amt",
    "purchase_bank_amt",
    "share_amt",
    "consume_cat123",
    "category4",
    "tftobal_amt",
    "tftocard_amt",
]
CAP = ["purchase_cap_200k", "redeem_cap_500k"]
WITNESS = [TARGET[0], *CHANNEL[:2], "category4", "consume_amt"]
CUTS = [100_000, 1_000_000, 10_000_000]
EVENTS = (
    ("2013-09-19", "2013-09-21"),
    ("2013-10-01", "2013-10-07"),
    ("2014-01-01", "2014-01-01"),
    ("2014-01-31", "2014-02-06"),
    ("2014-04-05", "2014-04-07"),
    ("2014-05-01", "2014-05-03"),
    ("2014-05-31", "2014-06-02"),
    ("2014-09-06", "2014-09-08"),
    ("2014-10-01", "2014-10-07"),
)
MAKEUP = [
    "2013-09-22",
    "2013-09-29",
    "2013-10-12",
    "2014-01-26",
    "2014-02-08",
    "2014-05-04",
    "2014-09-28",
    "2014-10-11",
]
_FIT_CACHE = ContextVar("w27b_fit_cache", default=None)


@contextmanager
def fit_session():
    """Share only prefix-keyed inner fits within a run. Replays open fresh sessions."""
    token = _FIT_CACHE.set({}) if _FIT_CACHE.get() is None else None
    try:
        yield
    finally:
        if token is not None:
            _FIT_CACHE.reset(token)


def fingerprint(t):
    values = pd.util.hash_pandas_object(t, index=False).to_numpy()
    return blake2b(values.tobytes(), digest_size=16).digest()


@lru_cache(1)
def _calendar_table():
    d = pd.date_range("2013-07-01", "2014-10-31")
    c = pd.DataFrame(index=d)
    c["dow"], c["dom"] = d.weekday, d.day
    c["dom_frac"] = (d.day - 1) / d.days_in_month
    c["is_month_start"], c["is_month_end"] = d.day <= 3, d.days_in_month - d.day < 3
    c["is_quarter_end_month"] = d.month % 3 == 0
    c["holiday_len"], c["holiday_idx"] = 0, 0
    for start, end in EVENTS:
        ix = c.loc[start:end].index
        c.loc[ix, "holiday_len"] = len(ix)
        c.loc[ix, "holiday_idx"] = np.arange(1, len(ix) + 1)
    hol = c.holiday_len > 0
    makeup = d.isin(pd.to_datetime(MAKEUP))
    c["is_statutory_holiday"], c["is_makeup_workday"] = hol, makeup
    c["is_workday"] = work = ((d.weekday < 5) & ~hol) | makeup
    staffed = pd.Series(d.where(work), index=d)
    scheduled = d[d.day.isin([1, 5, 10, 15]) & ~work]
    c["shifted_payday"] = d.isin(staffed.ffill().loc[scheduled]) | d.isin(
        staffed.bfill().loc[scheduled]
    )
    c["first_work"] = d.isin(staffed.groupby(d.to_period("M")).min())
    c["last_work"] = d.isin(staffed.groupby(d.to_period("M")).max())
    c["pre1"], c["pre2"], c["post"] = False, False, False
    for start, end in EVENTS:
        before = c.index[work & (d < start)]
        after = c.index[work & (d > end)]
        c.loc[before[-1], "pre1"] = True
        c.loc[before[-2], "pre2"] = True
        c.loc[after[0], "post"] = True
    c["eval_slice"] = np.select(
        [hol, makeup, c.pre1, c.post, work],
        [
            "statutory_holiday",
            "makeup_workday",
            "pre_holiday_workday",
            "post_holiday_return",
            "normal_workday",
        ],
        default="normal_weekend",
    )
    c.index.name = "report_date"
    return c


def dates_of(s):
    if pd.api.types.is_numeric_dtype(s):
        return pd.to_datetime(s.astype(str), format="%Y%m%d")
    return pd.to_datetime(s)


def calendar(dates, future=False):
    c = _calendar_table().loc[pd.DatetimeIndex(dates)].reset_index()
    if future:
        c["is_quarter_end_month"] = False
    return c


def key(d):
    return int(pd.Timestamp(d).strftime("%Y%m%d"))


class Ledger:
    """Raw rows are indexed by date. No financial statistic is computed before slicing."""

    def __init__(self, rows, profiles, rates):
        self.rows, self.profiles, self.rates = rows, profiles, rates
        self.keys = rows.report_date.to_numpy()
        self.last = 0
        self.tables = {}

    @classmethod
    def read(cls, cutoff):
        end = key(cutoff)
        with ZipFile(ROOT / "Purchase Redemption Data.zip") as archive:

            def member(name):
                return archive.open("Purchase Redemption Data/" + name + ".csv")

            with member("user_balance_table") as stream:
                blocks = []
                for chunk in pd.read_csv(stream, chunksize=160_000):
                    part = chunk.loc[chunk.report_date <= end].fillna(0)
                    if len(part):
                        if part.max().max() > np.iinfo(np.int32).max:
                            raise OverflowError("Source row exceeds int32 storage")
                        blocks.append(part.astype("int32"))
                rows = pd.concat(blocks).sort_values(
                    "report_date", kind="stable", ignore_index=True
                )
            with member("user_profile_table") as stream:
                profiles = (
                    pd.read_csv(stream, usecols=["user_id", "city"]).set_index("user_id").city
                )
            with member("mfd_day_share_interest") as stream:
                rates = pd.read_csv(stream).set_index("mfd_date").loc[:end]
            with member("mfd_bank_shibor") as stream:
                shibor = pd.read_csv(stream).set_index("mfd_date").sort_index().loc[:end]
            rates = rates.sort_index().join(shibor[["Interest_1_M"]]).ffill()
        return cls(rows, profiles, rates)

    def window(self, cutoff, days):
        lo, hi = self.keys.searchsorted([key(cutoff - (days - 1) * DAY), key(cutoff + DAY)])
        return self.rows.iloc[lo:hi]

    def prefix(self, cutoff):
        n = self.keys.searchsorted(key(cutoff), side="right")
        return Ledger(self.rows.iloc[:n], self.profiles, self.rates.loc[: key(cutoff)])

    def through(self, cutoff):
        end = key(cutoff)
        n = self.keys.searchsorted(end, side="right")
        if n == 0 or self.keys[n - 1] != end:
            raise ValueError(f"Missing raw ledger at {cutoff}")
        if n > self.last:
            pieces = {}
            for lo in range(self.last, n, 150_000):
                r = self.rows.iloc[lo : min(n, lo + 150_000)]
                tier = np.searchsorted(CUTS, r.yBalance, side="right")
                close = np.searchsorted(CUTS, r.tBalance, side="right")
                city = r.user_id.map(self.profiles)
                if city.isna().any():
                    raise ValueError("Unknown historical city")
                a = r[
                    [*CHANNEL[:3], *CHANNEL[4:], *TARGET, "yBalance", "tBalance", "consume_amt"]
                ].astype("int64")
                a["consume_cat123"] = r[["category1", "category2", "category3"]].sum(axis=1)
                a[CAP[0]] = a[TARGET[0]].clip(upper=20_000_000)
                a[CAP[1]] = a[TARGET[1]].clip(upper=50_000_000)
                for col in TARGET:
                    a["core50k_" + col] = a[col].clip(upper=5_000_000)
                for col, cap in zip(WITNESS, [20_000_000] * 3 + [1_000_000] * 2):
                    a["w_" + col] = a[col].clip(upper=cap)
                a["active_users"] = 1
                grouped = {
                    "daily": a.groupby(r.report_date).sum(),
                    "tier": a[CHANNEL + TARGET + CAP + ["yBalance", "tBalance"]]
                    .groupby([r.report_date, tier])
                    .sum(),
                    "city": a[CHANNEL + ["yBalance", "tBalance"]]
                    .groupby([r.report_date, city])
                    .sum(),
                    "migration": a.tBalance.groupby([r.report_date, 4 * tier + close])
                    .sum()
                    .unstack(fill_value=0),
                }
                for name, value in grouped.items():
                    pieces.setdefault(name, []).append(value)
            for name, parts in pieces.items():
                block = pd.concat(parts).groupby(level=list(range(parts[0].index.nlevels))).sum()
                self.tables[name] = (
                    pd.concat([self.tables[name], block]) if name in self.tables else block
                )
            self.last = n
        return {k: v.loc[:end] for k, v in self.tables.items()}

    def panel(self, cutoff):
        tables = self.through(cutoff)
        d = tables["daily"].join(self.rates.loc[: key(cutoff)])
        tiers = tables["tier"][TARGET + CAP + ["yBalance"]].unstack(fill_value=0)
        tiers.columns = [f"opening_tier_{i}_{name}" for name, i in tiers.columns]
        d = d.join(tiers)
        for target, channels in zip(TARGET, (CHANNEL[:3], CHANNEL[3:])):
            np.testing.assert_array_equal(d[target], d[channels].sum(axis=1))
        return pd.concat([calendar(dates_of(d.index)), d.reset_index(drop=True)], axis=1)


def origin(train, future, cutoff, ledger):
    cutoff = pd.Timestamp(cutoff)
    dates = dates_of(train.report_date)
    t = train.loc[dates <= cutoff].copy()
    t["report_date"] = dates.loc[t.index]
    t = t.sort_values("report_date", ignore_index=True)
    f = calendar(dates_of(future.report_date), future=True)
    if (
        t.empty
        or not pd.DatetimeIndex(t.report_date).equals(pd.date_range(t.report_date.iat[0], cutoff))
        or not pd.DatetimeIndex(f.report_date).equals(pd.date_range(cutoff + DAY, periods=len(f)))
        or f.empty
    ):
        raise ValueError(
            "Expected consecutive daily observations followed by the forecast calendar"
        )
    base = ledger.panel(cutoff).set_index("report_date").loc[t.report_date].reset_index()
    # Use supplied observations when available. Reconstruct extra accounting fields from the prefix.
    for col in base.columns.difference(_calendar_table().columns).difference(["report_date"]):
        if col in t:
            base[col] = t[col].to_numpy()
    return base, f


def gate(t):
    """Round 4 ledger_at_origin witness tests, on equivalent per-day raw and capped sums."""
    if len(t) < 98:
        return 0, 0, 0.0, 0.0
    a = t[WITNESS + ["w_" + x for x in WITNESS]].tail(98).to_numpy(float)
    b = a[:-14]
    mu = b.mean(axis=0)
    se = np.maximum.reduce(
        [
            b.reshape(12, 7, -1).mean(axis=1).std(axis=0, ddof=1),
            b.std(axis=0) / np.sqrt(7),
            0.028 * abs(mu),
            np.ones_like(mu),
        ]
    )
    z7 = (a[-7:].mean(axis=0) - mu) / (se * np.sqrt(1 + 1 / 12))
    z14 = (a[-14:].mean(axis=0) - mu) / (se * np.sqrt(0.65 + 1 / 12))
    confirmed = np.minimum.reduce([z7[:5], z14[:5], z7[5:]]) >= 3
    cusum = 0.0
    for v in a[-14:, 3]:
        cusum = max(0.0, cusum + (v - mu[3]) / max(1.0, b[:, 3].std(ddof=1)) - 0.5)
    return (
        int(confirmed[:3].all()),
        int(confirmed[3:].all() and cusum >= 5),
        float(a[-7:, 0].mean()),
        float(a[-7:, 3].mean()),
    )


def dom_basis(c, purchase, spline=False):
    d = c.dom.to_numpy()
    angle = 2 * np.pi * c.dom_frac.to_numpy()
    fourier = [np.sin(angle), np.cos(angle), np.sin(2 * angle), np.cos(2 * angle)]
    if not purchase:
        basis = np.column_stack([d == 1, d <= 2, np.clip((d - 23) / 7.0, 0, 1), d >= 28, *fourier])
        if spline:
            from scipy.interpolate import CubicSpline

            edge = CubicSpline(
                [1, 4, 10, 21, 28, 31],
                [[1, 0], [0.15, 0], [0, 0], [0, 0], [0, 0.5], [0, 1]],
                bc_type="natural",
            )(d)
            basis = np.column_stack([basis, edge])
        return basis
    payday = np.isin(d, [1, 5, 10, 15])
    edges = [d == i for i in (1, 5, 10, 15)] + [
        c.is_month_start,
        c.is_month_end,
        c.shifted_payday,
        c.first_work,
        c.last_work,
        payday & ~c.is_workday,
        c.is_month_end & ~c.is_workday,
    ]
    if spline:
        from scipy.interpolate import BSpline

        # Cardinal periodic cubic splines on a normalized month, with shared wraparound knots.
        u = c.dom_frac.to_numpy() * 8
        cubic = BSpline.basis_element(np.arange(5), extrapolate=False)
        basis = np.nan_to_num(cubic((u[:, None] - np.arange(8)) % 8))
    else:
        basis = np.eye(31)[d - 1]
    return np.column_stack([basis, *fourier, *edges])


def weighted_fit(x, y, w, penalty):
    gram = x.T * w
    return np.linalg.solve(gram @ x + np.eye(x.shape[1]) * penalty, gram @ y)


def month_stress(t, values):
    """Observed June withdrawal premium versus matched weekdays in adjacent observed months."""
    june = t.report_date.between("2014-06-01", "2014-06-30").to_numpy()
    use = t.eval_slice.eq("normal_workday").to_numpy()
    ref = ~june & use & t.report_date.between("2014-05-01", "2014-07-31").to_numpy()
    premium = np.zeros_like(values)
    # March starts a new participation regime. Estimate the quarter premium from
    # completed, two-sided turnover contrasts in the earlier adoption regime.
    # Redemption / purchase removes most of the common growth in exposure.
    dates = t.report_date
    months = dates.dt.to_period("M")
    odds = np.log(t[TARGET[1]].to_numpy() / t[TARGET[0]].to_numpy())
    for work in (False, True):
        ordinary = t.eval_slice.eq("normal_workday" if work else "normal_weekend").to_numpy()
        history = pd.Series(odds[ordinary], index=months[ordinary]).groupby(level=0).median()
        prior = [
            history[q] - 0.5 * (history[q - 1] + history[q + 1])
            for q in history.index
            if q.month % 3 == 0
            and q.year == 2013
            and q - 1 in history
            and q + 1 in history
            and dates.iat[-1] >= (q + 1).end_time.normalize()
        ]
        if prior:
            early = dates.between("2014-03-01", "2014-03-31").to_numpy() & (
                t.is_workday.to_numpy() == work
            )
            premium[early] = np.clip(np.mean(prior), 0, 0.45) * len(prior) / (len(prior) + 0.7)
    if not ref.any():
        return premium
    dow = t.dow.to_numpy()
    rivals = np.stack(
        [
            np.median(values[ref & (dow == k)], axis=0)
            if (ref & (dow == k)).any()
            else np.median(values[ref], axis=0)
            for k in range(7)
        ]
    )
    for half in [t.dom.le(15).to_numpy(), t.dom.gt(15).to_numpy()]:
        mask = june & use & half
        if mask.any():
            excess = np.median(values[mask] - rivals[dow[mask]], axis=0)
            premium[june & t.is_workday.to_numpy() & half] = (
                np.clip(excess, 0.0, 0.8) * mask.sum() / (mask.sum() + 7)
            )
    return premium


class Season:
    """Fit weekly and monthly effects on different time scales, then estimate exclusive event contrasts."""

    def __init__(self, t, f):
        self.t = t
        self.c = pd.concat(
            [t[_calendar_table().columns], f[_calendar_table().columns]], ignore_index=True
        )
        self.n = len(t)
        self.age = np.arange(len(t) - 1, -1, -1)
        self.mature = t.report_date.ge("2014-03-01").to_numpy()
        self.normal = t.eval_slice.isin(["normal_weekend", "normal_workday"]).to_numpy()
        self.recent = self.normal & (self.mature if self.mature.any() else self.age < 56)
        c = self.c
        self.dow = c.dow.to_numpy()
        # The next staffed day after a closure behaves like Monday. A makeup Sunday
        # before a closure uses an ordinary midweek role. Each date has one event.
        self.role = np.select(
            [c.is_makeup_workday & c.post, c.is_makeup_workday, c.post], [0, 3, 0], default=self.dow
        )
        self.event = np.select(
            [
                c.is_statutory_holiday & c.holiday_len.ge(7),
                c.is_statutory_holiday,
                c.is_makeup_workday,
                c.pre1,
                c.pre2,
                c.post,
            ],
            [1, 2, 3, 4, 5, 6],
            default=0,
        )

    def fit(self, logs, purchase, spline=False):
        n, c, dow = self.n, self.c, self.dow
        established = self.t.report_date.ge("2014-04-01").to_numpy()
        weights = (
            np.where(established, 1.0, np.where(self.mature, 0.48, 0.14))
            if established.any()
            else np.where(self.mature == self.mature[-1], 1.0, 0.24)
        )
        wf = weights * np.exp2(-self.age / 55) * self.normal
        ws = weights * np.exp2(-self.age / 210) * self.normal
        if not purchase:
            ws *= np.where(self.t.is_quarter_end_month, 0.08, 1.0)

        # Origin-local centered median removes adoption drift without consulting a horizon label.
        def local(v):
            return (
                pd.DataFrame(v)
                .where(pd.Series(self.normal), axis=0)
                .rolling(29, center=True, min_periods=3)
                .median()
                .interpolate(limit_direction="both")
                .to_numpy()
            )

        rel = logs - local(logs)
        weekly = np.stack([np.median(rel[self.normal & (dow[:n] == i)], axis=0) for i in range(7)])
        rel = logs - local(logs - weekly[dow[:n]])
        x = dom_basis(c, purchase, spline)
        # Consumption and bank transfers respond differently on staffed days.
        # Use the same smooth month basis for the weekend deviation.
        if not purchase:
            x = np.column_stack([x, 0.65 * x * (dow >= 5)[:, None]])
        x -= np.average(x[:n], axis=0, weights=ws)
        monthly = np.zeros((len(c), logs.shape[1]))
        for _ in range(2):
            for i in range(7):
                mask = dow[:n] == i
                sample = np.clip(rel[mask] - monthly[:n][mask], weekly[i] - 0.4, weekly[i] + 0.4)
                weekly[i] = np.average(sample, axis=0, weights=wf[mask])
            residual = np.clip(rel - weekly[dow[:n]], -0.40, 0.40)
            monthly = x @ weighted_fit(x[:n], residual, ws, 3.5 if purchase else 12.0)
        shape = weekly[self.role] + monthly
        # Pool short and long closures separately, with weekend as the prior. Retain
        # part of the within-closure return toward workday turnover on the final day.
        for k in (1, 2, 3, 4, 5, 6):
            at = self.event == k
            hist = at[:n]
            if not at.any():
                continue
            prior = (weekly[5] + weekly[6]) / 2 if k in (1, 2) else np.zeros(logs.shape[1])
            if k in (1, 2):
                base = 0.30 * monthly
                base += 0.25 * (weekly[dow] - np.mean(weekly, axis=0))
            elif k == 3:
                # Return shifts clear the accumulated queue. A preceding Sunday
                # clears like Friday, with no fitted pre-Spring-Festival premium.
                base = np.where(
                    c.post.to_numpy()[:, None], 0.7 * weekly[0] + 0.3 * weekly[2], weekly[4]
                )
            else:
                base = shape.copy()
            if k == 4:
                prior = prior - (0.12 if purchase else 0.03)
            if hist.any():
                v = np.clip(rel[hist] - base[:n][hist], prior - 0.55, prior + 0.55)
                mass = np.exp2(-self.age[hist] / 210)
                effect = (mass @ v + 4 * prior) / (mass.sum() + 4)
            else:
                effect = prior
            shape[at] = base[at] + effect
            if k in (1, 2):
                last = at & c.holiday_idx.eq(c.holiday_len).to_numpy()
                shape[last] += 0.13 * (weekly[0] - prior)
                # Compare positions within the same closure, which removes its level.
                blocks = c.holiday_idx.eq(1).cumsum().to_numpy()[:n]
                mid = (c.holiday_idx.gt(1) & c.holiday_idx.lt(c.holiday_len)).to_numpy()
                for mask in (mid, last):
                    deviations = []
                    for block in np.unique(blocks[hist]):
                        block_mask = hist & (blocks == block)
                        included = block_mask & mask[:n]
                        if included.any() and (block_mask & ~mask[:n]).any():
                            deviations.append(
                                np.median(rel[included], axis=0)
                                - np.median(rel[block_mask], axis=0)
                            )
                    if deviations:
                        phase = np.clip(np.median(deviations, axis=0), -0.25, 0.25)
                        shape[at & mask] += phase * len(deviations) / (len(deviations) + 2)
        # Estimate one damped step in weekly drift from deseasonalized mature observations.
        # Shrink toward the group curve when only a few repetitions of a weekday exist.
        adjusted = rel - monthly[:n]
        for day in range(7):
            recent = self.normal & (dow[:n] == day) & (self.age < 42) & established
            if recent.sum() >= 3:
                drift = np.median(adjusted[recent], axis=0) - weekly[day]
                at = (self.role[n:] == day) & (self.event[n:] == 0)
                shape[n:][at] += 0.30 * np.clip(drift, -0.16, 0.16)
        return shape

    def level(self, adjusted):
        out = 0.0
        for window, mass in [(21, 0.25), (35, 0.30), (63, 0.25), (len(adjusted), 0.20)]:
            mask = self.recent & (self.age < window)
            out += mass * np.median(adjusted[mask if mask.any() else self.recent], axis=0)
        return out


def weekday_level(season, v, shape):
    """Condition the slow level on the corresponding weekly settlement cycle."""
    n = season.n
    normal = season.normal
    age = season.age
    residual = v[:, 0] - shape[:n, 0]
    ratios = np.zeros(7)
    # One vote per weekday per historical week, with a pooled five-week prior.
    pool = np.median(residual[season.recent & (age < 63)])
    for day in range(7):
        at = normal & (season.dow[:n] == day) & season.recent
        w = np.exp2(-age[at] / 55.0)
        if not w.size:
            continue
        dev = np.clip(residual[at] - pool, -0.32, 0.32)
        grid = np.arange(-0.16, 0.161, 0.005)
        err = abs(np.expm1(grid[:, None] - dev))
        reward = np.maximum(1 - err / 0.30, 0) ** 2
        prior = np.maximum(1 - abs(np.expm1(grid)) / 0.30, 0) ** 2
        # A broad prior on the modal ticket avoids targeting one unusually large whale.
        smooth_prior = np.convolve(prior, np.ones(9) / 9, mode="same")
        ratios[day] = grid[np.argmax(reward @ w + 4 * smooth_prior)]
    correction = ratios[season.role[n:]]
    correction -= np.mean(ratios)
    return correction


def utility_level(values, center, season):
    """Regularize the mode of the historical reward curve toward its conditional median."""
    keep = season.recent
    sample = values[keep, 0]
    weights = np.exp2(-season.age[keep] / 42)
    grid = np.linspace(-0.12, 0.12, 49)
    e = abs(np.expm1(center[0] + grid[:, None] - sample))
    u = np.maximum(1 - e / 0.3, 0)
    reward = (
        0.45 * u**1.5
        + 0.30 * u * u
        + 0.25 * np.maximum(np.exp(-6 * e) - np.exp(-1.8), 0) / (-np.expm1(-1.8))
    )
    return grid[np.argmax(np.average(reward, weights=weights, axis=1) - 2.0 * grid**2)]


def cycle_reference(season, side, logs, shape, spline):
    """Week fixed effects isolate weekday drift from rapid changes in portfolio size."""
    n, t, c = season.n, season.t, season.c
    ordinary = season.normal
    week = pd.DatetimeIndex(t.report_date).to_period("W-SUN")
    # An origin may end partway through a week. The fit uses only its settled days.
    X = np.eye(7)[season.dow]
    D = dom_basis(c, side == 0, spline)
    if side == 0:
        D = np.column_stack([D, 0.5 * D * (season.dow >= 5)[:, None]])
    prior = np.zeros(len(c))
    decay = np.where(t.report_date.ge("2014-04-01"), 1.0, np.where(season.mature, 0.45, 0.15))

    def within(value):
        table = pd.DataFrame(value)
        subset = table.where(pd.Series(ordinary), axis=0)
        return value - subset.groupby(week).transform("mean").fillna(0.0).to_numpy()

    y = within(logs[:, None])[:, 0]
    x_week, x_month = within(X[:n]), within(D[:n])
    w = decay * ordinary
    for _ in range(3):
        beta = weighted_fit(
            x_week, np.clip(y - prior[:n], -0.8, 0.8), w * np.exp2(-season.age / 55), 1.0
        )
        week_effect = x_week @ beta
        monthly_w = (
            w
            * np.exp2(-season.age / 210)
            * (1 if side == 0 else np.where(t.is_quarter_end_month, 0.08, 1.0))
        )
        theta = weighted_fit(
            x_month, np.clip(y - week_effect, -0.35, 0.35), monthly_w, 6.0 if side == 0 else 16.0
        )
        prior = x_month @ theta
    normal_shape = X @ beta + D @ theta
    normal_shape += np.median(shape[:n, 0][ordinary] - normal_shape[:n][ordinary])
    shape = np.where(season.event != 0, shape[:, 0], normal_shape)
    z = logs - shape[:n]
    pos = season.recent
    near = pos & (season.age < 14)
    previous = pos & (season.age >= 14) & (season.age < 42)
    trend = 0.0
    if near.sum() >= 5 and previous.sum() >= 7:
        trend = np.clip(np.median(z[near]) - np.median(z[previous]), -0.25, 0.25)
    levels = [np.quantile(z[(season.age < h) & pos], 0.46) for h in (21, 35, 63, n)]
    mean = np.dot(levels, [0.32, 0.28, 0.23, 0.17])
    h = np.arange(1, len(c) - n + 1)
    # Use short-lived innovations at small leads. Funding innovations persist
    # across a pay cycle; portfolio withdrawals revert toward the slow level.
    fast = np.median(z[near]) if near.any() else mean
    recent = np.clip(fast - mean, -0.22, 0.22)
    response = 0.38 * np.exp(-h / 15) * recent + (0.32 if side == 0 else 0.10) * trend
    return np.exp(mean + shape[n:] + response)


def stock_reference(t, f, season, rate, stress, spline):
    """Price the four opening-balance books at current assets and funding rates."""
    n = len(t)

    def tier_daily(field):
        return t[[f"opening_tier_{i}_{field}" for i in range(4)]].to_numpy(float)

    stocks = np.maximum(tier_daily("yBalance"), 1)
    exposure = np.log(stocks / np.maximum(stocks[-1], 1)) * [0.0, 0.30, 0.50, 0.60]
    q = season.recent
    forecasts = []
    for side in range(2):
        amounts = tier_daily(TARGET[side])
        log_raw = np.log(np.maximum(amounts, 1.0))
        capped = np.log(np.maximum(tier_daily(CAP[side]), 1.0))
        offset = exposure + rate[:, None] * (
            np.array([0.0, 0.0, 0.78, 1.35]) if side == 0 else 0.08
        )
        if side:
            offset = offset + stress * np.array([0.1, 0.3, 0.6, 1.22])
        logs = capped - offset
        shapes = season.fit(logs, side == 0, spline)
        clean = logs - shapes[:n]
        center = season.level(clean)
        rest = np.median((log_raw - capped)[q & (season.age < 70)], axis=0)
        path = np.exp(shapes[n:] + center + rest)
        # Sum of cohort medians can understate the portfolio median. Estimate the
        # discrepancy over observed days with the same local week and stock offsets.
        local = (
            pd.DataFrame(clean)
            .where(pd.Series(q), axis=0)
            .rolling(35, center=True, min_periods=5)
            .median()
        )
        fitted = np.exp(local.to_numpy() + shapes[:n] + offset + rest).sum(axis=1)
        valid = q & np.isfinite(fitted) & (season.age < 63)
        scale = np.clip(np.median(amounts[valid].sum(axis=1) / fitted[valid]), 0.88, 1.16)
        forecasts.append(path.sum(axis=1) * scale)
    return np.column_stack(forecasts)


def mix_shape(t, season, side, spline):
    """Reprice calendar shape at the current mix of retail and bank-settled cash."""
    cols = CHANNEL[:3] if side == 0 else CHANNEL[3:]
    hist = t[cols].to_numpy(float)
    logs = np.log(np.maximum(hist, 1.0))
    if side:
        logs[:, -1:] -= month_stress(t, logs[:, -1:])
    shape = season.fit(logs, side == 0, spline)
    adjusted = np.exp(logs - shape[: len(t)])
    use = season.recent & (season.age < 35)
    level = np.mean(np.minimum(adjusted[use], np.quantile(adjusted[use], 0.90, axis=0)), axis=0)
    part = np.exp(shape[len(t) :]) * level
    if side == 0:
        # Daily credited interest continues through closures. Bank-funded
        # subscriptions bear the additional final-workday confirmation discount.
        part[:, 2] = np.median(hist[-14:, 2])
        part[season.event[len(t) :] == 4, 1] *= 0.94
    return part.sum(axis=1)


def uncalibrated_core(t, f, spline=False):
    season = Season(t, f)
    raw = np.log(t[TARGET].to_numpy(float))
    # Pool two per-account caps. The lower cap identifies ordinary transfer
    # seasonality even when no ticket reaches the upper threshold on most days.
    broad = np.log(t[CAP].to_numpy(float))
    narrow = np.log(t[["core50k_" + k for k in TARGET]].to_numpy(float).clip(1.0))
    confidence = 0.60 * np.clip((season.recent.sum() - 42) / 84, 0, 1)
    core = (1 - confidence) * broad + confidence * narrow
    capped = core.copy()
    stress = month_stress(t, capped[:, 1:])
    capped[:, 1:] -= stress
    rate = np.log(t.mfd_7daily_yield.to_numpy() / t.mfd_7daily_yield.iat[-1])
    macro = rate[:, None] * [0.78, 0.06]
    stock = t.yBalance.to_numpy(float).clip(1)
    macro[:, 1] += 0.24 * np.log(stock / stock[-1])
    paths, shapes = [], []
    for side in (0, 1):
        v = capped[:, [side]] - macro[:, [side]]
        shape = season.fit(v, side == 0, spline)
        residual = v - shape[: len(t)]
        center = season.level(residual)
        excess = raw[:, side] - core[:, side]
        use = season.recent & (season.age < 91)
        typ = 0.75 * np.median(excess[use]) + 0.25 * np.mean(
            np.minimum(excess[use], np.quantile(excess[use], 0.9))
        )
        extra = np.array(
            [
                np.median(excess[use & (t.dow.to_numpy() == d)])
                if (use & (t.dow.to_numpy() == d)).any()
                else typ
                for d in range(7)
            ]
        )
        restore = 0.65 * extra[season.role[len(t) :]] + 0.35 * typ
        adj = utility_level(residual, center, season)
        daily = weekday_level(season, v, shape)
        primary = np.exp(shape[len(t) :, 0] + center[0] + 0.45 * adj + daily)
        cycle = cycle_reference(season, side, v[:, 0], shape, spline)
        cycle_weight = np.where(
            (season.role[len(t) :] >= 5) | (season.event[len(t) :] != 0), 0.12, 0.65
        )
        blend = primary * (cycle / primary) ** cycle_weight
        paths.append(np.exp(restore) * blend)
        shapes.append((season, shape, residual, restore))
    paths = np.column_stack(paths)
    # Damped repricing and net cash flows identify level separately from calendar shape.
    # Estimate before-break net flows so a retail withdrawal cannot lift ungated funding.
    r_gate = gate(t)[1]
    observed_stock = t.tBalance.to_numpy(float)
    if r_gate:
        observed_stock = observed_stock[:-14]
    # Quarter normalization applies to the seasonal turnover fit. Cash available
    # for the next deposit is the actual closing balance of the historical book.
    slope = np.polyfit(np.arange(63), observed_stock[-63:], 1)[0]
    h = len(f)
    long_net = (
        slope * 20 * -np.expm1(-h / 20)
        + (observed_stock[-21:].mean() - observed_stock[-1]) * -np.expm1(-h / 21)
    ) / h
    recent_net = (observed_stock[-1] - observed_stock[-29]) / 28
    book_net = 0.55 * long_net + 0.45 * recent_net
    normal_flow = t[TARGET[0]].to_numpy() - t[TARGET[1]].to_numpy() * np.exp(-stress[:, 0])
    if r_gate:
        normal_flow = normal_flow[:-14]
    normal_net = 0.55 * (
        0.55 * normal_flow[-14:].mean()
        + 0.30 * normal_flow[-28:].mean()
        + 0.15 * normal_flow[-42:].mean()
    )
    net = 0.5 * (book_net + normal_net)
    rate_trend = np.log(
        t.mfd_7daily_yield.tail(7).median() / t.mfd_7daily_yield.iloc[-35:-28].median()
    )
    paths[:, 0] *= np.exp(0.23 * np.clip(rate_trend, -0.20, 0.12))
    gap = paths[:, 0].mean() - paths[:, 1].mean() - net
    paths[:, 0] *= np.clip(1 - 0.42 * gap / paths[:, 0].mean(), 0.89, 1.10)
    paths[:, 1] *= np.clip(1 + 0.30 * gap / paths[:, 1].mean(), 0.92, 1.10)
    stock_path = stock_reference(t, f, season, rate, stress, spline)
    normal = season.event[len(t) :] == 0
    # Use stocks to estimate ordinary-day shape, keeping the portfolio cash budget.
    shape_ratio = stock_path / paths
    shape_ratio /= np.median(shape_ratio[normal] if normal.any() else shape_ratio, axis=0)
    paths[normal] *= np.clip(shape_ratio[normal], 0.82, 1.22) ** 0.35
    for side in range(2):
        mix = mix_shape(t, season, side, spline)
        # Preserve the independently estimated level. The channel model supplies
        # relative weekday/weekend and closure prices only.
        ratio = mix / paths[:, side]
        ratio /= np.median(ratio[normal] if normal.any() else ratio)
        # Component mix is most informative on thin settlement days.
        thin = (season.role[len(t) :] >= 5) | ~normal
        weight = np.where(thin, 0.50 if side == 0 else 0.72, 0.12)
        paths[:, side] *= np.clip(ratio, 0.75, 1.30) ** weight
    return paths, shapes


def paired_core(t, f, spline=False):
    paths, states = uncalibrated_core(t, f, spline)
    factor = settled_adjustment(t)
    paths *= factor
    # When yields stabilize, full settled weeks are informative about the ordinary
    # funding level. Match their calendar mix; do not promote a terminal funding spike.
    rate = t.mfd_7daily_yield.to_numpy()
    stable = np.exp(-abs(np.log(np.median(rate[-7:]) / np.median(rate[-35:-28]))) / 0.035)
    ordinary = t.eval_slice.isin(["normal_workday", "normal_weekend"]).to_numpy()
    for side, (season, shape, _, _) in enumerate(states):
        recent = ordinary & (season.age < 28)
        if not recent.any():
            continue
        flow = t[TARGET[side]].to_numpy(float).copy()
        if side:
            flow *= np.exp(-month_stress(t, np.log(t[[CAP[1]]].to_numpy()))[:, 0])
        z = flow[recent] / np.exp(shape[: len(t), 0][recent])
        # Winsorization estimates the catalogue of repeatable tickets across full
        # weeks, instead of allowing one extraordinary account to define a month.
        z = z.clip(*np.quantile(z, [0.10, 0.90]))
        typical = np.mean(z) * np.exp(shape[len(t) :, 0])
        if side == 0:
            blend = 0.52 * stable
            paths[:, side] *= np.clip(typical / paths[:, side], 0.86, 1.14) ** blend
        else:
            h = np.arange(1, len(f) + 1)
            near = ordinary & (season.age < 10)
            if near.any():
                last = np.median(flow[near] / np.exp(shape[: len(t), 0][near]))
                impulse = np.clip(last / np.median(z) - 1, -0.18, 0.18)
                paths[:, side] *= 1 + 0.55 * np.exp(-h / 12) * impulse
    # Estimate the response to an origin-time funding dislocation from historical
    # innovations. Project its decay, with no quote supplied by the forecast frame.
    quote = t.Interest_1_M.ffill()
    spread = quote.rolling(5, min_periods=1).mean() - quote.rolling(42, min_periods=1).median()
    decline = (t.mfd_7daily_yield.shift(30) - t.mfd_7daily_yield).fillna(0)
    x = np.nan_to_num(np.column_stack([spread, decline]))
    sea = states[0][0]
    w = np.exp2(-sea.age / 100) * sea.normal * np.where(sea.mature, 1.0, 0.28)
    anchor_x = np.average(x, axis=0, weights=w)
    x -= anchor_x
    innovation = []
    for _, _, res, _ in states:
        y = pd.Series(res[:, 0])
        local = (
            y.where(sea.normal)
            .rolling(35, center=True, min_periods=4)
            .median()
            .interpolate(limit_direction="both")
        )
        innovation.append(np.clip((y - local).to_numpy(), -0.45, 0.45))
    beta = weighted_fit(x, np.column_stack(innovation), w, 12.0)
    shift = np.clip(x[-1] @ beta, -0.09, 0.09)
    paths *= np.exp(np.exp2(-np.arange(1, len(f) + 1) / 18)[:, None] * shift)
    paths = project_weekday_shares(t, f, paths)
    return paths, states


def project_weekday_shares(t, f, paths):
    """Update named settlement-day ratios only when multiple monthly observations agree."""
    month = t.report_date.dt.to_period("M")
    regime = t.report_date.ge("2014-04-01")
    use = t.eval_slice.isin(["normal_weekend", "normal_workday"]) & regime
    levels = t[TARGET].to_numpy(float)
    records = []
    for period in month[use].unique():
        ix = (month == period) & use
        if ix.sum() < 18:
            continue
        mean = np.mean(levels[ix & t.is_workday], axis=0)
        values = []
        for d in range(7):
            at = ix & t.dow.eq(d)
            values.append(levels[at].mean(axis=0) / mean if at.sum() >= 2 else [np.nan, np.nan])
        records.append(values)
    ordinary = f.eval_slice.isin(["normal_weekend", "normal_workday"]).to_numpy()
    work = ordinary & f.is_workday.to_numpy()
    if len(records) < 2 or not work.any():
        return paths
    profiles = np.log(np.array(records))
    ref = paths[work].mean(axis=0)
    for side, days in [(0, (0, 4, 5, 6)), (1, (5, 6))]:
        for day in days:
            at = ordinary & f.dow.eq(day).to_numpy()
            values = profiles[:, day, side]
            values = values[np.isfinite(values)]
            if not at.any() or len(values) < 2:
                continue
            slope = np.median(np.diff(values))
            if slope <= 0 or values[-1] <= values[0]:
                continue
            target = 0.65 * values[-1] + 0.35 * values[-2] + 0.4 * min(slope, 0.12)
            gap = target - np.log(paths[at, side].mean() / ref[side])
            confidence = (len(values) - 1) / (len(values) + 1)
            paths[at, side] *= np.exp(confidence * np.clip(gap, 0, 0.18))
    return paths


def settled_adjustment(t):
    """Learn bias from actual settled forecasts. Quarter stress belongs to observed labels only."""
    origins = pd.date_range("2014-03-15", t.report_date.iat[-1] - 14 * DAY, freq="14D")[-8:]
    if not len(origins):
        return np.ones(2)
    losses, weights = [], []
    factors = np.linspace(0.92, 1.08, 17)
    for origin_date in origins:
        known = t[t.report_date.between(origin_date + DAY, origin_date + 14 * DAY)]
        if len(known) != 14:
            continue
        hist = t[t.report_date <= origin_date]
        cache = _FIT_CACHE.get()
        cache_key = ("calibration", fingerprint(hist))
        if cache is None or cache_key not in cache:
            base, _ = uncalibrated_core(hist, calendar(known.report_date, future=True))
            if cache is not None:
                cache[cache_key] = base
        else:
            base = cache[cache_key]
        use = known.eval_slice.isin(["normal_workday", "normal_weekend"]).to_numpy()
        if use.sum() < 5:
            continue
        actual = known[TARGET].to_numpy(dtype=float, copy=True)
        end = t[t.report_date <= known.report_date.iat[-1]]
        observed = np.log(end[[CAP[1]]].to_numpy())
        actual[:, 1] *= np.exp(-month_stress(end, observed)[-len(known) :, 0])
        errors = abs(factors[:, None, None] * base[None, use, :] / actual[None, use, :] - 1)
        unit = np.maximum(1 - errors / 0.30, 0)
        curves = (
            0.45 * unit**1.5
            + 0.30 * unit**2
            + 0.25 * np.maximum(np.exp(-6 * errors) - np.exp(-1.8), 0) / (-np.expm1(-1.8))
        )
        losses.append(curves.mean(axis=1))
        weights.append(2 ** (-(t.report_date.iat[-1] - known.report_date.iat[-1]).days / 65))
    if not losses:
        return np.ones(2)
    reward = np.average(losses, axis=0, weights=weights)
    gain = reward - reward[[len(factors) // 2]]
    # Posterior averaging avoids sharp changes between adjacent, nearly tied scales.
    prior = -0.5 * (np.log(factors) / 0.045) ** 2
    posterior = np.exp(gain * min(90.0, sum(weights) * 28) + prior[:, None])
    scale = np.array([np.average(factors, weights=posterior[:, side]) for side in range(2)])
    return scale


def channel_paths(t, f, group, reference):
    """Empirical Bayes pooling across the seven channels, then across geographic/stock cells."""
    season = Season(t, f)
    n = len(t)
    keys = sorted(group.index.get_level_values(1).unique())
    days = t.report_date.dt.strftime("%Y%m%d").astype(int)
    hist = np.stack(
        [group.xs(k, level=1).reindex(days, fill_value=0)[CHANNEL].to_numpy(float) for k in keys],
        axis=1,
    )
    balances = np.maximum(group.yBalance.unstack(fill_value=0).reindex(days).to_numpy(float), 1.0)
    powers = np.array([0.0, 0.30, 0.50, 0.60]) if len(keys) == 4 else np.full(len(keys), 0.45)
    exposure = np.log(balances / balances[-1]) * powers
    paths = np.empty((len(f), len(keys), 7))
    for side, inds in enumerate(([0, 1, 2], [3, 4, 5, 6])):
        pooled = hist[:, :, inds].sum(axis=1)
        v = np.log(np.maximum(pooled, 1.0))
        if side:
            v[:, -1:] -= month_stress(t, v[:, -1:])
        shape = season.fit(v, not side)
        # Pool event ratios in log space around the target's flow-weighted calendar.
        prior_shape = np.log(np.maximum(reference[:, side], 1.0))
        for j, ch in enumerate(inds):
            cells = hist[:, :, ch]
            # Center log-ticket modeling on a small additive prior to handle early empty cells.
            frac = (cells[-42:].sum(axis=0) + 1) / (cells[-42:].sum() + len(keys))
            floor = np.maximum(0.025 * pooled[-42:, j].mean() * frac, 1.0)
            cell_logs = np.log(cells + floor) - exposure
            if ch == 1:
                elasticity = np.array([0.12, 0.30, 0.78, 1.35]) if len(keys) == 4 else 0.75
                cell_logs -= (
                    np.log(t.mfd_7daily_yield.to_numpy() / t.mfd_7daily_yield.iat[-1])[:, None]
                    * elasticity
                )
            cell_shape = season.fit(cell_logs, not side)
            cell_shape = 0.35 * cell_shape + 0.65 * shape[:, [j]]
            adj = cell_logs - cell_shape[:n]
            if side and ch == 6:
                adj -= month_stress(t, cell_logs)
            levels = season.level(adj)
            output = np.maximum(np.exp(levels + cell_shape[n:]) - floor, 1.0)
            # Rare event shapes borrow across channels after centering on ordinary workdays.
            at = season.event[n:] != 0
            work = (season.event[n:] == 0) & f.is_workday.to_numpy()
            if work.any() and at.any():
                contrast = (
                    prior_shape[at]
                    - prior_shape[work].mean()
                    - (shape[n:, j][at] - shape[n:, j][work].mean())
                )
                output[at] *= np.exp(0.55 * contrast.clip(-0.5, 0.5))[:, None]
            if ch == 2:
                # Interest accrues across closures. Retain the cutoff book's
                # credit floor while allowing regular weekday confirmation lags.
                last = cells[-14:].mean(axis=0)
                output[at] = 0.15 * output[at] + 0.85 * last
            elif ch == 1:
                output[season.event[n:] == 4] *= 0.94
            paths[:, :, ch] = output
    return paths


def migrate(paths, table):
    matrix = (
        table.reindex(columns=range(16), fill_value=0)
        .fillna(0)
        .tail(42)
        .sum()
        .to_numpy()
        .reshape(4, 4)
    )
    matrix = (matrix + np.eye(4)) / (matrix.sum(axis=1, keepdims=True) + 1)
    stock = (
        table.reindex(columns=range(16), fill_value=0)
        .fillna(0)
        .iloc[-1]
        .to_numpy()
        .reshape(4, 4)
        .sum(axis=0)
    )
    ref = np.maximum(stock, 1.0)
    for row in paths:
        row *= (np.maximum(stock, 1.0) / ref)[:, None] ** np.array([0, 0.30, 0.50, 0.60])[:, None]
        p, r = row[:, :3].sum(axis=1), row[:, 3:].sum(axis=1)
        row[:, 3:] *= np.minimum(1.0, (stock + p) / np.maximum(r, 1.0))[:, None]
        closing = stock + p - row[:, 3:].sum(axis=1)
        stock = closing @ matrix
        np.testing.assert_allclose(stock.sum(), closing.sum(), rtol=1e-12)


def break_delta(t, f, calm, booked_cat4=None):
    p_gate, r_gate, recent_p, recent_cat = gate(t)
    if booked_cat4 is None:
        share = t.category4.tail(35).sum() / t[TARGET[1]].tail(35).sum()
        booked_cat4 = calm[:, 1] * share
    # The recent level is a replacement target; only its unbooked part is incremental.
    target = recent_cat * np.where(f.is_workday, 1.0, 0.87)
    redemption = r_gate * np.minimum(
        0.22 * calm[:, 1], np.maximum(0.0, target - booked_cat4) * 0.80
    )
    purchase = p_gate * np.clip(recent_p - calm[:, 0].mean(), 0, 0.12 * calm[:, 0]) * 0.6
    return np.column_stack([purchase, redemption])


def alloc(total, weights):
    shares = total * (weights / weights.sum())
    floor = shares.astype("int64")
    rest = int(total - floor.sum())
    if rest:
        floor[np.argsort(floor - shares, kind="stable")[:rest]] += 1
    return floor


def interest(closes, dow, rate):
    lag = (4, 4, 2, 2, 2, 2, 3)[dow]
    eligible = closes[-lag]
    for prev, cur in zip(closes[-lag:-1], closes[1 - lag :]):
        eligible = np.where(cur < prev, cur, eligible)
    return eligible * int(round(rate * 10_000)) // 100_000_000


def compound(t, f, cells, ledger, purchase_budget):
    rows = ledger.window(t.report_date.iat[-1], 35)
    users, pos = np.unique(rows.user_id.to_numpy(), return_inverse=True)
    city = ledger.profiles.reindex(users).to_numpy()
    groups = sorted(np.unique(city))
    closes = []
    for date in t.report_date.tail(5):
        mask = rows.report_date.eq(key(date)).to_numpy()
        balances = np.zeros(len(users), dtype="int64")
        balances[pos[mask]] = rows.tBalance.to_numpy()[mask]
        closes.append(balances)
    check = interest(closes[:-1], t.dow.iat[-1], t.mfd_daily_yield.iat[-1])
    np.testing.assert_array_equal(
        check,
        np.bincount(
            pos[mask], weights=rows.share_amt.to_numpy()[mask], minlength=len(users)
        ).astype("int64"),
    )
    mismatch = abs(int(check.sum()) - int(t.share_amt.iat[-1]))
    assert mismatch == 0
    pweight = np.bincount(pos, weights=rows.direct_purchase_amt) + 1.0
    rweight = np.bincount(pos, weights=rows.total_redeem_amt) + 1.0
    closes = closes[-4:]
    channels = np.rint(cells).astype("int64")
    stocks = []
    for h, dow in enumerate(f.dow):
        rate = t.mfd_daily_yield.tail(7).median()
        credit = interest(closes, dow, rate)
        available = closes[-1] + credit
        row = channels[h]
        row[:, 2] = [credit[city == k].sum() for k in groups]
        row[:, 1] = alloc(int(purchase_budget[h] - row[:, [0, 2]].sum()), np.maximum(row[:, 1], 1))
        for i, k in enumerate(groups):
            at = city == k
            cash = available[at] + alloc(row[i, :2].sum(), pweight[at])
            amount = row[i, 3:].sum()
            if cash.sum() < amount:
                raise ValueError("City withdrawals exceed available assets")
            paid = np.minimum(cash, alloc(amount, rweight[at]))
            remaining = int(amount - paid.sum())
            if remaining:
                paid += alloc(remaining, cash - paid)
            available[at] = cash - paid
            assert available[at].sum() == closes[-1][at].sum() + row[i, :3].sum() - row[i, 3:].sum()
        assert row.min() >= 0 and available.min() >= 0
        assert available.sum() == closes[-1].sum() + row[:, :3].sum() - row[:, 3:].sum()
        closes = [*closes[1:], available]
        stocks.append(int(available.sum()))
    return channels, {"faq_cutoff_diff_fen": mismatch, "closing_stock_fen": stocks}


def frame(f, amounts, **audit):
    out = pd.DataFrame(np.rint(amounts).astype("int64"), columns=PRED)
    if (out <= 0).any().any():
        raise ValueError("Nonpositive forecast")
    out.insert(0, "report_date", f.report_date.to_numpy())
    out.attrs.update(audit)
    return out


def micro(kind, train_df, future_df, cutoff_date, ledger=None, break_enabled=True):
    with threadpool_limits(1), fit_session():
        ledger = ledger or Ledger.read(pd.Timestamp(cutoff_date))
        t, f = origin(train_df, future_df, cutoff_date, ledger)
        tables = ledger.through(pd.Timestamp(cutoff_date))
        core, _ = paired_core(t, f)
        cells = channel_paths(t, f, tables[kind], core)
        if kind == "tier":
            migrate(cells, tables["migration"])
        calibration = level_calibration(t, ledger) if kind == "city" else np.ones(2)
        for s, sl in enumerate([slice(0, 3), slice(3, 7)]):
            parts = cells[:, :, sl]
            scale = core[:, s] / parts.sum(axis=(1, 2))
            parts *= (scale**0.78 * calibration[s])[:, None, None]
        calm = np.stack(
            [cells[:, :, :3].sum(axis=(1, 2)), cells[:, :, 3:].sum(axis=(1, 2))], axis=1
        )
        lift = break_delta(t, f, calm, cells[:, :, 4].sum(axis=1)) * break_enabled
        for i, j in enumerate([1, 4]):
            part = cells[:, :, j]
            part += lift[:, [i]] * part / part.sum(axis=1, keepdims=True)
        budget = np.rint(calm[:, 0] + lift[:, 0]).astype("int64")
        receipt = {}
        if kind == "city":
            cells, receipt = compound(t, f, cells, ledger, budget)
        cells = np.rint(cells).astype("int64")
        cohorts = tables[kind].index.get_level_values(1).unique().sort_values()
        if len(cohorts) != (4 if kind == "tier" else 7):
            raise AssertionError("Missing historical cohort")
        receipt["cohort_target_fen"] = {
            str(k): np.column_stack(
                [cells[:, i, :3].sum(axis=1), cells[:, i, 3:].sum(axis=1)]
            ).tolist()
            for i, k in enumerate(cohorts)
        }
        flows = cells.sum(axis=1)
        totals = np.column_stack([flows[:, :3].sum(axis=1), flows[:, 3:].sum(axis=1)])
        if kind == "city":
            np.testing.assert_array_equal(totals[:, 0], budget)
        return frame(
            f,
            totals,
            channels_fen=dict(zip(CHANNEL, flows.T.tolist())),
            **receipt,
            calibration=calibration.tolist(),
            purchase_break_gate=gate(t)[0],
            cat4_gate=gate(t)[1],
        )


def level_calibration(t, ledger):
    # Settled, disjoint monthly blocks, scored on the same reconciled city book.
    errors = []
    for start in pd.date_range("2014-04-01", t.report_date.iat[-1], freq="MS"):
        end = start + pd.offsets.MonthEnd(0)
        if end <= t.report_date.iat[-1]:
            past = t[t.report_date < start]
            known = t[t.report_date.between(start, end)]
            future = calendar(known.report_date, future=True)
            base, _ = paired_core(past, future)
            groups = ledger.through(start - DAY)["city"]
            cells = channel_paths(past, future, groups, base)
            bottom = np.column_stack(
                [cells[:, :, :3].sum(axis=(1, 2)), cells[:, :, 3:].sum(axis=(1, 2))]
            )
            base = bottom * (base / bottom) ** 0.78
            base += break_delta(past, future, base, cells[:, :, 4].sum(axis=1))
            errors.append(np.median(np.log(known[TARGET].to_numpy() / base), axis=0))
    if not errors:
        return np.ones(2)
    return np.exp(np.clip(np.sum(errors, axis=0) / (7 + len(errors)), -0.035, 0.035))


def r6_b1_tier_x_channel_decoupled(train_df, future_df, cutoff_date, **kwargs):
    return micro("tier", train_df, future_df, cutoff_date, **kwargs)


def r6_b2_city_x_7channel_accounting(train_df, future_df, cutoff_date, **kwargs):
    return micro("city", train_df, future_df, cutoff_date, **kwargs)
