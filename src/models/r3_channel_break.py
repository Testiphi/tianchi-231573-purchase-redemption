"""Fixed-origin, fen-denominated channel forecasts and matched no-break controls."""
from dataclasses import dataclass
from functools import partial

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src import data, metrics
from src.calendar_cn import CALENDAR_COLUMNS
from src.cv import PREDICTIONS
from src.models import r2_surgical_noqend as surgical
from src.models import wave35_champions as native
from src.models import wave35_gbdt_comp as interest
from src.models.family_a_periodic import MATURE
from src.models.r2_components_cohorts import active_user_path, _net_prior
from src.models.wave2_super_ts_micro import TIER_LIMITS, Origin
from src.run_wave25_b import RAW_FIELDS, LedgerCache

IDS = dict(ledger="r3_b1_7channel_cusum_ledger", tier="r3_b2_tier_x_channel_break",
           city="r3_b3_city_x_consume_break", eb="r3_b4_eb_additive_cat4_hybrid")
FAMILIES = dict(ledger="r3_7channel_ledger", tier="r3_tier_break",
                city="r3_city_break", eb="r3_eb_break")
CATS = [f"category{i}" for i in range(1, 5)]
CHANNELS = ["purchase_bal_amt", "purchase_bank_amt", *CATS, "tftobal_amt", "tftocard_amt"]
SIGNALS = [*CHANNELS, "consume_amt"]
CAP_FEN = np.array([20e6, 20e6, 1e6, 1e6, 1e6, 1e6, 1e6, 50e6, 1e6], dtype=np.int64)
DAY = pd.Timedelta(days=1)


class Ledger:
    """Date-index raw rows once. Financial aggregation and profile joins start after slicing."""
    def __init__(self, rows, profiles):
        self.rows = rows.sort_values("report_date", kind="stable", ignore_index=True)
        self.dates = self.rows.report_date.to_numpy()
        self.profiles = profiles.set_index("user_id").city
        self.cohorts = LedgerCache(self.rows[RAW_FIELDS], profiles)
        self.end = 0
        self.city = self.tier = None

    @classmethod
    def read(cls):
        base = data.ROOT / "Purchase Redemption Data"
        rows = pd.read_csv(base/"user_balance_table.csv", engine="pyarrow")
        profiles = pd.read_csv(base/"user_profile_table.csv", usecols=["user_id", "city"], engine="pyarrow")
        return cls(rows, profiles)

    def through(self, cutoff):
        key = int(cutoff.strftime("%Y%m%d"))
        end = self.dates.searchsorted(key, side="right")
        if not end or self.dates[end-1] != key:
            raise ValueError(f"Missing ledger day {key}")
        if end > self.end:
            cities, tiers = [], []
            for i in range(self.end, end, 180_000):
                rows = self.rows.iloc[i:min(i+180_000, end)]
                city = rows.user_id.map(self.profiles).rename("city")
                if city.isna().any():
                    raise ValueError("Unmapped historical user")
                x = rows[SIGNALS].fillna(0).astype("int64")
                caps = x.clip(upper=CAP_FEN, axis=1).add_prefix("cap_")
                users = x.gt(0).astype("int32").add_prefix("users_")
                daily = pd.concat([x, caps, users], axis=1)
                cities.append(daily.groupby([rows.report_date, city]).sum())
                tier = pd.Series(np.searchsorted(TIER_LIMITS, rows.yBalance), index=rows.index, name="tier")
                tiers.append(x.groupby([rows.report_date, tier]).sum())
            def extend(old, parts):
                block = pd.concat(parts).groupby(level=[0, 1]).sum()
                return block if old is None else pd.concat([old, block])
            self.city, self.tier = extend(self.city, cities), extend(self.tier, tiers)
            self.end = end
        return self.city.loc[:key], self.tier.loc[:key]


def _smooth(x):
    t = np.clip(x, 0., 1.)
    return t*t*(3.-2.*t)


def _design(cal):
    # A holiday on a Sunday has the holiday level. A working Sunday has a
    # weekday reference and its own makeup coefficient.
    regular = ~(cal.is_statutory_holiday | cal.is_makeup_workday)
    weekday = np.column_stack([(regular & cal.dow.eq(j)).to_numpy() for j in range(1, 7)])
    events = cal[["is_statutory_holiday", "is_makeup_workday", "is_post_holiday_workday_1",
                  "is_pre_holiday_workday_1", "is_pre_long_holiday_1"]].to_numpy(float)
    angle = 2*np.pi*cal.dom_frac.to_numpy()
    dom = np.column_stack([np.sin(angle), np.cos(angle), np.sin(2*angle), np.cos(2*angle),
                           cal.is_month_end, cal.is_payday_exact, cal.is_payday_shifted])
    # Historical post-March monthly shape, regularized more strongly than DOW.
    dom *= cal.report_date.gt(MATURE+pd.offsets.MonthEnd(0)).to_numpy()[:, None]
    return np.column_stack([np.ones(len(cal)), weekday, events, dom])


def _season(cal, n, values):
    """Ridge estimates on origin-local relative amounts. Support zeros in sparse channels."""
    x = _design(cal)
    local = pd.DataFrame(values).rolling(21, center=True, min_periods=1).mean().to_numpy()
    ratios = np.clip(values / np.maximum(local, 1.), .12, 3.5)
    logs = np.log(ratios)
    age = np.arange(n-1, -1, -1)
    w = np.exp2(-age/60.) * np.where(cal.report_date.iloc[:n].ge(MATURE), 1., .35)
    pen = np.array([.02, *[1.8]*6, .8, 1.8, 2., 2., 2., *[14.]*7])
    gram = x[:n].T*w
    beta = np.linalg.solve(gram@x[:n]+np.diag(pen), gram@logs)
    # Only shape matters. Normalizing prevents intercept biases in sparse channels.
    return np.exp(np.clip((x-x[:n].mean(axis=0))@beta, -1.8, 1.25))


def _ztest(values):
    """Adjacent non-overlapping windows. Use historical week-to-week noise with a daily SE floor."""
    base = values[-98:-14]
    k = len(base)//7
    if k < 4:
        blank = np.zeros(values.shape[1])
        return blank, blank, blank, blank, k
    base = base[-7*k:]
    weeks = base.reshape(k, 7, -1).mean(axis=1)
    mu = base.mean(axis=0)
    se = np.maximum.reduce([weeks.std(axis=0, ddof=1), base.std(axis=0)/np.sqrt(7),
                            .028*np.abs(mu), np.ones_like(mu)])
    # Include uncertainty in the estimated reference; a shared slow baseline can
    # induce serial dependence, so retain a weekly noise floor for the 14d test.
    z7 = (values[-7:].mean(axis=0)-mu)/(se*np.sqrt(1+1/k))
    z14 = (values[-14:].mean(axis=0)-mu)/(se*np.sqrt(.65+1/k))
    return z7, z14, mu, se, k


def _ewma(values, half, weights):
    age = np.arange(len(values)-1, -1, -1)[:, None]
    w = weights[:, None]*np.exp2(-age/half)
    return (values*w).sum(axis=0)/w.sum(axis=0)


def _funding_retention(history, horizon):
    """Estimate out-of-sample persistence of funding deviations at each lead.

    For every settled analogue, its 7d deviation and subsequent realized flow
    are measured against the same 56d level *available at that analogue*.
    Each starting week carries one vote. A zero-slope prior limits extrapolation
    from a few noisy purchase cycles.
    """
    rates = np.zeros((horizon, 2))
    for h in range(horizon):
        origins = np.arange(len(history)-h-8, 62, -7)
        if not len(origins):
            continue
        shocks, outcomes = [], []
        for end in origins:
            prior = np.maximum(history[end-62:end-6].mean(axis=0), 1.)
            shocks.append(history[end-6:end+1].mean(axis=0)/prior-1)
            outcomes.append(history[end+1+h:end+8+h].mean(axis=0)/prior-1)
        x, y = np.clip(shocks,-.6,.6), np.clip(outcomes,-.6,.6)
        rates[h] = np.clip((x*y).sum(axis=0)/(.15**2*8+(x*x).sum(axis=0)), 0., 1.)
    return rates


class ChannelPath:
    def __init__(self, o, daily, eb=False):
        cols = [p+s for p in ("", "cap_", "users_") for s in SIGNALS]
        values = daily.reindex(o.train.date_int, fill_value=0)[cols].to_numpy(float)
        n, m = o.n, len(SIGNALS)
        shape = _season(o.cal, n, values)
        if eb:
            # Pool sparse retail calendars toward the observed total-consumption
            # calendar. Precision increases with the channel's own transacting users.
            counts = values[-56:, 2*m:].mean(axis=0)
            for j in range(2, 6):
                precision = counts[j]/(counts[j]+45.)
                shape[:, j] = shape[:, j]**precision * shape[:, 8]**(1-precision)
        adjusted = values / shape[:n]
        mature = o.mature[:n]
        stat = o.train.is_statutory_holiday.to_numpy()
        # Remove only an observed card-transfer workday premium. The correction
        # ends at the origin, including when the horizon straddles two months.
        past_q = o.train.is_quarter_end_month.to_numpy() & o.work[:n] & ~stat & mature
        ordinary = ~o.train.is_quarter_end_month.to_numpy() & o.work[:n] & ~stat & mature
        if past_q.sum() >= 5 and ordinary.sum() >= 8:
            for i in (7, 7+m):
                coeff = np.clip(np.median(adjusted[past_q, i])/max(np.median(adjusted[ordinary, i]), 1.), 1., 1.6)
                adjusted[past_q, i] /= coeff

        # Standardize the initial account-adoption phase to the exposure at
        # maturity; the comparison always has the same trailing 84-day support.
        comparison = adjusted.copy()
        accounts = o.train.active_users.to_numpy()
        if mature.any():
            comparison[~mature] *= (accounts[mature][:7].mean()/accounts[~mature])[:, None]
        z7, z14, mu, se, weeks = _ztest(comparison)
        sign = np.sign(z7[:m])
        agree = np.minimum(sign*z7[:m], sign*z14[:m])
        breadth = np.maximum(np.minimum(sign*z7[m:2*m], sign*z14[m:2*m]),
                             np.minimum(sign*z7[2*m:], sign*z14[2*m:]))
        # Two windows, a cross-user witness, and a material absolute movement.
        effect = np.abs(adjusted[-7:, :m].mean(axis=0)/np.maximum(mu[:m], 1.)-1)
        gate = _smooth((agree-1.85)/1.35)*_smooth((breadth-1.0)/1.5)*_smooth((effect-.065)/.13)
        # A confirmed aggregate retail shift supplies a group prior. A sibling
        # still needs its own signed recent amount AND capped/count confirmation.
        common = gate[8]
        for j in (2, 3, 4, 5, 6):
            recent_breadth = max(sign[j]*z7[j+m], sign[j]*z7[j+2*m])
            witness = _smooth((sign[j]*z7[j]-1.)/1.1)*_smooth((recent_breadth-.8)/1.1)
            material = _smooth((effect[j]-.12)/.18)
            gate[j] = max(gate[j], common*witness*material*_smooth((agree[j]-.35)/.65))
        gate *= _smooth((mature[:-14].sum()-14)/28)
        gate[7] *= .12
        slow_half = np.full(m, 55. if not eb else 65.)
        fast_half = np.full(m, 5. if not eb else 7.)
        fast_half[7] = 35.
        half = 1/((1-gate)/slow_half + gate/fast_half)
        levels = adjusted[:, :m].copy()
        # Estimate the 500k-capped core, then restore typical (not extreme)
        # excess at its settled median. Shrink episodic gains toward that level.
        core = adjusted[:, 7+m]
        excess = np.maximum(levels[:, 7]-core, 0.)
        levels[:, 7] = core + np.median(excess[-56:])
        # Purchase bank responds to the observed seven-day yield at origin. No
        # future yield observation enters either the bank or share forecast.
        rate = o.train.mfd_7daily_yield.to_numpy()
        exposure = o.train.active_users.to_numpy()
        levels[:, 1] *= np.clip(rate[-1]/rate, .65, 1.55)**(.75 if eb else .55)
        levels[:, :2] *= np.clip(exposure[-1]/exposure, .65, 1.6)[:, None]**[.55, .16]
        weight = np.where(mature, 1., .08)
        # A short mature prefix gets an established-regime level; before March
        # the account base was growing rapidly.
        if mature.sum() >= 10:
            weight[~mature] = 0.
        slow = _ewma(levels, slow_half, weight)
        fast = _ewma(levels, half, weight)
        # A persistent ramp lags a one-sided EWMA. A bounded terminal-week
        # correction estimates its current level without extrapolating a month.
        terminal = levels[-7:].mean(axis=0)
        fast += gate*np.clip(terminal-fast, -.70*fast, 1.20*fast)*.9
        # A seven-day mean is centered three days before the forecast origin.
        # Translate a supported monotone ramp to the origin, then hold it flat.
        prior_week = levels[-14:-7].mean(axis=0)
        week_change = terminal-prior_week
        prior_change = prior_week-mu[:m]
        supported = np.sign(week_change)*np.minimum(abs(week_change), abs(prior_change))
        fast += (3/7)*gate*np.where(week_change*prior_change>0, supported, 0.)
        if eb:
            # Posterior level under a common recent retail-to-wallet budget.
            # Pool the *slow* channel-to-total shares and retain supported breaks.
            retail = levels[:, 2:7].sum(axis=1)
            prior = np.median(retail[-35:])*levels[-70:, 2:7].sum(axis=0)/max(retail[-70:].sum(), 1.)
            mass = values[-35:, 2*m+2:2*m+7].mean(axis=0)
            shrink = 55/(55+mass)
            slow[2:7] += shrink*(prior-slow[2:7])
            fast[2:7] += shrink*(1-gate[2:7])*(prior-fast[2:7])
            slow[7] = .6*slow[7]+.4*np.median(levels[-70:, 7])
            fast[7] = slow[7]+gate[7]*(fast[7]-slow[7])
        self.slow = shape[n:, :8]*np.maximum(slow[:8], 1.)
        self.fast = shape[n:, :8]*np.maximum(fast[:8], 1.)
        h = len(o.future)
        # Purchases can switch funding source without changing the retail
        # payment regime. Only a corroborated shift in both funding sources
        # gets permanent pass-through. Otherwise use settled analogue evidence.
        retention = _funding_retention(levels[mature, :2][:-14], h)
        joint = min(gate[:2]) if sign[0]==sign[1] else 0.
        self.fast[:, :2] = self.slow[:, :2]+(joint+(1-joint)*retention)*(self.fast[:, :2]-self.slow[:, :2])
        new = o.train.new_users
        arrivals = np.clip(new.tail(7).mean()/max(new.iloc[-49:-14].mean(), 1.)-1, -.3, .4)
        growth = np.clip(active_user_path(o.train, h)/exposure[-1]-1, -.1, .12)
        assets = o.train.yBalance
        stable = np.exp(-4*abs(np.log(assets.tail(7).mean()/assets.iloc[-35:-14].mean())))
        self.growth = (growth[:, None]*[.78, .40] + arrivals*np.array([.045, .025]))
        recycling = stable*np.clip((fast[8]-slow[8])/max(slow[8], 1.), -.35, .85)
        self.slow[:, :2] *= 1+self.growth
        self.reload = self.slow[:, :2]/(1+self.growth)*recycling*np.array([.115, .055])
        self.fast[:, :2] *= 1+self.growth+recycling*np.array([.115, .055])
        self.audit = pd.DataFrame(dict(channel=SIGNALS, baseline_weeks=weeks, base_fen=mu[:m],
            se_week_fen=se[:m], recent7_fen=adjusted[-7:, :m].mean(axis=0),
            recent14_fen=adjusted[-14:, :m].mean(axis=0), z7=z7[:m], z14=z14[:m],
            capped_z7=z7[m:2*m], capped_z14=z14[m:2*m], users_z7=z7[2*m:], users_z14=z14[2*m:],
            gate=gate, half_life=half, slow_half_life=slow_half,
            raw7_fen=values[-7:, :m].mean(axis=0), raw_prior7_fen=values[-14:-7, :m].mean(axis=0),
            users7=values[-7:, 2*m:].mean(axis=0), slow_level_fen=slow, adaptive_level_fen=fast))
        self.audit["funding_analog_retention"] = np.r_[retention.mean(axis=0),np.full(m-2,np.nan)]


def focus(error):
    return 30*(.5*metrics.score_pow15(error)+.25*metrics.score_lin(error)+.25*metrics.score_exp(error))


@dataclass(frozen=True)
class Policy:
    p: float = 1.
    r: float = 1.
    response: float = 1.


class CashOrigin:
    def __init__(self, o, path):
        self.o, self.path = o, path
        self.rates = interest._project_rate(o.train, len(o.future))
        self.factors = interest._confirmation_factors(o.train).to_numpy()[o.future.dow]
        self.portfolio = np.exp(interest._unfed(o, interest.Cache()))
        # Combine the damped stock slope with the most recent complete transfer
        # cycle. This limits mean reversion immediately after a sustained drawdown.
        self.net = .78*_net_prior(o.train, len(o.future))+.22*o.train.net_flow.tail(28).mean()

    def forecast(self, policy, enabled):
        p = self.path
        scales = np.array([policy.p]*2+[policy.r]*6)
        flows = p.slow*scales
        # Bank and card clear the portfolio. Use capped aggregate evidence to
        # regularize these two noisy tickets, before applying any retail change.
        typical_share = self.o.train.share_amt.tail(7).mean()
        for j, target in ((1, self.portfolio[:, 0]*policy.p-flows[:, 0]-typical_share),
                          (7, self.portfolio[:, 1]*policy.r-flows[:, 2:7].sum(axis=1))):
            flows[:, j] *= np.sqrt(np.clip(target/flows[:, j], .4, 2.5))
        flows += (policy.response if enabled else 0.)*(p.fast-p.slow)*scales
        imbalance = flows[:, :2].sum(axis=1).mean()+typical_share-flows[:, 2:].sum(axis=1).mean()
        correction = .90*(imbalance-self.net)
        # A confirmed retail payment creates a corresponding funding need.
        # Let the bank reload absorb more of it than the slow card channel.
        funding = .55 + .30*p.audit.gate.iat[8]*enabled
        for j, weight in ((1, -funding), (7, 1-funding)):
            flows[:, j] *= np.clip(1+weight*correction/max(flows[:, j].mean(), 1.), .60, 1.40)
        flows = np.maximum(0, np.rint(flows)).astype("int64")
        train = self.o.train
        direct = train.direct_purchase_amt.tail(3).astype("int64").tolist()
        closing = int(train.tBalance.iat[-1])
        records = []
        for row, rate, factor, dow in zip(flows, self.rates, self.factors, self.o.future.dow, strict=True):
            opening = closing
            delay = (4, 4, 2, 2, 2, 2, 3)[dow]
            pending = sum(direct[1-delay:])
            eligible = opening-pending
            share = round(eligible*rate*factor/10000)
            deposit = row[:2].sum()
            purchase, redeem = deposit+share, row[2:].sum()
            closing = opening+purchase-redeem
            if min(eligible, share, closing) <= 0:
                raise ValueError("Forecast exhausted eligible cash")
            records.append([share, opening, closing, pending, eligible, purchase, redeem])
            direct.append(deposit)
        out = pd.DataFrame(flows, columns=CHANNELS)
        out[["share_amt","yBalance","tBalance","pending_direct_purchase","eligible_balance",
             *PREDICTIONS]] = np.array(records)
        out["consume_amt"] = out[CATS].sum(axis=1)
        out["core_transfer_redeem"] = out.tftocard_amt
        out["retail_payment_redeem"] = out.consume_amt+out.tftobal_amt
        out["mfd_daily_yield"], out["share_weekday_factor"] = self.rates, self.factors
        out.insert(0, "report_date", self.o.future.report_date)
        return out


class CohortOrigin:
    def __init__(self, o, kind, ledger, paths, tier_daily, feedback_cache):
        self.o, self.kind, self.paths = o, kind, paths
        cfg = native.CANDIDATES[kind][native.SELECTED[kind]]
        batches = []
        for origin, n, known in native.w17._settled_blocks(o):
            key = (kind, origin, len(known))
            if key not in feedback_cache:
                inner, factors, _ = native._setup(o.train.iloc[:n], surgical.clean_future(known), origin)
                predict = native._cohorts(inner, ledger.cohorts, kind == "city")
                feedback_cache[key] = {cfg: predict(cfg, np.zeros(len(known)), factors)[PREDICTIONS].to_numpy()}
            batches.append((origin, known, feedback_cache[key]))
        setup, factors, _ = native._setup(o.train, o.future, o.train.report_date.iat[-1])
        predict = native._cohorts(setup, ledger.cohorts, kind == "city")
        feedback = native.w17._feedback(setup, cfg, batches)
        # Reuse the surgical family's within-month and departure corrections.
        control = predict(cfg, feedback, factors)
        late, reload = surgical._calendar_signals(setup, o.future)
        departure = surgical._departure_delta(o.train, o.future, control)
        factors[:, 0] *= np.exp((late*.5+reload)*setup.ordinary[o.n:] + .5*departure)
        base = predict(cfg, feedback, factors)
        self.keys = list(range(4)) if kind == "tier" else sorted(k for k in paths if k != "all")
        self.prefixes = [f"tier{k}" if kind == "tier" else f"city_{k}" for k in self.keys]
        self.base = np.stack([base[[f"{key}_purchase", f"{key}_redeem"]].to_numpy()
                              for key in self.prefixes], axis=1)
        self.delta = np.zeros_like(self.base)
        if kind == "tier":
            recent = tier_daily.loc[o.train.date_int.iat[-28]:].groupby(level="tier")[CHANNELS].sum()
            shares = recent.div(recent.sum().clip(lower=1), axis=1).reindex(self.keys, fill_value=0)
            channel = paths["all"]
            increment = channel.fast-channel.slow
            for i in self.keys:
                self.delta[:, i, 1] = increment[:, 2:7]@shares.iloc[i, 2:7].to_numpy()
                self.delta[:, i, 0] = channel.reload@shares.iloc[i, :2].to_numpy()
            prefix = ledger.cohorts.through(o.train.report_date.iat[-1])
            self.stock = prefix.transitions[-1].sum(axis=0)
            transitions = prefix.transitions[-42:].sum(axis=0)
            self.matrix = transitions/transitions.sum(axis=1, keepdims=True)
            self.powers = np.array([0., .30, .50, .60])
            openings = base[[f"tier{k}_opening" for k in self.keys]].to_numpy()
            self.base /= ((np.maximum(openings, 1)/np.maximum(self.stock, 1))**self.powers)[:, :, None]
            for i in (1, 2):
                count = o.train[f"tier{i}_users"]
                trend = np.clip(np.log(count.tail(7).mean()/count.iloc[-35:-21].mean()), -.12, .12)
                h = np.arange(1, len(o.future)+1)
                self.base[:, i, :] *= np.exp(trend*(.4+-np.expm1(-h/28))[:, None]*[.65,.40])
        else:
            for i, key in enumerate(self.keys):
                path = paths[key]
                inc = path.fast-path.slow
                self.delta[:, i, 1] = inc[:, 2:7].sum(axis=1)
                # Local retail reloads may retain their weekend level even when
                # transfers fall. Estimate the observed change in wallet seasonality.
                local = ledger.city.xs(key, level="city").reindex(o.train.date_int, fill_value=0)
                bal = local.purchase_bal_amt.to_numpy()
                weekend = o.train.eval_slice.eq("normal_weekend").to_numpy()
                work = o.train.eval_slice.eq("normal_workday").to_numpy()
                def ratio(window):
                    w, d = bal[window][weekend[window]], bal[window][work[window]]
                    return w.mean()/max(d.mean(), 1.) if len(w) and len(d) else 1.
                change = np.clip(ratio(slice(-14, None))/max(ratio(slice(-84, -14)), .1)-1, -.3, .3)
                retain = o.future.is_offday.to_numpy()*path.audit.gate.iat[5]*change
                self.delta[:, i, 0] = inc[:, 0]+retain*path.slow[:, 0]

    def forecast(self, policy, enabled):
        x = np.maximum(self.base+(policy.response if enabled else 0.)*self.delta, 1.)*[policy.p, policy.r]
        out = self.o.future[["report_date"]].copy()
        if self.kind == "tier":
            stocks = native.w17._migrate(x, self.stock, self.matrix, self.powers)
            for i, name in enumerate(self.prefixes):
                out[name+"_opening"] = stocks[:, i]
        for i, name in enumerate(self.prefixes):
            out[[name+"_purchase", name+"_redeem"]] = x[:, i]
            out[name+"_break_P"] = self.delta[:, i, 0]*(policy.response if enabled else 0.)*policy.p
            out[name+"_break_R"] = self.delta[:, i, 1]*(policy.response if enabled else 0.)*policy.r
        out[PREDICTIONS] = x.sum(axis=1)
        return out


class Binding:
    """Private to an immutable panel/ledger pair. Replay callers create fresh instances."""
    def __init__(self, kind, ledger=None):
        self.kind = kind
        self.ledger = ledger if ledger is not None else Ledger.read()
        self.origins, self.feedback, self.choices, self.audits = {}, {}, {}, {}

    def origin(self, train, future, cutoff):
        key = (cutoff, len(future))
        if key not in self.origins:
            o = Origin(train, surgical.clean_future(future), cutoff)
            cities, tiers = self.ledger.through(cutoff)
            total = cities.groupby(level=0).sum()
            np.testing.assert_array_equal(total[SIGNALS].to_numpy(), o.train[SIGNALS].to_numpy())
            paths = {"all": ChannelPath(o, total, eb=self.kind == "eb")}
            if self.kind == "city":
                for city, daily in cities.groupby(level="city"):
                    paths[int(city)] = ChannelPath(o, daily.droplevel("city"))
            self.audits[key] = pd.concat([p.audit.assign(cohort=k) for k,p in paths.items()], ignore_index=True)
            if self.kind in ("ledger", "eb"):
                result = CashOrigin(o, paths["all"])
            else:
                result = CohortOrigin(o, self.kind, self.ledger, paths, tiers, self.feedback)
            self.origins[key] = result
        return self.origins[key]

    def select(self, train):
        cutoff = train.report_date.iat[-1]
        if cutoff in self.choices:
            return self.choices[cutoff]
        batches = []
        for origin, end in surgical._settled_spans(train, self.kind):
            known = train[train.report_date.between(origin+DAY, end)]
            assert origin < end <= cutoff
            model = self.origin(train[train.report_date <= origin], known[list(CALENDAR_COLUMNS)], origin)
            batches.append((model, known[list(data.TARGETS)].to_numpy(), str(end.date())))
        policy = Policy()
        receipt = []
        # Coordinate selection uses the same joint proper proxy on every stage
        # and candidate, including the integer share and stock recursion.
        for field, grid in (("p",(1., .97, 1.03, .94, 1.06)),
                            ("r",(1., .97, 1.03, .94, 1.06)), ("response",(1., .8, 1.15))):
            if not batches:
                break
            candidates = []
            for v in grid:
                trial = Policy(**{**vars(policy), field:v})
                scores = []
                for model, truth, _ in batches:
                    pred = model.forecast(trial, True)[PREDICTIONS].to_numpy()
                    scores.append(float(focus(np.abs(pred/truth-1)).mean(axis=0)@metrics.WEIGHTS))
                candidates.append((float(np.mean(scores)), trial))
                receipt.append(dict(stage=field, policy=vars(trial), block_ends=[x[2] for x in batches],
                                    block_scores=scores, pow15_focus=float(np.mean(scores))))
            policy = max(candidates, key=lambda pair:pair[0])[1]
        self.choices[cutoff] = policy, receipt
        return policy, receipt

    def pair(self, train, future, cutoff):
        cutoff = pd.Timestamp(cutoff)
        history = train.loc[train.report_date <= cutoff].sort_values("report_date", ignore_index=True)
        model = self.origin(history, future, cutoff)
        policy, _ = self.select(history)
        return model.forecast(policy, True), model.forecast(policy, False)

    def __call__(self, train, future, cutoff):
        return self.pair(train, future, cutoff)[0]


def _public(kind, train_df, future_df, cutoff_date, *, ledger=None):
    with threadpool_limits(limits=1):
        return Binding(kind, ledger)(train_df, future_df, cutoff_date)


MODELS = {}
for _kind, _name in IDS.items():
    _fn = partial(_public, _kind)
    _fn.__name__ = _name
    globals()[_name] = MODELS[_name] = _fn
