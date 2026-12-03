"""Cutoff-local user and city-by-balance forecasts. Ledger quantities are integer fen."""

from dataclasses import dataclass
from hashlib import sha256
import json

from catboost import CatBoostRegressor, Pool
import numpy as np
import pandas as pd
import xgboost as xgb

from src.calendar_cn import CALENDAR_COLUMNS, build_calendar_df
from src.models import family_a_periodic as periodic
from src.models import wave2_super_components as components
from src.models import wave2_super_periodic as structural


START = pd.Timestamp("2013-07-01")
CAL = build_calendar_df(end="2014-10-01").reset_index(drop=True)
DATE_KEYS = CAL.date_int.to_numpy()
FIRST_ORIGIN = (pd.Timestamp("2013-11-30") - START).days
MATURE_ORIGIN = (pd.Timestamp("2014-02-28") - START).days
SIDES = ("direct_purchase_amt", "total_redeem_amt")
CAP = (20_000_000, 50_000_000)  # 200k/500k yuan, converted to fen
UNIT = 1_000_000.  # numerical unit of the regression target (10,000 yuan)
SEEDS = (173, 407)
RAW_AMOUNTS = ["tBalance", "yBalance", *SIDES, "total_purchase_amt", "consume_amt", "tftocard_amt", "purchase_bank_amt"]
CATS = ["city", "sex", "bal_tier"]


def day_index(date):
    return (pd.Timestamp(date) - START).days


def digest_arrays(*arrays):
    digest = sha256()
    for array in arrays:
        a = np.ascontiguousarray(array)
        digest.update(str((a.shape, a.dtype.str)).encode())
        digest.update(memoryview(a).cast("B"))
    return digest.hexdigest()


@dataclass
class Snapshot:
    users: np.ndarray
    x: pd.DataFrame


class UserLedger:
    """Only immutable origin snapshots and fully settled labels are shared between folds."""

    def __init__(self, rows, profiles):
        self.rows = rows
        if not rows.report_date.is_monotonic_increasing:
            self.rows = rows.sort_values("report_date", kind="stable", ignore_index=True)
        self.profiles = profiles.set_index("user_id").sort_index()
        if not self.profiles.index.is_unique:
            raise ValueError("Repeated profile user ID")
        self.city = pd.Categorical(self.profiles.city).codes
        self.sex = self.profiles.sex.to_numpy()
        if len(np.unique(self.city)) != 7:
            raise ValueError("Expected seven profile cities")
        self.snapshots = {}
        self.labels = {}

    def through(self, cutoff):
        end = self.rows.report_date.to_numpy().searchsorted(DATE_KEYS[cutoff], side="right")
        return History(self, self.rows.iloc[:end], cutoff)


class History:
    def __init__(self, ledger, prefix, cutoff):
        self.ledger, self.cutoff = ledger, cutoff
        self.n = len(ledger.profiles)
        self.days = np.searchsorted(DATE_KEYS, prefix.report_date.to_numpy()).astype("int16")
        self.ends = self.days.searchsorted(np.arange(cutoff + 1), side="right")
        self.uid = ledger.profiles.index.get_indexer(prefix.user_id).astype("int32")
        if (self.uid < 0).any() or not len(self.days) or self.days[-1] != cutoff:
            raise ValueError("Incomplete ledger prefix or missing user profile")
        self.a = {k: prefix[k].to_numpy() for k in RAW_AMOUNTS}
        self.first = np.full(self.n, cutoff + 1, dtype="int16")
        np.minimum.at(self.first, self.uid, self.days)

    def span(self, left, right):
        if right > self.cutoff or right < left:
            raise ValueError("Requested days outside cutoff")
        return slice(self.ends[left - 1] if left > 0 else 0, self.ends[right])

    def last_row(self, origin):
        stop = self.ends[origin]
        last = np.full(self.n, -1, dtype="int32")
        np.maximum.at(last, self.uid[:stop], np.arange(stop, dtype="int32"))
        return last

    def snapshot(self, origin, train):
        if origin > self.cutoff:
            raise ValueError("Unobserved user origin")
        if origin in self.ledger.snapshots:
            return self.ledger.snapshots[origin]
        last = self.last_row(origin)
        users = np.flatnonzero(last >= 0)
        balance = self.a["tBalance"][last[users]].astype(float)
        prev = self.last_row(origin - 28)[users]
        prev_balance = np.where(prev >= 0, self.a["tBalance"][np.maximum(prev, 0)], 0)
        x = dict(log_balance=np.log1p(balance), zero_balance=balance == 0,
                 bal_ratio_28d=balance / (prev_balance + 10_000.),
                 tenure_days=origin - self.first[users])
        for col in SIDES:
            stop = self.ends[origin]
            positive = self.a[col][:stop] > 0
            latest = np.full(self.n, -1, dtype="int16")
            np.maximum.at(latest, self.uid[:stop][positive], self.days[:stop][positive])
            x["days_since_last_" + col] = np.where(latest[users] >= 0, origin - latest[users], 999)
        for window in (7, 14, 28, 56):
            s = self.span(origin - window + 1, origin)
            uid = self.uid[s]
            series = {key: self.a[key][s] for key in (*SIDES, "consume_amt", "tftocard_amt")}
            series["net_flow"] = self.a["total_purchase_amt"][s].astype("int64") - series[SIDES[1]]
            totals = {}
            for key, amount in series.items():
                total = np.bincount(uid, weights=amount, minlength=self.n)[users]
                totals[key] = total
                x[f"{key}_{window}_logsum"] = np.sign(total) * np.log1p(np.abs(total))
                x[f"{key}_{window}_to_balance"] = total / (balance + 10_000.)
                x[f"{key}_{window}_active_days"] = np.bincount(uid[amount != 0], minlength=self.n)[users]
            if window == 56:
                for key in ("consume_amt", "tftocard_amt"):
                    x[key + "_share_56d"] = totals[key] / np.maximum(1., totals[SIDES[1]])
                bank = np.bincount(uid, self.a["purchase_bank_amt"][s], minlength=self.n)[users]
                x["purchase_bank_share_56d"] = bank / np.maximum(1., totals[SIDES[0]])
        macro = train.iloc[origin]
        if day_index(macro.report_date) != origin:
            raise ValueError("Macro and ledger dates differ")
        work = CAL.iloc[origin + 1:origin + 31]
        qend = work.is_workday & work.is_quarter_end_month & work.dom.ge(10)
        x.update(log_7day_yield=np.log(macro.mfd_7daily_yield), shibor_1m=macro.Interest_1_M,
                 target_window_workday_frac=work.is_workday.mean(),
                 target_window_quarter_end_workday_frac=qend.sum() / max(1, work.is_workday.sum()),
                 city=self.ledger.city[users], sex=self.ledger.sex[users],
                 bal_tier=np.searchsorted([0, 100_000, 500_000, 2_000_000, 5_000_000], balance))
        snap = Snapshot(users, pd.DataFrame(x, dtype="float32"))
        self.ledger.snapshots[origin] = snap
        return snap

    def targets(self, origin, users):
        s = self.span(origin + 1, origin + 30)  # checked even on a cache hit
        if origin not in self.ledger.labels:
            totals = [np.bincount(self.uid[s], np.minimum(self.a[key][s], cap), minlength=self.n)
                      for key, cap in zip(SIDES, CAP)]
            self.ledger.labels[origin] = np.column_stack(totals)[users]
        return self.ledger.labels[origin]

    def arrivals(self):
        # A uniformly arriving user contributes (30-age)/30 of each age's flow in expectation.
        t = self.cutoff
        seen = self.first[self.first <= t]
        rate = .6 * (seen > t - 28).sum() / 28 + .4 * (seen > t - 56).sum() / 56
        eligible = (self.first >= t - 85) & (self.first <= t - 29)
        s = self.span(t - 85, t)
        uid = self.uid[s]
        age = self.days[s] - self.first[uid]
        take = eligible[uid] & (age < 30)
        exposure = (30 - age[take]) / 30.
        volume = [np.dot(np.minimum(self.a[k][s][take], cap), exposure) / max(1, eligible.sum())
                  for k, cap in zip(SIDES, CAP)]
        return rate * 30 * np.array(volume), float(rate), int(eligible.sum())

    def existing_last_month(self):
        origin = self.cutoff - 30
        s = self.span(origin + 1, self.cutoff)
        mask = self.first[self.uid[s]] <= origin
        day = (self.days[s][mask] - origin - 1).astype(int)
        return np.column_stack([np.bincount(day, np.minimum(self.a[k][s][mask], cap), minlength=30)
                                for k, cap in zip(SIDES, CAP)])


class FitAudit:
    """Record fitted backend and hash the complete training inputs of the August replay."""

    def __init__(self):
        self.training_inputs = {}
        self.devices = []

    def fit(self, name, kind, x, y, weights, seed, user_model, paired):
        categorical = [i for i, c in enumerate(x.columns) if c in CATS] if kind == "cb" else []
        params = dict(random_seed=seed, task_type="GPU", devices="0", depth=6,
                      iterations=44 if user_model else 64, learning_rate=.13, border_count=32,
                      loss_function="RMSE", one_hot_max_size=8, verbose=False,
                      thread_count=4, allow_writing_files=False) if kind == "cb" else dict(
                          device="cuda:0", tree_method="hist", n_estimators=48 if user_model else 64,
                          max_depth=5, max_bin=32, learning_rate=.13, subsample=.9, colsample_bytree=.85,
                          n_jobs=4, random_state=seed,
                          objective="reg:tweedie" if user_model else "reg:squarederror")
        if kind == "xgb" and user_model:
            params["tweedie_variance_power"] = 1.5
        if paired:
            self.training_inputs[name] = dict(params=params, columns=list(x.columns), categorical=categorical,
                                              sha256=digest_arrays(x.to_numpy(dtype="float32"), y, weights))
        if kind == "cb":
            model = CatBoostRegressor(**params)
            model.fit(_cb_pool(x, categorical, y, weights))
        else:
            model = xgb.XGBRegressor(**params)
            model.fit(x, y, sample_weight=weights)
        if kind == "cb":
            device = model.get_all_params()["task_type"]
            if device != "GPU":
                raise RuntimeError("CatBoost did not train on GPU")
            backend = dict(task_type=device)
        else:
            config = json.loads(model.get_booster().save_config())["learner"]
            device = config["generic_param"]["device"]
            if not device.startswith("cuda") or "grow_gpu_hist" not in str(config["gradient_booster"]):
                raise RuntimeError("XGBoost did not train with CUDA histogram updater")
            backend = dict(device=device, updater="grow_gpu_hist")
        self.devices.append(dict(fit=name, engine=kind, seed=seed, rows=len(x), **backend))
        return model


def _cb_pool(x, cats, y=None, weights=None):
    if cats:
        x = x.copy(deep=False)
        for col in x.columns[cats]:
            x[col] = x[col].astype("int8")
    return Pool(x, label=y, weight=weights, cat_features=cats, thread_count=4)


def _predict(model, x):
    if isinstance(model, CatBoostRegressor):
        return model.predict(_cb_pool(x, model.get_cat_feature_indices()), thread_count=4)
    return model.get_booster().predict(xgb.DMatrix(x, nthread=4))


def _stack_sides(x):
    # Shared trees see both monetary targets; the side indicator permits side-specific splits.
    stacked = pd.concat([x, x], ignore_index=True)
    stacked["redeem_target"] = np.repeat(np.array([0, 1], dtype="float32"), len(x))
    return stacked


def _individual(kind, h, train, audit, paired):
    t = h.cutoff
    origins = np.arange(FIRST_ORIGIN, t - 29, 15)
    origins = origins[np.rint(np.linspace(0, len(origins) - 1, min(8, len(origins)))).astype(int)]
    snaps = [h.snapshot(o, train) for o in origins]
    x = pd.concat([s.x for s in snaps], ignore_index=True)
    y = np.concatenate([h.targets(o, s.users) for o, s in zip(origins, snaps)])
    origin = np.repeat(origins, [len(s.users) for s in snaps])
    weight = np.where(origin >= MATURE_ORIGIN, 1., .45) * np.exp2((origin - origins[-1]) / 110.)
    # Complementary user bags keep all historical rows from each calibration user out of its fit.
    membership = np.random.default_rng(231573).integers(0, 2, h.n)
    bag = membership[np.concatenate([s.users for s in snaps])]
    settled = h.snapshot(t - 30, train)
    settled_y = h.targets(t - 30, settled.users)
    target = h.snapshot(t, train)
    existing = np.zeros(2)
    scales = []
    for i, seed in enumerate(SEEDS):
        fit = bag == i
        hold = membership[settled.users] != i
        label = y[fit].T.flatten() / UNIT
        if kind == "cb":
            label = np.log1p(label)
        model = audit.fit(f"{kind}_user_{i}", kind, _stack_sides(x.loc[fit]), label.astype("float32"),
                          np.tile(weight[fit], 2).astype("float32"), seed, True, paired)
        scoring = pd.concat([settled.x.loc[hold], target.x], ignore_index=True)
        forecast = _predict(model, _stack_sides(scoring)).reshape(2, -1).T.astype(float)
        if kind == "cb":
            forecast = np.expm1(forecast)
        forecast = np.maximum(forecast, 1e-9) * UNIT
        observed, projected = forecast[:hold.sum()], forecast[hold.sum():]
        groups = settled.x.bal_tier.to_numpy()[hold]
        actual = settled_y[hold]
        global_ratio = actual.sum(axis=0) / observed.sum(axis=0)
        for tier in range(6):
            member = groups == tier
            # Shrink each tier toward the held-out portfolio ratio with 3% pseudo-volume.
            prior = .03 * observed.sum(axis=0)
            ratio = (actual[member].sum(axis=0) + prior * global_ratio) / (observed[member].sum(axis=0) + prior)
            projected[target.x.bal_tier.to_numpy() == tier] *= ratio
        existing += projected.sum(axis=0) / len(SEEDS)
        scales.append(global_ratio.tolist())
    new_volume, arrivals, mature_arrivals = h.arrivals()
    detail = dict(users=len(target.users), user_origin_rows=len(x), origins=[str(CAL.report_date[o].date()) for o in origins],
                  last_target_end=str(CAL.report_date[origins[-1] + 30].date()), features=list(x.columns),
                  capped_existing_fen=existing.tolist(), capped_new_fen=new_volume.tolist(),
                  new_users_per_day=arrivals, mature_new_users=mature_arrivals, oob_actual_to_prediction=scales,
                  calibration_origin=str(CAL.report_date[t - 30].date()))
    return existing, new_volume, detail


def _cohort_panel(h, train):
    opening = h.a["yBalance"]
    tier = np.searchsorted([0, 500_000, 5_000_000], opening)
    cell = h.days.astype("int32") * 28 + 7 * tier + h.ledger.city[h.uid]

    def aggregate(v):
        return np.bincount(cell, weights=v, minlength=(h.cutoff + 1) * 28).reshape(-1, 28)

    flows = np.stack([aggregate(np.minimum(h.a[k], cap)) for k, cap in zip(SIDES, CAP)], axis=-1)
    expected = train[["purchase_cap_200k", "redeem_cap_500k"]].to_numpy().copy()
    expected[:, 0] -= train.share_amt
    np.testing.assert_array_equal(flows.sum(axis=1), expected)
    return flows, aggregate(opening), aggregate(None)


CAL_FEATURES = ["dow", "dom", "is_workday", "dom_from_end", "is_makeup_workday",
                "is_statutory_holiday", "holiday_day_idx", "is_pre_holiday_workday_1",
                "is_post_holiday_workday_1", "is_payday_exact", "is_quarter_end_month"]


def _cohort_block(flow, aum, count, origin, days):
    # Each block freezes all balance-sheet variables before the first forecast day.
    recent = slice(origin - 27, origin + 1)
    slow = slice(max(0, origin - 55), origin + 1)
    turnover_base = .65 * flow[recent].mean(axis=0) + .35 * flow[slow].mean(axis=0)
    exposure = np.where(np.arange(28) < 7, count[slow].mean(axis=0), aum[slow].mean(axis=0))
    last = np.where(np.arange(28) < 7, count[origin-6:origin+1].mean(axis=0),
                    aum[origin-6:origin+1].mean(axis=0))
    base = np.maximum(1e3, turnover_base * np.clip((last + 1) / (exposure + 1), .65, 1.5)[:, None] ** .45)
    c = CAL.iloc[days]
    x = {col: np.repeat(c[col].to_numpy(), 28) for col in CAL_FEATURES}
    x["late_quarter_workday"] = np.repeat((c.is_quarter_end_month & c.is_workday & c.dom.ge(10)), 28)
    x["horizon"] = np.repeat(days - origin, 28)
    x["mature"] = np.repeat(days > MATURE_ORIGIN, 28)
    for name, values in (("city", np.arange(28) % 7), ("bal_tier", np.arange(28) // 7),
                         ("log_aum", np.log1p(aum[recent].mean(axis=0))),
                         ("log_users", np.log1p(count[recent].mean(axis=0))),
                         ("exposure_ratio", last / np.maximum(exposure, 1))):
        x[name] = np.tile(values, len(days))
    for side, name in enumerate(SIDES):
        x["log_base_" + name] = np.tile(np.log(base[:, side]), len(days))
        x["turnover_" + name] = np.tile(base[:, side] / (aum[recent].mean(axis=0) + UNIT), len(days))
    return pd.DataFrame(x, dtype="float32"), np.tile(base, (len(days), 1))


def _cohort(h, train, future_days, audit, paired):
    flow, aum, count = _cohort_panel(h, train)
    frames, bases, ys, dates = [], [], [], []
    calibration_origin = h.cutoff - 30
    origins = np.arange(calibration_origin - 30, 26, -30)[::-1]
    for o in origins:
        d = np.arange(o + 1, o + 31)
        x, base = _cohort_block(flow, aum, count, o, d)
        frames.append(x)
        bases.append(base)
        ys.append(flow[d].reshape(-1, 2))
        dates.append(np.repeat(d, 28))
    x = pd.concat(frames, ignore_index=True)
    base, y, day = np.concatenate(bases), np.concatenate(ys), np.concatenate(dates)
    # Finite residual at zero, with a cell-scaled offset to stabilize tiny cells.
    offset = .5 * base + 50_000.
    residual = np.log((y + offset) / (base + offset))
    weight = np.exp2((day - h.cutoff) / 130.) * np.where(day > MATURE_ORIGIN, 1., .4)
    weight = weight[:, None] * np.clip((base / UNIT) ** .45, .25, 6.)
    xf, bf = _cohort_block(flow, aum, count, h.cutoff, future_days)
    xc, bc = _cohort_block(flow, aum, count, calibration_origin, np.arange(calibration_origin + 1, h.cutoff + 1))
    query = _stack_sides(pd.concat([xc, xf], ignore_index=True))
    logs = []
    for kind in ("xgb", "cb"):
        model = audit.fit("cohort_" + kind, kind, _stack_sides(x), residual.T.flatten().astype("float32"),
                          weight.T.flatten().astype("float32"), SEEDS[0], False, paired)
        logs.append(_predict(model, query).reshape(2, -1).T)
    estimates = np.exp(np.mean(logs, axis=0))
    combined_base = np.vstack([bc, bf])
    offset = .5 * combined_base + 50_000.
    estimates = np.maximum(1., estimates * (combined_base + offset) - offset)
    back = estimates[:len(bc)].reshape(-1, 28, 2).sum(axis=1)
    actual = flow[-30:].sum(axis=1)
    # Out-of-time smearing using only forecasts from the last fully settled origin.
    ratio = np.exp(.75 * np.median(np.log(actual / back), axis=0))
    daily = estimates[len(bc):].reshape(-1, 28, 2).sum(axis=1) * ratio
    detail = dict(cohorts=28, cohort_days=28 * len(train), training_cohort_days=len(x),
                  first_target=str(train.report_date.iloc[origins[0] + 1].date()),
                  last_target_end=str(train.report_date.iloc[origins[-1] + 30].date()),
                  calibration_origin=str(train.report_date.iloc[calibration_origin].date()),
                  daily_cohort_sums_reconciled=True, log_to_level_correction=ratio.tolist())
    return daily, detail


def _daily_shape(train, future):
    frame = pd.concat([train[list(CALENDAR_COLUMNS)], future[list(CALENDAR_COLUMNS)]], ignore_index=True)
    cal = periodic._Calendar(frame)
    capped = train[["purchase_cap_200k", "redeem_cap_500k"]].to_numpy().copy()
    capped[:, 0] -= train.share_amt
    raw = np.log(train[list(SIDES)].to_numpy(float))
    logs = np.log(capped)
    n = len(train)
    shape = periodic._eb_shape(cal, logs, len(frame), profile=0)
    shape = structural._holiday_calendar(frame, cal, logs, shape)
    premium, _ = structural._quarter_profile(frame, cal, logs - shape[:n], "profile")
    shape[:, 1] += premium
    # Role-specific raw/capped reconstruction learned strictly from the trailing history.
    log_uplift = structural._reconstruction(raw, logs, frame, cal)[n:]
    # Large users need not transact on a typical day. Pool the typical role uplift
    # with the 90-day winsorized mean excess, to retain their expected monthly contribution.
    tail = (raw - logs)[-90:]
    whale = np.exp(.5 * (log_uplift + np.minimum(tail, np.quantile(tail, .95, axis=0)).mean(axis=0)))
    daily = np.exp(shape[n:])
    return daily / daily[:30].sum(axis=0), whale, np.exp(shape[n-30:n+30])


def _level_adjustment(realized, shape):
    # Map the most recently settled population to the upcoming calendar. Reweight
    # recent days and winsorize isolated spikes after removing known day effects.
    back, ahead = shape[:30], shape[30:]
    rates = realized / back
    lo, hi = np.quantile(rates, [.15, .85], axis=0)
    center = np.average(np.clip(rates, lo, hi), axis=0, weights=np.exp2(np.arange(-29, 1) / 15.))
    return center * ahead.sum(axis=0) / realized.sum(axis=0)


def _roll_forward(train, future, daily):
    # Split integer direct/redeem totals without losing a cent to independent rounding.
    mix = train[list(components.COMPONENTS)].tail(56).sum().to_numpy(float)
    totals = np.rint(daily).astype("int64")
    bank = np.rint(totals[:, 0] * mix[1] / mix[:2].sum()).astype("int64")
    consume, tobal = np.rint(totals[:, [1]] * (mix[2:4] / mix[2:].sum())).astype("int64").T
    flows = np.column_stack([totals[:, 0] - bank, bank, consume, tobal, totals[:, 1] - consume - tobal])
    result = components._ledger(train, future, flows)
    np.testing.assert_array_equal(result.tBalance, result.yBalance + result.pred_purchase - result.pred_redeem)
    np.testing.assert_array_equal(result.pred_purchase - result.share_amt, totals[:, 0])
    np.testing.assert_array_equal(result.pred_redeem, totals[:, 1])
    np.testing.assert_array_equal(result.share_amt, np.rint(result.share_lag2_opening *
                                  result.mfd_daily_yield * result.share_weekday_factor / 10_000))
    return result


def _forecast(kind, train, future, cutoff, ledger, audit):
    t = day_index(cutoff)
    train = train.loc[train.report_date.le(cutoff)].sort_values("report_date").reset_index(drop=True)
    if not pd.DatetimeIndex(train.report_date).equals(pd.date_range(START, cutoff)):
        raise ValueError("Expected an unbroken daily prefix")
    h = ledger.through(t)
    days = np.arange(t + 1, t + 1 + max(30, len(future)))
    known = CAL.iloc[days].reset_index(drop=True)
    if not np.array_equal(known.report_date[:len(future)], future.report_date):
        raise ValueError("Forecast horizon dates do not align")
    shape, whale, exposure = _daily_shape(train, known)
    paired = pd.Timestamp(cutoff) == pd.Timestamp("2014-07-31")
    if kind == "cohort":
        micro, detail = _cohort(h, train, days, audit, paired)
        total = micro[:30].sum(axis=0)
        # Pool the joint GPU cohort shape with the longer-history exceptional-day estimate.
        mixed = (micro / total) ** .5 * shape ** .5
        shape = mixed / mixed[:30].sum(axis=0)
    else:
        existing, new, detail = _individual(kind, h, train, audit, paired)
        adjustment = _level_adjustment(h.existing_last_month(), exposure)
        total = existing * adjustment + new
        detail["settled_calendar_level_adjustment"] = adjustment.tolist()
    capped = total * shape
    np.testing.assert_allclose(capped[:30].sum(axis=0), total, rtol=1e-12)
    result = _roll_forward(train, known, capped * whale).iloc[:len(future)].copy()
    detail.update(cutoff=str(pd.Timestamp(cutoff).date()), raw_prefix_rows=len(h.uid),
                  capped_30d_fen=total.tolist(), raw_30d_fen=(capped * whale)[:30].sum(axis=0).tolist())
    result.attrs["micro"] = detail
    return result


def gpu_u1_user_horizon_xgb_cuda(train_df, future_df, cutoff_date, *, ledger, audit):
    return _forecast("xgb", train_df, future_df, cutoff_date, ledger, audit)


def gpu_u2_user_horizon_cb_gpu(train_df, future_df, cutoff_date, *, ledger, audit):
    return _forecast("cb", train_df, future_df, cutoff_date, ledger, audit)


def gpu_u3_micro_cohort_28_gpu(train_df, future_df, cutoff_date, *, ledger, audit):
    return _forecast("cohort", train_df, future_df, cutoff_date, ledger, audit)


MODELS = {f.__name__: f for f in (gpu_u1_user_horizon_xgb_cuda, gpu_u2_user_horizon_cb_gpu,
                                  gpu_u3_micro_cohort_28_gpu)}
