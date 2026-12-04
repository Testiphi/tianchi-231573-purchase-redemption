"""Target-specific nested stacking of frozen, audited, zero-future-quarter forecasts."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from . import cv
from .ensemble_round2_final import fit_rows, row_masses
from .ensemble_round3_final import objective as focus_objective, L2, KL
from .metrics import score_exp, score_lin, score_pow15, score_pow2
from .models.r3_channel_break import _ztest
from .run_phase3_ensemble import TRUTH, with_preds


P_POOL = R_CALM_POOL = tuple(f"r2_s{i}_{family}_noqend_surgical" for i, family in
                             enumerate(("eb", "tier", "city", "sarimax", "gam", "comp"), 1))
R_BREAK_POOL = ("r3_b4_eb_additive_cat4_hybrid", "r3_b1_7channel_cusum_ledger",
                "r3_a2_surgical_w35_pow15_break", "r3_c1_sarimax_cat4_break_pow15",
                "r3_b2_tier_x_channel_break", "r3_b3_city_x_consume_break")
LEAVES = P_POOL + R_BREAK_POOL
FAMILIES = ("EB", "tier", "city", "SARIMAX", "GAM", "components")
FAMILY = dict(zip(LEAVES, (*FAMILIES, "EB", "components", "tier", "SARIMAX", "tier", "city")))
GROUPS = np.equal.outer(FAMILIES, [FAMILY[n] for n in LEAVES]).astype(float)
M1, M2, M3, M4, M5 = NAMES = (
    "R4_M1_asym_lofo_full_cat4R", "R4_M2_asym_drain_hedged_70R_cn",
    "R4_M3_asym_drain_hedged_60R_cn", "R4_M4_asym_steepP_drain_70R_cn",
    "R4_M5_asym_causal_capacity_gated_cn")
NORMAL, EVENT = .30, .35
P_FIELDS = ("total_purchase_amt", "purchase_bal_amt", "purchase_bank_amt")
R_FIELDS = ("category4", "consume_amt")
FIELDS = [*P_FIELDS, *R_FIELDS]
CAPS = dict(zip(FIELDS, (20_000_000, 20_000_000, 20_000_000, 1_000_000, 1_000_000)))
DAY = pd.Timedelta(days=1)


def ledger_at_origin(rows, cutoff):
    """Accept a history already bounded by cutoff. Units are integer fen."""
    key = lambda date: int(date.strftime("%Y%m%d"))
    end, before = key(cutoff), key(cutoff-14*DAY)
    if rows.report_date.max() != end:
        raise ValueError("Ledger prefix does not end at the origin")
    raw = rows.groupby("report_date", sort=True)[FIELDS].sum()
    capped = rows[FIELDS].clip(upper=pd.Series(CAPS), axis=1).groupby(rows.report_date).sum()
    dates = pd.date_range(end=cutoff, periods=98).strftime("%Y%m%d").astype(int)
    values = pd.concat([raw, capped.add_prefix("cap_")], axis=1).loc[dates]
    z7, z14, mean, se, weeks = _ztest(values.to_numpy(dtype=float))
    # Confirm a sustained upward shift in the target AND its funding/retail witnesses.
    signals = pd.DataFrame(dict(channel=FIELDS, z7=z7[:5], z14=z14[:5], capped_z7=z7[5:],
                                reference_mean_fen=mean[:5], reference_week_se_fen=se[:5],
                                baseline_weeks=weeks, per_user_cap_fen=list(CAPS.values())))
    confirmed = signals.set_index("channel")[["z7", "z14", "capped_z7"]].min(axis=1).ge(3.)
    late = rows[rows.report_date.gt(before)]
    cohort = late.loc[late.category4.ge(1_000_000), "user_id"].unique()
    def balances(day):
        return rows.loc[rows.report_date.eq(day)].set_index("user_id").tBalance.reindex(cohort)
    opening, closing = balances(before), balances(end)
    retained = int(closing.fillna(0).ge(1_000_000).sum())
    flows = late.loc[late.user_id.isin(cohort)]
    capacity = dict(cohort_users=len(cohort), users_bal_ge_10k=retained,
                    missing_open_users=int(opening.isna().sum()), missing_close_users=int(closing.isna().sum()),
                    opening_bal_fen=int(opening.sum()), closing_bal_fen=int(closing.sum()),
                    frac_ge_10k=retained/len(cohort) if len(cohort) else 0.,
                    remaining_bal_ratio=float(closing.sum()/opening.sum()) if opening.sum() else None,
                    cohort_purchase_fen=int(flows.total_purchase_amt.sum()),
                    cohort_redeem_fen=int(flows.total_redeem_amt.sum()),
                    purchase_break_gate=float(confirmed.loc[list(P_FIELDS)].all()),
                    redeem_break_gate=float(confirmed.loc[list(R_FIELDS)].all()),
                    history_end=end, reference_start=int(dates[0]), reference_end=before,
                    history_rows=len(rows))
    return signals.assign(**capacity), capacity


def ledger_evidence(path):
    data = pd.read_csv(path, usecols=["report_date", "user_id", "tBalance", "total_redeem_amt", *FIELDS],
                       engine="pyarrow").sort_values("report_date", kind="stable", ignore_index=True)
    if data.duplicated(["report_date", "user_id"]).any():
        raise ValueError("Expected one ledger row per user and day")
    dates = data.report_date.to_numpy()
    records, capacities, cache = [], {}, {}
    for fold in (*cv.CV5_FOLDS, *cv.CV10_FOLDS, cv.TEST_SPLIT):
        cutoff = fold.cutoff_date
        if cutoff not in cache:
            bounds = np.searchsorted(dates, [int((cutoff-97*DAY).strftime("%Y%m%d")),
                                             int((cutoff+DAY).strftime("%Y%m%d"))])
            cache[cutoff] = ledger_at_origin(data.iloc[bounds[0]:bounds[1]], cutoff)
        signal, cap = cache[cutoff]
        records.append(signal.assign(fold=fold.name, cutoff_date=cutoff))
        capacities[fold.name] = cap
    profiles = pd.read_csv(path.with_name("user_profile_table.csv"),usecols=["user_id","city"])
    evidence = september_evidence(data.loc[data.report_date.le(20140831)],profiles)
    return pd.concat(records, ignore_index=True), capacities, evidence


def september_evidence(rows, profiles):
    late = rows[rows.report_date.between(20140818, 20140831)]
    ids = late.loc[late.category4.ge(1_000_000), "user_id"].unique()
    periods = {}
    for start, end in ((20140715,20140731),(20140801,20140817),(20140818,20140824),
                       (20140825,20140831),(20140818,20140831)):
        block = rows[rows.report_date.between(start,end)]
        mask = block.user_id.isin(ids)
        scale = block.report_date.nunique()*1e6
        periods[f"{start}-{end}"] = {n: float(v/scale) for n,v in {
            **block[[*FIELDS, "total_redeem_amt"]].sum().to_dict(),
            "big_P":block.loc[mask,"total_purchase_amt"].sum(), "big_R":block.loc[mask,"total_redeem_amt"].sum(),
            "other_P":block.loc[~mask,"total_purchase_amt"].sum()}.items()}
    # First qualifying day within August, the lookback used in the original cohort audit.
    big = rows[rows.report_date.ge(20140801) & rows.category4.ge(500_000)]
    firsts = big.loc[big.groupby("user_id").report_date.idxmin()]
    newcomers = firsts.groupby("report_date").category4.agg(["size","sum"]).loc[20140818:20140831]
    daily = rows.groupby("report_date")[list(R_FIELDS)].sum()
    base, last = daily.loc[20140501:20140817], daily.loc[20140825:20140831]
    raw_z = (last.mean()-base.mean())/(base.std(ddof=1)/np.sqrt(7.))
    block = rows.loc[rows.report_date.between(20140501,20140831),["user_id","report_date","category4"]]
    city = block.user_id.map(profiles.set_index("user_id").city)
    if city.isna().any():
        raise ValueError("Unmapped historical city")
    city_daily = block.groupby([block.report_date,city]).category4.sum().unstack(fill_value=0)
    cities = pd.DataFrame(dict(reference=city_daily.loc[:20140817].mean()/1e6,
                               late7=city_daily.loc[20140825:].mean()/1e6))
    return dict(period_means_10k_CNY=periods, raw_aug_z7=raw_z.to_dict(),
                city_count_up=int((cities.late7>cities.reference).sum()),
                city_cat4={str(k):v for k,v in cities.to_dict("index").items()},
                first_5k_in_month={str(d): dict(users=int(v["size"]), amount_fen=int(v["sum"]))
                                    for d,v in newcomers.iterrows()})


PENALTY_GRID = (1/16., 1/4., 1., 4., 16.)


def reward(errors, sharp):
    if sharp:
        return 15.*(score_exp(errors)+score_pow2(errors))
    return 30.*(.50*score_pow15(errors)+.25*score_lin(errors)+.25*score_exp(errors))


def objective(w, design, mass, prior, sharp, scale):
    # The previous round's focus objective already includes one unit of both penalties.
    log_ratio = np.log((w+1e-12)/(prior+1e-12))
    penalty = L2*np.sum((w-prior)**2) + KL*((w+1e-12) @ log_ratio)
    gradient = 2.*L2*(w-prior) + KL*(log_ratio+1.)
    if not sharp:
        value, grad = focus_objective(w,design,mass,prior)
        return value+(scale-1.)*penalty, grad+(scale-1.)*gradient
    residual = design @ w - 1.
    e = abs(residual)
    slope = 150.*(6.*np.exp(-6.*e)/(1.-np.exp(-1.8)) + 2.*np.maximum(1.-e/.3,0.)/.3)
    grad = (mass*(e<.3)*slope*np.sign(residual)) @ design
    return -mass@reward(e,True) + scale*penalty, grad+scale*gradient


def fit_track(train, x, target, pool, sharp, scale):
    idx = [LEAVES.index(n) for n in pool]
    groups = GROUPS[:,idx]
    groups = groups[groups.any(axis=1)]
    mass = row_masses(train, recency=False)
    design = x[:,idx,target]/train[[TRUTH[target]]].to_numpy()
    n = len(pool)
    prior = np.full(n, 1./n)
    # Equal family mass is feasible even where the tier family has two leaves.
    interior = (1./groups.sum(axis=1)) @ groups / len(groups)
    constraints = [
        dict(type="eq", fun=lambda w: w.sum()-1., jac=lambda w: np.ones(n)),
        dict(type="ineq", fun=lambda w: NORMAL-groups@w, jac=lambda w: -groups)]
    favorite = reward(abs(design-1.),sharp).T @ mass
    starts = [interior, .91*interior+.09*np.eye(n)[favorite.argmax()]]
    solutions = []
    for start in starts:
        opt = minimize(objective, start, args=(design,mass,prior,sharp,scale), jac=True, method="SLSQP",
                       bounds=[(0.,NORMAL)]*n, constraints=constraints,
                       options=dict(ftol=1e-8,maxiter=400))
        if opt.success and (groups @ opt.x).max() < NORMAL+1e-8:
            solutions.append(opt)
    if not solutions:
        raise RuntimeError("No feasible converged inner fit")
    w = min(solutions,key=lambda s:s.fun).x
    w = np.maximum(w,0.)
    w /= w.sum()
    group_mass = groups @ w
    active = group_mass > NORMAL-1e-13
    if active.any():
        correction = ((group_mass[active]-NORMAL+1e-13)/(group_mass-groups@interior)[active]).max()
        w += correction*(interior-w)
    weights = np.zeros(len(LEAVES))
    weights[idx] = w
    return weights


def nested_track(frame, inputs, keep, target, pool, sharp, cache):
    """Select penalty only on inner held-out origins, purging their overlapping neighbors again."""
    train = frame[frame.fold.isin(keep)]
    def fitted(names, scale):
        key = (tuple(names),target,pool,sharp,scale)
        if key not in cache:
            mask = frame.fold.isin(names)
            cache[key] = fit_track(frame.loc[mask],inputs[mask],target,pool,sharp,scale)
        return cache[key]
    folds, scores = {}, []
    for name,validation in train.groupby("fold",sort=False):
        _, allowed, purged = fit_rows(train,validation.report_date,False)
        folds[name] = dict(train_folds=allowed,purged_folds=purged)
        design = inputs[frame.fold.eq(name),:,target]/validation[[TRUTH[target]]].to_numpy()
        scores.append([reward(abs(design@fitted(allowed,scale)-1.),sharp).mean() for scale in PENALTY_GRID])
    means = np.mean(scores,axis=0)
    chosen = PENALTY_GRID[int(np.argmax(means))]
    return fitted(keep,chosen), dict(scale=chosen,mean_inner_scores=means.tolist(),validation=folds)


def specialist(weights, names, share=.20):
    if not names:
        return weights
    destination = np.zeros_like(weights)
    destination[[LEAVES.index(n) for n in names]] = 1./len(names)
    current, change = GROUPS @ weights, GROUPS @ (destination-weights)
    up = change > 1e-14
    alpha = min(share, ((EVENT-1e-13-current[up])/change[up]).min()) if up.any() else share
    return weights + alpha*(destination-weights)


def routes(cal):
    p = cal.is_statutory_holiday | cal.is_pre_holiday_workday_1 | cal.is_pre_holiday_workday_2
    r = np.select([cal.is_makeup_sun | cal.is_pre_long_holiday_1, cal.is_statutory_holiday],
                  ["accounting","holiday"], default="base")
    return p.to_numpy(), r


def tracks_for_day(base, share, route_p, route_r, steep):
    p, sharp, br, calm = base
    p = specialist(sharp if steep else p, (P_POOL[3],) if route_p else ())
    specialists = {"base": ((),()), "holiday": ((R_BREAK_POOL[3],R_BREAK_POOL[0]),(P_POOL[3],)),
                   "accounting": ((R_BREAK_POOL[1],R_BREAK_POOL[0],R_BREAK_POOL[4]),(P_POOL[1],P_POOL[5]))}
    br_names, calm_names = specialists[route_r]
    r = share*specialist(br,br_names) + (1.-share)*specialist(calm,calm_names)
    return np.column_stack([p,r])


def check_weights(w, caps):
    if (not np.isfinite(w).all() or np.any(w < 0) or np.any(w > caps) or np.any(GROUPS@w > caps)
            or not np.allclose(w.sum(axis=0), 1., atol=1e-12, rtol=0) or w[len(P_POOL):,0].any()):
        raise ValueError("Invalid target pool, family mass or effective weight")


def evaluate(frames, inputs, calendar, capacities):
    paths, audit = {n:{} for n in NAMES}, {}
    cache = {"cv5":{}, "cv10":{}}
    for suite, frame in frames.items():
        source = "cv5" if suite == "sep" else suite
        origins = frame.groupby("fold",sort=False).indices if suite != "sep" else {"test_201409":np.arange(len(frame))}
        buffers = {n:np.full((len(frame),2), np.nan) for n in NAMES}
        audit[suite] = {}
        for fold, ix in origins.items():
            dates = frame.report_date.iloc[ix]
            inner = frames[source]
            mask, keep, purge = fit_rows(inner, dates, source == "cv5")
            expected = {n for n,g in inner.groupby("fold")
                        if g.report_date.max() < dates.min() or g.report_date.min() > dates.max()}
            if source == "cv5":
                expected.discard("m201406")
            if set(keep) != expected:
                raise ValueError("Inner fold or horizon overlap")
            fits = [nested_track(inner,inputs[source],keep,t,pool,sharp,cache[source])
                    for t,pool,sharp in ((0,P_POOL,False),(0,P_POOL,True),
                                         (1,R_BREAK_POOL,False),(1,R_CALM_POOL,False))]
            base = [weights for weights,_ in fits]
            cap = capacities[fold]
            shares = dict(zip(NAMES,(1.,.70,.60,.70,cap["frac_ge_10k"])))
            p_routes, r_routes = routes(calendar.loc[dates])
            record = dict(inner_suite=source, train_folds=keep, purged_folds=purge, inner_rows=int(mask.sum()),
                          inner_selection=dict(zip(("P_focus","P_steep","R_break","R_calm"),[r for _,r in fits])),
                          w_break=shares, ledger=cap, schedules={})
            audit[suite][fold] = record
            for p_route,r_route in sorted(set(zip(p_routes.tolist(),r_routes.tolist()))):
                selected = (p_routes==p_route) & (r_routes==r_route)
                rows = ix[selected]
                group = dict(dates=dates.iloc[np.flatnonzero(selected)].dt.strftime("%Y-%m-%d").tolist(),
                             purchase_route=bool(p_route), redeem_route=r_route, weights={})
                record["schedules"][f"{int(p_route)}_{r_route}"] = group
                for name,share in shares.items():
                    p_event = p_route and name != M1
                    r_event = r_route if name != M1 else "base"
                    w = tracks_for_day(base,share,p_event,r_event,name == M4)
                    check_weights(w,np.array([EVENT if p_event else NORMAL, EVENT if r_event != "base" else NORMAL]))
                    np.testing.assert_allclose(w[len(P_POOL):,1].sum(), share, atol=1e-12,rtol=0)
                    buffers[name][rows] = (inputs[suite][rows]*w).sum(axis=1)
                    group["weights"][name] = w.tolist()
        for name, values in buffers.items():
            paths[name][suite] = with_preds(frame,values)
    return paths, audit
