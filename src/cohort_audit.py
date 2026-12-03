"""User vintages, recurring dates, profile heterogeneity and macro covariation."""

import numpy as np
import pandas as pd

from audit_common import DIRECT, DOW, MATURE, TURN, P, R, rows
from calendar_audit import factors, local_trends, residuals

TENURE_BINS = ["first_day", "days_1_7", "days_8_30", "over_30"]


def arrivals(b, d, first, report):
    age = (b.report_date - b.user_id.map(first)).dt.days
    tier = pd.cut(age, [-1, 0, 7, 30, np.inf], labels=TENURE_BINS)
    flow = b.groupby(["report_date", tier.rename("tenure")], observed=True)[[P, R]].sum()
    fractions, summary = [], []
    for col in [P, R]:
        wide = flow[col].unstack(fill_value=0).reindex(columns=TENURE_BINS, fill_value=0)
        assert (wide.sum(axis=1) == d[col]).all()
        pct = wide.div(d[col], axis=0) * 100
        fractions.extend(rows(pct.rename_axis("date").reset_index().assign(target=col)))
        for name, part in [("Full", wide), ("Mar–Aug", wide.loc[MATURE:])]:
            for t in TENURE_BINS:
                summary.append(
                    dict(
                        period=name,
                        target=col,
                        tenure=t,
                        pooled_pct=100 * part[t].sum() / d.loc[part.index, col].sum(),
                        mean_daily_pct=pct.loc[part.index, t].mean(),
                    )
                )
    mon = d.new_users.groupby(d.index.strftime("%Y-%m")).sum().rename_axis("month").reset_index()
    m = d.loc[MATURE:]
    week = m.new_users.groupby(m.index.to_period("W-SUN"))
    weekly = pd.DataFrame(
        {
            "start": week.apply(lambda s: s.index.min()),
            "end": week.apply(lambda s: s.index.max()),
            "observed_days": week.size(),
            "new_users": week.sum(),
        }
    ).reset_index(drop=True)
    report.write(
        "## 6. User cohorts, recurring dates and macro drivers",
        "Tenure starts on the first observed ledger date. Accounts already funded on July 1 enter that "
        "day's arrival count. Purchase includes interest in every tenure denominator.",
    )
    report.table(pd.DataFrame(summary))
    report.table(
        weekly,
        details="Monday–Sunday new arrivals, clipped to March 1 – August 31 (monthly arrivals in section 2)",
    )
    return dict(
        monthly_arrivals=rows(mon),
        weekly_arrivals=rows(weekly),
        tenure_shares=summary,
        daily_tenure_pct=fractions,
    )


def schedule_pairs(positive, driver):
    # Unique (user, day-of-month, month) follows from the verified unique user-days.
    return positive.groupby(["user_id", "dom"])[driver].agg(["size", "sum"]).query("size >= 4")


def schedule_audit(b, d, normal, report):
    m = b.loc[b.report_date.ge(MATURE), ["user_id", "report_date", P, DIRECT, R]].copy()
    m["dom"] = m.report_date.dt.day
    hold = pd.date_range("2014-08-01", "2014-08-31", name="date")
    history = d.loc[MATURE:"2014-07-31"]
    stats, daily, test, pair_lists = [], [], [], {}
    for driver, target in [(DIRECT, P), (R, R)]:
        pos = m[m[driver].gt(0)]
        pairs = schedule_pairs(pos, driver)
        ids = pairs.index.get_level_values("user_id").unique()
        keys = pd.MultiIndex.from_frame(m[["user_id", "dom"]])
        selected = keys.isin(pairs.index) & m[driver].gt(0)
        all_member = m.user_id.isin(ids)
        sums = pd.DataFrame({"target_fen": d.loc[MATURE:, target]})
        for label, mask, col in [
            ("member_any_date_fen", all_member, target),
            ("scheduled_target_fen", selected, target),
            ("scheduled_driver_fen", selected, driver),
        ]:
            sums[label] = (
                m.loc[mask].groupby("report_date")[col].sum().reindex(sums.index, fill_value=0)
            )
            sums[label.replace("_fen", "_pct")] = sums[label] / sums.target_fen * 100
        daily.extend(rows(sums.reset_index().assign(target=target)))
        train_pairs = schedule_pairs(pos[pos.report_date < hold[0]], driver)
        # Empirical expected transaction per occurrence, counting zero on an available but inactive DOM.
        opportunities = history.index.day.value_counts()
        expected = train_pairs["sum"].groupby(level="dom").sum().div(opportunities).fillna(0)
        signal = pd.Series(hold.day.map(expected).fillna(0), index=hold)
        # Fix the level and DOW factors at July 31; August actuals only enter evaluation.
        normal_hist = history.loc[normal.loc[history.index], target]
        recent = normal_hist[normal_hist.index >= "2014-07-04"]
        trend = local_trends(history[[target]], normal.loc[history.index])["trailing28"]
        ratio = history[[target]] / trend
        dow = factors(ratio, normal)[target]
        scale = (recent / recent.index.weekday.map(dow)).median()
        base = pd.Series(hold.weekday.map(dow) * scale, index=hold)
        # Center the extra term against the fitting window's schedule exposure on each weekday.
        past_signal = pd.Series(history.index.day.map(expected).fillna(0), index=history.index)
        adjustment = signal - hold.weekday.map(past_signal.groupby(history.index.weekday).mean())
        actual = d.loc[hold, target]
        resid = actual - base
        mae_base = (base - actual).abs().mean()
        mae_adjusted = (base + adjustment - actual).abs().mean()
        stats.append(
            dict(
                target=target,
                driver=driver,
                recurring_users=len(ids),
                recurring_pairs=len(pairs),
                users_with_positive_driver=pos.user_id.nunique(),
                train_users=train_pairs.index.get_level_values(0).nunique(),
                train_pairs=len(train_pairs),
                members_all_dates_pct=100 * sums.member_any_date_fen.sum() / sums.target_fen.sum(),
                on_schedule_target_pct=100 * sums.scheduled_target_fen.sum() / sums.target_fen.sum(),
                on_schedule_driver_pct=100 * sums.scheduled_driver_fen.sum() / sums.target_fen.sum(),
                mean_daily_scheduled_pct=sums.scheduled_target_pct.mean(),
                aug_schedule_residual_r=adjustment.corr(resid),
                aug_days=len(hold),
                aug_baseline_MAE_fen=mae_base,
                aug_with_schedule_MAE_fen=mae_adjusted,
                aug_baseline_WAPE_pct=100 * mae_base / actual.mean(),
                aug_with_schedule_WAPE_pct=100 * mae_adjusted / actual.mean(),
            )
        )
        pair_lists[target] = rows(
            pairs.rename(columns={"size": "positive_months", "sum": "amount_fen"}).reset_index()
        )
        test.extend(
            rows(
                pd.DataFrame(
                    {
                        "baseline_fen": base,
                        "schedule_fen": signal,
                        "adjustment_fen": adjustment,
                        "actual_fen": actual,
                        "baseline_residual_fen": resid,
                    }
                )
                .rename_axis("date")
                .reset_index()
                .assign(target=target)
            )
        )
    tab = pd.DataFrame(stats)
    report.write(
        "### Recurring user schedules",
        "A user/DOM pair qualifies after positive direct purchases or redemptions in four distinct months. "
        "Member share counts all flows from qualifying users. Scheduled share counts only their qualifying dates "
        "with a positive driver. The direct-only percentage excludes interest from the numerator. JSON contains "
        "the qualifying user IDs, DOMs and daily fractions.",
    )
    report.table(
        tab[
            [
                "target",
                "recurring_users",
                "recurring_pairs",
                "members_all_dates_pct",
                "on_schedule_target_pct",
                "on_schedule_driver_pct",
                "mean_daily_scheduled_pct",
            ]
        ]
    )
    report.write(
        "August holdout freezes membership, amounts and weekday factors on July 31. March–July pair amounts "
        "are divided by the number of calendar occurrences of that DOM. The baseline uses trailing-trend weekday "
        "factors and July's last 28 days of weekday-adjusted levels. Add the expected schedule minus its historical "
        "weekday average. Pearson r compares that increment with the actual baseline residual."
    )
    report.table(
        tab[
            [
                "target",
                "train_users",
                "train_pairs",
                "aug_schedule_residual_r",
                "aug_baseline_WAPE_pct",
                "aug_with_schedule_WAPE_pct",
            ]
        ]
    )
    return dict(summary=stats, qualifying_pairs=pair_lists, daily=daily, august_holdout=test)


def demographics(b, d, profile, normal, report):
    m = b.loc[b.report_date.ge(MATURE), ["user_id", "report_date", P, R]]
    p = profile.set_index("user_id").copy()
    counts = p.city.value_counts().sort_values(ascending=False)
    bands = {}
    for name, cities in zip(
        ["larger", "middle", "smaller"], np.array_split(counts.index.to_numpy(), 3)
    ):
        bands.update(dict.fromkeys(cities, name))
    p["city_sample_size"] = p.city.map(bands)
    summary, patterns, month_diffs = [], [], []
    for field in ["sex", "city", "city_sample_size", "constellation"]:
        values = m.user_id.map(p[field])
        sums = m.groupby(["report_date", values.rename("group")], observed=True)[[P, R]].sum()
        for group in sums.index.get_level_values("group").unique():
            part = sums.xs(group, level="group").reindex(d.loc[MATURE:].index, fill_value=0)
            clean = normal.loc[part.index]
            rel = part / local_trends(part, clean)["center29"]
            dow = factors(rel, normal)
            adjusted = residuals(rel.loc[clean], dow)
            dom = adjusted.groupby(adjusted.index.day).median()
            for col in [P, R]:
                weekends = rel.loc[clean & (part.index.weekday >= 5), col].median()
                weekdays = rel.loc[clean & (part.index.weekday < 5), col].median()
                w = weekends / weekdays
                payday = adjusted.index.day.isin([1, 10, 15, 20, 25]) | adjusted.index.is_month_end
                payday_ratio = adjusted.loc[payday, col].median() / adjusted.loc[~payday, col].median()
                monthly = part[col].groupby(part.index.strftime("%Y-%m")).mean()
                growth = 100 * (monthly.iloc[-1] / monthly.iloc[-2] - 1)
                summary.append(
                    dict(
                        field=field,
                        group=str(group),
                        target=col,
                        profile_users=int(p[field].eq(group).sum()),
                        weekend_over_weekday=w,
                        payday_over_other=payday_ratio,
                        aug_vs_jul_pct=growth,
                        aug_vs_mar_pct=100 * (monthly.iloc[-1] / monthly.iloc[0] - 1),
                    )
                )
                for kind, series in [("DOW", dow[col]), ("DOM", dom[col])]:
                    patterns.extend(
                        dict(
                            field=field,
                            group=str(group),
                            target=col,
                            axis=kind,
                            position=DOW[key] if kind == "DOW" else str(key),
                            factor=value,
                        )
                        for key, value in series.items()
                    )
                for month, sub in rel.loc[clean, col].groupby(rel.loc[clean].index.strftime("%Y-%m")):
                    sub_dom = adjusted.loc[sub.index, col]
                    on_pay = sub_dom.index.day.isin([1, 10, 15, 20, 25]) | sub_dom.index.is_month_end
                    month_diffs.append(
                        dict(
                            field=field,
                            group=str(group),
                            target=col,
                            month=month,
                            weekend_over_weekday=sub[sub.index.weekday >= 5].median()
                            / sub[sub.index.weekday < 5].median(),
                            payday_over_other=sub_dom[on_pay].median() / sub_dom[~on_pay].median(),
                            mean_fen=monthly.loc[month],
                        )
                    )
    tab = pd.DataFrame(summary)
    report.write(
        "### Profile differences",
        "The city identifiers are anonymized. City groups below pool the upper, middle and lower thirds of "
        "city codes ranked by profile sample size. Official economic tiers cannot be recovered from this table. "
        "Weekend/weekday compares detrended medians; payday/other also removes DOW. Growth compares mean "
        "daily volume. These are descriptive cohort differences; city size, tenure and balances can confound them.",
    )
    for f in ["sex", "city_sample_size", "city", "constellation"]:
        report.table(
            tab[tab.field.eq(f)].drop(columns="field"),
            details=f"{f} · calendar effects and recent growth",
        )
    diffs = []
    month_stats = pd.DataFrame(month_diffs)
    for field, a, b_group in [("sex", "1", "0"), ("city_sample_size", "smaller", "larger")]:
        for target in [P, R]:
            sel = tab[tab.field.eq(field) & tab.target.eq(target)].set_index("group")
            msel = month_stats[month_stats.field.eq(field) & month_stats.target.eq(target)]
            for metric in ["weekend_over_weekday", "payday_over_other", "aug_vs_jul_pct"]:
                delta = sel.at[a, metric] - sel.at[b_group, metric]
                same_sign = None
                n = None
                if metric != "aug_vs_jul_pct":
                    wide = msel.pivot(index="month", columns="group", values=metric)
                    same_sign = int(((wide[a] - wide[b_group]) * delta > 0).sum())
                    n = len(wide)
                diffs.append(
                    dict(
                        field=field,
                        comparison=a + " minus " + b_group,
                        target=target,
                        metric=metric,
                        difference=delta,
                        months_with_same_sign=same_sign,
                        months_checked=n,
                    )
                )
    report.table(
        pd.DataFrame(diffs), details="Cohort differences and sign consistency across six months"
    )
    sex = tab[(tab.field == "sex") & (tab.target == P)].set_index("group")
    cities = tab[(tab.field == "city_sample_size") & (tab.target == P)]
    report.write(
        f"Weekend purchase intensity is similar across the two sex codes "
        f"({sex.at['0', 'weekend_over_weekday']:.2f}× and {sex.at['1', 'weekend_over_weekday']:.2f}× their weekday levels). "
        f"August purchase growth spans {cities.aug_vs_jul_pct.min():+.1f}% to {cities.aug_vs_jul_pct.max():+.1f}% "
        "across the three city sample-size groups. The sign-consistency table shows how often calendar "
        "differences recur in the individual months."
    )
    return dict(
        summary=summary,
        factors=patterns,
        monthly=month_diffs,
        differences=diffs,
        city_sample_size_mapping={str(k): str(v) for k, v in bands.items()},
    )


def macro(d, report):
    rates = [c for c in d if c.startswith(("mfd_", "Interest_"))]
    targets = [P, R, "net_flow", *TURN]
    stats = []
    for view in ["observed_quotes", "carry_forward", "weekly_change"]:
        exposures = d[rates] if view == "observed_quotes" else d[rates].ffill()
        outcomes = d[targets]
        if view == "weekly_change":
            exposures, outcomes = exposures.diff(7), outcomes.diff(7)
        for lag in [0, 1, 7, 14, 30]:
            x = exposures.shift(lag).loc[MATURE:]
            for target in targets:
                y = outcomes.loc[MATURE:, target]
                cor = x.corrwith(y)
                n = x.notna().mul(y.notna(), axis=0).sum()
                stats.extend(
                    dict(view=view, target=target, macro=col, lag_days=lag, n=int(n[col]), r=cor[col])
                    for col in rates
                )
    tab = pd.DataFrame(stats)
    report.write(
        "### Macro correlations",
        "Pearson r pairs the target on t with the macro quote on t−lag (calendar days), across March–August. "
        "The main table uses observed quotes only, with pairwise deletion. JSON also gives past-only "
        "forward-filled quotes and seven-day changes of both series on the forward-filled calendar. "
        "Serial correlation, calendar effects and trends limit causal interpretation.",
    )
    core = tab[tab.view.eq("observed_quotes")].copy()
    core["magnitude"] = core.r.abs()
    strongest = core.sort_values("magnitude", ascending=False).drop_duplicates("target")
    report.table(strongest[["target", "macro", "lag_days", "n", "r"]])
    for targ in [[P, R, "net_flow"], list(TURN)]:
        group = core[core.target.isin(targ)]
        wide = group.pivot(index=["macro", "lag_days"], columns="target", values="r")[targ]
        wide["paired days"] = group.groupby(["macro", "lag_days"]).n.min()
        report.table(
            wide.reset_index(), details="All observed-quote lag correlations · " + ", ".join(targ)
        )
    return rows(tab)


def analyze(b, d, profile, first, cal, report):
    normal = ~(cal.is_makeup | cal.is_holiday)
    return dict(
        arrivals=arrivals(b, d, first, report),
        recurring=schedule_audit(b, d, normal, report),
        demographics=demographics(b, d, profile, normal, report),
        macro=macro(d, report),
    )
