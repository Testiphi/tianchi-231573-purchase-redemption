"""Official work calendar, detrending, weekday/day-of-month factors and event anatomy."""

import numpy as np
import pandas as pd

from audit_common import (
    CONSUME,
    DAYS,
    DIRECT,
    DOW,
    FLOWS,
    MATURE,
    REGIMES,
    SHORT,
    TOCARD,
    P,
    R,
    rows,
)

# Name, first and last holiday, makeup workdays, inclusive reporting window.
EVENTS = [
    ("Mid-Autumn 2013", "2013-09-19", "2013-09-21", ["2013-09-22"], "2013-09-17", "2013-09-30"),
    (
        "National Day 2013",
        "2013-10-01",
        "2013-10-07",
        ["2013-09-29", "2013-10-12"],
        "2013-09-28",
        "2013-10-13",
    ),
    ("New Year 2014", "2014-01-01", "2014-01-01", [], "2013-12-30", "2014-01-04"),
    (
        "Spring Festival",
        "2014-01-31",
        "2014-02-06",
        ["2014-01-26", "2014-02-08"],
        "2014-01-25",
        "2014-02-09",
    ),
    ("Qingming", "2014-04-05", "2014-04-07", [], "2014-04-03", "2014-04-10"),
    ("Labor Day", "2014-05-01", "2014-05-03", ["2014-05-04"], "2014-04-29", "2014-05-06"),
    ("Dragon Boat", "2014-05-31", "2014-06-02", [], "2014-05-29", "2014-06-05"),
    ("Mid-Autumn 2014", "2014-09-06", "2014-09-08", [], "2014-09-04", "2014-09-11"),
    ("National Day 2014", "2014-10-01", "2014-10-07", ["2014-09-28"], "2014-09-27", "2014-09-30"),
]
ANATOMY = [P, R, DIRECT, CONSUME, TOCARD]


def statutory_calendar():
    index = pd.date_range(DAYS[0], "2014-09-30", name="date")
    cal = pd.DataFrame(
        {
            "dow": [DOW[x] for x in index.weekday],
            "is_holiday": False,
            "is_makeup": False,
            "event_window": "",
            "holiday_tag": "",
        },
        index=index,
    )
    for event, start, end, makeups, win_start, win_end in EVENTS:
        start, end = pd.Timestamp(start), pd.Timestamp(end)
        for date in cal.loc[win_start:win_end].index:
            cal.loc[date, "event_window"] += event + " / "
            relative = (date - start).days
            after = (date - end).days
            tags = []
            if start <= date <= end:
                tags.append(f"holiday {relative + 1}")
                cal.loc[date, "is_holiday"] = True
            if relative in (-2, -1):
                tags.append(f"pre {relative}")
            if after in (1, 2, 3):
                tags.append(f"post +{after}")
            if date.strftime("%Y-%m-%d") in makeups:
                cal.loc[date, "is_makeup"] = True
                tags.append("makeup")
            if tags:
                cal.loc[date, "holiday_tag"] += event + " " + ", ".join(tags) + " / "
    for col in ["holiday_tag", "event_window"]:
        cal[col] = cal[col].str.removesuffix(" / ")
    cal["is_workday"] = (~cal.is_holiday & (cal.index.weekday < 5)) | cal.is_makeup
    cal["holiday_tag"] = cal.holiday_tag.mask(
        cal.holiday_tag.eq(""), np.where(cal.is_workday, "ordinary workday", "ordinary weekend")
    )
    return cal


def local_trends(x, normal):
    clean = x.where(normal, axis=0)
    return {
        "center29": clean.rolling(29, center=True, min_periods=7).median().replace(0, np.nan),
        "trailing28": clean.shift().rolling(28, min_periods=7).median().replace(0, np.nan),
    }


def factors(ratios, normal):
    clean = ratios.loc[normal.reindex(ratios.index)]
    return clean.groupby(clean.index.weekday).median().reindex(range(7))


def residuals(ratios, f):
    aligned = f.reindex(ratios.index.weekday).set_axis(ratios.index)
    return ratios / aligned


def analyze(d, report):
    cal = statutory_calendar()
    normal = ~(cal.is_holiday | cal.is_makeup)
    trends = local_trends(d[FLOWS], normal.loc[DAYS])
    dow_rows, dom_rows, pay_rows, event_rows = [], [], [], []
    windows = {**REGIMES, "Full": (DAYS[0], DAYS[-1])}
    for method, trend in trends.items():
        ratios = d[FLOWS] / trend
        fitted = {}
        for period, (start, end) in windows.items():
            v = ratios.loc[start:end]
            f = factors(v, normal)
            fitted[period] = f
            regular = v[normal.loc[v.index]]
            counts = regular.groupby(regular.index.weekday).count()
            for weekday in range(7):
                for col in FLOWS:
                    dow_rows.append(
                        dict(
                            method=method,
                            period=period,
                            dow=DOW[weekday],
                            metric=col,
                            n=int(counts.loc[weekday, col]),
                            factor=f.loc[weekday, col],
                        )
                    )
            if period not in ("Mar–Aug", "Full"):
                continue
            res = residuals(regular, f)
            for index_name, groups, lookup in [
                ("DOM", res.index.day, range(1, 32)),
                ("month_end", res.index.day - res.index.days_in_month - 1, range(-1, -6, -1)),
            ]:
                for value in lookup:
                    part = res[groups == value]
                    for col in FLOWS:
                        dom_rows.append(
                            dict(
                                method=method,
                                period=period,
                                axis=index_name,
                                day=int(value),
                                metric=col,
                                n=int(part[col].count()),
                                factor=part[col].median(),
                            )
                        )
            # Candidate paydays are predeclared proxies; there are no payroll labels in these records.
            payday_mask = res.index.day.isin([1, 10, 15, 20, 25]) | res.index.is_month_end
            for weekday in range(7):
                same = res.index.weekday == weekday
                for col in [P, R, DIRECT]:
                    on = res.loc[same & payday_mask, col]
                    off = res.loc[same & ~payday_mask, col]
                    pay_rows.append(
                        dict(
                            method=method,
                            period=period,
                            dow=DOW[weekday],
                            metric=col,
                            pay_n=on.count(),
                            other_n=off.count(),
                            pay_factor=on.median(),
                            other_factor=off.median(),
                            pay_over_other=on.median() / off.median(),
                        )
                    )
        for date, day in cal[cal.event_window.ne("")].iterrows():
            f = fitted["Ramp" if date < MATURE else "Mar–Aug"]
            for c in ANATOMY:
                local = ratios.loc[date, c] if date in ratios.index else np.nan
                event_rows.append(
                    dict(
                        method=method,
                        date=date,
                        dow=day.dow,
                        holiday_tag=day.holiday_tag,
                        event_window=day.event_window,
                        metric=c,
                        over_trend=local,
                        over_normal_dow=local / f.loc[date.weekday(), c],
                        over_avg_workday=local / f.loc[:4, c].mean(),
                    )
                )
    dow, dom, pay, anatomy = map(pd.DataFrame, [dow_rows, dom_rows, pay_rows, event_rows])
    report.write(
        "## 5. Statutory calendar, weekday, month position and holiday response",
        "The full calendar covers July 2013 through September 2014. Ordinary weekends, official holiday blocks "
        "and makeup workdays are classified separately. The training panel ends August 31. "
        "[2013 State Council notice](https://www.sport.gov.cn/bgt/n4962/c649722/content.html) · "
        "[2014 State Council notice](https://news.12371.cn/2013/12/11/ARTI1386760358794980.shtml)",
        "Each flow uses its own local median. Centered windows span t−14…t+14 and trailing windows span "
        "t−28…t−1, with at least seven usable days. Both omit holidays and makeup days. "
        "The normal weekday factor is the median of actual/trend on ordinary dates of that weekday. "
        "Only the trailing trend is past-only; period-wide factors here are descriptive.",
    )
    for method in trends:
        part = dow[dow.method.eq(method) & ~dow.period.eq("Full")]
        wide = part.pivot(index=["period", "dow"], columns="metric", values="factor").reindex(
            columns=FLOWS
        )
        idx = pd.MultiIndex.from_product([list(REGIMES), DOW], names=wide.index.names)
        report.table(
            wide.reindex(idx).rename(columns=SHORT).reset_index(),
            details=f"Weekday multipliers · {method} · all four regimes and nine components",
        )
    report.write(
        "Month-position factors are medians of actual/(trend × weekday factor) on ordinary dates. "
        "Month-end −1 is the last calendar date, −5 is four days earlier. Small day counts matter, especially on the 31st."
    )
    for period in ["Mar–Aug", "Full"]:
        part = dom[dom.method.eq("center29") & dom.period.eq(period)]
        wide = part.pivot(index=["axis", "day"], columns="metric", values="factor").reindex(
            columns=FLOWS
        )
        wide["n (purchase)"] = part[part.metric.eq(P)].set_index(["axis", "day"]).n
        report.table(
            wide.rename(columns=SHORT).reset_index(),
            details=f"{period} · all 31 days and five distances from month-end",
        )
    report.write(
        "Payday interaction uses candidate dates 1, 10, 15, 20, 25 and month-end. Each cell compares "
        "median DOW-adjusted residuals on candidate dates with other dates of the same weekday. Payroll dates are unobserved."
    )
    for period in ["Mar–Aug", "Full"]:
        part = pay[pay.method.eq("center29") & pay.period.eq(period)]
        wide = (
            part.pivot(index="dow", columns="metric", values="pay_over_other")
            .reindex(DOW)
            .rename(columns=SHORT)
        )
        report.table(
            wide.join(part[part.metric.eq(P)].set_index("dow")[["pay_n", "other_n"]]).reset_index(),
            details=f"{period} · candidate-payday / ordinary-date residual",
        )
    report.write(
        "### Day-by-day holiday anatomy",
        "Each compact cell gives actual/local trend, actual/(trend × usual weekday factor), and "
        "actual/(trend × mean Mon–Fri factor), in that order. Regime-specific weekday factors use the "
        "ramp or March–August window. Dates shared by event windows appear once. September has calendar tags "
        "and unavailable actuals (—). Ordinary dates between the September 2013 holidays are included.",
    )
    for method in trends:
        part = anatomy[anatomy.method.eq(method)].copy()
        part["ratios"] = [
            f"{x:.2f} / {y:.2f} / {z:.2f}" if pd.notna(x) else "—"
            for x, y, z in part[["over_trend", "over_normal_dow", "over_avg_workday"]].itertuples(
                index=False, name=None
            )
        ]
        compact = part.pivot(index=["date", "dow", "holiday_tag"], columns="metric", values="ratios")
        report.table(
            compact[ANATOMY].rename(columns=SHORT).reset_index(),
            details=f"{method} · every event day, five flows",
        )
    centered = anatomy[anatomy.method.eq("center29")]
    focus_dates = pd.to_datetime(["2013-09-22", "2013-09-29", "2014-04-08", "2014-05-04", "2014-06-03"])
    focus = centered[centered.date.isin(focus_dates)].pivot(
        index="date", columns="metric", values="over_normal_dow"
    )
    report.write("Makeup Sundays and Tuesday returns, relative to an ordinary date of the same weekday")
    report.table(focus[ANATOMY].rename(columns=SHORT).reset_index())
    work = centered[centered.date.eq("2014-05-04")].set_index("metric").over_avg_workday
    report.write(
        f"On the May 4 makeup Sunday, purchase was {work[P]:.2f}× a normal workday and redeem was "
        f"{work[R]:.2f}×. Tuesday redemptions after Qingming and Dragon Boat went in opposite directions "
        f"({focus.at[pd.Timestamp('2014-04-08'), R]:.2f}× and {focus.at[pd.Timestamp('2014-06-03'), R]:.2f}× "
        "a normal Tuesday). Each return is one observation; their spread matters for the September 9 analogue."
    )
    return (
        dict(
            calendar=rows(cal.reset_index()),
            dow=rows(dow),
            dom=rows(dom),
            payday=rows(pay),
            holiday_anatomy=rows(anatomy),
        ),
        cal,
        trends,
    )
