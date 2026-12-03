"""Raw-table reconciliation, daily aggregates, regimes and user-day extremes."""

from time import perf_counter

import numpy as np
import pandas as pd

from audit_common import (
    BANK,
    CONSUME,
    DATA,
    DAYS,
    DIRECT,
    MATURE,
    SHARE,
    TIERS,
    TOBAL,
    TOCARD,
    TURN,
    WALLET,
    P,
    R,
    rows,
    same_dow_reference,
)


def read_inputs():
    start = perf_counter()
    b = pd.read_csv(DATA / "user_balance_table.csv", engine="pyarrow", encoding="utf-8")
    seconds = perf_counter() - start
    profile = pd.read_csv(DATA / "user_profile_table.csv", encoding="utf-8")
    rates = {}
    for name in ["mfd_day_share_interest", "mfd_bank_shibor"]:
        tab = pd.read_csv(DATA / f"{name}.csv", encoding="utf-8")
        dates = pd.to_datetime(tab.pop("mfd_date"), format="%Y%m%d")
        rates[name] = tab.set_axis(dates.rename("report_date")).sort_index()
    sample = pd.read_csv(
        DATA / "comp_predict_table.csv",
        header=None,
        names=["report_date", "purchase", "redeem"],
        encoding="utf-8",
    )
    return b, profile, rates, sample, seconds


def integrity(b, profile, rates, sample, sec, report):
    tables = {
        "user_balance_table": b,
        "user_profile_table": profile,
        "comp_predict_table": sample,
        **{k: v.rename_axis("mfd_date").reset_index() for k, v in rates.items()},
    }
    missing = {k: {"rows": len(v), "nulls": v.isna().sum().to_dict()} for k, v in tables.items()}
    cat = [f"category{k}" for k in range(1, 5)]
    zero_with_cat = int((b.loc[b[CONSUME].eq(0), cat].notna().any(axis=1)).sum())
    partial_positive = int(b.loc[b[CONSUME].gt(0), cat].isna().any(axis=1).sum())
    # In this file blank category cells denote zero spend; retain the original null audit.
    b[cat] = b[cat].fillna(0).astype("int64")
    unique_dates = b.report_date.unique()
    dates = pd.Series(pd.to_datetime(unique_dates, format="%Y%m%d"), index=unique_dates)
    b["report_date"] = b.report_date.map(dates)
    delta = b.tBalance - b.yBalance - b[P] + b[R]
    errors = {
        "balance_rollforward": delta,
        "purchase_components": b[P] - b[DIRECT] - b[SHARE],
        "direct_components": b[DIRECT] - b[WALLET] - b[BANK],
        "redeem_components": b[R] - b[CONSUME] - b.transfer_amt,
        "transfer_components": b.transfer_amt - b[TOBAL] - b[TOCARD],
        "consume_categories": b[CONSUME] - b[cat].sum(axis=1),
    }
    checks = pd.DataFrame(
        [
            {"identity": name, "bad_rows": x.ne(0).sum(), "max_abs_delta_fen": x.abs().max()}
            for name, x in errors.items()
        ]
    )
    window = pd.DataFrame()
    for row in b.loc[delta.ne(0), ["user_id", "report_date"]].itertuples(index=False):
        mask = b.user_id.eq(row.user_id) & b.report_date.sub(row.report_date).dt.days.abs().le(2)
        sub = b.loc[mask].assign(delta_fen=delta[mask]).sort_values("report_date")
        window = pd.concat([window, sub], ignore_index=True)
    users, profiles = set(b.user_id.unique()), set(profile.user_id)
    overlap = {
        "balance": len(users),
        "profile": len(profiles),
        "both": len(users & profiles),
        "only_balance": len(users - profiles),
        "only_profile": len(profiles - users),
    }
    dup = int(b.duplicated(["report_date", "user_id"]).sum())
    assert dup == 0 and profile.user_id.is_unique
    assert pd.DatetimeIndex(dates).sort_values().equals(DAYS)
    assert all(t.index.is_unique for t in rates.values())
    cols = ["user_id", "report_date", "yBalance", "tBalance", P, R, "delta_fen"]
    report.write(
        "## 1. Ledger and coverage",
        f"Arrow parsed {len(b):,} balance rows in {sec:.3f} s. The ledger has {dup} duplicate user-days. "
        f"The balance and profile files share {overlap['both']:,} users, with {overlap['only_balance']} "
        f"balance-only and {overlap['only_profile']} profile-only IDs. Amounts below are integer fen (100 fen = RMB 1).",
    )
    report.table(checks)
    report.table(window[cols])
    rep_missing = [
        {
            "file": k,
            "rows": v["rows"],
            "columns with blanks": ", ".join(f"{c} ({n:,})" for c, n in v["nulls"].items() if n)
            or "none",
        }
        for k, v in missing.items()
    ]
    report.table(pd.DataFrame(rep_missing))
    report.write(
        f"Zero-consumption rows with a populated category: {zero_with_cat:,}. Positive-consumption "
        f"rows with any missing category: {partial_positive:,}. Blank categories contribute zero to the sum. "
        f"SHIBOR has {len(DAYS.difference(rates['mfd_bank_shibor'].index))} unquoted dates in the daily join."
    )
    print(window.to_string(index=False), flush=True)
    return dict(
        read_seconds=sec,
        tables=missing,
        overlap=overlap,
        duplicate_user_days=dup,
        zero_consume_populated_category=zero_with_cat,
        positive_consume_missing_any_category=partial_positive,
        identities=rows(checks),
        exception_window=rows(window),
        absent_shibor_dates=DAYS.difference(rates["mfd_bank_shibor"].index)
        .strftime("%Y-%m-%d")
        .tolist(),
    )


def daily_ledger(b, rates):
    by_day = b.groupby("report_date", sort=True)
    money = b.columns.difference(["report_date", "user_id"], sort=False)
    daily = by_day[money].sum().reindex(DAYS)
    daily["total_tBalance"] = daily.tBalance
    daily["total_yBalance"] = daily.yBalance
    daily["net_flow"] = daily[P] - daily[R]
    daily["active_users"] = by_day.size()
    first = b.groupby("user_id").report_date.min()
    daily["new_users"] = first.value_counts().reindex(DAYS, fill_value=0)
    daily["direct_purchase_users"] = (
        b.loc[b[DIRECT].gt(0)].groupby("report_date").size().reindex(DAYS, fill_value=0)
    )
    for col, name in [(P, "purchase"), (R, "redeem")]:
        # Sort only two columns, in one pass per target. Equal amounts make tie order immaterial.
        pos = b.loc[b[col].gt(0), ["report_date", col]].sort_values(col, ascending=False)
        grp = pos.groupby("report_date")[col]
        count = grp.size()
        rank = grp.cumcount() + 1
        daily[f"{name}_users"] = count.reindex(DAYS, fill_value=0)
        for label, bound in [
            ("top1", 1),
            ("top5", 5),
            ("top20", 20),
            ("top1pct", np.ceil(pos.report_date.map(count) / 100)),
        ]:
            daily[f"whale_{name}_{label}"] = (
                pos.loc[rank.le(bound)].groupby("report_date")[col].sum().reindex(DAYS, fill_value=0)
            )
        for yuan in [50_000, 100_000, 500_000, 1_000_000]:
            daily[f"{name}_gt_{yuan}rmb"] = (
                pos.loc[pos[col].gt(yuan * 100)]
                .groupby("report_date")[col]
                .sum()
                .reindex(DAYS, fill_value=0)
            )
    tiers = pd.cut(b.tBalance, [-1, 0, 100_000, 1_000_000, 5_000_000, 20_000_000, np.inf], labels=TIERS)
    tier_sums = b.groupby(["report_date", tiers.rename("tier")], observed=True)[
        ["tBalance", P, R]
    ].sum()
    for c in ["tBalance", P, R]:
        wide = tier_sums[c].unstack(fill_value=0).reindex(columns=TIERS, fill_value=0)
        assert wide.sum(axis=1).equals(daily[c])
        daily = daily.join(wide.add_prefix(f"tier_{c}_"))
    for rate, col in TURN.items():
        daily[rate] = daily[col].div(daily.yBalance.replace(0, np.nan))
    for tab in rates.values():
        daily = daily.join(tab, how="left")
    return daily, first


def regime_break(d):
    # Joint continuous segmented regression on original flow levels, scaled by their full-period means.
    # Weekday dummies keep the weekly cycle from choosing the knot.
    times = np.arange(len(d))
    base = np.column_stack([np.ones(len(d)), times, pd.get_dummies(d.index.weekday).iloc[:, 1:]])
    y = (d[[P, R]] / d[[P, R]].mean()).to_numpy()
    candidates = []
    for k in range(42, len(d) - 42):
        x = np.column_stack([base, np.maximum(0, times - k)])
        coef = np.linalg.lstsq(x, y, rcond=None)[0]
        candidates.append((np.square(y - x @ coef).sum(), k, coef))
    sse, k, coef = min(candidates, key=lambda item: item[0])
    slopes = np.stack([coef[1], coef[1] + coef[-1]]) * d[[P, R]].mean().to_numpy() / 100
    return dict(
        knot=d.index[k].strftime("%Y-%m-%d"),
        normalized_sse=sse,
        pre_slope_rmb_per_day=slopes[0].tolist(),
        post_slope_rmb_per_day=slopes[1].tolist(),
    )


def monthly(d, report):
    mon = d.index.strftime("%Y-%m")
    g = d.groupby(mon)
    metrics = d[
        [P, R, "net_flow", "total_tBalance", "active_users", "new_users", "mfd_daily_yield", *TURN]
    ].copy()
    composition = {
        f"{c}_share": (c, denom)
        for c, denom in [(SHARE, P), (WALLET, P), (BANK, P), (CONSUME, R), (TOBAL, R), (TOCARD, R)]
    }
    summary = pd.DataFrame(
        {
            "AUM_end_fen": g.tBalance.last(),
            "avg_active": g.active_users.mean(),
            "new_users": g.new_users.sum(),
            "mean_yield": g.mfd_daily_yield.mean(),
        }
    )
    for label, (c, denom) in composition.items():
        metrics[label] = d[c].div(d[denom].replace(0, np.nan))
        summary[label] = g[c].sum() / g[denom].sum()
    moments = []
    for c in metrics:
        part = metrics[c].groupby(mon).agg(["mean", "median", "std"])
        part["cv"] = part["std"] / part["mean"].abs().replace(0, np.nan)
        part["mom_pct"] = 100 * part["mean"].pct_change(fill_method=None)
        moments.append(part.rename_axis("month").reset_index().assign(metric=c))
    moments = pd.concat(moments, ignore_index=True)
    summary = summary.join(g[list(TURN)].mean()).rename_axis("month").reset_index()
    knot = regime_break(d)
    report.write(
        "## 2. Regime and monthly flows",
        f"A weekday-adjusted, continuous two-slope fit to normalized purchase and redeem levels places "
        f"the joint break on **{knot['knot']}**. Daily purchase/redeem slopes change from "
        f"{knot['pre_slope_rmb_per_day'][0]:+,.0f}/{knot['pre_slope_rmb_per_day'][1]:+,.0f} "
        f"to {knot['post_slope_rmb_per_day'][0]:+,.0f}/{knot['post_slope_rmb_per_day'][1]:+,.0f} RMB/day. "
        "March 1 defines the requested mature evaluation window. The fitted date describes a change in trend.",
        "Amounts in the next table are millions of RMB per day. SD uses n−1, CV is SD/|mean| and MoM is "
        "the percentage change in the signed daily mean. A net-flow sign reversal can give a change below −100%.",
    )
    displayed = moments[moments.metric.isin([P, R, "net_flow"])].copy()
    displayed[["mean", "median", "std"]] /= 1e8
    report.table(displayed[["month", "metric", "mean", "median", "std", "cv", "mom_pct"]])
    amounts = summary[["month", "AUM_end_fen", "avg_active", "new_users", "mean_yield"]].copy()
    amounts["AUM end (RMB m)"] = amounts.pop("AUM_end_fen") / 1e8
    report.table(amounts)
    report.write(
        "Component percentages use monthly sums. Turnover percentages use the average of daily "
        "flow/opening-balance ratios on dates with positive opening balance."
    )
    for cols in [list(composition), list(TURN)]:
        report.table(summary[["month"] + cols].set_index("month").mul(100).reset_index())
    changes = summary.set_index("month").pct_change(fill_method=None).mul(100).reset_index()
    report.table(
        changes, details="MoM percentage changes in the reported month-end, pooled and average measures"
    )
    report.table(
        moments[~moments.metric.isin([P, R, "net_flow"])],
        details="Daily moments for every auxiliary measure (raw units and fractions)",
    )
    report.write(
        f"Month-end AUM went from RMB {amounts.iloc[0]['AUM end (RMB m)']:.1f}m in July 2013 "
        f"to {amounts.iloc[7]['AUM end (RMB m)']:.1f}m in February. It ranged from "
        f"{amounts.iloc[8:]['AUM end (RMB m)'].min():.1f}m to {amounts.iloc[8:]['AUM end (RMB m)'].max():.1f}m "
        f"in March–August while average recorded users rose from {amounts.iloc[8].avg_active:,.0f} to "
        f"{amounts.iloc[-1].avg_active:,.0f}."
    )
    return dict(
        monthly=rows(summary),
        monthly_mom_pct=rows(changes),
        daily_moments=rows(moments),
        fitted_transition=knot,
        mature_window_start="2014-03-01",
    )


def extremes(d, report):
    m = d.loc[MATURE:]
    anomalies, tails, variance = [], [], []
    report.write(
        "## 4. Outliers, whales and balance tiers",
        "Ranks use absolute deviation from the median of the same weekday 7, 14, 21 and 28 days earlier. "
        "Counts use the same four-day reference. Positive total purchase includes interest-only accounts. "
        "Top-user columns are percentages of the day's target. August 27 is shown with its actual rank in both series.",
    )
    for c, name in [(P, "purchase"), (R, "redeem")]:
        ref = same_dow_reference(d[c])
        score = (m[c] / ref.loc[MATURE:] - 1).abs().sort_values(ascending=False, kind="stable")
        rank = pd.Series(np.arange(1, len(score) + 1), index=score.index)
        dates = score.index[:15].union(pd.DatetimeIndex(["2014-08-27"]), sort=False)
        manual = "direct_purchase_users" if c == P else "redeem_users"
        t = pd.DataFrame(
            {
                "rank": rank,
                "amount_fen": m[c],
                "reference_fen": ref.reindex(m.index),
                "abs_deviation": score,
                "users": m[f"{name}_users"],
                "usual_users": same_dow_reference(d[f"{name}_users"]).reindex(m.index),
            }
        )
        if c == P:
            t["direct_users"] = m[manual]
            t["usual_direct_users"] = same_dow_reference(d[manual])
        for k in [1, 5, 20]:
            t[f"top{k}_pct"] = 100 * m[f"whale_{name}_top{k}"] / m[c]
        a = t.loc[dates].rename_axis("date").reset_index().assign(target=name)
        anomalies.extend(rows(a))
        report.table(
            a.drop(columns="target")
            .assign(RMB_m=a.amount_fen / 1e8)
            .drop(columns=["amount_fen", "reference_fen"]),
            details=f"{name.title()} anomalies and August 27",
        )
        for threshold in [50_000, 100_000, 500_000, 1_000_000]:
            h = m[f"{name}_gt_{threshold}rmb"]
            share = 100 * h / m[c]
            tails.append(
                dict(
                    target=name,
                    over_RMB=threshold,
                    pooled_pct=100 * h.sum() / m[c].sum(),
                    avg_daily_pct=share.mean(),
                    median_daily_pct=share.median(),
                    max_daily_pct=share.max(),
                    nonzero_days=int(h.gt(0).sum()),
                )
            )
        h = m[f"{name}_gt_100000rmb"]
        rest = m[c] - h
        variance.append(
            dict(
                target=name,
                covariance_allocation_pct=100 * h.cov(m[c]) / m[c].var(),
                standalone_var_pct=100 * h.var() / m[c].var(),
                variance_removed_pct=100 * (1 - rest.var() / m[c].var()),
            )
        )
    report.table(pd.DataFrame(tails))
    report.table(pd.DataFrame(variance))
    report.write(
        "Covariance allocation uses Cov(large, total)/Var(total) and allocates half the cross term to each group. "
        "Standalone variance uses Var(large)/Var(total). Removing large user-days also removes their covariance "
        "with the remaining flows. These descriptive quantities can differ in sign and size. The ledger aggregates "
        "all of a user's transactions within a day."
    )
    tiers = []
    for label, frame in [("Mar–Aug", m), ("full", d)]:
        for tier in TIERS:
            rec = {"period": label, "closing_balance_RMB_tier": tier}
            for c, name in [("tBalance", "AUM"), (P, "purchase"), (R, "redeem")]:
                rec[f"{name}_pct"] = 100 * frame[f"tier_{c}_{tier}"].sum() / frame[c].sum()
            tiers.append(rec)
    report.write(
        "Tier boundaries use closing RMB balances and include each upper bound. Pooled AUM weights balance-days."
    )
    report.table(pd.DataFrame(tiers))
    return dict(
        anomalies=anomalies, threshold_concentration=tails, variance=variance, tier_shares=tiers
    )
