"""Interest confirmation tests at the aggregate and user-day levels."""

import numpy as np
import pandas as pd

from audit_common import DAYS, DIRECT, DOW, MATURE, SHARE, R, rows

# Last deposit whose first interest is visible today, in elapsed calendar days.
OFFSETS = np.array([4, 4, 2, 2, 2, 2, 3])
SCALE = 100_000_000  # quoted yield has four decimal places and applies per 10,000


def error_stats(actual, predicted):
    diff = predicted - actual
    rel = (diff / actual.replace(0, np.nan)).abs()
    return dict(
        days=len(actual),
        nonzero_days=int(rel.count()),
        exact_days=int(diff.eq(0).sum()),
        mape_pct=100 * rel.mean(),
        mae_fen=diff.abs().mean(),
        max_abs_error_fen=diff.abs().max(),
        max_abs_error_date=diff.abs().idxmax().strftime("%Y-%m-%d"),
    )


def lag_grid(d):
    grid = []
    for bal in ["total_tBalance", "total_yBalance"]:
        for balance_lag in range(1, 5):
            for yield_lag in range(4):
                predicted = d[bal].shift(balance_lag) * d.mfd_daily_yield.shift(yield_lag) / 10_000
                for period, ix in [("full", DAYS[4:]), ("Mar–Aug", DAYS[DAYS >= MATURE])]:
                    for dow in ["All", *DOW]:
                        selected = ix if dow == "All" else ix[ix.weekday == DOW.index(dow)]
                        grid.append(
                            dict(
                                period=period,
                                dow=dow,
                                balance=bal,
                                k=balance_lag,
                                l=yield_lag,
                                **error_stats(d.loc[selected, SHARE], predicted.loc[selected]),
                            )
                        )
    return pd.DataFrame(grid)


def sample_accounts(b):
    dates = pd.date_range("2014-08-11", periods=14)
    subset = b.loc[b.report_date.isin(dates)]
    summary = subset.groupby("user_id").agg(
        n=(SHARE, "size"), buy=(DIRECT, "max"), sell=(R, "max"), balance=("tBalance", "median")
    )
    eligible = summary.query("n == 14 and buy > 0 and sell > 0").sort_values(["balance", "user_id"])
    ids = eligible.iloc[np.rint(np.linspace(0.1, 0.9, 5) * (len(eligible) - 1)).astype(int)].index
    return subset.loc[
        subset.user_id.isin(ids), ["user_id", "report_date", "tBalance", DIRECT, R, SHARE]
    ].copy()


def investigate(b, d, report):
    grid = lag_grid(d)
    winners = grid.sort_values(["mape_pct", "k", "l"]).drop_duplicates(["period", "dow"])
    sample = sample_accounts(b)
    users, uid = np.unique(b.user_id, return_inverse=True)
    day = DAYS.get_indexer(b.report_date)
    # Zero padding is a cold start. Opening balances prove some accounts already existed in June.
    ledger = np.zeros((len(users), len(DAYS) + 4), dtype=np.int64)
    ledger[uid, day + 4] = b.tBalance
    cutoff = OFFSETS[DAYS.weekday]
    rate = np.rint(d.mfd_daily_yield.to_numpy() * 10_000).astype("int64")
    assert np.allclose(rate / 10_000, d.mfd_daily_yield, atol=1e-12, rtol=0)
    dates = np.arange(len(DAYS)) + 4
    quoted = d.mfd_daily_yield.to_numpy()
    current = dates[day]
    effective = ledger[uid, current - cutoff[day]]
    minimum = effective.copy()
    for lag in (3, 2, 1):
        balance = ledger[uid, current - lag]
        in_window = lag < cutoff[day]
        minimum = np.where(in_window, np.minimum(minimum, balance), minimum)
        drop = balance < ledger[uid, current - lag - 1]
        effective = np.where(in_window & drop, balance, effective)
    product = effective * rate[day]
    candidates = {
        "last_drop_integer_floor": product // SCALE,
        "last_drop_binary_float_floor": np.floor(effective * quoted[day] / 10_000).astype("int64"),
        "last_drop_half_up": (product + SCALE // 2) // SCALE,
        "window_minimum_floor": minimum * rate[day] // SCALE,
    }
    mature_day = day >= DAYS.get_loc(MATURE)
    obs = b[SHARE].to_numpy()
    fits, paths = [], pd.DataFrame({"actual_fen": d[SHARE]})
    for name, pred in candidates.items():
        agg = np.zeros(len(DAYS), dtype="int64")
        np.add.at(agg, day, pred)
        paths[name] = agg
        for period, mask in [("full", np.ones(len(b), dtype=bool)), ("Mar–Aug", mature_day)]:
            err = pred[mask] - obs[mask]
            ix = DAYS if period == "full" else DAYS[DAYS >= MATURE]
            fits.append(
                dict(
                    rule=name,
                    period=period,
                    user_days=len(err),
                    matched=int(np.count_nonzero(err == 0)),
                    mismatches=int(np.count_nonzero(err)),
                    max_user_abs_error_fen=int(np.abs(err).max()),
                    **error_stats(d.loc[ix, SHARE], paths.loc[ix, name]),
                )
            )
    fits = pd.DataFrame(fits)
    # Count all absent user-days too; positive predicted interest there would invalidate a sparse sum.
    absent_payouts = 0
    present = np.zeros(ledger.shape, dtype=bool)
    present[uid, current] = True
    for t, k in zip(dates, cutoff):
        e = ledger[:, t - k].copy()
        for j in range(k - 1, 0, -1):
            v = ledger[:, t - j]
            e = np.where(v < ledger[:, t - j - 1], v, e)
        absent_payouts += int(np.count_nonzero((e * rate[t - 4] // SCALE)[~present[:, t]]))

    exact = candidates["last_drop_integer_floor"]
    sample["effective_fen"] = effective[sample.index]
    sample["yield_today"] = quoted[day[sample.index]]
    sample["floor_fen"] = exact[sample.index]
    sample = sample.sort_values(["user_id", "report_date"])
    mism = b.loc[exact != obs, ["user_id", "report_date", SHARE]].copy()
    mism["effective_fen"] = effective[mism.index]
    mism["predicted_fen"] = exact[mism.index]
    chosen = fits.query("rule == 'last_drop_integer_floor' and period == 'Mar–Aug'").iloc[0]
    report.write(
        "## 3. How credited interest is generated",
        "The documented first-credit dates for deposits Mon through Sun are Wed, Thu, Fri, Sat, next Tue, "
        "next Wed and next Wed. For a credit dated Mon through Sun the latest eligible deposit is therefore "
        "4, 4, 2, 2, 2, 2 or 3 calendar days back. The confirmation clock runs through statutory holidays. "
        "[Data dictionary](../../docs/02-数据说明.md) · [Competition FAQ, items 8 and 13–15](../../docs/04-FAQ.md)",
        "**Empirical reconstruction.** Start from that user's closing balance on the cutoff date. Walk forward "
        "through yesterday. Whenever a closing balance is strictly below the previous close, replace the "
        "effective balance with that day's close. Unrecorded user-days carry a zero closing balance. Multiply "
        "the resulting fen balance by the **display day's** quoted yield, divide by 10,000, floor to whole fen "
        "per user, then sum. The drop test matters after deposits and withdrawals in the same confirmation window.",
        f"March–August gives {int(chosen.matched):,}/{int(chosen.user_days):,} exact user-days. "
        f"Daily aggregate MAPE is **{chosen.mape_pct:.10f}%**, maximum error **{int(chosen.max_abs_error_fen):,} fen**. "
        f"The formula produces nonzero credits on {absent_payouts} unrecorded user-days in the full calendar. "
        "This is retrospective reconstruction with observed balances and yields.",
    )
    report.table(
        fits[
            [
                "period",
                "rule",
                "mismatches",
                "max_user_abs_error_fen",
                "exact_days",
                "mape_pct",
                "max_abs_error_fen",
            ]
        ],
        digits=8,
    )
    report.write(
        "The aggregate-only grid uses balance(t−k) × yield(t−l)/10,000 before rounding. Each set of 32 "
        "candidates uses identical dates, dropping the first four dates in the full grid. MAPE excludes zero actuals. "
        "Results below select the lowest MAPE separately for each weekday and period."
    )
    report.table(
        winners.sort_values(
            ["period", "dow"],
            key=lambda s: s.map({v: i for i, v in enumerate(["All", *DOW])}) if s.name == "dow" else s,
        )[["period", "dow", "balance", "k", "l", "days", "mape_pct", "max_abs_error_fen"]]
    )
    for period in ["full", "Mar–Aug"]:
        piv = grid[grid.period.eq(period)].pivot(
            index=["balance", "k", "l"], columns="dow", values="mape_pct"
        )
        report.table(
            piv[["All", *DOW]].reset_index(),
            details=f"{period} · MAPE (%) for all 32 lag pairs and weekdays",
        )
    report.table(
        sample,
        digits=4,
        details="Five users across 14 consecutive dates, sorted by balance stratum (all amounts in fen)",
    )
    if len(mism):
        dates_bad = mism.groupby("report_date").size()
        report.write(
            "The extract is left-censored. Under zero initialization, the only mismatch dates are "
            + ", ".join(f"{date:%Y-%m-%d} ({n:,} user-days)" for date, n in dates_bad.items())
            + ". Their confirmation windows reach into June. Opening balances reveal pre-existing holdings, "
            "but the preceding daily closes needed to reconstruct confirmed balances are unavailable."
        )
        report.table(mism.head(20), details="Integer-floor counterexamples (first 20 raw rows)")
    return dict(
        confirmation_offsets_mon_to_sun=OFFSETS.tolist(),
        grid=rows(grid),
        best_grid=rows(winners),
        user_rules=rows(fits),
        sample=rows(sample),
        absent_nonzero_user_days=absent_payouts,
        integer_floor_exceptions=rows(mism),
        reconstructed_daily=rows(paths.reset_index()),
    )
