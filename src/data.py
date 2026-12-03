"""Canonical, fen-denominated daily panel. September observations stay unknown."""

from contextlib import contextmanager
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from .calendar_cn import CALENDAR_COLUMNS, build_calendar_df


ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "outputs/cache/daily_panel.csv"
FIRST_TEST = pd.Timestamp("2014-09-01")
AMOUNTS = (
    "tBalance", "yBalance", "total_purchase_amt", "direct_purchase_amt", "purchase_bal_amt",
    "purchase_bank_amt", "total_redeem_amt", "consume_amt", "transfer_amt", "tftobal_amt",
    "tftocard_amt", "share_amt", "category1", "category2", "category3", "category4",
)
TARGETS = ("total_purchase_amt", "total_redeem_amt")
ACTIVITY = {
    "nonzero_bal_users": "tBalance", "purchase_users": "direct_purchase_amt",
    "redeem_users": "total_redeem_amt", "consume_users": "consume_amt",
    "tftocard_users": "tftocard_amt",
}
MACRO_FILES = {
    "mfd_day_share_interest.csv": ["mfd_daily_yield", "mfd_7daily_yield"],
    "mfd_bank_shibor.csv": ["Interest_O_N", "Interest_1_W", "Interest_2_W", "Interest_1_M",
                            "Interest_3_M", "Interest_6_M", "Interest_9_M", "Interest_1_Y"],
}
CAPS_YUAN = (100_000, 200_000, 500_000)
TIERS = ("bal", "purchase", "redeem", "users")
OBSERVED_COLUMNS = (
    *AMOUNTS, "net_flow", "active_users", *ACTIVITY, "new_users", "new_users_purchase",
    "new_users_redeem", "top1_purchase", "top5_purchase", "top1_redeem", "top5_redeem",
    *(f"{target}_cap_{cap // 1000}k" for target in ("purchase", "redeem") for cap in CAPS_YUAN),
    *(f"tier{k}_{col}" for k in range(4) for col in TIERS),
    *(col for cols in MACRO_FILES.values() for col in cols),
)


@contextmanager
def _table_source():
    """Stream the original ZIP when present, or open tables in an unpacked copy."""
    dirname = "Purchase Redemption Data"
    archive = ROOT / (dirname + ".zip")
    if archive.is_file():
        with ZipFile(archive) as zipped:
            yield lambda name: zipped.open(f"{dirname}/{name}")
    else:
        yield lambda name: (ROOT / dirname / name).open("rb")


def _daily_transactions(open_table):
    daily_parts, first_parts = [], []
    largest = {"purchase": [], "redeem": []}
    with open_table("user_balance_table.csv") as stream:
        chunks = pd.read_csv(stream, usecols=["report_date", "user_id", *AMOUNTS], chunksize=150_000)
        for chunk in chunks:
            chunk = chunk.loc[chunk["report_date"].between(20130701, 20140831)]
            if chunk.empty:
                continue
            day = chunk["report_date"]
            grouped = chunk.groupby("report_date", sort=False)
            daily = grouped[list(AMOUNTS)].sum()
            daily["active_users"] = grouped.size()
            for name, amount in ACTIVITY.items():
                daily[name] = chunk[amount].gt(0).groupby(day).sum()

            # A user's first observation is the earliest of its chunk-local firsts.
            # Retain its actual rows to attribute only flows made on that date.
            earliest = chunk.groupby("user_id", sort=False)["report_date"].transform("min")
            first_parts.append(chunk.loc[day.eq(earliest), ["user_id", "report_date", *TARGETS]])
            for label, amount in zip(largest, TARGETS):
                candidates = chunk[["report_date", amount]].sort_values(amount, ascending=False)
                largest[label].append(candidates.groupby("report_date", sort=False).head(5))

            for cap in CAPS_YUAN:
                cap_fen = cap * 100
                purchase = chunk["direct_purchase_amt"].clip(upper=cap_fen) + chunk["share_amt"]
                daily[f"purchase_cap_{cap // 1000}k"] = purchase.groupby(day).sum()
                redeem = chunk["total_redeem_amt"].clip(upper=cap_fen)
                daily[f"redeem_cap_{cap // 1000}k"] = redeem.groupby(day).sum()

            # Membership and tier balance both use opening (yesterday's) balance.
            bal = chunk["yBalance"]
            masks = (bal.eq(0), bal.gt(0) & bal.le(500_000),
                     bal.gt(500_000) & bal.le(5_000_000), bal.gt(5_000_000))
            for k, mask in enumerate(masks):
                tier = chunk.loc[mask].groupby("report_date", sort=False)
                sums = tier[["yBalance", *TARGETS]].sum()
                sums.columns = TIERS[:3]
                sums["users"] = tier.size()
                daily = daily.join(sums.add_prefix(f"tier{k}_"))
            daily_parts.append(daily)

    result = pd.concat(daily_parts).groupby(level=0).sum()
    result["net_flow"] = result[TARGETS[0]] - result[TARGETS[1]]
    candidates = pd.concat(first_parts, ignore_index=True)
    first_day = candidates.groupby("user_id")["report_date"].transform("min")
    arrivals = candidates.loc[candidates["report_date"].eq(first_day)].groupby("report_date")
    result["new_users"] = arrivals["user_id"].nunique().reindex(result.index, fill_value=0)
    for label, amount in zip(largest, TARGETS):
        result["new_users_" + label] = arrivals[amount].sum().reindex(result.index, fill_value=0)
        candidates = pd.concat(largest[label]).sort_values(amount, ascending=False)
        top = candidates.groupby("report_date", sort=False).head(5).groupby("report_date")[amount]
        result["top1_" + label], result["top5_" + label] = top.max(), top.sum()
    result.index = pd.to_datetime(result.index, format="%Y%m%d")
    return result


def _build_daily_panel():
    panel = build_calendar_df()
    observed_dates = panel.index[panel.index < FIRST_TEST]
    with _table_source() as open_table:
        # Profiles are a static lookup. They must never add users to historical counts.
        with open_table("user_profile_table.csv") as stream:
            profiles = pd.read_csv(stream, usecols=["user_id"])
        if profiles["user_id"].isna().any() or not profiles["user_id"].is_unique:
            raise ValueError("Expected one profile per user_id")
        daily = _daily_transactions(open_table)
        if not daily.index.equals(observed_dates):
            raise ValueError("Historical transactions must cover each day through 2014-08-31")
        panel = panel.join(daily)
        for filename, cols in MACRO_FILES.items():
            with open_table(filename) as stream:
                macro = pd.read_csv(stream, usecols=["mfd_date", *cols])
            macro.index = pd.to_datetime(macro.pop("mfd_date"), format="%Y%m%d")
            macro = macro.loc[macro.index < FIRST_TEST, cols].sort_index()
            panel = panel.join(macro.reindex(observed_dates).ffill())
    panel["is_test"] = panel.index >= FIRST_TEST
    return panel.reset_index(drop=True)


def _check_panel(panel):
    required = {*CALENDAR_COLUMNS, *OBSERVED_COLUMNS, "is_test"}
    missing = required.difference(panel.columns)
    if missing:
        raise ValueError(f"Daily panel missing columns: {sorted(missing)}")
    dates = pd.DatetimeIndex(panel["report_date"])
    if not dates.equals(pd.date_range("2013-07-01", "2014-09-30")):
        raise ValueError("Daily panel must have 457 ordered, distinct dates")
    test = dates >= FIRST_TEST
    if not np.array_equal(panel["is_test"], test) or panel.loc[test, list(OBSERVED_COLUMNS)].notna().any().any():
        raise ValueError("Unexpected observations in the September forecast period")
    targets = panel.loc[~test, list(TARGETS)].to_numpy()
    if not np.isfinite(targets).all() or (targets <= 0).any():
        raise ValueError("Incomplete or nonpositive historical targets")


def load_daily_panel(force_rebuild=False) -> pd.DataFrame:
    """Read a validated cache or aggregate the four source tables once."""
    if not force_rebuild and CACHE.is_file():
        panel = pd.read_csv(CACHE, parse_dates=["report_date"], date_format="%Y-%m-%d")
        _check_panel(panel)
        return panel
    panel = _build_daily_panel()
    _check_panel(panel)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_bytes(panel.to_csv(index=False, date_format="%Y-%m-%d").encode("utf-8"))
    return panel


def make_causal_split(panel, cutoff_date, horizon_end):
    """Pass all history and only deterministic calendar fields after the cutoff."""
    cutoff, end = pd.Timestamp(cutoff_date), pd.Timestamp(horizon_end)
    days = panel["report_date"]
    train = panel.loc[days <= cutoff].copy().reset_index(drop=True)
    future = panel.loc[(days > cutoff) & (days <= end), list(CALENDAR_COLUMNS)].copy().reset_index(drop=True)
    train = train.sort_values("report_date", ignore_index=True)
    future = future.sort_values("report_date", ignore_index=True)
    expected = pd.date_range(cutoff + pd.Timedelta(days=1), end)
    if train.empty or expected.empty or not pd.DatetimeIndex(future["report_date"]).equals(expected):
        raise ValueError("Split needs training history and a complete inclusive forecast horizon")
    future["horizon"] = np.arange(1, len(future) + 1)
    return train, future
