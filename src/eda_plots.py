"""Four reproducible, headless diagnostic figures. Monetary axes are in RMB."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm

from audit_common import DOW, FLOWS, MATURE, OUT, SHORT, P, R

TEAL, ORANGE, INK, MUTED = "#087e83", "#bd562a", "#20364b", "#526577"
NAMES = [
    "01_daily_series_and_regimes.png",
    "02_mature_regime_2014_daily.png",
    "03_components_and_dow_dom.png",
    "04_holidays_and_whales.png",
]


def new_figure(title, subtitle, height=8):
    fig = plt.figure(figsize=(12, height), layout="constrained")
    header, body = fig.subfigures(2, 1, height_ratios=[0.85, height - 0.85])
    header.text(0.06, 0.63, title, fontsize=19, weight="bold", color=INK, va="center")
    header.text(0.06, 0.20, subtitle, fontsize=10, color=MUTED, va="center")
    return fig, body


def dates(ax):
    loc = mdates.AutoDateLocator(minticks=5, maxticks=10)
    ax.xaxis.set_major_locator(loc)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))


def save(fig, i):
    fig.savefig(OUT / "plots" / NAMES[i], dpi=220, facecolor="white")
    plt.close(fig)


def draw(d, stats, cal, trends):
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.labelcolor": INK,
            "axes.titlecolor": INK,
            "axes.edgecolor": "#c4d1d7",
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.alpha": 0.23,
            "legend.frameon": False,
        }
    )
    fig, body = new_figure(
        "From launch to the mature period", "Daily ledger totals  /  July 2013 – August 2014"
    )
    ax, aum, users = body.subplots(3, 1, sharex=True, gridspec_kw={"height_ratios": [2.2, 1, 1]})
    for c, color in [(P, TEAL), (R, ORANGE)]:
        ax.plot(d.index, d[c] / 1e8, color=color, alpha=0.22, lw=0.8)
        ax.plot(
            d.index,
            d[c].rolling(14, min_periods=1).mean() / 1e8,
            color=color,
            label=SHORT[c] + " · 14-day mean",
        )
    aum.fill_between(d.index, 0, d.tBalance / 1e8, color=TEAL, alpha=0.35)
    users.plot(d.index, d.active_users / 1000, color=INK)
    knot = pd.Timestamp(stats["regimes"]["fitted_transition"]["knot"])
    for a in [ax, aum, users]:
        a.axvline(knot, color="#745493", ls="--", lw=1.2)
        a.margins(x=0.008)
    ax.legend(loc="upper left", ncols=2)
    ax.text(
        knot,
        0.96,
        "  Fitted break · " + knot.strftime("%d %b"),
        transform=ax.get_xaxis_transform(),
        ha="left",
        va="top",
        color="#644882",
        fontsize=9,
    )
    ax.set_ylabel("Flow · RMB m")
    aum.set_ylabel("Closing AUM\nRMB m")
    users.set_ylabel("Users\nthousands")
    dates(users)
    save(fig, 0)

    m = d.loc[MATURE:]
    fig, body = new_figure(
        "Daily flows in the mature period",
        "Points and lines show daily observations. The grey bands mark statutory holiday blocks.",
    )
    axes = body.subplots(2, 1, sharex=True)
    holiday_ix = cal.loc[m.index].index[cal.loc[m.index].is_holiday]
    for a, c, color in zip(axes, [P, R], [TEAL, ORANGE]):
        for day in holiday_ix:
            a.axvspan(day - pd.Timedelta(hours=12), day + pd.Timedelta(hours=12), color="#dce1e6", lw=0)
        a.plot(m.index, m[c] / 1e8, color=color, lw=1, marker=".", ms=3, label=SHORT[c])
        a.plot(
            m.index,
            trends["center29"].loc[m.index, c] / 1e8,
            color=INK,
            lw=2,
            label="29-day local median",
        )
        a.legend(loc="upper left", ncols=2)
        a.set_ylabel("RMB m / day")
        a.margins(x=0.008)
    day = pd.Timestamp("2014-08-27")
    axes[1].annotate(
        "27 Aug",
        xy=(day, m.loc[day, R] / 1e8),
        xytext=(-38, 12),
        textcoords="offset points",
        arrowprops={"arrowstyle": "-", "color": INK},
        color=INK,
    )
    dates(axes[-1])
    save(fig, 1)

    fig, body = new_figure(
        "Weekday seasonality and month position",
        "March – August 2014  /  Ordinary dates  /  Factors relative to a centered 29-day trend",
        9,
    )
    heat, line = body.subplots(2, 1, gridspec_kw={"height_ratios": [1.8, 1]})
    dw = pd.DataFrame(stats["calendar"]["dow"]).query("period == 'Mar–Aug' and method == 'center29'")
    mat = dw.pivot(index="metric", columns="dow", values="factor").loc[FLOWS, DOW]
    im = heat.imshow(
        mat,
        aspect="auto",
        cmap="BrBG",
        norm=TwoSlopeNorm(1, vmin=min(0.45, mat.min().min()), vmax=max(1.6, mat.max().max())),
    )
    heat.grid(False)
    heat.set_xticks(range(7), DOW)
    heat.set_yticks(range(len(FLOWS)), [SHORT[c] for c in FLOWS])
    for i, row in enumerate(mat.to_numpy()):
        for j, v in enumerate(row):
            rgba = im.cmap(im.norm(v))
            luminance = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
            heat.text(
                j,
                i,
                f"{v:.2f}",
                ha="center",
                va="center",
                color="white" if luminance < 0.54 else INK,
                fontsize=9,
            )
    fig.colorbar(im, ax=heat, shrink=0.75, label="Weekday factor")
    dom = pd.DataFrame(stats["calendar"]["dom"]).query(
        "period == 'Mar–Aug' and axis == 'DOM' and method == 'center29'"
    )
    for c, color in [(P, TEAL), (R, ORANGE)]:
        z = dom[dom.metric.eq(c)]
        line.plot(z.day, z.factor, color=color, marker="o", ms=3, label=SHORT[c])
    line.axhline(1, color=INK, lw=0.8, ls="--")
    line.set(xlabel="Calendar day of month", ylabel="DOW-adjusted factor", xlim=(0.5, 31.5))
    line.legend(ncols=2)
    save(fig, 2)

    fig, body = new_figure(
        "Holiday response and large user-days",
        "March – August 2014  /  Event ratios use ordinary weekday factors  /  Thresholds are per user per day",
    )
    event, whale = body.subplots(2, 1, gridspec_kw={"height_ratios": [1.2, 1]})
    events = pd.DataFrame(stats["calendar"]["holiday_anatomy"])
    chosen = events[
        (events.method == "center29")
        & events.metric.isin([P, R])
        & events.date.between("2014-04-01", "2014-06-05")
    ]
    ticks = []
    labels = []
    for j, festival in enumerate(["Qingming", "Labor Day", "Dragon Boat"]):
        part = chosen[chosen.event_window.eq(festival)]
        days = sorted(part.date.unique())
        x = np.arange(len(days)) + j * 10
        for c, color in [(P, TEAL), (R, ORANGE)]:
            vals = part[part.metric.eq(c)].set_index("date").loc[days, "over_normal_dow"]
            event.plot(x, vals, marker="o", ms=4, color=color, label=SHORT[c] if j == 0 else None)
        holiday = np.array([bool(cal.loc[day, "is_holiday"]) for day in days])
        event.axvspan(x[holiday].min() - 0.45, x[holiday].max() + 0.45, color="#dce1e6", zorder=0)
        ticks.extend(x[::2])
        labels.extend(pd.to_datetime(days[::2]).strftime("%d %b"))
    event.set_xticks(ticks, labels, rotation=25, ha="right")
    event.set_ylabel("Actual / usual weekday")
    event.axhline(1, color=INK, lw=0.8, ls="--")
    event.legend(ncols=2, loc="upper left")
    for c, name, color in [(P, "purchase", TEAL), (R, "redeem", ORANGE)]:
        whale.plot(m.index, 100 * m[f"{name}_gt_100000rmb"] / m[c], color=color, lw=1, label=SHORT[c])
    whale.set_ylabel("Flow above RMB 100k\n% of daily total")
    whale.legend(ncols=2, loc="upper left")
    dates(whale)
    save(fig, 3)
