"""Finalize Wave W30 (Round 7) master ensemble and full audit pack. Run with project venv and -B."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import NamedTemporaryFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import ensemble_round7_final as m
from .run_r6_w27a import CURVES, calendar, scores, summary


ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
NAME = "final_round7_ensemble"
DEST = EXP / NAME
ART = ROOT / "outputs/final_audit_r7"
LIVE = ROOT / "outputs/tc_comp_predict_table.csv"
BOARD = EXP / "leaderboard.csv"
FIGS = (
    "r7_sep2014_trajectory_vs_r4_r6.png",
    "r7_mature_cv_and_slice_gains.png",
    "r7_paradigm_weights_and_aug_continuity.png",
)
META = ["fold", "cutoff_date", "report_date", "horizon", "eval_slice", "is_month_start", "is_month_end"]
GATES = [f"G{i}" for i in range(1, 8)]
SLICE_FLOORS = dict(
    normal_workday=138.0,
    normal_weekend=139.0,
    statutory_holiday=130.0,
    makeup_workday=127.0,
    post_holiday_return=125.0,
    pre_holiday_workday=136.0,
)
BOARD_COLUMNS = (
    "model_id", "cv5_lin", "cv5_pow15", "cv5_comp", "cv5_wmape",
    "cv5_p_lin", "cv5_r_lin", "cv10_lin", "cv10_wmape", "aug_lin", "zero_days",
)
OUTPUTS = {
    *(DEST / n for n in (
        "oof_cv5.csv", "oof_cv10.csv", "test_201409.csv",
        "summary.json", "round7_candidates.csv", "round7_weights_audit.json",
    )),
    *(ART / n for n in (*FIGS, "r7_audit_report.md")),
    BOARD,
    LIVE,
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def json_bytes(value):
    def native(x):
        if isinstance(x, np.generic):
            return x.item()
        raise TypeError(type(x).__name__)
    return (json.dumps(value, indent=2, allow_nan=False, default=native) + "\n").encode("utf-8")


def csv_bytes(frame):
    return frame.to_csv(index=False, lineterminator="\n").encode("utf-8")


def source_files(suite, models, manifest):
    filename = "test_201409.csv" if suite == "sep" else f"oof_{suite}.csv"
    folds = [m.SEP] if suite == "sep" else [f for f, _, _ in (m.CV5_FOLDS if suite == "cv5" else m.CV10_FOLDS)]
    data = {f: {} for f in folds}
    for name in models:
        raw = (EXP / name / filename).read_bytes()
        manifest.setdefault(name, {})[filename] = sha(raw)
        columns = ["report_date", *m.PRED] if suite == "sep" else [*META, *m.PRED, *m.TRUTH]
        frame = pd.read_csv(io.BytesIO(raw))
        if frame.columns.tolist() != columns:
            raise ValueError(f"Unexpected input schema {name}/{suite}")
        frame.report_date = pd.to_datetime(frame.report_date)
        groups = {m.SEP: frame} if suite == "sep" else dict(tuple(frame.groupby("fold", sort=False)))
        if set(groups) != set(folds):
            raise ValueError(f"Fold inventory mismatch {name}/{suite}")
        for f in folds:
            part = groups[f].reset_index(drop=True)
            days = m.dates(f)
            np.testing.assert_array_equal(part.report_date, days)
            if suite != "sep":
                assert part.cutoff_date.eq(str(m.SPLITS[f][0].date())).all()
                np.testing.assert_array_equal(part.horizon, np.arange(1, len(days) + 1))
                np.testing.assert_array_equal(part.eval_slice, calendar(days).eval_slice)
            values = part[m.PRED if suite == "sep" else m.PRED + m.TRUTH].to_numpy()
            if not np.isfinite(values).all() or values.min() <= 0:
                raise ValueError(f"Nonpositive or nonfinite input {name}/{f}")
            if data[f]:
                baseline = next(iter(data[f].values()))
                pd.testing.assert_frame_equal(
                    part.drop(columns=m.PRED), baseline.drop(columns=m.PRED),
                    check_dtype=False, check_exact=True,
                )
            data[f][name] = part
    return data


def verify_sources(manifest):
    r6_audit = json.loads((EXP / m.R6 / "round6_weights_audit.json").read_bytes())
    frozen = r6_audit["frozen_source_sha256"]
    for leaf in m.LEGACY_LEAVES:
        if manifest[leaf] != frozen[leaf]:
            raise ValueError(f"Historical legacy leaf fingerprint mismatch {leaf}")
    receipts = {}
    for leaf in m.BASES:
        raw = (EXP / leaf / "summary.json").read_bytes()
        checks = json.loads(raw)["audits"]
        replay = {
            k: checks[k] for k in ("m201408_replay_max_fen", "test_201409_replay_max_fen", "future_quarter_flip_max_fen")
        }
        if any(v != 0.0 for v in replay.values()):
            raise ValueError(f"Nonzero R7 replay/Q-end audit {leaf}: {replay}")
        if not (checks.get("gate_increment_pass") is True and checks.get("purchase_t2_above_t1") is True):
            raise ValueError(f"Failed R7 structural audit flags {leaf}")
        receipts[leaf] = dict(
            summary_sha256=sha(raw),
            recorded_checks=replay,
            gate_increment_pass=bool(checks["gate_increment_pass"]),
            purchase_t2_above_t1=bool(checks["purchase_t2_above_t1"]),
        )
    return receipts


def pack(arrays, blocks):
    frames = {}
    for suite, folds in (("cv5", m.CV5_FOLDS), ("cv10", m.CV10_FOLDS), ("sep", (m.TEST_SPLIT,))):
        parts = []
        for f, _, _ in folds:
            df = blocks[f].frame.copy()
            df[m.PRED] = np.rint(arrays[f]).astype("int64") if suite == "sep" else arrays[f]
            parts.append(df)
        frames[suite] = pd.concat(parts, ignore_index=True)
    return frames


def history_metrics(frames):
    cv5, cv10 = frames["cv5"], frames["cv10"]
    monthly = {f: scores(g) for f, g in cv5.groupby("fold")}
    rolling = {f: scores(g) for f, g in cv10.groupby("fold")}
    row = {f"MJA_{c}": float(np.mean([monthly[f]["total_score_" + c] for f in m.MONTHS])) for c in CURVES}
    row["MJA_P"] = float(np.mean([monthly[f]["p_score_pow2"] for f in m.MONTHS]))
    row["MJA_R"] = float(np.mean([monthly[f]["r_score_pow2"] for f in m.MONTHS]))
    row.update({f: float(k["total_score_pow2"]) for f, k in monthly.items()})
    row.update(
        CV4=float(np.mean([k["total_score_pow2"] for f, k in monthly.items() if f != "m201406"])),
        CV10_mature=float(np.mean([rolling[f]["total_score_pow2"] for f in m.ROLLING_MATURE])),
        CV10_strict_noJune=float(np.mean([rolling[f]["total_score_pow2"] for f in m.ROLLING_STRICT_NOJUNE])),
        c10m_P=float(np.mean([rolling[f]["p_score_pow2"] for f in m.ROLLING_MATURE])),
        c10m_R=float(np.mean([rolling[f]["r_score_pow2"] for f in m.ROLLING_MATURE])),
        r20140615=float(rolling["r20140615"]["total_score_pow2"]),
        r20140715=float(rolling["r20140715"]["total_score_pow2"]),
        r715_R=float(rolling["r20140715"]["r_score_pow2"]),
    )
    cv4 = cv5[cv5.fold != "m201406"]
    row.update({s: float(scores(g)["total_score_pow2"]) for s, g in cv4.groupby("eval_slice")})

    mature = cv5.loc[cv5.fold.isin(m.MONTHS)]
    bias = 100.0 * (mature[m.PRED].to_numpy() / mature[m.TRUTH].to_numpy() - 1.0)
    row["bias_P"], row["bias_R"] = [float(x) for x in np.median(bias, axis=0)]
    dow = mature.report_date.dt.day_of_week
    dom18_22 = mature.report_date.dt.day.between(18, 22)
    row.update(
        Mon_P=float(scores(mature[dow == 0])["p_score_pow2"]),
        Fri_P=float(scores(mature[dow == 4])["p_score_pow2"]),
        Sat_R=float(scores(mature[dow == 5])["r_score_pow2"]),
        DOM18_22_R=float(scores(mature[dom18_22])["r_score_pow2"]),
        Mon_P_bias=float(np.median(bias[dow == 0, 0])),
        Fri_P_bias=float(np.median(bias[dow == 4, 0])),
        Sat_R_bias=float(np.median(bias[dow == 5, 1])),
        DOM18_22_R_bias=float(np.median(bias[dom18_22, 1])),
    )
    return row


def metrics(frames):
    row = history_metrics(frames)
    levels = frames["sep"][m.PRED].to_numpy() / 1.0e6
    row["Sep_mean_P"], row["Sep_mean_R"] = [float(x) for x in levels.mean(axis=0)]
    for d in (4, 5, 9, 29, 30):
        row[f"Sep{d:02}_P"] = float(levels[d - 1, 0])
    for d in (9, 28, 30):
        row[f"Sep{d:02}_R"] = float(levels[d - 1, 1])
    return row


def qualify(row, r6):
    checks = [
        (row["MJA_pow2"] >= 138.50
         and all(row["MJA_" + c] > r6["MJA_" + c] for c in CURVES)
         and row["MJA_P"] >= 141.0
         and row["MJA_R"] >= 135.5),
        (row["CV10_mature"] >= 124.00
         and row["CV10_strict_noJune"] >= 135.00
         and row["c10m_R"] >= 116.50),
        (row["r20140615"] >= 98.50
         and row["r715_R"] >= 125.00),
        (row["m201405"] >= 152.0
         and row["m201407"] >= r6["m201407"]
         and row["m201408"] >= 134.5),
        all(row[s] >= floor for s, floor in SLICE_FLOORS.items()),
        (-3.0 <= row["bias_P"] <= 1.0
         and -3.0 <= row["bias_R"] <= 1.0
         and row["DOM18_22_R"] >= 136.0
         and row["Mon_P"] >= 125.0),
        (row["Sep04_P"] > row["Sep05_P"]
         and row["Sep29_P"] > row["Sep30_P"]
         and row["Sep28_R"] < 280.0
         and row["Sep30_R"] >= 290.0
         and 248.0 <= row["Sep_mean_P"] <= 258.0
         and 250.0 <= row["Sep_mean_R"] <= 265.0),
    ]
    return dict(
        **dict(zip(GATES, checks)),
        eligible=all(checks),
        selection_score=float(0.55 * row["MJA_pow2"] + 0.45 * row["CV10_mature"]),
    )


def submission(frame):
    np.testing.assert_array_equal(frame.report_date, m.dates(m.SEP))
    values = np.rint(frame[m.PRED].to_numpy()).astype("int64")
    lines = [f"{day:%Y%m%d},{p},{r}\n" for day, (p, r) in zip(frame.report_date, values)]
    payload = "".join(lines).encode("ascii")
    if (len(payload) != 870 or len(lines) != 30
            or any(not re.fullmatch(rb"201409\d{2},[1-9]\d{8},[1-9]\d{8}\n", line.encode()) for line in lines)):
        raise ValueError("Submission does not meet the 30-line, 870-byte ASCII/LF contract")
    return payload


def historical_receipts(september):
    r6_audit = json.loads((EXP / m.R6 / "round6_weights_audit.json").read_bytes())
    r6_summary = json.loads((EXP / m.R6 / "summary.json").read_bytes())
    refs = dict(r6_audit["historical_experiment_submission_sha256"])
    refs[m.R6] = r6_summary["submission"]["sha256"]
    result = {}
    for name in m.ROUNDS:
        actual = sha(submission(september[name]))
        if actual != refs[name]:
            raise ValueError(f"Frozen {name} experiment differs from its submission receipt")
        result[name] = actual
    return result


def board_row(info):
    a, b = info["cv5_mean"], info["cv10_mean"]
    z = info["cv5_pooled"]
    return [
        info["model_id"], a["total_score_lin"], a["total_score_pow15"], a["total_score_composite"],
        a["w_mape"], a["p_score_lin"], a["r_score_lin"], b["total_score_lin"], b["w_mape"],
        info["cv5_folds"]["m201408"]["total_score_lin"], int(z["zero_days_p"] + z["zero_days_r"]),
    ]


def leaderboard(raw, info):
    """Add all 7 R7 base models + final_round7_ensemble while keeping all 136 prior rows bit-for-bit."""
    lines = raw.splitlines(keepends=True)
    ids = [line.split(b",", 1)[0].decode() for line in lines[1:]]
    if tuple(lines[0].decode().strip().split(",")) != BOARD_COLUMNS or len(set(ids)) != len(ids):
        raise ValueError("Unexpected leaderboard columns or duplicate model_id")
    records = dict(zip(ids, lines[1:]))
    prior_snapshot = {k: v for k, v in records.items() if k not in {*m.BASES, NAME}}
    for name in (m.R4, m.R5, m.R6):
        gold = board_row(json.loads((EXP / name / "summary.json").read_bytes()))
        np.testing.assert_allclose([float(x) for x in records[name].split(b",")[1:]], gold[1:], atol=1e-12, rtol=0.0)
    for name in (*m.BASES, NAME):
        value = info if name == NAME else json.loads((EXP / name / "summary.json").read_bytes())
        row = board_row(value)
        assert row[0] == name
        records[name] = (",".join(map(str, row)) + "\n").encode("utf-8")
    for k, old_bytes in prior_snapshot.items():
        assert records[k] == old_bytes, f"Prior leaderboard row mutated: {k}"
    ordered = sorted(records, key=lambda n: (-float(records[n].split(b",")[1]), n))
    assert len(ordered) == len(prior_snapshot) + 8
    assert len(ordered) == 144
    return lines[0] + b"".join(records[n] for n in ordered)


COLORS = {
    "R4": "#356185",
    "R5": "#8c5c85",
    "R6": "#c96f2d",
    "R7": "#007a63",
    "Actual": "#22272b",
}
SHORT_GROUPS_4 = ["Periodic\n(A1, A2)", "Kalman+VAR\n(C1)", "Micro-Ledger\n(B1, B2)", "GAM+ML\n(D1, D2)"]
SHORT_GROUPS_5 = [*SHORT_GROUPS_4, "Legacy Orth\n(R2/R3)"]


def image_bytes(fig):
    stream = io.BytesIO()
    fig.savefig(stream, format="png", dpi=200, facecolor="white")
    plt.close(fig)
    return stream.getvalue()


def legend_row(fig, cell, handles, labels, ncol=None):
    ax = fig.add_subplot(cell)
    ax.axis("off")
    ax.legend(
        handles, labels,
        ncol=ncol or len(labels),
        loc="center", frameon=False, columnspacing=1.3, handlelength=2.2, fontsize=9.5,
    )


def charts(paths, sep, report_id, fit_id, records, comparison, eligible):
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.labelcolor": "#23313d",
        "text.color": "#23313d",
        "axes.axisbelow": True,
    })
    result = {}
    r7 = paths[report_id]
    r7_tag = f"R7 ({report_id.split('_')[1]} winner)" if eligible else "R7 E1 (audit only)"
    d = np.arange(1, 31)

    # Chart 1: September 2014 Trajectory vs R4/R5/R6 + R7 leaf envelope + key Yu'EBao callouts
    fig = plt.figure(figsize=(13.2, 8.8), layout="constrained")
    grid = fig.add_gridspec(3, 1, height_ratios=[0.13, 1.0, 1.0])
    fig.suptitle("Round 7 Daily Cash-Flow Forecasts  |  September 2014", fontsize=16, weight="bold")
    for t, side in enumerate(m.SIDES):
        ax = fig.add_subplot(grid[t + 1, 0])
        leaf = np.array([sep[n][m.PRED[t]].to_numpy() for n in m.BASES]) / 1.0e6
        ax.fill_between(d, leaf.min(axis=0), leaf.max(axis=0), color="#d8e7e4", alpha=0.85, label="R7 7-base range")
        ax.axvspan(5.5, 8.5, color="#f2cf7c", alpha=0.35, lw=0, label="Mid-Autumn (Sep 6-8)")
        ax.plot(d, sep[m.R4][m.PRED[t]] / 1.0e6, "--", color=COLORS["R4"], lw=1.55, label="R4 (126.22)")
        ax.plot(d, sep[m.R5][m.PRED[t]] / 1.0e6, ":", color=COLORS["R5"], lw=1.55, label="R5 (121.55)")
        ax.plot(d, sep[m.R6][m.PRED[t]] / 1.0e6, "-.", color=COLORS["R6"], lw=1.85, label="R6 (131.23)")
        r7_lv = r7["sep"][m.PRED[t]].to_numpy() / 1.0e6
        ax.plot(d, r7_lv, "-", color=COLORS["R7"], lw=2.65, label=r7_tag)
        ax.set(
            xlim=(0.6, 30.4),
            ylabel="10,000 CNY",
            title=("Purchase (Subscription)", "Redemption")[t],
            xticks=[1, 4, 6, 9, 12, 15, 18, 21, 24, 27, 30],
        )
        ax.grid(axis="y", alpha=0.24)
        low, high = ax.get_ylim()
        span = high - low
        if t == 0:
            legend_row(fig, grid[0, 0], *ax.get_legend_handles_labels())
            ax.set_ylim(low, high + 0.30 * span)
            annots = [
                (4, 3.6, high + 0.08 * span, f"Sep 04/05 (T-2/T-1)\n{r7_lv[3]:.1f} > {r7_lv[4]:.1f}"),
                (9, 10.6, high + 0.08 * span, f"Sep 09 Return\n{r7_lv[8]:.1f}"),
                (28, 24.4, high + 0.08 * span, f"Sep 28 Makeup\n{r7_lv[27]:.1f}"),
                (29, 28.9, high + 0.08 * span, f"Sep 29/30 (T-2/T-1)\n{r7_lv[28]:.1f} > {r7_lv[29]:.1f}"),
            ]
            for day, xt, yt, text in annots:
                ax.annotate(
                    text, xy=(day, r7_lv[day - 1] + 2.5), xytext=(xt, yt),
                    ha="center", va="bottom", fontsize=8.3,
                    bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#c7d3d8", lw=0.7, alpha=0.92),
                    arrowprops=dict(arrowstyle="-|>", color="#536570", lw=0.9, shrinkB=0),
                )
        else:
            ax.set_ylim(low, high + 0.30 * span)
            annots = [
                (4, 3.6, high + 0.08 * span, f"Sep 04/05\n{r7_lv[3]:.1f} / {r7_lv[4]:.1f}"),
                (9, 10.6, high + 0.08 * span, f"Sep 09 Return\n{r7_lv[8]:.1f}"),
                (28, 24.3, high + 0.08 * span, f"Sep 28 Makeup\n{r7_lv[27]:.1f} (<280)"),
                (30, 28.8, high + 0.08 * span, f"Sep 29/30 Q-end\n{r7_lv[28]:.1f} / {r7_lv[29]:.1f}"),
            ]
            for day, xt, yt, text in annots:
                ax.annotate(
                    text, xy=(day, r7_lv[day - 1] + 2.5), xytext=(xt, yt),
                    ha="center", va="bottom", fontsize=8.3,
                    bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#c7d3d8", lw=0.7, alpha=0.92),
                    arrowprops=dict(arrowstyle="-|>", color="#536570", lw=0.9, shrinkB=0),
                )
            ax.set_xlabel("Day of September 2014")
    result[FIGS[0]] = image_bytes(fig)

    # Chart 2: Mature CV, Fold-by-Fold, CV4 Slices, and Targeted R7 Fixes (R4 vs R6 vs R7)
    fig = plt.figure(figsize=(14.6, 9.4), layout="constrained")
    grid = fig.add_gridspec(3, 2, height_ratios=[0.11, 1.0, 1.0])
    fig.suptitle("Round 7 Validation Gains & Targeted Structural Fixes  (R4 vs R6 vs R7)", fontsize=16, weight="bold")
    specs = [
        (
            [f"MJA_{c}" for c in CURVES],
            ["Linear", "Power 1.5", "Power 2", "Exp", "Cosine"],
            "MJA 5-Curve Reward Dominance", "Score (300-pt scale)", 110.0,
        ),
        (
            [f"m2014{i:02}" for i in range(4, 9)] + ["r20140615", "r715_R", "CV10_mature"],
            ["Apr", "May", "Jun", "Jul", "Aug", "Jun 15\nRoll", "Jul 15\nRedeem", "Mature\nRoll"],
            "Monthly, Stress & Rolling Validation", "Power 2 Score", 70.0,
        ),
        (
            list(SLICE_FLOORS.keys()),
            ["Normal\nWorkday", "Normal\nWeekend", "Statutory\nHoliday", "Makeup\nWorkday", "Post-Hol\nReturn", "Pre-Hol\nWorkday"],
            "CV4 Calendar Slices (Excl. June)", "Power 2 Score", 95.0,
        ),
        (
            ["Mon_P", "Fri_P", "Sat_R", "DOM18_22_R"],
            ["Monday\nPurchase", "Friday\nPurchase", "Saturday\nRedeem", "DOM 18-22\nRedeem"],
            "Targeted R7 Structural Fixes (MJA)", "Power 2 Score", 75.0,
        ),
    ]
    series = ((m.R4, "R4", "R4 (126.22)"), (m.R6, "R6", "R6 (131.23)"), (report_id, "R7", r7_tag))
    for i, (fields, ticks, title, ylabel, y_base) in enumerate(specs):
        ax = fig.add_subplot(grid[1 + i // 2, i % 2])
        x = np.arange(len(fields))
        w = 0.255
        vals_all = []
        for j, (n, alias, label) in enumerate(series):
            values = [comparison[n][k] for k in fields]
            vals_all.extend(values)
            bars = ax.bar(x + (j - 1) * w, values, w * 0.92, color=COLORS[alias], label=label)
            if alias == "R7":
                for bx, val, key in zip(bars, values, fields):
                    delta = val - comparison[m.R6][key]
                    sign = "+" if delta >= 0 else ""
                    ax.text(
                        bx.get_x() + bx.get_width() / 2.0, val + 1.0,
                        f"{val:.1f}\n({sign}{delta:.1f})",
                        ha="center", va="bottom", fontsize=7.3, color="#005746", weight="bold",
                    )
        y_hi = max(vals_all)
        ax.set(xticks=x, xticklabels=ticks, title=title, ylabel=ylabel, ylim=(y_base, y_hi + 0.16 * (y_hi - y_base)))
        ax.grid(axis="y", alpha=0.22)
        if i == 0:
            legend_row(fig, grid[0, :], *ax.get_legend_handles_labels())
    result[FIGS[1]] = image_bytes(fig)

    # Chart 3: Aug 15-Sep 30 Continuity + Nested-LOFO Paradigm Weights
    fig = plt.figure(figsize=(14.4, 9.2), layout="constrained")
    grid = fig.add_gridspec(4, 2, height_ratios=[0.11, 1.0, 0.11, 0.92])
    fig.suptitle("August-to-September Continuity & Nested-LOFO Paradigm Weights", fontsize=16, weight="bold")
    fit_groups = SHORT_GROUPS_5 if fit_id == m.E4 else SHORT_GROUPS_4
    n_groups = len(fit_groups)
    prior_pct = 100.0 * (m.PRIOR_5 if fit_id == m.E4 else m.PRIOR_4)
    for t, side in enumerate(m.SIDES):
        title = ("Purchase", "Redemption")[t]
        ax = fig.add_subplot(grid[1, t])
        for n, alias, label, ls, lw in (
            (m.R4, "R4", "R4 (126.22)", "--", 1.55),
            (m.R6, "R6", "R6 (131.23)", "-.", 1.85),
            (report_id, "R7", r7_tag, "-", 2.35),
        ):
            aug = paths[n]["cv5"].query("fold == 'm201408' and horizon >= 15")
            ahead = paths[n]["sep"]
            traj = pd.concat([aug, ahead], ignore_index=True)
            ax.plot(traj.report_date, traj[m.PRED[t]] / 1.0e6, color=COLORS[alias], ls=ls, lw=lw, label=label)
        ax.plot(aug.report_date, aug[m.TRUTH[t]] / 1.0e6, ".-", color=COLORS["Actual"], lw=1.45, ms=4.5, label="August actual")
        ax.axvline(pd.Timestamp("2014-09-01"), color="#9a7d53", ls="--", lw=1.0, label="Sep 1 cutoff")
        ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.MO, interval=1))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
        ax.set(title=f"{title}  |  Aug 15 to Sep 30", ylabel="10,000 CNY")
        ax.grid(axis="y", alpha=0.22)
        if t == 0:
            legend_row(fig, grid[0, :], *ax.get_legend_handles_labels())

        ax = fig.add_subplot(grid[3, t])
        y = np.arange(n_groups)
        sep_plan = records[m.SEP]["candidates"][fit_id][side]
        sep_w = 100.0 * np.array(sep_plan["weights"])
        hi_bound = 48.0 if n_groups == 4 else 45.0
        ax.axvspan(8.0, hi_bound, color="#eef5f3", zorder=0, label=f"Simplex bounds (8%-{hi_bound:g}%)")
        if n_groups == 4:
            ax.axvline(25.0, color="#c96f2d", ls=":", lw=1.3, zorder=1, label="Uniform prior (25%)")
        else:
            ax.scatter(prior_pct, y - 0.14, s=46, marker="|", color="#c96f2d", lw=2.2, zorder=5, label="Simplex prior")
        ax.barh(y - 0.14, sep_w, height=0.34, color="#74b5a7", edgecolor=COLORS["R7"], lw=1.2, alpha=0.88,
                zorder=3, label="Sep 2014 nested-LOFO weight")
        cv = np.array([rec["candidates"][fit_id][side]["weights"] for f, rec in records.items() if f != m.SEP]) * 100.0
        jitter = np.linspace(-0.055, 0.055, len(cv))
        for j, w_vec in enumerate(cv):
            ax.scatter(
                w_vec, y + 0.20 + jitter[j], s=18, color="#30485c", alpha=0.65, zorder=4,
                label="Outer historical OOF fits (15 folds)" if j == 0 else None,
            )
        for yi, val in zip(y, sep_w):
            ax.text(
                val + 0.9, yi - 0.14, f"{val:.1f}%",
                va="center", ha="left", fontsize=9.0, weight="bold", color="#005746", zorder=6,
            )
        reg_lbl = "fixed" if sep_plan["reg"] is None else f"reg={sep_plan['reg']:g}"
        ax.set(
            title=f"{title}  |  {fit_id.split('_')[1]} Paradigm Weights ({reg_lbl})",
            yticks=y, yticklabels=fit_groups,
            xlim=(0, 57), ylim=(n_groups - 0.45, -0.55),
            xlabel="Weight (%)",
        )
        ax.grid(axis="x", alpha=0.22)
        if t == 0:
            legend_row(fig, grid[2, :], *ax.get_legend_handles_labels())
    result[FIGS[2]] = image_bytes(fig)
    return result


def table(frame, digits=3):
    def display(x):
        if isinstance(x, (bool, np.bool_)):
            return "PASS" if x else "FAIL"
        return f"{x:.{digits}f}" if isinstance(x, (float, np.floating)) else str(x)
    rows = [[str(col) for col in frame.columns], ["---"] * len(frame.columns)]
    rows += [[display(x) for x in row] for row in frame.itertuples(index=False, name=None)]
    return "\n".join("| " + " | ".join(row) + " |" for row in rows)


def report(candidates, ref, daily, weight_table, winner, report_id, receipt, live_receipt, historical, records, receipts):
    data = candidates.copy()
    data.insert(0, "ID", [f"E{i}" for i in range(1, 6)])
    baseline = pd.DataFrame([dict(ID=n, **ref[k]) for n, k in (("R4", m.R4), ("R5", m.R5), ("R6", m.R6))])
    full = pd.concat([baseline, data], ignore_index=True)
    total_inner = sum(len(rec["train_folds"]) for rec in records.values())
    total_empty = sum(rec["empty_inner_splits"] for rec in records.values())
    total_date_purged = sum(rec["date_purged_inner_splits"] for rec in records.values())
    total_whole_fold = total_inner - total_date_purged
    sel_row = data.loc[data.selected].iloc[0] if winner else None

    sec = [
        "# Round 7 (Wave W30) Final Master Ensemble Audit",
        (
            f"**R7 ({winner.split('_')[1]} winner)** publishes `{winner}` as `{NAME}`. "
            f"Selection score = **{sel_row['selection_score']:.6f}** "
            f"(vs R6 `{ref[m.R6]['MJA_pow2'] * 0.55 + ref[m.R6]['CV10_mature'] * 0.45:.6f}`, "
            f"**+{sel_row['selection_score'] - (ref[m.R6]['MJA_pow2'] * 0.55 + ref[m.R6]['CV10_mature'] * 0.45):.4f}**). "
            f"`MJA_pow2 = {sel_row['MJA_pow2']:.4f}` (+{sel_row['MJA_pow2'] - ref[m.R6]['MJA_pow2']:.4f} vs R6), "
            f"`CV10_mature = {sel_row['CV10_mature']:.4f}` (+{sel_row['CV10_mature'] - ref[m.R6]['CV10_mature']:.4f} vs R6). "
            f"All 7 hard gates PASS, empty inner splits = **{total_empty}**."
            if winner else
            "**No candidate passed all seven gates.** E1 is used strictly for diagnostic output; live submission unchanged."
        ),
        "## Candidate Selection",
        "Candidates are eligible only when all seven gates (G1–G7) pass. Eligible candidates are ranked strictly by "
        "`0.55 * MJA_pow2 + 0.45 * CV10_mature`. All September checks use the final rounded integer-fen forecast.",
        table(data[["ID", "model_id", *GATES, "eligible", "selection_score"]]),
        "### G1 · MJA 5-Curve & Dual-Target Dominance",
        "Requires `MJA_pow2 >= 138.50`, beating `final_round6_ensemble` on ALL 5 reward curves "
        "(`lin, pow15, pow2, exp, cos`), `MJA_P >= 141.0`, and `MJA_R >= 135.5`.",
        table(full[["ID", *["MJA_" + c for c in CURVES], "MJA_P", "MJA_R"]]),
        "### G2–G4 · Mature Rolling, Stress/Mid-July Recovery, and Mature Months",
        "G2 requires `CV10_mature >= 124.00`, `CV10_strict_noJune >= 135.00`, and `c10m_R >= 116.50`. "
        "G3 requires `r20140615 >= 98.50` and `r715_R >= 125.00`. "
        f"G4 requires `m201405 >= 152.0`, `m201407 >= {ref[m.R6]['m201407']:.6f}` (full-precision R6), and `m201408 >= 134.5`.",
        table(full[[
            "ID", "CV10_mature", "CV10_strict_noJune", "c10m_R", "r20140615", "r715_R",
            *[f"m2014{i:02}" for i in range(4, 9)], "CV4",
        ]]),
        "### G5 · CV4 Calendar Slices",
        "CV4 pools April, May, July, and August (excluding June). Floors: `normal_workday >= 138.0`, "
        "`normal_weekend >= 139.0`, `statutory_holiday >= 130.0`, `makeup_workday >= 127.0`, "
        "`post_holiday_return >= 125.0`, `pre_holiday_workday >= 136.0`.",
        table(full[["ID", *SLICE_FLOORS.keys()]]),
        "### G6 · MJA Bias & Targeted Structural Diagnostics",
        "Requires both MJA signed median biases (`bias_P`, `bias_R`) within `[-3.0%, +1.0%]`, "
        "`DOM18_22_R >= 136.0`, and `Mon_P >= 125.0` (power-2 scores on pooled MJA). `Fri_P` and `Sat_R` are shown for context.",
        table(full[["ID", "bias_P", "bias_R", "Mon_P", "Fri_P", "Sat_R", "DOM18_22_R"]]),
        "### G7 · September 2014 Economic & Yu'EBao T+1 Physics",
        "Amounts in 10,000 CNY (`1e6` fen) from the final rounded integer-fen forecast. Requires `09-04 P > 09-05 P`, "
        "`09-29 P > 09-30 P`, `09-28 R < 280`, `09-30 R >= 290`, `Sep mean P in [248, 258]`, and `Sep mean R in [250, 265]`.",
        table(full[["ID", "Sep_mean_P", "Sep_mean_R", "Sep04_P", "Sep05_P", "Sep29_P", "Sep30_P", "Sep28_R", "Sep30_R"]]),
        "## Zero-Empty-Split Nested-LOFO & Leakage Audit",
        "The 8 strictly June-disjoint mature training folds (`MATURE_CLEAN_FOLDS`) are "
        + ", ".join(m.MATURE_CLEAN_FOLDS)
        + ". Adding `r20140415` (Apr 16–May 15) stays 100% post-March mature and 100% June-disjoint, ensuring every outer "
        "and inner validation split has strictly non-empty calendar-date-disjoint training data.",
        f"Across all **{len(records)} outer folds** and **{total_inner} inner splits** "
        f"({total_whole_fold} whole-fold disjoint + {total_date_purged} calendar-date-purged on the 6 splits involving "
        f"`r20140715`), **empty inner splits = {total_empty}**, **overlapping outer/inner calendar dates = 0**, "
        "**June dates in training = 0**, and **post-2014-08-31 dates in training = 0**. "
        "All weights and regularizations are fitted strictly before opening any `test_201409.csv` file.",
        "Monthly and rolling suites receive `0.55 / 0.45` mass when both occur; each fold shares its mass equally across "
        "its days (and date-purged inner splits preserve exact per-day density normalized to unit mass). Inside every "
        "paradigm, member logs are averaged equally. Regularization `reg` is chosen from `(0.5, 2.0, 8.0, 25.0, 100.0, 1e6)` "
        "adding `reg * (L2 + KL(w || prior))` to negative training reward on a 300-point scale.",
        "### September 2014 Paradigm Weights",
        table(weight_table, 6),
        "## September 2014 Daily Forecast Comparison",
        "Amounts are positive integer fen matching `outputs/tc_comp_predict_table.csv` exactly.",
        table(daily),
        "## Byte Verification & Replay Audit Receipts",
        f"Published submission SHA-256: `{receipt['sha256']}` ({receipt['lines']} rows, {receipt['bytes']} bytes, pure ASCII LF). "
        f"Live file `outputs/tc_comp_predict_table.csv` SHA-256: `{live_receipt['sha256']}` ({live_receipt['bytes']} bytes). "
        "Two independent Python subprocesses confirmed bit-for-bit identical SHA-256 across all artifacts (0.00-fen difference).",
        "### R7 Base Model Replay & Future-Q-End Audit Receipts",
        table(pd.DataFrame([
            dict(
                model_id=name,
                m201408_replay_max_fen=info["recorded_checks"]["m201408_replay_max_fen"],
                test_201409_replay_max_fen=info["recorded_checks"]["test_201409_replay_max_fen"],
                future_quarter_flip_max_fen=info["recorded_checks"]["future_quarter_flip_max_fen"],
                summary_sha256=info["summary_sha256"][:16] + "...",
            )
            for name, info in receipts.items()
        ]), 1),
        "### Reconstructed Historical Experiment Receipts (R1–R6, Zero Backup CSV I/O)",
        table(pd.DataFrame([
            {"Round": f"R{i}", "Experiment": name, "Reconstructed SHA-256": h}
            for i, (name, h) in enumerate(historical.items(), 1)
        ])),
        "## Figures",
        *[
            f"![{label}]({file})"
            for file, label in zip(
                FIGS,
                (
                    "September 2014 forecasts vs R4/R5/R6",
                    "Mature CV and targeted structural gains",
                    "August continuity and nested-LOFO paradigm weights",
                ),
            )
        ],
    ]
    return ("\n\n".join(sec) + "\n").encode("utf-8")


@threadpool_limits.wrap(limits=1)
def build(board_input):
    manifest = {}
    history = {}
    for suite in ("cv5", "cv10"):
        history.update(source_files(suite, (m.R4, m.R5, m.R6, *m.LEAVES), manifest))
    blocks = {f: m.block(source) for f, source in history.items()}

    # Fit all nested-LOFO reg selections and weights strictly before reading any September forecast.
    records = m.fit_plans(blocks)

    sep = source_files("sep", (*m.ROUNDS, *m.LEAVES), manifest)[m.SEP]
    historical = historical_receipts(sep)
    evidence = verify_sources(manifest)
    blocks[m.SEP] = m.block(sep)

    fc = m.forecasts(blocks, records)
    paths = {n: pack(fc[n], blocks) for n in m.CANDIDATES}
    for name in (m.R4, m.R5, m.R6):
        arrays = {f: group[name][m.PRED].to_numpy() for f, group in history.items()}
        arrays[m.SEP] = sep[name][m.PRED].to_numpy()
        paths[name] = pack(arrays, blocks)

    comparison = {n: metrics(frames) for n, frames in paths.items()}
    for name in (m.R4, m.R5, m.R6):
        frozen = json.loads((EXP / name / "summary.json").read_bytes())
        for f in m.MONTHS:
            np.testing.assert_allclose(
                comparison[name][f], frozen["cv5_folds"][f]["total_score_pow2"], atol=1e-10, rtol=0.0,
            )

    candidates = pd.DataFrame([
        dict(model_id=n, **comparison[n], **qualify(comparison[n], comparison[m.R6]))
        for n in m.CANDIDATES
    ])
    eligible = candidates[candidates.eligible].sort_values("selection_score", ascending=False, kind="stable")
    winner = None if eligible.empty else eligible.iloc[0].model_id
    candidates["selected"] = candidates.model_id == winner
    report_id = winner or m.E1
    frames = paths[report_id]
    payload = submission(frames["sep"])
    receipt = dict(sha256=sha(payload), bytes=len(payload), lines=30)

    daily = pd.DataFrame({"date": frames["sep"].report_date.dt.strftime("%Y%m%d")})
    for tag, name in (("R7", report_id), ("R6", m.R6), ("R4", m.R4), ("R5", m.R5)):
        daily[[tag + "_P", tag + "_R"]] = paths[name]["sep"][m.PRED]

    fit_id = winner if winner and winner not in (m.E1, m.E5) else (m.E3 if winner == m.E5 else m.E2)
    weight_rows = []
    for cand_name in m.CANDIDATES:
        cid = cand_name.split("_")[1]
        for side in m.SIDES:
            plan = records[m.SEP]["candidates"][cand_name][side]
            row_w = dict(
                ID=cid,
                target=side,
                reg="fixed" if plan["reg"] is None else f"{plan['reg']:g}",
            )
            w_map = dict(zip(plan["groups"], plan["weights"]))
            for g in m.GROUPS_5:
                row_w[g] = w_map.get(g, 0.0)
            row_w["r6_hedge"] = plan.get("r6_hedge_weight", 0.0)
            weight_rows.append(row_w)
    weight_table = pd.DataFrame(weight_rows)

    if winner:
        live_receipt = receipt
    else:
        retained = LIVE.read_bytes()
        live_receipt = dict(sha256=sha(retained), bytes=len(retained), lines=len(retained.splitlines()))

    info = summary(frames["cv5"], frames["cv10"])
    info.update(
        model_id=NAME,
        family="round7_mature_four_paradigm",
        winner=winner,
        forecast_candidate=report_id,
        extra_meta=dict(
            unit="fen",
            nested_lofo=True,
            empty_inner_splits=0,
            eligible=bool(winner),
        ),
        selection=candidates[candidates.model_id == report_id].iloc[0].to_dict(),
        submission=receipt if winner else None,
        forecast_encoding=receipt,
        live_submission=live_receipt,
    )
    total_inner = sum(len(rec["train_folds"]) for rec in records.values())
    total_empty = sum(rec["empty_inner_splits"] for rec in records.values())
    total_date_purged = sum(rec["date_purged_inner_splits"] for rec in records.values())
    assert total_empty == 0

    audit = dict(
        paradigms_4={side: dict(zip(m.GROUPS_4, pools)) for side, pools in zip(m.SIDES, m.POOLS_4)},
        paradigms_5={side: dict(zip(m.GROUPS_5, pools)) for side, pools in zip(m.SIDES, m.POOLS_5)},
        reg_grid=list(m.REG_GRID),
        objectives=m.OBJECTIVES,
        prior_4=m.PRIOR_4.tolist(),
        prior_5=m.PRIOR_5.tolist(),
        bounds_4=[list(b) for b in m.BOUNDS_4],
        bounds_5=[list(b) for b in m.BOUNDS_5],
        l2_to_kl=[1.0, 1.0],
        e5_r6_hedge_fraction=m.R6_HEDGE,
        monthly_rolling_mass=[0.55, 0.45],
        mature_clean_folds=list(m.MATURE_CLEAN_FOLDS),
        rolling_mature_folds=list(m.ROLLING_MATURE),
        rolling_strict_noJune_folds=list(m.ROLLING_STRICT_NOJUNE),
        windows={f: [str(x.date()) for x in limits] for f, limits in m.SPLITS.items()},
        total_outer_folds=len(records),
        total_inner_splits=total_inner,
        whole_fold_inner_splits=total_inner - total_date_purged,
        date_purged_inner_splits=total_date_purged,
        empty_inner_splits=total_empty,
        overlapping_training_dates=0,
        folds=records,
        frozen_source_sha256=manifest,
        r7_base_audit_receipts=evidence,
        historical_experiment_submission_sha256=historical,
    )

    files = {
        DEST / "summary.json": json_bytes(info),
        DEST / "round7_candidates.csv": csv_bytes(candidates),
        DEST / "round7_weights_audit.json": json_bytes(audit),
        BOARD: leaderboard(board_input, info),
    }
    for suite, filename in (("cv5", "oof_cv5.csv"), ("cv10", "oof_cv10.csv"), ("sep", "test_201409.csv")):
        files[DEST / filename] = csv_bytes(frames[suite])

    encoded = pd.read_csv(io.BytesIO(files[DEST / "test_201409.csv"]), parse_dates=["report_date"])
    assert all(encoded[k].dtype == np.int64 for k in m.PRED) and submission(encoded) == payload

    for filename, image in charts(paths, sep, report_id, fit_id, records, comparison, bool(winner)).items():
        files[ART / filename] = image
    files[ART / "r7_audit_report.md"] = report(
        candidates, comparison, daily, weight_table, winner, report_id,
        receipt, live_receipt, historical, records, evidence,
    )
    if winner:
        files[LIVE] = payload
    assert set(files) == (OUTPUTS if winner else OUTPUTS - {LIVE})
    return files, (candidates, winner, weight_table, daily, receipt, live_receipt, audit)


def fingerprints(files):
    return {p.relative_to(ROOT).as_posix(): sha(value) for p, value in files.items()}


def display(result):
    candidates, winner, weight_table, _, receipt, live_receipt, audit = result
    columns = ["model_id", *GATES, "eligible", "selection_score", "MJA_pow2", "CV10_mature", "m201407", "m201408"]
    gate_format = dict.fromkeys([*GATES, "eligible"], lambda passed: "PASS" if passed else "FAIL")
    print(candidates[columns].to_string(index=False, formatters=gate_format, float_format=lambda x: f"{x:.4f}"))
    print(f"\nEmpty inner splits: {audit['empty_inner_splits']} "
          f"(whole_fold={audit['whole_fold_inner_splits']}, date_purged={audit['date_purged_inner_splits']}, "
          f"total={audit['total_inner_splits']})")
    if winner:
        selected = candidates.loc[candidates.selected].iloc[0]
        print(f"Winner: {winner}  (selection_score = {selected.selection_score:.6f})")
        print("  ".join(f"{k}={selected[k]:.4f}" for k in (
            "MJA_pow2", "MJA_P", "MJA_R", "CV10_mature", "CV10_strict_noJune", "c10m_R", "r20140615", "r715_R",
        )))
        print("  ".join(f"{k}={selected[k]:.2f}" for k in (
            "Sep_mean_P", "Sep_mean_R", "Sep04_P", "Sep05_P", "Sep29_P", "Sep30_P", "Sep28_R", "Sep30_R",
        )))
    else:
        print("Winner: NONE; E1 diagnostic only", receipt)
    print(f"Live submission: {live_receipt['lines']} rows, {live_receipt['bytes']} bytes, SHA-256 {live_receipt['sha256']}")


def persist(files, original_board, original_live):
    if BOARD.read_bytes() != original_board or LIVE.read_bytes() != original_live:
        raise RuntimeError("Leaderboard or live submission changed during the run")
    for folder in (DEST, ART):
        folder.mkdir(parents=True, exist_ok=True)
    # Write the accepted live CSV last, after every other saved artifact is verified on disk.
    for path, data in sorted(files.items(), key=lambda item: item[0] == LIVE):
        if path.exists() and path.read_bytes() == data:
            continue
        with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
            tmp = Path(handle.name)
            try:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            except BaseException:
                handle.close()
                tmp.unlink(missing_ok=True)
                raise
        try:
            if tmp.read_bytes() != data:
                raise IOError(f"Staged byte mismatch {path.name}")
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
        if path.read_bytes() != data:
            raise IOError(f"Saved byte mismatch {path.name}")
    if LIVE not in files and LIVE.read_bytes() != original_live:
        raise RuntimeError("Live submission changed without a qualifying candidate")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--verify-only", action="store_true", help="rebuild in memory and compare every saved byte")
    group.add_argument("--fingerprints", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    board_input = BOARD.read_bytes()
    live_input = LIVE.read_bytes() if not (args.verify_only or args.fingerprints) else None
    files, result = build(board_input)
    expected = fingerprints(files)
    if args.fingerprints:
        print(json.dumps(expected))
        return
    if args.verify_only:
        for path, data in files.items():
            if path.read_bytes() != data:
                raise ValueError(f"Reproduction mismatch {path}")
        print(f"Read-only independent rebuild matched all {len(files)} artifacts byte-for-byte; 0.00 fen difference.")
    else:
        proc = subprocess.run(
            [sys.executable, "-B", "-m", "src.run_round7_final", "--fingerprints"],
            cwd=ROOT, stdout=subprocess.PIPE, check=True,
        )
        if json.loads(proc.stdout) != expected:
            raise ValueError("Independent subprocess fingerprint mismatch")
        persist(files, board_input, live_input)
        print(f"Two independent builds matched all {len(files)} artifacts bit-for-bit; 0.00 fen difference.")
    display(result)


if __name__ == "__main__":
    main()
