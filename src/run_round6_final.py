"""Finalize W28B from the frozen W28 candidates. Run with the project venv and -B."""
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
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import ensemble_round6_final as m
from .run_r6_w27a import CURVES, scores, summary


ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
NAME = "final_round6_ensemble"
DEST = EXP / NAME
ART = ROOT / "outputs/final_audit_r6"
LIVE = ROOT / "outputs/tc_comp_predict_table.csv"
BOARD = EXP / "leaderboard.csv"
FIGS = ("r6_sep2014_trajectory_vs_r1_r5.png", "r6_mature_cv_and_slice_gains.png",
        "r6_paradigm_weights_and_aug_continuity.png")
META = ["fold", "cutoff_date", "report_date", "horizon", "eval_slice", "is_month_start", "is_month_end"]
GATES = [f"G{i}" for i in range(1, 8)]
MATURE_MONTH_GAIN = 1.0
SLICE_FLOORS = dict(normal_weekend=134.5, statutory_holiday=125., makeup_workday=125.,
                    post_holiday_return=115., pre_holiday_workday=135.)
BOARD_COLUMNS = ("model_id", "cv5_lin", "cv5_pow15", "cv5_comp", "cv5_wmape", "cv5_p_lin", "cv5_r_lin",
                 "cv10_lin", "cv10_wmape", "aug_lin", "zero_days")
OUTPUTS = {*(DEST / n for n in ("oof_cv5.csv", "oof_cv10.csv", "test_201409.csv", "summary.json",
                                "round6_candidates.csv", "round6_weights_audit.json")),
           *(ART / n for n in (*FIGS, "r6_audit_report.md")), BOARD, LIVE}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def json_bytes(value):
    def native(x):
        if isinstance(x, np.generic):
            return x.item()
        raise TypeError(type(x).__name__)
    return (json.dumps(value, indent=2, allow_nan=False, default=native) + "\n").encode()


def csv_bytes(frame):
    return frame.to_csv(index=False, lineterminator="\n").encode("utf-8")


def source_files(suite, models, manifest):
    filename = "test_201409.csv" if suite == "sep" else f"oof_{suite}.csv"
    folds = [m.SEP] if suite == "sep" else [f for f, _, _ in (m.CV5_FOLDS if suite == "cv5" else m.CV10_FOLDS)]
    data = {f: {} for f in folds}
    for name in models:
        raw = (EXP/name/filename).read_bytes()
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
                np.testing.assert_array_equal(part.horizon, np.arange(1, len(days)+1))
                np.testing.assert_array_equal(part.eval_slice, m.calendar(days).eval_slice)
            values = part[m.PRED if suite == "sep" else m.PRED+m.TRUTH].to_numpy()
            if not np.isfinite(values).all() or values.min() <= 0:
                raise ValueError(f"Nonpositive or nonfinite input {name}/{f}")
            if data[f]:
                baseline = next(iter(data[f].values()))
                pd.testing.assert_frame_equal(part.drop(columns=m.PRED), baseline.drop(columns=m.PRED),
                                              check_dtype=False, check_exact=True)
            data[f][name] = part
    return data


def verify_sources(manifest):
    frozen = json.loads((EXP/m.R4/"weights_audit.json").read_bytes())["frozen_source_sha256"]
    for leaf in m.LEAVES:
        if leaf not in m.BASES and manifest[leaf] != frozen[leaf]:
            raise ValueError(f"Historical leaf fingerprint mismatch {leaf}")
    receipts = {}
    for leaf in m.BASES:
        raw = (EXP/leaf/"summary.json").read_bytes()
        checks = json.loads(raw)["audits"]
        replay = {k: v for k, v in checks.items() if "replay" in k or k.startswith(("future_quarter", "future_qend"))}
        if len(replay) != 3 or any(v != 0. for v in replay.values()):
            raise ValueError(f"Missing or nonzero W27 replay evidence {leaf}")
        receipts[leaf] = dict(summary_sha256=sha(raw), recorded_checks=replay)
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
    roll = pd.Series({f: scores(g)["total_score_pow2"] for f, g in cv10.groupby("fold")})
    clean = [f for f in m.MATURE_CLEAN_FOLDS if f.startswith("r")]
    row = {f"MJA_{c}": np.mean([monthly[f]["total_score_"+c] for f in m.MONTHS]) for c in CURVES}
    for side in ("p", "r"):
        row[f"MJA_{side.upper()}"] = np.mean([monthly[f][side+"_score_pow2"] for f in m.MONTHS])
    row.update({f: k["total_score_pow2"] for f, k in monthly.items()})
    row.update(CV4=np.mean([k["total_score_pow2"] for f, k in monthly.items() if f != "m201406"]),
               CV10_mature=roll.loc[list(m.ROLLING_MATURE)].mean(),
               CV10_mature_noJune=roll.loc[list(m.ROLLING_GATE)].mean(),
               CV10_strict_noJune=roll.loc[clean].mean(), r20140615=roll["r20140615"])
    row.update({s: scores(g)["total_score_pow2"] for s, g in cv5[cv5.fold != "m201406"].groupby("eval_slice")})
    mature = cv5.loc[cv5.fold.isin(m.MONTHS)]
    bias = 100.*(mature[m.PRED].to_numpy()/mature[m.TRUTH].to_numpy()-1.)
    row["bias_P"], row["bias_R"] = np.median(bias, axis=0)
    for day, idx, field in ((0, 0, "Mon_P"), (4, 0, "Fri_P"), (5, 1, "Sat_R")):
        row[field] = np.median(bias[mature.report_date.dt.day_of_week == day, idx])
    return row


def metrics(frames):
    row = history_metrics(frames)
    levels = frames["sep"][m.PRED]/1.e6
    row["Sep_mean_P"], row["Sep_mean_R"] = levels.mean()
    row.update({f"Sep{d:02}_P": levels.iloc[d-1, 0] for d in (4, 5, 29, 30)})
    row.update({f"Sep{d:02}_R": levels.iloc[d-1, 1] for d in (28, 30)})
    return row


def qualify(row, r4):
    checks = [
        row["MJA_pow2"] >= 134.50 and all(row["MJA_"+c] > r4["MJA_"+c] for c in CURVES),
        row["CV10_mature"] >= 120.50 and row["CV10_mature_noJune"] >= 132.,
        row["r20140615"] >= 96.,
        all(row[f] >= r4[f] + MATURE_MONTH_GAIN for f in m.MONTHS),
        all(row[s] >= floor for s, floor in SLICE_FLOORS.items()),
        all(-3. <= row[s] <= 1. for s in ("bias_P", "bias_R")),
        (row["Sep04_P"] > row["Sep05_P"] and row["Sep29_P"] > row["Sep30_P"]
         and row["Sep28_R"] < 285. and row["Sep30_R"] >= 290.
         and 248. <= row["Sep_mean_P"] <= 260. and 256. <= row["Sep_mean_R"] <= 268.),
    ]
    return dict(**dict(zip(GATES, checks)), eligible=all(checks),
                selection_score=.55*row["MJA_pow2"] + .45*row["CV10_mature"])


def submission(frame):
    np.testing.assert_array_equal(frame.report_date, m.dates(m.SEP))
    values = np.rint(frame[m.PRED].to_numpy()).astype("int64")
    lines = [f"{day:%Y%m%d},{p},{r}\n" for day, (p, r) in zip(frame.report_date, values)]
    payload = "".join(lines).encode("ascii")
    if (len(payload) != 870 or len(lines) != 30 or
            any(not re.fullmatch(rb"201409\d{2},[1-9]\d{8},[1-9]\d{8}\n", line.encode()) for line in lines)):
        raise ValueError("Submission does not meet the 30-line, 870-byte ASCII/LF contract")
    return payload


def historical_receipts(september):
    previous = json.loads((EXP/m.R5/"metrics.json").read_bytes())
    refs = {int(k[5]): v for k, v in previous["historical_backups_sha256"].items()}
    refs[5] = previous["submission"]["sha256"]
    result = {}
    for i, name in enumerate(m.ROUNDS, 1):
        actual = sha(submission(september[name]))
        if actual != refs[i]:
            raise ValueError(f"Frozen R{i} experiment differs from its submission receipt")
        result[name] = actual
    return result


def board_row(info):
    a, b = info["cv5_mean"], info["cv10_mean"]
    z = info["cv5_pooled"]
    return [info["model_id"], a["total_score_lin"], a["total_score_pow15"], a["total_score_composite"],
            a["w_mape"], a["p_score_lin"], a["r_score_lin"], b["total_score_lin"], b["w_mape"],
            info["cv5_folds"]["m201408"]["total_score_lin"], int(z["zero_days_p"]+z["zero_days_r"])]


def leaderboard(raw, info):
    # Retain each prior row's original serialization, including its exact decimals.
    lines = raw.splitlines(keepends=True)
    ids = [line.split(b",", 1)[0].decode() for line in lines[1:]]
    if tuple(lines[0].decode().strip().split(",")) != BOARD_COLUMNS or len(set(ids)) != len(ids):
        raise ValueError("Unexpected leaderboard columns or duplicate model_id")
    records = dict(zip(ids, lines[1:]))
    for name in (m.R4, m.R5):
        gold = board_row(json.loads((EXP/name/"summary.json").read_bytes()))
        np.testing.assert_allclose([float(x) for x in records[name].split(b",")[1:]], gold[1:], atol=1e-12, rtol=0.)
    base_ids = set(records) - {*m.BASES, NAME}
    for name in (*m.BASES, NAME):
        value = info if name == NAME else json.loads((EXP/name/"summary.json").read_bytes())
        row = board_row(value)
        assert row[0] == name
        records[name] = (",".join(map(str, row)) + "\n").encode()
    ordered = sorted(records, key=lambda n: (-float(records[n].split(b",")[1]), n))
    assert len(ordered) == len(base_ids)+8
    return lines[0] + b"".join(records[n] for n in ordered)


COLORS = {"R1": "#98a4ad", "R2": "#547aae", "R3": "#996734", "R4": "#265069",
          "R5": "#935d87", "R6": "#007965", "Actual": "#282c30"}
SHORT_GROUPS = ["Periodic", "Kalman", "Micro-ledger", "Spline GAM"]


def image_bytes(fig):
    stream = io.BytesIO()
    fig.savefig(stream, format="png", dpi=200, facecolor="white")
    plt.close(fig)
    return stream.getvalue()


def legend_row(fig, cell, handles, labels):
    ax = fig.add_subplot(cell)
    ax.axis("off")
    ax.legend(handles, labels, ncol=len(labels), loc="center", frameon=False, columnspacing=1.4)


def charts(paths, sep, report_id, fit_id, records, comparison, eligible):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titleweight": "bold", "axes.titlelocation": "left",
                         "axes.labelcolor": "#273744", "text.color": "#273744", "axes.axisbelow": True})
    result = {}
    r6 = paths[report_id]
    tag = f"R6 ({report_id.split('_')[1]} winner)" if eligible else "R6 E1 (audit only)"
    d = np.arange(1, 31)
    fig = plt.figure(figsize=(12.5, 8.6), layout="constrained")
    grid = fig.add_gridspec(3, 1, height_ratios=[.15, 1, 1])
    fig.suptitle("Daily cash-flow forecasts  |  September 2014", fontsize=17, weight="bold")
    for t, side in enumerate(m.SIDES):
        ax = fig.add_subplot(grid[t+1, 0])
        members = [n for pool in m.POOLS[t] for n in pool]
        leaf = np.array([sep[n][m.PRED[t]] for n in members])/1.e6
        ax.fill_between(d, leaf.min(axis=0), leaf.max(axis=0), color="#e3e9eb", label="Leaf range")
        ax.axvspan(5.5, 8.5, color="#edc56d", alpha=.36, lw=0, label="Mid-Autumn")
        for i, n in enumerate(m.ROUNDS, 1):
            ax.plot(d, sep[n][m.PRED[t]]/1.e6, ("--", ":", "-.", "--", ":")[i-1],
                    color=COLORS[f"R{i}"], lw=1.45, label=f"R{i}")
        r6_levels = r6["sep"][m.PRED[t]].to_numpy()/1.e6
        ax.plot(d, r6_levels, color=COLORS["R6"], lw=2.6, label=tag)
        ax.set(xlim=(.7, 30.3), ylabel="10,000 CNY", title=("Purchase", "Redemption")[t],
               xticks=[1, 4, 6, 9, 12, 15, 18, 21, 24, 27, 30])
        ax.grid(axis="y", alpha=.23)
        if t == 0:
            legend_row(fig, grid[0, 0], *ax.get_legend_handles_labels())
            low, high = ax.get_ylim()
            ax.set_ylim(low, high+(high-low)*.27)
            for day, xt, label in ((4, 3.7, "Sep 04/05\nT-2 / T-1"), (9, 10., "Sep 09\nReturn"),
                                   (28, 26.5, "Sep 28\nMakeup"), (29, 29.3, "Sep 29/30\nT-2 / T-1")):
                ax.annotate(label, (day, r6_levels[day-1] + 4), (xt, high+.09*(high-low)),
                            ha="center", va="bottom", fontsize=8.5,
                            arrowprops={"arrowstyle": "-|>", "color": "#65757e", "lw": .8, "shrinkB": 0})
        else:
            ax.set_xlabel("Day of September")
    result[FIGS[0]] = image_bytes(fig)

    fig = plt.figure(figsize=(14.3, 9.0), layout="constrained")
    grid = fig.add_gridspec(3, 2, height_ratios=[.12, 1, 1])
    fig.suptitle("Mature validation and calendar errors", fontsize=17, weight="bold")
    specs = [
        ([f"MJA_{c}" for c in CURVES], ["Linear", "Power 1.5", "Power 2", "Exp", "Cosine"],
         "MJA reward curves", "Score"),
        ([f"m2014{i:02}" for i in range(4, 9)]+["r20140615", "CV10_mature"],
         ["Apr", "May", "Jun", "Jul", "Aug", "Jun 15\nrolling", "Mature\nrolling"],
         "Monthly and rolling validation", "Power 2 score"),
        (["normal_workday", *SLICE_FLOORS], ["Normal\nworkday", "Normal\nweekend", "Public\nholiday",
                                            "Makeup", "Return", "Pre-\nholiday"],
         "CV4 calendar slices", "Power 2 score"),
        (["Mon_P", "Fri_P", "Sat_R"], ["Monday\npurchase", "Friday\npurchase", "Saturday\nredemption"],
         "MJA median signed error", "Percent"),
    ]
    for i, (fields, ticks, title, ylabel) in enumerate(specs):
        ax = fig.add_subplot(grid[1+i//2, i%2])
        x = np.arange(len(fields))
        for j, (n, alias) in enumerate(((m.R4, "R4"), (m.R5, "R5"), (report_id, "R6"))):
            values = [comparison[n][k] for k in fields]
            ax.bar(x+(j-1)*.245, values, .23, color=COLORS[alias], label=tag if alias == "R6" else alias)
        ax.set(xticks=x, xticklabels=ticks, title=title, ylabel=ylabel)
        ax.grid(axis="y", alpha=.22)
        if i == 0:
            legend_row(fig, grid[0, :], *ax.get_legend_handles_labels())
        if i == 3:
            ax.axhline(0, color="#57646c", lw=.8)
    result[FIGS[1]] = image_bytes(fig)

    fig = plt.figure(figsize=(14.3, 9.0), layout="constrained")
    grid = fig.add_gridspec(4, 2, height_ratios=[.13, 1., .13, .92])
    fig.suptitle("August continuity and target-specific paradigm weights", fontsize=17, weight="bold")
    for t, side in enumerate(m.SIDES):
        title = ("Purchase", "Redemption")[t]
        ax = fig.add_subplot(grid[1, t])
        for n, alias in ((m.R4, "R4"), (m.R5, "R5"), (report_id, "R6")):
            aug = paths[n]["cv5"].query("fold == 'm201408' and horizon >= 15")
            ahead = paths[n]["sep"]
            trajectory = pd.concat([aug, ahead])
            ax.plot(trajectory.report_date, trajectory[m.PRED[t]]/1.e6, color=COLORS[alias],
                    ls={"R4": "--", "R5": ":", "R6": "-"}[alias], lw=2., label=tag if alias == "R6" else alias)
        ax.plot(aug.report_date, aug[m.TRUTH[t]]/1.e6, ".-", color=COLORS["Actual"], lw=1.4, label="August actual")
        ax.axvline(pd.Timestamp("2014-09-01"), color="#9a7d53", ls="--", lw=.9, label="Sep 1")
        ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.MO, interval=1))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
        ax.set(title=f"{title}  |  Aug 15 to Sep 30", ylabel="10,000 CNY")
        ax.grid(axis="y", alpha=.22)
        if t == 0:
            legend_row(fig, grid[0, :], *ax.get_legend_handles_labels())

        ax = fig.add_subplot(grid[3, t])
        y = np.arange(4)
        cv = np.array([rec["candidates"][fit_id][side]["normal"] for f, rec in records.items() if f != m.SEP])
        jitter = np.linspace(-.08, .08, len(cv))
        for j, weights in enumerate(cv):
            ax.scatter(100.*weights, y+jitter[j], s=14, color="#a1b2bd", alpha=.65,
                       label="Outer OOF fits" if j == 0 else None)
        chosen = records[m.SEP]["candidates"][fit_id][side]
        for label, delta, color, marker in (("normal", -.15, COLORS["R6"], "o"), ("event", .15, "#ad7123", "D")):
            ax.scatter(100.*np.array(chosen[label]), y+delta, s=49, color=color, marker=marker,
                       label="September "+label)
        ax.set(title=f"{title}  |  {fit_id.split('_')[1]} paradigm weights", yticks=y, yticklabels=SHORT_GROUPS,
               xlim=(0, 55), ylim=(3.5, -.5), xlabel="Weight (%)")
        ax.grid(axis="x", alpha=.22)
        if t == 0:
            legend_row(fig, grid[2, :], *ax.get_legend_handles_labels())
    result[FIGS[2]] = image_bytes(fig)
    return result


def table(frame, digits=3):
    def display(x):
        if isinstance(x, (bool, np.bool_)):
            return "PASS" if x else "FAIL"
        return f"{x:.{digits}f}" if isinstance(x, (float, np.floating)) else str(x)
    rows = [[str(col) for col in frame.columns], ["---"]*len(frame.columns)]
    rows += [[display(x) for x in row] for row in frame.itertuples(index=False, name=None)]
    return "\n".join("| " + " | ".join(row) + " |" for row in rows)


def report(candidates, ref, daily, weight_table, winner, report_id, receipt, live_receipt, historical, records):
    data = candidates.copy()
    data.insert(0, "ID", [f"E{i}" for i in range(1, 6)])
    baseline = pd.DataFrame([dict(ID=n, **ref[k]) for n, k in (("R4", m.R4), ("R5", m.R5))])
    full = pd.concat([baseline, data], ignore_index=True)
    sec = [
        "# Round 6 ensemble audit",
        (f"**R6 ({winner.split('_')[1]} winner)** publishes `{winner}` as `{NAME}`. The selection score is "
         f"{data.loc[data.selected, 'selection_score'].item():.6f}." if winner else
         f"**No candidate passed all seven gates.** E1 is the fixed diagnostic forecast for the files and "
         f"charts in this pack. There is no submission winner."),
        "## Candidate selection",
        "Candidates are eligible only when all seven gates pass. Ranking uses 55% MJA power 2 and "
        "45% mature rolling power 2. All September checks use the final rounded forecast in fen.",
        table(data[["ID", "model_id", *GATES, "eligible", "selection_score"]]),
        "### G1 · Mature monthly reward curves",
        "MJA averages the May, July and August fold scores equally. Power 2 must reach 134.50. "
        "Each of the five curves must exceed its R4 score. P and R are target-specific power 2 scores.",
        table(full[["ID", *["MJA_"+c for c in CURVES], "MJA_P", "MJA_R"]]),
        "### G2–G4 · Rolling validation, regime stress and mature months",
        "The mature rolling mean must reach 120.50 and the five-fold noJune benchmark must reach 132.00. "
        "The June 15 origin must reach 96.00. Gate 4 requires a gain of at least "
        f"{MATURE_MONTH_GAIN:.2f} point over final_round4_ensemble in each mature month individually. "
        "The May, July and August floors use the full-precision R4 scores and round to "
        + ", ".join(f"{ref[m.R4][f] + MATURE_MONTH_GAIN:.3f}" for f in m.MONTHS) + ", respectively.",
        table(full[["ID", "CV10_mature", "CV10_mature_noJune", "CV10_strict_noJune", "r20140615",
                    *[f"m2014{i:02}" for i in range(4, 9)], "CV4"]]),
        "### G5 · CV4 calendar slices",
        "CV4 contains April, May, July and August. Each slice pools its dates. In table order the gated "
        "floors are 134.5, 125, 125, 115 and 135. Normal workdays are also shown for context.",
        table(full[["ID", *SLICE_FLOORS, "normal_workday"]]),
        "### G6 · Signed median errors",
        "Both pooled MJA medians must fall within [−3%, +1%]. All values here are percentages. "
        "A positive error indicates overprediction.",
        table(full[["ID", "bias_P", "bias_R", "Mon_P", "Fri_P", "Sat_R"]]),
        "### G7 · September forecast checks",
        "Amounts are in 10,000 CNY. Purchase must decline from Sep 4 to 5 and Sep 29 to 30. Redemption "
        "must stay below 285 on Sep 28 and reach 290 on Sep 30. Monthly purchase and redemption means "
        "must fall in [248, 260] and [256, 268], respectively.",
        table(full[["ID", "Sep_mean_P", "Sep_mean_R", "Sep04_P", "Sep05_P", "Sep29_P", "Sep30_P",
                    "Sep28_R", "Sep30_R"]]),
        "## Fitting and leakage audit",
        "The seven June-disjoint training folds are "+", ".join(m.MATURE_CLEAN_FOLDS)+
        ". The r20140515 horizon includes June 1–14. It is evaluation-only. The requested five-fold "
        "noJune benchmark includes that fold and reproduces R4's 130.1465. The four strictly June-disjoint "
        "rolling folds give the additional strict-noJune column.",
        f"All {len(records)} outer holds and {sum(len(x['train_folds']) for x in records.values())} "
        "inner validation splits check the actual dates for intersections. Labels stop on August 31. "
        "This is symmetric date-purged LOFO, so an early held-out fold can have later, disjoint training folds. "
        "The historical scores are development backtests. September contains forecasts only. "
        "Six inner splits have zero training folds after purging. Their penalty-only optimum is the "
        "uniform prior for every reg. For the r20140715 outer hold both inner splits are empty. "
        "An exact grid tie selects the strongest reg, then refits on the two eligible May folds.",
        "Monthly and rolling suites receive 55% and 45% of the fold mass when both occur. Each fold "
        "shares its mass equally over its days. Each paradigm averages its leaf logs equally. The "
        "four weights sum to one. The fit adds reg × (squared Euclidean distance + KL(weights ‖ uniform)) "
        "to negative training reward on a 300-point scale. Inner validation selects reg per target from "
        "0.5, 2, 8, 25, 100 and 1,000,000. E1 uses equal weights. E2 and E3 share the standard fit. "
        "E4 uses the steep reward. E3–E5 shift 22% toward an equal micro-ledger/GAM mix on first returns "
        "and makeup workdays. E5 blends E3 and frozen R4 forecasts geometrically at 78% and 22%.",
        "### September weights",
        f"The saved forecast uses `{report_id}`. The two routing dates are Sep 9 and 28."
        + ("" if winner else " The table also shows the highest-ranked candidate before eligibility filtering. "
           "Its nested fits appear in the weight panels.")
        + (" The E5 four-paradigm sleeve has 78% of the total weight." if report_id == m.E5 else ""),
        table(weight_table, 6),
        "## September daily comparison",
        "Amounts are integer fen. R6 denotes the saved forecast. R4 and R5 come from the frozen experiment forecasts."
        + ("" if winner else " The last two columns show the highest-ranked ineligible candidate."),
        table(daily),
        "## Byte verification",
        ("Submission" if winner else "E1 diagnostic encoding")+f" SHA-256 `{receipt['sha256']}`. "
        f"The ASCII serialization contains {receipt['bytes']} bytes and 30 LF-terminated rows. "
        "The runner compares a second interpreter's full artifact hashes and checks the saved bytes.",
        f"The live submission has SHA-256 `{live_receipt['sha256']}` and {live_receipt['bytes']} bytes.",
        "The five archived digests below were verified by reconstructing the historical submission bytes "
        "from the corresponding frozen experiment CSVs. The backup CSVs themselves were excluded from I/O. "
        "Their present on-disk content could not be hashed under that restriction.",
        table(pd.DataFrame([{"Round": f"R{i}", "Reconstructed SHA-256": h}
                            for i, h in enumerate(historical.values(), 1)])),
        "## Figures",
        *[f"![{label}]({file})" for file, label in zip(FIGS, ("September forecasts", "Mature validation",
                                                             "August continuity and weights"))],
    ]
    return ("\n\n".join(sec)+"\n").encode("utf-8")


@threadpool_limits.wrap(limits=1)
def build(board_input):
    manifest = {}
    history = {}
    for suite in ("cv5", "cv10"):
        history.update(source_files(suite, (m.R4, m.R5, *m.LEAVES), manifest))
    blocks = {f: m.block(source) for f, source in history.items()}
    # Complete all reg selections and outer fits before opening any September forecast.
    records = m.fit_plans(blocks)
    sep = source_files("sep", (*m.ROUNDS, *m.LEAVES), manifest)[m.SEP]
    historical = historical_receipts(sep)
    evidence = verify_sources(manifest)
    blocks[m.SEP] = m.block(sep)
    forecasts = m.forecasts(blocks, records)
    paths = {n: pack(forecasts[n], blocks) for n in m.CANDIDATES}
    for name in (m.R4, m.R5):
        arrays = {f: group[name][m.PRED].to_numpy() for f, group in history.items()}
        arrays[m.SEP] = sep[name][m.PRED].to_numpy()
        paths[name] = pack(arrays, blocks)
    comparison = {n: metrics(frames) for n, frames in paths.items()}
    for name in (m.R4, m.R5):
        frozen = json.loads((EXP/name/"summary.json").read_bytes())
        for f in m.MONTHS:
            np.testing.assert_allclose(comparison[name][f], frozen["cv5_folds"][f]["total_score_pow2"],
                                       atol=1e-10, rtol=0)
    candidates = pd.DataFrame([dict(model_id=n, **comparison[n], **qualify(comparison[n], comparison[m.R4]))
                               for n in m.CANDIDATES])
    eligible = candidates[candidates.eligible].sort_values("selection_score", ascending=False, kind="stable")
    winner = None if eligible.empty else eligible.iloc[0].model_id
    candidates["selected"] = candidates.model_id == winner
    report_id = winner or m.E1
    frames = paths[report_id]
    payload = submission(frames["sep"])
    receipt = dict(sha256=sha(payload), bytes=len(payload), lines=30)
    daily = pd.DataFrame({"date": frames["sep"].report_date.dt.strftime("%Y%m%d")})
    for tag, name in (("R6", report_id), ("R4", m.R4), ("R5", m.R5)):
        daily[[tag+"_P", tag+"_R"]] = paths[name]["sep"][m.PRED]
    fit_id = winner or candidates.loc[candidates.selection_score.idxmax(), "model_id"]
    fit_label = fit_id.split("_")[1]
    if not winner:
        daily[[fit_label+"_P", fit_label+"_R"]] = paths[fit_id]["sep"][m.PRED]
    weight_rows = []
    for n in dict.fromkeys((report_id, fit_id)):
        for side, plan in records[m.SEP]["candidates"][n].items():
            for route in ("normal", "event"):
                weight_rows.append(dict(ID=n.split("_")[1], target=side, schedule=route,
                                        reg="fixed" if plan["reg"] is None else plan["reg"],
                                        **dict(zip(m.GROUPS, plan[route]))))
    weights = pd.DataFrame(weight_rows)
    if winner:
        live_receipt = receipt
    else:
        retained = LIVE.read_bytes()
        live_receipt = dict(sha256=sha(retained), bytes=len(retained), lines=len(retained.splitlines()))
    info = summary(frames["cv5"], frames["cv10"])
    info.update(model_id=NAME, family="round6_mature_four_paradigm", winner=winner,
                forecast_candidate=report_id, extra_meta=dict(unit="fen", nested_lofo=True, eligible=bool(winner)),
                selection=candidates[candidates.model_id == report_id].iloc[0].to_dict(),
                submission=receipt if winner else None, forecast_encoding=receipt, live_submission=live_receipt)
    audit = dict(paradigms={side: dict(zip(m.GROUPS, pools)) for side, pools in zip(m.SIDES, m.POOLS)},
                 reg_grid=m.REG_GRID, objectives=m.OBJECTIVES, prior=m.PRIOR.tolist(), l2_to_kl=[1., 1.],
                 ordinary_bounds=[.08, .48], event_bounds=[.05, .52], shift=m.SHIFT,
                 e5_r4_fraction=m.ANCHOR, monthly_rolling_mass=[.55, .45],
                 mature_clean_folds=m.MATURE_CLEAN_FOLDS, rolling_gate_folds=m.ROLLING_GATE,
                 windows={f: [str(x.date()) for x in limits] for f, limits in m.SPLITS.items()},
                 overlapping_training_dates=0, folds=records, frozen_source_sha256=manifest,
                 w27_recorded_evidence=evidence, historical_experiment_submission_sha256=historical)
    files = {DEST/"summary.json": json_bytes(info), DEST/"round6_candidates.csv": csv_bytes(candidates),
             DEST/"round6_weights_audit.json": json_bytes(audit), BOARD: leaderboard(board_input, info)}
    for suite, filename in (("cv5", "oof_cv5.csv"), ("cv10", "oof_cv10.csv"), ("sep", "test_201409.csv")):
        files[DEST/filename] = csv_bytes(frames[suite])
    encoded = pd.read_csv(io.BytesIO(files[DEST/"test_201409.csv"]), parse_dates=["report_date"])
    assert all(encoded[k].dtype == np.int64 for k in m.PRED) and submission(encoded) == payload
    for filename, image in charts(paths, sep, report_id, fit_id, records, comparison, bool(winner)).items():
        files[ART/filename] = image
    files[ART/"r6_audit_report.md"] = report(candidates, comparison, daily, weights, winner, report_id,
                                              receipt, live_receipt, historical, records)
    if winner:
        files[LIVE] = payload
    assert set(files) == (OUTPUTS if winner else OUTPUTS-{LIVE})
    return files, (candidates, winner, weights, daily, receipt, live_receipt)


def fingerprints(files):
    return {p.relative_to(ROOT).as_posix(): sha(value) for p, value in files.items()}


def display(result):
    candidates, winner, _, _, receipt, live_receipt = result
    columns = ["model_id", *GATES, "eligible", "selection_score"]
    gate_format = dict.fromkeys([*GATES, "eligible"], lambda passed: "PASS" if passed else "FAIL")
    print(candidates[columns].to_string(index=False, formatters=gate_format, float_format=lambda x: f"{x:.6f}"))
    if winner:
        selected = candidates.loc[candidates.selected].iloc[0]
        print(f"Winner: {winner}  (selection_score = {selected.selection_score:.6f})")
        print("  ".join(f"{k} = {selected[k]:.6f}" for k in ("MJA_pow2", "CV10_mature", "m201408", "r20140615")))
    else:
        print("Winner: NONE; E1 diagnostic only", receipt)
    print(f"Live submission: {live_receipt['lines']} rows, {live_receipt['bytes']} bytes, SHA-256 {live_receipt['sha256']}")


def persist(files, original_board, original_live):
    if BOARD.read_bytes() != original_board or LIVE.read_bytes() != original_live:
        raise RuntimeError("Leaderboard or live submission changed during the run")
    for folder in (DEST, ART):
        folder.mkdir(exist_ok=True)
    # Write the accepted live CSV last, after all other saved bytes have been checked.
    for path, data in sorted(files.items(), key=lambda item: item[0] == LIVE):
        if path.exists() and path.read_bytes() == data:
            continue
        # Atomic rename on the destination volume. A failed write leaves the prior file intact.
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
        print(f"Read-only independent rebuild matched {len(files)} artifacts byte-for-byte; 0.00 fen difference.")
    else:
        proc = subprocess.run([sys.executable, "-B", "-m", "src.run_round6_final", "--fingerprints"],
                              cwd=ROOT, stdout=subprocess.PIPE, check=True)
        if json.loads(proc.stdout) != expected:
            raise ValueError("Independent subprocess fingerprint mismatch")
        persist(files, board_input, live_input)
        print(f"Two independent builds matched all {len(files)} artifacts bit-for-bit; 0.00 fen difference.")
    display(result)


if __name__ == "__main__":
    main()
