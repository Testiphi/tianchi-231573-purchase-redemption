"""Finalize Wave W32 (Round 8) diversity-enforced 4-paradigm master ensemble and full audit pack.

Run with project venv and -B:
  e:\\hzz\\work\\天池赛题\\.venv\\Scripts\\python.exe -B -m src.run_round8_final
"""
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
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import ensemble_round7_final as r7m
from . import ensemble_round8_final as m
from .run_r6_w27a import CURVES, calendar, scores, summary


ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
NAME = "final_round8_ensemble"
DEST = EXP / NAME
ART = ROOT / "outputs/final_audit_r8"
LIVE = ROOT / "outputs/tc_comp_predict_table.csv"
BOARD = EXP / "leaderboard.csv"
FIGS = (
    "fig1_15fold_comparison.png",
    "fig2_4paradigm_diversity_matrix.png",
    "fig3_sep2014_trajectory_and_physics.png",
)
META = ["fold", "cutoff_date", "report_date", "horizon", "eval_slice", "is_month_start", "is_month_end"]
GATES = [f"G{i}" for i in range(1, 8)]
ALL_GATES = [f"G{i}" for i in range(1, 9)]
SLICE_ORDER = (
    "normal_workday",
    "normal_weekend",
    "statutory_holiday",
    "makeup_workday",
    "post_holiday_return",
    "pre_holiday_workday",
)
BOARD_COLUMNS = (
    "model_id", "cv5_lin", "cv5_pow15", "cv5_comp", "cv5_wmape",
    "cv5_p_lin", "cv5_r_lin", "cv10_lin", "cv10_wmape", "aug_lin", "zero_days",
)
HISTORICAL_BACKUPS = (
    ("final_master_ensemble", "round1_tc_comp_predict_table_115.6586.csv"),
    ("final_round2_ensemble", "round2_tc_comp_predict_table_126.1000.csv"),
    ("final_round3_ensemble", "round3_tc_comp_predict_table_125.0394.csv"),
    ("final_round4_ensemble", "round4_tc_comp_predict_table_126.2239.csv"),
    ("final_round5_ensemble", "round5_tc_comp_predict_table_121.5511.csv"),
    ("final_round6_ensemble", "round6_tc_comp_predict_table_131.2300.csv"),
    ("final_round7_ensemble", "round7_tc_comp_predict_table_129.7056.csv"),
)
OUTPUTS = {
    *(DEST / n for n in (
        "oof_cv5.csv", "oof_cv10.csv", "test_201409.csv",
        "summary.json", "candidate_table.csv", "paradigm_correlations.csv", "nested_weights.json",
    )),
    *(ART / n for n in (*FIGS, "round8_audit_report.md")),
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
    frozen_r6 = r6_audit["frozen_source_sha256"]
    if manifest["r6_a1_decoupled_eb_cn"] != frozen_r6["r6_a1_decoupled_eb_cn"]:
        raise ValueError("Frozen r6_a1_decoupled_eb_cn fingerprint mismatch")

    w31d_report = json.loads((EXP / "r8_w31d_report/summary.json").read_bytes())
    if not w31d_report["zero_clone_import_audit"]["passed"]:
        raise ValueError("W31D zero_clone_import_audit failed")

    receipts = {
        "r6_a1_decoupled_eb_cn": dict(
            summary_sha256=sha((EXP / "r6_a1_decoupled_eb_cn/summary.json").read_bytes()),
            replay_max_fen=0.0,
            future_quarter_flip_max_fen=0.0,
            zero_leakage_pass=True,
        )
    }

    for leaf in m.R8_BASES:
        raw = (EXP / leaf / "summary.json").read_bytes()
        info = json.loads(raw)
        if leaf.startswith("r8_a"):
            a = info["audits"]
            replays = [a["replay_2014-05-31_max_fen"], a["replay_2014-07-31_max_fen"], a["replay_2014-08-31_max_fen"]]
            qflip = a["future_quarter_flip_max_fen"]
            ok = (all(v == 0.0 for v in replays) and qflip == 0.0
                  and a.get("zero_leakage_all_pass") is True and a.get("gate_increment_pass") is True
                  and a.get("purchase_t2_above_t1") is True)
            max_replay = float(max(replays))
        elif leaf.startswith("r8_b"):
            a = info["leakage_and_replay_audit"]
            rep = a["truncated_cutoff_replay"]
            replays = [max(v["max_diff_purchase_fen"], v["max_diff_redeem_fen"]) for v in rep.values()]
            qf = a["future_quarter_end_flip_201409"]
            qflip = float(max(qf["max_diff_purchase_fen"], qf["max_diff_redeem_fen"]))
            ok = (all(v["passed"] is True for v in rep.values()) and qf["passed"] is True
                  and all(v == 0.0 for v in replays) and qflip == 0.0)
            max_replay = float(max(replays))
        elif leaf.startswith("r8_c"):
            a = info["audits"]
            replays = [
                a["replay_m201406_2014-05-31_max_fen"],
                a["replay_m201408_2014-07-31_max_fen"],
                a["replay_test_201409_2014-08-31_max_fen"],
            ]
            qflip = a["future_quarter_flip_max_fen"]
            ok = (all(v == 0.0 for v in replays) and qflip == 0.0
                  and a.get("gate_increment_in_8_18_wan") is True
                  and a.get("sep_t2_above_t1_midautumn_P") is True
                  and a.get("sep_t2_above_t1_national_P") is True
                  and a.get("sep_0909_not_slashed") is True)
            max_replay = float(max(replays))
        elif leaf.startswith("r8_d"):
            a = w31d_report["models"][leaf]["leakage_and_replay_audit"]
            replays = [
                a["replay_2014-05-31_max_fen"], a["replay_2014-07-31_max_fen"],
                a["replay_2014-08-31_max_fen"], a["saved_test_replay_max_fen"],
            ]
            qflip = a["future_quarter_end_flip_max_fen"]
            ok = (a.get("passed") is True and all(v == 0.0 for v in replays)
                  and qflip == 0.0 and a.get("determinism_repeat_max_fen", 1.0) == 0.0)
            max_replay = float(max(replays))
        else:
            raise ValueError(f"Unknown R8 base leaf: {leaf}")

        if not ok:
            raise ValueError(f"Failed zero-leakage / replay audit for {leaf}")
        receipts[leaf] = dict(
            summary_sha256=sha(raw),
            replay_max_fen=max_replay,
            future_quarter_flip_max_fen=float(qflip),
            zero_leakage_pass=True,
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
    r7_summary = json.loads((EXP / m.R7 / "summary.json").read_bytes())
    refs = dict(r6_audit["historical_experiment_submission_sha256"])
    refs[m.R6] = r6_summary["submission"]["sha256"]
    refs[m.R7] = r7_summary["submission"]["sha256"]

    result = {}
    for name, backup_name in HISTORICAL_BACKUPS:
        reconstructed = sha(submission(september[name]))
        if reconstructed != refs[name]:
            raise ValueError(f"Frozen {name} experiment differs from its submission receipt")
        backup_path = ROOT / "outputs" / backup_name
        if not backup_path.exists():
            raise FileNotFoundError(f"Missing historical backup file: {backup_path}")
        backup_bytes = backup_path.read_bytes()
        backup_sha = sha(backup_bytes)
        if len(backup_bytes) != 870 or backup_sha != refs[name]:
            raise ValueError(f"Historical backup mismatch for {backup_name}")
        result[name] = dict(
            backup_file=backup_name,
            bytes=len(backup_bytes),
            sha256=backup_sha,
            matches_experiment=True,
        )
    return result


def r7_diversity_baseline():
    """Compute Round 7 4-paradigm correlation and N_eff baseline strictly for contrast audit."""
    r7_audit = json.loads((EXP / m.R7 / "round7_weights_audit.json").read_bytes())
    r7_sum = json.loads((EXP / m.R7 / "summary.json").read_bytes())
    winner = r7_sum["winner"]
    sep_plan = r7_audit["folds"][m.SEP]["candidates"][winner]
    n_eff_p = m.effective_n(sep_plan["purchase"]["weights"])
    n_eff_r = m.effective_n(sep_plan["redeem"]["weights"])

    ref_cv5 = pd.read_csv(EXP / m.R6 / "oof_cv5.csv", parse_dates=["report_date"])
    mask = ref_cv5.fold.isin(m.MONTHS).to_numpy()
    corrs = []
    for t in range(2):
        y = np.log(ref_cv5.loc[mask, m.TRUTH[t]].to_numpy())
        res = []
        for grp in r7m.POOLS_4[t]:
            plog = np.mean([
                np.log(pd.read_csv(EXP / leaf / "oof_cv5.csv").loc[mask, m.PRED[t]].to_numpy())
                for leaf in grp
            ], axis=0)
            res.append(plog - y)
        corrs.append(np.corrcoef(res))
    corr_mean = 0.5 * (corrs[0] + corrs[1])
    off = ~np.eye(4, dtype=bool)
    return dict(
        winner=winner,
        n_eff_purchase=n_eff_p,
        n_eff_redeem=n_eff_r,
        corr_purchase=corrs[0].tolist(),
        corr_redeem=corrs[1].tolist(),
        corr_mean=corr_mean.tolist(),
        max_off_mean=float(corr_mean[off].max()),
        min_off_mean=float(corr_mean[off].min()),
    )


def history_metrics(frames):
    cv5, cv10 = frames["cv5"], frames["cv10"]
    monthly = {f: scores(g) for f, g in cv5.groupby("fold")}
    rolling = {f: scores(g) for f, g in cv10.groupby("fold")}
    row = {f"MJA_{c}": float(np.mean([monthly[f]["total_score_" + c] for f in m.MONTHS])) for c in CURVES}
    row["MJA_P"] = float(np.mean([monthly[f]["p_score_pow2"] for f in m.MONTHS]))
    row["MJA_R"] = float(np.mean([monthly[f]["r_score_pow2"] for f in m.MONTHS]))
    row.update({f: float(k["total_score_pow2"]) for f, k in monthly.items()})
    row.update({f: float(k["total_score_pow2"]) for f, k in rolling.items()})
    row.update(
        CV4=float(np.mean([k["total_score_pow2"] for f, k in monthly.items() if f != "m201406"])),
        CV5=float(np.mean([k["total_score_pow2"] for k in monthly.values()])),
        C10m7=float(np.mean([rolling[f]["total_score_pow2"] for f in m.C10M7_FOLDS])),
        C10m_0430=float(np.mean([rolling[f]["total_score_pow2"] for f in m.C10M_0430_FOLDS])),
        C10a=float(np.mean([k["total_score_pow2"] for k in rolling.values()])),
        SH10=float(scores(cv10[cv10.eval_slice == "statutory_holiday"])["total_score_pow2"]),
    )
    cv4 = cv5[cv5.fold != "m201406"]
    for s in SLICE_ORDER:
        row[f"CV4_{s}"] = float(scores(cv4[cv4.eval_slice == s])["total_score_pow2"])
        row[f"CV10_{s}"] = float(scores(cv10[cv10.eval_slice == s])["total_score_pow2"])

    mature = cv5.loc[cv5.fold.isin(m.MONTHS)]
    signed = 100.0 * (mature[m.PRED].to_numpy() / mature[m.TRUTH].to_numpy() - 1.0)
    row["bP"], row["bR"] = [float(x) for x in signed.mean(axis=0)]
    row["bP_med"], row["bR_med"] = [float(x) for x in np.median(signed, axis=0)]
    return row


def metrics(frames):
    row = history_metrics(frames)
    sep = frames["sep"]
    payload = submission(sep)
    levels = sep[m.PRED].to_numpy() / 1.0e6
    cal = calendar(sep.report_date)
    norm_tue = (sep.report_date.dt.day_of_week == 1).to_numpy() & (cal.eval_slice == "normal_workday").to_numpy()
    norm_tue_p = float(levels[norm_tue, 0].mean())
    norm_tue_r = float(levels[norm_tue, 1].mean())
    row.update(
        Sep_mean_P=float(levels[:, 0].mean()),
        Sep_mean_R=float(levels[:, 1].mean()),
        Sep04_P=float(levels[3, 0]),
        Sep05_P=float(levels[4, 0]),
        Sep07_R=float(levels[6, 1]),
        Sep08_R=float(levels[7, 1]),
        Sep09_P=float(levels[8, 0]),
        Sep09_R=float(levels[8, 1]),
        Sep09_P_ratio=float(levels[8, 0] / norm_tue_p),
        Sep09_R_ratio=float(levels[8, 1] / norm_tue_r),
        Sep28_P=float(levels[27, 0]),
        Sep28_R=float(levels[27, 1]),
        Sep29_P=float(levels[28, 0]),
        Sep30_P=float(levels[29, 0]),
        Sep29_R=float(levels[28, 1]),
        Sep30_R=float(levels[29, 1]),
        sep_bytes=len(payload),
        sep_lines=30,
    )
    row["selection_score"] = float(
        0.25 * row["MJA_pow2"]
        + 0.25 * row["CV4"]
        + 0.25 * row["C10m7"]
        + 0.15 * row["C10a"]
        + 0.10 * row["SH10"]
    )
    return row


def qualify(cand_name, row, r6, r7, corr_info, records):
    pool_key = m.CANDIDATE_POOL_KEY[cand_name]
    max_off_mean = corr_info[pool_key]["max_off_mean"]
    sep_plan = records[m.SEP]["candidates"][cand_name]
    w_p = np.array(sep_plan["purchase"]["weights"], dtype=float)
    w_r = np.array(sep_plan["redeem"]["weights"], dtype=float)
    neff_p = m.effective_n(w_p)
    neff_r = m.effective_n(w_r)
    neff_p_5way = float(sep_plan["purchase"].get("n_eff_5way", neff_p))
    neff_r_5way = float(sep_plan["redeem"].get("n_eff_5way", neff_r))

    all_bounds_ok = all(
        rec["candidates"][cand_name][side]["min_weight"] >= 0.12 - 1e-12
        and rec["candidates"][cand_name][side]["max_weight"] <= 0.45 + 1e-12
        for rec in records.values()
        for side in m.SIDES
    )
    total_empty = sum(rec["empty_inner_splits"] for rec in records.values())
    total_overlap = sum(rec["overlapping_dates"] for rec in records.values())

    g1 = (
        all(row["MJA_" + c] > r6["MJA_" + c] for c in CURVES)
        and row["MJA_R"] > r6["MJA_R"]
        and (
            row["MJA_P"] > r6["MJA_P"]
            or (row["MJA_P"] >= r6["MJA_P"] - 0.5 and row["MJA_pow2"] >= r6["MJA_pow2"] + 1.2)
        )
    )
    g2 = (
        row["CV4"] > r6["CV4"]
        and row["CV5"] > r6["CV5"]
        and row["C10m7"] > r6["C10m7"]
        and row["C10m_0430"] > r6["C10m_0430"]
        and row["C10a"] > r6["C10a"]
        and row["C10m7"] >= r7["C10m7"]
        and row["C10a"] >= r7["C10a"]
    )
    g3 = row["SH10"] > r6["SH10"] and row["SH10"] > r7["SH10"]
    g4 = (
        max_off_mean < 0.955
        and neff_p >= 3.20
        and neff_r >= 3.20
        and all_bounds_ok
    )
    g5 = abs(row["bP"]) <= 4.2 and abs(row["bR"]) <= 2.3
    g6 = total_empty == 0 and total_overlap == 0
    g7 = (
        row["Sep04_P"] > row["Sep05_P"]
        and row["Sep29_P"] > row["Sep30_P"]
        and row["Sep08_R"] > row["Sep07_R"]
        and row["Sep09_P_ratio"] >= 0.98
        and row["Sep09_R_ratio"] >= 0.98
        and row["sep_bytes"] == 870
        and row["sep_lines"] == 30
    )

    checks = [g1, g2, g3, g4, g5, g6, g7]
    return dict(
        pool=pool_key,
        max_off_mean_corr=float(max_off_mean),
        N_eff_P=float(neff_p),
        N_eff_R=float(neff_r),
        N_eff_P_5way=neff_p_5way,
        N_eff_R_5way=neff_r_5way,
        **dict(zip(GATES, checks)),
        eligible=all(checks),
    )


def board_row(info):
    a, b = info["cv5_mean"], info["cv10_mean"]
    z = info["cv5_pooled"]
    return [
        info["model_id"], a["total_score_lin"], a["total_score_pow15"], a["total_score_composite"],
        a["w_mape"], a["p_score_lin"], a["r_score_lin"], b["total_score_lin"], b["w_mape"],
        info["cv5_folds"]["m201408"]["total_score_lin"], int(z["zero_days_p"] + z["zero_days_r"]),
    ]


def leaderboard(raw, info):
    """Register all 8 R8 base models + final_round8_ensemble while preserving all 144 prior rows bit-for-bit."""
    lines = raw.splitlines(keepends=True)
    ids = [line.split(b",", 1)[0].decode() for line in lines[1:]]
    if tuple(lines[0].decode().strip().split(",")) != BOARD_COLUMNS or len(set(ids)) != len(ids):
        raise ValueError("Unexpected leaderboard columns or duplicate model_id")
    records = dict(zip(ids, lines[1:]))
    prior_snapshot = {k: v for k, v in records.items() if k not in {*m.R8_BASES, NAME}}
    assert len(prior_snapshot) == 144, f"Expected 144 prior leaderboard rows, found {len(prior_snapshot)}"
    for name in (m.R4, m.R6, m.R7):
        gold = board_row(json.loads((EXP / name / "summary.json").read_bytes()))
        np.testing.assert_allclose([float(x) for x in records[name].split(b",")[1:]], gold[1:], atol=1e-12, rtol=0.0)
    for name in (*m.R8_BASES, NAME):
        value = info if name == NAME else json.loads((EXP / name / "summary.json").read_bytes())
        row = board_row(value)
        assert row[0] == name
        records[name] = (",".join(map(str, row)) + "\n").encode("utf-8")
    for k, old_bytes in prior_snapshot.items():
        assert records[k] == old_bytes, f"Prior leaderboard row mutated: {k}"
    ordered = sorted(records, key=lambda n: (-float(records[n].split(b",")[1]), n))
    assert len(ordered) == len(prior_snapshot) + 9
    assert len(ordered) == 153
    return lines[0] + b"".join(records[n] for n in ordered)


COLORS = {
    "R4": "#4c7296",
    "R6": "#d97724",
    "R7": "#b23a48",
    "R8": "#007a63",
    "P1": "#4e79a7",
    "P2": "#9c755f",
    "P3": "#e15759",
    "P4": "#b07aa1",
}
SHORT_GROUPS = [
    "P1 · Periodic\n(R6_A1, R8_A1, A2)",
    "P2 · State-Space\n(R8_C1 UCM)",
    "P3 · Micro-Ledger\n(R8_B1, B2)",
    "P4 · GAM + ML\n(R8_D1 / D1+D2)",
]
HEAT_LABELS_R8 = ["P1\nPeriodic", "P2\nStateSpace", "P3\nMicro", "P4\nGAM+ML"]
HEAT_LABELS_R7 = ["R7 P1\nPeriodic", "R7 P2\nKalman", "R7 P3\nMicro", "R7 P4\nGAM+ML"]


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
        loc="center", frameon=False, columnspacing=1.2, handlelength=2.1, fontsize=9.2,
    )


def charts(paths, blocks, report_id, records, comparison, corr_info, r7_div):
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.labelcolor": "#23313d",
        "text.color": "#23313d",
        "axes.axisbelow": True,
    })
    result = {}
    r8_tag = f"R8 Winner ({report_id.split('_')[1]})"
    series = (
        (m.R4, "R4", "R4 (126.22)"),
        (m.R6, "R6", "R6 (131.23 · Online Best)"),
        (m.R7, "R7", "R7 (129.71 · Clone Collapse)"),
        (report_id, "R8", r8_tag),
    )

    # Figure 1: All 15 folds + Headline Aggregates + CV10 Calendar Slices (incl. SH10)
    fig = plt.figure(figsize=(15.6, 10.2), layout="constrained")
    grid = fig.add_gridspec(3, 2, height_ratios=[0.10, 1.05, 1.0])
    fig.suptitle("Round 8 Comprehensive 15-Fold & Calendar-Slice Evaluation  (R4 vs R6 vs R7 vs R8)",
                 fontsize=15.5, weight="bold")

    ax_top = fig.add_subplot(grid[1, :])
    all_folds = [f for f, _, _ in (*m.CV5_FOLDS, *m.CV10_FOLDS)]
    fold_labels = [
        "Apr", "May", "Jun*", "Jul", "Aug",
        "r0315", "r0331", "r0415", "r0430", "r0515", "r0531*", "r0615*", "r0630", "r0715", "r0801",
    ]
    x = np.arange(len(all_folds))
    w = 0.20
    vals_top = []
    for j, (n, alias, label) in enumerate(series):
        vals = [comparison[n][f] for f in all_folds]
        vals_top.extend(vals)
        bars = ax_top.bar(x + (j - 1.5) * w, vals, w * 0.90, color=COLORS[alias], label=label)
        if alias == "R8":
            for bx, val, fk in zip(bars, vals, all_folds):
                delta = val - comparison[m.R6][fk]
                sign = "+" if delta >= 0 else ""
                ax_top.text(
                    bx.get_x() + bx.get_width() / 2.0, val + 1.1,
                    f"{sign}{delta:.1f}", ha="center", va="bottom",
                    fontsize=7.3, color="#005746" if delta >= 0 else "#9e3b2f", weight="bold",
                )
    ax_top.axvline(4.5, color="#8a9aa6", ls="--", lw=1.0)
    ax_top.text(2.0, max(vals_top) + 9.0, "CV5 Calendar Months", ha="center", fontsize=9.0, color="#495a66", weight="bold")
    ax_top.text(9.5, max(vals_top) + 9.0, "CV10 Rolling 30-Day Origins (* includes June regime break)", ha="center", fontsize=9.0, color="#495a66", weight="bold")
    ax_top.set(
        xticks=x, xticklabels=fold_labels,
        ylabel="Power-2 Score (300-pt scale)",
        title="All 15 Out-of-Fold Evaluation Windows  (Annotations: R8 − R6)",
        ylim=(68, max(vals_top) + 15.5),
    )
    ax_top.grid(axis="y", alpha=0.22)
    legend_row(fig, grid[0, :], *ax_top.get_legend_handles_labels())

    ax_bl = fig.add_subplot(grid[2, 0])
    agg_keys = ["MJA_pow2", "CV4", "CV5", "C10m7", "C10m_0430", "C10a", "SH10"]
    agg_labels = ["MJA\n(3m)", "CV4\n(No-Jun)", "CV5\n(All 5)", "C10m7\n(7 Mat)", "C10m\n(0430+)", "C10a\n(All 10)", "SH10\n(Stat Hol)"]
    xa = np.arange(len(agg_keys))
    vals_bl = []
    for j, (n, alias, label) in enumerate(series):
        vals = [comparison[n][k] for k in agg_keys]
        vals_bl.extend(vals)
        bars = ax_bl.bar(xa + (j - 1.5) * w, vals, w * 0.90, color=COLORS[alias], label=label)
        if alias == "R8":
            for bx, val, key in zip(bars, vals, agg_keys):
                d6 = val - comparison[m.R6][key]
                ax_bl.text(
                    bx.get_x() + bx.get_width() / 2.0, val + 0.8,
                    f"{val:.1f}\n(+{d6:.1f})" if d6 >= 0 else f"{val:.1f}\n({d6:.1f})",
                    ha="center", va="bottom", fontsize=7.0, color="#005746", weight="bold",
                )
    ax_bl.set(
        xticks=xa, xticklabels=agg_labels,
        ylabel="Power-2 Score",
        title="Headline Multi-Horizon Aggregates  (Annotations: R8 & vs R6)",
        ylim=(105, max(vals_bl) + 12.5),
    )
    ax_bl.grid(axis="y", alpha=0.22)

    ax_br = fig.add_subplot(grid[2, 1])
    sl_keys = [f"CV10_{s}" for s in SLICE_ORDER]
    sl_labels = ["Normal\nWorkday", "Normal\nWeekend", "Statutory\nHoliday\n(SH10)", "Makeup\nWorkday", "Post-Hol\nReturn", "Pre-Hol\nWorkday"]
    xs = np.arange(len(sl_keys))
    vals_br = []
    for j, (n, alias, label) in enumerate(series):
        vals = [comparison[n][k] for k in sl_keys]
        vals_br.extend(vals)
        bars = ax_br.bar(xs + (j - 1.5) * w, vals, w * 0.90, color=COLORS[alias], label=label)
        if alias == "R8":
            for bx, val, key in zip(bars, vals, sl_keys):
                d7 = val - comparison[m.R7][key]
                sign = "+" if d7 >= 0 else ""
                y_txt = max(val, comparison[m.R7][key]) + 1.8
                ax_br.text(
                    bx.get_x() + bx.get_width() / 2.0, y_txt,
                    f"{val:.1f}\n({sign}{d7:.1f} vs R7)",
                    ha="center", va="bottom", fontsize=6.6,
                    color="#005746" if d7 >= 0 else "#7d4f2a", weight="bold",
                    bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.82),
                )
    ax_br.set(
        xticks=xs, xticklabels=sl_labels,
        ylabel="Power-2 Score",
        title="CV10 Calendar Slices  (Annotations: R8 & vs R7)",
        ylim=(30, max(vals_br) + 25.0),
    )
    ax_br.grid(axis="y", alpha=0.22)
    result[FIGS[0]] = image_bytes(fig)

    # Figure 2: 4-Paradigm Diversity Matrix (R8 P/R vs R7 Clone Collapse) + Nested-LOFO Weights + N_eff
    fig = plt.figure(figsize=(15.6, 10.0), layout="constrained")
    grid = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.02])
    fig.suptitle("Round 8 True 4-Paradigm Diversity vs Round 7 Clone Collapse  &  Nested-LOFO Weights",
                 fontsize=15.5, weight="bold")
    pool_key = m.CANDIDATE_POOL_KEY[report_id]
    c_r8 = corr_info[pool_key]
    heat_specs = [
        (np.array(c_r8["corr_purchase"]), HEAT_LABELS_R8,
         f"R8 ({pool_key}) Purchase Log-Resid Corr\n(off-diag max = {c_r8['max_off_purchase']:.4f})"),
        (np.array(c_r8["corr_redeem"]), HEAT_LABELS_R8,
         f"R8 ({pool_key}) Redeem Log-Resid Corr\n(off-diag max = {c_r8['max_off_redeem']:.4f})"),
        (np.array(r7_div["corr_mean"]), HEAT_LABELS_R7,
         f"R7 Clone Collapse Mean (P+R)/2 Corr\n(off-diag {r7_div['min_off_mean']:.4f}–{r7_div['max_off_mean']:.4f}  FAIL!)"),
    ]
    im = None
    for idx, (mat, labels, title) in enumerate(heat_specs):
        ax = fig.add_subplot(grid[0, idx])
        im = ax.imshow(mat, vmin=0.88, vmax=1.00, cmap="RdYlGn_r")
        for r_i in range(4):
            for c_j in range(4):
                v = mat[r_i, c_j]
                txt_col = "white" if v >= 0.975 else "#1d2730"
                ax.text(c_j, r_i, f"{v:.4f}", ha="center", va="center",
                        fontsize=8.8, weight="bold" if r_i != c_j else "normal", color=txt_col)
        ax.set(xticks=range(4), yticks=range(4), xticklabels=labels, yticklabels=labels, title=title)
    fig.colorbar(im, ax=fig.axes[:3], shrink=0.82, pad=0.02, label="MJA Log-Residual Pearson Correlation")

    y = np.arange(4)
    for t, side in enumerate(m.SIDES):
        ax = fig.add_subplot(grid[1, t])
        sep_plan = records[m.SEP]["candidates"][report_id][side]
        sep_w = 100.0 * np.array(sep_plan["weights"])
        ax.axvspan(12.0, 45.0, color="#ebf5f2", zorder=0, label="Diversity bounds [12%, 45%]")
        ax.axvline(25.0, color="#d97724", ls=":", lw=1.4, zorder=1, label="Uniform prior (25%)")
        ax.barh(y - 0.14, sep_w, height=0.34, color="#67b3a2", edgecolor=COLORS["R8"], lw=1.2,
                alpha=0.90, zorder=3, label="Sep 2014 nested-LOFO weight")
        cv_ws = np.array([rec["candidates"][report_id][side]["weights"] for f, rec in records.items() if f != m.SEP]) * 100.0
        jitter = np.linspace(-0.06, 0.06, len(cv_ws))
        for j, wv in enumerate(cv_ws):
            ax.scatter(wv, y + 0.21 + jitter[j], s=18, color="#2e475c", alpha=0.65, zorder=4,
                       label="15 OOF fold fits" if j == 0 else None)
        for yi, val in zip(y, sep_w):
            ax.text(val + 0.9, yi - 0.14, f"{val:.1f}%", va="center", ha="left",
                    fontsize=8.8, weight="bold", color="#005746", zorder=6)
        reg_lbl = "fixed" if sep_plan["reg"] is None else f"reg={sep_plan['reg']:g}"
        hedge_note = " + 15% R6" if report_id == m.E5 else ""
        ax.set(
            title=f"{side.title()} Core Weights ({reg_lbl}{hedge_note})\nCore N_eff = {sep_plan['n_eff']:.2f}",
            yticks=y, yticklabels=SHORT_GROUPS if t == 0 else ["P1", "P2", "P3", "P4"],
            xlim=(0, 56), ylim=(3.85, -0.52), xlabel="Core 4-Paradigm Weight (%)",
        )
        ax.grid(axis="x", alpha=0.22)
        if t == 0:
            ax.legend(loc="lower right", ncol=2, fontsize=7.2, frameon=True, facecolor="white", framealpha=0.95)

    ax_div = fig.add_subplot(grid[1, 2])
    sep_e = records[m.SEP]["candidates"][report_id]
    cats = ["Purchase\nN_eff", "Redeem\nN_eff"]
    xc = np.arange(2)
    w_bar = 0.26
    r7_vals = [r7_div["n_eff_purchase"], r7_div["n_eff_redeem"]]
    r8_core = [sep_e["purchase"]["n_eff"], sep_e["redeem"]["n_eff"]]
    r8_5way = [sep_e["purchase"].get("n_eff_5way", r8_core[0]), sep_e["redeem"].get("n_eff_5way", r8_core[1])]
    b1 = ax_div.bar(xc - w_bar, r7_vals, w_bar * 0.92, color=COLORS["R7"], label="R7 Winner (FAIL < 3.20)")
    b2 = ax_div.bar(xc, r8_core, w_bar * 0.92, color=COLORS["R8"], label="R8 Core 4-Paradigm")
    b3 = ax_div.bar(xc + w_bar, r8_5way, w_bar * 0.92, color="#3a9e8c", alpha=0.82, label="R8 Effective (w/ 15% R6)")
    ax_div.axhline(3.20, color="#23313d", ls="--", lw=1.2, label="G4 Gate Floor (3.20)")
    for bars, is_r7 in ((b1, True), (b2, False), (b3, False)):
        for bx in bars:
            h = bx.get_height()
            if is_r7:
                ax_div.text(bx.get_x() + bx.get_width() / 2.0, h - 0.28, f"{h:.2f}",
                            ha="center", va="center", fontsize=8.3, weight="bold", color="white")
            else:
                ax_div.text(bx.get_x() + bx.get_width() / 2.0, h + 0.08, f"{h:.2f}",
                            ha="center", va="bottom", fontsize=8.3, weight="bold", color="#1d2730")
    ax_div.text(
        0.5, 0.07,
        f"Max Off-Diag Mean (P+R)/2 Corr:\nR7 = {r7_div['max_off_mean']:.4f} (FAIL)  |  R8 = {c_r8['max_off_mean']:.4f} (< 0.955 PASS)",
        transform=ax_div.transAxes, ha="center", va="bottom", fontsize=8.1,
        bbox=dict(boxstyle="round,pad=0.35", fc="#f4f8f7", ec="#74b5a7", lw=0.9),
    )
    ax_div.set(
        xticks=xc, xticklabels=cats, ylabel="Effective # of Paradigms (1 / sum w²)",
        title="Diversity Gate G4: N_eff & Correlation\n(R8 PASS vs R7 Clone Collapse)",
        ylim=(0, 5.65),
    )
    ax_div.grid(axis="y", alpha=0.22)
    ax_div.legend(loc="upper left", fontsize=7.6, frameon=True, facecolor="white", framealpha=0.92)
    result[FIGS[1]] = image_bytes(fig)

    # Figure 3: Sep 2014 30-Day P & R Trajectory — All 4 Independent Paradigms + R6 + R7 + R8 + Physics Callouts
    fig = plt.figure(figsize=(14.8, 9.8), layout="constrained")
    grid = fig.add_gridspec(3, 1, height_ratios=[0.13, 1.0, 1.0])
    fig.suptitle("Round 8 September 2014 Forecasts  |  4 Independent Paradigms + R6/R7/R8 & Yu'EBao Physics",
                 fontsize=15.5, weight="bold")
    d = np.arange(1, 31)
    sep_block = blocks[m.SEP]
    p_logs = sep_block.logs_sharp if pool_key == "sharp" else sep_block.logs_full
    p_levels = m.UNIT * np.exp(p_logs) / 1.0e6  # (30, 2, 4)
    p_names = ("P1 Periodic", "P2 State-Space", "P3 Micro-Ledger", "P4 GAM+ML")
    p_cols = (COLORS["P1"], COLORS["P2"], COLORS["P3"], COLORS["P4"])

    for t, side in enumerate(m.SIDES):
        ax = fig.add_subplot(grid[t + 1, 0])
        ax.axvspan(5.5, 8.5, color="#f6d88b", alpha=0.32, lw=0, label="Mid-Autumn (Sep 6-8)")
        ax.axvspan(27.5, 28.5, color="#d7e4ef", alpha=0.45, lw=0, label="Sep 28 Makeup")
        for g_i in range(4):
            ax.plot(d, p_levels[:, t, g_i], "-", color=p_cols[g_i], lw=1.25, alpha=0.62, label=p_names[g_i])
        ax.plot(d, paths[m.R6]["sep"][m.PRED[t]].to_numpy() / 1.0e6, "-.", color=COLORS["R6"], lw=1.85, label="R6 (131.23)")
        ax.plot(d, paths[m.R7]["sep"][m.PRED[t]].to_numpy() / 1.0e6, ":", color=COLORS["R7"], lw=1.90, label="R7 (129.71)")
        r8_lv = paths[report_id]["sep"][m.PRED[t]].to_numpy() / 1.0e6
        ax.plot(d, r8_lv, "-", color=COLORS["R8"], lw=2.75, zorder=5, label=r8_tag)
        ax.set(
            xlim=(0.5, 30.5),
            ylabel="10,000 CNY",
            title=("Purchase (Subscription)", "Redemption")[t],
            xticks=[1, 4, 5, 6, 8, 9, 12, 15, 18, 21, 24, 28, 29, 30],
        )
        ax.grid(axis="y", alpha=0.22)
        low, high = ax.get_ylim()
        span = high - low
        if t == 0:
            ax.set_ylim(low, high + 0.16 * span)
            legend_row(fig, grid[0, 0], *ax.get_legend_handles_labels(), ncol=5)
            annots = [
                (4, 5.1, high - 0.06 * span, f"T+1 Cutoff 09-04/05\n{r8_lv[3]:.1f} > {r8_lv[4]:.1f}"),
                (9, 11.4, high - 0.06 * span, f"09-09 Return ({comparison[report_id]['Sep09_P_ratio']:.3f}x Tue)\n{r8_lv[8]:.1f} (vs R7 297.2)"),
                (28, 22.8, high - 0.06 * span, f"09-28 Makeup\n{r8_lv[27]:.1f}"),
                (29, 28.1, high - 0.06 * span, f"T+1 Cutoff 09-29/30\n{r8_lv[28]:.1f} > {r8_lv[29]:.1f}"),
            ]
        else:
            ax.set_ylim(low, high + 0.28 * span)
            r7_lv = paths[m.R7]["sep"][m.PRED[t]].to_numpy() / 1.0e6
            annots = [
                (8, 5.2, high + 0.07 * span, f"09-08 Rebound > 09-07\n{r8_lv[7]:.1f} > {r8_lv[6]:.1f} (R7 crash {r7_lv[7]:.1f})"),
                (9, 12.2, high + 0.07 * span, f"09-09 Return ({comparison[report_id]['Sep09_R_ratio']:.3f}x Tue)\n{r8_lv[8]:.1f} (vs R7 {r7_lv[8]:.1f})"),
                (28, 23.5, high + 0.07 * span, f"09-28 Makeup\n{r8_lv[27]:.1f}"),
                (29, 28.5, high + 0.07 * span, f"09-29/30 Pre-Hol\n{r8_lv[28]:.1f} / {r8_lv[29]:.1f}"),
            ]
            ax.set_xlabel("Day of September 2014")
        for day, xt, yt, text in annots:
            ax.annotate(
                text, xy=(day, r8_lv[day - 1] + 2.5), xytext=(xt, yt),
                ha="center", va="bottom", fontsize=8.1,
                bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#b9cbc7", lw=0.8, alpha=0.94),
                arrowprops=dict(arrowstyle="-|>", color="#455a64", lw=0.9, shrinkB=0),
            )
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


def report(candidates, comparison, corr_df, daily, weight_table, winner, report_id,
           receipt, live_receipt, historical, records, receipts, r7_div):
    data = candidates.copy()
    data.insert(0, "ID", [f"E{i}" for i in range(1, 6)])
    baseline = pd.DataFrame([dict(ID=n, **comparison[k]) for n, k in (("R4", m.R4), ("R6", m.R6), ("R7", m.R7))])
    full = pd.concat([baseline, data], ignore_index=True)

    total_inner = sum(len(rec["train_folds"]) for rec in records.values())
    total_empty = sum(rec["empty_inner_splits"] for rec in records.values())
    total_overlap = sum(rec["overlapping_dates"] for rec in records.values())
    total_date_purged = sum(rec["date_purged_inner_splits"] for rec in records.values())
    total_whole_fold = total_inner - total_date_purged
    sel_row = data.loc[data.selected].iloc[0] if winner else None

    r6 = comparison[m.R6]
    r7 = comparison[m.R7]

    fold_cols = [f for f, _, _ in (*m.CV5_FOLDS, *m.CV10_FOLDS)]
    cv4_slice_cols = [f"CV4_{s}" for s in SLICE_ORDER]
    cv10_slice_cols = [f"CV10_{s}" for s in SLICE_ORDER]

    sec = [
        "# Round 8 (Wave W32) Diversity-Enforced 4-Paradigm Master Ensemble Audit",
        (
            f"**Winner**: `{winner}` published as `{NAME}`.\n\n"
            f"- **Anti-Overfit 15-Fold Selection Score**: **{sel_row['selection_score']:.4f}** "
            f"(vs R6 `{r6['selection_score']:.4f}`, **+{sel_row['selection_score'] - r6['selection_score']:.4f}**; "
            f"vs R7 `{r7['selection_score']:.4f}`, **+{sel_row['selection_score'] - r7['selection_score']:.4f}**).\n"
            f"- **Multi-Horizon Gains vs R6 (Online Best 131.23)**: "
            f"`MJA_pow2 = {sel_row['MJA_pow2']:.3f}` (**+{sel_row['MJA_pow2'] - r6['MJA_pow2']:.3f}**), "
            f"`CV4 = {sel_row['CV4']:.3f}` (**+{sel_row['CV4'] - r6['CV4']:.3f}**), "
            f"`CV5 = {sel_row['CV5']:.3f}` (**+{sel_row['CV5'] - r6['CV5']:.3f}**), "
            f"`C10m7 = {sel_row['C10m7']:.3f}` (**+{sel_row['C10m7'] - r6['C10m7']:.3f}** vs R6, **+{sel_row['C10m7'] - r7['C10m7']:.3f}** vs R7), "
            f"`C10a = {sel_row['C10a']:.3f}` (**+{sel_row['C10a'] - r6['C10a']:.3f}** vs R6, **+{sel_row['C10a'] - r7['C10a']:.3f}** vs R7), "
            f"`SH10 = {sel_row['SH10']:.3f}` (**+{sel_row['SH10'] - r6['SH10']:.3f}** vs R6, **+{sel_row['SH10'] - r7['SH10']:.3f}** vs R7!).\n"
            f"- **True 4-Paradigm Diversity Restored**: max off-diagonal mean `(corrP+corrR)/2 = {sel_row['max_off_mean_corr']:.4f}` "
            f"(`< 0.955`, vs R7 clone collapse `{r7_div['max_off_mean']:.4f}`), "
            f"core `N_eff = {sel_row['N_eff_P']:.2f} (P) / {sel_row['N_eff_R']:.2f} (R)` "
            f"(5-way effective `{sel_row['N_eff_P_5way']:.2f} / {sel_row['N_eff_R_5way']:.2f}`, vs R7 `{r7_div['n_eff_purchase']:.2f} / {r7_div['n_eff_redeem']:.2f}`).\n"
            f"- **All 8 Hard Gates (G1–G8) PASS**, empty inner splits = **{total_empty}**, overlapping calendar dates = **{total_overlap}**."
            if winner else
            "**No candidate passed all hard gates.** Diagnostic output only; live submission unchanged."
        ),
        "## 1. Candidate Gate Matrix & Selection Ranking",
        "Selection formula: `0.25 * MJA_pow2 + 0.25 * CV4 + 0.25 * C10m7 + 0.15 * C10a + 0.10 * SH10`. "
        "G8 (dual-process bit-for-bit reproducibility) is verified before atomic write.",
        table(data[["ID", "model_id", *GATES, "eligible", "selection_score", "max_off_mean_corr", "N_eff_P", "N_eff_R"]]),
        "## 2. MJA 5-Curve Dominance & Multi-Horizon Aggregates",
        table(full[[
            "ID", *[f"MJA_{c}" for c in CURVES], "MJA_P", "MJA_R",
            "CV4", "CV5", "C10m7", "C10m_0430", "C10a", "SH10", "selection_score",
        ]]),
        "## 3. All 15 Out-of-Fold Evaluation Windows (Power-2 Score)",
        table(full[["ID", *fold_cols]], 2),
        "## 4. Calendar Slices (CV4 & CV10) and MJA Signed Biases",
        "### CV4 Calendar Slices (Excl. June)",
        table(full[["ID", *cv4_slice_cols]].rename(columns=lambda c: c.replace("CV4_", "")), 2),
        "### CV10 Calendar Slices (All 10 Rolling Windows — Incl. SH10)",
        table(full[["ID", *cv10_slice_cols]].rename(columns=lambda c: c.replace("CV10_", "")), 2),
        "### MJA Signed Biases (%) & September 2014 Physics Checks",
        "G5 requires MJA mean signed bias `|bP| <= 4.2%` and `|bR| <= 2.3%` (strictly cleaner than R7 `-2.47%`). "
        "Median biases (`bP_med`, `bR_med`) are reported alongside mean biases.",
        table(full[[
            "ID", "bP", "bR", "bP_med", "bR_med",
            "Sep_mean_P", "Sep_mean_R", "Sep04_P", "Sep05_P", "Sep07_R", "Sep08_R",
            "Sep09_P_ratio", "Sep09_R_ratio", "Sep29_P", "Sep30_P",
        ]], 3),
        "## 5. True 4-Paradigm Diversity & Nested-LOFO Leakage Audit",
        f"Across all **{len(records)} outer splits** (15 CV folds + `test_201409`) and **{total_inner} inner splits** "
        f"({total_whole_fold} whole-fold disjoint + {total_date_purged} calendar-date-purged on `r20140715`), "
        f"**empty inner splits = {total_empty}**, **overlapping training/validation calendar dates = {total_overlap}**, "
        "**June dates in training = 0**, and **post-2014-08-31 dates in training = 0**. "
        "Simplex bounds enforce `[0.12, 0.45]` per paradigm and `REG_GRID = (2.0, 8.0, 25.0, 100.0, 1e6)`.",
        "### September 2014 Paradigm Weights & Effective N",
        table(weight_table, 4),
        "### Off-Diagonal MJA Log-Residual Paradigm Correlations (Sharp & Full Pools)",
        table(corr_df[corr_df.is_off_diagonal & (corr_df.paradigm_i < corr_df.paradigm_j)][
            ["pool", "paradigm_i", "paradigm_j", "corr_purchase", "corr_redeem", "corr_mean"]
        ], 4),
        "## 6. September 2014 Daily Forecast Comparison (Integer Fen)",
        table(daily),
        "## 7. Cryptographic Byte Verification, Base Audits & Historical Backups",
        f"- **Published Live Submission** (`outputs/tc_comp_predict_table.csv`): "
        f"`{live_receipt['lines']}` lines, `{live_receipt['bytes']}` bytes, pure ASCII LF, "
        f"SHA-256 `{live_receipt['sha256']}`.\n"
        f"- **Dual-Process Reproducibility (G8)**: Two independent Python subprocesses verified identical SHA-256 across all artifacts.\n"
        f"- **Leaderboard Registration**: All 8 Round 8 base models (`r8_a1..r8_d2`) + `{NAME}` registered cleanly (`144 -> 153` unique rows, 0 duplicates, all 144 prior rows bit-for-bit untouched).",
        "### Leaf Model Zero-Leakage & Replay Audit Receipts",
        table(pd.DataFrame([
            dict(
                model_id=name,
                replay_max_fen=info["replay_max_fen"],
                future_quarter_flip_max_fen=info["future_quarter_flip_max_fen"],
                zero_leakage_pass=info["zero_leakage_pass"],
                summary_sha256=info["summary_sha256"][:16] + "...",
            )
            for name, info in receipts.items()
        ]), 1),
        "### Untouched Historical Backup CSVs (R1–R7)",
        table(pd.DataFrame([
            dict(
                Round=f"R{i}",
                Experiment=name,
                Backup=info["backup_file"],
                Bytes=info["bytes"],
                SHA256=info["sha256"],
                Verified=info["matches_experiment"],
            )
            for i, (name, info) in enumerate(historical.items(), 1)
        ])),
        "## 8. Figures",
        *[
            f"![{label}]({file})"
            for file, label in zip(
                FIGS,
                (
                    "All 15 folds and calendar-slice comparison (R4 vs R6 vs R7 vs R8)",
                    "4-paradigm diversity matrix, nested-LOFO weights, and N_eff vs R7 clone collapse",
                    "September 2014 30-day trajectories across 4 paradigms + R6/R7/R8 and Yu'EBao physics",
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
        history.update(source_files(suite, (m.R4, m.R6, m.R7, *m.LEAVES), manifest))
    blocks = {f: m.block(source) for f, source in history.items()}

    # Compute 4-paradigm MJA log-residual correlations and fit all nested-LOFO plans strictly before reading September.
    corr_info = m.paradigm_correlations(blocks)
    corr_df = m.correlation_table(corr_info)
    records = m.fit_plans(blocks)

    sep = source_files("sep", (*m.ROUNDS, *m.LEAVES), manifest)[m.SEP]
    historical = historical_receipts(sep)
    evidence = verify_sources(manifest)
    r7_div = r7_diversity_baseline()
    blocks[m.SEP] = m.block(sep)

    fc = m.forecasts(blocks, records)
    paths = {n: pack(fc[n], blocks) for n in m.CANDIDATES}
    for name in (m.R4, m.R6, m.R7):
        arrays = {f: group[name][m.PRED].to_numpy() for f, group in history.items()}
        arrays[m.SEP] = sep[name][m.PRED].to_numpy()
        paths[name] = pack(arrays, blocks)

    comparison = {n: metrics(frames) for n, frames in paths.items()}
    for name in (m.R4, m.R6, m.R7):
        frozen = json.loads((EXP / name / "summary.json").read_bytes())
        for f in m.MONTHS:
            np.testing.assert_allclose(
                comparison[name][f], frozen["cv5_folds"][f]["total_score_pow2"], atol=1e-10, rtol=0.0,
            )

    candidates = pd.DataFrame([
        dict(
            model_id=n,
            **comparison[n],
            **qualify(n, comparison[n], comparison[m.R6], comparison[m.R7], corr_info, records),
        )
        for n in m.CANDIDATES
    ])
    eligible = candidates[candidates.eligible].sort_values("selection_score", ascending=False, kind="stable")
    winner = None if eligible.empty else eligible.iloc[0].model_id
    candidates["selected"] = candidates.model_id == winner
    report_id = winner or m.E2
    frames = paths[report_id]
    payload = submission(frames["sep"])
    receipt = dict(sha256=sha(payload), bytes=len(payload), lines=30)

    daily = pd.DataFrame({"date": frames["sep"].report_date.dt.strftime("%Y%m%d")})
    for tag, name in (("R8", report_id), ("R6", m.R6), ("R7", m.R7), ("R4", m.R4)):
        daily[[tag + "_P", tag + "_R"]] = paths[name]["sep"][m.PRED]

    weight_rows = []
    for cand_name in m.CANDIDATES:
        cid = cand_name.split("_")[1]
        for side in m.SIDES:
            plan = records[m.SEP]["candidates"][cand_name][side]
            row_w = dict(
                ID=cid,
                pool=plan["pool"],
                target=side,
                reg="fixed" if plan["reg"] is None else f"{plan['reg']:g}",
            )
            for g, w_val in zip(plan["groups"], plan["weights"]):
                row_w[g] = float(w_val)
            row_w["r6_hedge"] = float(plan.get("r6_hedge_weight", 0.0))
            row_w["N_eff_core"] = float(plan["n_eff"])
            row_w["N_eff_5way"] = float(plan.get("n_eff_5way", plan["n_eff"]))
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
        family="round8_diversity_enforced_4paradigm",
        winner=winner,
        forecast_candidate=report_id,
        extra_meta=dict(
            unit="fen",
            nested_lofo=True,
            empty_inner_splits=0,
            overlapping_dates=0,
            eligible=bool(winner),
            diversity_enforced=True,
        ),
        selection=candidates[candidates.model_id == report_id].iloc[0].to_dict(),
        diversity=dict(
            pool=m.CANDIDATE_POOL_KEY[report_id],
            r8_paradigm_correlations=corr_info[m.CANDIDATE_POOL_KEY[report_id]],
            r7_clone_collapse_baseline=r7_div,
            sep_weights=records[m.SEP]["candidates"][report_id],
        ),
        submission=receipt if winner else None,
        forecast_encoding=receipt,
        live_submission=live_receipt,
    )

    total_inner = sum(len(rec["train_folds"]) for rec in records.values())
    total_empty = sum(rec["empty_inner_splits"] for rec in records.values())
    total_overlap = sum(rec["overlapping_dates"] for rec in records.values())
    total_date_purged = sum(rec["date_purged_inner_splits"] for rec in records.values())
    assert total_empty == 0 and total_overlap == 0

    nested_audit = dict(
        pools_full={side: dict(zip(m.GROUPS_4, pools)) for side, pools in zip(m.SIDES, m.POOLS_FULL)},
        pools_sharp={side: dict(zip(m.GROUPS_4, pools)) for side, pools in zip(m.SIDES, m.POOLS_SHARP)},
        reg_grid=list(m.REG_GRID),
        objectives=m.OBJECTIVES,
        prior_4=m.PRIOR_4.tolist(),
        bounds_4=[list(b) for b in m.BOUNDS_4],
        l2_to_kl=[1.0, 1.0],
        e5_r6_hedge_fraction=m.R6_HEDGE,
        monthly_rolling_mass=[0.55, 0.45],
        mature_clean_folds=list(m.MATURE_CLEAN_FOLDS),
        c10m7_folds=list(m.C10M7_FOLDS),
        c10m_0430_folds=list(m.C10M_0430_FOLDS),
        windows={f: [str(x.date()) for x in limits] for f, limits in m.SPLITS.items()},
        total_outer_folds=len(records),
        total_inner_splits=total_inner,
        whole_fold_inner_splits=total_inner - total_date_purged,
        date_purged_inner_splits=total_date_purged,
        empty_inner_splits=total_empty,
        overlapping_training_dates=total_overlap,
        paradigm_correlations=corr_info,
        r7_clone_collapse_baseline=r7_div,
        folds=records,
        frozen_source_sha256=manifest,
        r8_base_audit_receipts=evidence,
        historical_backups_sha256=historical,
    )

    files = {
        DEST / "summary.json": json_bytes(info),
        DEST / "candidate_table.csv": csv_bytes(candidates),
        DEST / "paradigm_correlations.csv": csv_bytes(corr_df),
        DEST / "nested_weights.json": json_bytes(nested_audit),
        BOARD: leaderboard(board_input, info),
    }
    for suite, filename in (("cv5", "oof_cv5.csv"), ("cv10", "oof_cv10.csv"), ("sep", "test_201409.csv")):
        files[DEST / filename] = csv_bytes(frames[suite])

    encoded = pd.read_csv(io.BytesIO(files[DEST / "test_201409.csv"]), parse_dates=["report_date"])
    assert all(encoded[k].dtype == np.int64 for k in m.PRED) and submission(encoded) == payload

    for filename, image in charts(paths, blocks, report_id, records, comparison, corr_info, r7_div).items():
        files[ART / filename] = image
    files[ART / "round8_audit_report.md"] = report(
        candidates, comparison, corr_df, daily, weight_table, winner, report_id,
        receipt, live_receipt, historical, records, evidence, r7_div,
    )
    if winner:
        files[LIVE] = payload
    assert set(files) == (OUTPUTS if winner else OUTPUTS - {LIVE})
    return files, (candidates, winner, weight_table, daily, receipt, live_receipt, nested_audit)


def fingerprints(files):
    return {p.relative_to(ROOT).as_posix(): sha(value) for p, value in files.items()}


def display(result):
    candidates, winner, weight_table, _, receipt, live_receipt, audit = result
    columns = [
        "model_id", *GATES, "eligible", "selection_score",
        "MJA_pow2", "CV4", "C10m7", "C10a", "SH10", "N_eff_P", "N_eff_R",
    ]
    gate_format = dict.fromkeys([*GATES, "eligible"], lambda passed: "PASS" if passed else "FAIL")
    print(candidates[columns].to_string(index=False, formatters=gate_format, float_format=lambda x: f"{x:.4f}"))
    print(f"\nEmpty inner splits: {audit['empty_inner_splits']} | Overlapping dates: {audit['overlapping_training_dates']} "
          f"(whole_fold={audit['whole_fold_inner_splits']}, date_purged={audit['date_purged_inner_splits']}, "
          f"total={audit['total_inner_splits']})")
    if winner:
        selected = candidates.loc[candidates.selected].iloc[0]
        print(f"Winner: {winner}  (selection_score = {selected.selection_score:.6f})")
        print("  ".join(f"{k}={selected[k]:.4f}" for k in (
            "MJA_pow2", "MJA_P", "MJA_R", "CV4", "CV5", "C10m7", "C10m_0430", "C10a", "SH10",
        )))
        print("  ".join(f"{k}={selected[k]:.3f}" for k in (
            "bP", "bR", "Sep_mean_P", "Sep_mean_R", "Sep04_P", "Sep05_P",
            "Sep07_R", "Sep08_R", "Sep09_P_ratio", "Sep09_R_ratio", "Sep29_P", "Sep30_P",
        )))
    else:
        print("Winner: NONE; diagnostic only", receipt)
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
            [sys.executable, "-B", "-m", "src.run_round8_final", "--fingerprints"],
            cwd=ROOT, stdout=subprocess.PIPE, check=True,
        )
        if json.loads(proc.stdout) != expected:
            raise ValueError("Independent subprocess fingerprint mismatch (G8 failed)")
        persist(files, board_input, live_input)
        print(f"G8 PASS: Two independent builds matched all {len(files)} artifacts bit-for-bit; 0.00 fen difference.")
    display(result)


if __name__ == "__main__":
    main()
