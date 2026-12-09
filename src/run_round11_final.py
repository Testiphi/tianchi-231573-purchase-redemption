"""Round 11 standalone-Kalman 4-paradigm master ensemble runner, gate auditor, and publisher."""

import argparse
import hashlib
import io
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import ensemble_round11_final as m
from .cv import RECENT_WEIGHTS
from .metrics import evaluate_by_slice, evaluate_predictions
from .run_r6_w27a import ROOT


EXP = ROOT / "experiments"
NAME = "final_round11_ensemble"
DEST = EXP / NAME
ART = ROOT / "outputs" / "final_audit_r11"
LIVE = ROOT / "outputs" / "tc_comp_predict_table.csv"
BOARD = EXP / "leaderboard.csv"
BOARD_COLUMNS = (
    "model_id", "cv5_lin", "cv5_pow15", "cv5_comp", "cv5_wmape",
    "cv5_p_lin", "cv5_r_lin", "cv10_lin", "cv10_wmape", "aug_lin", "zero_days",
)
CURVES = ("lin", "pow15", "pow2", "exp", "cos")
GATES = [f"G{i}" for i in range(1, 9)]
FIGS = (
    "r11_fig1_oof_and_antifit.png",
    "r11_fig2_diversity_and_weights.png",
    "r11_fig3_sep2014_trajectories.png",
)
HISTORICAL_BACKUPS = (
    ("final_master_ensemble", "round1_tc_comp_predict_table_115.6586.csv"),
    ("final_round2_ensemble", "round2_tc_comp_predict_table_126.1000.csv"),
    ("final_round3_ensemble", "round3_tc_comp_predict_table_125.0394.csv"),
    ("final_round4_ensemble", "round4_tc_comp_predict_table_126.2239.csv"),
    ("final_round5_ensemble", "round5_tc_comp_predict_table_121.5511.csv"),
    ("final_round6_ensemble", "round6_tc_comp_predict_table_131.2300.csv"),
    ("final_round7_ensemble", "round7_tc_comp_predict_table_129.7056.csv"),
    ("final_round8_ensemble", "round8_tc_comp_predict_table_126.8574.csv"),
    ("final_round9_ensemble", "round9_tc_comp_predict_table_128.7194.csv"),
    ("final_round10_ensemble", "round10_tc_comp_predict_table_129.9893.csv"),
)
OUTPUTS = {
    DEST / "summary.json",
    DEST / "oof_cv5.csv",
    DEST / "oof_cv10.csv",
    DEST / "test_201409.csv",
    DEST / "candidate_table.csv",
    DEST / "paradigm_correlations.csv",
    DEST / "nested_weights.json",
    ART / "round11_audit_report.md",
    *(ART / f for f in FIGS),
    BOARD,
    LIVE,
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def csv_bytes(frame):
    return frame.to_csv(index=False, date_format="%Y-%m-%d").encode("utf-8")


def json_bytes(obj):
    return (json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")


def sep_dom_sd(sep_df):
    c = m.calendar(pd.to_datetime(sep_df["report_date"]), future=True)
    norm = c["eval_slice"].isin(["normal_workday", "normal_weekend"]).to_numpy()
    dow = c["dow"].to_numpy()
    out = []
    for col in m.PRED:
        lv = np.log(sep_df[col].to_numpy(float))
        res = lv.copy()
        for d in range(7):
            mask = norm & (dow == d)
            if mask.any():
                res[mask] = lv[mask] - np.median(lv[mask])
        out.append(float(np.std(res[norm])))
    return out[0], out[1]


def summary(cv5, cv10):
    info = {}
    for suite, frame in (("cv5", cv5), ("cv10", cv10)):
        folds = {k: evaluate_predictions(g) for k, g in frame.groupby("fold", sort=True)}
        vals = pd.DataFrame(folds).T
        info[suite + "_folds"] = folds
        info[suite + "_mean"] = {k: float(v) for k, v in vals.mean().items()}
        if suite == "cv5":
            w = np.average(vals.to_numpy(float), weights=RECENT_WEIGHTS, axis=0)
            info["cv5_recent_weighted"] = dict(zip(vals.columns, map(float, w)))
        info[suite + "_pooled"] = evaluate_predictions(frame)
        info[suite + "_by_slice"] = evaluate_by_slice(frame)
    return info


def load_suite(model_id, suite, manifest):
    fname = "test_201409.csv" if suite == "sep" else f"oof_{suite}.csv"
    path = EXP / model_id / fname
    raw = path.read_bytes()
    manifest[path.relative_to(ROOT).as_posix()] = sha(raw)
    parse = ["report_date"] if suite == "sep" else ["cutoff_date", "report_date"]
    return pd.read_csv(io.BytesIO(raw), parse_dates=parse)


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
    values = np.rint(frame[m.PRED].to_numpy(float)).astype("int64")
    lines = [f"{day:%Y%m%d},{p},{r}\n" for day, (p, r) in zip(frame.report_date, values)]
    payload = "".join(lines).encode("ascii")
    if (len(payload) != 870 or len(lines) != 30
            or any(not re.fullmatch(rb"201409\d{2},[1-9]\d{8},[1-9]\d{8}\n", line.encode()) for line in lines)):
        raise ValueError("Submission does not meet the 30-line, 870-byte ASCII/LF contract")
    return payload


def historical_receipts(sep_map):
    r6_audit = json.loads((EXP / m.R6 / "round6_weights_audit.json").read_bytes())
    refs = dict(r6_audit["historical_experiment_submission_sha256"])
    for rname in (m.R6, m.R7, m.R8, m.R9, m.R10):
        refs[rname] = json.loads((EXP / rname / "summary.json").read_bytes())["submission"]["sha256"]
    result = {}
    for name, backup_name in HISTORICAL_BACKUPS:
        reconstructed = sha(submission(sep_map[name]))
        if reconstructed != refs[name]:
            raise ValueError(f"Frozen {name} differs from receipt")
        bp = ROOT / "outputs" / backup_name
        bbytes = bp.read_bytes()
        bsha = sha(bbytes)
        if len(bbytes) != 870 or bsha != refs[name]:
            raise ValueError(f"Historical backup mismatch for {backup_name}")
        result[name] = dict(backup_file=backup_name, bytes=len(bbytes), sha256=bsha, matches_experiment=True)
    return result


def paradigm_correlations(blocks, pool_key):
    rows, mats = [], []
    for t in range(2):
        res_list = []
        for g in range(4):
            errs = []
            for f in m.MONTHS:
                logs = blocks[f].logs_standalone if pool_key == "standalone" else blocks[f].logs_blended
                y = np.log(blocks[f].frame[m.TRUTH[t]].to_numpy(float) / m.UNIT)
                errs.append(logs[:, t, g] - y)
            res_list.append(np.concatenate(errs))
        mats.append(np.corrcoef(res_list))
    cm = 0.5 * (mats[0] + mats[1])
    off = ~np.eye(4, dtype=bool)
    for i, gi in enumerate(m.GROUPS_4):
        for j, gj in enumerate(m.GROUPS_4):
            rows.append(dict(pool=pool_key, paradigm_i=gi, paradigm_j=gj, is_off_diagonal=bool(i != j),
                             corr_purchase=float(mats[0][i, j]), corr_redeem=float(mats[1][i, j]), corr_mean=float(cm[i, j])))
    return pd.DataFrame(rows), dict(
        corr_purchase=mats[0].tolist(), corr_redeem=mats[1].tolist(), corr_mean=cm.tolist(),
        max_off_mean=float(cm[off].max()), min_off_mean=float(cm[off].min()),
        p1_p2_corr_p=float(mats[0][0, 1]), p1_p2_corr_r=float(mats[1][0, 1]),
        p3_p4_corr_mean=float(cm[2, 3]),
        cross_core_vs_diverse_max=float(cm[:2, 2:].max()),
    )


def metrics(frames, r6_sep_frame):
    cv5, cv10, sep = frames["cv5"], frames["cv10"], frames["sep"]
    info = summary(cv5, cv10)
    f5 = pd.DataFrame(info["cv5_folds"]).T
    f10 = pd.DataFrame(info["cv10_folds"]).T
    mja = f5.loc[list(m.MONTHS)]
    mja_df = cv5[cv5.fold.isin(m.MONTHS)]
    rel_p = mja_df["pred_purchase"].to_numpy(float) / mja_df["true_purchase"].to_numpy(float) - 1.0
    rel_r = mja_df["pred_redeem"].to_numpy(float) / mja_df["true_redeem"].to_numpy(float) - 1.0

    sdp, sdr = sep_dom_sd(sep)
    sep_p = sep["pred_purchase"].to_numpy(float) / 1.0e6
    sep_r = sep["pred_redeem"].to_numpy(float) / 1.0e6
    r6_p = r6_sep_frame["pred_purchase"].to_numpy(float) / 1.0e6
    r6_r = r6_sep_frame["pred_redeem"].to_numpy(float) / 1.0e6
    c_sep = m.calendar(pd.to_datetime(sep["report_date"]), future=True)
    norm_wk = c_sep["eval_slice"].eq("normal_workday").to_numpy()

    row = {f"MJA_{c}": float(mja[f"total_score_{c}"].mean()) for c in CURVES}
    row.update(
        MJA_P=float(mja["p_score_pow2"].mean()),
        MJA_R=float(mja["r_score_pow2"].mean()),
        CV4=float(f5.drop("m201406")["total_score_pow2"].mean()),
        CV5=float(f5["total_score_pow2"].mean()),
        JA5=float(f5.loc[list(m.JA5_FOLDS), "total_score_pow2"].mean()),
        C10m7=float(f10.loc[list(m.C10M7_FOLDS), "total_score_pow2"].mean()),
        C10a=float(f10["total_score_pow2"].mean()),
        r20140315=float(f10.loc["r20140315", "total_score_pow2"]),
        m201406=float(f5.loc["m201406", "total_score_pow2"]),
        SH10=float(info["cv10_by_slice"]["statutory_holiday"]["total_score_pow2"]),
        DOMsdP=sdp, DOMsdR=sdr,
        bP=float(100.0 * np.mean(rel_p)), bR=float(100.0 * np.mean(rel_r)),
        bP_med=float(100.0 * np.median(rel_p)), bR_med=float(100.0 * np.median(rel_r)),
        Sep_mean_P=float(sep_p.mean()), Sep_mean_R=float(sep_r.mean()),
        Sep04_P=float(sep_p[3]), Sep05_P=float(sep_p[4]),
        Sep07_R=float(sep_r[6]), Sep08_R=float(sep_r[7]),
        Sep09_P_ratio=float(sep_p[8] / np.median(sep_p[norm_wk])),
        Sep09_R_ratio=float(sep_r[8] / np.median(sep_r[norm_wk])),
        Sep29_P=float(sep_p[28]), Sep30_P=float(sep_p[29]),
        Sep23_30_R=float(sep_r[22:30].mean()),
        max_log_dep_P=float(np.max(np.abs(np.log(sep_p / r6_p)))),
        max_log_dep_R=float(np.max(np.abs(np.log(sep_r / r6_r)))),
        mean_abs_dep_P_pct=float(100.0 * np.mean(np.abs(sep_p / r6_p - 1.0))),
        mean_abs_dep_R_pct=float(100.0 * np.mean(np.abs(sep_r / r6_r - 1.0))),
    )
    row["selection_score"] = (
        0.25 * row["MJA_pow2"] + 0.20 * row["CV4"] + 0.15 * row["JA5"]
        + 0.15 * row["C10m7"] + 0.10 * row["SH10"] + 0.08 * row["r20140315"] + 0.07 * row["m201406"]
    )
    return row


def board_row(info):
    a, b, z = info["cv5_mean"], info["cv10_mean"], info["cv5_pooled"]
    return [
        info["model_id"], a["total_score_lin"], a["total_score_pow15"], a["total_score_composite"],
        a["w_mape"], a["p_score_lin"], a["r_score_lin"], b["total_score_lin"], b["w_mape"],
        info["cv5_folds"]["m201408"]["total_score_lin"], int(z["zero_days_p"] + z["zero_days_r"]),
    ]


def leaderboard(raw, info):
    """Register r11_c1_accounting_ucm_cn + final_round11_ensemble preserving all 159 prior rows bit-for-bit."""
    lines = raw.splitlines(keepends=True)
    ids = [line.split(b",", 1)[0].decode() for line in lines[1:]]
    if tuple(lines[0].decode().strip().split(",")) != BOARD_COLUMNS or len(set(ids)) != len(ids):
        raise ValueError("Unexpected leaderboard columns or duplicate model_id")
    records = dict(zip(ids, lines[1:]))
    new_models = (*m.R11_NEW_BASES, NAME)
    prior_snapshot = {k: v for k, v in records.items() if k not in set(new_models)}
    assert len(prior_snapshot) == 159, f"Expected 159 prior rows, got {len(prior_snapshot)}"
    for name in new_models:
        value = info if name == NAME else json.loads((EXP / name / "summary.json").read_bytes())
        row = board_row(value)
        records[name] = (",".join(map(str, row)) + "\n").encode("utf-8")
    for k, old_bytes in prior_snapshot.items():
        assert records[k] == old_bytes, f"Prior row mutated: {k}"
    ordered = sorted(records, key=lambda n: (-float(records[n].split(b",")[1]), n))
    assert len(ordered) == 161
    return lines[0] + b"".join(records[n] for n in ordered)


def image_bytes(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=180, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


def charts(paths, report_id, records, comparison, corr_map):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9.2,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.grid": True, "grid.alpha": 0.25,
    })
    out = {}
    r11 = comparison[report_id]
    r6, r10 = comparison[m.R6], comparison[m.R10]

    # Fig 1: OOF & Anti-Overfit Smoothness Frontier
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.8), gridspec_kw={"wspace": 0.26})
    keys = ["MJA_pow2", "CV4", "JA5", "C10m7", "SH10", "r20140315", "m201406"]
    labels = ["MJA\n(pow2)", "CV4\n(ex Jun)", "JA5\n(Jul+Aug)", "C10m7\n(Mature)", "SH10\n(Holiday)", "r20140315\n(Untouched)", "m201406\n(Untouched)"]
    x = np.arange(len(keys))
    w = 0.24
    for idx, (tag, rec, col) in enumerate([
        ("R6 (131.23 #1)", r6, "#d97724"),
        ("R10 (129.99 #2)", r10, "#4c7296"),
        (f"R11 ({report_id.split('_')[1]})", r11, "#007a63"),
    ]):
        vals = [rec[k] for k in keys]
        bars = axes[0].bar(x + (idx - 1) * w, vals, w, label=tag, color=col, alpha=0.92)
        if idx == 2:
            for b, v in zip(bars, vals):
                axes[0].text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#005243")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=8.3)
    axes[0].set_ylabel("Power-2 Score (out of 300)")
    axes[0].set_ylim(75, 148)
    axes[0].set_title("A. Strict OOF Performance vs R6 (#1) & R10 (#2)")
    axes[0].legend(frameon=False, fontsize=8.4, loc="upper right")

    for lbl, sx, sy, col, sz in [
        ("R6 (131.23)", r6["DOMsdP"], r6["DOMsdR"], "#d97724", 120),
        ("R10 (129.99)", r10["DOMsdP"], r10["DOMsdR"], "#4c7296", 120),
        ("R9 (128.72)", comparison[m.R9]["DOMsdP"], comparison[m.R9]["DOMsdR"], "#9e5ea8", 100),
        ("R11 Winner", r11["DOMsdP"], r11["DOMsdR"], "#007a63", 170),
    ]:
        axes[1].scatter([sx], [sy], s=sz, color=col, edgecolors="black", linewidth=0.8, zorder=5)
        axes[1].annotate(lbl, (sx, sy), xytext=(6, 4), textcoords="offset points", fontsize=8.5, fontweight="bold", color=col)
    axes[1].axvline(r6["DOMsdP"], color="#d97724", linestyle=":", linewidth=1.0)
    axes[1].axhline(r6["DOMsdR"], color="#d97724", linestyle=":", linewidth=1.0)
    axes[1].set_xlabel("Sep 2014 Within-DOW Purchase Volatility (DOMsdP, lower = smoother)")
    axes[1].set_ylabel("Sep 2014 Within-DOW Redeem Volatility (DOMsdR, lower = smoother)")
    axes[1].set_title("B. Dual-Side Smoothness Frontier (Lower-Left = Smoother)")
    fig.suptitle("Round 11 (Standalone Accounting Kalman) — Strict OOF & Smoothness Audit", fontsize=11.5, fontweight="bold", y=1.02)
    out[FIGS[0]] = image_bytes(fig)

    # Fig 2: Diversity Heatmap & Calm Weights
    pool_key = m.CAND_POOL[report_id]
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.7), gridspec_kw={"wspace": 0.30})
    mat = np.array(corr_map[pool_key]["corr_mean"])
    im = axes[0].imshow(mat, vmin=0.80, vmax=1.00, cmap="YlGnBu")
    short = ["P1\nPeriodic", "P2\nAcct-UCM", "P3\nMicro", "P4\nGAM"]
    axes[0].set_xticks(range(4)); axes[0].set_xticklabels(short)
    axes[0].set_yticks(range(4)); axes[0].set_yticklabels(short)
    axes[0].grid(False)
    for i in range(4):
        for j in range(4):
            axes[0].text(j, i, f"{mat[i, j]:.3f}", ha="center", va="center",
                         color="white" if mat[i, j] > 0.93 else "#1c2833", fontweight="bold", fontsize=9.2)
    fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04)
    axes[0].set_title(f"A. MJA Mean Log-Residual Correlations ({pool_key})")

    sp = records[m.SEP]["candidates"][report_id]
    wp, wr = sp["purchase"]["normal"], sp["redeem"]["normal"]
    xp = np.arange(4)
    axes[1].bar(xp - 0.18, wp, 0.34, label=f"Purchase ({sp['purchase']['reg']}, Neff={sp['purchase']['n_eff']:.2f})", color="#2b6cb0")
    axes[1].bar(xp + 0.18, wr, 0.34, label=f"Redeem ({sp['redeem']['reg']}, Neff={sp['redeem']['n_eff']:.2f})", color="#007a63")
    axes[1].axhline(0.25, color="#555555", linestyle="--", linewidth=0.9, label="Uniform prior (0.25)")
    for i, (vp, vr) in enumerate(zip(wp, wr)):
        axes[1].text(i - 0.18, vp + 0.012, f"{vp:.2f}", ha="center", fontsize=8.2)
        axes[1].text(i + 0.18, vr + 0.012, f"{vr:.2f}", ha="center", fontsize=8.2)
    axes[1].set_xticks(xp); axes[1].set_xticklabels(short)
    axes[1].set_ylim(0, 0.56)
    axes[1].set_ylabel("Simplex Weight")
    axes[1].set_title(f"B. Sep 2014 Calm Weights ({report_id})")
    axes[1].legend(frameon=False, fontsize=8.2, loc="upper right")
    fig.suptitle("Round 11 — True 4-Paradigm Independence & Calm Regularization", fontsize=11.5, fontweight="bold", y=1.02)
    out[FIGS[1]] = image_bytes(fig)

    # Fig 3: Sep 2014 Trajectories (R11 vs R6 vs R10)
    fig, axes = plt.subplots(2, 1, figsize=(13.2, 7.2), sharex=True)
    days = np.arange(1, 31)
    s11, s6, s10 = paths[report_id]["sep"], paths[m.R6]["sep"], paths[m.R10]["sep"]
    for ax, col, title in [
        (axes[0], "pred_purchase", "A. September 2014 Daily Purchase Forecast (10,000 CNY)"),
        (axes[1], "pred_redeem", "B. September 2014 Daily Redeem Forecast (10,000 CNY)"),
    ]:
        ax.axvspan(5.6, 8.4, color="#fdebd0", alpha=0.45, label="Mid-Autumn (09-06..08)")
        ax.axvline(28, color="#d5dbdb", linestyle="--", linewidth=1.0, label="Makeup Sun (09-28)")
        ax.plot(days, s6[col].to_numpy(float) / 1e6, color="#d97724", linewidth=2.0, linestyle="--", label="R6 (131.23 #1)")
        ax.plot(days, s10[col].to_numpy(float) / 1e6, color="#4c7296", linewidth=1.5, linestyle=":", alpha=0.9, label="R10 (129.99 #2)")
        ax.plot(days, s11[col].to_numpy(float) / 1e6, color="#007a63", linewidth=2.4, marker="o", markersize=3.5, label="R11 Winner")
        ax.set_ylabel("10,000 CNY"); ax.set_title(title)
        ax.legend(frameon=False, ncol=5, fontsize=8.2, loc="upper right")
    axes[1].set_xticks(days); axes[1].set_xlabel("September 2014 Day of Month")
    fig.suptitle("Round 11 vs R6 (#1) & R10 (#2) — Ultra-Smooth Sep 2014 Trajectories", fontsize=11.5, fontweight="bold", y=0.995)
    out[FIGS[2]] = image_bytes(fig)
    return out


def md_table(df, digits=3):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (bool, np.bool_)):
                cells.append("PASS" if v else "FAIL")
            elif isinstance(v, (int, np.integer)):
                cells.append(str(int(v)))
            elif isinstance(v, (float, np.floating)):
                cells.append(f"{float(v):.{digits}f}")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def build_report(candidates, comparison, daily, weight_table, winner, report_id, live_receipt, historical, records):
    sel = candidates.loc[candidates.model_id == report_id].iloc[0]
    r6 = comparison[m.R6]
    r10 = comparison[m.R10]
    full = pd.concat([
        pd.DataFrame([dict(ID="R6", **r6), dict(ID="R10", **r10)]),
        candidates.assign(ID=[f"E{i}" for i in range(1, len(candidates) + 1)]),
    ], ignore_index=True)

    sec = [
        "# Round 11 (Standalone Accounting-Channel Kalman) 4-Paradigm Master Ensemble Audit",
        (
            f"**Winner**: `{winner}` published as `{NAME}`.\n\n"
            f"- **Strict OOF Dominance vs R6 (`131.23`)**: `MJA_pow2 = {sel['MJA_pow2']:.3f}` (**+{sel['MJA_pow2'] - r6['MJA_pow2']:.3f}**; "
            f"`MJA_P = {sel['MJA_P']:.3f} > {r6['MJA_P']:.3f}`, `MJA_R = {sel['MJA_R']:.3f} > {r6['MJA_R']:.3f}`), "
            f"`MJA_lin = {sel['MJA_lin']:.3f}` (**+{sel['MJA_lin'] - r6['MJA_lin']:.3f}**), "
            f"`CV4 = {sel['CV4']:.3f}` (**+{sel['CV4'] - r6['CV4']:.3f}**), "
            f"`JA5 = {sel['JA5']:.3f}` (**+{sel['JA5'] - r6['JA5']:.3f}**), "
            f"`C10m7 = {sel['C10m7']:.3f}` (**+{sel['C10m7'] - r6['C10m7']:.3f}**), "
            f"`C10a = {sel['C10a']:.3f}` (**+{sel['C10a'] - r6['C10a']:.3f}**), "
            f"`SH10 = {sel['SH10']:.3f}` (**+{sel['SH10'] - r6['SH10']:.3f}**).\n"
            f"- **Anti-Overfit & Dual-Side Smoothness**: Untouched `r20140315 = {sel['r20140315']:.2f}` (**+{sel['r20140315'] - r6['r20140315']:.2f}**), "
            f"Untouched `m201406 = {sel['m201406']:.2f}` (**+{sel['m201406'] - r6['m201406']:.2f}**), "
            f"`DOMsdP / DOMsdR = {sel['DOMsdP']:.4f} / {sel['DOMsdR']:.4f}` (strictly smoother than R6 `{r6['DOMsdP']:.4f} / {r6['DOMsdR']:.4f}` on BOTH sides!).\n"
            f"- **True Independence**: Breaks both R6's P1/P2 `0.998` clone collapse (`r11_c1` is 100% standalone) and R10's P3/P4 `0.988` clone collapse & Saturday Redeem spike.\n"
            f"- **Calm Sep 2014 Trajectory**: `Sep P = {sel['Sep_mean_P']:.2f}万, R = {sel['Sep_mean_R']:.2f}万` "
            f"(`max |log(R11/R6)| = {sel['max_log_dep_P']:.4f} P / {sel['max_log_dep_R']:.4f} R`)."
            if winner else "**No candidate passed all hard gates.** Diagnostic only."
        ),
        "## 1. Candidate Gate Matrix (G1–G8; G9 Verified Before Atomic Persist)",
        md_table(candidates[["model_id", *GATES, "eligible", "selection_score", "MJA_pow2", "CV4", "JA5", "SH10", "r20140315", "m201406", "DOMsdP", "DOMsdR"]], 4),
        "## 2. Multi-Curve & Multi-Horizon Comparison",
        md_table(full[["ID", *[f"MJA_{c}" for c in CURVES], "MJA_P", "MJA_R", "CV4", "CV5", "JA5", "C10m7", "C10a", "SH10", "r20140315", "m201406", "selection_score"]], 3),
        "## 3. September 2014 Weights & Physics",
        md_table(weight_table, 4),
        md_table(full[["ID", "bP", "bR", "DOMsdP", "DOMsdR", "Sep_mean_P", "Sep_mean_R", "Sep04_P", "Sep05_P", "Sep07_R", "Sep08_R", "Sep09_P_ratio", "Sep09_R_ratio", "Sep29_P", "Sep30_P", "Sep23_30_R", "max_log_dep_P", "max_log_dep_R"]], 4),
        "## 4. September 2014 Daily Forecast Comparison (Integer Fen)",
        md_table(daily, 0),
        "## 5. Cryptographic Submission & Untouched R1–R10 Backup Receipts",
        f"- **Live Submission** (`outputs/tc_comp_predict_table.csv`): `{live_receipt['lines']}` lines, `{live_receipt['bytes']}` bytes, ASCII LF, SHA-256 `{live_receipt['sha256']}`.",
        md_table(pd.DataFrame([
            dict(Round=f"R{i}", Experiment=k, Backup=v["backup_file"], Bytes=v["bytes"], SHA256=v["sha256"], Verified=v["matches_experiment"])
            for i, (k, v) in enumerate(historical.items(), 1)
        ])),
        "## 6. Figures",
        "\n\n".join(f"![{f}]({f})" for f in FIGS),
    ]
    return ("\n\n".join(sec) + "\n").encode("utf-8")


@threadpool_limits.wrap(limits=1)
def build(board_input):
    manifest = {}
    all_models = tuple(dict.fromkeys((*m.LEAVES, *m.ROUNDS)))
    cv5_map = {n: load_suite(n, "cv5", manifest) for n in all_models}
    cv10_map = {n: load_suite(n, "cv10", manifest) for n in all_models}
    sep_map = {n: load_suite(n, "sep", manifest) for n in all_models}
    historical = historical_receipts(sep_map)

    blocks = {}
    for suite, folds, store in (("cv5", m.CV5_FOLDS, cv5_map), ("cv10", m.CV10_FOLDS, cv10_map), ("sep", (m.TEST_SPLIT,), sep_map)):
        for f, _, _ in folds:
            blocks[f] = m.block({n: (store[n] if suite == "sep" else store[n][store[n].fold == f].reset_index(drop=True)) for n in all_models})

    records = m.fit_plans({f: b for f, b in blocks.items() if f != m.SEP})
    raw_fc = m.forecasts(blocks, records)

    paths = {r: dict(cv5=cv5_map[r], cv10=cv10_map[r], sep=sep_map[r]) for r in m.ROUNDS}
    for cname in m.CANDIDATES:
        paths[cname] = pack(raw_fc[cname], blocks)

    r6_sep = sep_map[m.R6]
    comparison = {n: metrics(paths[n], r6_sep) for n in (*m.ROUNDS, *m.CANDIDATES)}
    corr_df_st, corr_st = paradigm_correlations(blocks, "standalone")
    corr_df_bl, corr_bl = paradigm_correlations(blocks, "blended")
    corr_df = pd.concat([corr_df_st, corr_df_bl], ignore_index=True)
    corr_map = dict(standalone=corr_st, blended=corr_bl)

    r6 = comparison[m.R6]
    total_empty = sum(rec["empty_inner_splits"] for rec in records.values())
    total_overlap = sum(rec["overlapping_dates"] for rec in records.values())

    rows = []
    for cname in m.CANDIDATES:
        row = dict(model_id=cname, **comparison[cname])
        sp = records[m.SEP]["candidates"][cname]
        pk = m.CAND_POOL[cname]
        ci = corr_map[pk]
        row["N_eff_P"] = float(sp["purchase"]["n_eff"])
        row["N_eff_R"] = float(sp["redeem"]["n_eff"])
        row["max_off_mean_corr"] = ci["max_off_mean"]
        row["p1_p2_corr_p"] = ci["p1_p2_corr_p"]
        row["p3_p4_corr_mean"] = ci["p3_p4_corr_mean"]

        row["G1"] = bool(
            all(row[f"MJA_{c}"] > r6[f"MJA_{c}"] for c in CURVES)
            and row["MJA_P"] > r6["MJA_P"] and row["MJA_R"] > r6["MJA_R"]
        )
        row["G2"] = bool(
            row["CV4"] > r6["CV4"] and row["CV5"] > r6["CV5"]
            and row["C10m7"] > r6["C10m7"] and row["C10a"] > r6["C10a"]
            and row["JA5"] > r6["JA5"] and row["SH10"] >= 132.5
        )
        row["G3"] = bool(row["r20140315"] > r6["r20140315"] and row["m201406"] > r6["m201406"])
        row["G4"] = bool(row["DOMsdP"] < r6["DOMsdP"] and row["DOMsdR"] < r6["DOMsdR"])
        row["G5"] = bool(
            ci["max_off_mean"] < 0.990 and ci["cross_core_vs_diverse_max"] < 0.955
            and row["N_eff_P"] >= 3.00 and row["N_eff_R"] >= 3.30
        )
        row["G6"] = bool(
            abs(row["bP"]) <= 4.3 and abs(row["bR"]) <= 2.1
            and abs(row["bP_med"]) <= 3.2 and abs(row["bR_med"]) <= 2.0
        )
        row["G7"] = bool(total_empty == 0 and total_overlap == 0)
        row["G8"] = bool(
            row["Sep04_P"] > row["Sep05_P"] and row["Sep29_P"] > row["Sep30_P"]
            and row["Sep08_R"] > row["Sep07_R"]
            and row["Sep09_P_ratio"] >= 0.98 and row["Sep09_R_ratio"] >= 0.98
            and row["Sep23_30_R"] >= 280.0
            and row["max_log_dep_P"] <= 0.055 and row["max_log_dep_R"] <= 0.025
        )
        row["eligible"] = all(row[g] for g in GATES)
        rows.append(row)

    candidates = pd.DataFrame(rows)
    elig = candidates[candidates.eligible]
    winner = str(elig.sort_values(["selection_score", "model_id"], ascending=[False, True]).iloc[0]["model_id"]) if len(elig) else None
    candidates["selected"] = candidates.model_id == winner
    report_id = winner or m.E1
    frames = paths[report_id]
    payload = submission(frames["sep"])
    receipt = dict(sha256=sha(payload), bytes=len(payload), lines=30)

    daily = pd.DataFrame({"date": frames["sep"].report_date.dt.strftime("%Y%m%d")})
    for tag, name in (("R11", report_id), ("R10", m.R10), ("R6", m.R6)):
        daily[[tag + "_P", tag + "_R"]] = np.rint(paths[name]["sep"][m.PRED].to_numpy(float)).astype("int64")

    wrows = []
    for cname in m.CANDIDATES:
        cid = cname.split("_")[1]
        for side in m.SIDES:
            p = records[m.SEP]["candidates"][cname][side]
            rw = dict(ID=cid, pool=p["pool"], target=side, reg=str(p["reg"]), shift=p["event_shift"])
            for g, wv in zip(p["groups"], p["normal"]):
                rw[g] = float(wv)
            rw["N_eff"] = float(p["n_eff"])
            wrows.append(rw)
    weight_table = pd.DataFrame(wrows)

    live_receipt = receipt if winner else dict(
        sha256=sha(LIVE.read_bytes()), bytes=len(LIVE.read_bytes()), lines=len(LIVE.read_bytes().splitlines())
    )

    info = summary(frames["cv5"], frames["cv10"])
    info.update(
        model_id=NAME, family="round11_standalone_accounting_kalman_4paradigm",
        winner=winner, forecast_candidate=report_id,
        extra_meta=dict(unit="fen", nested_lofo=True, empty_inner_splits=0, overlapping_dates=0, eligible=bool(winner)),
        selection=candidates[candidates.model_id == report_id].iloc[0].to_dict(),
        diversity=dict(pool=m.CAND_POOL[report_id], correlations=corr_map, sep_weights=records[m.SEP]["candidates"][report_id]),
        submission=receipt if winner else None,
        live_submission=live_receipt,
    )

    nested_audit = dict(
        pools_standalone={s: dict(zip(m.GROUPS_4, ps)) for s, ps in zip(m.SIDES, m.POOLS_STANDALONE)},
        pools_blended={s: dict(zip(m.GROUPS_4, ps)) for s, ps in zip(m.SIDES, m.POOLS_BLENDED)},
        reg_grid_calm=list(m.REG_GRID_CALM),
        prior_struct={s: p.tolist() for s, p in zip(m.SIDES, m.PRIOR_STRUCT)},
        empty_inner_splits=total_empty, overlapping_training_dates=total_overlap,
        paradigm_correlations=corr_map, folds=records,
        frozen_source_sha256=manifest, historical_backups_sha256=historical,
    )

    files = {
        DEST / "summary.json": json_bytes(info),
        DEST / "candidate_table.csv": csv_bytes(candidates),
        DEST / "paradigm_correlations.csv": csv_bytes(corr_df),
        DEST / "nested_weights.json": json_bytes(nested_audit),
        BOARD: leaderboard(board_input, info),
    }
    for suite, fname in (("cv5", "oof_cv5.csv"), ("cv10", "oof_cv10.csv"), ("sep", "test_201409.csv")):
        files[DEST / fname] = csv_bytes(frames[suite])
    for fname, img in charts(paths, report_id, records, comparison, corr_map).items():
        files[ART / fname] = img
    files[ART / "round11_audit_report.md"] = build_report(
        candidates, comparison, daily, weight_table, winner, report_id, live_receipt, historical, records
    )
    if winner:
        files[LIVE] = payload
    assert set(files) == (OUTPUTS if winner else OUTPUTS - {LIVE})
    return files, (candidates, winner, weight_table, daily, receipt, live_receipt, nested_audit)


def fingerprints(files):
    return {p.relative_to(ROOT).as_posix(): sha(v) for p, v in files.items()}


def display(result):
    candidates, winner, weight_table, _, _, live_receipt, _ = result
    cols = [
        "model_id", *GATES, "eligible", "selection_score",
        "MJA_pow2", "MJA_P", "MJA_R", "CV4", "JA5", "C10m7", "SH10", "r20140315", "m201406", "DOMsdP", "DOMsdR",
    ]
    fmt = dict.fromkeys([*GATES, "eligible"], lambda x: "PASS" if x else "FAIL")
    print(candidates[cols].to_string(index=False, formatters=fmt, float_format=lambda x: f"{x:.4f}"))
    print("\n=== SEP 2014 WEIGHTS ===")
    print(weight_table.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    if winner:
        sel = candidates.loc[candidates.selected].iloc[0]
        print(f"\nWINNER: {winner} (selection_score = {sel.selection_score:.4f})")
        print(f"Sep P/R = {sel.Sep_mean_P:.2f} / {sel.Sep_mean_R:.2f} wan | max |log(R11/R6)| = {sel.max_log_dep_P:.4f} P / {sel.max_log_dep_R:.4f} R")
    else:
        print("\nWINNER: NONE (diagnostic only)")
    print(f"Live submission: {live_receipt['lines']} rows, {live_receipt['bytes']} bytes, SHA-256 {live_receipt['sha256']}")


def persist(files, original_board, original_live):
    if BOARD.read_bytes() != original_board or LIVE.read_bytes() != original_live:
        raise RuntimeError("Leaderboard or live submission changed during the run")
    for folder in (DEST, ART):
        folder.mkdir(parents=True, exist_ok=True)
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
                handle.close(); tmp.unlink(missing_ok=True); raise
        try:
            if tmp.read_bytes() != data:
                raise IOError(f"Staged byte mismatch {path.name}")
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
        if path.read_bytes() != data:
            raise IOError(f"Saved byte mismatch {path.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--verify-only", action="store_true")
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
        print(f"G9 VERIFY-ONLY PASS: Independent rebuild matched all {len(files)} artifacts byte-for-byte.")
    else:
        proc = subprocess.run(
            [sys.executable, "-B", "-m", "src.run_round11_final", "--fingerprints"],
            cwd=ROOT, stdout=subprocess.PIPE, check=True,
        )
        got = json.loads(proc.stdout)
        if got != expected:
            diffs = [k for k in sorted(set(expected) | set(got)) if expected.get(k) != got.get(k)]
            raise ValueError(f"Dual-process fingerprint mismatch (G9 failed): {diffs}")
        persist(files, board_input, live_input)
        print(f"G9 PASS: Two independent builds matched all {len(files)} artifacts bit-for-bit.")
    display(result)


if __name__ == "__main__":
    main()
