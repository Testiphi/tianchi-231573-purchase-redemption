"""Rank experiment summaries by mean calendar-month linear proxy score."""

import json
from pathlib import Path

import pandas as pd


EXPERIMENTS = Path(__file__).resolve().parents[1] / "experiments"
COLUMNS = ["model_id", "cv5_lin", "cv5_pow15", "cv5_comp", "cv5_wmape", "cv5_p_lin",
           "cv5_r_lin", "cv10_lin", "cv10_wmape", "aug_lin", "zero_days"]


def build_leaderboard(experiments_dir=EXPERIMENTS):
    """zero_days counts purchase and redemption misses >30% across all CV5 days."""
    rows = []
    for path in sorted(Path(experiments_dir).glob("*/summary.json")):
        summary = json.loads(path.read_text(encoding="utf-8"))
        five, ten = summary["cv5_mean"], summary.get("cv10_mean") or {}
        pooled = summary["cv5_pooled"]
        rows.append({
            "model_id": summary["model_id"], "cv5_lin": five["total_score_lin"],
            "cv5_pow15": five["total_score_pow15"], "cv5_comp": five["total_score_composite"],
            "cv5_wmape": five["w_mape"], "cv5_p_lin": five["p_score_lin"],
            "cv5_r_lin": five["r_score_lin"], "cv10_lin": ten.get("total_score_lin"),
            "cv10_wmape": ten.get("w_mape"), "aug_lin": summary["cv5_folds"]["m201408"]["total_score_lin"],
            "zero_days": pooled["zero_days_p"] + pooled["zero_days_r"],
        })
    return pd.DataFrame(rows, columns=COLUMNS).sort_values(
        ["cv5_lin", "model_id"], ascending=[False, True], ignore_index=True)


def main():
    board = build_leaderboard()
    EXPERIMENTS.mkdir(exist_ok=True)
    board.to_csv(EXPERIMENTS / "leaderboard.csv", index=False)
    print("| " + " | ".join(COLUMNS) + " |")
    print("| :--- | " + " | ".join(["---:"] * (len(COLUMNS) - 1)) + " |")
    for row in board.itertuples(index=False):
        values = ["" if pd.isna(v) else f"{v:.6f}" for v in row[1:-1]]
        print("| " + " | ".join([row.model_id, *values, str(row.zero_days)]) + " |")


if __name__ == "__main__":
    main()
