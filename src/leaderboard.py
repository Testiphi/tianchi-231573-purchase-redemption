"""Rank experiment summaries by official K=5.9189 CV5 score + min-fold stability.

Note: ``total_score_composite`` is permanently retired and excluded from all
ranking and selection logic.
"""

import json
from pathlib import Path

import pandas as pd

from .metrics import evaluate_cv5_official


EXPERIMENTS = Path(__file__).resolve().parents[1] / "experiments"
COLUMNS = [
    "model_id", "cv5_official", "cv5_min_official", "min_to_mean_ratio",
    "min_fold_pass", "cv5_wmape", "cv5_sigma", "cv5_lin", "m06_official", "zero_days",
]


def build_leaderboard(experiments_dir=EXPERIMENTS):
    """Evaluate all experiments under the official K=5.9189 curve from oof_cv5.csv."""
    rows = []
    for path in sorted(Path(experiments_dir).glob("*/oof_cv5.csv")):
        model_id = path.parent.name
        try:
            oof = pd.read_csv(path, parse_dates=["report_date"])
            if len(oof) < 150 or "m201406" not in set(oof["fold"]):
                continue
            res = evaluate_cv5_official(oof)
        except Exception:
            continue
        rows.append({
            "model_id": model_id,
            "cv5_official": res["cv5_mean_official"],
            "cv5_min_official": res["cv5_min_official"],
            "min_to_mean_ratio": res["min_to_mean_ratio"],
            "min_fold_pass": int(res["min_fold_gate_pass"]),
            "cv5_wmape": res["cv5_wmape"],
            "cv5_sigma": res["cv5_sigma_weighted"],
            "cv5_lin": res["cv5_mean_lin"],
            "m06_official": res["folds"]["m201406"]["total_score_official"],
            "zero_days": res["zero_days_total"],
        })
    return pd.DataFrame(rows, columns=COLUMNS).sort_values(
        ["cv5_official", "cv5_min_official", "model_id"],
        ascending=[False, False, True],
        ignore_index=True,
    )


def main():
    board = build_leaderboard()
    EXPERIMENTS.mkdir(exist_ok=True)
    board.to_csv(EXPERIMENTS / "leaderboard_official.csv", index=False)
    print(board.head(25).to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
