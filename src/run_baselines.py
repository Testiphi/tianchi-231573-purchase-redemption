"""Run all three Tier-0 baselines and check the CV5-linear winner's submission."""

from pathlib import Path
import sys

import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.cv import evaluate_and_save_model, write_and_validate_submission
from src.data import ROOT, load_daily_panel
from src.models.baselines import BASELINES


def main():
    panel = load_daily_panel()
    summaries = []
    for model_id, predict in BASELINES.items():
        summary = evaluate_and_save_model(model_id, "tier0", predict, panel=panel)
        summaries.append(summary)
        print(f"{model_id:<28} CV5 lin {summary['cv5_mean']['total_score_lin']:.6f}"
              f"  CV10 lin {summary['cv10_mean']['total_score_lin']:.6f}", flush=True)
    best = max(summaries, key=lambda item: item["cv5_mean"]["total_score_lin"])
    test = pd.read_csv(ROOT / "experiments" / best["model_id"] / "test_201409.csv")
    path = write_and_validate_submission(test, "outputs/baseline_check_submission.csv")
    print(f"Validated {best['model_id']} submission at {path}")


if __name__ == "__main__":
    main()
