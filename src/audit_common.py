"""Shared conventions and small Markdown/JSON renderers for the six audits."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "Purchase Redemption Data"
OUT = ROOT / "outputs" / "eda"
DAYS = pd.date_range("2013-07-01", "2014-08-31", name="report_date")
MATURE = pd.Timestamp("2014-03-01")
P, R = "total_purchase_amt", "total_redeem_amt"
DIRECT, BANK, WALLET = "direct_purchase_amt", "purchase_bank_amt", "purchase_bal_amt"
SHARE, CONSUME, TOBAL, TOCARD = "share_amt", "consume_amt", "tftobal_amt", "tftocard_amt"
FLOWS = [P, R, DIRECT, WALLET, BANK, SHARE, CONSUME, TOBAL, TOCARD]
SHORT = dict(
    zip(
        FLOWS,
        [
            "Purchase",
            "Redeem",
            "Direct",
            "Wallet",
            "Bank",
            "Interest",
            "Consume",
            "To wallet",
            "To card",
        ],
    )
)
DOW = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
REGIMES = {
    "Ramp": (DAYS[0], "2014-02-28"),
    "Mar–Aug": (MATURE, DAYS[-1]),
    "Apr–Aug": ("2014-04-01", DAYS[-1]),
    "Jun–Aug": ("2014-06-01", DAYS[-1]),
}
TIERS = ["zero", "0_1k", "1k_10k", "10k_50k", "50k_200k", "over_200k"]
TURN = {f"{c.removesuffix('_amt')}_turnover": c for c in [P, DIRECT, R, CONSUME, TOCARD]}


def rows(frame):
    """Use explicit ISO dates, strict JSON nulls and numerical (unrounded) columns."""
    frame = frame.copy()
    for c in frame.select_dtypes(include=["datetime", "datetimetz"]):
        frame[c] = frame[c].dt.strftime("%Y-%m-%d")
    return json.loads(frame.to_json(orient="records", double_precision=15))


def save_json(path, data):
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False, default=lambda v: v.item())
        + "\n",
        encoding="utf-8",
    )


class Report:
    def __init__(self):
        self.parts = []

    def write(self, *parts):
        self.parts.extend(parts)

    def table(self, frame, digits=3, details=None):
        def fmt(value):
            if pd.isna(value):
                return "—"
            if isinstance(value, (float, np.floating)):
                return f"{value:,.{digits}f}"
            if isinstance(value, pd.Timestamp):
                return value.strftime("%Y-%m-%d")
            return str(value).replace("|", "&#124;")

        body = [
            "| " + " | ".join(map(str, frame.columns)) + " |",
            "|" + "|".join(["---"] * len(frame.columns)) + "|",
        ]
        body.extend(
            "| " + " | ".join(map(fmt, row)) + " |" for row in frame.itertuples(index=False, name=None)
        )
        table = "\n".join(body)
        if details:
            table = f"<details><summary>{details}</summary>\n\n{table}\n\n</details>"
        self.parts.append(table)

    def save(self, path):
        path.write_text("\n\n".join(self.parts) + "\n", encoding="utf-8")


def same_dow_reference(s):
    return pd.concat([s.shift(k) for k in (7, 14, 21, 28)], axis=1).median(axis=1, skipna=False)
