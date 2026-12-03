"""Competition EDA entry point. All paths resolve relative to this repository."""

from __future__ import annotations

import hashlib
import importlib
import importlib.metadata as md
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
from PIL import Image

import balance_audit
import calendar_audit
import cohort_audit
import interest_audit
from audit_common import DATA, DAYS, OUT, ROOT, P, R, Report, save_json
from eda_plots import NAMES, draw

PACKAGES = {
    "numpy": "numpy",
    "pandas": "pandas",
    "scipy": "scipy",
    "scikit-learn": "sklearn",
    "statsmodels": "statsmodels.api",
    "lightgbm": "lightgbm",
    "xgboost": "xgboost",
    "catboost": "catboost",
    "optuna": "optuna",
    "matplotlib": "matplotlib",
    "seaborn": "seaborn",
    "pyarrow": "pyarrow",
}


def command(*args):
    return subprocess.check_output(
        args, encoding="utf-8", errors="replace", stderr=subprocess.STDOUT
    ).strip()


def torch_probe(exe):
    probe = """import json, importlib.util
result = {"installed": importlib.util.find_spec("torch") is not None}
if result["installed"]:
    import torch
    result.update(version=torch.__version__, cuda_build=torch.version.cuda,
                  cuda_available=torch.cuda.is_available(), tensor_sum=torch.tensor([1,2]).sum().item())
print(json.dumps(result))"""
    return {"python": str(exe), **json.loads(command(str(exe), "-X", "utf8", "-c", probe))}


def environment():
    for mod in PACKAGES.values():
        importlib.import_module(mod)
    uv = shutil.which("uv")
    env = dict(
        python=sys.version,
        executable=sys.executable,
        base_executable=sys._base_executable,
        platform=platform.platform(),
        architecture=platform.machine(),
        uv=command(uv, "--version"),
        venv=str(Path(sys.prefix)),
        required_imports={p: md.version(p) for p in PACKAGES},
        installed={p.metadata["Name"]: p.version for p in md.distributions()},
        dependency_check=command(uv, "pip", "check", "--python", sys.executable),
        torch_venv=torch_probe(sys.executable),
        reproduce=[
            "uv venv --python " + platform.python_version() + " .venv",
            r"uv pip sync --python .venv\Scripts\python.exe requirements.lock",
            r".venv\Scripts\python.exe src\eda.py",
        ],
    )
    system = shutil.which("python")
    if system and Path(system).resolve() == Path(sys.executable).resolve():
        system = sys._base_executable
    if system:
        env["torch_system"] = torch_probe(system)
    env["input_sha256"] = {}
    for path in sorted(DATA.glob("*.csv")):
        with path.open("rb") as stream:
            env["input_sha256"][path.name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return env


def add_calendar_and_whale_fields(d, cal):
    for key in ["purchase", "redeem"]:
        n = d[f"{key}_users"]
        for label, count in [("top5", n.clip(upper=5)), ("top1pct", (n + 99) // 100)]:
            col = f"whale_{key}_{label}"
            d[col + "_users"] = count
            d[col + "_pct"] = 100 * d[col] / d[P if key == "purchase" else R]
    return d.join(cal[["dow", "is_holiday", "is_makeup", "is_workday", "holiday_tag"]].loc[DAYS])


def highlights(stats):
    grid = pd.DataFrame(stats["interest"]["best_grid"])
    proxy = grid.query("period == 'Mar–Aug' and dow == 'All'").iloc[0]
    exact = next(
        item
        for item in stats["interest"]["user_rules"]
        if item["rule"] == "last_drop_integer_floor" and item["period"] == "Mar–Aug"
    )
    yield_date = "today's yield" if proxy.l == 0 else f"yield at t−{proxy.l}"
    a = next(
        z
        for z in stats["extremes"]["anomalies"]
        if z["target"] == "redeem" and z["date"] == "2014-08-27"
    )
    cv = pd.DataFrame(stats["extremes"]["variance"]).set_index("target")
    sched = pd.DataFrame(stats["cohorts"]["recurring"]["summary"]).set_index("target")
    dow = pd.DataFrame(stats["calendar"]["dow"])
    sun = (
        dow.query("period == 'Mar–Aug' and method == 'center29' and dow == 'Sun'")
        .set_index("metric")
        .factor
    )
    return [
        f"The joint flow break falls on **{stats['regimes']['fitted_transition']['knot']}**. In March–August, ordinary "
        f"Sunday purchase/redeem medians were **{sun[P]:.2f}× / {sun[R]:.2f}×** their local trends.",
        f"Per-user interest reconstruction matches **{exact['exact_days']}/{exact['days']}** mature daily totals. "
        f"The best single aggregate lag uses {proxy.balance} at t−{proxy.k} and {yield_date}, "
        f"with **{proxy.mape_pct:.4f}% MAPE**.",
        f"August 27 redemption reached **RMB {a['amount_fen'] / 100:,.2f}** (deviation rank {a['rank']}/{exact['days']}). "
        f"The largest five accounts supplied **{a['top5_pct']:.2f}%**. User-days above RMB 100,000 account for "
        f"{cv.loc['purchase', 'covariance_allocation_pct']:.2f}% of purchase variance and "
        f"{cv.loc['redeem', 'covariance_allocation_pct']:.2f}% of redeem variance under covariance allocation.",
        f"Adding the recurring-date signal changes August WAPE from {sched.loc[P, 'aug_baseline_WAPE_pct']:.2f}% "
        f"to {sched.loc[P, 'aug_with_schedule_WAPE_pct']:.2f}% for purchase and "
        f"{sched.loc[R, 'aug_baseline_WAPE_pct']:.2f}% to {sched.loc[R, 'aug_with_schedule_WAPE_pct']:.2f}% for redeem.",
    ]


def verify():
    frame = pd.read_csv(OUT / "daily_agg.csv", encoding="utf-8", parse_dates=["report_date"])
    assert pd.DatetimeIndex(frame.report_date).equals(DAYS)
    for key in [
        P,
        R,
        "total_tBalance",
        "active_users",
        "whale_purchase_top1pct",
        "whale_redeem_top1pct",
    ]:
        assert frame[key].notna().all()
    data = json.loads((OUT / "eda_stats.json").read_text(encoding="utf-8"))
    assert len(data["calendar"]["calendar"]) == 457
    assert len(data["interest"]["grid"]) == 2 * 32 * 8
    assert len(data["interest"]["sample"]) == 70
    assert len(data["cohorts"]["recurring"]["august_holdout"]) == 62
    for name in NAMES:
        with Image.open(OUT / "plots" / name) as img:
            assert img.width >= 2000 and min(img.info["dpi"]) >= 200
            img.verify()
    files = [
        OUT.parent / "env_info.json",
        OUT / "daily_agg.csv",
        OUT / "eda_stats.json",
        OUT / "eda_report.md",
        *[OUT / "plots" / n for n in NAMES],
    ]
    assert all(p.is_file() and p.stat().st_size for p in files)
    return files


def main():
    (OUT / "plots").mkdir(parents=True, exist_ok=True)
    env = environment()
    b, profile, rates, sample, sec = balance_audit.read_inputs()
    env["balance_csv_read"] = {
        "engine": "pandas/pyarrow",
        "seconds": sec,
        "rows": len(b),
        "bytes": (DATA / "user_balance_table.csv").stat().st_size,
    }
    save_json(OUT.parent / "env_info.json", env)
    print(f"Read {len(b):,} balance rows in {sec:.3f}s.", flush=True)
    report = Report()
    stats = {}
    stats["integrity"] = balance_audit.integrity(b, profile, rates, sample, sec, report)
    d, first = balance_audit.daily_ledger(b, rates)
    stats["regimes"] = balance_audit.monthly(d, report)
    stats["interest"] = interest_audit.investigate(b, d, report)
    stats["extremes"] = balance_audit.extremes(d, report)
    calendar_start = len(report.parts)
    stats["calendar"], cal, trends = calendar_audit.analyze(d, report)
    print("\n\n".join(report.parts[calendar_start:]), flush=True)
    stats["cohorts"] = cohort_audit.analyze(b, d, profile, first, cal, report)
    d = add_calendar_and_whale_fields(d, cal)
    d["sum_user_id"] = b.groupby("report_date").user_id.sum()
    notes = highlights(stats)
    stats["highlights"] = notes
    stats["definitions"] = dict(
        currency="integer fen except labeled RMB; 100 fen = 1 RMB",
        active_users="distinct users with a ledger row",
        new_users="first observed ledger date",
        purchase_users="positive total purchase, including interest-only",
        redeem_users="positive total redeem",
        whale="top amounts in fen; ceil(1% of positive target users), separate user counts and percentages",
        tier="closing balance in RMB; upper endpoint inclusive",
        macro_join="raw same-date quotes; blanks are preserved",
        sum_user_id="literal ID checksum, not a flow",
        exception_delta="observed closing balance minus (opening + purchase - redeem)",
    )
    draw(d, stats, cal, trends)
    report.parts[:0] = [
        "# Tianchi 231573 · Purchase and redemption",
        "## Findings",
        *["- " + s for s in notes],
        "All amounts in the daily CSV are fen unless a field names a percentage, count or rate. "
        "Active users have a ledger row. New users are first observed on that date. "
        "Whale fields are sums among positive target users (top 5 or ceiling of 1%); companion fields "
        "give counts and percentages. SHIBOR quotes are left missing on unquoted days. "
        "The daily file includes raw-column sums and the closing/opening balance aliases.",
        "[Daily ledger](daily_agg.csv) · [Machine-readable tables](eda_stats.json) · "
        "[Environment](../env_info.json) · [Diagnostic figures](plots/)",
    ]
    report.save(OUT / "eda_report.md")
    save_json(OUT / "eda_stats.json", stats)
    d.to_csv(OUT / "daily_agg.csv", encoding="utf-8", index_label="report_date", date_format="%Y-%m-%d")
    files = verify()
    for line in notes:
        print(line.replace("**", ""))
    print(f"Verified {len(files)} artifacts:")
    for path in files:
        print(f"  {path.relative_to(ROOT)}  ({path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
