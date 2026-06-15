#!/usr/bin/env python
"""Generate report-ready tables and figures from completed experiment outputs."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    """Parse output and report directory arguments."""
    parser = argparse.ArgumentParser(description="Generate all report tables and figures.")
    parser.add_argument("--outputs_dir", default="outputs")
    parser.add_argument("--tables_dir", default="outputs/tables")
    parser.add_argument("--figures_dir", default="outputs/figures")
    parser.add_argument("--report_dir", default="report", help="Also copy generated tables and selected figures here.")
    return parser.parse_args()


def main() -> None:
    """Run table/figure builders and copy formal artifacts into the report folder."""
    args = parse_args()
    root = Path(__file__).resolve().parents[1]
    subprocess.run([sys.executable, str(root / "scripts" / "make_tables.py"), "--outputs_dir", args.outputs_dir, "--save_dir", args.tables_dir], check=True)
    subprocess.run([sys.executable, str(root / "scripts" / "make_figures.py"), "--outputs_dir", args.outputs_dir, "--save_dir", args.figures_dir], check=True)
    report_dir = Path(args.report_dir)
    report_tables = report_dir / "tables"
    report_figures = report_dir / "figures"
    report_tables.mkdir(parents=True, exist_ok=True)
    report_figures.mkdir(parents=True, exist_ok=True)
    for table in Path(args.tables_dir).glob("*.csv"):
        if "synthetic" in table.name.lower() or "quick" in table.name.lower():
            continue
        shutil.copy2(table, report_tables / table.name)
    for fig_name in [
        "training_curves.png",
        "roc_curve.png",
        "pr_curve.png",
        "qualitative_chase_db1.png",
        "ablation_bar_dice.png",
    ]:
        src = Path(args.figures_dir) / fig_name
        if src.exists():
            shutil.copy2(src, report_figures / fig_name)


if __name__ == "__main__":
    main()
