#!/usr/bin/env python
"""Aggregate experiment metrics into CSV and Markdown report tables."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


MAIN_COLUMNS = ["experiment", "dataset", "method", "input_mode", "loss", "dice", "iou", "sensitivity", "specificity", "accuracy", "auc", "aupr", "threshold"]
ABLATION_COLUMNS = ["experiment", "ablation_type", "dataset", "method", "ablation_setting", "dice", "iou", "sensitivity", "specificity", "auc", "aupr"]
GEN_COLUMNS = ["experiment", "train_dataset", "test_dataset", "method", "dice", "iou", "sensitivity", "specificity", "auc", "aupr", "threshold_strategy"]


def parse_args() -> argparse.Namespace:
    """Parse table-generation arguments."""
    parser = argparse.ArgumentParser(description="Build report tables from saved metrics.csv files.")
    parser.add_argument("--outputs_dir", default="outputs", help="Outputs directory.")
    parser.add_argument("--save_dir", default="outputs/tables", help="Table output directory.")
    return parser.parse_args()


def markdown_table(df: pd.DataFrame) -> str:
    """Render a DataFrame as a compact Markdown table."""
    if df.empty:
        return "_No completed formal experiments found._\n"
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, row in df.iterrows():
        values = []
        for col in cols:
            value = row[col]
            if isinstance(value, float):
                values.append(f"{value:.4f}")
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines) + "\n"


def load_metric_rows(outputs_dir: Path) -> pd.DataFrame:
    """Load formal metrics rows while excluding quick-test and synthetic outputs."""
    rows = []
    for path in sorted((outputs_dir / "predictions").glob("*/*/metrics.csv")):
        try:
            df = pd.read_csv(path)
        except pd.errors.EmptyDataError:
            continue
        if df.empty:
            continue
        row = df.iloc[0].to_dict()
        row["metrics_path"] = path.as_posix()
        if bool(row.get("synthetic", False)) or "synthetic" in str(row.get("experiment", "")).lower():
            continue
        if str(row.get("table_category", "")).lower() == "quick_test" or "quick" in str(row.get("experiment", "")).lower():
            continue
        rows.append(row)
    return pd.DataFrame(rows)


def select_columns(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Ensure a DataFrame contains the requested columns in the requested order."""
    for col in columns:
        if col not in df.columns:
            df[col] = ""
    return df[columns]


def save_table(df: pd.DataFrame, csv_path: Path, columns: list[str]) -> None:
    """Save one table as both CSV and Markdown."""
    out = select_columns(df.copy(), columns) if not df.empty else pd.DataFrame(columns=columns)
    out.to_csv(csv_path, index=False)
    csv_path.with_suffix(".md").write_text(markdown_table(out), encoding="utf-8")


def main() -> None:
    """Build main, ablation, and generalization tables from saved metrics."""
    args = parse_args()
    outputs_dir = Path(args.outputs_dir)
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    df = load_metric_rows(outputs_dir)
    if df.empty:
        print("No formal metrics.csv files found. Empty templates will be generated; run experiments first.")
        save_table(df, save_dir / "main_results.csv", MAIN_COLUMNS)
        save_table(df, save_dir / "ablation_results.csv", ABLATION_COLUMNS)
        save_table(df, save_dir / "generalization_results.csv", GEN_COLUMNS)
        save_table(df, save_dir / "cross_dataset_results.csv", GEN_COLUMNS)
        return

    category = df.get("table_category", pd.Series(["main"] * len(df))).fillna("main").astype(str).str.lower()
    train_dataset = df.get("train_dataset", df.get("dataset", "")).astype(str)
    test_dataset = df.get("test_dataset", df.get("dataset", "")).astype(str)
    no_training = train_dataset.str.lower().isin({"", "none", "nan"})
    generalization_mask = (category == "generalization") | ((train_dataset != test_dataset) & ~no_training)
    ablation_mask = category == "ablation"
    main_mask = ~(generalization_mask | ablation_mask)

    save_table(df[main_mask], save_dir / "main_results.csv", MAIN_COLUMNS)
    save_table(df[ablation_mask], save_dir / "ablation_results.csv", ABLATION_COLUMNS)
    save_table(df[generalization_mask], save_dir / "generalization_results.csv", GEN_COLUMNS)
    save_table(df[generalization_mask], save_dir / "cross_dataset_results.csv", GEN_COLUMNS)
    print(f"Saved tables under {save_dir}")


if __name__ == "__main__":
    main()
