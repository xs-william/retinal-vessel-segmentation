#!/usr/bin/env python
"""Download the DRIVE and CHASE_DB1 Kaggle datasets into a project-local cache."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import kagglehub


DATASETS = {
    "drive": "andrewmvd/drive-digital-retinal-images-for-vessel-extraction",
    "chase": "rashasarhanalharthi/chase-db1",
}


def parse_args() -> argparse.Namespace:
    """Parse command-line options for KaggleHub download location."""
    parser = argparse.ArgumentParser(description="Download the Kaggle datasets specified for this project.")
    parser.add_argument("--cache_dir", default="data/raw/kagglehub", help="Project-local KaggleHub cache directory.")
    return parser.parse_args()


def main() -> None:
    """Download each configured dataset handle and print its local path."""
    args = parse_args()
    cache_dir = Path(args.cache_dir).resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ["KAGGLEHUB_CACHE"] = str(cache_dir)
    for name, handle in DATASETS.items():
        path = kagglehub.dataset_download(handle)
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
