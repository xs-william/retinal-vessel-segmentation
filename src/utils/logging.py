"""Lightweight CSV logging for epoch-level training records."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

import pandas as pd

from .io import ensure_dir


class CSVLogger:
    """Append in-memory rows and persist the full log after each update."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        ensure_dir(self.path.parent)
        self.rows: list[dict] = []

    def log(self, row: Mapping) -> None:
        """Append one row and rewrite the CSV log on disk."""
        self.rows.append(dict(row))
        pd.DataFrame(self.rows).to_csv(self.path, index=False)
