"""Benchmark membership reader used by the leakage guard."""

from pathlib import Path

import pandas as pd

from config import BENCHMARK_IDS


def load_benchmark_ids(path: Path | None = None) -> set[str]:
    """Require the construction benchmark IDs before preparing training splits."""
    path = Path(path or BENCHMARK_IDS)
    if not path.is_file():
        raise FileNotFoundError(f"Benchmark ID file required to prevent leakage: {path}")
    return set(pd.read_csv(path, usecols=["File"])["File"].astype(str))