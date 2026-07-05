"""Load dynasty metadata from CSV and provide query utilities.

Provides functions to load the dynasty metadata CSV (data/dynasty_metadata.csv)
which contains dynasty-era mappings for the Formalized Chinese History project.
"""

from __future__ import annotations

from pathlib import Path
from typing import List

import pandas as pd


def _get_csv_path() -> Path:
    """Resolve the path to dynasty_metadata.csv relative to this module."""
    # Walk up from fch/data/ to project root, then into data/
    module_dir = Path(__file__).resolve().parent  # fch/data/
    project_root = module_dir.parent.parent  # project root (Formalized-Chinese-History/)
    csv_path = project_root / "data" / "dynasty_metadata.csv"
    if not csv_path.exists():
        raise FileNotFoundError(
            f"dynasty_metadata.csv not found at {csv_path}. "
            "Ensure the CSV is placed at <project_root>/data/dynasty_metadata.csv."
        )
    return csv_path


def load_dynasty_metadata() -> pd.DataFrame:
    """Load the dynasty metadata CSV into a pandas DataFrame.

    Returns:
        DataFrame with columns: dynasty, canonical_name, era_name,
        era_name_chinese, start_year, end_year, emperor, notes.

    Example:
        >>> df = load_dynasty_metadata()
        >>> df[df['dynasty'] == 'Tang'].head()
    """
    csv_path = _get_csv_path()
    df = pd.read_csv(csv_path)
    # Ensure integer types for year columns (NaN-safe: keep as int if no nulls)
    df["start_year"] = pd.to_numeric(df["start_year"], errors="coerce")
    df["end_year"] = pd.to_numeric(df["end_year"], errors="coerce")
    return df


def list_dynasties() -> List[str]:
    """Return a sorted list of unique dynasty names.

    Returns:
        List of unique dynasty names in English, sorted alphabetically.

    Example:
        >>> dynasties = list_dynasties()
        >>> 'Tang' in dynasties
        True
    """
    df = load_dynasty_metadata()
    return sorted(df["dynasty"].unique().tolist())


def get_eras_for_dynasty(dynasty: str) -> pd.DataFrame:
    """Return all era entries for a given dynasty.

    Args:
        dynasty: Dynasty name in English (e.g. 'Tang', 'Ming', 'Qing').

    Returns:
        DataFrame subset containing only rows for the specified dynasty.

    Raises:
        ValueError: If the dynasty name is not found.

    Example:
        >>> df = get_eras_for_dynasty('Tang')
        >>> len(df) > 0
        True
    """
    df = load_dynasty_metadata()
    subset = df[df["dynasty"] == dynasty]
    if subset.empty:
        available = list_dynasties()
        raise ValueError(
            f"Dynasty '{dynasty}' not found in metadata. "
            f"Available dynasties: {available}"
        )
    return subset


def get_dynasty_span(dynasty: str) -> tuple[int, int]:
    """Return the (min start_year, max end_year) span for a dynasty.

    Args:
        dynasty: Dynasty name in English.

    Returns:
        Tuple of (earliest_start, latest_end) years.

    Example:
        >>> start, end = get_dynasty_span('Qing')
        >>> start, end
        (1644, 1912)
    """
    df = get_eras_for_dynasty(dynasty)
    return (int(df["start_year"].min()), int(df["end_year"].max()))
