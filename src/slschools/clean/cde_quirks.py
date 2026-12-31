"""
Reusable fixes for the quirks of CDE downloadable files.

1. Delimiters drift between releases (tab vs comma).
2. "*" marks suppressed values; flag them BEFORE converting to numbers.
3. CDS codes must be read as strings and zero-padded.
4. Aggregate rows (state/county/district) are mixed in with school rows.
"""

import csv
import re
from pathlib import Path

import pandas as pd

SUPPRESSION_MARKERS = {"*", "**"}


def sniff_delimiter(path: Path, candidates: str = "\t,|;") -> str:
    """Guess the delimiter from the header line."""
    with open(path, encoding="utf-8-sig", errors="replace") as f:
        header = f.readline()
    try:
        return csv.Sniffer().sniff(header, delimiters=candidates).delimiter
    except csv.Error:
        return max(candidates, key=header.count)


def read_cde(path: Path) -> pd.DataFrame:
    """Read a CDE file with every column as a string and normalized column names."""
    path = Path(path)
    sep = sniff_delimiter(path)
    df = pd.read_csv(path, sep=sep, dtype=str, encoding="utf-8-sig",
                     encoding_errors="replace", keep_default_na=False)
    df.columns = [normalize_name(c) for c in df.columns]
    return df


def normalize_name(col: str) -> str:
    """'Chronic Absenteeism Rate' / 'ChronicAbsenteeismRate' -> 'chronicabsenteeismrate'."""
    return re.sub(r"[^a-z0-9]", "", col.lower())


def flag_suppressed(df: pd.DataFrame, cols: list[str], flag_name: str) -> pd.DataFrame:
    """Add a boolean flag that is True if any of `cols` holds a suppression marker.

    Run this on the raw (string) columns before to_numeric, which would silently
    turn "*" into NaN and erase the reason the value is missing.
    """
    df = df.copy()
    stripped = df[cols].apply(lambda s: s.str.strip())
    df[flag_name] = stripped.isin(SUPPRESSION_MARKERS).any(axis=1)
    return df


def to_number(s: pd.Series) -> pd.Series:
    """String column -> float; blanks and suppression markers become NaN."""
    return pd.to_numeric(s.str.strip().str.replace(",", "", regex=False), errors="coerce")


def build_cds(county: pd.Series, district: pd.Series, school: pd.Series) -> pd.Series:
    """County(2) + district(5) + school(7) = 14-character CDS code."""
    return (county.str.strip().str.zfill(2)
            + district.str.strip().str.zfill(5)
            + school.str.strip().str.zfill(7))
