"""
acquire/school_directory.py

PURPOSE
    Build the "spine": one row per active Orange County school entry, keyed by the
    14-character CDS code. Every other source gets joined onto this table.

SOURCE
    CDE Public Schools and Districts file (tab-delimited, ~46 columns), the "dl1"
    download linked from https://www.cde.ca.gov/ds/si/ds/pubschls.asp.

OUTPUT COLUMNS
    cds, school, district, district_type, status, charter, school_type,
    ed_ops, virtual, grade_level, grade_span, city, zip, latitude, longitude,
    is_virtual (bool), is_comparable (bool)

WHAT "COMPARABLE" MEANS
    A traditional or charter K-12-style school that serves students directly.
    Excluded: district-office records (school name "No Data"), preschool and adult
    programs, special education, continuation, community day, court and other
    alternative settings, and virtual / independent-study schools (their attendance
    is measured and experienced differently). Their outcomes are not comparable to a regular school's,
    and including them distorts rankings.
"""

from pathlib import Path

import pandas as pd

from slschools import config
from slschools.clean import cde_quirks as q

# normalized raw column name -> clean name (see q.normalize_name)
KEEP = {
    "cdscode": "cds",
    "school": "school",
    "district": "district",
    "doctype": "district_type",
    "statustype": "status",
    "charter": "charter",
    "soctype": "school_type",
    "edopsname": "ed_ops",
    "virtual": "virtual",
    "eilname": "grade_level",
    "gsserved": "grade_span",
    "city": "city",
    "zip": "zip",
    "latitude": "latitude",
    "longitude": "longitude",
}

COMPARABLE_GRADE_LEVELS = {
    "Elementary",
    "Intermediate/Middle/Junior High",
    "High School",
    "Elementary-High Combination",
}
COMPARABLE_ED_OPS = {"Traditional"}
# CDE 'Virtual' codes: F = exclusively virtual, V = primarily virtual, C = primarily
# classroom (some virtual options: stays comparable), N = not virtual.
VIRTUAL_CODES = {"F", "V"}
# Independent-study / online programmes the code above misses (e.g. coded 'C').
VIRTUAL_NAME = r"(?i)\b(?:online|virtual|independent study|opportunities for learning)\b"
# Programs the directory codes as regular schools but that are not comparable.
NOT_COMPARABLE_NAME = r"(?i)\bpre-?k\b|preschool|adult education|\bSDC\b"


def read_raw(path: Path) -> pd.DataFrame:
    """All columns as strings, normalized names, CDE 'No Data' treated as missing."""
    df = q.read_cde(path)
    missing = [c for c in KEEP if c not in df.columns]
    if missing:
        raise ValueError(f"Expected columns not found: {missing}\nActual: {list(df.columns)}")
    return df


def filter_orange_active(df: pd.DataFrame) -> pd.DataFrame:
    """Active entries in Orange County that are real schools (not district records)."""
    keep = (
        (df["county"].str.strip() == config.COUNTY_NAME)
        & (df["statustype"].str.strip() == "Active")
        & (df["cdscode"].str.strip().str[:2] == config.COUNTY_CODE)
        & (df["school"].str.strip() != "No Data")   # district-office / district-level rows
    )
    return df.loc[keep].copy()


def clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df[list(KEEP)].rename(columns=KEEP).copy()
    for c in out.columns:
        out[c] = out[c].str.strip().replace({"No Data": pd.NA, "": pd.NA})
    out["charter"] = out["charter"].map({"Y": True, "N": False})
    out["latitude"] = pd.to_numeric(out["latitude"], errors="coerce")
    out["longitude"] = pd.to_numeric(out["longitude"], errors="coerce")
    out["is_virtual"] = (out["virtual"].isin(VIRTUAL_CODES)
                         | out["school"].str.contains(VIRTUAL_NAME, na=False))
    out["is_comparable"] = (
        out["ed_ops"].isin(COMPARABLE_ED_OPS)
        & ~out["is_virtual"]
        & out["grade_level"].isin(COMPARABLE_GRADE_LEVELS)
        & ~out["school"].str.contains(NOT_COMPARABLE_NAME, na=False)
    )
    return out


def validate_spine(df: pd.DataFrame) -> None:
    assert df["cds"].notna().all(), "missing CDS codes"
    assert df["cds"].is_unique, "duplicate CDS codes"
    assert df["cds"].str.len().eq(14).all(), "CDS codes must be 14 characters"
    assert 300 < len(df) < 1500, f"implausible Orange County school count: {len(df)}"


def read_spine(path: Path | None = None) -> pd.DataFrame:
    path = path or config.path_for("school_directory")
    df = clean_columns(filter_orange_active(read_raw(path)))
    validate_spine(df)
    return df.reset_index(drop=True)
