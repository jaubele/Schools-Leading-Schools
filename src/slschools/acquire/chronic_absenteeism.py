"""
Chronic absenteeism outcome: one row per Orange County school (all students).

Raw file: CDE chronic absenteeism download, one row per entity x reporting category.
Column names below are from the published layout and are matched after
normalization (lowercase, punctuation removed); the loader raises a clear error
listing the actual columns if any are missing, so a layout change is caught fast.

Output columns
    cds, academic_year, school, district, charter,
    eligible_enrollment, absent_count, chronic_absent_rate (percent),
    absent_suppressed (bool)
"""

from pathlib import Path

import pandas as pd

from slschools import config
from slschools.clean import cde_quirks as q

# normalized raw name -> clean name
COLUMN_MAP = {
    "academicyear": "academic_year",
    "aggregatelevel": "level",
    "countycode": "county_code",
    "districtcode": "district_code",
    "schoolcode": "school_code",
    "districtname": "district",
    "schoolname": "school",
    "charterschool": "charter",
    "reportingcategory": "reporting_category",
    "chronicabsenteeismeligiblecumulativeenrollment": "eligible_enrollment",
    "chronicabsenteeismcount": "absent_count",
    "chronicabsenteeismrate": "chronic_absent_rate",
}
NUMERIC = ["eligible_enrollment", "absent_count", "chronic_absent_rate"]
ALL_STUDENTS = "TA"


def load_raw(path: Path) -> pd.DataFrame:
    df = q.read_cde(path)
    missing = [c for c in COLUMN_MAP if c not in df.columns]
    if missing:
        raise ValueError(
            f"Expected columns not found: {missing}\nActual columns: {list(df.columns)}\n"
            "The CDE layout may have changed; update COLUMN_MAP."
        )
    return df.rename(columns=COLUMN_MAP)[list(COLUMN_MAP.values())]


def clean(df: pd.DataFrame, county_code: str = config.COUNTY_CODE) -> pd.DataFrame:
    """Raw string frame -> one tidy row per Orange County school, all students."""
    out = df.copy()
    out["county_code"] = out["county_code"].str.strip().str.zfill(2)

    # Keep school-level, all-students rows in the target county.
    keep = (
        (out["level"].str.strip() == "S")
        & (out["reporting_category"].str.strip() == ALL_STUDENTS)
        & (out["county_code"] == county_code)
    )
    out = out.loc[keep].copy()

    out["cds"] = q.build_cds(out["county_code"], out["district_code"], out["school_code"])

    # Flag suppression on the raw strings first, then convert.
    out = q.flag_suppressed(out, NUMERIC, "absent_suppressed")
    for c in NUMERIC:
        out[c] = q.to_number(out[c])

    out["charter"] = out["charter"].str.strip().str.upper().map(
        {"Y": True, "YES": True, "N": False, "NO": False})
    for c in ("school", "district", "academic_year"):
        out[c] = out[c].str.strip()

    cols = ["cds", "academic_year", "school", "district", "charter",
            "eligible_enrollment", "absent_count", "chronic_absent_rate", "absent_suppressed"]
    return out[cols].reset_index(drop=True)


def validate(df: pd.DataFrame) -> None:
    assert len(df) > 0, "no rows left after filtering; check county code / category / level"
    assert df["cds"].str.len().eq(14).all(), "CDS codes must be 14 characters"
    assert df["cds"].is_unique, "duplicate CDS codes: more than one row per school"
    rate = df["chronic_absent_rate"].dropna()
    assert rate.between(0, 100).all(), "rates outside 0-100: percent scale assumption broken"
    # Internal consistency: rate ~ count / enrollment for unsuppressed rows.
    ok = df.dropna(subset=["absent_count", "eligible_enrollment", "chronic_absent_rate"])
    ok = ok[ok["eligible_enrollment"] > 0]
    diff = (ok["absent_count"] / ok["eligible_enrollment"] * 100 - ok["chronic_absent_rate"]).abs()
    assert (diff < 0.2).mean() > 0.95, "rate does not match count/enrollment; check units"


def build(path: Path) -> pd.DataFrame:
    df = clean(load_raw(path))
    validate(df)
    return df
