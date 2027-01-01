"""
Suspension outcome: one row per Orange County school (all students).

Raw file: CDE suspension download, one row per entity x reporting category. The rate is
unduplicated students suspended at least once / cumulative enrollment, in percent.

Output columns
    cds, academic_year, school, district, charter,
    cumulative_enrollment, suspended_count, suspension_rate (percent), suspension_suppressed
"""

from pathlib import Path

import pandas as pd

from slschools import config
from slschools.clean import cde_quirks as q

COLUMN_MAP = {
    "academicyear": "academic_year",
    "aggregatelevel": "level",
    "countycode": "county_code",
    "districtcode": "district_code",
    "schoolcode": "school_code",
    "districtname": "district",
    "schoolname": "school",
    "charteryn": "charter",
    "reportingcategory": "reporting_category",
    "cumulativeenrollment": "cumulative_enrollment",
    "unduplicatedcountofstudentssuspendedtotal": "suspended_count",
    "suspensionratetotal": "suspension_rate",
}
NUMERIC = ["cumulative_enrollment", "suspended_count", "suspension_rate"]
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
    out = df.copy()
    out["county_code"] = out["county_code"].str.strip().str.zfill(2)
    keep = (
        (out["level"].str.strip() == "S")
        & (out["reporting_category"].str.strip() == ALL_STUDENTS)
        & (out["county_code"] == county_code)
    )
    out = out.loc[keep].copy()
    out["cds"] = q.build_cds(out["county_code"], out["district_code"], out["school_code"])
    out = q.flag_suppressed(out, NUMERIC, "suspension_suppressed")
    for c in NUMERIC:
        out[c] = q.to_number(out[c])
    out["charter"] = out["charter"].str.strip().str.upper().map(
        {"Y": True, "YES": True, "N": False, "NO": False})
    for c in ("school", "district", "academic_year"):
        out[c] = out[c].str.strip()
    cols = ["cds", "academic_year", "school", "district", "charter", "cumulative_enrollment",
            "suspended_count", "suspension_rate", "suspension_suppressed"]
    return out[cols].reset_index(drop=True)


def validate(df: pd.DataFrame) -> None:
    assert len(df) > 0, "no rows left after filtering; check county code / category / level"
    assert df["cds"].str.len().eq(14).all(), "CDS codes must be 14 characters"
    assert df["cds"].is_unique, "duplicate CDS codes: more than one row per school"
    assert df["suspension_rate"].dropna().between(0, 100).all(), "rates outside 0-100"
    ok = df.dropna(subset=["suspended_count", "cumulative_enrollment", "suspension_rate"])
    ok = ok[ok["cumulative_enrollment"] > 0]
    diff = (ok["suspended_count"] / ok["cumulative_enrollment"] * 100 - ok["suspension_rate"]).abs()
    assert (diff < 0.2).mean() > 0.95, "rate does not match count/enrollment; check units"


def build(path: Path) -> pd.DataFrame:
    df = clean(load_raw(path))
    validate(df)
    return df
