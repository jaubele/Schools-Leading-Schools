"""
CAASPP Smarter Balanced English language arts (ELA) outcome: one row per Orange County school.

Raw file: the county research file (zip of a caret-delimited text file), one row per entity x
test x student group x grade. We keep school rows (Type ID 7), ELA (Test ID 1), all students
(Student Group ID 1), all tested grades combined (Grade 13).

The rate is the percent of tested students who met or exceeded the standard. HIGHER is better,
the opposite of chronic absence and suspension.

Output columns
    cds, school, district, tested, met_count, ela_met_rate (percent), ela_suppressed
"""

import io
import zipfile
from pathlib import Path

import pandas as pd

from slschools import config
from slschools.clean import cde_quirks as q

SCHOOL_TYPE, ELA, ALL_STUDENTS, ALL_GRADES = "7", "1", "1", "13"
COLUMN_MAP = {
    "County Code": "county_code", "District Code": "district_code", "District Name": "district",
    "School Code": "school_code", "School Name": "school", "Type ID": "type_id",
    "Test ID": "test_id", "Student Group ID": "group_id", "Grade": "grade",
    "Total Students Tested with Scores": "tested",
    "Count Proficient and Above": "met_count",
    "Percentage Proficient and Above": "ela_met_rate",
}
NUMERIC = ["tested", "met_count", "ela_met_rate"]


def load_raw(path: Path) -> pd.DataFrame:
    with zipfile.ZipFile(path) as z:
        name = next(n for n in z.namelist() if n.lower().endswith((".txt", ".csv")))
        raw = z.read(name)
    df = pd.read_csv(io.BytesIO(raw), sep="^", dtype=str, encoding="latin-1", keep_default_na=False)
    df.columns = [c.strip() for c in df.columns]
    missing = [c for c in COLUMN_MAP if c not in df.columns]
    if missing:
        raise ValueError(f"Expected columns not found: {missing}\nActual: {list(df.columns)}\n"
                         "The CAASPP layout may have changed; update COLUMN_MAP.")
    return df.rename(columns=COLUMN_MAP)[list(COLUMN_MAP.values())]


def clean(df: pd.DataFrame, county_code: str = config.COUNTY_CODE) -> pd.DataFrame:
    out = df.copy()
    for c in out.columns:
        out[c] = out[c].str.strip()
    keep = ((out["type_id"] == SCHOOL_TYPE) & (out["test_id"] == ELA)
            & (out["group_id"] == ALL_STUDENTS) & (out["grade"] == ALL_GRADES)
            & (out["county_code"].str.zfill(2) == county_code))
    out = out.loc[keep].copy()
    out["county_code"] = out["county_code"].str.zfill(2)
    out["cds"] = q.build_cds(out["county_code"], out["district_code"], out["school_code"])
    out = q.flag_suppressed(out, NUMERIC, "ela_suppressed")
    for c in NUMERIC:
        out[c] = q.to_number(out[c])
    return out[["cds", "school", "district", "tested", "met_count", "ela_met_rate",
                "ela_suppressed"]].reset_index(drop=True)


def validate(df: pd.DataFrame) -> None:
    assert len(df) > 0, "no rows left after filtering; check the type/test/group/grade codes"
    assert df["cds"].str.len().eq(14).all(), "CDS codes must be 14 characters"
    assert df["cds"].is_unique, "duplicate CDS codes: more than one row per school"
    assert df["ela_met_rate"].dropna().between(0, 100).all(), "rates outside 0-100"
    ok = df.dropna(subset=["met_count", "tested", "ela_met_rate"])
    ok = ok[ok["tested"] > 0]
    diff = (ok["met_count"] / ok["tested"] * 100 - ok["ela_met_rate"]).abs()
    assert (diff < 0.2).mean() > 0.95, "rate does not match count/tested; check columns"


def build(path: Path) -> pd.DataFrame:
    df = clean(load_raw(path))
    validate(df)
    return df
