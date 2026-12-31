"""
School-level per-pupil spending from CDE's ESSA Per-Pupil Expenditure workbook.

Sheet "ESSA School Data": one row per school with spending already expressed in
dollars per pupil, split into school-site vs central (LEA) spending and federal vs
state & local sources. Total PPE = all four columns summed. The header sits on
row 7 (index 6) under a title block. "DNR" = did not report -> NaN.

Reference year is typically one year behind the outcomes (2024-25 here); finance
is slow-moving, so it is acceptable as context, but record it.

Output columns
    cds, ppe_total, ppe_school_site, ppe_central, ppe_state_local, pct_federal,
    fin_membership, fin_membership_type
"""

from pathlib import Path

import pandas as pd

from slschools import config
from slschools.clean import cde_quirks as q

SHEET = "ESSA School Data"
HEADER_ROW = 6

COLS = {
    "School CDS Code": "cds",
    "Student Membership": "fin_membership",
    "Student Membership Type": "fin_membership_type",
    "School Expenditures–Federal ($)": "site_fed",
    "School Expenditures–State & Local ($)": "site_sl",
    "Central Expenditures–Federal ($)": "central_fed",
    "Central Expenditures–State & Local ($)": "central_sl",
}
MONEY = ["site_fed", "site_sl", "central_fed", "central_sl"]


def load_raw(path: Path) -> pd.DataFrame:
    df = pd.read_excel(path, sheet_name=SHEET, header=HEADER_ROW, dtype=str)
    df.columns = [str(c).strip() for c in df.columns]
    return _check_columns(df)


def _check_columns(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in [*COLS, "County"] if c not in df.columns]
    if missing:
        raise ValueError(f"Expected columns not found: {missing}\nActual: {list(df.columns)}")
    return df


def clean(df: pd.DataFrame, county_name: str = config.COUNTY_NAME) -> pd.DataFrame:
    _check_columns(df)
    out = df.loc[df["County"].str.strip() == county_name, list(COLS)].rename(columns=COLS).copy()
    out["cds"] = out["cds"].str.strip().str.zfill(14)
    for c in ["fin_membership", *MONEY]:
        out[c] = q.to_number(out[c])           # "DNR" and blanks -> NaN
    out["fin_membership_type"] = out["fin_membership_type"].str.strip()

    out["ppe_school_site"] = out["site_fed"] + out["site_sl"]
    out["ppe_central"] = out["central_fed"] + out["central_sl"]
    out["ppe_total"] = out["ppe_school_site"] + out["ppe_central"]
    # A school with no students (or no spending) has no meaningful per-pupil figure.
    out.loc[(out["fin_membership"] <= 0) | (out["ppe_total"] <= 0), "ppe_total"] = pd.NA
    out["ppe_total"] = out["ppe_total"].astype(float)
    out["ppe_state_local"] = out["site_sl"] + out["central_sl"]
    out["pct_federal"] = (out["site_fed"] + out["central_fed"]) / out["ppe_total"] * 100
    cols = ["cds", "ppe_total", "ppe_school_site", "ppe_central", "ppe_state_local",
            "pct_federal", "fin_membership", "fin_membership_type"]
    return out[cols].reset_index(drop=True)


def validate(df: pd.DataFrame) -> None:
    assert df["cds"].is_unique and df["cds"].str.len().eq(14).all()
    ok = df["ppe_total"].dropna()
    assert len(ok) > 0.8 * len(df), "too many schools with missing spending"
    assert (ok > 0).all(), "non-positive spending"
    assert 3_000 < ok.median() < 60_000, "median PPE outside plausible dollars-per-pupil range"


def build(path: Path) -> pd.DataFrame:
    df = clean(load_raw(path))
    validate(df)
    return df
