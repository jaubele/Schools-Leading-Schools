"""
Teacher experience by school, from CDE's Staff Experience file (2025-26).

Raw file is long: school x charter x staff type x grade span x gender. We keep the
school-level rows for teachers (Staff Type 'TCH') with gender 'ALL', which is one
row per school (the grade-span column then holds that school's own span).

"Inexperienced" follows CDE's definition: two or fewer years of teaching
(first year + second year).

Not in this file: credential status / out-of-field assignment. That lives in the
Teaching AMO files and could be added later as a separate source.

Output columns
    cds, teacher_count (headcount), teacher_avg_years, teacher_avg_district_years,
    pct_inexperienced_teachers (0-100)
"""

from pathlib import Path

import pandas as pd

from slschools import config
from slschools.clean import cde_quirks as q

REQUIRED = ["aggregatelevel", "countycode", "districtcode", "schoolcode", "stafftype",
            "staffgender", "totalstaffcount", "averagetotalyearsexperience",
            "averagedistrictyearsexperience", "inexperienced"]


def load_raw(path: Path) -> pd.DataFrame:
    df = q.read_cde(path)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"Expected columns not found: {missing}\nActual: {list(df.columns)}")
    return df


def clean(df: pd.DataFrame, county_code: str = config.COUNTY_CODE) -> pd.DataFrame:
    keep = (
        (df["aggregatelevel"].str.strip() == "S")
        & (df["countycode"].str.strip().str.zfill(2) == county_code)
        & (df["stafftype"].str.strip() == "TCH")
        & (df["staffgender"].str.strip() == "ALL")
    )
    t = df.loc[keep].copy()
    t["cds"] = q.build_cds(t["countycode"], t["districtcode"], t["schoolcode"])
    n = q.to_number(t["totalstaffcount"])
    out = pd.DataFrame({
        "cds": t["cds"].to_numpy(),
        "teacher_count": n.to_numpy(),
        "teacher_avg_years": q.to_number(t["averagetotalyearsexperience"]).to_numpy(),
        "teacher_avg_district_years": q.to_number(t["averagedistrictyearsexperience"]).to_numpy(),
        "pct_inexperienced_teachers": (q.to_number(t["inexperienced"]) / n * 100).to_numpy(),
    })
    return out.reset_index(drop=True)


def validate(df: pd.DataFrame) -> None:
    assert df["cds"].is_unique and df["cds"].str.len().eq(14).all(), "expected one row per school"
    assert (df["teacher_count"].dropna() > 0).all()
    assert df["pct_inexperienced_teachers"].dropna().between(0, 100).all()
    assert df["teacher_avg_years"].dropna().between(0, 50).all()


def build(path: Path) -> pd.DataFrame:
    df = clean(load_raw(path))
    validate(df)
    return df
