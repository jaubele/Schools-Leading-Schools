"""
Census Day enrollment and demographic shares: one row per Orange County school.

Raw file is long format: one row per school x charter flag x reporting category,
with the student count in TOTAL_ENR. We keep school-level rows for the target
county, pivot the categories we want into columns, and convert counts to shares of
total enrollment (percent, 0-100).

Missing category rows mean the school has no such students, so they become 0.
This file has no '*' suppression (checked on the 2025-26 release); if a future
release adds one, flag it with cde_quirks.flag_suppressed before converting.

Output columns
    cds, enroll_total, then pct_* for each entry in GROUPS.
"""

from pathlib import Path

import pandas as pd

from slschools import config
from slschools.clean import cde_quirks as q

REQUIRED = ["aggregatelevel", "countycode", "districtcode", "schoolcode",
            "reportingcategory", "totalenr"]

# reporting category -> output column
GROUPS = {
    "RE_H": "pct_hispanic",
    "RE_W": "pct_white",
    "RE_A": "pct_asian",
    "RE_B": "pct_black",
    "RE_F": "pct_filipino",
    "RE_T": "pct_two_or_more",
    "RE_I": "pct_amer_indian",
    "RE_P": "pct_pacific_islander",
    "RE_D": "pct_race_not_reported",
    "SG_EL": "pct_english_learner",
    "SG_SD": "pct_disadvantaged",      # socioeconomically disadvantaged
    "SG_DS": "pct_disability",
    "SG_FS": "pct_foster",
    "SG_HM": "pct_homeless",
    "SG_MG": "pct_migrant",
}
TOTAL = "TA"


def load_raw(path: Path) -> pd.DataFrame:
    df = q.read_cde(path)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"Expected columns not found: {missing}\nActual: {list(df.columns)}")
    return df


def clean(df: pd.DataFrame, county_code: str = config.COUNTY_CODE) -> pd.DataFrame:
    sch = df[(df["aggregatelevel"].str.strip() == "S")
             & (df["countycode"].str.strip().str.zfill(2) == county_code)].copy()
    sch["cds"] = q.build_cds(sch["countycode"], sch["districtcode"], sch["schoolcode"])
    sch["n"] = q.to_number(sch["totalenr"])

    counts = (sch[sch["reportingcategory"].isin([TOTAL, *GROUPS])]
              .pivot_table(index="cds", columns="reportingcategory", values="n", aggfunc="sum"))
    counts = counts.dropna(subset=[TOTAL])          # keep schools that have a total row
    counts = counts.reindex(columns=[TOTAL, *GROUPS]).fillna(0)

    out = pd.DataFrame({"cds": counts.index, "enroll_total": counts[TOTAL].to_numpy()})
    for cat, col in GROUPS.items():
        out[col] = (counts[cat] / counts[TOTAL] * 100).to_numpy()
    return out.reset_index(drop=True)


def validate(df: pd.DataFrame) -> None:
    assert df["cds"].is_unique and df["cds"].str.len().eq(14).all()
    assert (df["enroll_total"] > 0).all(), "schools with zero total enrollment"
    pct = [c for c in df.columns if c.startswith("pct_")]
    assert df[pct].le(100.0001).all().all() and df[pct].ge(0).all().all(), "shares outside 0-100"
    race = [c for c in pct if c in {v for k, v in GROUPS.items() if k.startswith("RE_")}]
    assert df[race].sum(axis=1).between(99, 101).mean() > 0.95, \
        "race/ethnicity shares should sum to ~100 for most schools"


def build(path: Path) -> pd.DataFrame:
    df = clean(load_raw(path))
    validate(df)
    return df
