"""
Tract-level community context from the ACS 5-year estimates (2020-2024).

Source: Census "table-based summary file" downloads. One pipe-delimited file per ACS
table, national, with GEO_ID like '1400000US06059001100' for tracts (the last 11
characters are the tract GEOID: state 2 + county 3 + tract 6) and columns named
'<TABLE>_E<nnn>' (estimate) / '<TABLE>_M<nnn>' (margin of error).

We keep California tracts, estimates only, and derive percentages. Margins of error
are ignored for now; tract estimates for small groups are noisy, so prefer broad
measures and treat tiny differences as meaningless.

Missing values appear as blanks or large negative sentinels (e.g. -666666666); both
become NaN.
"""

from pathlib import Path

import pandas as pd

from slschools import config
from slschools.acquire.download import fetch

YEAR = "2024"
STATE_PREFIX = "1400000US06"          # tracts in California
SENTINEL = -555_555_555               # ACS sentinels are <= this (e.g. -666666666)
TABLES = ["b01003", "b19013", "b17001", "b15003", "b11003", "b25003", "b25070", "b25064",
          "b23025", "c16002", "b28002"]


def table_path(table: str) -> Path:
    return config.RAW / "acs" / f"acsdt5y{YEAR}-{table}.dat"


def download_table(table: str) -> Path:
    dest = table_path(table)
    if dest.exists():
        return dest
    return fetch(f"{config.SOURCES['census_acs']['url']}/acsdt5y{YEAR}-{table}.dat", dest)


def read_table(path: Path) -> pd.DataFrame:
    """California tract rows, estimate columns only, indexed by 11-char tract GEOID."""
    parts = []
    for chunk in pd.read_csv(path, sep="|", dtype=str, chunksize=200_000):
        parts.append(chunk[chunk["GEO_ID"].str.startswith(STATE_PREFIX)])
    df = pd.concat(parts)
    if df.empty:
        raise ValueError(f"No California tract rows found in {path.name}")
    est = [c for c in df.columns if "_E" in c]
    out = df[est].apply(pd.to_numeric, errors="coerce")
    out = out.mask(out <= SENTINEL)
    out.index = df["GEO_ID"].str[-11:]
    out.index.name = "tract_geoid"
    return out


def _sum(df: pd.DataFrame, table: str, nums: range | list[int]) -> pd.Series:
    return df[[f"{table.upper()}_E{n:03d}" for n in nums]].sum(axis=1, min_count=1)


def derive(t: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Turn raw table estimates into tract-level percentages and medians."""
    pct = lambda num, den: (num / den.where(den > 0) * 100)
    out = pd.DataFrame(index=t["b01003"].index)
    out["acs_population"] = t["b01003"]["B01003_E001"]
    out["acs_median_income"] = t["b19013"]["B19013_E001"]
    out["acs_median_rent"] = t["b25064"]["B25064_E001"]

    p = t["b17001"]
    out["acs_poverty_rate"] = pct(p["B17001_E002"], p["B17001_E001"])
    kids_below = _sum(p, "b17001", [4, 5, 6, 7, 8, 9, 18, 19, 20, 21, 22, 23])
    kids_above = _sum(p, "b17001", [33, 34, 35, 36, 37, 38, 47, 48, 49, 50, 51, 52])
    out["acs_child_poverty_rate"] = pct(kids_below, kids_below + kids_above)

    e = t["b15003"]
    out["acs_pct_bachelors_plus"] = pct(_sum(e, "b15003", range(22, 26)), e["B15003_E001"])
    out["acs_pct_no_hs_diploma"] = pct(_sum(e, "b15003", range(2, 17)), e["B15003_E001"])

    f = t["b11003"]   # families with own children under 18
    single = f["B11003_E010"] + f["B11003_E016"]
    out["acs_pct_single_parent_families"] = pct(single, f["B11003_E003"] + single)

    h = t["b25003"]
    out["acs_pct_renter"] = pct(h["B25003_E003"], h["B25003_E001"])
    r = t["b25070"]
    out["acs_pct_rent_burdened"] = pct(_sum(r, "b25070", range(7, 11)),
                                       r["B25070_E001"] - r["B25070_E011"])

    w = t["b23025"]
    out["acs_unemployment_rate"] = pct(w["B23025_E005"], w["B23025_E003"])

    l = t["c16002"]
    limited = _sum(l, "c16002", [4, 7, 10, 13])
    out["acs_pct_limited_english_hh"] = pct(limited, l["C16002_E001"])

    b = t["b28002"]
    out["acs_pct_broadband"] = pct(b["B28002_E004"], b["B28002_E001"])
    return out


def build() -> pd.DataFrame:
    tables = {tb: read_table(download_table(tb)) for tb in TABLES}
    return derive(tables)


def validate(df: pd.DataFrame) -> None:
    assert df.index.is_unique and (df.index.str.len() == 11).all()
    assert len(df) > 8000, "California should have ~9,000 tracts"
    pct = [c for c in df.columns if c.startswith("acs_pct") or c.endswith("_rate")]
    vals = df[pct].stack().dropna()
    assert vals.between(-0.0001, 100.0001).all(), "percentages outside 0-100"
    assert 40_000 < df["acs_median_income"].median() < 200_000, "median income implausible"
