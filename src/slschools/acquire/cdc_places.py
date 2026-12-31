"""
Tract-level health measures from CDC PLACES (2025 release, tract data).

PLACES gives model-based estimates of adult health measures for every tract,
built from the BRFSS survey plus ACS covariates. Two consequences:
  * they describe ADULTS in the neighbourhood, not students; and
  * they are partly derived from the same ACS inputs as census_acs.py, so they are
    correlated with it by construction. Keep the set small and treat it as one
    "community health" signal, not many independent ones.

Fetched from the Socrata API (dataset yjkw-uj5s) as CSV, filtered to California.
Column names are lowercase, e.g. 'casthma_crudeprev' = crude prevalence (%).
"""

from pathlib import Path

import pandas as pd
import requests

from slschools import config

DATASET = "yjkw-uj5s"
API = f"https://data.cdc.gov/resource/{DATASET}.csv"
RAW_NAME = "cdc_places_2025.csv"

# raw column -> output column (all crude prevalence, percent of adults)
MEASURES = {
    "casthma_crudeprev": "places_asthma",
    "mhlth_crudeprev": "places_mental_distress",     # 14+ days of poor mental health
    "obesity_crudeprev": "places_obesity",
    "access2_crudeprev": "places_no_insurance",      # ages 18-64 without health insurance
    "ghlth_crudeprev": "places_fair_poor_health",
    "sleep_crudeprev": "places_short_sleep",
}


def raw_path() -> Path:
    return config.RAW / RAW_NAME


def download(force: bool = False) -> Path:
    dest = raw_path()
    if dest.exists() and not force:
        print(f"[download] {dest.name} already present, skipping")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    resp = requests.get(API, params={"$where": "stateabbr='CA'", "$limit": 20000}, timeout=180)
    resp.raise_for_status()
    dest.write_bytes(resp.content)
    print(f"[download] saved {dest} ({len(resp.content):,} bytes)")
    return dest


def load(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str)
    missing = [c for c in ["tractfips", *MEASURES] if c not in df.columns]
    if missing:
        raise ValueError(f"Expected columns not found: {missing}\nActual: {list(df.columns)}")
    out = pd.DataFrame({"tract_geoid": df["tractfips"].str.strip().str.zfill(11)})
    for raw, new in MEASURES.items():
        out[new] = pd.to_numeric(df[raw], errors="coerce")
    return out.set_index("tract_geoid")


def validate(df: pd.DataFrame) -> None:
    assert df.index.is_unique and (df.index.str.len() == 11).all()
    assert len(df) > 8000, "California should have ~9,000 tracts"
    vals = df.stack().dropna()
    assert vals.between(0, 100).all(), "prevalence outside 0-100"


def build() -> pd.DataFrame:
    df = load(download())
    validate(df)
    return df
