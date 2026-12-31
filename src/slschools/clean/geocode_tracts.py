"""
Assign each school to a Census tract by spatial join (point-in-polygon).

Inputs: the spine (needs cds, latitude, longitude) and a Census TIGER/Line tract
shapefile for California. Output: one row per school with the 11-digit tract GEOID
(state 2 + county 3 + tract 6), which joins to ACS, CDC PLACES and similar tract files.

Caveat: the tract of a school's address is a proxy for its neighbourhood, not its
attendance area. Students may live elsewhere.
"""

from pathlib import Path

import geopandas as gpd
import pandas as pd

TRACT_CRS = "EPSG:4269"   # NAD83, the CRS TIGER/Line files use


def read_tracts(path: Path) -> gpd.GeoDataFrame:
    """Read a TIGER tract zip, keeping only what the join needs."""
    tracts = gpd.read_file(f"zip://{path}")
    missing = {"GEOID", "geometry"} - set(tracts.columns)
    if missing:
        raise ValueError(f"Tract file lacks {missing}; columns are {list(tracts.columns)}")
    return tracts[["GEOID", "geometry"]].to_crs(TRACT_CRS)


def assign_tracts(spine: pd.DataFrame, tracts: gpd.GeoDataFrame) -> pd.DataFrame:
    """Return cds + tract_geoid for every school; schools without coordinates get NaN."""
    base = spine[["cds", "latitude", "longitude"]].copy()
    has_xy = base["latitude"].notna() & base["longitude"].notna()
    pts = gpd.GeoDataFrame(
        base.loc[has_xy, ["cds"]],
        geometry=gpd.points_from_xy(base.loc[has_xy, "longitude"], base.loc[has_xy, "latitude"]),
        crs=TRACT_CRS,
    )
    joined = gpd.sjoin(pts, tracts, how="left", predicate="within")
    # A point on a shared boundary can match two tracts; keep the first deterministically.
    joined = joined.sort_values(["cds", "GEOID"]).drop_duplicates("cds")
    out = base[["cds"]].merge(
        joined[["cds", "GEOID"]].rename(columns={"GEOID": "tract_geoid"}), on="cds", how="left")
    return out


def validate(out: pd.DataFrame, spine: pd.DataFrame, county_fips: str = "059") -> None:
    assert out["cds"].is_unique and len(out) == len(spine), "one row per school expected"
    ok = out["tract_geoid"].dropna()
    assert ok.str.len().eq(11).all(), "tract GEOIDs must be 11 characters"
    assert ok.str[:5].eq("06" + county_fips).mean() > 0.97, \
        "most schools should fall in the target county; check coordinates/CRS"
