import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import box

from slschools.clean import geocode_tracts as gt


@pytest.fixture
def tracts():
    return gpd.GeoDataFrame(
        {"GEOID": ["06059000100", "06059000200"]},
        geometry=[box(-118, 33, -117, 34), box(-117, 33, -116, 34)],
        crs=gt.TRACT_CRS,
    )


def test_assigns_tract_and_handles_missing_coords(tracts):
    spine = pd.DataFrame({
        "cds": ["a", "b", "c", "d"],
        "latitude": [33.5, 33.5, None, 40.0],
        "longitude": [-117.5, -116.5, -117.5, -117.5],
    })
    out = gt.assign_tracts(spine, tracts).set_index("cds")
    assert out.loc["a", "tract_geoid"] == "06059000100"
    assert out.loc["b", "tract_geoid"] == "06059000200"
    assert pd.isna(out.loc["c", "tract_geoid"])      # no coordinates
    assert pd.isna(out.loc["d", "tract_geoid"])      # outside every tract
    assert len(out) == 4 and out.index.is_unique


def test_boundary_point_gets_one_tract(tracts):
    spine = pd.DataFrame({"cds": ["x"], "latitude": [33.5], "longitude": [-117.0]})
    out = gt.assign_tracts(spine, tracts)
    assert len(out) == 1
