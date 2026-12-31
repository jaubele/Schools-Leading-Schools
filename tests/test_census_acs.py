import pandas as pd
import pytest

from slschools.acquire import census_acs as a


def test_read_table_filters_ca_tracts_and_nulls_sentinels(tmp_path):
    p = tmp_path / "t.dat"
    p.write_text(
        "GEO_ID|B19013_E001|B19013_M001\n"
        "0100000US|80000|100\n"                       # nation: dropped
        "1400000US06059001100|90000|500\n"            # CA tract: kept
        "1400000US06059001200|-666666666|-555555555\n"  # sentinel -> NaN
        "1400000US36061000100|70000|400\n"            # NY tract: dropped
        "1400000US06037000100||\n"                    # blank -> NaN
    )
    df = a.read_table(p)
    assert list(df.index) == ["06059001100", "06059001200", "06037000100"]
    assert df.loc["06059001100", "B19013_E001"] == 90000
    assert pd.isna(df.loc["06059001200", "B19013_E001"])
    assert pd.isna(df.loc["06037000100", "B19013_E001"])
    assert list(df.columns) == ["B19013_E001"]        # margins of error dropped


def test_derive_percentages():
    idx = pd.Index(["06059000100"], name="tract_geoid")
    mk = lambda **kw: pd.DataFrame(kw, index=idx)
    t = {
        "b01003": mk(B01003_E001=1000),
        "b19013": mk(B19013_E001=100000),
        "b25064": mk(B25064_E001=2000),
        "b17001": mk(**{f"B17001_E{n:03d}": 0 for n in range(1, 60)}),
        "b15003": mk(**{f"B15003_E{n:03d}": 0 for n in range(1, 26)}),
        "b11003": mk(B11003_E003=60, B11003_E010=10, B11003_E016=30),
        "b25003": mk(B25003_E001=400, B25003_E003=100),
        "b25070": mk(**{f"B25070_E{n:03d}": 0 for n in range(1, 12)}),
        "b23025": mk(B23025_E003=500, B23025_E005=25),
        "c16002": mk(C16002_E001=400, C16002_E004=20, C16002_E007=10, C16002_E010=10, C16002_E013=0),
        "b28002": mk(B28002_E001=400, B28002_E004=380),
    }
    t["b17001"]["B17001_E001"] = 1000
    t["b17001"]["B17001_E002"] = 100
    t["b17001"][["B17001_E004", "B17001_E033"]] = [10, 90]       # kids: 10 below, 90 above
    t["b15003"]["B15003_E001"] = 100
    t["b15003"][["B15003_E022", "B15003_E023"]] = [20, 10]
    t["b15003"]["B15003_E002"] = 5
    t["b25070"][["B25070_E001", "B25070_E007", "B25070_E010", "B25070_E011"]] = [100, 30, 20, 20]
    out = a.derive(t).iloc[0]
    assert out["acs_poverty_rate"] == 10
    assert out["acs_child_poverty_rate"] == 10
    assert out["acs_pct_bachelors_plus"] == 30
    assert out["acs_pct_no_hs_diploma"] == 5
    assert out["acs_pct_single_parent_families"] == pytest.approx(40 / 100 * 100)
    assert out["acs_pct_renter"] == 25
    assert out["acs_pct_rent_burdened"] == pytest.approx(50 / 80 * 100)
    assert out["acs_unemployment_rate"] == 5
    assert out["acs_pct_limited_english_hh"] == 10
    assert out["acs_pct_broadband"] == 95
