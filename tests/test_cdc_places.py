import pytest

from slschools.acquire import cdc_places as pl

COLS = ["stateabbr", "tractfips", *pl.MEASURES]


def write(tmp_path, rows):
    p = tmp_path / "places.csv"
    p.write_text("\n".join(",".join(r) for r in [COLS] + rows), encoding="utf-8")
    return p


def test_load_renames_pads_and_coerces(tmp_path):
    n = len(pl.MEASURES)
    p = write(tmp_path, [
        ["CA", "6059001100"] + ["10.5"] * n,          # missing leading zero -> padded
        ["CA", "06059001200"] + [""] * n,             # blanks -> NaN
    ])
    df = pl.load(p)
    assert list(df.index) == ["06059001100", "06059001200"]
    assert list(df.columns) == list(pl.MEASURES.values())
    assert df.loc["06059001100", "places_asthma"] == 10.5
    assert df.loc["06059001200"].isna().all()


def test_layout_change_is_loud(tmp_path):
    p = tmp_path / "bad.csv"
    p.write_text("a,b\n1,2\n")
    with pytest.raises(ValueError, match="Expected columns not found"):
        pl.load(p)
