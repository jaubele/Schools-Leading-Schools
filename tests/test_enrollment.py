import pandas as pd
import pytest

from slschools.acquire import enrollment as en

HEADER = ["AcademicYear", "AggregateLevel", "CountyCode", "DistrictCode", "SchoolCode",
          "CountyName", "DistrictName", "SchoolName", "Charter", "ReportingCategory", "TOTAL_ENR"]


def r(level, county, dist, sch, cat, n, charter="N"):
    return ["2025-26", level, county, dist, sch, "x", "d", "s", charter, cat, str(n)]


ROWS = [
    r("S", "30", "66670", "0123456", "TA", 200),
    r("S", "30", "66670", "0123456", "RE_H", 100),
    r("S", "30", "66670", "0123456", "RE_W", 60),
    r("S", "30", "66670", "0123456", "RE_A", 40),
    r("S", "30", "66670", "0123456", "SG_EL", 50),      # SG_SD row absent -> 0
    r("D", "30", "66670", "0000000", "TA", 999),        # district row ignored
    r("S", "19", "64733", "0000001", "TA", 300),        # other county ignored
    r("S", "30", "66670", "0123457", "RE_H", 10),       # no TA row -> dropped
]


@pytest.fixture
def raw(tmp_path):
    p = tmp_path / "e.txt"
    p.write_text("\n".join("\t".join(x) for x in [HEADER] + ROWS), encoding="utf-8")
    return p


def test_pivot_shares_and_missing_is_zero(raw):
    df = en.build(raw)
    assert df["cds"].tolist() == ["30666700123456"]
    row = df.iloc[0]
    assert row["enroll_total"] == 200
    assert row["pct_hispanic"] == 50 and row["pct_english_learner"] == 25
    assert row["pct_disadvantaged"] == 0
    assert row["pct_hispanic"] + row["pct_white"] + row["pct_asian"] == pytest.approx(100)


def test_layout_change_is_loud(tmp_path):
    p = tmp_path / "bad.txt"
    p.write_text("A\tB\n1\t2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Expected columns not found"):
        en.load_raw(p)
