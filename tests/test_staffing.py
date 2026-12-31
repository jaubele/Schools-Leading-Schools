import pytest

from slschools.acquire import staffing as st

HEADER = ["Academic Year", "Aggregate Level", "County Code", "District Code", "School Code",
          "County Name", "District Name", "School Name", "Charter School", "DASS", "Staff Type",
          "School Grade Span", "Staff Gender", "Total Staff Count", "Average Total Years Experience",
          "Average District Years Experience", "Experienced", "Inexperienced", "First Year",
          "Second Year"]


def r(level="S", county="30", dist="66670", sch="0123456", stype="TCH", gender="ALL",
      n="20", yrs="12.5", dyrs="9.0", inexp="4"):
    return ["2025-26", level, county, dist, sch, "c", "d", "s", "N", "N", stype, "GS_K6", gender,
            n, yrs, dyrs, str(int(n) - int(inexp)), inexp, "1", "3"]


@pytest.fixture
def raw(tmp_path):
    rows = [HEADER, r(), r(gender="GF"), r(stype="ADM"), r(level="D", sch="0000000"),
            r(county="19", dist="64733", sch="0000001"), r(sch="0123457", n="10", inexp="0")]
    p = tmp_path / "s.txt"
    p.write_text("\n".join("\t".join(x) for x in rows), encoding="utf-8")
    return p


def test_one_row_per_school_teachers_only(raw):
    df = st.build(raw).set_index("cds")
    assert list(df.index) == ["30666700123456", "30666700123457"]
    a = df.loc["30666700123456"]
    assert a["teacher_count"] == 20 and a["pct_inexperienced_teachers"] == 20.0
    assert a["teacher_avg_years"] == 12.5


def test_layout_change_is_loud(tmp_path):
    p = tmp_path / "bad.txt"
    p.write_text("A\tB\n1\t2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Expected columns not found"):
        st.load_raw(p)
