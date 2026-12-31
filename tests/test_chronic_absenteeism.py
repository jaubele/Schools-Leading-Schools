"""Tests on a small synthetic file that mimics CDE quirks (tab-delimited, '*', padding)."""

import pandas as pd
import pytest

from slschools.acquire import chronic_absenteeism as ca
from slschools.clean import cde_quirks as q

HEADER = ["AcademicYear", "AggregateLevel", "CountyCode", "DistrictCode", "SchoolCode",
          "CountyName", "DistrictName", "SchoolName", "CharterSchool", "ReportingCategory",
          "ChronicAbsenteeismEligibleCumulativeEnrollment", "ChronicAbsenteeismCount",
          "ChronicAbsenteeismRate"]

ROWS = [
    # state, county, district aggregates must be dropped
    ["2025-26", "T", "00", "00000", "0000000", "", "", "", "", "TA", "5000000", "900000", "18.0"],
    ["2025-26", "C", "30", "00000", "0000000", "Orange", "", "", "", "TA", "400000", "60000", "15.0"],
    ["2025-26", "D", "30", "66670", "0000000", "Orange", "Dist A", "", "", "TA", "1000", "150", "15.0"],
    # school rows: kept
    ["2025-26", "S", "30", "66670", "0123456", "Orange", "Dist A", "School One", "N", "TA", "500", "50", "10.0"],
    ["2025-26", "S", "30", "66670", "0123457", "Orange", "Dist A", "School Two", "Y", "TA", "250", "75", "30.0"],
    # suppressed school
    ["2025-26", "S", "30", "66670", "0123458", "Orange", "Dist A", "School Three", "N", "TA", "*", "*", "*"],
    # subgroup row: dropped
    ["2025-26", "S", "30", "66670", "0123456", "Orange", "Dist A", "School One", "N", "SE", "100", "30", "30.0"],
    # other county: dropped
    ["2025-26", "S", "19", "64733", "0000001", "Los Angeles", "Dist B", "School LA", "N", "TA", "300", "30", "10.0"],
    # short codes that need padding
    ["2025-26", "S", "30", "6667", "123459", "Orange", "Dist A", "School Four", "N", "TA", "200", "20", "10.0"],
]


@pytest.fixture
def raw_file(tmp_path):
    p = tmp_path / "ca.txt"
    p.write_text("\n".join("\t".join(r) for r in [HEADER] + ROWS), encoding="utf-8")
    return p


def test_build_filters_and_pads(raw_file):
    df = ca.build(raw_file)
    assert len(df) == 4
    assert df["cds"].is_unique and df["cds"].str.len().eq(14).all()
    assert "30066670123459" in set(df["cds"])  # district 6667 -> 06667, school 123459 -> 0123459


def test_suppression_flagged_before_numeric(raw_file):
    df = ca.build(raw_file)
    row = df[df["school"] == "School Three"].iloc[0]
    assert row["absent_suppressed"]
    assert pd.isna(row["chronic_absent_rate"])
    assert not df[df["school"] == "School One"].iloc[0]["absent_suppressed"]


def test_comma_delimiter_detected(tmp_path):
    p = tmp_path / "c.csv"
    p.write_text("\n".join(",".join(r) for r in [HEADER] + ROWS), encoding="utf-8")
    assert len(ca.build(p)) == 4


def test_layout_change_is_loud(tmp_path):
    p = tmp_path / "bad.txt"
    p.write_text("A\tB\n1\t2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Expected columns not found"):
        ca.load_raw(p)


def test_build_cds_pads():
    s = lambda v: pd.Series([v])
    assert q.build_cds(s("6"), s("123"), s("45")).iloc[0] == "06" + "00123" + "0000045"
