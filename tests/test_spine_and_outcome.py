"""Synthetic tests for the directory spine and outcome join."""

import pandas as pd
import pytest

from slschools.acquire import school_directory as sd
from slschools.features.outcome_matrix import build_absenteeism_outcome

COLS = ["CDSCode", "StatusType", "County", "District", "School", "DOCType", "Charter",
        "SOCType", "EdOpsName", "EILName", "GSserved", "City", "Zip", "Latitude", "Longitude"]


def row(cds, school="S", status="Active", county="Orange", edops="Traditional",
        eil="Elementary", soc="Elementary Schools (Public)"):
    return [cds, status, county, "Dist", school, "Unified School District", "N", soc, edops,
            eil, "K-5", "Irvine", "92602", "33.7", "-117.8"]


@pytest.fixture
def directory(tmp_path):
    rows = [COLS] + [
        row("30666700000001", "Regular"),
        row("30666700000002", "Continuation", edops="Continuation School", eil="High School",
            soc="Continuation High Schools"),
        row("30666700000000", "No Data"),                    # district record
        row("30666700000003", "Closed One", status="Closed"),
        row("19666700000009", "LA School", county="Los Angeles"),
        row("30666700000004", "Preschool", eil="Preschool"),
    ]
    p = tmp_path / "dir.txt"
    p.write_text("\n".join("\t".join(r) for r in rows), encoding="utf-8")
    return p


def test_filters_to_active_orange_schools(directory):
    df = sd.clean_columns(sd.filter_orange_active(sd.read_raw(directory)))
    assert set(df["school"]) == {"Regular", "Continuation", "Preschool"}


def test_comparable_flag(directory):
    df = sd.clean_columns(sd.filter_orange_active(sd.read_raw(directory))).set_index("school")
    assert df.loc["Regular", "is_comparable"]
    assert not df.loc["Continuation", "is_comparable"]
    assert not df.loc["Preschool", "is_comparable"]


def test_outcome_join_drops_small_suppressed_and_missing():
    spine = pd.DataFrame({"cds": list("abcde"), "is_comparable": [True, True, True, True, False]})
    absent = pd.DataFrame({
        "cds": ["a", "b", "c", "e"],
        "eligible_enrollment": [100.0, 10.0, 200.0, 100.0],
        "absent_count": [10.0, 1.0, None, 5.0],
        "chronic_absent_rate": [10.0, 10.0, None, 5.0],
        "absent_suppressed": [False, False, True, False],
    })
    out = build_absenteeism_outcome(spine, absent)
    assert out["cds"].tolist() == ["a"]  # b too small, c suppressed, d missing, e not comparable
