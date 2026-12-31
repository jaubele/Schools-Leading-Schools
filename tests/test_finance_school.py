import pandas as pd
import pytest

from slschools.acquire import finance_school as fs

COLS = ["County", "LEA Name", "LEA CDS Code", "School Name", "School CDS Code",
        "Student Membership", "Student Membership Type", "School Expenditures–Federal ($)",
        "School Expenditures–State & Local ($)", "Central Expenditures–Federal ($)",
        "Central Expenditures–State & Local ($)"]


def frame(rows):
    return pd.DataFrame(rows, columns=COLS)


def row(county, cds, members, sf, ssl, cf, csl):
    return [county, "LEA", "x", "School", cds, members, "Census Day Enrollment", sf, ssl, cf, csl]


def test_clean_computes_totals_and_handles_dnr_and_zero():
    df = frame([
        row("Orange", "30666700123456", "500", "100", "9000", "200", "4000"),
        row("Orange", "30666700123457", "400", "DNR", "9000", "200", "4000"),   # DNR -> NaN
        row("Orange", "30666700123458", "0", "0", "0", "0", "0"),               # no students
        row("Los Angeles", "19666700000001", "300", "1", "1", "1", "1"),         # other county
    ])
    out = fs.clean(df).set_index("cds")
    assert list(out.index) == ["30666700123456", "30666700123457", "30666700123458"]
    a = out.loc["30666700123456"]
    assert a["ppe_total"] == 13300 and a["ppe_school_site"] == 9100 and a["ppe_central"] == 4200
    assert a["ppe_state_local"] == 13000
    assert a["pct_federal"] == pytest.approx(300 / 13300 * 100)
    assert pd.isna(out.loc["30666700123457", "ppe_total"])
    assert pd.isna(out.loc["30666700123458", "ppe_total"])


def test_layout_change_is_loud():
    df = pd.DataFrame({"A": ["1"]})
    with pytest.raises(ValueError):
        fs.clean(df)
