import numpy as np
import pandas as pd
import pytest

from slschools.features import context_matrix as cm


def synth(n=40, seed=0):
    rng = np.random.default_rng(seed)
    cds = [f"30{i:012d}" for i in range(n)]
    level = ["Elementary"] * (n // 2) + ["High School"] * (n - n // 2)
    spine = pd.DataFrame({"cds": cds, "school": cds, "district": "D", "charter": False,
                          "grade_level": level, "grade_span": "K-5", "city": "X",
                          "is_comparable": True})
    enr = pd.DataFrame({"cds": cds, "enroll_total": rng.integers(100, 1500, n).astype(float)})
    for c in ["pct_disadvantaged", "pct_english_learner", "pct_disability", "pct_homeless",
              "pct_hispanic", "pct_white", "pct_asian"]:
        enr[c] = rng.uniform(0, 80, n)
    fin = pd.DataFrame({"cds": cds, "ppe_total": rng.uniform(12000, 30000, n)})
    stf = pd.DataFrame({"cds": cds, "teacher_count": rng.integers(10, 60, n).astype(float),
                        "teacher_avg_years": rng.uniform(8, 20, n),
                        "pct_inexperienced_teachers": rng.uniform(0, 30, n)})
    acs = pd.DataFrame({"cds": cds, "acs_median_income": rng.uniform(50000, 200000, n),
                        "acs_poverty_rate": rng.uniform(2, 30, n),
                        "acs_pct_bachelors_plus": rng.uniform(10, 80, n),
                        "acs_pct_single_parent_families": rng.uniform(5, 40, n),
                        "acs_pct_renter": rng.uniform(10, 80, n),
                        "acs_pct_limited_english_hh": rng.uniform(0, 30, n),
                        "acs_unemployment_rate": rng.uniform(2, 10, n)})
    pl = pd.DataFrame({"cds": cds, **{m: rng.uniform(10, 40, n) for m in cm.HEALTH_MEASURES}})
    return spine, enr, fin, stf, acs, pl


def test_shape_and_no_outcome_columns():
    m, dropped = cm.build_context_matrix(*synth())
    assert len(m) == 40 and dropped.empty
    assert set(cm.FEATURES) <= set(m.columns)
    assert not any("absent" in c for c in m.columns)          # outcomes never enter
    assert not set(cm.DESCRIPTIVE) & set(cm.FEATURES)         # descriptive cols never matched on
    assert m[cm.FEATURES].notna().all().all()


def test_drops_core_missing_and_small_schools():
    spine, enr, fin, stf, acs, pl = synth()
    fin.loc[0, "ppe_total"] = np.nan                           # missing core
    enr.loc[1, "enroll_total"] = 10                            # too small
    m, dropped = cm.build_context_matrix(spine, enr, fin, stf, acs, pl)
    assert len(m) == 38
    assert dropped.set_index("cds").loc[spine.cds[0], "reason"] == "missing ppe_total"
    assert "enrollment < 30" in dropped.set_index("cds").loc[spine.cds[1], "reason"]


def test_noncore_gap_is_imputed_and_counted():
    spine, enr, fin, stf, acs, pl = synth()
    acs.loc[5, "acs_pct_single_parent_families"] = np.nan
    m, _ = cm.build_context_matrix(spine, enr, fin, stf, acs, pl)
    row = m.set_index("cds").loc[spine.cds[5]]
    assert row["n_imputed"] == 1 and not np.isnan(row["acs_pct_single_parent_families"])
    assert m["n_imputed"].sum() == 1


def test_winsorized_and_scaled_within_level():
    m, _ = cm.build_context_matrix(*synth())
    raw = synth()[1]["pct_disadvantaged"]
    assert m["pct_disadvantaged"].max() <= raw.quantile(0.99) + 1e-9
    s = cm.scale_within_level(m)
    means = s.groupby(m["grade_level"]).mean()
    assert np.allclose(means.to_numpy(), 0, atol=1e-9)
