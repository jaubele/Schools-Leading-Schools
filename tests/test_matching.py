import numpy as np
import pandas as pd
import pytest

from slschools.analysis import rank_gaps as rg
from slschools.features import context_matrix as cm
from slschools.match import cluster as cl
from slschools.match.neighbors import peer_sets


def matrix(n_per=30, seed=1):
    """Two well-separated blobs per level; elementary has 60 schools, high has 10."""
    rng = np.random.default_rng(seed)
    rows = []
    for level, n in [("Elementary", 2 * n_per), ("High School", 10)]:
        for i in range(n):
            shift = 0 if i < n // 2 else 6
            r = {"cds": f"{level[:2]}{i:03d}", "grade_level": level,
                 "age_group": "K-5" if level == "Elementary" else "9-12"}
            r.update({f: rng.normal(shift, 1) for f in cm.FEATURES})
            rows.append(r)
    return pd.DataFrame(rows)


def test_group_weights_are_equal_per_group():
    w = cl.feature_weights()
    per_group = {g: w[fs].sum() for g, fs in cm.FEATURE_GROUPS.items()}
    assert np.allclose(list(per_group.values()), 1 / len(cm.FEATURE_GROUPS))
    assert w.sum() == pytest.approx(1.0)


def test_composition_not_in_matching_features():
    assert not {"pct_hispanic", "pct_white", "pct_asian"} & set(cm.FEATURES)


def test_clusters_separate_levels_and_recover_blobs():
    m = matrix()
    labels, _ = cl.assign_clusters(m, min_size=8, target_size=20)
    lab = labels.set_index("cds")["cluster"]
    assert lab[m.cds[m.grade_level == "Elementary"]].str.startswith("K-5-").all()
    # high school has 10 schools (< MIN_SCHOOLS_TO_CLUSTER): a single group
    assert lab[m.cds[m.grade_level == "High School"]].nunique() == 1
    elem = lab[[c for c in m.cds if c.startswith("El")]]
    # The finest feasible split may subdivide a blob, but must never mix the two blobs.
    assert set(elem.iloc[:30]).isdisjoint(set(elem.iloc[30:]))


def test_peer_sets_exclude_self_and_stay_in_level_and_blob():
    m = matrix()
    peers = peer_sets(m, n_peers=5)
    assert (peers["cds"] != peers["peer_cds"]).all()
    lvl = m.set_index("cds")["grade_level"]
    assert (peers["cds"].map(lvl) == peers["peer_cds"].map(lvl)).all()
    e = peers[peers["cds"] == "El000"]
    assert len(e) == 5 and e["peer_cds"].str[2:].astype(int).lt(30).all()   # same blob


def test_rank_gaps_leaves_self_out():
    df = pd.DataFrame({"cds": list("abcdefg"), "grade_level": "Elementary",
                       "age_group": "K-6", "cluster": "K-6-01", "y": [1.0, 2, 3, 4, 5, 6, 100]})
    exp = rg.expected_from_clusters(df, "y", min_peers=3)
    assert exp[0] == pytest.approx((2 + 3 + 4 + 5 + 6 + 100) / 6)   # excludes y=1
    base = rg.level_baseline(df, "y")
    assert base.equals(exp)                                         # one cluster == one level
    ranked = rg.rank_gaps(df, exp, "y")
    assert ranked["gap"].idxmax() == 6


def test_peer_expected_needs_enough_peers_with_outcome():
    df = pd.DataFrame({"cds": ["a", "b", "c"], "y": [1.0, 2.0, np.nan]})
    peers = pd.DataFrame({"cds": ["a", "a", "b"], "peer_cds": ["b", "c", "a"]})
    e = rg.expected_from_peers(df, peers, "y", min_peers=2)
    assert e.isna().all()                      # a has only 1 peer with an outcome, b has 1
    e1 = rg.expected_from_peers(df, peers, "y", min_peers=1)
    assert e1.tolist()[:2] == [2.0, 1.0] and np.isnan(e1.iloc[2])


def two_span_matrix(seed=2):
    """Same grade level, two grade spans with IDENTICAL feature distributions."""
    rng = np.random.default_rng(seed)
    rows = []
    for span, n in [("K-5", 40), ("K-6", 40), ("K-4", 3)]:
        for i in range(n):
            r = {"cds": f"{span}-{i:03d}", "grade_level": "Elementary", "age_group": span}
            r.update({f: rng.normal(0, 1) for f in cm.FEATURES})
            rows.append(r)
    return pd.DataFrame(rows)


def test_schools_only_matched_within_same_grade_span():
    m = two_span_matrix()
    peers = peer_sets(m, n_peers=10)
    span = m.set_index("cds")["age_group"]
    assert (peers["cds"].map(span) == peers["peer_cds"].map(span)).all()
    labels, _ = cl.assign_clusters(m)
    lab = labels.set_index("cds")["cluster"]
    for c in lab.dropna().unique():                      # no cluster mixes spans
        assert span[lab[lab == c].index].nunique() == 1


def test_span_with_too_few_schools_gets_no_peers_or_cluster():
    m = two_span_matrix()
    peers = peer_sets(m)
    assert not peers["cds"].str.startswith("K-4").any()
    assert not peers["peer_cds"].str.startswith("K-4").any()
    labels, _ = cl.assign_clusters(m)
    assert labels.set_index("cds").loc[[c for c in m.cds if c.startswith("K-4")], "cluster"].isna().all()


@pytest.mark.parametrize("raw,expected", [("K-6", "K-6"), ("tk-5", "K-5"), (" 7 - 8", "7-8"),
                                          ("Ungraded", None), (None, None), ("K", None)])
def test_normalize_span(raw, expected):
    assert cm.normalize_span(raw) == expected


def test_flag_outliers_is_robust_and_group_aware():
    gap = pd.Series([0.1, -0.2, 0.0, 0.3, -0.1, 0.2, 40.0,       # group a: one extreme
                     5.0, 5.1, 4.9, 5.2, 5.0])                    # group b: tight, no outlier
    by = pd.Series(list("aaaaaaa") + list("bbbbb"))
    flag = rg.flag_outliers(gap, by, z=4)
    assert flag.tolist() == [False] * 6 + [True] + [False] * 5


def test_outlier_is_removed_from_neighbours_benchmark():
    cds = [f"s{i}" for i in range(8)]
    df = pd.DataFrame({"cds": cds, "grade_level": "Elementary",
                       "y": [10.0, 10.2, 9.8, 10.1, 9.9, 10.0, 10.3, 90.0]})
    peers = pd.DataFrame([(c, p) for c in cds for p in cds if p != c], columns=["cds", "peer_cds"])
    exp, flagged = rg.expected_without_outliers(df, peers, "y", z=4)
    assert flagged.tolist() == [False] * 7 + [True]
    assert exp.iloc[0] == pytest.approx(10.05, abs=0.1)         # not dragged up by the 90


def test_district_schools_never_get_charter_peers():
    m = matrix(n_per=30)
    rng = np.random.default_rng(5)
    m["charter"] = False
    # a few charters inside the elementary span, positioned right on top of district schools
    m.loc[m.index[:8], "charter"] = True
    peers = peer_sets(m, n_peers=10)
    is_charter = m.set_index("cds")["charter"]
    district = peers[~peers["cds"].map(is_charter)]
    assert len(district) > 0
    assert not district["peer_cds"].map(is_charter).any()
    # charters are still compared (with all schools in their span, charters included)
    assert peers["cds"].map(is_charter).any()
    assert (peers["cds"] != peers["peer_cds"]).all()


def test_mahalanobis_whitens_correlated_features_and_keeps_rules():
    m = matrix(n_per=30)
    rng = np.random.default_rng(3)
    base = rng.normal(size=len(m))
    for f in cm.FEATURES[:4]:                    # four nearly identical measures
        m[f] = base + rng.normal(scale=0.1, size=len(m))
    raw = np.corrcoef(cl.scale_within_level(m, cm.FEATURES).fillna(0).to_numpy().T)
    assert raw[0, 1] > 0.95                                   # the four are near-duplicates
    W = cl.mahalanobis_scaled(m)
    corr = np.corrcoef(W.to_numpy().T)
    assert corr[0, 1] < 0.6 and np.abs(corr[:4, :4] - np.eye(4)).max() < 0.6   # shrinkage leaves some
    peers = peer_sets(m, n_peers=5, metric="mahalanobis")
    lvl = m.set_index("cds")["age_group"]
    assert (peers["cds"].map(lvl) == peers["peer_cds"].map(lvl)).all()
    assert (peers["cds"] != peers["peer_cds"]).all()
    with pytest.raises(ValueError):
        peer_sets(m, metric="cosine")


def test_hybrid_keeps_equal_group_shares_and_whitens_within_groups():
    m = matrix(n_per=300)        # enough schools that shrinkage is negligible, as in the real data
    rng = np.random.default_rng(4)
    base = rng.normal(size=len(m))
    for f in cm.FEATURE_GROUPS["community"][:3]:          # three near-duplicate community measures
        m[f] = base + rng.normal(scale=0.1, size=len(m))
    H = cl.hybrid_scaled(m)
    # each group's whitened dimensions carry (about) an equal share of the total variance
    share = {g: float((H[fs] ** 2).to_numpy().sum()) for g, fs in cm.FEATURE_GROUPS.items()}
    tot = sum(share.values())
    assert all(abs(v / tot - 1 / 3) < 0.05 for v in share.values())
    raw = np.corrcoef(cl.scale_within_level(m, cm.FEATURE_GROUPS["community"]).fillna(0).to_numpy().T)
    out = np.corrcoef(H[cm.FEATURE_GROUPS["community"]].to_numpy().T)
    assert raw[0, 1] > 0.95 and out[0, 1] < 0.6
    peers = peer_sets(m, n_peers=5, metric="hybrid")
    assert (peers["cds"] != peers["peer_cds"]).all()


def test_suspension_loader_filters_and_flags_suppression():
    import pandas as pd
    from slschools.acquire import suspension as su
    raw = pd.DataFrame({
        "academic_year": ["2025-26"] * 4, "level": ["S", "S", "S", "D"],
        "county_code": ["30"] * 4, "district_code": ["10017"] * 4,
        "school_code": ["0000001", "0000002", "0000001", ""],
        "district": ["D"] * 4, "school": ["A", "B", "A", ""], "charter": ["N", "Y", "N", "All"],
        "reporting_category": ["TA", "TA", "RB", "TA"],
        "cumulative_enrollment": ["500", "80", "50", "900"],
        "suspended_count": ["10", "*", "5", "30"], "suspension_rate": ["2.0", "*", "10.0", "3.3"],
    })
    out = su.clean(raw)
    assert list(out["school"]) == ["A", "B"]                     # school level, all students only
    assert out["cds"].str.len().eq(14).all()
    assert out.set_index("school")["suspension_suppressed"].to_dict() == {"A": False, "B": True}
    assert out.loc[out["school"] == "B", "suspension_rate"].isna().all()


def test_caaspp_loader_keeps_all_students_ela_school_rows():
    import pandas as pd
    from slschools.acquire import caaspp
    raw = pd.DataFrame({
        "county_code": ["30"] * 5, "district_code": ["10017"] * 5, "district": ["D"] * 5,
        "school_code": ["0000001", "0000001", "0000001", "0000002", "0000000"],
        "school": ["A", "A", "A", "B", "D"], "type_id": ["7", "7", "7", "7", "5"],
        "test_id": ["1", "2", "1", "1", "1"], "group_id": ["1", "1", "31", "1", "1"],
        "grade": ["13"] * 5, "tested": ["200", "200", "100", "40", "900"],
        "met_count": ["100", "90", "30", "*", "400"], "met_rate": ["50.00", "45.00", "30.00", "*", "44.4"],
    })
    out = caaspp.clean(raw)
    assert list(out["school"]) == ["A", "B"]                 # school rows, ELA, all students, all grades
    assert out.set_index("school")["ela_suppressed"].to_dict() == {"A": False, "B": True}
    assert out.loc[out["school"] == "A", "ela_met_rate"].iloc[0] == 50.0


def test_caaspp_loader_selects_math_with_prefix():
    import pandas as pd
    from slschools.acquire import caaspp
    raw = pd.DataFrame({
        "county_code": ["30"] * 2, "district_code": ["10017"] * 2, "district": ["D"] * 2,
        "school_code": ["0000001"] * 2, "school": ["A"] * 2, "type_id": ["7"] * 2,
        "test_id": ["1", "2"], "group_id": ["1"] * 2, "grade": ["13"] * 2, "tested": ["200"] * 2,
        "met_count": ["100", "60"], "met_rate": ["50.00", "30.00"],
    }).rename(columns={"met_rate": "ela_met_rate"})
    raw = raw.rename(columns={"ela_met_rate": "met_rate"})
    out = caaspp.clean(raw, test_id=caaspp.MATH, prefix="math")
    assert out["math_met_rate"].iloc[0] == 30.0 and "math_suppressed" in out
