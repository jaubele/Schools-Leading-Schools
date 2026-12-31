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
            r = {"cds": f"{level[:2]}{i:03d}", "grade_level": level}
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
    assert lab[m.cds[m.grade_level == "Elementary"]].str.startswith("ELEM").all()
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
                       "cluster": "ELEM-01", "y": [1.0, 2, 3, 4, 5, 6, 100]})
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
