import numpy as np
import pandas as pd
import pytest

from slschools.analysis import significance as sg


def test_bh_fdr_matches_known_values_and_keeps_nan():
    p = pd.Series([0.01, 0.04, 0.03, 0.005, np.nan])
    q = sg.bh_fdr(p)
    # sorted: .005,.01,.03,.04 -> adj = .02,.02,.04,.04
    assert q.iloc[3] == pytest.approx(0.02) and q.iloc[0] == pytest.approx(0.02)
    assert q.iloc[2] == pytest.approx(0.04) and q.iloc[1] == pytest.approx(0.04)
    assert np.isnan(q.iloc[4])
    assert (q.dropna() >= p.dropna()).all()


def test_sampling_var_shrinks_with_n_and_is_positive_at_zero():
    small = sg.sampling_var(pd.Series([10.0]), pd.Series([100.0]))[0]
    big = sg.sampling_var(pd.Series([10.0]), pd.Series([1000.0]))[0]
    assert small > big > 0
    assert sg.sampling_var(pd.Series([0.0]), pd.Series([200.0]))[0] > 0


def test_tau2_recovers_known_heterogeneity():
    rng = np.random.default_rng(0)
    n_s, tau, n_pupils, m = 4000, 0.04, 400, 15
    true = np.clip(0.12 + rng.normal(0, tau, n_s), 0.001, 0.99)  # unexplained school differences
    obs = rng.binomial(n_pupils, true) / n_pupils
    v_i = pd.Series(obs * (1 - obs) / n_pupils)
    gap = pd.Series(obs - 0.12)                                 # expected known exactly here
    tau2 = sg.estimate_tau2(gap, v_i, pd.Series(0.0, index=gap.index), pd.Series(1e9, index=gap.index))
    assert np.sqrt(tau2) == pytest.approx(tau, rel=0.1)


def make(n_peers=12, gap_pts=0.0, n_target=500):
    """One target school plus n_peers peers, all at a 12% rate with 500 students."""
    cds = ["t"] + [f"p{i}" for i in range(n_peers)]
    df = pd.DataFrame({"cds": cds, "chronic_absent_rate": [12.0 + gap_pts] + [12.0] * n_peers,
                       "eligible_enrollment": [float(n_target)] + [500.0] * n_peers,
                       "expected": [12.0] * len(cds), "flagged": False})
    peers = pd.DataFrame([("t", c) for c in cds[1:]], columns=["cds", "peer_cds"])
    return df, peers


def test_requires_enough_peers_and_never_tests_flagged():
    df, peers = make(n_peers=3)
    res, _ = sg.test_gaps(df, peers, min_peers=5)
    assert res.loc[0, "tier"] == "not tested"
    df, peers = make(n_peers=12, gap_pts=10)
    df.loc[0, "flagged"] = True
    res, _ = sg.test_gaps(df, peers)
    assert res.loc[0, "tier"] == "not tested"


def test_bigger_gap_is_clearer_and_small_gap_is_not():
    # With peers identical, tau is estimated at 0 from the peers' own zero gaps, so the test
    # reduces to sampling noise: a 10-point gap is clear, a 0.5-point gap is not.
    big, peers = make(gap_pts=-10)
    small, _ = make(gap_pts=-0.5)
    r_big, _ = sg.test_gaps(big, peers, practical_mult=0.0)
    r_small, _ = sg.test_gaps(small, peers, practical_mult=0.0)
    assert r_big.loc[0, "direction"] == "better than peers"
    assert r_small.loc[0, "direction"] == "none"
    assert r_big.loc[0, "z_sampling"] < r_small.loc[0, "z_sampling"] < 1


def test_practical_multiple_makes_the_list_shorter():
    rng = np.random.default_rng(1)
    n = 300
    cds = [f"s{i}" for i in range(n)]
    rate = 12 + rng.normal(0, 4, n)
    df = pd.DataFrame({"cds": cds, "chronic_absent_rate": rate, "eligible_enrollment": 500.0,
                       "expected": 12.0, "flagged": False})
    peers = pd.DataFrame([(c, cds[(i + k) % n]) for i, c in enumerate(cds) for k in range(1, 8)],
                         columns=["cds", "peer_cds"])
    counts = []
    for k in (0.5, 1.0, 2.0):
        r, tau = sg.test_gaps(df, peers, practical_mult=k)
        counts.append(int((r["direction"] != "none").sum()))
    assert counts[0] >= counts[1] >= counts[2] and counts[0] > counts[2]
