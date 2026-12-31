"""
Compare each school's outcome to what its peers achieve; rank the gaps.

expected = mean outcome of the school's peers (leaving the school itself out)
gap      = actual - expected    (for absenteeism, NEGATIVE = better than peers)

Two peer definitions are supported: hard clusters and nearest-neighbour sets. A grade-level
average is the baseline: a peer method is only worth using if it predicts outcomes better
than just knowing a school's grade level.

Note the circularity risk: judging peer methods by how well they predict the outcome is
legitimate for choosing BETWEEN methods, but the outcome must never enter the matching.
"""

import numpy as np
import pandas as pd


def level_baseline(df: pd.DataFrame, outcome: str, by: str = "age_group") -> pd.Series:
    """Leave-one-out mean of the outcome across schools serving the same grade span.

    This is the bar a peer method must beat: matching on age range alone already helps,
    so the peer methods have to add something beyond it.
    """
    g = df.groupby(by)[outcome]
    n, tot = g.transform("count"), g.transform("sum")
    return (tot - df[outcome]) / (n - 1)


def expected_from_clusters(df: pd.DataFrame, outcome: str, min_peers: int = 5) -> pd.Series:
    """Leave-one-out mean of the outcome within the school's cluster."""
    g = df.groupby("cluster")[outcome]
    n, tot = g.transform("count"), g.transform("sum")
    exp = (tot - df[outcome]) / (n - 1)
    return exp.where(n - 1 >= min_peers)


def expected_from_peers(df: pd.DataFrame, peers: pd.DataFrame, outcome: str,
                        min_peers: int = 5) -> pd.Series:
    """Mean outcome of each school's nearest neighbours that have an outcome value."""
    val = df.set_index("cds")[outcome]
    p = peers.assign(peer_val=peers["peer_cds"].map(val)).dropna(subset=["peer_val"])
    agg = p.groupby("cds")["peer_val"].agg(["mean", "count"])
    exp = agg["mean"].where(agg["count"] >= min_peers)
    return df["cds"].map(exp)


def score(actual: pd.Series, expected: pd.Series, baseline: pd.Series) -> dict:
    """How much better than the grade-level baseline does `expected` predict `actual`?"""
    ok = actual.notna() & expected.notna() & baseline.notna()
    a, e, b = actual[ok], expected[ok], baseline[ok]
    sse_m, sse_b = ((a - e) ** 2).sum(), ((a - b) ** 2).sum()
    return {"n": int(ok.sum()),
            "corr": float(np.corrcoef(a, e)[0, 1]),
            "mae": float((a - e).abs().mean()),
            "mae_baseline": float((a - b).abs().mean()),
            "improvement_vs_level_mean": float(1 - sse_m / sse_b)}


def rank_gaps(df: pd.DataFrame, expected: pd.Series, outcome: str) -> pd.DataFrame:
    """Add expected, gap and the gap's percentile within grade level (0 = best vs peers
    when lower outcome is better)."""
    out = df.assign(expected=expected, gap=df[outcome] - expected)
    out["gap_pctile_in_level"] = out.groupby("grade_level")["gap"].rank(pct=True)
    return out


def flag_outliers(gap: pd.Series, by: pd.Series, z: float = 4.0) -> pd.Series:
    """True where a school's gap is extreme relative to its group (robust z using the
    median and MAD, so the outliers themselves do not hide each other)."""
    med = gap.groupby(by).transform("median")
    mad = (gap - med).abs().groupby(by).transform("median") * 1.4826
    return ((gap - med) / mad.replace(0, np.nan)).abs().gt(z).fillna(False)


def expected_without_outliers(df: pd.DataFrame, peers: pd.DataFrame, outcome: str,
                              z: float = 4.0, by: str = "grade_level"):
    """Two-pass expected outcome.

    Pass 1 finds schools whose gap vs their peers is extreme. Pass 2 recomputes every
    school's expectation with those schools REMOVED FROM THE PEER AVERAGES, so one
    anomalous school (e.g. a credit-recovery programme) cannot distort its neighbours'
    benchmarks. Flagged schools are not ranked; they are listed for human review.
    Matching itself never sees outcomes; only the reference values are cleaned.

    Returns (expected, flagged).
    """
    gap1 = df[outcome] - expected_from_peers(df, peers, outcome)
    flagged = flag_outliers(gap1, df[by], z)
    cleaned = df.assign(**{outcome: df[outcome].mask(flagged)})
    expected = expected_from_peers(cleaned, peers, outcome)
    return expected, flagged
