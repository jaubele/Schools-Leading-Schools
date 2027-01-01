"""
Nearest-neighbour peer sets: each school's N closest schools in context space.

Unlike hard clusters, every school sits at the centre of its own peer set, so there is
no boundary effect. Uses the same weighted, within-level scaled features as cluster.py,
and only compares schools serving the same grade span (age_group). District-run schools
are never compared with charter schools (see peer_sets).
"""

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from slschools.features.context_matrix import FEATURE_GROUPS
from slschools.match.cluster import (MIN_GROUP_SIZE, hybrid_scaled, mahalanobis_scaled,
                                     weighted_scaled)


def _neighbors(Z: pd.DataFrame, matrix: pd.DataFrame, pool: pd.Index, queries: pd.Index,
               n_peers: int, rows: list) -> None:
    """Append (cds, peer_cds, rank, distance) for each query school, drawing peers from pool."""
    k = min(n_peers, len(pool) - 1)
    if k < 1:
        return
    nn = NearestNeighbors(n_neighbors=min(k + 1, len(pool))).fit(Z.loc[pool].to_numpy())
    dist, ind = nn.kneighbors(Z.loc[queries].to_numpy())
    pool_cds = matrix.loc[pool, "cds"].to_numpy()
    for q, d_row, i_row in zip(queries, dist, ind):
        me = matrix.at[q, "cds"]
        keep = [(pool_cds[j], float(d)) for d, j in zip(d_row, i_row) if pool_cds[j] != me][:k]
        rows.extend((me, c, r, d) for r, (c, d) in enumerate(keep, start=1))


def peer_sets(matrix: pd.DataFrame, n_peers: int = 15,
              groups: dict[str, list[str]] = FEATURE_GROUPS,
              metric: str = "euclidean") -> pd.DataFrame:
    """Long table: cds, peer_cds, rank (1 = closest), distance. Self is excluded.

    Peers must serve the same grade span. District-run (non-charter) schools are compared
    ONLY with other district-run schools. Charter schools are compared with every school in
    their span, because there are too few charters in most spans to compare among themselves.
    A school needs at least MIN_GROUP_SIZE schools in its comparison pool (itself included).
    """
    scalers = {"euclidean": weighted_scaled,       # group-weighted z-scores (the default)
               "mahalanobis": mahalanobis_scaled,  # all measures whitened together
               "hybrid": hybrid_scaled}            # whitened within each group, equal group weight
    if metric not in scalers:
        raise ValueError(f"metric must be one of {sorted(scalers)}")
    Z = scalers[metric](matrix, groups)
    charter = matrix["charter"].fillna(False).astype(bool) if "charter" in matrix else \
        pd.Series(False, index=matrix.index)
    rows: list = []
    for age, idx in matrix.dropna(subset=["age_group"]).groupby("age_group").groups.items():
        idx = pd.Index(idx)
        district_run = idx[~charter.loc[idx].to_numpy()]
        charters = idx[charter.loc[idx].to_numpy()]
        if len(district_run) >= MIN_GROUP_SIZE:
            _neighbors(Z, matrix, district_run, district_run, n_peers, rows)
        if len(charters) and len(idx) >= MIN_GROUP_SIZE:
            _neighbors(Z, matrix, idx, charters, n_peers, rows)
    return pd.DataFrame(rows, columns=["cds", "peer_cds", "rank", "distance"])
