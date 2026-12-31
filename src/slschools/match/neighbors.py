"""
Nearest-neighbour peer sets: each school's N closest schools in context space.

Unlike hard clusters, every school sits at the centre of its own peer set, so there is
no boundary effect. Uses the same weighted, within-level scaled features as cluster.py,
and only compares schools of the same grade level.
"""

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from slschools.features.context_matrix import FEATURE_GROUPS
from slschools.match.cluster import weighted_scaled


def peer_sets(matrix: pd.DataFrame, n_peers: int = 15,
              groups: dict[str, list[str]] = FEATURE_GROUPS) -> pd.DataFrame:
    """Long table: cds, peer_cds, rank (1 = closest), distance. Self is excluded."""
    Z = weighted_scaled(matrix, groups)
    rows = []
    for level, idx in matrix.groupby("grade_level").groups.items():
        k = min(n_peers, len(idx) - 1)
        if k < 1:
            continue
        X = Z.loc[idx].to_numpy()
        dist, ind = NearestNeighbors(n_neighbors=k + 1).fit(X).kneighbors(X)
        cds = matrix.loc[idx, "cds"].to_numpy()
        for i in range(len(idx)):
            keep = [j for j in range(k + 1) if ind[i, j] != i][:k]    # drop self
            for r, j in enumerate(keep, start=1):
                rows.append((cds[i], cds[ind[i, j]], r, float(dist[i, j])))
    return pd.DataFrame(rows, columns=["cds", "peer_cds", "rank", "distance"])
