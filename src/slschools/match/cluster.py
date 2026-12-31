"""
Peer groups: cluster schools on CONTEXT only, separately within each grade level.

Method: Ward hierarchical clustering (deterministic: no random seed to tune) on
within-level z-scored features, weighted so each feature GROUP carries equal total
weight. Without group weights the socioeconomic variables, which are numerous and
correlated, would swamp resources and staffing.

Weighting: a group with k features gets per-feature weight (1/G)/k, applied as
sqrt(weight) to the z-scores, so squared Euclidean distance (what Ward uses) splits
equally across groups.
"""

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score

from slschools.features.context_matrix import FEATURE_GROUPS, scale_within_level

MIN_SCHOOLS_TO_CLUSTER = 20      # smaller grade levels become one group, not clustered
LEVEL_CODE = {
    "Elementary": "ELEM",
    "Intermediate/Middle/Junior High": "MID",
    "High School": "HIGH",
    "Elementary-High Combination": "COMBO",
}


def feature_weights(groups: dict[str, list[str]] = FEATURE_GROUPS) -> pd.Series:
    """Per-feature weights: equal total weight per group, split evenly within it."""
    g = len(groups)
    return pd.Series({f: 1.0 / g / len(fs) for fs in groups.values() for f in fs})


def weighted_scaled(matrix: pd.DataFrame, groups: dict[str, list[str]] = FEATURE_GROUPS):
    """Within-level z-scores scaled by sqrt(weight). Constant-in-level features become 0."""
    w = feature_weights(groups)
    z = scale_within_level(matrix, list(w.index)).fillna(0.0)
    return z * np.sqrt(w)


def ward_labels(X: np.ndarray, k: int) -> np.ndarray:
    return AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X)


def k_profile(X: np.ndarray, ks, min_size: int) -> pd.DataFrame:
    """Silhouette and smallest-cluster size for each candidate k."""
    rows = []
    for k in ks:
        lab = ward_labels(X, k)
        rows.append({"k": k, "silhouette": silhouette_score(X, lab),
                     "min_size": int(np.bincount(lab).min())})
    out = pd.DataFrame(rows)
    out["ok"] = out["min_size"] >= min_size
    return out


def choose_k(profile: pd.DataFrame) -> int:
    """Largest k whose smallest cluster still has enough schools.

    Silhouette is reported but NOT used to pick k: on this data it is low everywhere
    (schools form a continuum) and always favours k=2, which gives useless groups of
    hundreds. We want groups small enough to be genuine peers, so we take the finest
    split that does not create tiny clusters.
    """
    ok = profile[profile["ok"]]
    return int(ok["k"].max()) if not ok.empty else int(profile["k"].min())


def assign_clusters(matrix: pd.DataFrame, min_size: int = 8, target_size: int = 20,
                    groups: dict[str, list[str]] = FEATURE_GROUPS):
    """Cluster each grade level separately. Returns (labels DataFrame, k profile per level).

    Candidate k runs from 2 to n // target_size; levels with fewer than
    MIN_SCHOOLS_TO_CLUSTER schools become a single group (too few to split).
    """
    Z = weighted_scaled(matrix, groups)
    out, profiles = [], {}
    for level, idx in matrix.groupby("grade_level").groups.items():
        n = len(idx)
        if n < MIN_SCHOOLS_TO_CLUSTER:
            lab = np.zeros(n, dtype=int)
        else:
            X = Z.loc[idx].to_numpy()
            prof = k_profile(X, range(2, max(2, n // target_size) + 1), min_size)
            profiles[level] = prof
            lab = ward_labels(X, choose_k(prof))
        short = LEVEL_CODE.get(level, level.upper().replace(" ", "_"))
        ids = [f"{short}-{c + 1:02d}" for c in lab]
        out.append(pd.DataFrame({"cds": matrix.loc[idx, "cds"].to_numpy(), "cluster": ids},
                                index=idx))
    return pd.concat(out).loc[matrix.index], profiles
