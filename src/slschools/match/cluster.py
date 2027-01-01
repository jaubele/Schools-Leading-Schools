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
from sklearn.covariance import LedoitWolf
from sklearn.metrics import silhouette_score

from slschools.features.context_matrix import FEATURE_GROUPS, scale_within_level

MIN_SCHOOLS_TO_CLUSTER = 20      # a grade span with fewer schools becomes one group, not split
MIN_GROUP_SIZE = 6               # a grade span with fewer schools has no usable peers at all


def feature_weights(groups: dict[str, list[str]] = FEATURE_GROUPS) -> pd.Series:
    """Per-feature weights: equal total weight per group, split evenly within it."""
    g = len(groups)
    return pd.Series({f: 1.0 / g / len(fs) for fs in groups.values() for f in fs})


def weighted_scaled(matrix: pd.DataFrame, groups: dict[str, list[str]] = FEATURE_GROUPS):
    """Within-level z-scores scaled by sqrt(weight). Constant-in-level features become 0."""
    w = feature_weights(groups)
    z = scale_within_level(matrix, list(w.index)).fillna(0.0)
    return z * np.sqrt(w)


def mahalanobis_scaled(matrix: pd.DataFrame, groups: dict[str, list[str]] = FEATURE_GROUPS):
    """Whiten the within-level z-scores so plain Euclidean distance on the result IS Mahalanobis
    distance. The covariance is pooled over all schools (the z-scores are already centred within
    grade level) and shrunk toward a diagonal (Ledoit-Wolf) so it stays well conditioned.

    Unlike weighted_scaled(), there are NO group weights: correlated measures (income,
    education, low-income share) are automatically down-weighted, and weight shifts to
    the directions in which schools genuinely differ from each other.
    """
    feats = [f for fs in groups.values() for f in fs]
    z = scale_within_level(matrix, feats).fillna(0.0)
    cov = LedoitWolf().fit(z.to_numpy()).covariance_
    vals, vecs = np.linalg.eigh(cov)
    inv_sqrt = vecs @ np.diag(1.0 / np.sqrt(vals)) @ vecs.T
    return pd.DataFrame(z.to_numpy() @ inv_sqrt, index=z.index, columns=feats)


def _whiten(z: np.ndarray) -> np.ndarray:
    cov = LedoitWolf().fit(z).covariance_
    vals, vecs = np.linalg.eigh(cov)
    return z @ (vecs @ np.diag(1.0 / np.sqrt(vals)) @ vecs.T)


def hybrid_scaled(matrix: pd.DataFrame, groups: dict[str, list[str]] = FEATURE_GROUPS):
    """Mahalanobis WITHIN each feature group, then equal weight per group.

    Overlap among correlated measures inside a group (income, education, health in the
    community group) is removed by whitening that group's z-scores. Each whitened dimension is
    then weighted 1 / (number of groups x dimensions in the group), so every group still
    contributes one equal share of the distance, as in the Euclidean design.
    """
    parts = []
    for fs in groups.values():
        z = scale_within_level(matrix, fs).fillna(0.0)
        w = _whiten(z.to_numpy()) * np.sqrt(1.0 / len(groups) / len(fs))
        parts.append(pd.DataFrame(w, index=z.index, columns=fs))
    return pd.concat(parts, axis=1)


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
    """Cluster WITHIN each grade span (age_group), so a cluster never mixes age ranges.

    Features are z-scored within grade level (a common scale), then each age group is
    clustered separately. Candidate k runs from 2 to n // target_size; an age group below
    MIN_SCHOOLS_TO_CLUSTER is one group; below MIN_GROUP_SIZE its schools get no cluster
    (cluster is NaN: they have too few same-age schools to be compared).

    Returns (labels DataFrame with cds + cluster, k profile per age group).
    """
    Z = weighted_scaled(matrix, groups)
    labels = pd.Series(np.nan, index=matrix.index, dtype="object")
    profiles = {}
    for age, idx in matrix.dropna(subset=["age_group"]).groupby("age_group").groups.items():
        n = len(idx)
        if n < MIN_GROUP_SIZE:
            continue
        if n < MIN_SCHOOLS_TO_CLUSTER:
            lab = np.zeros(n, dtype=int)
        else:
            X = Z.loc[idx].to_numpy()
            prof = k_profile(X, range(2, max(2, n // target_size) + 1), min_size)
            profiles[age] = prof
            lab = ward_labels(X, choose_k(prof))
        labels.loc[idx] = [f"{age}-{c + 1:02d}" for c in lab]
    return pd.DataFrame({"cds": matrix["cds"], "cluster": labels}), profiles
