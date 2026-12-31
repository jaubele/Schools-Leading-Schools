"""Step 11: cluster schools and build nearest-neighbour peer sets (context only)."""

import pandas as pd

from slschools import config
from slschools.features import context_matrix as cm
from slschools.match.cluster import assign_clusters, feature_weights
from slschools.match.neighbors import peer_sets


def main() -> None:
    m = pd.read_parquet(config.PROCESSED / "context_matrix.parquet")
    print("Group weights:", {g: round(float(feature_weights().reindex(fs).sum()), 2)
                             for g, fs in cm.FEATURE_GROUPS.items()})
    labels, profiles = assign_clusters(m)
    for lvl, p in profiles.items():
        print(f"\n{lvl}: k profile\n{p.round(3).to_string(index=False)}")
    labels.to_parquet(config.PROCESSED / "clusters.parquet", index=False)
    print("\nCluster sizes:\n", labels["cluster"].value_counts().sort_index().to_string())

    peers = peer_sets(m, n_peers=15)
    peers.to_parquet(config.PROCESSED / "peers.parquet", index=False)
    print(f"\nPeer sets: {peers['cds'].nunique()} schools x up to 15 peers")


if __name__ == "__main__":
    main()
