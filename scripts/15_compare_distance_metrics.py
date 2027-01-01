"""Step 15: compare distance metrics for peer matching (read-only; writes nothing).

  euclidean    group-weighted z-scores (the default)
  mahalanobis  all 16 measures whitened together, no group weights
  hybrid       whitened WITHIN each group, then equal weight per group

Reports (1) how well each predicts absenteeism on a common set of schools, (2) how different the
peer lists and gaps are from the default, (3) how the clear-gap conclusions change, and (4) how much
each feature group contributes to the distance between actual peers.
"""

import numpy as np
import pandas as pd

from slschools import config
from slschools.analysis import rank_gaps as rg
from slschools.analysis.significance import test_gaps
from slschools.features import context_matrix as cm
from slschools.match.neighbors import peer_sets

OUT = "chronic_absent_rate"
METRICS = ("euclidean", "mahalanobis", "hybrid")
BASE = "euclidean"


def main() -> None:
    P = config.PROCESSED
    m = pd.read_parquet(P / "context_matrix.parquet")
    out = pd.read_parquet(P / "outcome_absenteeism.parquet")[["cds", OUT, "eligible_enrollment"]]
    df = m[["cds", "school", "district", "charter", "grade_level", "grade_span", "age_group",
            "city"]].merge(out, on="cds", how="left")

    res = {}
    for metric in METRICS:
        peers = peer_sets(m, n_peers=15, metric=metric)
        exp, flagged = rg.expected_without_outliers(df, peers, OUT)
        gaps = rg.rank_gaps(df.assign(flagged=flagged), exp, OUT)
        sig, tau = test_gaps(gaps, peers)
        res[metric] = dict(peers=peers, exp=exp, flagged=flagged, sig=sig, tau=tau)

    flag_any = pd.concat([r["flagged"] for r in res.values()], axis=1).any(axis=1)
    clean = df.assign(**{OUT: df[OUT].mask(flag_any)})
    base = rg.level_baseline(clean, OUT)
    ok = clean[OUT].notna() & base.notna()
    for r in res.values():
        ok &= r["exp"].notna()
    print(f"1. Prediction of chronic absence (n={int(ok.sum())} schools with peers under every "
          f"metric; {int(flag_any.sum())} flagged under any)")
    tab = pd.DataFrame({k: rg.score(clean[OUT][ok], r["exp"][ok], base[ok]) for k, r in res.items()}).T
    print(tab.round(3).to_string())

    pe = {k: r["peers"].groupby("cds")["peer_cds"].apply(set) for k, r in res.items()}
    dist = df.set_index("cds")["district"]
    g = {k: clean[OUT] - r["exp"] for k, r in res.items()}
    print(f"\n2. Versus {BASE}:")
    for k in METRICS:
        if k == BASE:
            continue
        common = pe[BASE].index.intersection(pe[k].index)
        kept = np.mean([len(pe[BASE][c] & pe[k][c]) / len(pe[BASE][c]) for c in common])
        same = np.mean([pe[BASE][c] == pe[k][c] for c in common])
        print(f"   {k:12s} keeps {kept:.0%} of {BASE} peers on average; identical lists for {same:.0%} of "
              f"schools; gap correlation {np.corrcoef(g[BASE][ok], g[k][ok])[0, 1]:.3f}")
    sd = {k: (r["peers"]["cds"].map(dist) == r["peers"]["peer_cds"].map(dist)).mean() for k, r in res.items()}
    print("   share of peers in the same district:", {k: f"{v:.0%}" for k, v in sd.items()})

    print("\n3. Clear gaps (real at FDR 10% and >= 1 tau):")
    lab = {k: r["sig"]["direction"].where(r["sig"]["direction"] != "none", "-") for k, r in res.items()}
    for k, r in res.items():
        d = r["sig"]["direction"].value_counts()
        e, x = lab[BASE], lab[k]
        agree = int(((e == x) & (e != "-")).sum())
        print(f"   {k:12s} tau={r['tau']:.2f}  better={d.get('better than peers', 0):3d}  "
              f"behind={d.get('behind peers', 0):3d}  same school and direction as {BASE}: "
              f"{agree} of {int((e != '-').sum())}")

    print("\n4. Where the distance between actual peers comes from (share of squared distance by group;"
          "\n   Mahalanobis mixes all measures together, so it cannot be split by group):")
    from slschools.match.cluster import hybrid_scaled, weighted_scaled
    idx = m.set_index("cds").index
    for name, fn in (("euclidean", weighted_scaled), ("hybrid", hybrid_scaled)):
        Z = pd.DataFrame(fn(m).to_numpy(), index=idx, columns=cm.FEATURES)
        pr = res[name]["peers"]
        diff = Z.loc[pr["cds"]].to_numpy() - Z.loc[pr["peer_cds"]].to_numpy()
        sq = pd.DataFrame(diff ** 2, columns=cm.FEATURES)
        shares = {g_: float(sq[fs].to_numpy().sum()) for g_, fs in cm.FEATURE_GROUPS.items()}
        tot = sum(shares.values())
        print(f"   {name:10s}", {k: f"{v / tot:.0%}" for k, v in shares.items()})

if __name__ == "__main__":
    main()
