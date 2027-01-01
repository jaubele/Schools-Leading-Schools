"""Step 15: compare group-weighted Euclidean distance with Mahalanobis distance for peer matching.

Read-only: writes nothing to data/processed. Reports (1) how well each predicts absenteeism on a
common set of schools, (2) how different the peer lists and the gaps are, (3) how the conclusions
(clear gaps) change, and (4) what each metric implicitly does to the weight of each measure.
"""

import numpy as np
import pandas as pd

from slschools import config
from slschools.analysis import rank_gaps as rg
from slschools.analysis.significance import test_gaps
from slschools.features import context_matrix as cm
from slschools.match.cluster import feature_weights
from slschools.match.neighbors import peer_sets

OUT = "chronic_absent_rate"
M = ("euclidean", "mahalanobis")


def main() -> None:
    P = config.PROCESSED
    m = pd.read_parquet(P / "context_matrix.parquet")
    out = pd.read_parquet(P / "outcome_absenteeism.parquet")[["cds", OUT, "eligible_enrollment"]]
    df = m[["cds", "school", "district", "charter", "grade_level", "grade_span", "age_group",
            "city"]].merge(out, on="cds", how="left")

    res = {}
    for metric in M:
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
    print(f"1. Prediction of chronic absence (n={int(ok.sum())} schools with peers under both metrics;"
          f" {int(flag_any.sum())} flagged in either)")
    tab = pd.DataFrame({k: rg.score(clean[OUT][ok], r["exp"][ok], base[ok]) for k, r in res.items()}).T
    print(tab.round(3).to_string())
    print("   peer coverage:", {k: int(r["peers"]["cds"].nunique()) for k, r in res.items()})

    pe = {k: r["peers"].groupby("cds")["peer_cds"].apply(set) for k, r in res.items()}
    common = pe["euclidean"].index.intersection(pe["mahalanobis"].index)
    kept = np.mean([len(pe["euclidean"][c] & pe["mahalanobis"][c]) / len(pe["euclidean"][c]) for c in common])
    same1 = np.mean([bool(pe["euclidean"][c] & pe["mahalanobis"][c]) and
                     (pe["euclidean"][c] == pe["mahalanobis"][c]) for c in common])
    dist = df.set_index("cds")["district"]
    sd = {k: (r["peers"]["cds"].map(dist) == r["peers"]["peer_cds"].map(dist)).mean() for k, r in res.items()}
    print(f"\n2. Peer lists: on average {kept:.0%} of a school's Euclidean peers are also Mahalanobis peers; "
          f"{same1:.0%} of schools have identical lists.")
    print("   share of peers in the same district:", {k: f"{v:.0%}" for k, v in sd.items()})

    g = {k: (clean[OUT] - r["exp"]) for k, r in res.items()}
    both = ok
    print(f"   correlation of gaps across metrics: {np.corrcoef(g['euclidean'][both], g['mahalanobis'][both])[0, 1]:.3f}")
    print("\n3. Clear gaps (real at FDR 10% and >= 1 tau):")
    lab = {}
    for k, r in res.items():
        lab[k] = r["sig"]["direction"].where(r["sig"]["direction"] != "none", "-")
        d = r["sig"]["direction"].value_counts()
        print(f"   {k:12s} tau={r['tau']:.2f} pts  better={d.get('better than peers', 0)}  "
              f"behind={d.get('behind peers', 0)}")
    e, mh = lab["euclidean"], lab["mahalanobis"]
    flagged_e = e != "-"
    agree = (e == mh) & flagged_e
    print(f"   of {int(flagged_e.sum())} Euclidean clear gaps, {int(agree.sum())} are also clear in the same direction "
          f"under Mahalanobis; {int((flagged_e & (mh == '-')).sum())} drop out, {int((mh != '-').sum() - agree.sum())} new ones appear.")
    chg = df.assign(e_gap=res["euclidean"]["sig"]["gap_pp"], m_gap=res["mahalanobis"]["sig"]["gap_pp"])[flagged_e & (mh == "-")]
    print("   largest Euclidean clear gaps that drop out:")
    print(chg.assign(diff=(chg.e_gap - chg.m_gap)).sort_values("e_gap", key=abs, ascending=False)
          [["school", "district", "grade_span", "e_gap", "m_gap"]].head(6).round(1).to_string(index=False))

    print("\n4. Implicit weight of each measure (share of total; Euclidean = equal weight per group, "
          "Mahalanobis = diagonal of the inverse covariance):")
    z = cm.scale_within_level(m, cm.FEATURES).fillna(0.0)
    from sklearn.covariance import LedoitWolf
    prec = np.diag(LedoitWolf().fit(z.to_numpy()).precision_)
    w = pd.DataFrame({"euclidean": feature_weights().reindex(cm.FEATURES).to_numpy(),
                      "mahalanobis": prec / prec.sum()}, index=cm.FEATURES)
    grp = {f: g for g, fs in cm.FEATURE_GROUPS.items() for f in fs}
    print((w.assign(group=w.index.map(grp)) * 1).round(3).to_string() if False else
          w.round(3).assign(group=w.index.map(grp)).to_string())
    print(w.groupby(w.index.map(grp)).sum().round(2).to_string())


if __name__ == "__main__":
    main()
