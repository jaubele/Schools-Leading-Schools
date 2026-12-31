"""Step 12: do peer groups predict absenteeism? Rank schools against their peers."""

import pandas as pd

from slschools import config
from slschools.analysis import rank_gaps as rg

OUT = "chronic_absent_rate"


def main() -> None:
    P = config.PROCESSED
    matrix = pd.read_parquet(P / "context_matrix.parquet")
    clusters = pd.read_parquet(P / "clusters.parquet")
    peers = pd.read_parquet(P / "peers.parquet")
    outcome = pd.read_parquet(P / "outcome_absenteeism.parquet")[["cds", OUT, "eligible_enrollment"]]

    df = (matrix[["cds", "school", "district", "charter", "grade_level", "grade_span",
                  "age_group", "city"]]
          .merge(clusters, on="cds").merge(outcome, on="cds", how="left"))
    n_nopeer = int(df["cluster"].isna().sum())
    print(f"{len(df)} schools in matrix; {n_nopeer} have no same-grade-span peers "
          f"(too few schools with their span):")
    print(df[df["cluster"].isna()][["school", "district", "grade_span"]].to_string(index=False))

    # Outlier handling: flag, then recompute expectations without them.
    exp_nn, flagged = rg.expected_without_outliers(df, peers, OUT)
    clean = df.assign(**{OUT: df[OUT].mask(flagged)})
    exp_cl = rg.expected_from_clusters(clean, OUT)
    base = rg.level_baseline(clean, OUT)

    print(f"\nFlagged for review (gap extreme vs peers; not ranked): {int(flagged.sum())}")
    print(df.assign(expected=exp_nn)[flagged][["school", "district", "grade_span", OUT, "expected"]]
          .round(1).to_string(index=False))

    ok = clean[OUT].notna() & exp_nn.notna() & exp_cl.notna() & base.notna()
    print(f"\nHow well do peers predict absenteeism? (n={int(ok.sum())} schools; "
          f"baseline = average of schools with the same grade span)")
    res = pd.DataFrame({k: rg.score(clean[OUT][ok], v[ok], base[ok])
                        for k, v in {"clusters": exp_cl, "nearest_15": exp_nn}.items()}).T
    print(res.round(3).to_string())

    # Are peers in other districts? (A peer in your own district is easier to learn from,
    # but the point of the tool is to find ones elsewhere.)
    dist = df.set_index("cds")["district"]
    pe = peers.assign(same=lambda x: x["cds"].map(dist) == x["peer_cds"].map(dist))
    print(f"\nShare of nearest-15 peers in the SAME district: {pe['same'].mean():.0%}")

    ranked = rg.rank_gaps(df.assign(flagged=flagged), exp_nn, OUT)
    ranked.loc[ranked["flagged"], ["gap", "gap_pctile_in_level"]] = float("nan")
    ranked.to_parquet(P / "gaps_absenteeism.parquet", index=False)
    cols = ["school", "district", "grade_span", OUT, "expected", "gap"]
    r = ranked.dropna(subset=["gap"])
    print("\nBeating their peers most (lowest absenteeism relative to expected):")
    print(r.nsmallest(8, "gap")[cols].round(1).to_string(index=False))
    print("\nFurthest behind their peers:")
    print(r.nlargest(8, "gap")[cols].round(1).to_string(index=False))


if __name__ == "__main__":
    main()
