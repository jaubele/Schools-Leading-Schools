"""Step 12: do peer groups predict absenteeism? Then rank schools against their peers."""

import pandas as pd

from slschools import config
from slschools.analysis import rank_gaps as rg

OUT = "chronic_absent_rate"


def main() -> None:
    P, I = config.PROCESSED, config.INTERIM
    matrix = pd.read_parquet(P / "context_matrix.parquet")
    clusters = pd.read_parquet(P / "clusters.parquet")
    peers = pd.read_parquet(P / "peers.parquet")
    outcome = pd.read_parquet(P / "outcome_absenteeism.parquet")[
        ["cds", OUT, "eligible_enrollment"]]

    df = (matrix[["cds", "school", "district", "charter", "grade_level", "city"]]
          .merge(clusters, on="cds").merge(outcome, on="cds", how="left"))
    print(f"{df[OUT].notna().sum()} of {len(df)} matrix schools have a usable outcome")

    base = rg.level_baseline(df, OUT)
    exp = {"clusters": rg.expected_from_clusters(df, OUT),
           "nearest_15": rg.expected_from_peers(df, peers, OUT)}
    res = pd.DataFrame({k: rg.score(df[OUT], v, base) for k, v in exp.items()}).T
    print("\nHow well do peers predict absenteeism? (vs knowing only the grade level)")
    print(res.round(3).to_string())

    ranked = rg.rank_gaps(df, exp["nearest_15"], OUT)
    ranked.to_parquet(P / "gaps_absenteeism.parquet", index=False)
    cols = ["school", "district", "grade_level", OUT, "expected", "gap"]
    r = ranked.dropna(subset=["gap"])
    print("\nBeating their peers most (lowest absenteeism relative to expected):")
    print(r.nsmallest(8, "gap")[cols].round(1).to_string(index=False))
    print("\nFurthest behind their peers:")
    print(r.nlargest(8, "gap")[cols].round(1).to_string(index=False))


if __name__ == "__main__":
    main()
