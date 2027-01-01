"""Step 16: suspension outcome -> peer gaps and significance (reuses the existing peer lists).

Peers are chosen from context only, so the same peers serve every outcome. This script writes
data/processed/gaps_suspension.parquet (same layout as gaps_significance.parquet, with
`suspension_rate` and `cumulative_enrollment`).
"""

import pandas as pd

from slschools import config
from slschools.analysis import rank_gaps as rg
from slschools.analysis.significance import FDR, test_gaps

OUT, N = "suspension_rate", "cumulative_enrollment"
MIN_ENROLLMENT = 30


def main() -> None:
    P, I = config.PROCESSED, config.INTERIM
    matrix = pd.read_parquet(P / "context_matrix.parquet")
    peers = pd.read_parquet(P / "peers.parquet")
    su = pd.read_parquet(I / "suspension.parquet")[["cds", OUT, N, "suspension_suppressed"]]
    su = su[~su["suspension_suppressed"] & su[OUT].notna() & (su[N] >= MIN_ENROLLMENT)]

    df = matrix[["cds", "school", "district", "charter", "grade_level", "grade_span",
                 "age_group", "city"]].merge(su[["cds", OUT, N]], on="cds", how="left")
    print(f"{int(df[OUT].notna().sum())} of {len(df)} matched schools have a usable suspension rate")

    exp, flagged = rg.expected_without_outliers(df, peers, OUT)
    clean = df.assign(**{OUT: df[OUT].mask(flagged)})
    base = rg.level_baseline(clean, OUT)
    ok = clean[OUT].notna() & exp.notna() & base.notna()
    print(f"\nFlagged for review: {int(flagged.sum())}")
    print(df.assign(expected=exp)[flagged][["school", "grade_span", OUT, "expected"]].round(1)
          .to_string(index=False))
    print(f"\nHow well do peers predict suspension? (n={int(ok.sum())}; baseline = same grade span)")
    print(pd.Series(rg.score(clean[OUT][ok], exp[ok], base[ok])).round(3).to_string())

    ranked = rg.rank_gaps(df.assign(flagged=flagged), exp, OUT)
    ranked.loc[ranked["flagged"], ["gap", "gap_pctile_in_level"]] = float("nan")
    res, tau = test_gaps(ranked, peers, outcome=OUT, n_col=N)
    out = pd.concat([ranked, res.drop(columns=["gap_pp"])], axis=1)
    out["gap_pp"] = res["gap_pp"]
    out.to_parquet(P / "gaps_suspension.parquet", index=False)
    print(f"\ntau = {tau:.2f} points (FDR {FDR:.0%}); tiers:")
    print(pd.crosstab(res["tier"], res["direction"]).to_string())


if __name__ == "__main__":
    main()
