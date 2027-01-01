"""Step 17: CAASPP ELA outcome -> peer gaps and significance (reuses the existing peer lists).

ELA is the percent of tested students who met or exceeded the standard, so HIGHER is better:
a positive gap means ahead of peers. The significance code labels negative gaps "better", so the
direction labels are flipped here. Writes data/processed/gaps_ela.parquet.
"""

import pandas as pd

from slschools import config
from slschools.analysis import rank_gaps as rg
from slschools.analysis.significance import FDR, test_gaps

OUT, N = "ela_met_rate", "tested"
MIN_TESTED = 30


def main() -> None:
    P, I = config.PROCESSED, config.INTERIM
    matrix = pd.read_parquet(P / "context_matrix.parquet")
    peers = pd.read_parquet(P / "peers.parquet")
    ela = pd.read_parquet(I / "caaspp_ela.parquet")
    ela = ela[~ela["ela_suppressed"] & ela[OUT].notna() & (ela[N] >= MIN_TESTED)]
    df = matrix[["cds", "school", "district", "charter", "grade_level", "grade_span",
                 "age_group", "city"]].merge(ela[["cds", OUT, N]], on="cds", how="left")
    print(f"{int(df[OUT].notna().sum())} of {len(df)} matched schools have a usable ELA rate "
          f"(schools serving only grades TK-2 are not tested)")

    exp, flagged = rg.expected_without_outliers(df, peers, OUT)
    clean = df.assign(**{OUT: df[OUT].mask(flagged)})
    base = rg.level_baseline(clean, OUT)
    ok = clean[OUT].notna() & exp.notna() & base.notna()
    print(f"\nFlagged for review: {int(flagged.sum())}")
    print(df.assign(expected=exp)[flagged][["school", "grade_span", OUT, "expected"]].round(1)
          .to_string(index=False))
    print(f"\nHow well do peers predict ELA? (n={int(ok.sum())}; baseline = same grade span)")
    print(pd.Series(rg.score(clean[OUT][ok], exp[ok], base[ok])).round(3).to_string())

    ranked = rg.rank_gaps(df.assign(flagged=flagged), exp, OUT)
    ranked.loc[ranked["flagged"], ["gap", "gap_pctile_in_level"]] = float("nan")
    res, tau = test_gaps(ranked, peers, outcome=OUT, n_col=N)
    res["direction"] = res["direction"].map({"better than peers": "behind peers",
                                             "behind peers": "better than peers", "none": "none"})
    out = pd.concat([ranked, res.drop(columns=["gap_pp"])], axis=1)
    out["gap_pp"] = res["gap_pp"]
    out.to_parquet(P / "gaps_ela.parquet", index=False)
    print(f"\ntau = {tau:.2f} points (FDR {FDR:.0%}); direction (higher ELA = better):")
    print(pd.crosstab(res["tier"], res["direction"]).to_string())


if __name__ == "__main__":
    main()
