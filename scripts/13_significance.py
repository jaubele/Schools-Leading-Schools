"""Step 13: which gaps are bigger than chance? -> data/processed/gaps_significance.parquet"""

import pandas as pd

from slschools import config
from slschools.analysis.significance import FDR, test_gaps


def main() -> None:
    P = config.PROCESSED
    gaps = pd.read_parquet(P / "gaps_absenteeism.parquet")
    peers = pd.read_parquet(P / "peers.parquet")
    res, tau_pp = test_gaps(gaps, peers)
    out = pd.concat([gaps, res.drop(columns=["gap_pp"])], axis=1)
    out["gap_pp"] = res["gap_pp"]
    out.to_parquet(P / "gaps_significance.parquet", index=False)

    tested = res["q_total"].notna()
    print(f"{int(tested.sum())} schools tested at FDR {FDR:.0%}. "
          f"Typical peer-to-peer variation beyond chance: tau = {tau_pp:.1f} points\n")
    print("Tiers by direction (schools with enough peers and an outcome):")
    print(pd.crosstab(res["tier"], res["direction"]).to_string())

    print("\nHow selective is 'clear gap'? (schools beyond k x tau, real at FDR 10%)")
    for k in (1.0, 1.5, 2.0):
        r, _ = test_gaps(gaps, peers, practical_mult=k)
        d = r["direction"].value_counts()
        print(f"  k={k}: gap >= {k * tau_pp:.1f} pts -> better {d.get('better than peers', 0)}, "
              f"behind {d.get('behind peers', 0)}")

    # How big must a gap be, by school size? (Peer-to-peer spread dominates sampling noise.)
    t = out[tested].copy()
    t["size"] = pd.qcut(t["eligible_enrollment"], 4,
                        labels=["smallest 25%", "25-50%", "50-75%", "largest 25%"])
    det = t.groupby("size", observed=True).agg(
        enrollment=("eligible_enrollment", "median"),
        sampling_noise_pts=("se_sampling_pp", "median"),
        needed_to_be_exceptional=("se_total_pp", lambda s: 1.96 * s.median()))
    print("\nBy school size:")
    print(det.round(2).to_string())

    cols = ["school", "district", "grade_span", "eligible_enrollment", "chronic_absent_rate",
            "expected", "gap_pp", "tier"]
    for lab in ["better than peers", "behind peers"]:
        s = out[out["direction"] == lab].sort_values("gap_pp", ascending=(lab == "better than peers"))
        print(f"\nClear gap, {lab} ({len(s)}); top 8:")
        print(s[cols].head(8).round(1).to_string(index=False))

    near = out[tested & (out["tier"] == "within range")]
    near = near.reindex(near["gap_pp"].abs().sort_values(ascending=False).index)
    print("\nLargest raw gaps still within the normal range (real, but not unusual among peers):")
    print(near[cols].head(6).round(1).to_string(index=False))


if __name__ == "__main__":
    main()
