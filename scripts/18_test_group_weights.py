"""Step 18: does giving the student group more weight improve peer predictions? (read-only)

Re-runs the nearest-neighbour matching with different group weights (resources / students /
community), then scores how well the peers' average predicts each outcome, using the same
schools for every scenario. Writes nothing to data/processed.
"""

import numpy as np
import pandas as pd

from slschools import config
from slschools.analysis import rank_gaps as rg
from slschools.features import context_matrix as cm
from slschools.match import neighbors as nb
from slschools.match.cluster import scale_within_level

OUTCOMES = {"chronic absence": ("outcome_absenteeism.parquet", "chronic_absent_rate"),
            "suspension": (None, "suspension_rate"),
            "ELA met standard": (None, "ela_met_rate")}
SCENARIOS = {  # resources, students, community
    "equal (current)": (1 / 3, 1 / 3, 1 / 3),
    "students 45%": (0.275, 0.45, 0.275),
    "students 60%": (0.20, 0.60, 0.20),
    "students 75%": (0.125, 0.75, 0.125),
    "students only": (0.0, 1.0, 0.0),
    "resources only": (1.0, 0.0, 0.0),
    "community only": (0.0, 0.0, 1.0),
}


def scaler(ws):
    def f(matrix, groups=cm.FEATURE_GROUPS):
        w = pd.Series({ft: wg / len(fs) for wg, fs in zip(ws, groups.values()) for ft in fs})
        z = scale_within_level(matrix, list(w.index)).fillna(0.0)
        return z * np.sqrt(w)
    return f


def main() -> None:
    P, I = config.PROCESSED, config.INTERIM
    m = pd.read_parquet(P / "context_matrix.parquet")
    df = m[["cds", "school", "district", "charter", "grade_level", "grade_span", "age_group", "city"]]
    ab = pd.read_parquet(P / "outcome_absenteeism.parquet")[["cds", "chronic_absent_rate"]]
    su = pd.read_parquet(I / "suspension.parquet")
    su = su[~su["suspension_suppressed"] & (su["cumulative_enrollment"] >= 30)][["cds", "suspension_rate"]]
    el = pd.read_parquet(I / "caaspp_ela.parquet")
    el = el[~el["ela_suppressed"] & (el["tested"] >= 30)][["cds", "ela_met_rate"]]
    for t in (ab, su, el):
        df = df.merge(t, on="cds", how="left")

    orig, res = nb.weighted_scaled, {}
    try:
        for name, ws in SCENARIOS.items():
            nb.weighted_scaled = scaler(ws)
            peers = nb.peer_sets(m, n_peers=15)
            res[name] = {}
            for oc, (_, col) in OUTCOMES.items():
                exp, fl = rg.expected_without_outliers(df, peers, col)
                res[name][oc] = (exp, fl)
    finally:
        nb.weighted_scaled = orig

    rows = []
    for oc, (_, col) in OUTCOMES.items():
        fl = pd.concat([res[s][oc][1] for s in SCENARIOS], axis=1).any(axis=1)
        y = df[col].mask(fl)
        base = rg.level_baseline(df.assign(**{col: y}), col)
        ok = y.notna() & base.notna()
        for s in SCENARIOS:
            ok &= res[s][oc][0].notna()
        for s in SCENARIOS:
            e = res[s][oc][0]
            sc = rg.score(y[ok], e[ok], base[ok])
            rows.append({"outcome": oc, "scenario": s, "n": sc["n"], "corr": sc["corr"],
                         "mae": sc["mae"], "mae_vs_same_span": 1 - sc["mae"] / sc["mae_baseline"]})
        # paired bootstrap of the MAE change vs the current weights
        rng = np.random.default_rng(0)
        cur = (y - res["equal (current)"][oc][0]).abs()[ok].to_numpy()
        for s in SCENARIOS:
            if s == "equal (current)":
                continue
            d = (y - res[s][oc][0]).abs()[ok].to_numpy() - cur
            bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(1000)]
            rows.append({"outcome": oc, "scenario": s + " [MAE change vs current, 95% CI]",
                         "n": len(d), "corr": np.nan, "mae": d.mean(),
                         "mae_vs_same_span": np.nan, "lo": np.percentile(bs, 2.5), "hi": np.percentile(bs, 97.5)})
    out = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    for oc in OUTCOMES:
        t = out[out["outcome"] == oc].drop(columns="outcome")
        print(f"\n== {oc} ==")
        print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
