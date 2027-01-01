"""Step 14: export the data the interactive explorer page needs.

Writes data/processed/explorer/schools.json and county.json. The page ships these files, and
everyone who can open the page can read them, so only the fields the page shows are written.
"""

import json

import geopandas as gpd
import numpy as np
import pandas as pd

from slschools import config
from slschools.analysis.significance import FDR, test_gaps
from slschools.features.context_matrix import DESCRIPTIVE, FEATURES

OUT = config.PROCESSED / "explorer"


def main() -> None:
    P, I = config.PROCESSED, config.INTERIM
    g = pd.read_parquet(P / "gaps_significance.parquet")
    peers = pd.read_parquet(P / "peers.parquet")
    spine = pd.read_parquet(I / "spine.parquet")[["cds", "latitude", "longitude"]]
    enr = pd.read_parquet(I / "enrollment.parquet")[["cds", "pct_disadvantaged", "pct_english_learner"]]
    fin = pd.read_parquet(I / "finance_school.parquet")[["cds", "ppe_total"]]
    stf = pd.read_parquet(I / "staffing.parquet")[
        ["cds", "teacher_count", "teacher_avg_years", "pct_inexperienced_teachers"]]
    acs = pd.read_parquet(I / "acs_school.parquet")[["cds", "acs_median_income"]]

    mat = pd.read_parquet(P / "context_matrix.parquet")[["cds", "n_imputed"] + FEATURES + DESCRIPTIVE]
    mat = mat.rename(columns={c: "m_" + c for c in FEATURES + DESCRIPTIVE})
    _, tau_pp = test_gaps(g, peers)           # typical peer-to-peer spread, in points
    gs = pd.read_parquet(P / "gaps_suspension.parquet").set_index("cds")
    _, tau_s = test_gaps(gs.reset_index(), peers, outcome="suspension_rate",
                         n_col="cumulative_enrollment")
    ge = pd.read_parquet(P / "gaps_ela.parquet").set_index("cds")
    _, tau_e = test_gaps(ge.reset_index(), peers, outcome="ela_met_rate", n_col="tested")
    gm = pd.read_parquet(P / "gaps_math.parquet").set_index("cds")
    _, tau_m = test_gaps(gm.reset_index(), peers, outcome="math_met_rate", n_col="tested")

    d = g.reset_index(drop=True)
    for extra in (spine, enr, fin, stf, acs, mat):
        d = d.merge(extra, on="cds", how="left")
    d["spt"] = d["eligible_enrollment"] / d["teacher_count"]
    idx = {c: i for i, c in enumerate(d["cds"])}
    plist, dlist = {}, {}
    for c, grp in peers.sort_values(["cds", "rank"]).groupby("cds"):
        keep = grp[grp["peer_cds"].isin(idx)]
        plist[c] = [idx[x] for x in keep["peer_cds"]]
        dlist[c] = [round(float(x), 3) for x in keep["distance"]]

    def num(v, nd=1):
        return None if pd.isna(v) else round(float(v), nd)

    def outcome_fields(tbl, col, nd):
        """Result [rate, expected, gap, q, flagged] for one outcome (None if no rate)."""
        def f(c):
            if c not in tbl.index or pd.isna(tbl.at[c, col]):
                return None
            x = tbl.loc[c]
            return [num(x[col]), num(x["expected"], nd), num(x["gap_pp"], nd),
                    num(x["q_sampling"], 4), int(bool(x["flagged"]))]
        return f

    susp = outcome_fields(gs, "suspension_rate", 2)
    ela = outcome_fields(ge, "ela_met_rate", 1)
    math = outcome_fields(gm, "math_met_rate", 1)

    rows = []
    for i, r in d.iterrows():
        rows.append({
            "n": r["school"], "d": r["district"], "c": r["city"], "sp": r["age_group"],
            "ch": int(bool(r["charter"])), "en": int(r["eligible_enrollment"]),
            "r": num(r["chronic_absent_rate"]), "e": num(r["expected"]), "g": num(r["gap_pp"], 2),
            "q": num(r["q_sampling"], 4), "fl": int(bool(r["flagged"])),
            "lat": round(float(r["latitude"]), 5), "lon": round(float(r["longitude"]), 5),
            "dis": num(r["pct_disadvantaged"]), "el": num(r["pct_english_learner"]),
            "ppe": None if pd.isna(r["ppe_total"]) else int(round(r["ppe_total"], -1)),
            "inc": None if pd.isna(r["acs_median_income"]) else int(round(r["acs_median_income"], -2)),
            "spt": num(r["spt"]), "yrs": num(r["teacher_avg_years"]),
            "inx": num(r["pct_inexperienced_teachers"]),
            "pr": plist.get(r["cds"], []), "pd": dlist.get(r["cds"], []),
            # the 16 matching measures (log scale kept for spending, enrollment, income), then
            # 4 descriptive measures that are NOT used for matching
            "f": [None if pd.isna(r["m_" + c]) else round(float(r["m_" + c]), 3) for c in FEATURES],
            "x": [None if pd.isna(r["m_" + c]) else round(float(r["m_" + c]), 1) for c in DESCRIPTIVE],
            "ni": int(r["n_imputed"]),
            "su": susp(r["cds"]), "el": ela(r["cds"]), "ma": math(r["cds"]),
        })
    OUT.mkdir(parents=True, exist_ok=True)
    meta = {"tau": round(tau_pp, 2), "tau_s": round(tau_s, 2), "tau_e": round(tau_e, 2), "tau_m": round(tau_m, 2), "fdr": FDR, "year": config.TARGET_YEAR}
    (OUT / "schools.json").write_text(json.dumps({"meta": meta, "schools": rows},
                                                 separators=(",", ":")))

    # County outline: dissolve the county's tracts, simplify, round coordinates.
    tr = gpd.read_file(f"zip://{config.RAW / 'tract_boundaries_2024.zip'}")
    county = tr[tr["COUNTYFP"] == "059"].dissolve()
    geom = county.geometry.simplify(0.0004).iloc[0]
    polys = list(geom.geoms) if geom.geom_type == "MultiPolygon" else [geom]
    rings = [[[round(x, 4), round(y, 4)] for x, y in p.exterior.coords] for p in polys
             if p.area > 2e-4]                                   # drop specks
    (OUT / "county.json").write_text(json.dumps({"rings": rings}, separators=(",", ":")))
    sz = lambda f: f"{(OUT / f).stat().st_size / 1024:.0f} KB"
    print(f"{len(rows)} schools ({sz('schools.json')}), county outline {len(rings)} rings "
          f"({sz('county.json')}), tau={tau_pp:.2f} pts")


if __name__ == "__main__":
    main()
