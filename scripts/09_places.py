"""Step 9: CDC PLACES health measures -> data/interim/places_tract.parquet and places_school.parquet"""

import pandas as pd

from slschools import config
from slschools.acquire import cdc_places as pl
from slschools.utils import safe_merge


def main() -> None:
    tract = pl.build()
    config.INTERIM.mkdir(parents=True, exist_ok=True)
    tract.to_parquet(config.INTERIM / "places_tract.parquet")
    print(f"{len(tract)} California tracts")

    st = pd.read_parquet(config.INTERIM / "school_tracts.parquet")
    school = safe_merge(st, tract.reset_index(), on="tract_geoid", how="left",
                        validate="many_to_one", name="places")
    school.to_parquet(config.INTERIM / "places_school.parquet", index=False)

    spine = pd.read_parquet(config.INTERIM / "spine.parquet")
    comp = school[school["cds"].isin(spine.loc[spine["is_comparable"], "cds"])]
    cols = [c for c in school.columns if c.startswith("places_")]
    print(f"\nComparable schools: {len(comp)}; missing any PLACES value: "
          f"{int(comp[cols].isna().any(axis=1).sum())}")
    print(comp[cols].describe().loc[["mean", "min", "50%", "max"]].round(1).T.to_string())

    acs = pd.read_parquet(config.INTERIM / "acs_school.parquet")
    both = comp.merge(acs[["cds", "acs_median_income", "acs_poverty_rate"]], on="cds")
    print("\nCorrelation with ACS (comparable schools):")
    print(both[cols + ["acs_median_income", "acs_poverty_rate"]].corr()
          [["acs_median_income", "acs_poverty_rate"]].loc[cols].round(2).to_string())


if __name__ == "__main__":
    main()
