"""Step 8: ACS tract measures -> data/interim/acs_tract.parquet and acs_school.parquet"""

import pandas as pd

from slschools import config
from slschools.acquire import census_acs as acs
from slschools.utils import safe_merge


def main() -> None:
    tract = acs.build()
    acs.validate(tract)
    config.INTERIM.mkdir(parents=True, exist_ok=True)
    tract.to_parquet(config.INTERIM / "acs_tract.parquet")
    print(f"{len(tract)} California tracts")

    st = pd.read_parquet(config.INTERIM / "school_tracts.parquet")
    school = safe_merge(st, tract.reset_index(), on="tract_geoid", how="left",
                        validate="many_to_one", name="acs")
    school.to_parquet(config.INTERIM / "acs_school.parquet", index=False)

    spine = pd.read_parquet(config.INTERIM / "spine.parquet")
    comp = school[school["cds"].isin(spine.loc[spine["is_comparable"], "cds"])]
    cols = [c for c in school.columns if c.startswith("acs_")]
    print(f"\nComparable schools: {len(comp)}; missing any ACS value: "
          f"{int(comp[cols].isna().any(axis=1).sum())}")
    print(comp[cols].describe().loc[["mean", "min", "50%", "max"]].round(1).T.to_string())
    print("\nMissing by column:\n", comp[cols].isna().sum()[lambda s: s > 0].to_string())


if __name__ == "__main__":
    main()
