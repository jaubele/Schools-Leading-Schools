"""Step 7: school lat/lon -> Census tract GEOID -> data/interim/school_tracts.parquet"""

import pandas as pd

from slschools import config
from slschools.acquire.download import download
from slschools.clean import geocode_tracts as gt


def main() -> None:
    spine = pd.read_parquet(config.INTERIM / "spine.parquet")
    tracts = gt.read_tracts(download("tract_boundaries", suffix=".zip"))
    out = gt.assign_tracts(spine, tracts)
    gt.validate(out, spine)
    out.to_parquet(config.INTERIM / "school_tracts.parquet", index=False)

    comp = spine.loc[spine["is_comparable"], "cds"]
    cm = out[out["cds"].isin(comp)]
    print(f"{out['tract_geoid'].notna().sum()} of {len(out)} schools assigned a tract "
          f"({cm['tract_geoid'].notna().sum()} of {len(cm)} comparable); "
          f"{out['tract_geoid'].nunique()} distinct tracts")
    print(out[out["tract_geoid"].isna()].merge(spine[["cds", "school"]], on="cds").head(10).to_string())


if __name__ == "__main__":
    main()
