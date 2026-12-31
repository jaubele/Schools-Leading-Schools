"""Step 5: ESSA per-pupil spending -> data/interim/finance_school.parquet (context)."""

import pandas as pd

from slschools import config
from slschools.acquire import finance_school as fs
from slschools.acquire.download import download


def main() -> None:
    df = fs.build(download("finance_school", suffix=".xlsx"))
    config.INTERIM.mkdir(parents=True, exist_ok=True)
    df.to_parquet(config.INTERIM / "finance_school.parquet", index=False)
    spine = pd.read_parquet(config.INTERIM / "spine.parquet")
    comp = spine.loc[spine["is_comparable"], "cds"]
    print(f"Saved {len(df)} schools; comparable with spending: "
          f"{comp.isin(df.loc[df['ppe_total'].notna(), 'cds']).sum()} of {len(comp)}")
    print(df[["ppe_total", "ppe_school_site", "ppe_central", "ppe_state_local", "pct_federal"]]
          .describe().loc[["mean", "min", "25%", "50%", "75%", "max"]].round(0).to_string())


if __name__ == "__main__":
    main()
