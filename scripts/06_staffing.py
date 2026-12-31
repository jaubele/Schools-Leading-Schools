"""Step 6: teacher experience -> data/interim/staffing.parquet (context)."""

import pandas as pd

from slschools import config
from slschools.acquire import staffing as st
from slschools.acquire.download import download


def main() -> None:
    df = st.build(download("staffing"))
    config.INTERIM.mkdir(parents=True, exist_ok=True)
    df.to_parquet(config.INTERIM / "staffing.parquet", index=False)
    spine = pd.read_parquet(config.INTERIM / "spine.parquet")
    comp = spine.loc[spine["is_comparable"], "cds"]
    print(f"Saved {len(df)} schools; comparable covered: {comp.isin(df['cds']).sum()} of {len(comp)}")
    print(df.drop(columns="cds").describe().loc[["mean", "min", "25%", "50%", "75%", "max"]].round(1).T.to_string())


if __name__ == "__main__":
    main()
