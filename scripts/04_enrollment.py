"""Step 4: download -> clean -> data/interim/enrollment.parquet (context: size + demographics)."""

import pandas as pd

from slschools import config
from slschools.acquire import enrollment as en
from slschools.acquire.download import download


def main() -> None:
    df = en.build(download("enrollment"))
    config.INTERIM.mkdir(parents=True, exist_ok=True)
    df.to_parquet(config.INTERIM / "enrollment.parquet", index=False)
    print(f"Saved {len(df)} schools")
    spine = pd.read_parquet(config.INTERIM / "spine.parquet")
    comp = spine.loc[spine["is_comparable"], "cds"]
    print(f"Comparable schools with enrollment: {comp.isin(df['cds']).sum()} of {len(comp)}")
    print(df.drop(columns="cds").describe().loc[["mean", "50%", "min", "max"]].round(1).T.to_string())


if __name__ == "__main__":
    main()
