"""Step 2c: download -> clean -> save the CAASPP ELA outcome table (percent meeting or exceeding standard).

Run from the repo root:   python scripts/02c_caaspp_ela.py
"""

from slschools import config
from slschools.acquire import caaspp
from slschools.acquire.download import download


def main() -> None:
    df = caaspp.build(download("caaspp_ela", suffix=".zip"))
    config.INTERIM.mkdir(parents=True, exist_ok=True)
    df.to_parquet(config.INTERIM / "caaspp_ela.parquet", index=False)
    print(f"Saved {len(df)} schools; suppressed or missing: {int(df['ela_suppressed'].sum())}")
    print(df["ela_met_rate"].describe().round(1).to_string())


if __name__ == "__main__":
    main()
