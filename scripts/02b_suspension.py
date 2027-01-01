"""Step 2b: download -> clean -> save the suspension outcome table.

Run from the repo root:   python scripts/02b_suspension.py
"""

from slschools import config
from slschools.acquire import suspension as su
from slschools.acquire.download import download


def main() -> None:
    df = su.build(download("suspension"))
    config.INTERIM.mkdir(parents=True, exist_ok=True)
    df.to_parquet(config.INTERIM / "suspension.parquet", index=False)
    df.to_csv(config.INTERIM / "suspension.csv", index=False)
    print(f"Saved {len(df)} schools; suppressed: {int(df['suspension_suppressed'].sum())}")
    print(df["suspension_rate"].describe().round(2).to_string())


if __name__ == "__main__":
    main()
