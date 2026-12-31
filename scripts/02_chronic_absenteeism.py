"""
Step 2: download -> clean -> save the chronic absenteeism outcome table.

Run from the repo root:   python scripts/02_chronic_absenteeism.py
"""

from slschools import config
from slschools.acquire import chronic_absenteeism as ca
from slschools.acquire.download import download


def main() -> None:
    raw_path = download("chronic_absenteeism")
    df = ca.build(raw_path)

    config.INTERIM.mkdir(parents=True, exist_ok=True)
    out = config.INTERIM / "chronic_absenteeism.parquet"
    df.to_parquet(out, index=False)
    df.to_csv(config.INTERIM / "chronic_absenteeism.csv", index=False)

    print(f"\nSaved {len(df)} schools -> {out}")
    print(f"Suppressed: {int(df['absent_suppressed'].sum())}")
    print(df["chronic_absent_rate"].describe().round(1).to_string())
    print("\nHighest rates:")
    print(df.nlargest(5, "chronic_absent_rate")[["school", "district", "chronic_absent_rate"]]
          .to_string(index=False))


if __name__ == "__main__":
    main()
