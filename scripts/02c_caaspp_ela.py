"""Step 2c: download -> clean -> save the CAASPP ELA and math outcome tables (percent meeting or
exceeding standard). Both come from the same county file.

Run from the repo root:   python scripts/02c_caaspp_ela.py
"""

from slschools import config
from slschools.acquire import caaspp
from slschools.acquire.download import download


def main() -> None:
    path = download("caaspp_ela", suffix=".zip")
    config.INTERIM.mkdir(parents=True, exist_ok=True)
    for test_id, prefix in ((caaspp.ELA, "ela"), (caaspp.MATH, "math")):
        df = caaspp.build(path, test_id, prefix)
        df.to_parquet(config.INTERIM / f"caaspp_{prefix}.parquet", index=False)
        print(f"{prefix}: saved {len(df)} schools; suppressed or missing: "
              f"{int(df[prefix + '_suppressed'].sum())}")
        print(df[prefix + "_met_rate"].describe().round(1).to_string())


if __name__ == "__main__":
    main()
