"""Step 1: download the CDE school directory and save the Orange County spine."""

from slschools import config
from slschools.acquire.download import download
from slschools.acquire.school_directory import read_spine


def main() -> None:
    path = download("school_directory")
    spine = read_spine(path)
    config.INTERIM.mkdir(parents=True, exist_ok=True)
    spine.to_parquet(config.INTERIM / "spine.parquet", index=False)
    print(f"Spine: {len(spine)} active school entries, {int(spine['is_comparable'].sum())} comparable")
    print(spine.loc[~spine["is_comparable"], "school_type"].value_counts(dropna=False).to_string())
    v = spine[spine["is_virtual"]]
    print(f"\nExcluded as virtual / independent study ({len(v)}):")
    print(v[["school", "district", "virtual"]].to_string(index=False))


if __name__ == "__main__":
    main()
