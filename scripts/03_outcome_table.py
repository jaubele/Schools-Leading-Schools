"""Step 3: comparable schools + chronic absenteeism -> data/processed/outcome_absenteeism.parquet"""

import pandas as pd

from slschools import config
from slschools.features.outcome_matrix import build_absenteeism_outcome


def main() -> None:
    spine = pd.read_parquet(config.INTERIM / "spine.parquet")
    absent = pd.read_parquet(config.INTERIM / "chronic_absenteeism.parquet")
    out = build_absenteeism_outcome(spine, absent)
    config.PROCESSED.mkdir(parents=True, exist_ok=True)
    out.to_parquet(config.PROCESSED / "outcome_absenteeism.parquet", index=False)
    print(out.groupby("grade_level")["chronic_absent_rate"].describe().round(1).to_string())


if __name__ == "__main__":
    main()
