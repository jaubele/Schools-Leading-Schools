"""Step 10: combine all context sources -> data/processed/context_matrix.parquet"""

import pandas as pd

from slschools import config
from slschools.features import context_matrix as cm


def main() -> None:
    r = lambda n: pd.read_parquet(config.INTERIM / f"{n}.parquet")
    matrix, dropped = cm.build_context_matrix(
        r("spine"), r("enrollment"), r("finance_school"), r("staffing"),
        r("acs_school"), r("places_school"))
    config.PROCESSED.mkdir(parents=True, exist_ok=True)
    matrix.to_parquet(config.PROCESSED / "context_matrix.parquet", index=False)
    dropped.to_csv(config.PROCESSED / "context_dropped.csv", index=False)

    print(f"\nContext matrix: {len(matrix)} schools x {len(cm.FEATURES)} features")
    print(matrix["grade_level"].value_counts().to_string())
    print(f"\nDropped {len(dropped)}:\n{dropped['reason'].value_counts().to_string()}")
    print(f"\nSchools with any imputed value: {int((matrix['n_imputed'] > 0).sum())}")
    print("\nHighly correlated feature pairs (|r| > 0.8):")
    print(cm.high_correlations(matrix).to_string(index=False))


if __name__ == "__main__":
    main()
