"""Shared helpers."""

import pandas as pd


def safe_merge(left: pd.DataFrame, right: pd.DataFrame, on, how: str = "left",
               validate: str = "one_to_one", name: str = "right") -> pd.DataFrame:
    """Merge that fails loudly and reports unmatched rows.

    - `validate` makes pandas raise if keys are duplicated where they shouldn't be.
    - A left join must not change the row count.
    - Prints how many left rows found no partner.
    """
    out = left.merge(right, on=on, how=how, validate=validate, indicator=True)
    if how == "left" and len(out) != len(left):
        raise ValueError(f"merge with {name} changed row count: {len(left)} -> {len(out)}")
    n_missing = int((out["_merge"] == "left_only").sum())
    print(f"[safe_merge] {name}: {n_missing} of {len(left)} left rows had no match")
    if n_missing:
        print(out.loc[out["_merge"] == "left_only", on if isinstance(on, list) else [on]].head())
    return out.drop(columns="_merge")
