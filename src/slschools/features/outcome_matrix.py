"""Join outcomes onto the comparable-school spine and apply analysis filters."""

import pandas as pd

from slschools.utils import safe_merge

MIN_ENROLLMENT = 30  # below this, a rate is mostly noise


def build_absenteeism_outcome(spine: pd.DataFrame, absent: pd.DataFrame,
                              min_enrollment: int = MIN_ENROLLMENT) -> pd.DataFrame:
    """Comparable schools with a usable chronic absenteeism rate.

    Left join from the spine, so a school missing from the outcome file is visible
    (and reported by safe_merge) rather than silently dropped.
    """
    base = spine.loc[spine["is_comparable"]].reset_index(drop=True)
    cols = ["cds", "eligible_enrollment", "absent_count", "chronic_absent_rate", "absent_suppressed"]
    out = safe_merge(base, absent[cols], on="cds", how="left", validate="one_to_one",
                     name="chronic_absenteeism")
    usable = (
        out["chronic_absent_rate"].notna()
        & ~out["absent_suppressed"].fillna(False).astype(bool)
        & (out["eligible_enrollment"] >= min_enrollment)
    )
    print(f"[outcome] {int(usable.sum())} of {len(out)} comparable schools usable "
          f"(dropped: no/suppressed rate or enrollment < {min_enrollment})")
    return out.loc[usable].reset_index(drop=True)
