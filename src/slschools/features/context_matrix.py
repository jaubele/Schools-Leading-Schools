"""
Context matrix: one row per comparable school, one column per matching variable.

Only CONTEXT goes in (resources, students, community). Outcomes never do, or we would
be matching on the thing we want to compare.

Design choices (all editable here):
  * FEATURE_GROUPS names the variables and what each group represents, so a group can be
    switched off or reweighted at clustering time.
  * Skewed variables are log-transformed (income, spending, enrollment).
  * The PLACES measures are collapsed into ONE health index, because they are modelled
    from the same inputs as the ACS variables and would otherwise be counted many times.
  * A school missing a CORE variable is dropped (listed in the report); other gaps are
    filled with the school's grade-level median and counted in `n_imputed`.
  * Each feature is winsorized at the 1st/99th percentile so a handful of extreme schools
    do not dominate distance calculations.

Output is UNSCALED. Scale within grade level at clustering time (scale_within_level).
"""

import re

import numpy as np
import pandas as pd

from slschools.utils import safe_merge

FEATURE_GROUPS = {
    "resources": ["log_ppe_total", "students_per_teacher", "teacher_avg_years",
                  "pct_inexperienced_teachers", "log_enroll_total"],
    "students": ["pct_disadvantaged", "pct_english_learner", "pct_disability",
                 "pct_homeless"],
    "community": ["log_acs_median_income", "acs_pct_bachelors_plus",
                  "acs_pct_single_parent_families", "acs_pct_renter",
                  "acs_pct_limited_english_hh", "acs_unemployment_rate",
                  "places_health_index"],
}
FEATURES = [f for g in FEATURE_GROUPS.values() for f in g]

# Carried along for diagnostics ONLY (e.g. "are clusters ethnically lopsided?").
# Deliberately excluded from matching: race/ethnicity shares largely duplicate the
# disadvantage measure, and we do not want them deciding who counts as a peer.
DESCRIPTIVE = ["pct_hispanic", "pct_white", "pct_asian", "acs_poverty_rate"]

CORE = ["enroll_total", "ppe_total", "teacher_count", "acs_median_income"]
HEALTH_MEASURES = ["places_mental_distress", "places_obesity", "places_no_insurance",
                   "places_fair_poor_health", "places_short_sleep"]   # asthma excluded: no signal
ID_COLS = ["cds", "school", "district", "charter", "grade_level", "grade_span", "city"]


def normalize_span(span) -> str | None:
    """'TK-5' -> 'K-5'; 'k-6' -> 'K-6'; anything unparseable -> None (no peers).

    Schools are only ever matched with schools serving the SAME grade span, so this is the
    'same age range' key. TK is treated as K (same age cohort for our purposes).
    """
    if span is None or (not isinstance(span, str) and pd.isna(span)):
        return None
    m = re.fullmatch(r"(TK|K|\d{1,2})-(K|\d{1,2})", span.upper().replace(" ", ""))
    if not m:
        return None
    low, high = m.groups()
    return f"{'K' if low == 'TK' else low}-{high}"
WINSOR = (0.01, 0.99)


def _cols(df, cols):
    return df[["cds", *cols]]


def build_context_matrix(spine, enrollment, finance, staffing, acs, places,
                         min_enrollment: int = 30):
    """Return (matrix, dropped) where dropped lists excluded schools and why."""
    base = spine.loc[spine["is_comparable"], ID_COLS].reset_index(drop=True)
    m = base
    for name, df, cols in [
        ("enrollment", enrollment, [c for c in enrollment.columns if c != "cds"]),
        ("finance", finance, ["ppe_total"]),
        ("staffing", staffing, [c for c in staffing.columns if c != "cds"]),
        ("acs", acs, [c for c in acs.columns if c.startswith("acs_")]),
        ("places", places, [c for c in places.columns if c.startswith("places_")]),
    ]:
        m = safe_merge(m, _cols(df, cols), on="cds", how="left", validate="one_to_one", name=name)

    # --- same-age-range key ---
    m["age_group"] = m["grade_span"].map(normalize_span)

    # --- derived variables ---
    m["students_per_teacher"] = m["enroll_total"] / m["teacher_count"]
    for src in ["ppe_total", "enroll_total", "acs_median_income"]:
        m[f"log_{src}"] = np.log(m[src])
    z = (m[HEALTH_MEASURES] - m[HEALTH_MEASURES].mean()) / m[HEALTH_MEASURES].std()
    m["places_health_index"] = z.mean(axis=1, skipna=False)   # higher = worse community health

    # --- drop schools lacking a core variable or too small ---
    reasons = pd.Series("", index=m.index)
    for c in CORE:
        reasons = reasons.where(~m[c].isna(), reasons + f"missing {c}; ")
    reasons = reasons.where(~(m["enroll_total"] < min_enrollment),
                            reasons + f"enrollment < {min_enrollment}; ")
    drop = reasons != ""
    dropped = m.loc[drop, ["cds", "school", "district"]].assign(reason=reasons[drop].str.rstrip("; "))
    m = m.loc[~drop].reset_index(drop=True)

    # --- impute remaining gaps with grade-level median, then winsorize ---
    X = m[FEATURES].copy()
    m["n_imputed"] = X.isna().sum(axis=1)
    X = X.fillna(X.groupby(m["grade_level"]).transform("median")).fillna(X.median())
    lo, hi = X.quantile(WINSOR[0]), X.quantile(WINSOR[1])
    X = X.clip(lower=lo, upper=hi, axis=1)
    return (pd.concat([m[ID_COLS + ["age_group", "n_imputed"]], X, m[DESCRIPTIVE]], axis=1),
            dropped.reset_index(drop=True))


def scale_within_level(matrix: pd.DataFrame, features=None) -> pd.DataFrame:
    """Z-score each feature WITHIN grade level (elementary vs middle vs high are compared
    separately). Returns only the scaled feature columns, aligned to `matrix.index`."""
    features = features or FEATURES
    g = matrix.groupby("grade_level")[features]
    return (matrix[features] - g.transform("mean")) / g.transform("std").replace(0, np.nan)


def high_correlations(matrix: pd.DataFrame, threshold: float = 0.8) -> pd.DataFrame:
    """Feature pairs whose absolute correlation exceeds `threshold` (redundancy check)."""
    c = matrix[FEATURES].corr().abs()
    pairs = [(a, b, round(c.loc[a, b], 2)) for i, a in enumerate(FEATURES)
             for b in FEATURES[i + 1:] if c.loc[a, b] > threshold]
    return pd.DataFrame(pairs, columns=["feature_a", "feature_b", "abs_corr"])
