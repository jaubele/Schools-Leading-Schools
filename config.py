"""
config.py: the project's data-source registry.

One entry per source. Fill in every TODO yourself by visiting the source's
download page. I have NOT verified any URL or release year from this session.

Fields
    level      geographic grain of the raw file: "school", "district", "tract"
    join_key   column(s) used to attach it to the school spine
    role       "context" (used for matching) or "outcome" (used for ranking)
    ref_year   the year you actually downloaded (may differ by source)
    url        where the file lives; paste the page you found it on
    notes      quirks worth remembering
"""

from pathlib import Path

# ---- paths ----------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]  # TODO: adjust if config.py sits elsewhere
DATA = ROOT / "data"
RAW = DATA / "raw"
INTERIM = DATA / "interim"
PROCESSED = DATA / "processed"

# ---- project constants ------------------------------------------------------
COUNTY_NAME = "Orange"
COUNTY_CODE = "30"          # first 2 digits of a CDS code; confirm against the directory file
TARGET_YEAR = "2025-26"     # aim for this; each source below records what it really has

# ---- source registry -------------------------------------------------------
SOURCES = {
    # ---------------- spine ----------------
    "school_directory": dict(
        level="school", join_key="cds", role="spine",
        ref_year=None, url=None,  # TODO
        notes="CDE public schools file. Defines which schools exist.",
    ),

    # ---------------- context: school ----------------
    "enrollment": dict(
        level="school", join_key="cds", role="context",
        ref_year=None, url=None,  # TODO
        notes="Demographic shares (EL, race/ethnicity, SED). All-students only for now.",
    ),
    "staffing": dict(
        level="school", join_key="cds", role="context",
        ref_year=None, url=None,  # TODO
        notes="Teacher experience, credential status, student-teacher ratio.",
    ),

    # ---------------- context: finance ----------------
    "finance_district": dict(
        level="district", join_key="district code (first 7 digits of CDS)", role="context",
        ref_year=None, url=None,  # TODO
        notes="Per-pupil spending, LCFF per ADA. Same value for every school in a district.",
    ),
    "finance_school": dict(
        level="school", join_key="cds", role="context",
        ref_year=None, url=None,  # TODO: check whether ESSA school-level spending is posted
        notes="Prefer over district finance if available.",
    ),

    # ---------------- context: community ----------------
    "census_acs": dict(
        level="tract", join_key="tract GEOID", role="context",
        ref_year=None, url=None,  # TODO
        notes="5-year estimates. Income, poverty, education, single-parent, "
              "renters, linguistic isolation, broadband.",
    ),
    "cdc_places": dict(
        level="tract", join_key="tract GEOID", role="context",
        ref_year=None, url=None,  # TODO
        notes="Pick 2-3 health measures. Model-based estimates, not direct counts.",
    ),
    "healthy_places_index": dict(
        level="tract", join_key="tract GEOID", role="diagnostic",
        ref_year=None, url=None,  # TODO
        notes="Composite. Use to sanity-check clusters, not as a matching input.",
    ),
    "tract_geocode": dict(
        level="school", join_key="cds", role="helper",
        ref_year=None, url=None,  # TODO: Census geocoder or TIGER tract boundaries
        notes="Maps school latitude/longitude to a tract GEOID.",
    ),

    # ---------------- outcomes ----------------
    "chronic_absenteeism": dict(
        level="school", join_key="cds", role="outcome",
        ref_year=None, url=None,  # TODO
        notes="Keep the suppressed flag. Pull the all-students row first.",
    ),
    # TODO: add your other outcomes here, one entry each (suspension, CAASPP, ...).
}


def path_for(name: str, suffix: str = ".txt") -> Path:
    """Where the raw file for source `name` should be saved.

    TODO: write this. Return RAW / f"{name}{suffix}". Think about whether the
    reference year should be part of the filename, and why it might help.
    """
    raise NotImplementedError
