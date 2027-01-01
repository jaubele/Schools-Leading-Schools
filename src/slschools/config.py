"""
config.py: paths, constants and the data-source registry.

One SOURCES entry per dataset. URLs and years are recorded as found; none have
been independently verified beyond the user's own download page.
"""

from pathlib import Path

# ---- paths ------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]  # src/slschools/config.py -> repo root
DATA = ROOT / "data"
RAW = DATA / "raw"
INTERIM = DATA / "interim"
PROCESSED = DATA / "processed"

# ---- project constants --------------------------------------------------------
COUNTY_NAME = "Orange"
COUNTY_CODE = "30"        # first 2 digits of a CDS code; confirm against the real file
TARGET_YEAR = "2025-26"

# ---- source registry ----------------------------------------------------------
SOURCES = {
    "school_directory": dict(
        level="school", join_key="cds", role="spine",
        ref_year="2025-26",
        url="https://sd.cde.ca.gov/schooldirectory/report?rid=dl1&tp=txt",
        notes="CDE public schools file (dl1), a live snapshot rather than a versioned "
              "year, so record the download date. Defines which schools exist; "
              "'No Data' school name = district record.",
    ),
    "enrollment": dict(
        level="school", join_key="cds", role="context",
        ref_year="2025-26",
        url="https://www3.cde.ca.gov/demo-downloads/census/cdenroll2526.txt",
        notes="Census Day enrollment, long format (school x charter x category). "
              "Missing category rows = 0 students. All-students totals; shares in percent.",
    ),
    "staffing": dict(
        level="school", join_key="cds", role="context",
        ref_year="2025-26",
        url="https://www3.cde.ca.gov/demo-downloads/staff/stex2526.txt",
        notes="CDE Staff Experience file. Use Staff Type TCH + gender ALL (one row per "
              "school). Experience only; credential status would need the Teaching AMO files. "
              "Page: https://www.cde.ca.gov/ds/ad/filesstex.asp",
    ),
    "finance_district": dict(
        level="district", join_key="district code (first 7 digits of CDS)", role="context",
        ref_year=None, url=None,  # TODO
        notes="Per-pupil spending, LCFF per ADA. Same value for every school in a district.",
    ),
    "finance_school": dict(
        level="school", join_key="cds", role="context",
        ref_year="2024-25",
        url="https://www.cde.ca.gov/fg/ac/es/documents/essappe2425data.xlsx",
        notes="ESSA per-pupil expenditures (XLSX, sheet 'ESSA School Data'), dollars per "
              "pupil, school-site + central, federal + state/local. One year behind the "
              "outcomes. Page: https://www.cde.ca.gov/fg/ac/es/essappedata.asp",
    ),
    "census_acs": dict(
        level="tract", join_key="tract GEOID", role="context",
        ref_year="2020-2024",
        url="https://www2.census.gov/programs-surveys/acs/summary_file/2024/table-based-SF/data/5YRData",
        notes="ACS 5-year table-based summary files, one national pipe-delimited file per "
              "table (acsdt5y2024-<table>.dat). Used instead of api.census.gov, which "
              "requires a key. Income, poverty, education, single-parent, renters, "
              "rent burden, linguistic isolation, broadband.",
    ),
    "cdc_places": dict(
        level="tract", join_key="tract GEOID", role="context",
        ref_year="2025 release",
        url="https://data.cdc.gov/resource/yjkw-uj5s.csv",
        notes="PLACES tract data, Socrata dataset yjkw-uj5s, filtered to California via "
              "$where=stateabbr='CA'. Model-based adult estimates (BRFSS + ACS), so correlated "
              "with ACS; keep the measure set small.",
    ),
    "healthy_places_index": dict(
        level="tract", join_key="tract GEOID", role="diagnostic",
        ref_year=None, url=None,  # TODO
        notes="Composite. Use to sanity-check clusters, not as a matching input.",
    ),
    "tract_boundaries": dict(
        level="tract", join_key="tract GEOID", role="helper",
        ref_year="2024",
        url="https://www2.census.gov/geo/tiger/TIGER2024/TRACT/tl_2024_06_tract.zip",
        notes="TIGER/Line California tracts, 2020-census boundaries (match ACS 2020-2024 "
              "5-year). Spatial-joined to school lat/lon by clean/geocode_tracts.py.",
    ),
    "chronic_absenteeism": dict(
        level="school", join_key="cds", role="outcome",
        ref_year="2025-26",
        url="https://www3.cde.ca.gov/demo-downloads/attendance/chronicabsenteeism26-v2.txt",
        notes="File is v2 per the filename. Keep the suppressed flag. "
              "All-students row = ReportingCategory 'TA'.",
    ),
    "suspension": dict(
        level="school", join_key="cds", role="outcome",
        ref_year="2025-26",
        url="https://www3.cde.ca.gov/demo-downloads/discipline/suspension26.txt",
        notes="CDE suspension download, one row per entity x reporting category. Rate = "
              "unduplicated students suspended / cumulative enrollment (percent). "
              "All-students row = ReportingCategory 'TA'.",
    ),
    "caaspp_ela": dict(
        level="school", join_key="cds", role="outcome",
        ref_year="2025-26",
        url="https://caaspp-elpac.ets.org/caaspp/researchfiles/sb_ca2026_all_30_csv_v1.zip",
        notes="Smarter Balanced research file for Orange County (county 30), ELA and math, all "
              "student groups, caret-delimited, zipped. Use Test ID 1 (ELA), Student Group ID 1 "
              "(all students), Grade 13 (all grades combined), Type ID 7 (school). Rate = percent "
              "who met or exceeded standard. HIGHER is better. Layout: "
              "https://caaspp-elpac.ets.org/caaspp/ResearchFileFormatSB",
    ),
}


def path_for(name: str, suffix: str = ".txt") -> Path:
    """Where the raw file for source `name` is saved: data/raw/<name>_<year><suffix>."""
    year = SOURCES[name].get("ref_year") or "unknown"
    return RAW / f"{name}_{year}{suffix}"
