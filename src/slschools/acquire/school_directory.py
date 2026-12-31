"""
acquire/school_directory.py

PURPOSE
    Build the "spine": one row per active Orange County school, keyed by the
    14-character CDS code. Every other source gets joined onto this table.

SOURCE
    CDE Public Schools and Districts file (tab-delimited text, often named
    pubschls.txt). The URL belongs in config.py. Confirm it resolves.

TARGET SHAPE (what read_spine() should return)
    cds            str, exactly 14 chars, unique         e.g. "30666700000000"
    school         str
    district       str
    status         str   (all "Active" after filtering)
    charter        bool
    grade_span     str   (e.g. "K-5"; the EIL / GS columns)
    latitude       float (may be NaN)
    longitude      float (may be NaN)

R EQUIVALENT
    readr::read_tsv(col_types = cols(.default = "c")) |>
        filter(County == "Orange", StatusType == "Active") |>
        select(...)

HOW TO WORK
    Fill in one TODO at a time, run the file, and read the output.
    Column names below are from memory. Check them against the real header
    (step 1 prints it) before trusting them.
"""

from pathlib import Path

import pandas as pd

# TODO: import the directory URL/path from config.py once you've added it, e.g.
#   from config import DIRECTORY_PATH
DIRECTORY_PATH = Path("data/raw/pubschls.txt")  # placeholder, edit me


# Columns to keep, mapped from raw name -> your clean name.
# TODO: confirm each raw name against the header printed in step 1.
KEEP = {
    "CDSCode": "cds",
    "School": "school",
    "District": "district",
    "StatusType": "status",
    "Charter": "charter",
    "EILCode": "grade_span",
    "Latitude": "latitude",
    "Longitude": "longitude",
}


def read_raw(path: Path) -> pd.DataFrame:
    """Read the raw directory file with every column as a string.

    Why strings: CDS codes have leading zeros that numeric parsing destroys.
    Hints:
      - pd.read_csv(..., sep=?, dtype=?)
      - CDE delimiters drift between releases. Print df.shape. If you get one
        giant column, the separator is wrong.
      - If you hit a UnicodeDecodeError, look up the `encoding` argument.
    """
    # TODO
    raise NotImplementedError


def filter_orange_active(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only active schools in Orange County.

    Hints:
      - Which columns hold county and status? Look at df.columns.
      - Check the actual values first: df["StatusType"].value_counts()
      - The file also holds district and county-office rows with no school
        name. Decide whether to drop those here (hint: School column).
      - Use .copy() on the result to avoid SettingWithCopyWarning later.
    """
    # TODO
    raise NotImplementedError


def clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Select and rename columns using KEEP, then fix types.

    Hints:
      - df[list(KEEP)] selects; .rename(columns=KEEP) renames.
      - charter arrives as text ("Y"/"N" or similar). Turn it into a bool.
      - latitude and longitude need pd.to_numeric(..., errors="coerce").
      - cds: strip whitespace, then check the length. Pad with zfill(14) only
        if you find shorter codes.
    """
    # TODO
    raise NotImplementedError


def validate_spine(df: pd.DataFrame) -> None:
    """Fail loudly if the spine is not what every later join assumes.

    Checks to write (use assert or raise ValueError with a clear message):
      1. cds is unique (df["cds"].is_unique)
      2. every cds is exactly 14 characters
      3. no missing cds
      4. row count is plausible (Orange County should be in the hundreds)
    """
    # TODO
    raise NotImplementedError


def read_spine(path: Path = DIRECTORY_PATH) -> pd.DataFrame:
    """Public entry point. Chains the steps above."""
    df = read_raw(path)
    df = filter_orange_active(df)
    df = clean_columns(df)
    validate_spine(df)
    return df.reset_index(drop=True)


if __name__ == "__main__":
    # Step 1: look at the raw file before writing any logic.
    # Uncomment the next two lines, run the file, and read the output.
    # raw = read_raw(DIRECTORY_PATH)
    # print(raw.shape); print(raw.columns.tolist()); print(raw.head(3).T)

    spine = read_spine()
    print(spine.shape)
    print(spine.head())
    print(spine["district"].nunique(), "districts")
