"""
STEP 0 - DOWNLOAD THE DATASET AND CHECK IT IS COMPLETE
======================================================

WHAT THIS FILE DOES
  1. Downloads hotels.csv into uc1/data/raw/ (skips if it is already there).
  2. Prints checks that prove we got the right, complete file:
     size, SHA-256 fingerprint, number of rows, columns, hotels, years.

DATA SOURCE
  Antonio, Almeida & Nunes (2019), "Hotel booking demand datasets",
  Data in Brief 22, 41-49. Licence CC BY 4.0 (free to use if we credit it).
  We download the public copy hosted by the TidyTuesday project on GitHub.

INPUT   the URL below (internet)
OUTPUT  uc1/data/raw/hotels.csv  + a printed check on screen

HOW TO RUN (from the repo root folder HCLTech_Team_01):
    python uc1/preprocessing/download_data.py

WHY ONLY BUILT-IN LIBRARIES?
  csv, hashlib, urllib and pathlib come with Python, so anyone can run this
  without installing anything.

SYNTAX NOTE - this text block
  Text between three double-quotes at the top of a file is a "docstring":
  documentation for humans, ignored by Python. Lines starting with # are
  comments, also ignored.
"""

# ---------------------------------------------------------------------------
# IMPORTS
# ---------------------------------------------------------------------------
import csv              # reads CSV files row by row (built in)
import hashlib          # makes "fingerprints" (hashes) of files (built in)
import urllib.request   # downloads files from the internet (built in)

# SYNTAX: "from X import Y" takes only Y out of library X.
# Path represents a file/folder path and works on Windows and Mac/Linux.
from pathlib import Path


# ---------------------------------------------------------------------------
# SETTINGS - written once at the top so they are easy to find and change.
# CAPITAL names are a Python habit meaning "constant, don't change it".
# ---------------------------------------------------------------------------

# SYNTAX: two strings next to each other inside ( ) are glued into one.
# We split the long URL over two lines only so it is easier to read.
URL = ("https://raw.githubusercontent.com/rfordatascience/tidytuesday/"
       "master/data/2020/2020-02-11/hotels.csv")

# __file__ = path of THIS script. .parents[1] goes up two levels:
#   .../uc1/preprocessing/download_data.py -> .../uc1
ROOT = Path(__file__).resolve().parents[1]

# The "/" operator joins folder names: .../uc1/data/raw/hotels.csv
RAW_FILE = ROOT / "data" / "raw" / "hotels.csv"

# The paper says the dataset has exactly this many bookings. If our count
# matches, the download is complete (not cut off halfway).
# SYNTAX: underscores inside numbers (119_390) are only for readability.
EXPECTED_ROWS = 119_390


# ---------------------------------------------------------------------------
# FUNCTIONS - each one does ONE job
# ---------------------------------------------------------------------------

# SYNTAX: "def name(input: type, ...) -> return_type:" defines a function.
# "-> None" means the function returns nothing; it just does an action.
def download(url: str, dest: Path) -> None:
    """Save the file at `url` to `dest`, unless dest already exists.
    Raw data is never overwritten, so everyone works from the same original.
    """
    # SYNTAX: "if condition:" runs the indented lines only when it is True.
    # dest.exists() is True if the file is already on disk.
    if dest.exists():
        print(f"already have {dest.name}, not downloading again")
        # "return" leaves the function immediately - nothing below runs.
        return
    # Create the folder (and any missing parent folders) if needed.
    dest.parent.mkdir(parents=True, exist_ok=True)
    # SYNTAX: f"..." is an f-string; {url} is replaced by the URL's value.
    print(f"downloading {url}")
    # Downloads the file at `url` and writes it to `dest`.
    urllib.request.urlretrieve(url, dest)


def sha256(path: Path) -> str:
    """Return the SHA-256 fingerprint of a file as a 64-character text.
    If even one byte of two files differs, their fingerprints differ.
    Teammates compare this value to confirm they have the identical file.
    """
    h = hashlib.sha256()   # start an empty fingerprint calculator
    # SYNTAX: "with ... as f:" opens the file and closes it automatically
    # when the indented block ends (even if an error happens).
    # "rb" = read in binary mode (raw bytes, not text).
    with path.open("rb") as f:
        # Read the file in pieces of 1 MB (1 << 20 = 2**20 = 1,048,576 bytes)
        # instead of loading 17 MB into memory at once.
        # SYNTAX: iter(function, b"") keeps calling the function until it
        # returns b"" (empty bytes = end of file).
        # "lambda: f.read(...)" is a tiny unnamed function.
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)   # feed each piece into the calculator
    return h.hexdigest()      # the final fingerprint as readable text


def summarise(path: Path) -> None:
    """Read the CSV once and print what we need to confirm it is right."""
    # encoding="utf-8" -> read the text correctly (accents, symbols).
    # newline=""       -> recommended by Python's csv library.
    with path.open(encoding="utf-8", newline="") as f:
        # DictReader reads each row as a dictionary:
        #   {"hotel": "Resort Hotel", "is_canceled": "0", ...}
        reader = csv.DictReader(f)
        columns = reader.fieldnames   # list of column names (header row)
        rows = 0                      # counter, starts at zero
        hotels = {}                   # empty dictionary: {hotel name: count}
        years = set()                 # a set keeps only UNIQUE values

        # Loop over every booking row in the file.
        for row in reader:
            rows += 1                 # SYNTAX: "x += 1" means "x = x + 1"
            # hotels.get(name, 0) gives the current count, or 0 if the
            # hotel is not in the dictionary yet; then we add 1.
            hotels[row["hotel"]] = hotels.get(row["hotel"], 0) + 1
            years.add(row["arrival_date_year"])

    # Print the checks.  "/ 1e6" converts bytes to megabytes (1e6 = 1,000,000)
    # ":.1f" = show 1 decimal place;  ":," = thousands comma.
    print(f"size     : {path.stat().st_size / 1e6:.1f} MB")
    print(f"sha256   : {sha256(path)}")
    # SYNTAX: 'A if condition else B' picks A when the condition is True.
    print(f"rows     : {rows:,}  (paper says {EXPECTED_ROWS:,})"
          f"  -> {'OK' if rows == EXPECTED_ROWS else 'MISMATCH'}")
    print(f"columns  : {len(columns)}")    # len() = how many items
    print(f"hotels   : {hotels}")
    print(f"years    : {sorted(years)}")   # sorted() puts them in order
    print("column names:")
    for name in columns:
        print(f"  - {name}")


def main() -> None:
    """Run the two steps in order: download, then check."""
    download(URL, RAW_FILE)
    summarise(RAW_FILE)


# Runs main() only when this file is run directly, not when another script
# imports it to reuse its functions. Standard Python habit.
if __name__ == "__main__":
    main()
