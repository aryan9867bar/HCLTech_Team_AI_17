"""
STEP 1 - PROFILE THE RAW DATA  (look before we change anything)
================================================================

WHAT THIS FILE DOES
  Reads uc1/data/raw/hotels.csv and answers four questions:
    1. How big is the data and what type is each column?
    2. Where are values missing?
    3. Are there duplicate rows?
    4. Are there impossible or suspicious values (negative price, 0 guests...)?
  It does NOT change the data. It only reports. What we find here decides
  what the cleaning step (step 2) must fix.

INPUT   uc1/data/raw/hotels.csv
OUTPUT  printed report on screen
        uc1/data/processed/profile_columns.csv  (one row per column)

HOW TO RUN (from the repo root folder HCLTech_Team_01):
    python uc1/preprocessing/profile_data.py

WHY "PROFILE" FIRST?
  If you clean data before looking at it, you may delete rows that were
  actually fine, or miss real problems. Judges score "Explore and assess
  data quality" as step 1 of the brief.

SYNTAX NOTE - this text block
  Text between three double-quotes at the top of a file is a "docstring".
  Python ignores it when running; it is documentation for humans.
  Lines starting with # are "comments" - also ignored by Python.
"""

# ---------------------------------------------------------------------------
# IMPORTS - bring in tools other people wrote, so we don't write them ourselves
# ---------------------------------------------------------------------------

# SYNTAX: "from X import Y" takes just the thing called Y out of library X.
# Path (from the built-in library pathlib) represents a file/folder path and
# works the same on Windows and Mac/Linux (no worrying about \ vs /).
from pathlib import Path

# SYNTAX: "import X as Y" loads library X and gives it the short name Y.
# pandas is THE Python library for tables. Everyone writes it as "pd".
# A pandas table is called a DataFrame (we name it "df" below).
import pandas as pd


# ---------------------------------------------------------------------------
# SETTINGS - file locations, written once at the top so they are easy to change
# ---------------------------------------------------------------------------

# SYNTAX: __file__ is a special variable = the path of THIS .py file.
#   Path(__file__)      -> .../uc1/preprocessing/profile_data.py
#   .resolve()          -> turn it into a full absolute path
#   .parents[0]         -> .../uc1/preprocessing   (the folder it sits in)
#   .parents[1]         -> .../uc1                 (one folder higher)
# So ROOT points at the uc1 folder no matter where you run the script from.
ROOT = Path(__file__).resolve().parents[1]

# SYNTAX: the "/" operator on a Path joins folder names together.
#   ROOT / "data" / "raw" / "hotels.csv"  ->  .../uc1/data/raw/hotels.csv
# Names in CAPITAL LETTERS are a Python habit meaning "constant - don't change
# this while the program runs".
RAW_FILE = ROOT / "data" / "raw" / "hotels.csv"
OUT_FILE = ROOT / "data" / "processed" / "profile_columns.csv"


# ---------------------------------------------------------------------------
# FUNCTIONS - each one does ONE job. Judges reward "functions instead of
# notebook-only code" because functions can be reused and tested.
# ---------------------------------------------------------------------------

# SYNTAX: "def name(inputs) -> output_type:" defines a function.
#   path: Path          -> the input is called "path" and should be a Path
#   -> pd.DataFrame     -> the function gives back (returns) a DataFrame
# These ": Path" and "-> ..." parts are "type hints": they help the reader,
# Python does not enforce them.
def load_raw(path: Path) -> pd.DataFrame:
    """Read the CSV exactly as it is - no cleaning yet."""
    # pd.read_csv reads a comma-separated file into a DataFrame (a table).
    # Empty cells become NaN ("Not a Number") = pandas' marker for "missing".
    # SYNTAX: "return" sends the result back to whoever called the function.
    return pd.read_csv(path)


def column_profile(df: pd.DataFrame) -> pd.DataFrame:
    """Build a small table with ONE ROW PER COLUMN of the data:
    its type, how many values are missing, how many unique values, an example.
    """
    # SYNTAX: pd.DataFrame({...}) builds a table from a dictionary.
    #   A dictionary is written {"key": value, "key2": value2}.
    #   Each key becomes a column name; each value is that column's contents.
    # Every value below is a pandas "Series" (one column of numbers) whose
    # index (row labels) is the list of column names of df - so pandas lines
    # them up automatically into one row per original column.
    return pd.DataFrame({
        # df.dtypes = the data type of each column:
        #   int64 = whole numbers, float64 = decimal numbers,
        #   str/object = text.
        # .astype(str) turns the type objects into plain text for printing.
        "dtype": df.dtypes.astype(str),

        # df.isna()  -> a True/False table: True where the value is missing.
        # .sum()     -> adds up each column. True counts as 1, False as 0,
        #               so the result = number of missing values per column.
        "missing": df.isna().sum(),

        # Some datasets store missing values as the WORD "NULL" instead of an
        # empty cell. pandas would NOT see that as missing, so we check it.
        #   df.astype(str)   -> turn every cell into text
        #   == "NULL"        -> True where the text is exactly "NULL"
        #   .sum()           -> count per column
        "null_text": (df.astype(str) == "NULL").sum(),

        # .nunique() = number of DIFFERENT values in each column.
        # e.g. hotel has 2 (Resort Hotel, City Hotel).
        "unique": df.nunique(),

        # df.iloc[0] = the first row ("iloc" = select by row position;
        # positions start at 0 in Python). Shows an example value per column.
        "example": df.iloc[0],
    })


def suspicious_values(df: pd.DataFrame) -> dict:
    """Count rows that break simple business rules (common sense checks).
    Returns a dictionary: {rule description: number of rows breaking it}.
    """
    # SYNTAX: df["column_name"] selects one column (a Series).
    # Adding two Series adds them row by row:
    #   weekend nights + week nights = total nights of each booking.
    nights = df["stays_in_weekend_nights"] + df["stays_in_week_nights"]

    # children has 4 missing values (NaN). NaN + a number = NaN, which would
    # hide those rows, so .fillna(0) replaces NaN with 0 just for this sum.
    # (We are NOT changing the data here - only this temporary calculation.)
    guests = df["adults"] + df["children"].fillna(0) + df["babies"]

    # SYNTAX: (df["adr"] < 0) compares every row -> a True/False Series.
    # .sum() counts the Trues = how many rows match the rule.
    # adr = "Average Daily Rate" = the price paid per night (in euros).
    return {
        "price per night (adr) below 0": (df["adr"] < 0).sum(),
        "price per night (adr) exactly 0": (df["adr"] == 0).sum(),
        "price per night (adr) above 1000": (df["adr"] > 1000).sum(),
        "stay of 0 nights": (nights == 0).sum(),
        "booking with 0 guests": (guests == 0).sum(),
        "adults above 10": (df["adults"] > 10).sum(),
        "lead_time above 2 years (730 days)": (df["lead_time"] > 730).sum(),
    }


def main() -> None:
    """Run all checks in order and print the report.
    -> None means this function does not return anything; it just prints.
    """
    df = load_raw(RAW_FILE)

    # --- 1. Size --------------------------------------------------------
    print("=== 1. Size ===")
    # SYNTAX: f"..." is an "f-string": anything inside {curly brackets} is
    # replaced by its value.  {len(df):,}  -> number of rows with a thousands
    # comma (119,390).  df.shape = (rows, columns), so df.shape[1] = columns.
    # "\n" inside a string means "new line".
    print(f"{len(df):,} rows x {df.shape[1]} columns\n")

    # --- 2. Column profile ---------------------------------------------
    print("=== 2. Columns (type, missing, hidden NULL, unique) ===")
    profile = column_profile(df)
    # .to_string() prints the WHOLE table (pandas would otherwise cut it).
    print(profile.to_string(), "\n")
    # Make sure the output folder exists. parents=True creates any missing
    # parent folders; exist_ok=True means "no error if it already exists".
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    # Save the profile table so teammates can open it in Excel.
    profile.to_csv(OUT_FILE)

    # --- 3. Duplicates --------------------------------------------------
    print("=== 3. Duplicates ===")
    # df.duplicated() -> True for every row that is an exact copy of an
    # earlier row. .sum() counts them.
    # CAREFUL: this dataset has no booking ID, so identical rows can be real
    # separate bookings (e.g. a family booking 3 identical rooms). We only
    # COUNT them here; the decision on what to do is made in cleaning.
    print(f"fully identical rows: {df.duplicated().sum():,}\n")

    # --- 4. Suspicious values ------------------------------------------
    print("=== 4. Suspicious values ===")
    # SYNTAX: "for a, b in d.items():" loops over a dictionary, giving the
    # key (a) and the value (b) each time round.
    # {rule:40} pads the text to 40 characters so the numbers line up;
    # {count:>7,} right-aligns the number in 7 spaces with a comma.
    for rule, count in suspicious_values(df).items():
        print(f"{rule:40} {count:>7,}")

    # --- 5. Quick numbers ----------------------------------------------
    print("\n=== 5. Quick numbers ===")
    # is_canceled is 1 (cancelled) or 0 (not). The MEAN of 0/1 values is the
    # share of 1s = the cancellation rate. ":.1%" shows it as a percentage
    # with 1 decimal (0.370 -> 37.0%).
    print(f"cancellation rate: {df['is_canceled'].mean():.1%}")
    print("adr (price per night) summary:")
    # .describe() gives count, mean, std (spread), min, 25%/50%/75% points
    # and max. .round(2) keeps 2 decimals.
    print(df["adr"].describe().round(2).to_string())

    # relative_to(...) shortens the full path for a tidier printout.
    print(f"\nsaved column profile to {OUT_FILE.relative_to(ROOT.parent)}")


# SYNTAX: this "if" is true only when you RUN this file directly
# (python profile_data.py). If another script IMPORTS this file to reuse
# load_raw() etc., main() will NOT run automatically. Standard Python habit.
if __name__ == "__main__":
    main()
