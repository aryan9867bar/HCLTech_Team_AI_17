"""
STEP 4 - ADD CALENDAR AND HOLIDAY FEATURES
==========================================

WHY THIS STEP
  Occupancy depends heavily on WHEN a day is: weekends, summer, Easter,
  Christmas. The judges name "holidays" and "seasonality" as expected
  features. This step adds those columns to the daily table.

  IMPORTANT: every feature here is KNOWN IN ADVANCE. On 1 June we already
  know that 15 August is a Monday, in summer, and a public holiday. That
  matters because we forecast 90 days ahead: a feature we would only know
  on the day itself (like "rooms sold yesterday") cannot be used for a day
  that is still 90 days away. Those "lag" features are handled carefully in
  the modelling step, not here.

WHAT THIS FILE ADDS (per hotel per day)
  Calendar:
    day_of_week (0=Mon..6=Sun), is_weekend, month, quarter, week_of_year,
    day_of_year, season
  Portugal public holidays (the hotels are in Portugal):
    is_pt_holiday, pt_holiday_name, is_pt_holiday_window (holiday +/- 1
    day, catches long weekends), days_to_next_pt_holiday,
    days_since_last_pt_holiday
  Guests' home-country holidays:
    source_market_holidays = how many of the main guest countries
    (UK, Spain, France, Germany, Ireland, Italy) have a public holiday that
    day. Many guests are foreign (Resort: 21% British, 11% Spanish), and
    they travel when THEY have a day off.

INPUT   uc1/data/processed/daily_hotel.csv      (from step 3)
OUTPUT  uc1/data/processed/daily_features.csv   same rows + new columns

NEEDS   pip install holidays   (listed in uc1/requirements.txt)

HOW TO RUN (from the repo root folder HCLTech_Team_01):
    python uc1/preprocessing/add_calendar_features.py
"""

# ---------------------------------------------------------------------------
# IMPORTS
# ---------------------------------------------------------------------------
from pathlib import Path

# holidays = a free library that knows the public holidays of ~150 countries
# for any year, including moved/suspended ones (Portugal suspended 4
# holidays in 2013-2015; the library knows 2015 had 9, not 13).
import holidays
import pandas as pd

# ---------------------------------------------------------------------------
# SETTINGS
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DAILY_FILE = ROOT / "data" / "processed" / "daily_hotel.csv"
FEATURES_FILE = ROOT / "data" / "processed" / "daily_features.csv"

# Main home countries of guests who actually stayed (from hotels_clean.csv):
#   Resort: PRT 35%, GBR 21%, ESP 11%, IRL 6%, FRA 5%, DEU 4%
#   City  : PRT 23%, FRA 15%, DEU 11%, GBR 8%, ESP 7%, ITA 5%
# Portugal itself is handled separately (is_pt_holiday), so it is not here.
# The library uses 2-letter country codes (GB = United Kingdom).
SOURCE_MARKETS = ["GB", "ES", "FR", "DE", "IE", "IT"]

# Month number -> season name (meteorological seasons, Northern Hemisphere).
# SYNTAX: a dictionary mapping each key (month) to a value (season).
SEASON_OF_MONTH = {12: "winter", 1: "winter", 2: "winter",
                   3: "spring", 4: "spring", 5: "spring",
                   6: "summer", 7: "summer", 8: "summer",
                   9: "autumn", 10: "autumn", 11: "autumn"}


# ---------------------------------------------------------------------------
# FUNCTIONS
# ---------------------------------------------------------------------------
def add_calendar(df: pd.DataFrame) -> pd.DataFrame:
    """Columns that come straight from the date."""
    df = df.copy()
    # SYNTAX: .dt gives access to date parts of a date column
    # (.dt.dayofweek, .dt.month, ...). Works on the whole column at once.
    d = df["date"].dt
    df["day_of_week"] = d.dayofweek                  # 0 = Monday ... 6 = Sunday
    # .isin([5, 6]) -> True for Saturday/Sunday; .astype(int) -> 1/0.
    # Models need numbers, so True/False becomes 1/0.
    df["is_weekend"] = d.dayofweek.isin([5, 6]).astype(int)
    df["month"] = d.month
    df["quarter"] = d.quarter
    # isocalendar().week = week number 1-53 (international ISO standard).
    df["week_of_year"] = d.isocalendar().week.astype(int)
    df["day_of_year"] = d.dayofyear
    # .map(dictionary) looks up each month in SEASON_OF_MONTH.
    df["season"] = d.month.map(SEASON_OF_MONTH)
    return df


def portugal_holiday_table(years: list[int]) -> pd.DataFrame:
    """One row per Portuguese public holiday: date and English name."""
    # holidays.PT(...) behaves like a dictionary {date: name}.
    # language="en_US" gives English names instead of Portuguese.
    pt = holidays.PT(years=years, language="en_US")
    # pd.to_datetime makes sure the dates are the same type as df["date"].
    return pd.DataFrame({"date": pd.to_datetime(list(pt.keys())),
                         "pt_holiday_name": list(pt.values())})


def add_portugal_holidays(df: pd.DataFrame) -> pd.DataFrame:
    """is_pt_holiday, its name, a +/-1 day window, and days to/from the
    nearest holiday (demand often rises BEFORE a holiday)."""
    df = df.copy()
    # One year extra on each side, so "days to next holiday" still works
    # near the edges of our date range.
    # SYNTAX: range(a, b) = a, a+1, ..., b-1 ; list(...) makes it a list.
    years = list(range(df["date"].dt.year.min() - 1, df["date"].dt.year.max() + 2))
    hol = portugal_holiday_table(years)
    # pandas can store dates at different precisions (seconds vs
    # microseconds). merge_asof below refuses to join two different
    # precisions, so we give the holiday dates the SAME type as our dates.
    hol["date"] = hol["date"].astype(df["date"].dtype)

    # Attach the holiday name to matching dates (left merge keeps all days;
    # non-holidays get NaN, which we fill with "none").
    df = df.merge(hol, on="date", how="left")
    df["is_pt_holiday"] = df["pt_holiday_name"].notna().astype(int)
    df["pt_holiday_name"] = df["pt_holiday_name"].fillna("none")

    # Window: the holiday itself, the day before, or the day after.
    # SYNTAX: a set {...} allows a very fast "is this date in it?" check.
    hol_days = set(hol["date"])
    one_day = pd.Timedelta(days=1)
    df["is_pt_holiday_window"] = (
        df["date"].isin(hol_days)
        | (df["date"] + one_day).isin(hol_days)    # tomorrow is a holiday
        | (df["date"] - one_day).isin(hol_days)    # yesterday was a holiday
    ).astype(int)                                  # SYNTAX: | means OR

    # Days until the next holiday / since the last one.
    # pd.merge_asof matches each day to the NEAREST holiday date in one
    # direction ("forward" = next, "backward" = previous). Both tables must
    # be sorted by date first.
    hol_sorted = hol[["date"]].sort_values("date").rename(columns={"date": "hol_date"})
    days = df[["date"]].drop_duplicates().sort_values("date")
    nxt = pd.merge_asof(days, hol_sorted, left_on="date", right_on="hol_date",
                        direction="forward")
    prv = pd.merge_asof(days, hol_sorted, left_on="date", right_on="hol_date",
                        direction="backward")
    days["days_to_next_pt_holiday"] = (nxt["hol_date"] - nxt["date"]).dt.days.values
    days["days_since_last_pt_holiday"] = (prv["date"] - prv["hol_date"]).dt.days.values
    return df.merge(days, on="date", how="left")


def add_source_market_holidays(df: pd.DataFrame) -> pd.DataFrame:
    """Count how many of the guests' main home countries have a public
    holiday on each date (0 to 6)."""
    df = df.copy()
    years = list(range(df["date"].dt.year.min(), df["date"].dt.year.max() + 1))
    # Start every day at 0, then add 1 for each country on holiday.
    count = pd.Series(0, index=df.index)
    for code in SOURCE_MARKETS:
        # holidays.country_holidays("GB", ...) = UK holidays, as {date: name}
        country_days = pd.to_datetime(list(holidays.country_holidays(code, years=years)))
        count += df["date"].isin(country_days).astype(int)
    df["source_market_holidays"] = count
    return df


def validate(before: pd.DataFrame, after: pd.DataFrame) -> None:
    """Adding columns must never add or lose rows."""
    assert len(before) == len(after), "row count changed"
    assert after.isna().sum().sum() == 0, "missing values in features"
    assert after["is_pt_holiday"].sum() > 0, "no holidays found - check dates"
    print("validation: all checks passed")


def add_features(daily: pd.DataFrame) -> pd.DataFrame:
    """The whole step as one reusable function."""
    out = add_calendar(daily)
    out = add_portugal_holidays(out)
    out = add_source_market_holidays(out)
    out = out.sort_values(["hotel", "date"]).reset_index(drop=True)
    validate(daily, out)
    return out


def main() -> None:
    daily = pd.read_csv(DAILY_FILE, parse_dates=["date"])
    feats = add_features(daily)

    new_cols = [c for c in feats.columns if c not in daily.columns]
    print(f"\nadded {len(new_cols)} columns: {new_cols}")

    # Quick sanity look: is occupancy really different on these days?
    print("\naverage occupancy by group (does the feature matter?):")
    for col in ["is_weekend", "season", "is_pt_holiday_window",
                "source_market_holidays"]:
        # pivot_table: rows = feature value, columns = hotel, cells = mean.
        table = feats.pivot_table(index=col, columns="hotel",
                                  values="occupancy", aggfunc="mean").round(3)
        print(f"\n{col}:\n{table.to_string()}")

    print("\nPortugal holidays in the data:",
          feats.loc[feats["is_pt_holiday"] == 1, "date"].nunique())

    feats.to_csv(FEATURES_FILE, index=False)
    print(f"\nsaved {FEATURES_FILE.relative_to(ROOT.parent)}")


if __name__ == "__main__":
    main()
