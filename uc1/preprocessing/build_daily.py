"""
STEP 3 - BUILD THE DAILY TABLE  (one row per hotel per day)
===========================================================

WHY THIS STEP
  We predict DAILY occupancy and revenue per hotel. But our data has one row
  per BOOKING. So we turn bookings into nights:
     a booking arriving 10 Aug for 3 nights occupies a room on
     10 Aug, 11 Aug and 12 Aug  ->  3 "room-nights".
  Then we count room-nights per hotel per day = rooms sold that day.

WHAT THIS FILE DOES
  1. Keep only stays that really happened (is_canceled == 0).
  2. "Explode" each stay into one row per night.
  3. Count per hotel per day: rooms sold, guests, room revenue.
  4. Count per hotel per ARRIVAL day: bookings made and how many were
     cancelled (the judges name cancellations as a feature).
  5. Set capacity = the most rooms ever sold in one night (an assumption,
     because the data has no room count).
  6. Calculate occupancy %, ADR and RevPAR.
  7. Cut away days whose counts are incomplete (see START_DATES below).
  8. Validate.

INPUT   uc1/data/processed/hotels_clean.csv   (from step 2)
OUTPUT  uc1/data/processed/daily_hotel.csv    one row per hotel per day

HOW TO RUN (from the repo root folder HCLTech_Team_01):
    python uc1/preprocessing/build_daily.py

KEY WORDS
  room-night  = one room occupied for one night
  rooms_sold  = room-nights on a given date
  occupancy   = rooms_sold / capacity            (0.80 = 80% full)
  ADR         = room revenue / rooms_sold        (average price per sold room)
  RevPAR      = room revenue / capacity          (revenue per AVAILABLE room;
                                                  = occupancy x ADR)
"""

# ---------------------------------------------------------------------------
# IMPORTS
# ---------------------------------------------------------------------------
from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------------------
# SETTINGS
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]                 # the uc1 folder
CLEAN_FILE = ROOT / "data" / "processed" / "hotels_clean.csv"
DAILY_FILE = ROOT / "data" / "processed" / "daily_hotel.csv"

# First day with COMPLETE counts, per hotel. Why not simply 2015-07-01?
#  - Resort Hotel: guests who arrived BEFORE 1 Jul 2015 are not in the data,
#    so the first days look emptier than they were (36, 64, 81... rooms,
#    then ~170). 99% of stays are 14 nights or less, so after 14 days the
#    "missing earlier guests" have all left -> start 2015-07-15.
#  - City Hotel: Jul-Aug 2015 average only 33-110 rooms/night, while the
#    same months in 2016 and 2017 average ~215. That is incomplete
#    recording, not real demand. Complete from 1 Sep 2015, plus the same
#    14-day warm-up (guests from the incomplete August are still in house
#    on 1 Sep: only 96 rooms vs ~200 a few days later) -> start 2015-09-15.
# SYNTAX: a dictionary {key: value}; pd.Timestamp("...") is a single date.
START_DATES = {
    "Resort Hotel": pd.Timestamp("2015-07-15"),
    "City Hotel": pd.Timestamp("2015-09-15"),
}
# Last arrival in the data is 31 Aug 2017. Nights after that are missing
# all later arrivals, so we stop there.
END_DATE = pd.Timestamp("2017-08-31")


# ---------------------------------------------------------------------------
# FUNCTIONS
# ---------------------------------------------------------------------------
def load_clean(path: Path) -> pd.DataFrame:
    """Read the cleaned bookings. parse_dates turns the date text columns
    back into real dates (CSV files store everything as text)."""
    return pd.read_csv(path, parse_dates=["arrival_date", "booking_date"])


def explode_to_nights(bookings: pd.DataFrame) -> pd.DataFrame:
    """Turn each stay into one row per night it occupies a room.

    Example: arrival 10 Aug, total_nights 3  ->  3 rows with
             night = 10 Aug, 11 Aug, 12 Aug.
    """
    # Only stays that happened. is_canceled == 1 covers both "Canceled"
    # and "No-Show" - in both cases no room was occupied.
    stays = bookings[bookings["is_canceled"] == 0]

    # SYNTAX: stays.index.repeat(n) repeats each row label n times
    # (n = that row's total_nights). .loc[...] then picks those rows, so a
    # 3-night stay appears 3 times.
    nights = stays.loc[stays.index.repeat(stays["total_nights"])].copy()

    # For each copy, which night is it? 0 for the first, 1, 2, ...
    # groupby(level=0) groups the copies of the same original booking
    # (they share the same row label); cumcount() numbers them 0, 1, 2...
    night_number = nights.groupby(level=0).cumcount()

    # night date = arrival date + 0, 1, 2 ... days
    nights["date"] = nights["arrival_date"] + pd.to_timedelta(night_number, unit="D")

    # Each row = one room for one night, so its revenue is that night's price.
    nights["guests"] = nights["adults"] + nights["children"] + nights["babies"]
    return nights[["hotel", "date", "adr", "guests"]]


def count_per_day(nights: pd.DataFrame) -> pd.DataFrame:
    """Add up the nights per hotel per date."""
    # SYNTAX: groupby([...]) puts rows with the same hotel AND date together;
    # .agg(new_name=(column, function)) computes one number per group:
    #   size of group     -> rooms sold
    #   sum of guests     -> guests in house
    #   sum of adr        -> room revenue for that night
    # .reset_index() turns hotel and date back into normal columns.
    return (nights.groupby(["hotel", "date"])
            .agg(rooms_sold=("adr", "size"),
                 guests=("guests", "sum"),
                 room_revenue=("adr", "sum"))
            .reset_index())


def count_arrivals(bookings: pd.DataFrame) -> pd.DataFrame:
    """Per hotel per ARRIVAL date: how many bookings were made for that day
    (including ones later cancelled) and how many were cancelled.
    Used later as cancellation features."""
    return (bookings.groupby(["hotel", "arrival_date"])
            .agg(bookings_for_arrival=("is_canceled", "size"),
                 cancelled_for_arrival=("is_canceled", "sum"))
            .reset_index()
            .rename(columns={"arrival_date": "date"}))


def complete_calendar(daily: pd.DataFrame) -> pd.DataFrame:
    """Make sure EVERY day between each hotel's start and END_DATE exists,
    even if nobody stayed (then the counts are 0, not a missing row).
    A forecasting model needs an unbroken daily series."""
    parts = []   # an empty list; we add one table per hotel
    for hotel, start in START_DATES.items():
        # pd.date_range = every single day from start to end
        days = pd.DataFrame({"date": pd.date_range(start, END_DATE, freq="D")})
        days["hotel"] = hotel
        # SYNTAX: .merge(..., how="left") keeps every row of `days` and
        # attaches the matching numbers from `daily` (like Excel VLOOKUP).
        # Days with no match get NaN, which .fillna(0) turns into 0.
        merged = days.merge(daily, on=["hotel", "date"], how="left").fillna(0)
        parts.append(merged)
    # pd.concat stacks the per-hotel tables on top of each other.
    return pd.concat(parts, ignore_index=True)


def add_metrics(daily: pd.DataFrame) -> pd.DataFrame:
    """Capacity, occupancy, ADR and RevPAR."""
    daily = daily.copy()
    # ASSUMPTION (written in DATA_LOG): capacity = the most rooms the hotel
    # ever sold in one night. This guarantees occupancy never goes above
    # 100%. The maximum is close to the 99th percentile (Resort 187 vs 184,
    # City 226 vs 224), so it is not driven by one odd day.
    # SYNTAX: groupby("hotel")["rooms_sold"].transform("max") gives every
    # row the maximum of ITS OWN hotel (same length as the table).
    daily["capacity"] = daily.groupby("hotel")["rooms_sold"].transform("max")

    daily["occupancy"] = daily["rooms_sold"] / daily["capacity"]
    # ADR divides by rooms_sold; on a day with 0 rooms that would be 0/0.
    # .where(condition) keeps the value where True, otherwise NaN, which we
    # then set to 0 - "no rooms sold, no average price".
    daily["adr"] = (daily["room_revenue"] / daily["rooms_sold"]
                    ).where(daily["rooms_sold"] > 0).fillna(0)
    daily["revpar"] = daily["room_revenue"] / daily["capacity"]

    # Share of bookings for that arrival day that got cancelled.
    daily["cancel_rate"] = (daily["cancelled_for_arrival"]
                            / daily["bookings_for_arrival"]
                            ).where(daily["bookings_for_arrival"] > 0).fillna(0)

    # Whole-number columns were turned into decimals by fillna; turn back.
    count_cols = ["rooms_sold", "guests", "capacity",
                  "bookings_for_arrival", "cancelled_for_arrival"]
    daily[count_cols] = daily[count_cols].astype(int)

    # Round only the NUMBER columns to 4 decimals (rounding the date column
    # makes pandas print a warning). select_dtypes("number") picks them.
    num_cols = daily.select_dtypes("number").columns
    daily[num_cols] = daily[num_cols].round(4)
    return daily


def validate(daily: pd.DataFrame) -> None:
    """Checks that must hold. assert stops the program if one fails."""
    assert daily.isna().sum().sum() == 0, "missing values in daily table"
    assert daily["occupancy"].between(0, 1).all(), "occupancy outside 0-100%"
    assert (daily["room_revenue"] >= 0).all(), "negative revenue"
    # One row per hotel per day - no day counted twice.
    assert not daily.duplicated(["hotel", "date"]).any(), "duplicate hotel-day"
    # No missing days inside each hotel's series.
    for hotel, g in daily.groupby("hotel"):
        expected = (END_DATE - START_DATES[hotel]).days + 1
        assert len(g) == expected, f"{hotel}: days missing"
    print("validation: all checks passed")


def build_daily(bookings: pd.DataFrame) -> pd.DataFrame:
    """The whole step as one reusable function."""
    nights = explode_to_nights(bookings)
    daily = count_per_day(nights)
    daily = daily.merge(count_arrivals(bookings), on=["hotel", "date"], how="left")
    daily = complete_calendar(daily)     # also cuts to START/END dates
    daily = add_metrics(daily)
    validate(daily)
    return daily.sort_values(["hotel", "date"]).reset_index(drop=True)


def main() -> None:
    bookings = load_clean(CLEAN_FILE)
    daily = build_daily(bookings)

    print(f"\nrows: {len(daily):,}  (one per hotel per day)")
    # Summary per hotel: date range, capacity and average daily values.
    summary = daily.groupby("hotel").agg(
        first_day=("date", "min"), last_day=("date", "max"), days=("date", "size"),
        capacity=("capacity", "first"),
        avg_occupancy=("occupancy", "mean"), avg_adr=("adr", "mean"),
        avg_revpar=("revpar", "mean"), avg_daily_revenue=("room_revenue", "mean"),
        avg_cancel_rate=("cancel_rate", "mean"),
    )
    # .dt.date shows dates without the "00:00:00" time part.
    summary["first_day"] = summary["first_day"].dt.date
    summary["last_day"] = summary["last_day"].dt.date
    # .T flips rows/columns for easier reading; round numbers to 3 decimals.
    # SYNTAX: .map(f) runs function f on every cell. The lambda says:
    # "if the cell is a decimal number (isinstance(v, float)), round it,
    #  otherwise (dates, whole numbers) leave it as it is".
    print(summary.T.map(lambda v: round(v, 3) if isinstance(v, float) else v)
          .to_string())

    print("\nfirst 5 rows:")
    print(daily.head().to_string(index=False))

    daily.to_csv(DAILY_FILE, index=False)
    print(f"\nsaved {DAILY_FILE.relative_to(ROOT.parent)}")


if __name__ == "__main__":
    main()
