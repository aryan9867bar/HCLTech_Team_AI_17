"""Step 1 — Data: reuse the team's preprocessing in uc1/preprocessing/.

We do NOT re-implement cleaning here. uc1/preprocessing already does it, with
every decision documented in uc1/DATA_LOG.md:

  profile_data.py  load_raw()    read hotels.csv
  clean_data.py    clean()       fill missing values, drop impossible rows, add dates
  build_daily.py   build_daily() one row per hotel per night: rooms sold, revenue,
                                 per-hotel start dates (City 2015-09-15, Resort 2015-07-15)

This module calls those functions and renames a few columns to the names the
modelling code uses.
"""

from __future__ import annotations

import sys

import pandas as pd

from . import config

# uc1/preprocessing is a folder of scripts (not a package): its files import each
# other by plain name (e.g. `from profile_data import load_raw`), so we put that
# folder on Python's import path once, then import the functions we need.
if str(config.PREPROCESSING_DIR) not in sys.path:
    sys.path.insert(0, str(config.PREPROCESSING_DIR))

from build_daily import build_daily  # noqa: E402  (uc1/preprocessing/build_daily.py)
from clean_data import clean  # noqa: E402  (uc1/preprocessing/clean_data.py)
from profile_data import load_raw  # noqa: E402  (uc1/preprocessing/profile_data.py)


def load_bookings(path=config.RAW_DATA) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Raw CSV -> clean bookings (via uc1). Returns (bookings, cleaning_report).

    Adds `nights` as a short name for uc1's `total_nights`.
    """
    raw = load_raw(path)
    bookings, report = clean(raw)
    bookings = bookings.copy()
    bookings["nights"] = bookings["total_nights"]
    bookings["arrival_date"] = bookings["arrival_date"].astype("datetime64[ns]")
    bookings["booking_date"] = bookings["booking_date"].astype("datetime64[ns]")
    return bookings.reset_index(drop=True), report


def load_daily(bookings: pd.DataFrame) -> pd.DataFrame:
    """Clean bookings -> daily series per hotel (via uc1).

    Keeps only what the models need: hotel, date, rooms_occupied (uc1: rooms_sold)
    and revenue (uc1: room_revenue). Occupancy % is recomputed later from a capacity
    that, in the backtest, is estimated on training days only (no leakage).
    """
    daily = build_daily(bookings)
    daily = daily.rename(columns={"rooms_sold": "rooms_occupied", "room_revenue": "revenue"})
    daily["date"] = daily["date"].astype("datetime64[ns]")
    return daily[["hotel", "date", "rooms_occupied", "revenue"]].sort_values(["hotel", "date"]).reset_index(drop=True)
