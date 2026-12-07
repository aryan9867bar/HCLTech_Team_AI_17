"""Loading, profiling and cleaning of raw booking records."""

from __future__ import annotations

import pandas as pd

from . import config

MONTHS = {m: i for i, m in enumerate(
    ["January", "February", "March", "April", "May", "June", "July",
     "August", "September", "October", "November", "December"], start=1)}

REQUIRED_COLUMNS = [
    "hotel", "is_canceled", "lead_time", "arrival_date_year", "arrival_date_month",
    "arrival_date_day_of_month", "stays_in_weekend_nights", "stays_in_week_nights",
    "adults", "children", "babies", "market_segment", "adr",
]


def load_data(path=config.RAW_DATA) -> pd.DataFrame:
    """Read the raw bookings CSV and add `arrival_date` and `nights` columns."""
    df = pd.read_csv(path)
    missing = set(REQUIRED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Input data is missing columns: {sorted(missing)}")

    df["arrival_date"] = pd.to_datetime(dict(
        year=df["arrival_date_year"],
        month=df["arrival_date_month"].map(MONTHS),
        day=df["arrival_date_day_of_month"],
    ))
    df["nights"] = df["stays_in_weekend_nights"] + df["stays_in_week_nights"]
    return df


def profile_data(df: pd.DataFrame) -> dict:
    """Summarise data quality before cleaning. The returned dict is saved to disk."""
    missing = df.isna().sum()
    guests = df[["adults", "children", "babies"]].fillna(0).sum(axis=1)
    return {
        "rows": int(len(df)),
        "hotels": {k: int(v) for k, v in df["hotel"].value_counts().items()},
        "arrival_date_min": str(df["arrival_date"].min().date()),
        "arrival_date_max": str(df["arrival_date"].max().date()),
        "missing_values": {c: int(n) for c, n in missing[missing > 0].items()},
        "exact_duplicates": int(df.duplicated().sum()),
        "cancellation_rate": round(float(df["is_canceled"].mean()), 4),
        "zero_night_bookings": int((df["nights"] == 0).sum()),
        "zero_guest_bookings": int((guests == 0).sum()),
        "negative_adr": int((df["adr"] < 0).sum()),
        "adr_above_max": int((df["adr"] > config.MAX_VALID_ADR).sum()),
    }


def clean_bookings(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """Apply documented cleaning rules. Returns the clean frame and a decision log.

    Every rule records how many rows it touched, so the log doubles as an audit
    trail for the readout (docs/DATA_DECISIONS.md explains the reasoning).
    """
    log: list[dict] = []
    df = df.copy()

    def record(rule: str, rows, reason: str) -> None:
        log.append({"rule": rule, "rows_affected": int(rows), "reason": reason})

    n = df.duplicated().sum()
    df = df.drop_duplicates()
    record("drop_exact_duplicates", n,
           "No booking ID exists, so identical rows cannot be told apart; treated as double entries.")

    n = df["children"].isna().sum()
    df["children"] = df["children"].fillna(0)
    record("fill_missing_children_with_0", n, "Very few rows; 0 is by far the most common value.")

    guests = df["adults"] + df["children"] + df["babies"]
    n = (guests == 0).sum()
    df = df[guests > 0]
    record("drop_zero_guest_bookings", n, "A booking with no guests is not a real stay.")

    n = (df["nights"] == 0).sum()
    df = df[df["nights"] > 0]
    record("drop_zero_night_bookings", n, "Day-use bookings occupy no room overnight.")

    bad_adr = (df["adr"] < 0) | (df["adr"] > config.MAX_VALID_ADR)
    n = bad_adr.sum()
    df = df[~bad_adr].copy()
    record("drop_invalid_adr", n,
           f"ADR below 0 or above {config.MAX_VALID_ADR:.0f} per night is a data-entry error.")

    # ADR of 0 is legitimate only for complimentary stays; elsewhere it means "not recorded".
    unrecorded = (df["adr"] == 0) & (df["market_segment"] != "Complementary")
    df.loc[unrecorded, "adr"] = float("nan")
    n = df["adr"].isna().sum()
    month = df["arrival_date"].dt.month
    median = df.groupby(["hotel", month])["adr"].transform("median")
    df["adr"] = df["adr"].fillna(median)
    record("fill_missing_adr_with_hotel_month_median", n,
           "Missing or unrecorded ADR (0 on a non-complimentary booking) replaced by that "
           "hotel's median ADR for the arrival month.")

    if df["adr"].isna().any():
        raise ValueError("ADR still has missing values after imputation")
    return df.reset_index(drop=True), log
