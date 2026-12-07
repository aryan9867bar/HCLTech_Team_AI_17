"""Feature engineering for the 90-day occupancy and revenue forecast.

Leakage rule: every feature for night t uses only information that was known
HORIZON_DAYS (90) days before t. One model can then forecast any of the next
90 days directly, with no recursion and no peeking at the future.

Feature groups
  calendar  day of week, weekend night, month, week/day of year, peak season
  holiday   Portuguese holiday flag, days to/since a holiday, source-market holidays
  lag       same night last year (357/364/371 days back), the week around it,
            the recent 28-day level and its year-over-year trend
  booking   cancellation rate and lead time of recent arrivals
  pace      rooms already on the books 90 days before the night (optional,
            see feature_columns for why it is off by default)

Run `python -m sushantak_features.features` to build the table and save outputs/features.csv.
"""

from __future__ import annotations

import holidays
import numpy as np
import pandas as pd

from . import config

H = config.HORIZON_DAYS
W = config.RECENT_WINDOW_DAYS
TARGETS = {"occupancy_pct": "occ", "revenue": "rev"}

CALENDAR_FEATURES = ["day_of_week", "is_weekend_night", "month", "week_of_year", "day_of_year", "is_peak_season"]
HOLIDAY_FEATURES = ["is_holiday", "days_to_holiday", "days_since_holiday", "source_market_holidays"]
LAG_FEATURES = [f"{s}_lag_{lag}" for s in TARGETS.values() for lag in config.LAG_DAYS] + [
    f"{s}_{name}" for s in TARGETS.values()
    for name in ("lag_364_week_mean", "recent_mean", "recent_mean_last_year", "yoy_trend")]
BOOKING_FEATURES = ["cancel_rate_recent", "lead_time_recent"]
PACE_FEATURES = ["otb_rooms"]


def feature_columns(include_pace: bool = False) -> list[str]:
    """Model input columns.

    Pace (rooms on the books) is a strong signal, but this dataset stops at
    arrivals on 2017-08-31, so it cannot be computed for the real future
    forecast. Use include_pace=True only for backtests, to show what a live
    booking feed from the property management system would add.
    """
    cols = ["hotel_id", *CALENDAR_FEATURES, *HOLIDAY_FEATURES, *LAG_FEATURES, *BOOKING_FEATURES]
    return cols + PACE_FEATURES if include_pace else cols


def _check_contiguous(df: pd.DataFrame) -> None:
    """Lags use row shifts, so each hotel needs exactly one row per day with no gaps."""
    gaps = df.groupby("hotel")["date"].diff().dropna()
    if not (gaps == pd.Timedelta(days=1)).all():
        raise ValueError("daily series must have one row per hotel per day, with no gaps or duplicates")


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    d = out["date"]
    out["day_of_week"] = d.dt.dayofweek                               # 0 = Monday
    out["is_weekend_night"] = d.dt.dayofweek.isin([4, 5]).astype(int)  # Friday and Saturday nights
    out["month"] = d.dt.month
    out["week_of_year"] = d.dt.isocalendar().week.astype(int)
    out["day_of_year"] = d.dt.dayofyear
    out["is_peak_season"] = d.dt.month.isin(config.PEAK_MONTHS).astype(int)
    return out


def _holiday_days(country: str, years: list[int]) -> np.ndarray:
    return np.array(sorted(holidays.country_holidays(country, years=years)), dtype="datetime64[D]")


def add_holiday_features(df: pd.DataFrame) -> pd.DataFrame:
    """Holiday flag and distance for Portugal, plus a count of source-market holidays that night."""
    out = df.copy()
    days = out["date"].to_numpy().astype("datetime64[D]")
    years = list(range(int(out["date"].dt.year.min()) - 1, int(out["date"].dt.year.max()) + 2))
    local = _holiday_days(config.HOLIDAY_COUNTRY, years)

    next_holiday = local[np.searchsorted(local, days, side="left")]
    prev_holiday = local[np.searchsorted(local, days, side="right") - 1]
    cap = config.HOLIDAY_DISTANCE_CAP
    out["is_holiday"] = np.isin(days, local).astype(int)
    out["days_to_holiday"] = np.minimum((next_holiday - days).astype(int), cap)
    out["days_since_holiday"] = np.minimum((days - prev_holiday).astype(int), cap)
    out["source_market_holidays"] = sum(
        np.isin(days, _holiday_days(country, years)).astype(int) for country in config.SOURCE_MARKETS)
    return out


def add_lag_features(df: pd.DataFrame, horizon: int = H) -> pd.DataFrame:
    """Same-night-last-year lags, the recent level and its year-over-year trend, per hotel.

    Every shift is >= horizon, so a feature never reads a day inside the forecast window.
    """
    if min(config.LAG_DAYS) < horizon:
        raise ValueError(f"all LAG_DAYS must be >= horizon ({horizon}) to avoid leakage")
    out = df.copy()
    g = out.groupby("hotel", sort=False)
    for target, short in TARGETS.items():
        s = g[target]
        for lag in config.LAG_DAYS:
            out[f"{short}_lag_{lag}"] = s.shift(lag)
        # 7 nights centred on the same night last year (t-367 .. t-361): smoother than one day.
        out[f"{short}_lag_364_week_mean"] = s.transform(lambda x: x.shift(361).rolling(7, min_periods=5).mean())
        # Recent level: mean of the W days ending `horizon` days before t.
        out[f"{short}_recent_mean"] = s.transform(lambda x: x.shift(horizon).rolling(W, min_periods=W - 7).mean())
        # The same window one year earlier, and the ratio = year-over-year growth.
        out[f"{short}_recent_mean_last_year"] = s.transform(
            lambda x: x.shift(horizon + 364).rolling(W, min_periods=W - 7).mean())
        ratio = out[f"{short}_recent_mean"] / out[f"{short}_recent_mean_last_year"]
        out[f"{short}_yoy_trend"] = ratio.replace([np.inf, -np.inf], np.nan)
    return out


def add_booking_features(df: pd.DataFrame, bookings: pd.DataFrame, horizon: int = H) -> pd.DataFrame:
    """Cancellation rate and mean lead time of bookings that arrived in the W days ending `horizon` days before t.

    Uses all bookings, cancelled or not. A booking's cancellation is known by its
    arrival date, which is at least `horizon` days before t.
    """
    per_day = (bookings.groupby(["hotel", "arrival_date"])
               .agg(arrivals=("is_canceled", "size"), cancels=("is_canceled", "sum"),
                    lead_sum=("lead_time", "sum"))
               .rename_axis(["hotel", "date"]).reset_index())
    per_day["date"] = per_day["date"].astype("datetime64[ns]")

    stats = df[["hotel", "date"]].merge(per_day, on=["hotel", "date"], how="left")
    stats[["arrivals", "cancels", "lead_sum"]] = stats[["arrivals", "cancels", "lead_sum"]].fillna(0)
    g = stats.groupby("hotel", sort=False)

    def window_sum(col: str) -> pd.Series:
        return g[col].transform(lambda x: x.shift(horizon).rolling(W, min_periods=W).sum())

    arrivals = window_sum("arrivals")
    out = df.copy()
    out["cancel_rate_recent"] = (window_sum("cancels") / arrivals).where(arrivals > 0).to_numpy()
    out["lead_time_recent"] = (window_sum("lead_sum") / arrivals).where(arrivals > 0).to_numpy()
    return out


def add_pace_features(df: pd.DataFrame, bookings: pd.DataFrame, horizon: int = H) -> pd.DataFrame:
    """Rooms on the books for night t as of `horizon` days before t.

    A booking counts if it was made by then (arrival - lead_time) and had not
    been cancelled by then. Nights after the last arrival in the data are NaN,
    because bookings for them are not in the dataset.
    """
    b = bookings[["hotel", "arrival_date", "nights", "lead_time", "is_canceled", "reservation_status_date"]].copy()
    b["booked_on"] = b["arrival_date"] - pd.to_timedelta(b["lead_time"], unit="D")
    b["cancelled_on"] = pd.to_datetime(b["reservation_status_date"]).where(b["is_canceled"] == 1)

    nights = b.loc[b.index.repeat(b["nights"])].copy()
    nights["date"] = nights["arrival_date"] + pd.to_timedelta(nights.groupby(level=0).cumcount(), unit="D")
    as_of = nights["date"] - pd.Timedelta(days=horizon)
    held = (nights["booked_on"] <= as_of) & ~(nights["cancelled_on"] <= as_of)  # NaT compares False

    otb = nights[held].groupby(["hotel", "date"]).size().rename("otb_rooms").reset_index()
    otb["date"] = otb["date"].astype("datetime64[ns]")
    out = df.merge(otb, on=["hotel", "date"], how="left")
    known = out["date"] <= bookings["arrival_date"].max()
    out["otb_rooms"] = out["otb_rooms"].fillna(0).where(known)
    return out


def make_future_frame(daily: pd.DataFrame, horizon: int = H) -> pd.DataFrame:
    """Append `horizon` empty days per hotel after the history, so features can be built for them."""
    future_dates = pd.date_range(daily["date"].max() + pd.Timedelta(days=1), periods=horizon, freq="D")
    future = pd.MultiIndex.from_product([daily["hotel"].unique(), future_dates],
                                        names=["hotel", "date"]).to_frame(index=False)
    return pd.concat([daily, future], ignore_index=True).sort_values(["hotel", "date"]).reset_index(drop=True)


def build_features(daily: pd.DataFrame, bookings: pd.DataFrame, horizon: int = H) -> pd.DataFrame:
    """Full feature table: one row per hotel per night, targets plus every feature group.

    `daily` needs hotel, date, occupancy_pct and revenue (targets may be NaN for
    future days, see make_future_frame). `bookings` is the output of clean_bookings.
    Rows early in the history have NaN lags; the model module decides how to handle them.
    """
    df = daily.sort_values(["hotel", "date"]).reset_index(drop=True)
    df["date"] = df["date"].astype("datetime64[ns]")
    _check_contiguous(df)
    df["hotel_id"] = df["hotel"].map({h: i for i, h in enumerate(sorted(df["hotel"].unique()))})
    df = add_calendar_features(df)
    df = add_holiday_features(df)
    df = add_lag_features(df, horizon)
    df = add_booking_features(df, bookings, horizon)
    df = add_pace_features(df, bookings, horizon)
    return df


def main() -> None:
    from kshitiz_preprocessing.daily import add_occupancy, build_daily_series, estimate_capacity
    from kshitiz_preprocessing.data import clean_bookings, load_data

    bookings, _ = clean_bookings(load_data())
    daily = build_daily_series(bookings)
    daily = add_occupancy(daily, estimate_capacity(daily))
    table = build_features(make_future_frame(daily), bookings)

    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(config.OUTPUT_DIR / "features.csv", index=False)

    cols = feature_columns(include_pace=True)
    history = table[table["occupancy_pct"].notna()]
    future = table[table["occupancy_pct"].isna()]
    usable = history[feature_columns()].notna().all(axis=1)
    print(f"Feature table: {len(table):,} rows x {len(cols)} features -> outputs/features.csv")
    print(f"History rows: {len(history):,}  (complete feature rows for training: {usable.sum():,})")
    print(f"Future rows:  {len(future):,}  ({future['date'].min().date()} to {future['date'].max().date()})")
    print("\nMissing values per feature (history | future):")
    for c in cols:
        print(f"  {c:<32} {history[c].isna().mean():>6.1%} | {future[c].isna().mean():>6.1%}")


if __name__ == "__main__":
    main()
