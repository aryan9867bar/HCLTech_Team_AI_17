"""Feature engineering for the 90-day forecast.

Leakage rule: every feature for night t uses only information known HORIZON_DAYS (90)
days before t. One model can then forecast any of the next 90 days directly, with no
recursion and no peeking.

  calendar  day of week, weekend night, month, week/day of year, peak season
  holiday   Portuguese holiday flag, days to/since a holiday, source-market holidays
  lag       same night last year (357/364/371 days back), the week around it,
            the recent 28-day level and its year-over-year trend
  booking   cancellation rate and lead time of recent arrivals
  pace      rooms on the books 90 days before the night (backtest only, see feature_columns)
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
    """Model inputs. Pace is off by default: the data stops at arrivals on 2017-08-31,
    so bookings for the real forecast window are not in the dataset."""
    cols = ["hotel_id", *CALENDAR_FEATURES, *HOLIDAY_FEATURES, *LAG_FEATURES, *BOOKING_FEATURES]
    return cols + PACE_FEATURES if include_pace else cols


def _check_contiguous(df: pd.DataFrame) -> None:
    gaps = df.groupby("hotel")["date"].diff().dropna()
    if not (gaps == pd.Timedelta(days=1)).all():
        raise ValueError("daily series must have one row per hotel per day, with no gaps or duplicates")


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    d = out["date"]
    out["day_of_week"] = d.dt.day_of_week
    out["is_weekend_night"] = d.dt.day_of_week.isin([4, 5]).astype(int)  # Friday and Saturday nights
    out["month"] = d.dt.month
    out["week_of_year"] = d.dt.isocalendar().week.astype(int)
    out["day_of_year"] = d.dt.day_of_year
    out["is_peak_season"] = d.dt.month.isin(config.PEAK_MONTHS).astype(int)
    return out


def _holiday_days(country: str, years: list[int]) -> np.ndarray:
    return np.array(sorted(holidays.country_holidays(country, years=years)), dtype="datetime64[D]")


def add_holiday_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    days = out["date"].to_numpy().astype("datetime64[D]")
    years = list(range(int(out["date"].dt.year.min()) - 1, int(out["date"].dt.year.max()) + 2))
    local = _holiday_days(config.HOLIDAY_COUNTRY, years)
    next_h = local[np.searchsorted(local, days, side="left")]
    prev_h = local[np.searchsorted(local, days, side="right") - 1]
    cap = config.HOLIDAY_DISTANCE_CAP
    out["is_holiday"] = np.isin(days, local).astype(int)
    out["days_to_holiday"] = np.minimum((next_h - days).astype(int), cap)
    out["days_since_holiday"] = np.minimum((days - prev_h).astype(int), cap)
    out["source_market_holidays"] = sum(
        np.isin(days, _holiday_days(c, years)).astype(int) for c in config.SOURCE_MARKETS)
    return out


def add_lag_features(df: pd.DataFrame, horizon: int = H) -> pd.DataFrame:
    if min(config.LAG_DAYS) < horizon:
        raise ValueError(f"all LAG_DAYS must be >= horizon ({horizon}) to avoid leakage")
    out = df.copy()
    g = out.groupby("hotel", sort=False)
    for target, short in TARGETS.items():
        s = g[target]
        for lag in config.LAG_DAYS:
            out[f"{short}_lag_{lag}"] = s.shift(lag)
        out[f"{short}_lag_364_week_mean"] = s.transform(lambda x: x.shift(361).rolling(7, min_periods=5).mean())
        out[f"{short}_recent_mean"] = s.transform(lambda x: x.shift(horizon).rolling(W, min_periods=W - 7).mean())
        out[f"{short}_recent_mean_last_year"] = s.transform(
            lambda x: x.shift(horizon + 364).rolling(W, min_periods=W - 7).mean())
        ratio = out[f"{short}_recent_mean"] / out[f"{short}_recent_mean_last_year"]
        out[f"{short}_yoy_trend"] = ratio.replace([np.inf, -np.inf], np.nan)
    return out


def add_booking_features(df: pd.DataFrame, bookings: pd.DataFrame, horizon: int = H) -> pd.DataFrame:
    """Cancellation rate and mean lead time of arrivals in the W days ending `horizon` days before t."""
    per_day = (bookings.groupby(["hotel", "arrival_date"])
               .agg(arrivals=("is_canceled", "size"), cancels=("is_canceled", "sum"), lead_sum=("lead_time", "sum"))
               .rename_axis(["hotel", "date"]).reset_index())
    per_day["date"] = per_day["date"].astype("datetime64[ns]")
    stats = df[["hotel", "date"]].merge(per_day, on=["hotel", "date"], how="left").fillna(
        {"arrivals": 0, "cancels": 0, "lead_sum": 0})
    g = stats.groupby("hotel", sort=False)

    def window_sum(col: str) -> pd.Series:
        return g[col].transform(lambda x: x.shift(horizon).rolling(W, min_periods=W).sum())

    arrivals = window_sum("arrivals")
    out = df.copy()
    out["cancel_rate_recent"] = (window_sum("cancels") / arrivals).where(arrivals > 0).to_numpy()
    out["lead_time_recent"] = (window_sum("lead_sum") / arrivals).where(arrivals > 0).to_numpy()
    return out


def add_pace_features(df: pd.DataFrame, bookings: pd.DataFrame, horizon: int = H) -> pd.DataFrame:
    """Rooms on the books for night t as of `horizon` days before t (made by then, not yet cancelled)."""
    b = bookings[["hotel", "arrival_date", "nights", "booking_date", "is_canceled", "reservation_status_date"]].copy()
    b["cancelled_on"] = pd.to_datetime(b["reservation_status_date"]).where(b["is_canceled"] == 1)
    nights = b.loc[b.index.repeat(b["nights"])].copy()
    nights["date"] = nights["arrival_date"] + pd.to_timedelta(nights.groupby(level=0).cumcount(), unit="D")
    as_of = nights["date"] - pd.Timedelta(days=horizon)
    held = (nights["booking_date"] <= as_of) & ~(nights["cancelled_on"] <= as_of)
    otb = nights[held].groupby(["hotel", "date"]).size().rename("otb_rooms").reset_index()
    otb["date"] = otb["date"].astype("datetime64[ns]")
    out = df.merge(otb, on=["hotel", "date"], how="left")
    out["otb_rooms"] = out["otb_rooms"].fillna(0).where(out["date"] <= bookings["arrival_date"].max())
    return out


def make_future_frame(daily: pd.DataFrame, horizon: int = H) -> pd.DataFrame:
    """Append `horizon` empty days per hotel after the history."""
    future_dates = pd.date_range(daily["date"].max() + pd.Timedelta(days=1), periods=horizon, freq="D")
    future = pd.MultiIndex.from_product([daily["hotel"].unique(), future_dates],
                                        names=["hotel", "date"]).to_frame(index=False)
    future["date"] = future["date"].astype("datetime64[ns]")
    return pd.concat([daily, future], ignore_index=True).sort_values(["hotel", "date"]).reset_index(drop=True)


def build_features(daily: pd.DataFrame, bookings: pd.DataFrame, horizon: int = H) -> pd.DataFrame:
    """Full feature table: one row per hotel per night, targets plus every feature group."""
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
