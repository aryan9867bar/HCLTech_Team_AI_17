"""Sanity checks on the forecast before it is saved. Any failure stops the run."""

from __future__ import annotations

import pandas as pd

from . import config

FORECAST_COLUMNS = [
    "date", "hotel", "predicted_occupancy", "occupancy_lower", "occupancy_upper",
    "predicted_revenue", "revenue_lower", "revenue_upper", "model_name",
]


def validate_forecast(forecast: pd.DataFrame, history_end: pd.Timestamp,
                      hotels, horizon: int = config.HORIZON_DAYS) -> None:
    """Raise AssertionError if the forecast breaks any business or format rule."""
    missing = set(FORECAST_COLUMNS) - set(forecast.columns)
    assert not missing, f"forecast is missing columns: {sorted(missing)}"
    assert not forecast[FORECAST_COLUMNS].isna().any().any(), "forecast contains NaN values"

    occ = forecast[["predicted_occupancy", "occupancy_lower", "occupancy_upper"]]
    assert ((occ >= 0) & (occ <= 100)).all().all(), "occupancy outside 0-100%"

    rev = forecast[["predicted_revenue", "revenue_lower", "revenue_upper"]]
    assert (rev >= 0).all().all(), "negative revenue in forecast"

    for lo, mid, hi in [("occupancy_lower", "predicted_occupancy", "occupancy_upper"),
                        ("revenue_lower", "predicted_revenue", "revenue_upper")]:
        assert (forecast[lo] <= forecast[mid]).all() and (forecast[mid] <= forecast[hi]).all(), \
            f"{mid} is not inside its interval"

    expected = pd.date_range(history_end + pd.Timedelta(days=1), periods=horizon, freq="D")
    assert set(forecast["hotel"]) == set(hotels), "forecast does not cover every hotel"
    for hotel, g in forecast.groupby("hotel"):
        dates = pd.DatetimeIndex(g["date"]).sort_values()
        assert len(dates) == horizon, f"{hotel}: expected {horizon} days, got {len(dates)}"
        assert dates.equals(expected), f"{hotel}: forecast dates are not the {horizon} days after history"
