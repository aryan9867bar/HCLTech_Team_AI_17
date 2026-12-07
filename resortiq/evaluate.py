"""Step 5 — Error metrics, prediction intervals and forecast validation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config

FORECAST_COLUMNS = [
    "date", "hotel", "predicted_occupancy", "occupancy_lower", "occupancy_upper",
    "predicted_revenue", "revenue_lower", "revenue_upper", "model_name",
]


def wape(actual, predicted) -> float:
    """Weighted absolute % error = total |error| / total actual. Main metric: robust when values are small."""
    actual, predicted = np.asarray(actual, float), np.asarray(predicted, float)
    return float(100 * np.abs(actual - predicted).sum() / np.abs(actual).sum())


def mape(actual, predicted) -> float:
    """Mean absolute % error, skipping days where actual is 0 (division by zero)."""
    actual, predicted = np.asarray(actual, float), np.asarray(predicted, float)
    mask = actual != 0
    return float(100 * np.mean(np.abs(actual[mask] - predicted[mask]) / np.abs(actual[mask])))


def mae(actual, predicted) -> float:
    """Mean absolute error, in the target's own unit (occupancy points or EUR)."""
    return float(np.mean(np.abs(np.asarray(actual, float) - np.asarray(predicted, float))))


def rmse(actual, predicted) -> float:
    """Root mean squared error: punishes big misses more than MAE."""
    return float(np.sqrt(np.mean((np.asarray(actual, float) - np.asarray(predicted, float)) ** 2)))


def score(actual, predicted) -> dict:
    return {"WAPE": round(wape(actual, predicted), 2), "MAPE": round(mape(actual, predicted), 2),
            "MAE": round(mae(actual, predicted), 2), "RMSE": round(rmse(actual, predicted), 2)}


def residual_bounds(actual: pd.Series, predicted: pd.Series, hotel: pd.Series,
                    quantiles=config.INTERVAL_QUANTILES) -> pd.DataFrame:
    """Per-hotel 10th and 90th percentiles of (actual - predicted) on the holdout."""
    bounds = (actual - predicted).groupby(hotel).quantile(list(quantiles)).unstack()
    bounds.columns = ["low", "high"]
    return bounds


def add_interval(point: pd.Series, hotel: pd.Series, bounds: pd.DataFrame, upper_cap=None):
    """Interval = point forecast + residual quantiles, clipped to valid values."""
    lower = (point + hotel.map(bounds["low"])).clip(0, upper_cap)
    upper = (point + hotel.map(bounds["high"])).clip(0, upper_cap)
    return np.minimum(lower, point), np.maximum(upper, point)


def validate_forecast(forecast: pd.DataFrame, history_end: pd.Timestamp, hotels,
                      horizon: int = config.HORIZON_DAYS) -> None:
    """Stop the run if the forecast breaks a business or format rule."""
    missing = set(FORECAST_COLUMNS) - set(forecast.columns)
    assert not missing, f"forecast is missing columns: {sorted(missing)}"
    assert not forecast[FORECAST_COLUMNS].isna().any().any(), "forecast contains NaN"
    occ = forecast[["predicted_occupancy", "occupancy_lower", "occupancy_upper"]]
    assert ((occ >= 0) & (occ <= 100)).all().all(), "occupancy outside 0-100%"
    assert (forecast[["predicted_revenue", "revenue_lower", "revenue_upper"]] >= 0).all().all(), "negative revenue"
    for lo, mid, hi in [("occupancy_lower", "predicted_occupancy", "occupancy_upper"),
                        ("revenue_lower", "predicted_revenue", "revenue_upper")]:
        assert ((forecast[lo] <= forecast[mid]) & (forecast[mid] <= forecast[hi])).all(), f"{mid} outside interval"
    expected = pd.date_range(history_end + pd.Timedelta(days=1), periods=horizon, freq="D")
    assert set(forecast["hotel"]) == set(hotels), "forecast does not cover every hotel"
    for hotel, g in forecast.groupby("hotel"):
        assert pd.DatetimeIndex(g["date"]).sort_values().equals(expected), f"{hotel}: dates are not the next {horizon} days"
