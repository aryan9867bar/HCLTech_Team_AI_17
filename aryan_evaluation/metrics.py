"""Forecast error metrics and prediction intervals from backtest residuals."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error

from . import config


def wape(actual, predicted) -> float:
    """Weighted absolute percentage error: total absolute error / total actual, in %."""
    actual, predicted = np.asarray(actual, float), np.asarray(predicted, float)
    return float(100 * np.abs(actual - predicted).sum() / np.abs(actual).sum())


def mape(actual, predicted) -> float:
    """Mean absolute percentage error in %, skipping days where actual is 0."""
    actual, predicted = np.asarray(actual, float), np.asarray(predicted, float)
    mask = actual != 0
    return float(100 * np.mean(np.abs(actual[mask] - predicted[mask]) / np.abs(actual[mask])))


def rmse(actual, predicted) -> float:
    return float(np.sqrt(mean_squared_error(actual, predicted)))


def score(actual, predicted) -> dict:
    return {"WAPE": round(wape(actual, predicted), 2),
            "MAPE": round(mape(actual, predicted), 2),
            "RMSE": round(rmse(actual, predicted), 2)}


def residual_bounds(backtest: pd.DataFrame, target: str,
                    quantiles=config.INTERVAL_QUANTILES) -> pd.DataFrame:
    """Per-hotel lower/upper quantiles of (actual - predicted) on the backtest."""
    resid = backtest[f"actual_{target}"] - backtest[f"predicted_{target}"]
    bounds = resid.groupby(backtest["hotel"]).quantile(list(quantiles)).unstack()
    bounds.columns = ["low", "high"]
    return bounds


def interval_coverage(backtest: pd.DataFrame, target: str) -> float:
    """Share of backtest days (in %) whose actual value falls inside the interval."""
    inside = backtest[f"actual_{target}"].between(backtest[f"{target}_lower"], backtest[f"{target}_upper"])
    return round(float(100 * inside.mean()), 1)
