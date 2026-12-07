"""Evaluation settings."""

from kshitiz_preprocessing.config import HORIZON_DAYS, OUTPUT_DIR  # noqa: F401  (shared values)

INTERVAL_QUANTILES = (0.10, 0.90)  # 80% prediction interval from backtest residuals
