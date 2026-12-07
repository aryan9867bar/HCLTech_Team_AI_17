"""Step 2 — Occupancy and the time-based split.

uc1 sets capacity = most rooms ever sold on one night, over ALL days. For an honest
backtest we re-estimate it on the training days only, so the holdout cannot leak
into the occupancy scale.
"""

from __future__ import annotations

import pandas as pd

from . import config


def estimate_capacity(daily: pd.DataFrame) -> dict[str, int]:
    """Room count per hotel = most rooms occupied on one night (the data has no inventory)."""
    return {h: int(v) for h, v in daily.groupby("hotel")["rooms_occupied"].max().items()}


def add_occupancy(daily: pd.DataFrame, capacity: dict[str, int]) -> pd.DataFrame:
    """occupancy_pct = rooms occupied / capacity x 100."""
    daily = daily.copy()
    daily["occupancy_pct"] = 100 * daily["rooms_occupied"] / daily["hotel"].map(capacity)
    return daily


def split_holdout(daily: pd.DataFrame, days: int = config.HORIZON_DAYS):
    """Train on the past, test on the last `days` days. Returns (train, test, cutoff)."""
    cutoff = daily["date"].max() - pd.Timedelta(days=days)
    return (daily[daily["date"] <= cutoff].reset_index(drop=True),
            daily[daily["date"] > cutoff].reset_index(drop=True), cutoff)
