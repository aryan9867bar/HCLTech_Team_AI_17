"""Seasonal-naive baseline: each day looks like the same weekday 52 weeks earlier."""

from __future__ import annotations

import pandas as pd

from . import config

TARGETS = ["occupancy_pct", "revenue"]
MODEL_NAME = "seasonal_naive_364d"


def seasonal_naive(history: pd.DataFrame, horizon: int = config.HORIZON_DAYS,
                   lag: int = config.SEASONAL_LAG_DAYS) -> pd.DataFrame:
    """Forecast the `horizon` days after the end of `history`, per hotel.

    Each day copies the value from `lag` days earlier (364 keeps the weekday).
    If that day is not in history, it falls back to the mean of the same
    weekday over the last 4 weeks of history.
    """
    if horizon > lag:
        raise ValueError("horizon must not exceed the seasonal lag, or the forecast would need its own output")

    out = []
    for hotel, g in history.groupby("hotel"):
        g = g.set_index("date").sort_index()
        future = pd.date_range(g.index.max() + pd.Timedelta(days=1), periods=horizon, freq="D")
        recent = g.loc[g.index > g.index.max() - pd.Timedelta(days=28), TARGETS]
        weekday_mean = recent.groupby(recent.index.dayofweek).mean()

        rows = []
        for day in future:
            source = day - pd.Timedelta(days=lag)
            values = g.loc[source, TARGETS] if source in g.index else weekday_mean.loc[day.dayofweek]
            rows.append({"hotel": hotel, "date": day, **values.to_dict()})
        out.append(pd.DataFrame(rows))
    return pd.concat(out, ignore_index=True)
