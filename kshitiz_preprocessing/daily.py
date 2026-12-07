"""Turn bookings into a daily per-hotel series of occupied rooms, occupancy and revenue."""

from __future__ import annotations

import pandas as pd

from . import config


def build_daily_series(bookings: pd.DataFrame) -> pd.DataFrame:
    """One row per hotel per night: occupied rooms and room revenue.

    A booking arriving on day D for N nights occupies one room on nights
    D .. D+N-1 and earns its ADR on each of them. Cancelled bookings are excluded.
    """
    stays = bookings.loc[bookings["is_canceled"] == 0, ["hotel", "arrival_date", "nights", "adr"]]
    nights = stays.loc[stays.index.repeat(stays["nights"])].copy()
    offset = nights.groupby(level=0).cumcount()
    nights["date"] = nights["arrival_date"] + pd.to_timedelta(offset, unit="D")

    daily = (nights.groupby(["hotel", "date"])
             .agg(rooms_occupied=("adr", "size"), revenue=("adr", "sum"))
             .reset_index())

    # Trim the edges: the first days miss guests who arrived before the data starts,
    # and nights after the last arrival date only contain stays already in progress.
    first = bookings["arrival_date"].min() + pd.Timedelta(days=config.WARMUP_DAYS)
    last = bookings["arrival_date"].max()
    full_range = pd.date_range(first, last, freq="D", name="date")

    frames = []
    for hotel, g in daily.groupby("hotel"):
        g = g.set_index("date").reindex(full_range)
        g[["rooms_occupied", "revenue"]] = g[["rooms_occupied", "revenue"]].fillna(0)
        g["hotel"] = hotel
        frames.append(g.reset_index())
    return pd.concat(frames, ignore_index=True)[["hotel", "date", "rooms_occupied", "revenue"]]


def estimate_capacity(daily: pd.DataFrame) -> dict[str, int]:
    """Room count per hotel = the most rooms ever occupied on one night.

    The data has no inventory column, so this is an assumption. Call it on the
    training period only, so the holdout cannot influence it.
    """
    return {h: int(v) for h, v in daily.groupby("hotel")["rooms_occupied"].max().items()}


def add_occupancy(daily: pd.DataFrame, capacity: dict[str, int]) -> pd.DataFrame:
    """Add occupancy as a percentage of estimated capacity."""
    daily = daily.copy()
    daily["occupancy_pct"] = 100 * daily["rooms_occupied"] / daily["hotel"].map(capacity)
    return daily


def split_holdout(daily: pd.DataFrame, days: int = config.HORIZON_DAYS):
    """Time-based split: the last `days` days are the holdout, everything before is training."""
    cutoff = daily["date"].max() - pd.Timedelta(days=days)
    train = daily[daily["date"] <= cutoff].reset_index(drop=True)
    test = daily[daily["date"] > cutoff].reset_index(drop=True)
    return train, test
