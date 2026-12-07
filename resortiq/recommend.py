"""Step 7 — Rule-based business recommendations from the forecast.

Demand is judged against each hotel's OWN history, not a fixed number. Capacity is
the busiest night ever seen, so a fixed "90% = high" would flag most of the year.
Instead:
  sell-out risk  forecast >= 97%                 -> close discounts, minimum stay, manage overbooking
  peak           forecast >= hotel's 75th pct    -> raise rates
  soft           forecast <  hotel's 25th pct    -> promotion / packages
  normal         otherwise                       -> keep rates; act on a rising trend
Rules are simple on purpose: a manager can read and challenge each one.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


def demand_thresholds(history: pd.DataFrame) -> pd.DataFrame:
    """Per hotel: 25th and 75th percentile of historical daily occupancy."""
    q = history.groupby("hotel")["occupancy_pct"].quantile([config.LOW_QUANTILE, config.HIGH_QUANTILE]).unstack()
    q.columns = ["low", "high"]
    return q


def daily_actions(forecast: pd.DataFrame, history: pd.DataFrame, capacity: dict[str, int]) -> pd.DataFrame:
    """One row per hotel per day: demand tier, action, staffing, change vs last year."""
    f = forecast.sort_values(["hotel", "date"]).copy()
    q = demand_thresholds(history)
    low, high = f["hotel"].map(q["low"]), f["hotel"].map(q["high"])

    f["expected_rooms"] = (f["predicted_occupancy"] / 100 * f["hotel"].map(capacity)).round().astype(int)
    f["housekeepers_needed"] = np.ceil(f["expected_rooms"] / config.ROOMS_PER_HOUSEKEEPER).astype(int)

    # Same date last year (364 days back keeps the weekday).
    ly = history[["hotel", "date", "occupancy_pct", "revenue"]].assign(date=lambda d: d["date"] + pd.Timedelta(days=364))
    f = f.merge(ly.rename(columns={"occupancy_pct": "occ_last_year", "revenue": "rev_last_year"}),
                on=["hotel", "date"], how="left")
    f["occ_vs_last_year_pts"] = (f["predicted_occupancy"] - f["occ_last_year"]).round(1)
    f["revenue_vs_last_year_pct"] = (100 * (f["predicted_revenue"] / f["rev_last_year"] - 1)).round(1)

    week = f.groupby("hotel")["predicted_occupancy"].transform(lambda x: x.rolling(7, min_periods=1).mean())
    f["trend_pts_vs_last_week"] = (week - week.groupby(f["hotel"]).shift(7)).round(1)

    f["demand"] = np.select(
        [f["predicted_occupancy"] >= config.SELLOUT_OCCUPANCY, f["predicted_occupancy"] >= high,
         f["predicted_occupancy"] < low], ["sell-out risk", "peak", "soft"], "normal")
    f["action"] = np.select(
        [f["demand"] == "sell-out risk", f["demand"] == "peak", f["demand"] == "soft",
         f["trend_pts_vs_last_week"] >= config.RISING_TREND_PTS,
         f["trend_pts_vs_last_week"] <= -config.RISING_TREND_PTS],
        ["Close discount channels, set minimum stay, manage overbooking against cancellations; full staffing",
         "Raise rates and limit discounts; full staffing",
         "Run a promotion or package; target direct and repeat guests; reduce staffing",
         "Demand rising: schedule extra staff and stock in advance",
         "Demand easing: start a targeted offer early"],
        "Keep current rates and staffing")
    f["review_closer_to_date"] = (f["occupancy_upper"] - f["occupancy_lower"]) > config.WIDE_INTERVAL_PTS
    return f[["hotel", "date", "predicted_occupancy", "occupancy_lower", "occupancy_upper", "predicted_revenue",
              "occ_vs_last_year_pts", "revenue_vs_last_year_pct", "expected_rooms", "housekeepers_needed",
              "trend_pts_vs_last_week", "demand", "action", "review_closer_to_date"]]


def summary(actions: pd.DataFrame) -> pd.DataFrame:
    """Per hotel: headline numbers for the 90-day window."""
    out = actions.groupby("hotel").agg(
        avg_occupancy=("predicted_occupancy", "mean"),
        total_revenue=("predicted_revenue", "sum"),
        avg_occ_vs_last_year_pts=("occ_vs_last_year_pts", "mean"),
        peak_housekeepers=("housekeepers_needed", "max"))
    counts = actions.groupby(["hotel", "demand"]).size().unstack(fill_value=0)
    for tier in ["sell-out risk", "peak", "normal", "soft"]:
        out[f"{tier}_days"] = counts.get(tier, 0)
    return out.round(1).reset_index()
