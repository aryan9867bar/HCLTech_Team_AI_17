"""Step 8 — Export the small tables the dashboard reads (outputs/dashboard/).

The dashboard trains nothing: train.py runs the pipeline and calls build_dashboard_data(),
so the app starts instantly and only reads CSV/JSON files.
"""

from __future__ import annotations

import json
from datetime import date

import numpy as np
import pandas as pd

from . import config

DASHBOARD_DIR = config.OUTPUT_DIR / "dashboard"
LEAD_BINS = [-1, 7, 30, 90, 180, 365, 10_000]
LEAD_LABELS = ["0-7", "8-30", "31-90", "91-180", "181-365", "365+"]


def monthly_profile(daily: pd.DataFrame) -> pd.DataFrame:
    """Average occupancy, rooms, revenue and ADR per hotel and calendar month."""
    d = daily.assign(month=daily["date"].dt.month)
    out = d.groupby(["hotel", "month"]).agg(rooms_occupied=("rooms_occupied", "mean"), revenue=("revenue", "mean"),
                                            occupancy_pct=("occupancy_pct", "mean")).reset_index()
    out["adr"] = out["revenue"] / out["rooms_occupied"]
    return out


def cancel_by(bookings: pd.DataFrame, column: str) -> pd.DataFrame:
    """Cancellation rate (%) and booking count per hotel and group."""
    return (bookings.groupby(["hotel", column], observed=True)["is_canceled"]
            .agg(cancel_pct=lambda s: 100 * s.mean(), bookings="size").reset_index())


def segments(bookings: pd.DataFrame) -> pd.DataFrame:
    """Realised revenue, room-nights, ADR and cancellation rate per hotel and market segment."""
    stayed = bookings[bookings["is_canceled"] == 0].assign(revenue=lambda d: d["adr"] * d["nights"])
    out = stayed.groupby(["hotel", "market_segment"]).agg(revenue=("revenue", "sum"),
                                                          room_nights=("nights", "sum")).reset_index()
    out["adr"] = out["revenue"] / out["room_nights"]
    out["revenue_share_pct"] = 100 * out["revenue"] / out.groupby("hotel")["revenue"].transform("sum")
    cancel = cancel_by(bookings, "market_segment")[["hotel", "market_segment", "cancel_pct"]]
    return out.merge(cancel, on=["hotel", "market_segment"], how="left")


def forecast_monthly(forecast: pd.DataFrame, daily: pd.DataFrame, capacity: dict) -> pd.DataFrame:
    """Forecast per month vs the same weekdays last year (364 days back)."""
    f = forecast.assign(rooms=forecast["predicted_occupancy"] / 100 * forecast["hotel"].map(capacity),
                        month=forecast["date"].dt.strftime("%Y-%m"))
    ly = daily[["hotel", "date", "rooms_occupied", "revenue"]].assign(date=lambda d: d["date"] + pd.Timedelta(days=364))
    f = f.merge(ly, on=["hotel", "date"], how="left")
    out = f.groupby(["hotel", "month"]).agg(
        fc_room_nights=("rooms", "sum"), fc_revenue=("predicted_revenue", "sum"),
        fc_avg_occupancy_pct=("predicted_occupancy", "mean"),
        ly_room_nights=("rooms_occupied", "sum"), ly_revenue=("revenue", "sum")).reset_index()
    out["revenue_vs_ly_pct"] = 100 * (out["fc_revenue"] / out["ly_revenue"] - 1)
    return out


def evidence(bookings: pd.DataFrame, daily: pd.DataFrame, actions: pd.DataFrame) -> dict:
    """Numbers quoted on the Recommendations tab, so every action shows its evidence."""
    ev: dict = {}
    week = actions.assign(week=actions["date"].dt.to_period("W-SUN").dt.start_time)
    weekly = week.groupby(["hotel", "week"]).agg(occ=("predicted_occupancy", "mean"), days=("date", "size"))
    weekly = weekly[weekly["days"] == 7].reset_index()
    for hotel, g in actions.groupby("hotel"):
        tiers = g["demand"].value_counts()
        for tier in ["sell-out risk", "peak", "normal", "soft"]:
            ev[f"{hotel}|{tier}_days"] = int(tiers.get(tier, 0))
        w = weekly[weekly["hotel"] == hotel]
        best, worst = w.loc[w["occ"].idxmax()], w.loc[w["occ"].idxmin()]
        ev[f"{hotel}|best_week"] = f"{best['week']:%d %b} ({best['occ']:.0f}%)"
        ev[f"{hotel}|weakest_week"] = f"{worst['week']:%d %b} ({worst['occ']:.0f}%)"
        ev[f"{hotel}|housekeepers_max"] = int(g["housekeepers_needed"].max())
        ev[f"{hotel}|housekeepers_min"] = int(g["housekeepers_needed"].min())
        ev[f"{hotel}|occ_vs_last_year_pts"] = round(float(g["occ_vs_last_year_pts"].mean()), 1)
        ev[f"{hotel}|review_days"] = int(g["review_closer_to_date"].sum())
        h = daily[daily["hotel"] == hotel]
        weekend = h["date"].dt.dayofweek.isin([4, 5])                      # Friday and Saturday nights
        ev[f"{hotel}|weekend_vs_weekday_rooms_pct"] = round(
            float(100 * (h.loc[weekend, "rooms_occupied"].mean() / h.loc[~weekend, "rooms_occupied"].mean() - 1)), 1)
        adr = h.assign(m=h["date"].dt.month).groupby("m").apply(
            lambda x: x["revenue"].sum() / x["rooms_occupied"].sum(), include_groups=False)
        ev[f"{hotel}|adr_peak_vs_low_month_pct"] = round(float(100 * (adr.max() / adr.min() - 1)), 1)

    lead = bookings["lead_time"]
    ev["all|cancel_rate_lead_<=30d_pct"] = round(float(100 * bookings.loc[lead <= 30, "is_canceled"].mean()), 1)
    ev["all|cancel_rate_lead_>180d_pct"] = round(float(100 * bookings.loc[lead > 180, "is_canceled"].mean()), 1)
    by_seg = bookings.groupby("market_segment")["is_canceled"].mean() * 100
    for seg in ["Online TA", "Groups", "Direct"]:
        ev[f"all|cancel_rate_{seg}_pct"] = round(float(by_seg.get(seg, np.nan)), 1)
    ev["all|cancel_rate_non_refund_pct"] = round(
        float(100 * bookings.loc[bookings["deposit_type"] == "Non Refund", "is_canceled"].mean()), 1)
    cancelled = bookings[bookings["is_canceled"] == 1]
    ev["all|lost_revenue_cancellations_EUR_M"] = round(float((cancelled["adr"] * cancelled["nights"]).sum() / 1e6), 1)
    stayed = bookings[bookings["is_canceled"] == 0]
    for seg, key in [("Direct", "direct_adr"), ("Online TA", "online_ta_adr")]:
        s = stayed[stayed["market_segment"] == seg]
        ev[f"all|{key}"] = round(float((s["adr"] * s["nights"]).sum() / s["nights"].sum()), 1)
    return ev


def build_dashboard_data(bookings: pd.DataFrame, daily: pd.DataFrame, forecast: pd.DataFrame,
                         actions: pd.DataFrame, capacity: dict, metrics: dict, raw_rows: int) -> None:
    """Write every table the dashboard needs to outputs/dashboard/."""
    DASHBOARD_DIR.mkdir(parents=True, exist_ok=True)
    monthly_profile(daily).to_csv(DASHBOARD_DIR / "monthly_profile.csv", index=False)
    lead = bookings.assign(lead_bucket=pd.cut(bookings["lead_time"], LEAD_BINS, labels=LEAD_LABELS))
    cancel_by(lead, "lead_bucket").to_csv(DASHBOARD_DIR / "cancel_by_lead_time.csv", index=False)
    cancel_by(bookings, "deposit_type").to_csv(DASHBOARD_DIR / "cancel_by_deposit.csv", index=False)
    segments(bookings).to_csv(DASHBOARD_DIR / "segments.csv", index=False)
    forecast_monthly(forecast, daily, capacity).to_csv(DASHBOARD_DIR / "forecast_monthly.csv", index=False)

    stayed = bookings[bookings["is_canceled"] == 0]
    meta = {
        "generated_at": str(date.today()),
        "raw_rows": int(raw_rows), "clean_rows": int(len(bookings)),
        "room_nights": int(stayed["nights"].sum()),
        "realised_revenue": round(float((stayed["adr"] * stayed["nights"]).sum()), 2),
        "history_start": str(daily["date"].min().date()), "history_end": str(daily["date"].max().date()),
        "forecast_start": metrics["forecast_period"][0], "forecast_end": metrics["forecast_period"][1],
        "capacity": {h: int(c) for h, c in capacity.items()},
        "selected_model": metrics["selected_model"],
        "interval_width": round(config.INTERVAL_QUANTILES[1] - config.INTERVAL_QUANTILES[0], 2),
        "interval_coverage_pct": metrics["interval_coverage_pct"],
        "cancel_rate_pct": round(float(100 * bookings["is_canceled"].mean()), 1),
        "evidence": evidence(bookings, daily, actions),
    }
    (DASHBOARD_DIR / "meta.json").write_text(json.dumps(meta, indent=2))
