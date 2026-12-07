"""Exploratory data analysis: trends, seasonality, anomalies and booking behaviour.

Run from the repo root:  python -m resortiq.eda   -> outputs/eda/*.png and eda_summary.json
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")  # write files, no window
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import config  # noqa: E402
from .daily import add_occupancy, estimate_capacity  # noqa: E402
from .data import load_bookings, load_daily  # noqa: E402

EDA_DIR = config.OUTPUT_DIR / "eda"
COLORS = {"City Hotel": "#1f77b4", "Resort Hotel": "#ff7f0e"}
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def nights_from_all_arrivals(bookings: pd.DataFrame) -> pd.DataFrame:
    """Rooms occupied per hotel per night over the FULL data range (no start-date trimming),
    to show why the first weeks are cut."""
    stays = bookings.loc[bookings["is_canceled"] == 0, ["hotel", "arrival_date", "nights"]]
    n = stays.loc[stays.index.repeat(stays["nights"])].copy()
    n["date"] = n["arrival_date"] + pd.to_timedelta(n.groupby(level=0).cumcount(), unit="D")
    n = n[n["date"] <= bookings["arrival_date"].max()]
    return n.groupby(["hotel", "date"]).size().rename("rooms").reset_index()


def _save(fig, name: str) -> str:
    path = EDA_DIR / name
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path.name


def plot_trend(all_nights: pd.DataFrame) -> str:
    """Daily rooms occupied + 28-day average; shaded = days excluded as incomplete."""
    fig, ax = plt.subplots(figsize=(11, 4))
    for hotel, g in all_nights.groupby("hotel"):
        g = g.set_index("date")["rooms"]
        ax.plot(g.index, g, color=COLORS[hotel], alpha=0.25, lw=0.8)
        ax.plot(g.index, g.rolling(28, min_periods=7).mean(), color=COLORS[hotel], lw=2, label=f"{hotel} (28-day avg)")
        ax.axvspan(g.index.min(), config_start(hotel), color=COLORS[hotel], alpha=0.08)
    ax.set_title("Rooms occupied per night, 2015–2017 (shaded: incomplete start, excluded)")
    ax.set_ylabel("Rooms occupied")
    ax.legend(loc="lower right")
    return _save(fig, "1_trend.png")


def config_start(hotel: str) -> pd.Timestamp:
    # Start dates set in uc1/preprocessing/build_daily.py (complete counts from here).
    return {"Resort Hotel": pd.Timestamp("2015-07-15"), "City Hotel": pd.Timestamp("2015-09-15")}[hotel]


def plot_by(daily: pd.DataFrame, key: str, labels: list[str], title: str, fname: str, col="occupancy_pct",
            ylabel="Average occupancy %") -> tuple[str, pd.DataFrame]:
    table = daily.groupby([key, "hotel"])[col].mean().unstack()
    fig, ax = plt.subplots(figsize=(9, 3.8))
    x = np.arange(len(table))
    for i, hotel in enumerate(table.columns):
        ax.bar(x + (i - 0.5) * 0.4, table[hotel], width=0.4, color=COLORS[hotel], label=hotel)
    ax.set_xticks(x, [labels[k] for k in range(len(table))])
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.legend()
    return _save(fig, fname), table


def plot_cancellations(bookings: pd.DataFrame) -> tuple[str, pd.DataFrame]:
    bins = [-1, 7, 30, 90, 180, 365, 800]
    labels = ["0–7", "8–30", "31–90", "91–180", "181–365", "365+"]
    b = bookings.assign(lead=pd.cut(bookings["lead_time"], bins, labels=labels))
    table = 100 * b.groupby(["lead", "hotel"], observed=True)["is_canceled"].mean().unstack()
    fig, ax = plt.subplots(figsize=(9, 3.8))
    x = np.arange(len(table))
    for i, hotel in enumerate(table.columns):
        ax.bar(x + (i - 0.5) * 0.4, table[hotel], width=0.4, color=COLORS[hotel], label=hotel)
    ax.set_xticks(x, labels)
    ax.set_xlabel("Days booked in advance (lead time)")
    ax.set_ylabel("Cancelled %")
    ax.set_title("The earlier a booking is made, the more likely it is cancelled")
    ax.legend()
    return _save(fig, "4_cancellation_by_lead_time.png"), table


def year_over_year(daily: pd.DataFrame) -> pd.DataFrame:
    """Jan–Aug 2016 vs Jan–Aug 2017: the only full overlapping window."""
    d = daily[daily["date"].dt.month <= 8]
    t = d.groupby([d["date"].dt.year.rename("year"), "hotel"]).agg(
        occupancy=("occupancy_pct", "mean"), revenue=("revenue", "sum")).unstack("year")
    return t[[(m, y) for m in ("occupancy", "revenue") for y in (2016, 2017)]]


def main() -> None:
    EDA_DIR.mkdir(parents=True, exist_ok=True)
    bookings, _ = load_bookings()
    daily = load_daily(bookings)
    daily = add_occupancy(daily, estimate_capacity(daily))
    daily["month"] = daily["date"].dt.month - 1
    daily["weekday"] = daily["date"].dt.day_of_week
    daily["adr"] = (daily["revenue"] / daily["rooms_occupied"]).where(daily["rooms_occupied"] > 0)

    files = [plot_trend(nights_from_all_arrivals(bookings))]
    f, month_occ = plot_by(daily, "month", MONTHS, "Seasonality: summer peak, winter low", "2_seasonality_month.png")
    files.append(f)
    f, weekday_occ = plot_by(daily, "weekday", DAYS, "Weekly pattern: occupancy by night of the week",
                             "3_weekday.png")
    files.append(f)
    f, cancel = plot_cancellations(bookings)
    files.append(f)
    f, month_adr = plot_by(daily, "month", MONTHS, "Price seasonality: average rate per occupied room",
                           "5_adr_by_month.png", col="adr", ylabel="ADR (EUR)")
    files.append(f)
    yoy = year_over_year(daily)

    summary = {
        "charts": files,
        "occupancy_by_month_pct": month_occ.round(1).set_axis(MONTHS[:len(month_occ)]).to_dict(),
        "occupancy_by_weekday_pct": weekday_occ.round(1).set_axis(DAYS).to_dict(),
        "adr_by_month_eur": month_adr.round(1).set_axis(MONTHS[:len(month_adr)]).to_dict(),
        "cancel_rate_by_lead_time_pct": cancel.round(1).astype(float).to_dict(),
        "cancel_rate_overall_pct": (100 * bookings.groupby("hotel")["is_canceled"].mean()).round(1).to_dict(),
        "non_refundable_cancel_rate_pct": round(
            100 * float(bookings.loc[bookings["deposit_type"] == "Non Refund", "is_canceled"].mean()), 1),
        "jan_aug_2016_vs_2017": {f"{m}_{y}": v for (m, y), v in yoy.round(1).to_dict().items()},
        "anomaly": "City Hotel Jul–Aug 2015 is incompletely recorded (~33 rooms/night vs ~215 in later "
                   "summers), so the City series starts 2015-09-15.",
    }
    (EDA_DIR / "eda_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
