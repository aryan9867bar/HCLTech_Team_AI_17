"""Phase 1 pipeline: clean data, backtest a seasonal-naive baseline, forecast 90 days.

Run from the project root:  python train.py
"""

from __future__ import annotations

import json

import pandas as pd

from aryan_evaluation import config
from harsh_model.baseline import MODEL_NAME, seasonal_naive
from kshitiz_preprocessing.daily import add_occupancy, build_daily_series, estimate_capacity, split_holdout
from kshitiz_preprocessing.data import clean_bookings, load_data, profile_data
from aryan_evaluation.metrics import interval_coverage, residual_bounds, score
from aryan_evaluation.validate import validate_forecast

TARGETS = {"occupancy_pct": "occupancy", "revenue": "revenue"}


def backtest(daily: pd.DataFrame) -> tuple[pd.DataFrame, dict, dict]:
    """Forecast the last 90 days from the days before them and score the result."""
    train, test = split_holdout(daily)
    capacity = estimate_capacity(train)  # training period only: no holdout leakage
    train, test = add_occupancy(train, capacity), add_occupancy(test, capacity)

    pred = seasonal_naive(train, horizon=len(test["date"].unique()))
    bt = test.merge(pred, on=["hotel", "date"], suffixes=("", "_pred"))
    bt = bt.rename(columns={t: f"actual_{t}" for t in TARGETS})
    bt = bt.rename(columns={f"{t}_pred": f"predicted_{t}" for t in TARGETS})

    metrics = {"train_period": [str(train["date"].min().date()), str(train["date"].max().date())],
               "holdout_period": [str(test["date"].min().date()), str(test["date"].max().date())],
               "holdout_days_above_100pct_occupancy": int((test["occupancy_pct"] > 100).sum()),
               "by_target": {}}
    for target, name in TARGETS.items():
        overall = score(bt[f"actual_{target}"], bt[f"predicted_{target}"])
        per_hotel = {h: score(g[f"actual_{target}"], g[f"predicted_{target}"]) for h, g in bt.groupby("hotel")}
        metrics["by_target"][name] = {"overall": overall, "by_hotel": per_hotel}
    return bt, metrics, capacity


def add_intervals(frame: pd.DataFrame, bounds: dict[str, pd.DataFrame], pred_col: str) -> pd.DataFrame:
    """Add lower/upper columns: point forecast + per-hotel residual quantiles, clipped to valid ranges."""
    frame = frame.copy()
    for target in TARGETS:
        b = bounds[target]
        point = frame[pred_col.format(target)]
        upper_cap = 100 if target == "occupancy_pct" else None
        frame[f"{target}_lower"] = (point + frame["hotel"].map(b["low"])).clip(0, upper_cap).clip(upper=point)
        frame[f"{target}_upper"] = (point + frame["hotel"].map(b["high"])).clip(0, upper_cap).clip(lower=point)
    return frame


def main() -> None:
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    raw = load_data()
    profile = profile_data(raw)
    bookings, cleaning_log = clean_bookings(raw)
    daily = build_daily_series(bookings)

    # 1) Backtest on the last 90 days to measure accuracy and size the intervals.
    bt, metrics, backtest_capacity = backtest(daily)
    bounds = {t: residual_bounds(bt, t) for t in TARGETS}
    bt = add_intervals(bt, bounds, pred_col="predicted_{}")
    metrics["interval"] = {
        "method": "per-hotel residual quantiles from the backtest",
        "quantiles": list(config.INTERVAL_QUANTILES),
        "backtest_coverage_pct": {TARGETS[t]: interval_coverage(bt, t) for t in TARGETS},
        "note": "Coverage is measured on the same days the quantiles came from, so it is optimistic.",
    }

    # 2) Final forecast: refit on all history (capacity included) and predict the next 90 days.
    capacity = estimate_capacity(daily)
    full = add_occupancy(daily, capacity)
    fc = seasonal_naive(full)
    clipped = int((fc["occupancy_pct"] > 100).sum())
    fc["occupancy_pct"] = fc["occupancy_pct"].clip(0, 100)
    fc = add_intervals(fc, bounds, pred_col="{}")
    forecast = pd.DataFrame({
        "date": fc["date"], "hotel": fc["hotel"],
        "predicted_occupancy": fc["occupancy_pct"].round(2),
        "occupancy_lower": fc["occupancy_pct_lower"].round(2),
        "occupancy_upper": fc["occupancy_pct_upper"].round(2),
        "predicted_revenue": fc["revenue"].round(2),
        "revenue_lower": fc["revenue_lower"].round(2),
        "revenue_upper": fc["revenue_upper"].round(2),
        "model_name": MODEL_NAME,
    })
    validate_forecast(forecast, history_end=daily["date"].max(), hotels=daily["hotel"].unique())

    metrics.update({
        "model": MODEL_NAME,
        "capacity_rooms": {"backtest": backtest_capacity, "final": capacity},
        "forecast_period": [str(forecast["date"].min().date()), str(forecast["date"].max().date())],
        "forecast_days_clipped_to_100pct": clipped,
        "forecast_revenue_total": {h: round(float(g["predicted_revenue"].sum()), 2)
                                   for h, g in forecast.groupby("hotel")},
    })

    forecast.to_csv(config.OUTPUT_DIR / "forecast.csv", index=False)
    bt.to_csv(config.OUTPUT_DIR / "backtest.csv", index=False)
    daily_out = add_occupancy(daily, capacity)
    daily_out.to_csv(config.OUTPUT_DIR / "daily_history.csv", index=False)
    (config.OUTPUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (config.OUTPUT_DIR / "data_report.json").write_text(
        json.dumps({"profile": profile, "cleaning_log": cleaning_log,
                    "rows_after_cleaning": int(len(bookings))}, indent=2))

    print_summary(profile, cleaning_log, bookings, metrics)


def print_summary(profile, cleaning_log, bookings, metrics) -> None:
    print(f"Loaded {profile['rows']:,} bookings ({profile['arrival_date_min']} to {profile['arrival_date_max']})")
    for step in cleaning_log:
        print(f"  {step['rule']:<42} {step['rows_affected']:>7,} rows")
    print(f"Clean bookings: {len(bookings):,}")
    print(f"Capacity (estimated rooms): {metrics['capacity_rooms']['final']}")
    print(f"\nBacktest {metrics['holdout_period'][0]} to {metrics['holdout_period'][1]} ({MODEL_NAME})")
    print(f"  {'target':<10} {'hotel':<14} {'WAPE':>7} {'MAPE':>7} {'RMSE':>10}")
    for name, m in metrics["by_target"].items():
        for hotel, s in {**m["by_hotel"], "ALL": m["overall"]}.items():
            print(f"  {name:<10} {hotel:<14} {s['WAPE']:>6.1f}% {s['MAPE']:>6.1f}% {s['RMSE']:>10,.1f}")
    cov = metrics["interval"]["backtest_coverage_pct"]
    print(f"80% interval coverage on backtest: occupancy {cov['occupancy']}%, revenue {cov['revenue']}%")
    print(f"\nBaseline WAPE = {metrics['by_target']['occupancy']['overall']['WAPE']:.1f}% (occupancy), "
          f"{metrics['by_target']['revenue']['overall']['WAPE']:.1f}% (revenue)")
    print(f"Forecast {metrics['forecast_period'][0]} to {metrics['forecast_period'][1]} saved to outputs/forecast.csv")


if __name__ == "__main__":
    main()
