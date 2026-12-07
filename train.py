"""ResortIQ pipeline: data -> features -> backtest 3 models -> pick best -> 90-day forecast
-> intervals -> SHAP -> recommendations -> dashboard tables. Run from the repo root:  python train.py
"""

from __future__ import annotations

import json

import joblib
import pandas as pd

from resortiq import config
from resortiq.dashboard import build_dashboard_data
from resortiq.daily import add_occupancy, estimate_capacity, split_holdout
from resortiq.data import load_bookings, load_daily
from resortiq.evaluate import add_interval, residual_bounds, score, validate_forecast, wape
from resortiq.explain import global_importance, shap_values, top_drivers
from resortiq.features import build_features, feature_columns, make_future_frame
from resortiq.models import BASELINE, ML_MODELS, TARGETS, fit_predict, seasonal_naive
from resortiq.recommend import daily_actions, summary

SHORT = {"occupancy_pct": "occupancy", "revenue": "revenue"}
WHAT_IF = "lightgbm_with_pace"   # backtest only: needs live on-the-books data we lack for the future


def backtest(daily: pd.DataFrame, bookings: pd.DataFrame):
    """Train on everything up to the cutoff, predict the last 90 days, score every model."""
    train_days, _, cutoff = split_holdout(daily)
    capacity = estimate_capacity(train_days)                  # training days only: no leakage
    table = build_features(add_occupancy(daily, capacity), bookings)
    train, test = table[table["date"] <= cutoff], table[table["date"] > cutoff]

    preds = {BASELINE: seasonal_naive(add_occupancy(train_days, capacity))}
    for name in ML_MODELS:
        preds[name], _ = fit_predict(name, train, test, feature_columns())
    preds[WHAT_IF], _ = fit_predict("lightgbm", train, test, feature_columns(include_pace=True))

    actual = test[["hotel", "date", *TARGETS]]
    rows, frames = [], []
    for name, p in preds.items():
        merged = actual.merge(p, on=["hotel", "date"], suffixes=("_actual", "_pred"))
        merged["model"] = name
        frames.append(merged)
        for target in TARGETS:
            a, f = merged[f"{target}_actual"], merged[f"{target}_pred"]
            rows.append({"model": name, "target": SHORT[target], "hotel": "All", **score(a, f)})
            for hotel, g in merged.groupby("hotel"):
                rows.append({"model": name, "target": SHORT[target], "hotel": hotel,
                             **score(g[f"{target}_actual"], g[f"{target}_pred"])})
    comparison, holdout = pd.DataFrame(rows), pd.concat(frames, ignore_index=True)

    # Best deployable model = lowest average WAPE over both targets (pace model excluded).
    overall = comparison[(comparison["hotel"] == "All") & (comparison["model"] != WHAT_IF)]
    best = overall.groupby("model")["WAPE"].mean().idxmin()
    info = {"train_period": [str(train["date"].min().date()), str(cutoff.date())],
            "holdout_period": [str(test["date"].min().date()), str(test["date"].max().date())],
            "capacity_rooms_backtest": capacity,
            "training_rows": int(train["occ_lag_364"].notna().sum())}
    return comparison, holdout, best, info


def main() -> None:
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)

    print("1/7 Data (uc1 preprocessing)")
    bookings, cleaning_report = load_bookings()
    daily = load_daily(bookings)

    print("2/7 Backtest: seasonal naive vs Random Forest vs LightGBM on the last 90 days")
    comparison, holdout, best, info = backtest(daily, bookings)

    # Prediction intervals from the best model's holdout errors.
    best_holdout = holdout[holdout["model"] == best]
    bounds = {t: residual_bounds(best_holdout[f"{t}_actual"], best_holdout[f"{t}_pred"], best_holdout["hotel"])
              for t in TARGETS}
    coverage = {}
    for t in TARGETS:
        lo, hi = add_interval(best_holdout[f"{t}_pred"], best_holdout["hotel"], bounds[t],
                              100 if t == "occupancy_pct" else None)
        coverage[SHORT[t]] = round(float(100 * best_holdout[f"{t}_actual"].between(lo, hi).mean()), 1)

    print(f"3/7 Final forecast with {best}: retrain on all history, predict the next 90 days")
    capacity = estimate_capacity(daily)
    full = add_occupancy(daily, capacity)
    table = build_features(make_future_frame(full), bookings)
    history, future = table[table["occupancy_pct"].notna()], table[table["occupancy_pct"].isna()]
    cols = feature_columns()

    explain_name = best if best in ML_MODELS else "lightgbm"   # SHAP needs a tree model
    pred, fitted = fit_predict(explain_name, history, future, cols)
    if best == BASELINE:
        pred = seasonal_naive(full)
    pred = pred.sort_values(["hotel", "date"]).reset_index(drop=True)

    forecast = pd.DataFrame({"date": pred["date"], "hotel": pred["hotel"]})
    for t, name in [("occupancy_pct", "occupancy"), ("revenue", "revenue")]:
        lo, hi = add_interval(pred[t], pred["hotel"], bounds[t], 100 if t == "occupancy_pct" else None)
        forecast[f"predicted_{name}"] = pred[t].round(2)
        forecast[f"{name}_lower"] = pd.Series(lo).round(2).to_numpy()
        forecast[f"{name}_upper"] = pd.Series(hi).round(2).to_numpy()
    forecast["model_name"] = best
    validate_forecast(forecast, history_end=daily["date"].max(), hotels=daily["hotel"].unique())

    print(f"4/7 SHAP explanations ({explain_name})")
    future = future.sort_values(["hotel", "date"]).reset_index(drop=True)
    shap_global, drivers = [], []
    for t in TARGETS:
        values = shap_values(fitted[t], future[cols])
        shap_global.append(global_importance(values, cols).assign(target=SHORT[t]))
        drivers.append(top_drivers(values, future[cols], future[["hotel", "date"]]).assign(target=SHORT[t]))

    print("5/7 Recommendations")
    actions = daily_actions(forecast, full, capacity)

    print("6/7 Saving outputs/ and models/")
    out = config.OUTPUT_DIR
    forecast.to_csv(out / "forecast.csv", index=False)
    comparison.to_csv(out / "model_comparison.csv", index=False)
    holdout.to_csv(out / "backtest.csv", index=False)
    full.to_csv(out / "daily_history.csv", index=False)
    pd.concat(shap_global).to_csv(out / "shap_global.csv", index=False)
    pd.concat(drivers).to_csv(out / "shap_drivers.csv", index=False)
    actions.to_csv(out / "recommendations.csv", index=False)
    summary(actions).to_csv(out / "recommendations_summary.csv", index=False)
    cleaning_report.to_csv(out / "cleaning_report.csv", index=False)
    joblib.dump({"model_name": explain_name, "features": cols, "models": fitted, "capacity": capacity},
                config.MODEL_DIR / "model.joblib")

    metrics = {**info, "selected_model": best, "explained_with": explain_name,
               "capacity_rooms_final": capacity,
               "forecast_period": [str(forecast["date"].min().date()), str(forecast["date"].max().date())],
               "interval_quantiles": list(config.INTERVAL_QUANTILES), "interval_coverage_pct": coverage,
               "holdout_wape": {m: {SHORT[t]: round(wape(g[f"{t}_actual"], g[f"{t}_pred"]), 2) for t in TARGETS}
                                for m, g in holdout.groupby("model")}}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))

    print("7/7 Dashboard tables -> outputs/dashboard/")
    with open(config.RAW_DATA, encoding="utf-8") as fh:
        raw_rows = sum(1 for _ in fh) - 1
    build_dashboard_data(bookings, full, forecast, actions, capacity, metrics, raw_rows)

    all_rows = comparison[comparison["hotel"] == "All"].pivot(index="model", columns="target", values="WAPE")
    print("\nHoldout WAPE % (lower is better):")
    print(all_rows.round(1).to_string())
    print(f"\nSelected model: {best}   80% interval coverage: {coverage}")
    print(f"Forecast {metrics['forecast_period'][0]} to {metrics['forecast_period'][1]} -> outputs/forecast.csv")


if __name__ == "__main__":
    main()
