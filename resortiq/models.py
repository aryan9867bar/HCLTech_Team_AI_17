"""Step 4 — Models: seasonal-naive baseline, Random Forest and LightGBM.

The ML models are "direct" global models: one model per target covers both hotels
(hotel_id is a feature) and every day of the 90-day horizon. This works because
every feature is known 90 days ahead (see features.py), so no recursion is needed.
"""

from __future__ import annotations

import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor

from . import config

TARGETS = ["occupancy_pct", "revenue"]
BASELINE = "seasonal_naive"
ML_MODELS = ["random_forest", "lightgbm"]


def seasonal_naive(history: pd.DataFrame, horizon: int = config.HORIZON_DAYS,
                   lag: int = config.SEASONAL_LAG_DAYS) -> pd.DataFrame:
    """Baseline: each forecast day copies the same weekday 52 weeks (364 days) earlier.

    364 days keeps both the season and the weekday. If that day is missing, it falls
    back to the same-weekday mean of the last 4 weeks.
    """
    if horizon > lag:
        raise ValueError("horizon must not exceed the seasonal lag")
    out = []
    for hotel, g in history.groupby("hotel"):
        g = g.set_index("date").sort_index()
        future = pd.date_range(g.index.max() + pd.Timedelta(days=1), periods=horizon, freq="D")
        recent = g.loc[g.index > g.index.max() - pd.Timedelta(days=28), TARGETS]
        weekday_mean = recent.groupby(recent.index.dayofweek).mean()
        for day in future:
            source = day - pd.Timedelta(days=lag)
            values = g.loc[source, TARGETS] if source in g.index else weekday_mean.loc[day.dayofweek]
            out.append({"hotel": hotel, "date": day, **values.to_dict()})
    return pd.DataFrame(out)


def make_model(name: str):
    """Model settings, kept small and regularised: ~1 year of training rows per hotel."""
    if name == "random_forest":
        # Bagging: many deep trees on bootstrap samples, averaged -> low variance.
        return RandomForestRegressor(n_estimators=400, min_samples_leaf=3, max_features=0.5,
                                     n_jobs=-1, random_state=config.RANDOM_STATE)
    if name == "lightgbm":
        # Boosting: small trees added one by one, each fixing the previous errors.
        return LGBMRegressor(n_estimators=600, learning_rate=0.03, num_leaves=15, min_child_samples=10,
                             subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                             random_state=config.RANDOM_STATE, verbose=-1)
    raise ValueError(f"unknown model: {name}")


def training_rows(table: pd.DataFrame, target: str) -> pd.DataFrame:
    """Usable training rows: target known, and a value for the same night last year exists.

    The first year of each hotel has no 'last year', so it is used only as lag input.
    """
    return table[table[target].notna() & table["occ_lag_364"].notna()]


def clip_prediction(target: str, values):
    """Occupancy must stay within 0-100%; revenue cannot be negative."""
    return pd.Series(values).clip(0, 100 if target == "occupancy_pct" else None).to_numpy()


def fit_predict(name: str, train: pd.DataFrame, predict: pd.DataFrame, cols: list[str]) -> tuple[pd.DataFrame, dict]:
    """Train one model per target on `train`, predict `predict`. Returns (predictions, fitted models)."""
    out = predict[["hotel", "date"]].copy()
    fitted = {}
    for target in TARGETS:
        rows = training_rows(train, target)
        fitted[target] = make_model(name).fit(rows[cols], rows[target])
        out[target] = clip_prediction(target, fitted[target].predict(predict[cols]))
    return out, fitted
