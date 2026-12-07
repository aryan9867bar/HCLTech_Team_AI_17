"""Tests. Run from the repo root:  pytest -q"""

import numpy as np
import pandas as pd
import pytest

from resortiq import config
from resortiq.daily import add_occupancy, estimate_capacity, split_holdout
from resortiq.data import load_bookings, load_daily
from resortiq.evaluate import mape, rmse, validate_forecast, wape
from resortiq.features import add_holiday_features, build_features, feature_columns, make_future_frame

H = config.HORIZON_DAYS


@pytest.fixture(scope="module")
def data():
    bookings, _ = load_bookings()
    daily = load_daily(bookings)
    return bookings, add_occupancy(daily, estimate_capacity(daily))


def test_daily_series_is_complete(data):
    _, daily = data
    assert not daily.duplicated(["hotel", "date"]).any()
    assert daily["occupancy_pct"].between(0, 100).all()
    assert (daily["revenue"] >= 0).all()
    assert daily.groupby("hotel")["date"].diff().dropna().eq(pd.Timedelta(days=1)).all()


def test_no_future_leakage(data):
    """Features for the 90 nights after an origin must be identical whether or not
    we know anything that happened after the origin."""
    bookings, daily = data
    origin = pd.Timestamp("2017-03-01")
    full = build_features(daily, bookings)

    past_bookings = bookings[bookings["booking_date"] <= origin].copy()
    later = ((past_bookings["is_canceled"] == 1)
             & (pd.to_datetime(past_bookings["reservation_status_date"]) > origin)
             & (past_bookings["arrival_date"] > origin))
    past_bookings.loc[later, "is_canceled"] = 0          # not yet cancelled on the origin date
    past = build_features(make_future_frame(daily[daily["date"] <= origin]), past_bookings)

    def window(frame):
        mask = (frame["date"] > origin) & (frame["date"] <= origin + pd.Timedelta(days=H))
        return frame.loc[mask].sort_values(["hotel", "date"]).reset_index(drop=True)

    cols = feature_columns(include_pace=True)
    assert len(window(full)) == 2 * H
    pd.testing.assert_frame_equal(window(full)[cols], window(past)[cols], check_dtype=False)


def test_future_rows_have_all_features(data):
    bookings, daily = data
    table = build_features(make_future_frame(daily), bookings)
    future = table[table["date"] > daily["date"].max()]
    assert len(future) == 2 * H
    assert future[feature_columns()].notna().all().all()


def test_time_split_has_no_overlap(data):
    _, daily = data
    train, test, cutoff = split_holdout(daily)
    assert train["date"].max() == cutoff < test["date"].min()
    assert test["date"].nunique() == H


def test_holiday_features():
    out = add_holiday_features(pd.DataFrame({"hotel": "A", "date": pd.to_datetime(["2016-12-23", "2016-12-25"])}))
    assert out["is_holiday"].tolist() == [0, 1]
    assert out["days_to_holiday"].tolist() == [2, 0]


def test_metrics_match_hand_calculation():
    actual, pred = np.array([100.0, 50.0, 0.0]), np.array([90.0, 60.0, 5.0])
    assert wape(actual, pred) == pytest.approx(100 * 25 / 150)            # |errors| 10+10+5 over 150
    assert mape(actual, pred) == pytest.approx(100 * (0.1 + 0.2) / 2)     # zero-actual day skipped
    assert rmse(actual, pred) == pytest.approx(np.sqrt((100 + 100 + 25) / 3))


def test_validate_forecast_rejects_bad_occupancy():
    dates = pd.date_range("2017-09-01", periods=H)
    f = pd.DataFrame({"date": dates, "hotel": "A", "predicted_occupancy": 50.0, "occupancy_lower": 40.0,
                      "occupancy_upper": 60.0, "predicted_revenue": 1.0, "revenue_lower": 0.5,
                      "revenue_upper": 2.0, "model_name": "m"})
    validate_forecast(f, pd.Timestamp("2017-08-31"), ["A"])
    f.loc[0, "occupancy_upper"] = 120.0
    with pytest.raises(AssertionError, match="0-100"):
        validate_forecast(f, pd.Timestamp("2017-08-31"), ["A"])


def test_recommendations_use_each_hotels_own_history():
    from resortiq.recommend import daily_actions
    hist_dates = pd.date_range("2016-01-01", periods=400)
    history = pd.DataFrame({"hotel": "A", "date": hist_dates, "revenue": 1000.0,
                            "occupancy_pct": np.linspace(40, 100, len(hist_dates))})   # p25 = 55, p75 = 85
    f = pd.DataFrame({"hotel": "A", "date": pd.date_range("2017-02-05", periods=4), "predicted_revenue": 1000.0,
                      "predicted_occupancy": [98.0, 90.0, 70.0, 50.0]})
    f["occupancy_lower"], f["occupancy_upper"] = f["predicted_occupancy"] - 5, f["predicted_occupancy"] + 2
    out = daily_actions(f, history, {"A": 100})
    assert out["demand"].tolist() == ["sell-out risk", "peak", "normal", "soft"]
    assert out["housekeepers_needed"].tolist() == [7, 6, 5, 4]        # ceil(rooms / 15)


def test_dashboard_tables():
    """Dashboard exports: cancellation rates are percentages and the monthly forecast compares to last year."""
    from resortiq.dashboard import cancel_by, forecast_monthly

    b = pd.DataFrame({"hotel": ["A"] * 4, "deposit_type": ["x", "x", "y", "y"], "is_canceled": [1, 0, 1, 1]})
    c = cancel_by(b, "deposit_type").set_index("deposit_type")
    assert c.loc["x", "cancel_pct"] == 50 and c.loc["y", "cancel_pct"] == 100 and c.loc["y", "bookings"] == 2

    dates = pd.date_range("2017-01-01", periods=3)
    fc = pd.DataFrame({"hotel": "A", "date": dates, "predicted_occupancy": 50.0, "predicted_revenue": 110.0})
    hist = pd.DataFrame({"hotel": "A", "date": dates - pd.Timedelta(days=364), "rooms_occupied": 5,
                         "revenue": 100.0})
    m = forecast_monthly(fc, hist, {"A": 10}).iloc[0]
    assert m["fc_room_nights"] == 15 and m["ly_revenue"] == 300 and round(m["revenue_vs_ly_pct"], 6) == 10
