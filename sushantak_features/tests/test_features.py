"""Tests for sushantak_features/features.py. Run from the project root:  pytest -q"""

import pandas as pd
import pytest

from sushantak_features import config
from kshitiz_preprocessing.daily import add_occupancy, build_daily_series, estimate_capacity
from kshitiz_preprocessing.data import clean_bookings, load_data
from sushantak_features.features import (add_holiday_features, build_features, feature_columns,
                          make_future_frame)

H = config.HORIZON_DAYS


@pytest.fixture(scope="module")
def data():
    bookings, _ = clean_bookings(load_data())
    daily = build_daily_series(bookings)
    daily = add_occupancy(daily, estimate_capacity(daily))
    return bookings, daily


def test_no_future_leakage(data):
    """Features for the 90 nights after a forecast origin must be identical whether
    or not we know anything that happened after the origin."""
    bookings, daily = data
    origin = pd.Timestamp("2017-03-01")

    full = build_features(daily, bookings)

    # Rebuild the world as it looked on the origin date.
    booked_on = bookings["arrival_date"] - pd.to_timedelta(bookings["lead_time"], unit="D")
    past_bookings = bookings[booked_on <= origin].copy()
    cancelled_later = ((past_bookings["is_canceled"] == 1)
                       & (pd.to_datetime(past_bookings["reservation_status_date"]) > origin)
                       & (past_bookings["arrival_date"] > origin))
    past_bookings.loc[cancelled_later, "is_canceled"] = 0  # not yet cancelled on the origin date
    past_daily = make_future_frame(daily[daily["date"] <= origin])
    past = build_features(past_daily, past_bookings)

    def window(frame):
        mask = (frame["date"] > origin) & (frame["date"] <= origin + pd.Timedelta(days=H))
        return frame.loc[mask].sort_values(["hotel", "date"]).reset_index(drop=True)

    cols = feature_columns(include_pace=True)
    assert len(window(full)) == 2 * H
    pd.testing.assert_frame_equal(window(full)[cols], window(past)[cols], check_dtype=False)


def test_future_rows_have_features(data):
    bookings, daily = data
    table = build_features(make_future_frame(daily), bookings)
    future = table[table["date"] > daily["date"].max()]
    assert len(future) == 2 * H
    assert future["occupancy_pct"].isna().all()
    assert future[feature_columns()].notna().all().all(), "every default feature must exist for future days"


def test_holiday_features():
    df = pd.DataFrame({"hotel": "A", "date": pd.to_datetime(["2016-12-23", "2016-12-25"])})
    out = add_holiday_features(df)
    assert out["is_holiday"].tolist() == [0, 1]
    assert out.loc[0, "days_to_holiday"] == 2
    assert out.loc[1, "days_to_holiday"] == 0


def test_gap_in_daily_series_is_rejected(data):
    bookings, daily = data
    with pytest.raises(ValueError, match="no gaps"):
        build_features(daily.drop(index=daily.index[100]), bookings)
