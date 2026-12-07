# Feature Engineering — `sushantak_features/features.py`

## The one rule: no peeking

We forecast up to **90 days ahead**. So every feature for night *t* may only use information known **90 days before t**. One model can then predict any of the next 90 days directly, and the backtest score is honest.

This is why there are **no 7-day or 14-day lags**. On the day we make the forecast, "7 days before" a night that is 60 days away is still in the future. All lags are 357 days or more, and recent-level features end 90 days before the night.

`tests/test_features.py::test_no_future_leakage` proves the rule. It rebuilds the data as it looked on 2017-03-01, removing every booking made after that date, and checks that the features for the next 90 nights are identical.

## Feature list (27 default + 1 optional)

| Group | Feature | Meaning | Why it helps |
|---|---|---|---|
| ID | `hotel_id` | 0 = City Hotel, 1 = Resort Hotel | One global model learns both hotels |
| Calendar | `day_of_week` | 0 = Monday … 6 = Sunday | Weekly pattern |
| | `is_weekend_night` | Friday or Saturday night | Leisure demand peaks on these nights |
| | `month`, `week_of_year`, `day_of_year` | Position in the year | Seasonality |
| | `is_peak_season` | July or August | Summer peak |
| Holiday | `is_holiday` | Portuguese public holiday | Holiday demand |
| | `days_to_holiday`, `days_since_holiday` | Distance to the nearest PT holiday (capped at 30) | Long weekends and build-up |
| | `source_market_holidays` | Holidays that night in PT, GB, FR, ES and DE | Foreign guests travel on their own holidays |
| Lag (×2: `occ_`, `rev_`) | `lag_357`, `lag_364`, `lag_371` | Same weekday last year, and one week either side | Strongest single signal |
| | `lag_364_week_mean` | Mean of the 7 nights around the same night last year | Less noisy than one day |
| | `recent_mean` | Mean of the 28 nights ending 90 days before | Current level of demand |
| | `recent_mean_last_year` | The same window one year earlier | Baseline for the trend |
| | `yoy_trend` | `recent_mean / recent_mean_last_year` | Growth, e.g. City Hotel grew in 2017 |
| Booking | `cancel_rate_recent` | Share of cancelled arrivals in the 28 days ending 90 days before | Cancellation behaviour is changing |
| | `lead_time_recent` | Mean lead time of those arrivals | How early guests book |
| Pace (optional) | `otb_rooms` | Rooms already booked for night *t*, as of 90 days before | Hotels' best short-term signal |

## Why pace is off by default

`otb_rooms` ("on the books") needs every booking made for the forecast nights. The dataset stops at arrivals on 2017-08-31, so for the real forecast (September to November 2017) those bookings don't exist and the feature would be empty. Use `feature_columns(include_pace=True)` **only in the backtest**, to show how much a live booking feed would help.

## How the model module uses it

```python
from sushantak_features.features import build_features, feature_columns, make_future_frame

table = build_features(make_future_frame(daily), bookings)   # history + 90 future days
X_cols = feature_columns()                                     # 27 default features
train = table[table["occupancy_pct"].notna()].dropna(subset=X_cols)
future = table[table["occupancy_pct"].isna()]                  # the 90 days to predict
```

The first year of history has no "last year" values, so those rows have NaN lags. Dropping them leaves about one year of training data per hotel. LightGBM can also train on NaNs if more rows are needed.

## Settings (`sushantak_features/config.py`)

`LAG_DAYS`, `RECENT_WINDOW_DAYS`, `PEAK_MONTHS`, `HOLIDAY_COUNTRY`, `SOURCE_MARKETS`, `HOLIDAY_DISTANCE_CAP`. Any lag below `HORIZON_DAYS` raises an error.
