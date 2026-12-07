# Data Decisions — Phase 1 Baseline

Every rule below is applied in `kshitiz_preprocessing/data.py` and `kshitiz_preprocessing/daily.py`. Row counts come from the run and are saved in `outputs/data_report.json`.

## Data profile (raw)

| Check | Result |
|---|---|
| Rows | 119,390 bookings, 2 hotels (City 79,330 / Resort 40,060) |
| Arrival dates | 2015-07-01 to 2017-08-31 |
| Missing values | `children` 4, `country` 488, `agent` 16,340, `company` 112,593 |
| Exact duplicate rows | 31,994 |
| Cancellation rate | 37% |
| Zero-night / zero-guest bookings | 715 / 180 |
| Invalid ADR | 1 negative, 1 above 1,000 (5,400) |

`agent`, `company` and `country` are not used by the baseline, so their missing values are left as they are.

## Cleaning rules

| # | Rule | Rows | Why |
|---|---|---|---|
| 1 | Drop exact duplicates | 31,994 | There is no booking ID, so identical rows cannot be told apart. |
| 2 | Fill missing `children` with 0 | 4 | 0 is by far the most common value. |
| 3 | Drop bookings with 0 guests | 166 | Not a real stay. |
| 4 | Drop bookings with 0 nights | 591 | Day use: no room is occupied overnight. |
| 5 | Drop ADR < 0 or > 1,000 | 2 | Data-entry errors. |
| 6 | Fill missing ADR with the hotel's median for the arrival month | 432 | ADR = 0 on a non-complimentary booking means "not recorded". Complimentary stays keep 0. |

Result: 86,637 clean bookings.

**Trade-off on rule 1.** 63% of the duplicates are cancelled, which suggests many are bulk group bookings rather than double entries. Dropping them lowers absolute room counts, but capacity is estimated from the same data, so occupancy percentages stay consistent. Revisit this if a booking ID becomes available.

## From bookings to a daily series

- **Occupied rooms on night D** = number of non-cancelled bookings staying that night (arrival ≤ D < arrival + nights).
- **Revenue on night D** = sum of ADR of those bookings (room revenue, in the dataset's currency, EUR).
- **Edges trimmed:** the first 14 days are dropped because guests who arrived before the data starts are missing. Nights after the last arrival date (2017-08-31) are dropped because they only contain stays already in progress.
- **Capacity (assumption):** the data has no room inventory, so each hotel's capacity is the most rooms ever occupied on one night: City 216, Resort 184. In the backtest, capacity is computed on the training period only (Resort 181), so the holdout cannot leak into it. Because of this, 7 holdout days show occupancy above 100%.

## Baseline model and evaluation

- **Seasonal naive (364 days):** each forecast day copies the same weekday 52 weeks earlier, which matches both the season and the weekday. If that day is missing, it falls back to the same-weekday mean of the last 4 weeks.
- **Backtest:** train up to 2017-06-02, holdout 2017-06-03 to 2017-08-31 (the last 90 days). This is a time-based split with no overlap.
- **Metrics:** WAPE (main metric), MAPE (skips zero days) and RMSE.
- **Prediction interval (80%):** the point forecast plus the 10th and 90th percentiles of per-hotel backtest residuals. Coverage is measured on the same days the percentiles came from, so it is optimistic.

## Output checks (`aryan_evaluation/validate.py`)

Before saving, the run fails if any of these is broken:
- occupancy and its bounds are between 0 and 100%
- revenue is never negative
- there are no NaNs
- lower ≤ point ≤ upper
- every hotel has exactly the 90 days after the last history date
