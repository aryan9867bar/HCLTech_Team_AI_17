# Data log — Domain 1: Occupancy & Revenue Prediction

Goal (from the brief): predict **occupancy** and **revenue** for the **next 90 days** per resort, then recommend business actions.
This file records what data we need, where it came from, every decision and why.

---

## 1. What we are predicting (the targets)

| Target | Formula | Grain |
|---|---|---|
| Occupancy % | rooms occupied ÷ rooms available | per resort, per day |
| Revenue | sum of room price for every occupied room-night | per resort, per day |

Everything below is collected so we can build these two daily series and explain what drives them.

---

## 2. Data to collect (checklist)

| # | Dataset | Brief's word | Minimum columns | Status |
|---|---|---|---|---|
| 1 | **Bookings** (one row per booking) | Historical bookings | booking_id, resort_id, booking_date, arrival_date, nights, room_type, guests, price_per_night (ADR), channel/segment, country | todo |
| 2 | **Cancellations** (can be columns in #1) | Cancellation history | is_canceled, cancel_date | todo |
| 3 | **Room inventory** | Room inventory | resort_id, room_type, rooms_available (per day or fixed) | todo |
| 4 | **Holidays & events calendar** | Holidays and events | date, country, holiday_name, is_school_holiday | todo |
| 5 | **Resort master** | Resort location | resort_id, city, country, resort_type (beach/city), total_rooms | todo |
| — | Seasonality, demand trends | Seasonal patterns, demand trends | **not collected — derived** from #1 (month, weekday, bookings-on-the-books) | n/a |

Requirements for the history:
- **At least 2 full years, daily** — needed to see yearly seasonality once and test on the next year.
- Dates must be real dates (arrival, booking, cancel) — **lead time = arrival − booking** is a feature the judges name explicitly.

---

## 3. Sources

| Source | Covers | Notes | Status |
|---|---|---|---|
| Dataset from hackathon organisers | #1–#5 | None given (confirmed 2026-12-07) | not available |
| Public proxy: *Hotel Booking Demand* (Antonio, Almeida & Nunes, 2019, *Data in Brief*) | #1, #2, part of #5 | 119,390 bookings, 2 hotels in Portugal (Resort Hotel 40,060 / City Hotel 79,330), arrivals 2015–2017, 32 columns. File `data/raw/hotels.csv` | **downloaded** |
| Python `holidays` package | #4 | Public holidays by country/year | candidate |
| Our own assumption | #3 | Proxy dataset has no room counts → assume capacity per hotel, document it | decide |

GRI is a fictional company, so if organisers give no data we use the public proxy and **say so in the readout**.

---

## 4. Decisions and why

| # | Decision | Why |
|---|---|---|
| D1 | Separate `uc1/` folder, same layout as `uc2/` (`data/raw`, `data/processed`, `preprocessing`) | Keeps domains apart; raw data never edited, cleaned data goes to `processed`. |
| D2 | Use the public *Hotel Booking Demand* dataset as a stand-in for GRI | Organisers gave no data; GRI is fictional. This is real booking data from a resort hotel with the exact features the judges name (lead time, cancellations, ADR). Say so in the readout. |
| D3 | Download from the TidyTuesday copy, check row count = 119,390 and record SHA-256 | Paper's own supplementary file is behind a publisher page; the row-count match proves the copy is complete. The hash lets teammates confirm they have the same file. |
| D4 | ~~`hotels.csv` not committed to git~~ → committed (2026-12-07) | Licence CC BY 4.0 allows sharing with credit; team wanted the raw file in GitHub. |
| D5 | Cleaning (`clean_data.py`): fill `children`→0, `country`→"Unknown", `agent`→0 (= no agent) | Missing `agent` means a direct booking, so it is information, not an error. |
| D6 | Drop the `company` column | 94% missing, too empty to be a feature. |
| D7 | `meal` "Undefined" → "SC" | The dataset paper says both mean "no meal package". |
| D8 | Remove 839 rows (0.70%): price <0 or >1000, 0 nights, 0 guests, >10 adults | Impossible bookings. The >10-adult rows were all cancelled with price 0. Some rows break two rules, so 909 rule hits = 839 rows. |
| D9 | **Keep** 31,994 identical rows | No booking ID, so they can be real separate bookings (for example 3 identical rooms). Deleting them would undercount occupancy. |
| D10 | **Keep** price-0 bookings and cancelled bookings | Free stays still fill rooms. Cancellations are needed for features and are excluded only when counting occupied rooms. |
| D11 | Add `arrival_date`, `booking_date` (= arrival − lead_time), `total_nights` | Real dates are needed to count per day and join holidays. |
| D12 | Daily table (`build_daily.py`): each stay that was not cancelled becomes one row per night, then counted per hotel per day | Turns bookings into rooms sold and room revenue per day, which is what we predict. No-shows count as cancelled (no room occupied). |
| D13 | **Capacity = most rooms ever sold in one night**: Resort 187, City 226 | The data has no room count. The max is close to the 99th percentile (184 / 224), so one odd day does not set it, and occupancy can never go above 100%. |
| D14 | **Start dates:** Resort 2015-07-15, City 2015-09-15. End: 2017-08-31 for both | Resort: guests who arrived before Jul 2015 are not in the data, so we skip a 14-day warm-up (99% of stays are 14 nights or less). City: Jul–Aug 2015 is incompletely recorded (about 33 rooms a night vs about 215 in later summers), plus the same 14-day warm-up. End: no arrivals after 31 Aug 2017. |
| D15 | Result: 1,496 daily rows (City 717 days, Resort 779 days). Average occupancy City 78.6%, Resort 80.6% | Saved as `data/processed/daily_hotel.csv`. |
| D16 | Features (`add_calendar_features.py`): only features **known in advance** (calendar and holidays) | We forecast 90 days ahead, so every feature must be known 90 days before the day. Lag features are handled in the modelling step. |
| D17 | Portugal public holidays from the `holidays` package (v0.110), plus a ±1 day window and days to the next / since the last holiday | The hotels are in Portugal. The package handles the 4 holidays Portugal suspended in 2013–2015. Regional/municipal holidays (for example Lisbon's St Anthony, 13 June) and **school holidays are not included**, which is a limit. |
| D18 | `source_market_holidays` = how many of GB, ES, FR, DE, IE, IT have a public holiday that day | Many guests are foreign (Resort 21% British). They travel on their own days off. |
| D19 | First look: season is the strongest driver (summer about 94–96% vs winter about 53%). Holiday window +3–4 points. Weekend makes almost no difference | The source-market count is noisy because it overlaps with Christmas/Easter (season). The model decides how much it matters. |

---

## 5. How the downloaded columns cover the checklist

| Checklist item | Columns in `hotels.csv` | Gap |
|---|---|---|
| #1 Bookings | `hotel`, `arrival_date_year/month/day_of_month`, `stays_in_weekend_nights` + `stays_in_week_nights`, `adults/children/babies`, `reserved_room_type`, `adr`, `market_segment`, `distribution_channel`, `country`, `customer_type` | No booking date → derive it as **arrival date − `lead_time` days** |
| #2 Cancellations | `is_canceled`, `reservation_status` (Check-Out / Canceled / No-Show), `reservation_status_date` | Cancel date = `reservation_status_date` when status is Canceled |
| #3 Room inventory | — | **Missing** → must assume capacity per hotel |
| #4 Holidays | — | **Missing** → Portugal holidays from `holidays` package (next step) |
| #5 Resort master | `hotel` (Resort / City) | Location only known as "Portugal" (paper: Algarve resort, Lisbon city hotel) |

---

## 6. What our dataset lacks

### Gaps we fix ourselves (in preprocessing)

1. **Room capacity.** The data does not say how many rooms each hotel has. We will use the highest number of rooms ever sold in one night as the capacity, and write this down as an assumption.
2. **Holidays.** The data has no holiday information. We will add Portugal's public holidays using the Python `holidays` package.
3. **Booking date.** The data gives only `lead_time`, not the date the booking was made. We will calculate it as arrival date minus lead time.
4. **Daily table per hotel.** The data has one row per booking, not one row per hotel per day. We will spread each stay that was not cancelled over its nights, then count rooms sold and add up revenue for each hotel and day.
5. **Daily revenue numbers.** The data has only the price per night of each booking (`adr`). We will calculate daily room revenue, ADR and RevPAR from the daily table.

### Limits we cannot fix (we say them in the readout)

6. **Only 2 hotels.** GRI has hundreds of resorts, but this data has only one resort hotel and one city hotel.
7. **Old data.** The bookings are from 2015 to 2017, so the numbers are not current. The data still shows the method.
8. **Short history.** We have about 26 months, so the model sees each season only about twice.
9. **Vague location.** The data only says the hotels are in Portugal. The paper says the resort is in the Algarve and the city hotel is in Lisbon.
10. **Not timeshare data.** These are normal hotel bookings, with no ownership weeks, exchanges or Resort Tokens. We use them as a stand-in for GRI.

### Reviewer suggestion (checked 2026-12-07)

A reviewer suggested daily property-level datasets: AtliQ Hospitality, Tableau Hotel Revenue Performance, DatabaseSample and Ontario hotel statistics. We kept `hotels.csv` because:
- AtliQ has only about 3 months of made-up data. That is too short to train a model and then test a 90-day forecast.
- DatabaseSample is generated data covering 182 days.
- Ontario has only monthly totals for the whole region, with no individual hotels.
- Tableau does not state its date range.
- We can build the daily table the reviewer wants from our own data (gap 4).
