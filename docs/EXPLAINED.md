# ResortIQ — Explained (for the readout and Q&A)

Every step, why we did it, what we considered instead, and the questions evaluators are likely to ask.

---

## 1. The problem in one line
For each hotel, predict **occupancy %** and **room revenue** for **each of the next 90 days**, say **how sure** we are, **why**, and **what to do**.

## 2. Data
**Source:** *Hotel Booking Demand* (Antonio, Almeida & Nunes, 2019), CC BY 4.0. 119,390 bookings, 2 hotels in Portugal (City and Resort), arrivals July 2015 to August 2017. GRI is fictional and no data was provided, so this is a public stand-in with the exact fields the brief names: lead time, cancellations and price (ADR).

**Cleaning** (`uc1/preprocessing/clean_data.py`, decisions D5–D11 in `uc1/DATA_LOG.md`):

| Rule | Rows | Why |
|---|---|---|
| `children` missing → 0 | 4 | Almost surely no children |
| `country` missing → "Unknown" | 488 | Don't guess |
| `agent` missing → 0 | 16,340 | Missing means a direct booking: information, not an error |
| Drop `company` column | — | 94% empty |
| Drop ADR < 0 or > 1,000 | 2 | Impossible price or a typo (5,400 vs median ~95) |
| Drop 0 nights / 0 guests / > 10 adults | 715 / 180 / 12 | Not real stays (some rows break two rules: 839 removed in total) |
| **Keep** 31,994 identical rows | — | No booking ID, so they can be real separate rooms (for example a family booking 3 rooms) |
| **Keep** price-0 and cancelled bookings | — | Free stays still fill rooms; cancellations feed features and are excluded only when counting rooms |

**Q: Why not drop duplicates?** Without a booking ID we can't tell a double entry from 3 identical rooms. Dropping them would undercount occupancy by about a quarter. We state this as an assumption.

## 2b. What the data shows (EDA, `python -m resortiq.eda` → `outputs/eda/`)
- **Seasonality:** about 96% occupancy in July–August vs about 46% in January. This is why "same week last year" is the top driver.
- **Weekday:** weekends add 3–8 points.
- **Growth:** Jan–Aug 2017 vs 2016, City +9.2 pts occupancy and +27% revenue, Resort +5.9 pts and +19%. This is why the year-over-year trend feature matters.
- **Cancellations:** City 41.9%, Resort 28.0%. They rise with lead time (City 12% → 71%), and non-refundable deposits cancel 99.4% of the time, a known quirk of this dataset. This is why cancellation rate and lead time are features and why sell-out days get overbooking advice.
- **Price:** Resort ADR is about €177 in August vs about €50 in winter, so revenue swings more than occupancy.

## 3. Bookings → daily series (`uc1/preprocessing/build_daily.py`)
- A non-cancelled booking arriving on day D for N nights occupies **one room on each night** D … D+N−1 and earns its ADR on each. Counting per hotel per night gives **rooms sold** and **room revenue**.
- **Start dates:** Resort 2015-07-15 (14-day warm-up, because guests who arrived before July 2015 are missing). City 2015-09-15 (July–August 2015 is incompletely recorded: about 33 rooms a night vs about 215 in later summers). **End:** 2017-08-31, the last arrival.
- **Capacity:** the data has no room count, so capacity = **most rooms ever sold in one night** (City 226, Resort 187). That's close to the 99th percentile, so one odd night doesn't set it.

**Q: Isn't capacity leaking into the backtest?** In `resortiq/daily.py`, the backtest re-estimates capacity on **training days only**. The final forecast uses all history.

## 4. The no-leakage rule (most important design decision)
We forecast up to **90 days ahead**. So every feature for night *t* may only use information known **90 days before t**. One model then predicts any of the 90 days directly ("direct" forecasting), with no recursion.

- That's why there are **no 1-, 7- or 14-day lags**: on the day we forecast, "7 days before" a night that is 60 days away is still in the future.
- **Proof:** `test_no_future_leakage` rebuilds the data as it looked on 2017-03-01, removing every booking made after that date and every cancellation that hadn't happened yet, and checks that the features for the next 90 nights are **identical**.

**Q: Why direct and not recursive?** Recursive forecasting feeds predictions back in as inputs, so errors compound over 90 steps. Direct forecasting is simpler and avoids that.

## 5. Features (`resortiq/features.py`, 27 in total)

| Group | Features | Why |
|---|---|---|
| ID | `hotel_id` | One global model learns both hotels and shares seasonality |
| Calendar | day of week, Friday/Saturday night, month, week of year, day of year, peak season (Jul–Aug) | Seasonality is the strongest driver (summer ~95% vs winter ~53%) |
| Holidays | PT holiday, days to/since a holiday, holidays in GB, ES, FR, DE, IE, IT | Long weekends; foreign guests travel on their own holidays |
| Lags (×2: occupancy and revenue) | same weekday last year (357/364/371 days back), the week around it, recent 28-day level (ending 90 days before), the same window last year, year-over-year trend | Last year is the best single signal; the trend captures growth |
| Booking | cancellation rate and lead time of recent arrivals | Booking behaviour changes over time |
| Pace (what-if) | rooms already booked 90 days before the night | Hotels' best short-term signal, but not available for the future window in this data |

## 6. Models (`resortiq/models.py`)

| Model | Idea | Why it's here |
|---|---|---|
| Seasonal naive | Copy the same weekday 52 weeks earlier | The bar to beat. Simple, honest and often strong |
| Random Forest | Many deep trees on bootstrap samples, averaged (bagging) | Robust on small data, low variance, hard to overfit |
| LightGBM | Small trees added one by one, each fixing earlier errors (boosting) | Usually the most accurate on tabular data; fast |

- **One model per target** (occupancy and revenue), covering both hotels.
- **Training rows:** about 588 rows (hotel-days with a "last year" value), up to 2017-06-02. The first year is used only as lag input.
- Predictions are clipped: occupancy to 0–100% and revenue to at least 0.

**Q: Why did Random Forest beat LightGBM?** With only about 600 training rows, boosting overfits more easily; bagging averages away the noise. On larger data LightGBM would likely win, and the pipeline compares them automatically.

**Q: The baseline has lower occupancy WAPE. Why not use it?** The selection uses average WAPE over **both** targets. Random Forest halves the revenue error (13.9% → 6.6%) and has lower occupancy RMSE (5.1 vs 6.2), meaning fewer big misses. The holdout is summer, when both hotels are near full every year, which is the baseline's best case.

## 7. Evaluation (`resortiq/evaluate.py`)
- **Time-based holdout:** train up to 2017-06-02, test on 2017-06-03 to 2017-08-31 (the last 90 days). A random split would let the model see the future.
- **Metrics:**
  - **WAPE** (main): total |error| ÷ total actual. It can't blow up on small values.
  - **MAPE:** average % error.
  - **MAE:** average error in the target's own unit.
  - **RMSE:** punishes big misses more.
- **Prediction intervals:** point forecast + the 10th and 90th percentiles of the best model's holdout errors, per hotel, giving an 80% range. Holdout coverage is 80.6% for occupancy and 80.0% for revenue.
- **Output checks before saving:** occupancy 0–100%, revenue ≥ 0, no NaN, lower ≤ point ≤ upper, and exactly the next 90 days for every hotel.

**Q: Coverage is measured on the same days the quantiles came from. Isn't that optimistic?** Yes. A rolling backtest over several windows would give an out-of-sample coverage figure, and that's a listed next step.

## 8. Explainability (`resortiq/explain.py`)
- **SHAP** splits each prediction into feature contributions that add up exactly to the prediction. It uses TreeExplainer, which is exact for tree models.
- **Global view:** mean |SHAP| per feature. The top drivers are "same week last year" (occupancy and revenue lags), then the recent level and its trend.
- **Per day:** the top 3 drivers with direction, for example "occ_lag_364_week_mean = 95 → +3.1 points". The dashboard's **Explainability (SHAP)** tab shows the global ranking, a night picker with that night's top 3 drivers (green pushes up, red pushes down), and how often each feature is a top-3 driver.

## 9. Recommendations (`resortiq/recommend.py`)

Capacity is the busiest night ever seen, so a fixed "≥ 90% = high demand" rule would label most of the year as high. Instead, each day is compared with **the hotel's own history** (quantiles of its past daily occupancy).

| Demand tier | Rule | Action |
|---|---|---|
| Sell-out risk | Forecast ≥ 97% | Close discount channels, minimum-stay rules, manage overbooking (cancellations are high) |
| Peak | ≥ the hotel's 75th percentile | Raise rates, limit discounts, full staffing |
| Soft | < the hotel's 25th percentile | Promotion or package for direct and repeat guests, lighter staffing |
| Normal | In between | Keep rates |
| Demand rising / easing | Weekly average moves ≥ 5 points | Schedule staff and stock early, or watch for discounting |
| Uncertain | 80% range wider than 25 points | Review again closer to the date |
| Staffing | 1 housekeeper per 15 expected rooms | |

Each day also shows the change vs the same weekday last year (occupancy points and revenue %).

**Result for Sep–Nov 2017:** City has 7 sell-out-risk, 11 peak and 72 normal days. Resort has 86 normal and 4 soft days. The thresholds live in `resortiq/config.py`, so a manager can change them.

**Q: Why not just 90% / 50%?** Both hotels are above 85% for most of the forecast window, so fixed thresholds gave the same advice every day. Relative tiers separate the truly exceptional dates.

## 10. Engineering
- **Structure:**
  - `uc1/preprocessing` is the data step.
  - `resortiq/` is the modelling package, with one module per step.
  - `train.py` runs everything.
  - `app.py` is the dashboard. It trains nothing: `train.py` writes `outputs/` and, through `resortiq/dashboard.py`, the small tables in `outputs/dashboard/`, so the app starts instantly.
  - Tabs: Overview (KPIs vs last year, history + forecast chart, monthly outlook), Forecast detail (revenue / rooms / occupancy / ADR with 80% range, downloadable table), Model accuracy (WAPE per model, backtest chart, SHAP importance), Demand drivers (seasonality, growth, cancellations, segments), Explainability (SHAP), Recommendations (6 evidence-backed actions + daily action plan), Methodology.
- **Settings in one place:** `resortiq/config.py`.
- **Tests:** 13 pytest tests covering leakage, the split, metrics against a hand calculation, holiday features, the daily series, the output checks, the recommendation tiers, the dashboard tables and a dashboard smoke test (every tab renders for each filter).
- **Docker:** `python:3.11-slim` plus `libgomp1` for LightGBM. The model trains at build time, and the app serves on `$PORT` (8080), which is ready for Cloud Run.
- **Deployment:** `./hcltech_gcpdeploy.sh` builds the image with Cloud Build and deploys it to Cloud Run (`asia-south1`), then health-checks it.
- **CI/CD:** `.github/workflows/ci-cd.yml`. Every push and pull request runs the pipeline, the tests and a Docker build with a health check. A push to `main` then deploys to Cloud Run. GitHub signs in to Google with Workload Identity Federation (a short-lived token, no stored keys), set up once by `./hcltech_gcp_cicd_setup.sh`.

**Q: Why Workload Identity Federation and not a service-account key?** A key is a long-lived password that can leak. Federation gives GitHub a token that lasts minutes and only works for this repository.

## 11. Limitations (say these before you're asked)
1. Room capacity is estimated, not known.
2. Only two hotels, 2015–2017, normal hotel bookings (no timeshare or Resort Tokens).
3. About one year of training rows per hotel; the holdout covers summer only.
4. Booking pace can't be used for the future because of how the data ends.
5. Interval coverage is in-sample (see section 7).

## 12. Next steps
Done: Cloud Run deployment and GitHub Actions CI/CD. Next: weekly retraining with Cloud Scheduler, a rolling-origin backtest, a live booking-pace feed, and a model registry (MLflow or Vertex AI).
