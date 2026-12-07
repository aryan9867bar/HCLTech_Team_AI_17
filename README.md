# ResortIQ — Explainable Hotel Occupancy & Revenue Forecasting

**Team AI_17** · AI/ML Engineering Hackathon · Domain 1: Classical ML & Analytics

| HCL Tech Application No | Registered Name        | Registered Email ID  | JD Preference 1 |
|-------------------------|------------------------|----------------------|-----------------|
| HCLTFP2548797           | Aryan Baranwal         | m25cse035@iitj.ac.in | AI Engineer     |
| HCLTFP2550986           | Sushantak Parashar Jha | m25csa035@iitj.ac.in | AI Engineer     |
| HCLTFP2550693           | Harsh Varshney         | m23ma2006@iitj.ac.in | AI Engineer     |
| HCLTFP2550942           | Kshitiz Budhathoki     | m25cse036@iitj.ac.in | AI Engineer     |

ResortIQ predicts **daily hotel occupancy and revenue for the next 90 days**. It also shows **why** it made each prediction (SHAP), gives a **range** for each value instead of a single number, and turns the forecast into **business recommendations** for staffing, room availability, pricing and promotions.

---

## Table of contents
1. [Problem](#1-problem)
2. [Goals and non-goals](#2-goals-and-non-goals)
3. [System flow](#3-system-flow)
4. [Tech stack](#4-tech-stack)
5. [Repository structure](#5-repository-structure)
6. [How to run](#6-how-to-run)
7. [Data and output contracts](#7-data-and-output-contracts)
8. [Component design](#8-component-design)
9. [Results](#9-results)
10. [Testing and validation](#10-testing-and-validation)
11. [Deployment (CI/CD)](#11-deployment-cicd)
12. [Team and contributions](#12-team-and-contributions)
13. [Data sources](#13-data-sources)
14. [Failed attempts](#14-failed-attempts)
15. [Assumptions and limitations](#15-assumptions-and-limitations)
16. [AI-assistant use](#16-ai-assistant-use)

---

## 1. Problem
Resort managers struggle to predict future occupancy and revenue. Poor forecasts lead to lost revenue from underpricing, extra staffing costs, rooms allocated to the wrong places and inefficient planning.

ResortIQ answers one question for each property: **"How full will we be, and how much will we earn, on each of the next 90 days, and what should we do about it?"**

## 2. Goals and non-goals
**Goals**
1. Forecast daily occupancy and revenue for the next 90 days.
2. Compare **Random Forest** and **LightGBM** against a seasonal-naive baseline and select the best model.
3. Explain predictions with **SHAP**.
4. Show **prediction intervals** (lower and upper range) instead of single guaranteed values.
5. Generate **rule-based business recommendations**.

**Non-goals**
- Real-time dynamic pricing
- Prediction for individual guests
- Integration with live property management systems

## 3. System flow

```mermaid
flowchart TD
    A[Historical hotel data<br/>bookings, revenue, calendar] --> B[Data cleaning<br/>missing values, duplicates, outliers]
    B --> C[EDA<br/>trends, seasonality, occupancy, revenue]
    C --> D[Feature creation<br/>weekends, holidays, lags, rolling means]
    D --> E[Time-based split<br/>train on the past, validate on recent]
    E --> F[Random Forest<br/>bagged decision trees]
    E --> G[LightGBM<br/>gradient-boosted trees]
    F --> H[Model evaluation + selection<br/>MAE, RMSE, WAPE vs baseline]
    G --> H
    H --> I[90-day forecast<br/>best model]
    I --> J[SHAP explanations<br/>key drivers]
    I --> K[Prediction intervals<br/>lower / upper range]
    I --> L[Business recommendations<br/>rule-based]
    J --> M[Streamlit application<br/>forecast, model comparison, SHAP, intervals, advice]
    K --> M
    L --> M

    subgraph Delivery pipeline
      N[GitHub push] --> O[CI/CD - GitHub Actions<br/>test, lint, build] --> P[Docker image<br/>app + trained model] --> Q[GCP deploy<br/>Cloud Run + Artifact Registry]
    end
    Q -. hosts .-> M
```

## 4. Tech stack

| Layer | Technology | Why we use it |
|---|---|---|
| Language | Python | One language for data, ML and UI |
| Data processing | Pandas, NumPy | Clean and transform booking data |
| Visualization | Matplotlib, Plotly | EDA plots and interactive forecast charts |
| Machine learning | Scikit-learn, LightGBM | Random Forest, LightGBM and evaluation metrics |
| Explainability | SHAP | Shows which factors drive each prediction |
| Dashboard | Streamlit | Interactive interface for hotel managers |
| Data storage | CSV, Parquet | Simple, fast storage for datasets and forecasts |
| Containerization | Docker | Same image runs locally and on GCP |
| Cloud | GCP: Cloud Run, Artifact Registry | Hosts the containerized application |
| CI/CD | GitHub Actions | Tests, builds and deploys on every push |
| Version control | Git, GitHub | Team collaboration and submission |

## 5. Repository structure

One folder per member; each folder has its own README with details.

```
HCLTech_Team_AI_17/
├── data/raw/hotels.csv            # raw booking data (not modified)
├── kshitiz_preprocessing/         # Kshitiz: load, profile, clean, daily series
│   ├── config.py                  #   shared paths + HORIZON_DAYS
│   ├── data.py                    #   load_data, profile_data, clean_bookings
│   ├── daily.py                   #   build_daily_series, capacity, occupancy, time split
│   └── docs/                      #   DATA_DECISIONS.md + preprocessing report (PDF)
├── sushantak_features/            # Sushantak: calendar, holiday, lag, booking features
│   ├── features.py
│   ├── FEATURES.md
│   └── tests/test_features.py     #   includes the no-future-leakage test
├── harsh_model/                   # Harsh: seasonal-naive baseline; RF + LightGBM (Phase 2)
│   └── baseline.py
├── aryan_evaluation/              # Aryan: metrics, intervals, output validation;
│   ├── metrics.py                 #   SHAP, recommendations, Streamlit, Docker (Phase 2)
│   └── validate.py
├── train.py                       # runs the whole pipeline end to end
├── outputs/                       # forecast.csv, metrics.json, backtest.csv, ...
├── requirements.txt
└── conftest.py                    # lets pytest import the module folders
```

## 6. How to run

**Prerequisites:** Python 3.11, Git. Docker only if you want to run the container.

```bash
# 1. Clone and install
git clone https://github.com/aryan9867bar/HCLTech_Team_AI_17.git
cd HCLTech_Team_AI_17
conda create -n hcltech python=3.11 -y
conda activate hcltech
pip install -r requirements.txt

# 2. Run the pipeline: clean -> daily series -> backtest -> 90-day forecast
python train.py

# 3. Build the feature table
python -m sushantak_features.features

# 4. Run the tests
pytest -q
```

Dashboard and Docker instructions will be added in Phase 2.

## 7. Data and output contracts

**Input:** `data/raw/hotels.csv`, 119,390 hotel bookings for two hotels (City Hotel and Resort Hotel), arrivals from 2015-07-01 to 2017-08-31.

**Forecast output** (`outputs/forecast.csv`), one row per hotel per day:

| Column | Meaning |
|---|---|
| `date` | Forecast date |
| `hotel` | City Hotel or Resort Hotel |
| `predicted_occupancy` | Predicted occupancy (% of estimated capacity) |
| `occupancy_lower` | Lower end of the 80% occupancy range |
| `occupancy_upper` | Upper end of the 80% occupancy range |
| `predicted_revenue` | Predicted room revenue (EUR) |
| `revenue_lower` | Lower end of the 80% revenue range |
| `revenue_upper` | Upper end of the 80% revenue range |
| `model_name` | Model that produced the forecast |

Other outputs: `metrics.json` (backtest scores), `backtest.csv` (actual vs predicted), `daily_history.csv` (clean daily series), `data_report.json` (data profile + cleaning log).

## 8. Component design

### 8.1 Data cleaning and EDA — `kshitiz_preprocessing/`
Six logged rules: drop exact duplicates, fill missing `children`, drop zero-guest and zero-night bookings, drop ADR below 0 or above 1,000, and fill unrecorded ADR with the hotel–month median. 119,390 bookings become 86,637. Bookings are then expanded into nights to give daily occupied rooms and revenue per hotel. Full reasoning: [DATA_DECISIONS.md](kshitiz_preprocessing/docs/DATA_DECISIONS.md).

### 8.2 Feature engineering — `sushantak_features/`
- **Calendar:** day of week, weekend night, month, week and day of year, peak season.
- **Holidays:** Portuguese holiday flag, days to and since a holiday, and holidays in the main guest countries.
- **Lags:** same weekday last year (357, 364 and 371 days back), the week around it, the recent 28-day level and its year-over-year trend.
- **Booking behaviour:** recent cancellation rate and lead time.
- **No leakage:** every feature for a night uses only data known 90 days before it, so there are no 7- or 14-day lags. A test proves this. Details: [FEATURES.md](sushantak_features/FEATURES.md).

### 8.3 Models and evaluation — `harsh_model/`, `aryan_evaluation/`
- **Baseline:** seasonal naive, where each day copies the same weekday 52 weeks earlier.
- **Phase 2:** **Random Forest** and **LightGBM**, which must beat the baseline.
- Data is split **by time**: the last 90 days are the holdout.
- All models are scored on the same holdout with **WAPE, MAPE and RMSE**.

### 8.4 Forecasting and uncertainty
- The selected model predicts occupancy and revenue for the next 90 days.
- Prediction intervals come from backtest errors (per-hotel residual quantiles, 10th–90th) and appear as a lower and upper range.

### 8.5 Explainability
SHAP values show the **global drivers** (seasonality, weekends, past demand) and the **reasons behind each day's forecast**.

### 8.6 Business recommendations
Predefined rules read the forecast and produce suggestions:

| Condition | Recommendation |
|---|---|
| High forecast occupancy | Review staffing and room availability |
| Low forecast occupancy | Consider promotional campaigns |
| Rising seasonal demand | Prepare operational resources in advance |

## 9. Results

**Phase 1 baseline** (seasonal naive; holdout 2017-06-03 to 2017-08-31):

| Target | Hotel | WAPE | MAPE | RMSE |
|---|---|---|---|---|
| Occupancy | City Hotel | 14.5% | 15.5% | 16.3 |
| Occupancy | Resort Hotel | 3.4% | 3.4% | 4.3 |
| **Occupancy** | **Both** | **8.6%** | 9.4% | 11.9 |
| **Revenue** | **Both** | **15.8%** | 16.4% | 5,014 |

**Phase 2** (fill in after the final run):

| Model | Target | MAE | RMSE | WAPE |
|---|---|---|---|---|
| Random Forest | Occupancy | | | |
| LightGBM | Occupancy | | | |
| Random Forest | Revenue | | | |
| LightGBM | Revenue | | | |

**Selected model:** _TBD_ · **Interval coverage on validation:** _TBD %_ · **Top 3 SHAP drivers:** _TBD_

## 10. Testing and validation
- [x] No future data appears in any training feature (`test_no_future_leakage`).
- [x] The time-based validation split has no overlap with training.
- [x] WAPE matches a manual calculation on a sample (City Hotel occupancy: 14.49%).
- [ ] Random Forest and LightGBM are scored on the same validation period.
- [ ] Prediction intervals contain most actual values in the validation period (baseline: occupancy 77%, revenue 83%).
- [x] Forecast output checks: occupancy within 0–100%, revenue never negative, no NaN, 90 days per hotel (`validate_forecast`).
- [ ] The Docker image runs locally before every cloud deployment.

## 11. Deployment (CI/CD)
Every push to `main` triggers GitHub Actions, which:
1. Runs lint and tests
2. Builds the Docker image (app + trained model)
3. Pushes the image to **GCP Artifact Registry**
4. Deploys the container to **Cloud Run**

**Live app:** _add Cloud Run URL here_

## 12. Team and contributions
Each member owns their module end to end.

| Member | Folder | Responsibilities |
|---|---|---|
| **Kshitiz Budhathoki** | `kshitiz_preprocessing/` | Load booking data; clean missing values, duplicates, invalid records and outliers; build the daily series; run EDA |
| **Sushantak Parashar Jha** | `sushantak_features/` | Build calendar, holiday, lag and booking features; keep everything free of leakage |
| **Harsh Varshney** | `harsh_model/` | Baseline; train and tune Random Forest and LightGBM; select the final model |
| **Aryan Baranwal** | `aryan_evaluation/`, `train.py` | WAPE, MAPE and RMSE evaluation, prediction intervals, output validation, SHAP and recommendations; Streamlit app, Docker, GCP and CI/CD |

**Contribution summaries** (3 sentences each, fill in at the end):
- **Kshitiz:** _…_
- **Sushantak:** _…_
- **Harsh:** _…_
- **Aryan:** _…_

## 13. Data sources

| Dataset | Source / URL | Downloaded on | Notes |
|---|---|---|---|
| `data/raw/hotels.csv` | _add source_ | _add date_ | 119,390 bookings, 32 columns, two hotels in Portugal |

## 14. Failed attempts
> Log these as they happen, not at the end.

| Time | What we tried | Why it failed | What we did instead |
|---|---|---|---|
| | | | |

## 15. Assumptions and limitations
- Forecasts are daily per hotel; guest-level behaviour is out of scope.
- **Room capacity is estimated:** the data has no room inventory, so each hotel's capacity is the most rooms ever occupied on one night (City 216, Resort 184).
- **Duplicates:** 31,994 identical rows were dropped because there is no booking ID. Some may be genuine group bookings.
- Recommendations are rule-based suggestions for a manager to review, not automatic actions.
- Prediction intervals assume future errors look like validation errors.

## 16. AI-assistant use
_Describe which AI tools were used, for what (for example code scaffolding, documentation), and how the output was checked (tests, manual review, comparison with a hand calculation)._
