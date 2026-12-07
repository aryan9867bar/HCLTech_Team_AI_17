# ResortIQ — Explainable Hotel Occupancy & Revenue Forecasting

**Team AI_17** · AI/ML Engineering Hackathon · Domain 1: Classical ML & Analytics

<<<<<<< HEAD
| HCL Tech Application No | Registered Name        | Registered Email ID  | JD Preference 1 |
|-------------------------|------------------------|----------------------|-----------------|
| HCLTFP2548797           | Aryan Baranwal         | m25cse035@iitj.ac.in | AI Engineer     |
| HCLTFP2550986           | Sushantak Parashar Jha | m25csa035@iitj.ac.in | AI Engineer     |
| HCLTFP2550693           | Harsh Varshney         | m23ma2006@iitj.ac.in | AI Engineer     |
| HCLTFP2550942           | Kshitiz Budhathoki     | m25cse036@iitj.ac.in | AI Engineer     |

## ResortIQ — Use Case 1: Occupancy & Revenue Forecasting

### Project structure (one folder per member)

| Folder | Owner | Module |
|---|---|---|
| [kshitiz_preprocessing/](kshitiz_preprocessing/) | Kshitiz Budhathoki | Load, profile and clean data; build the daily series |
| [sushantak_features/](sushantak_features/) | Sushantak Parashar Jha | Calendar, holiday, lag and booking features |
| [harsh_model/](harsh_model/) | Harsh Varshney | Baseline model; Random Forest and LightGBM (Phase 2) |
| [aryan_evaluation/](aryan_evaluation/) | Aryan Baranwal | Metrics, intervals, validation; dashboard and deployment (Phase 2/3) |
| `train.py` | Aryan Baranwal | Runs the whole pipeline end to end |
| `data/raw/hotels.csv` | Kshitiz Budhathoki | Raw booking data |

Each folder has its own README with details and push steps.

### Phase 1: Baseline

```bash
conda activate hcltech
pip install -r requirements.txt
python train.py
```

Outputs are written to `outputs/`:

| File | Contents |
|---|---|
| `forecast.csv` | 90-day forecast per hotel with 80% intervals |
| `metrics.json` | Backtest WAPE, MAPE and RMSE, interval coverage, capacity |
| `backtest.csv` | Actual vs predicted for the last 90 days |
| `daily_history.csv` | Clean daily occupancy and revenue per hotel |
| `data_report.json` | Data profile and the cleaning log |

Baseline result (seasonal naive, holdout 2017-06-03 to 2017-08-31): occupancy WAPE **8.6%**, revenue WAPE **15.8%**.

Cleaning rules and assumptions: [kshitiz_preprocessing/docs/DATA_DECISIONS.md](kshitiz_preprocessing/docs/DATA_DECISIONS.md)

To run the tests: `pytest -q`
=======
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
2. Compare **Random Forest** and **LightGBM** and select the better model.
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
    A[Historical hotel data<br/>bookings, revenue, room inventory, calendar] --> B[Data cleaning<br/>missing values, duplicates, outliers]
    B --> C[EDA<br/>trends, seasonality, occupancy, revenue]
    C --> D[Feature creation<br/>weekends, holidays, lags, rolling means]
    D --> E[Time-based split<br/>train on the past, validate on recent]
    E --> F[Random Forest<br/>bagged decision trees]
    E --> G[LightGBM<br/>gradient-boosted trees]
    F --> H[Model evaluation + selection<br/>MAE, RMSE, WAPE]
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

```
resortiq/
├── data/
│   ├── raw/                 # original input files (not modified)
│   └── processed/           # cleaned data and feature tables (Parquet)
├── src/
│   ├── data_prep.py         # load, clean, EDA            (Kshitiz)
│   ├── features.py          # calendar, holiday, lag, rolling features (Sushantak)
│   ├── train.py             # Random Forest + LightGBM, model selection (Harsh)
│   ├── evaluate.py          # MAE, RMSE, WAPE, prediction intervals    (Aryan)
│   ├── explain.py           # SHAP global + per-day explanations       (Aryan)
│   └── recommend.py         # rule-based recommendations               (Aryan)
├── app/
│   └── streamlit_app.py     # dashboard                                (Aryan)
├── models/                  # saved trained model
├── outputs/                 # forecast_90d.csv, charts, metrics
├── tests/                   # unit tests run in CI
├── run_pipeline.py          # runs the full pipeline end to end
├── requirements.txt
├── Dockerfile
├── .github/workflows/ci.yml
├── README.md
└── REPORT.md
```

## 6. How to run

**Prerequisites:** Python 3.10+, Git. Docker only if you want to run the container.

```bash
# 1. Clone and install
git clone <repo-url>
cd resortiq
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. Put the input data in data/raw/

# 3. Run the full pipeline: clean -> features -> train -> evaluate -> forecast
python run_pipeline.py

# 4. Start the dashboard
streamlit run app/streamlit_app.py
```

**Run with Docker**
```bash
docker build -t resortiq .
docker run -p 8080:8080 resortiq
# open http://localhost:8080
```

**Run tests**
```bash
pytest tests/
```

## 7. Data and output contracts

**Input:** historical bookings, revenue, room inventory and a holiday calendar, in `data/raw/`.

**Forecast output** (`outputs/forecast_90d.csv`), one row per day:

| Column | Meaning |
|---|---|
| `date` | Forecast date |
| `predicted_occupancy` | Predicted occupancy |
| `occupancy_lower` | Lower end of the occupancy range |
| `occupancy_upper` | Upper end of the occupancy range |
| `predicted_revenue` | Predicted revenue |
| `revenue_lower` | Lower end of the revenue range |
| `revenue_upper` | Upper end of the revenue range |
| `model_name` | Model that produced the forecast (RandomForest / LightGBM) |

## 8. Component design

### 8.1 Data cleaning and EDA
- Fill or drop missing values, with the rule written down for each column.
- Remove duplicate and invalid bookings.
- Treat outliers with a documented rule.
- EDA covers weekly and monthly seasonality, occupancy and revenue trends, and booking patterns.

### 8.2 Feature engineering
- **Calendar:** day of week, weekend flag, month, holiday flag.
- **Lags:** past values of the target (for example 7, 14 and 365 days back).
- **Rolling averages** of past demand.
- Lags and rolling means use **only past data**, so no future information leaks into training.

### 8.3 Models and evaluation
- Two models: **Random Forest** and **LightGBM**.
- Data is split **by time**: train on the past, validate on the most recent period.
- Both models are scored on the same validation period with **MAE, RMSE and WAPE**.
- The model with the lower error produces the final forecast.

### 8.4 Forecasting and uncertainty
- The selected model predicts occupancy and revenue for the next 90 days.
- Prediction intervals come from validation errors (residual quantiles) and appear as a lower and upper range on every chart.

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
> Fill in after the final run.

| Model | Target | MAE | RMSE | WAPE |
|---|---|---|---|---|
| Random Forest | Occupancy | | | |
| LightGBM | Occupancy | | | |
| Random Forest | Revenue | | | |
| LightGBM | Revenue | | | |

**Selected model:** _TBD_ · **Interval coverage on validation:** _TBD %_ · **Top 3 SHAP drivers:** _TBD_

## 10. Testing and validation
- [ ] No future data appears in any training feature.
- [ ] The time-based validation split has no overlap with training.
- [ ] MAE, RMSE and WAPE match a manual calculation on a sample.
- [ ] Random Forest and LightGBM are scored on the same validation period.
- [ ] Prediction intervals contain most actual values in the validation period.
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

| Member | Module | Responsibilities |
|---|---|---|
| **Kshitiz Budhathoki** | Data preprocessing | Load booking, revenue, inventory and calendar data; clean missing values, duplicates, invalid records and outliers; run EDA |
| **Sushantak Jha** | Feature engineering | Build calendar, holiday, lag and rolling-average features; keep the time-based split free of leakage |
| **Harsh Varshney** | Model selection and training | Train and tune Random Forest and LightGBM; select the final model |
| **Aryan Baranwal** | Evaluation, dashboard and deployment | MAE, RMSE and WAPE evaluation, SHAP, prediction intervals and recommendations; Streamlit app, Docker, GCP and CI/CD |

**Contribution summaries** (3 sentences each, fill in at the end):
- **Kshitiz:** _…_
- **Sushantak:** _…_
- **Harsh:** _…_
- **Aryan:** _…_

## 13. Data sources

| Dataset | Source / URL | Downloaded on | Notes |
|---|---|---|---|
| _e.g. bookings.csv_ | _provided by organisers_ | _2026-12-07_ | |

## 14. Failed attempts
> Log these as they happen, not at the end.

| Time | What we tried | Why it failed | What we did instead |
|---|---|---|---|
| | | | |

## 15. Assumptions and limitations
- Forecasts are daily; guest-level behaviour is out of scope.
- Recommendations are rule-based suggestions for a manager to review, not automatic actions.
- Prediction intervals assume future errors look like validation errors.
- _Add data-specific assumptions here._

## 16. AI-assistant use
_Describe which AI tools were used, for what (for example code scaffolding, documentation), and how the output was checked (tests, manual review, comparison with a hand calculation)._
>>>>>>> main
