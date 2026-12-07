# ResortIQ — Explainable Hotel Occupancy & Revenue Forecasting

**Team AI_17** · AI/ML Engineering Hackathon · Domain 1: Classical ML & Analytics

| HCL Tech Application No | Registered Name        | Registered Email ID  | JD Preference 1 |
|-------------------------|------------------------|----------------------|-----------------|
| HCLTFP2548797           | Aryan Baranwal         | m25cse035@iitj.ac.in | AI Engineer     |
| HCLTFP2550986           | Sushantak Parashar Jha | m25csa035@iitj.ac.in | AI Engineer     |
| HCLTFP2550693           | Harsh Varshney         | m23ma2006@iitj.ac.in | AI Engineer     |
| HCLTFP2550942           | Kshitiz Budhathoki     | m25cse036@iitj.ac.in | AI Engineer     |

ResortIQ predicts **daily occupancy and revenue for the next 90 days** for each hotel, shows **why** (SHAP), gives an **80% range** for every value, and turns the forecast into **actions** for pricing, promotions and staffing. A Streamlit dashboard shows it all and runs in Docker.

---

## Results (holdout: last 90 days, 2017-06-03 to 2017-08-31)

| Model | Occupancy WAPE | Occupancy RMSE | Revenue WAPE | Revenue RMSE (EUR) |
|---|---|---|---|---|
| Seasonal naive (baseline) | **3.8%** | 6.2 | 13.9% | 4,548 |
| **Random Forest (selected)** | 4.7% | **5.1** | **6.6%** | **2,237** |
| LightGBM | 6.0% | 6.5 | 7.3% | 2,506 |
| LightGBM + booking pace *(what-if)* | 3.6% | 4.1 | 7.4% | 2,558 |

- **Random Forest is selected** because it has the lowest average WAPE across both targets. It **halves the revenue error** compared with the baseline (13.9% → 6.6%) and makes fewer large occupancy misses (lower RMSE).
- In summer the baseline is slightly better on occupancy WAPE: the hotels are near full both years, so "same week last year" is very strong.
- **Booking pace** (rooms already booked 90 days ahead) gives the best occupancy score, but the dataset stops at 2017-08-31, so it cannot be used for the real forecast. With a live booking feed it would be the next improvement.
- **80% prediction intervals** contain 80.6% (occupancy) and 80.0% (revenue) of actual holdout values, so they are well calibrated.

**Forecast (2017-09-01 to 2017-11-29):** City Hotel averages 92.4% occupancy with €2.28M revenue; Resort Hotel averages 88.8% with €1.44M.

**Key findings from the data (EDA, `outputs/eda/`):**
- Demand is strongly seasonal: about 96% occupancy in summer vs about 46% in January; weekends add 3–8 points.
- Both hotels grew in 2017: City +9.2 pts occupancy and +27% revenue (Jan–Aug vs 2016), Resort +5.9 pts and +19%.
- Cancellations are high (City 41.9%, Resort 28.0%) and rise with lead time: City 12% for short-lead bookings vs 71% for the longest.
- Price follows season: Resort ADR is about €177 in August vs about €50 in winter.

**Recommendations (next 90 days, judged against each hotel's own history):** City has 7 sell-out-risk days and 11 peak days, so raise rates and close discount channels on those dates. Resort is mostly normal, with 4 soft days that need a promotion. Staffing peaks at 15 (City) and 12 (Resort) housekeepers.

---

## How to run

```bash
conda create -n hcltech python=3.11 -y
conda activate hcltech
pip install -r requirements.txt          # on macOS, LightGBM also needs: conda install -c conda-forge llvm-openmp

python train.py                          # data -> features -> backtest -> forecast -> SHAP -> recommendations (~15 s)
python -m resortiq.eda                   # EDA charts -> outputs/eda/
pytest -q                                # 13 tests, including the no-leakage test and a dashboard smoke test
streamlit run app.py                     # dashboard at http://localhost:8501
```

**Docker**
```bash
docker build -t resortiq .               # trains the model inside the image
docker run -p 8080:8080 resortiq         # open http://localhost:8080
```

**Google Cloud Run**
```bash
./hcltech_gcpdeploy.sh                   # enables APIs, builds with Cloud Build, deploys, health-checks
./hcltech_gcpdeploy.sh --skip-setup      # later redeploys
```
Defaults: project `hcltech-516910`, region `asia-south1`, service `resortiq`. Override with `PROJECT_ID=... REGION=... ./hcltech_gcpdeploy.sh`.

**Live app:** https://resortiq-riqjfgzxmq-el.a.run.app

**CI/CD (GitHub Actions, [.github/workflows/ci-cd.yml](.github/workflows/ci-cd.yml))**

```mermaid
flowchart LR
    P[push / pull request] --> T[Pipeline + 13 tests]
    P --> D[Docker build + health check]
    T --> G{main?}
    D --> G
    G -- yes --> R[Deploy to Cloud Run]
```

- Every push and pull request: install, `python train.py`, EDA, `pytest`, Docker build and health check.
- Push to `main`, after both pass: deploy to Cloud Run with `./hcltech_gcpdeploy.sh --skip-setup`.
- No keys are stored: GitHub signs in to Google with a short-lived token (Workload Identity Federation) that only this repository can use.
- One-time setup: run `./hcltech_gcp_cicd_setup.sh` and add the 4 repository variables it prints (`GCP_PROJECT_ID`, `GCP_REGION`, `GCP_WIF_PROVIDER`, `GCP_DEPLOY_SA`). Until they exist, CI runs and the deploy job is skipped.

---

## Pipeline

```mermaid
flowchart LR
    A[uc1/data/raw/hotels.csv] --> B[uc1/preprocessing<br/>clean + daily series]
    B --> C[features.py<br/>calendar, holidays, lags, booking stats]
    C --> D[Backtest last 90 days<br/>naive vs RF vs LightGBM]
    D --> E[Best model<br/>retrain on all history]
    E --> F[90-day forecast<br/>+ 80% intervals]
    F --> G[SHAP drivers]
    F --> H[Recommendations]
    G --> I[Streamlit dashboard]
    H --> I
```

| Step | Code | What it does |
|---|---|---|
| 1. Data | `uc1/preprocessing/` → `resortiq/data.py` | Cleaning rules (documented in [uc1/DATA_LOG.md](uc1/DATA_LOG.md)), then one row per hotel per night |
| 2. Occupancy | `resortiq/daily.py` | Capacity = most rooms ever sold in one night; time-based split |
| 3. Features | `resortiq/features.py` | 27 features, each known **90 days ahead** (no leakage) |
| 4. Models | `resortiq/models.py` | Seasonal naive, Random Forest, LightGBM (one global model per target) |
| 5. Evaluation | `resortiq/evaluate.py` | WAPE, MAPE, MAE, RMSE; residual-quantile intervals; output checks |
| 6. Explain | `resortiq/explain.py` | SHAP global importance and top 3 drivers per day |
| 7. Recommend | `resortiq/recommend.py` | Demand tier per day vs each hotel's own history; pricing, promotion and staffing actions |
| EDA | `resortiq/eda.py` | Trend, seasonality, weekday, cancellation and ADR charts |
| 8. Dashboard tables | `resortiq/dashboard.py` | Small CSV/JSON files the app reads (`outputs/dashboard/`) |
| Dashboard | `app.py` | 7 tabs: Overview, Forecast detail, Model accuracy, Demand drivers, Explainability (SHAP), Recommendations, Methodology |

A full explanation of every decision, with likely questions and answers, is in [docs/EXPLAINED.md](docs/EXPLAINED.md).

---

## Repository structure

```
├── uc1/
│   ├── preprocessing/       # profile, clean, build daily series, calendar features
│   ├── data/raw/hotels.csv  # source data (CC BY 4.0)
│   ├── data/processed/      # outputs of the preprocessing scripts
│   ├── DATA_LOG.md          # every data decision and why
│   └── data/source_register.csv
├── resortiq/                # modelling package (config, data, daily, features, models, evaluate, explain, recommend, eda, dashboard)
├── tests/                   # test_pipeline.py, test_app.py
├── outputs/                 # forecast.csv, model_comparison.csv, metrics.json, shap_*.csv, recommendations*.csv, eda/, dashboard/
├── docs/EXPLAINED.md
├── train.py                 # runs the whole pipeline
├── app.py                   # Streamlit dashboard (reads outputs/, trains nothing)
├── .streamlit/config.toml   # dashboard theme
├── Dockerfile
├── hcltech_gcpdeploy.sh     # one-command deploy to Google Cloud Run
├── hcltech_gcp_cicd_setup.sh  # one-time: lets GitHub Actions deploy (no keys)
├── .github/workflows/ci-cd.yml  # test -> Docker -> deploy
└── requirements.txt
```

## Forecast output (`outputs/forecast.csv`)

`date, hotel, predicted_occupancy, occupancy_lower, occupancy_upper, predicted_revenue, revenue_lower, revenue_upper, model_name`. Occupancy is a % of estimated capacity; revenue is room revenue in EUR.

## Testing and validation
- [x] No future data in any feature (`test_no_future_leakage`).
- [x] Time-based split with no overlap.
- [x] Metrics match a hand calculation.
- [x] All models scored on the same holdout.
- [x] Prediction intervals cover about 80% of holdout values.
- [x] Forecast checks: occupancy 0–100%, revenue ≥ 0, no NaN, 90 days per hotel.
- [x] Docker image builds and runs locally.

## Data source
*Hotel Booking Demand* (Antonio, Almeida & Nunes, 2019, *Data in Brief* 22:41–49), CC BY 4.0. 119,390 bookings for two hotels in Portugal, arrivals 2015-07-01 to 2017-08-31. Used as a stand-in for GRI, since no organiser data was provided. Details: [uc1/data/source_register.csv](uc1/data/source_register.csv).

## Assumptions and limitations
- **Room capacity is estimated** as the most rooms ever sold in one night (City 226, Resort 187): the data has no room inventory.
- **Two hotels, 2015–2017, normal hotel bookings** (no timeshare or Resort Tokens), so this demonstrates the method rather than GRI's real numbers.
- **About one year of training rows per hotel**, because the first year is needed as "last year" input.
- Recommendations are rule-based suggestions for a manager to review, not automatic actions.
- Intervals assume future errors look like the holdout errors (summer).

## Next steps
Done: GCP Cloud Run deployment and GitHub Actions CI/CD. Next: weekly retraining (Cloud Scheduler), a rolling-origin backtest, a live booking-pace feed, and a model registry (MLflow or Vertex AI).
