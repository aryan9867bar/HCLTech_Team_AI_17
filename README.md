# HCLTech Hackathon

## Team Members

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
