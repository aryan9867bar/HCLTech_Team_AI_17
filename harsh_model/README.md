# Model — Harsh Varshney

| File | What it does |
|---|---|
| `config.py` | Model settings (seasonal lag) |
| `baseline.py` | `seasonal_naive`: the Phase 1 baseline. Each day copies the same weekday 52 weeks earlier |

Phase 2 adds Random Forest and LightGBM here. They train on `sushantak_features.build_features` and must beat the baseline (occupancy WAPE 8.6%, revenue WAPE 15.8%).

Depends on `kshitiz_preprocessing`, so **wait until Kshitiz's pull request is merged**.

## How to push (push order: 2nd, alongside Sushantak)

Unzip `harsh.zip` into the repo root.

```bash
cd HCLTech_Team_AI_17
git checkout harsh
git pull origin main                 # brings in Kshitiz's merged code

# check that it works: should print 180 rows (2 hotels x 90 days)
python -c "from kshitiz_preprocessing.data import load_data, clean_bookings; from kshitiz_preprocessing.daily import build_daily_series, estimate_capacity, add_occupancy; from harsh_model.baseline import seasonal_naive; b, _ = clean_bookings(load_data()); d = build_daily_series(b); print(len(seasonal_naive(add_occupancy(d, estimate_capacity(d)))))"

git add harsh_model
git commit -m "Seasonal-naive baseline model"
git push origin harsh
```
Then open a pull request on GitHub: `harsh` → `main`.
