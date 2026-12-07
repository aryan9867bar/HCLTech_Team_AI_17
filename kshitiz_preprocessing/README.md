# Data Preprocessing — Kshitiz Budhathoki

| File | What it does |
|---|---|
| `config.py` | Data paths and preprocessing settings; also the shared `HORIZON_DAYS` |
| `data.py` | `load_data`, `profile_data`, `clean_bookings` (6 logged cleaning rules) |
| `daily.py` | `build_daily_series`, `estimate_capacity`, `add_occupancy`, `split_holdout` |
| `docs/DATA_DECISIONS.md` | Every cleaning rule and assumption, with row counts |
| `docs/ResortIQ_Data_Preprocessing.pdf` | Full report: why, when, alternatives, pros and cons, code |

The other modules import from this folder, so **push and merge this one first**.

## How to push (push order: 1st)

Unzip `kshitiz.zip` into the repo root. It contains this folder, `requirements.txt` and `conftest.py`.

```bash
cd HCLTech_Team_AI_17
git checkout kshitiz
git pull origin main
git mv uc1/data data                 # the code reads data/raw/hotels.csv
pip install -r requirements.txt

# check that it works: should print 86637 and the 6 cleaning rules
python -c "from kshitiz_preprocessing.data import load_data, clean_bookings; df, log = clean_bookings(load_data()); print(len(df)); [print(s['rule'], s['rows_affected']) for s in log]"

git add kshitiz_preprocessing requirements.txt conftest.py data uc1
git commit -m "Data preprocessing: load, profile, clean, daily series"
git push origin kshitiz
```
Then open a pull request on GitHub: `kshitiz` → `main`.
