# Feature Engineering — Sushantak Parashar Jha

| File | What it does |
|---|---|
| `config.py` | Lag days, windows, peak months, holiday countries |
| `features.py` | `build_features`, `feature_columns`, `make_future_frame` (27 features + 1 optional) |
| `tests/test_features.py` | 4 tests, including the no-future-leakage test |
| `FEATURES.md` | What each feature means and why it helps |

Depends on `kshitiz_preprocessing`, so **wait until Kshitiz's pull request is merged**.

## How to push (push order: 2nd)

Unzip `sushantak.zip` into the repo root.

```bash
cd HCLTech_Team_AI_17
git checkout sushantak
git pull origin main                 # brings in Kshitiz's merged code
pip install -r requirements.txt

python -m sushantak_features.features   # builds outputs/features.csv and prints missing values
pytest -q                               # expect: 4 passed

git add sushantak_features
git commit -m "Feature engineering: calendar, holiday, lag, booking and pace features"
git push origin sushantak
```
Then open a pull request on GitHub: `sushantak` → `main`.
