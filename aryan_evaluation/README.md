# Evaluation, Dashboard and Deployment — Aryan Baranwal

| File | What it does |
|---|---|
| `config.py` | Prediction-interval quantiles |
| `metrics.py` | WAPE, MAPE, RMSE, residual-quantile intervals, interval coverage |
| `validate.py` | `validate_forecast`: 0–100% occupancy, no negative revenue, no NaN, 90 days per hotel |
| `../train.py` | Runs the whole pipeline end to end and writes `outputs/` |

Phase 2 adds SHAP, recommendations, the Streamlit app and Docker here.

## How to push (push order: last)

`train.py` imports every module, so push after Kshitiz, Sushantak and Harsh are merged.

Your local repo already holds everyone's files. Back up yours, reset to a clean state, pull the merged work, then put yours back.

```bash
cd /Users/apple/Downloads/HCLTech
mkdir -p ../aryan_backup
cp -R aryan_evaluation train.py README.md outputs ../aryan_backup/

git checkout aryan
git reset --hard                     # drops local changes (teammates' copies come back from main)
git clean -fd                        # removes untracked local copies
git pull origin main
cp -R ../aryan_backup/. .

python train.py                      # expect: Baseline WAPE = 8.6% (occupancy), 15.8% (revenue)

git add aryan_evaluation train.py README.md outputs
git commit -m "Evaluation metrics, output validation and end-to-end pipeline"
git push origin aryan
```
Then open a pull request on GitHub: `aryan` → `main`.
