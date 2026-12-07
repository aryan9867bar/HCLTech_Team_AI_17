"""Step 6 — Explainability with SHAP.

A SHAP value says how much one feature pushed one prediction up or down, compared
with the model's average prediction. The contributions add up exactly to the prediction.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import shap


def shap_values(model, X: pd.DataFrame) -> np.ndarray:
    """Exact SHAP values for tree models (Random Forest, LightGBM)."""
    return shap.TreeExplainer(model).shap_values(X)


def global_importance(values: np.ndarray, columns: list[str]) -> pd.DataFrame:
    """Mean |SHAP| per feature = how much each feature moves the forecast on average."""
    imp = pd.DataFrame({"feature": columns, "mean_abs_shap": np.abs(values).mean(axis=0)})
    return imp.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)


def top_drivers(values: np.ndarray, X: pd.DataFrame, keys: pd.DataFrame, k: int = 3) -> pd.DataFrame:
    """For each forecast day, the k features that moved the prediction most, with direction."""
    rows = []
    for i in range(len(X)):
        order = np.argsort(-np.abs(values[i]))[:k]
        row = keys.iloc[i].to_dict()
        for rank, j in enumerate(order, start=1):
            row[f"driver_{rank}"] = X.columns[j]
            row[f"driver_{rank}_value"] = X.iat[i, j]
            row[f"driver_{rank}_effect"] = round(float(values[i, j]), 2)
        rows.append(row)
    return pd.DataFrame(rows)
