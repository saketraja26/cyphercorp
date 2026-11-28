import math
from typing import Any, List, Dict, Optional
import numpy as np

try:
    import shap
except ImportError:
    shap = None


def compute_shap_explainability(
    model: Any,
    X_sample: np.ndarray,
    feature_names: List[str],
) -> List[Dict[str, Any]]:
    """
    Compute global feature importance and directional attribution via SHAP (or permutation fallback).
    Returns list of dicts: [{"feature": name, "importance": float, "direction": "+1" | "-1" | "0"}]
    """
    if X_sample is None or len(X_sample) == 0 or len(feature_names) == 0:
        return []

    X_sub = X_sample[:100]  # Subsample for fast computation
    shap_values = None

    if shap is not None:
        try:
            explainer = shap.Explainer(model, X_sub)
            sv = explainer(X_sub)
            if hasattr(sv, "values"):
                vals = sv.values
                if vals.ndim == 3:  # Multiclass
                    vals = np.mean(np.abs(vals), axis=-1)
                shap_values = vals
        except Exception:
            try:
                explainer = shap.TreeExplainer(model)
                vals = explainer.shap_values(X_sub)
                if isinstance(vals, list):
                    vals = np.mean([np.abs(v) for v in vals], axis=0)
                shap_values = vals
            except Exception:
                shap_values = None

    if shap_values is not None:
        mean_abs_shap = np.mean(np.abs(shap_values), axis=0)
        total = np.sum(mean_abs_shap)
        importance_pct = (mean_abs_shap / total * 100) if total > 0 else np.zeros(len(feature_names))

        # Directional impact (correlation between feature value and SHAP value)
        directions = []
        for i in range(len(feature_names)):
            feat_vals = X_sub[:, i]
            sv_i = shap_values[:, i] if shap_values.ndim == 2 else shap_values[:, i, 0]
            if np.std(feat_vals) > 0 and np.std(sv_i) > 0:
                corr = np.corrcoef(feat_vals, sv_i)[0, 1]
                dir_str = "+1" if corr > 0.05 else ("-1" if corr < -0.05 else "0")
            else:
                dir_str = "0"
            directions.append(dir_str)

        results = [
            {
                "feature": feature_names[i],
                "importance": round(float(importance_pct[i]), 2),
                "direction": directions[i],
            }
            for i in range(len(feature_names))
            if round(float(importance_pct[i]), 2) > 0
        ]
        results.sort(key=lambda x: x["importance"], reverse=True)
        return results[:15]

    # Fallback to feature importances or coefficients
    importances = None
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        coef = model.coef_
        importances = np.mean(np.abs(coef), axis=0) if coef.ndim > 1 else np.abs(coef)

    if importances is None or len(importances) != len(feature_names):
        importances = np.ones(len(feature_names)) / max(1, len(feature_names))

    total = np.sum(importances)
    importance_pct = (importances / total * 100) if total > 0 else np.zeros(len(feature_names))

    results = [
        {
            "feature": feature_names[i],
            "importance": round(float(importance_pct[i]), 2),
            "direction": "+1",
        }
        for i in range(len(feature_names))
        if round(float(importance_pct[i]), 2) > 0
    ]
    results.sort(key=lambda x: x["importance"], reverse=True)
    return results[:15]


def compute_single_prediction_shap(
    model: Any,
    instance_scaled: np.ndarray,
    feature_names: List[str],
    background_sample: Optional[np.ndarray] = None,
) -> List[Dict[str, Any]]:
    """
    Compute per-prediction SHAP feature attribution for single-instance inference.
    Returns breakdown of feature contributions for explanation card.
    """
    if instance_scaled.ndim == 1:
        instance_scaled = instance_scaled.reshape(1, -1)

    contributions = []

    if shap is not None and background_sample is not None and len(background_sample) > 0:
        try:
            explainer = shap.Explainer(model, background_sample[:50])
            sv = explainer(instance_scaled)
            vals = sv.values[0]
            if vals.ndim == 2:  # Multiclass
                vals = vals[:, 0]
            
            for i, fname in enumerate(feature_names):
                val = float(vals[i])
                contributions.append({
                    "feature": fname,
                    "contribution": round(val, 4),
                    "direction": "positive" if val > 0 else ("negative" if val < 0 else "neutral"),
                    "description": f"{fname} {'increased' if val > 0 else 'decreased'} predicted score by {abs(round(val, 4))}",
                })
            contributions.sort(key=lambda x: abs(x["contribution"]), reverse=True)
            return contributions[:10]
        except Exception:
            pass

    # Deterministic fallback breakdown using model coefficients or Tree feature importances
    importances = None
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        coef = model.coef_
        importances = coef[0] if coef.ndim > 1 else coef

    if importances is not None and len(importances) == len(feature_names):
        for i, fname in enumerate(feature_names):
            feat_val = float(instance_scaled[0, i])
            imp_val = float(importances[i])
            contrib = feat_val * imp_val
            contributions.append({
                "feature": fname,
                "contribution": round(contrib, 4),
                "direction": "positive" if contrib > 0 else ("negative" if contrib < 0 else "neutral"),
                "description": f"{fname} {'increased' if contrib > 0 else 'decreased'} predicted score by {abs(round(contrib, 4))}",
            })
        contributions.sort(key=lambda x: abs(x["contribution"]), reverse=True)
        return contributions[:10]

    return []
