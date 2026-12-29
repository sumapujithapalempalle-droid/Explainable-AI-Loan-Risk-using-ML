"""Explainability: SHAP where supported, fallback otherwise."""
from __future__ import annotations
import numpy as np
import pandas as pd
from typing import Dict, Any, Optional


def _get_feature_names_from_preprocessor(preprocessor, numeric_features, categorical_features):
    names = list(numeric_features)
    try:
        ohe = preprocessor.named_transformers_["cat"].named_steps["onehot"]
        names.extend(ohe.get_feature_names_out(categorical_features).tolist())
    except Exception:
        names.extend(categorical_features)
    return names


def explain_prediction(model, preprocessor, X_input_df: pd.DataFrame, feature_names: list[str],
                       model_name: str = "model", max_display: int = 15) -> Dict[str, Any]:
    """Return explanation dict with shap values if possible, else fallback."""
    result = {"method": None, "available": False, "feature_contributions": [], "note": ""}

    # Transform
    try:
        X_t = preprocessor.transform(X_input_df)
    except Exception as e:
        result["note"] = f"Could not transform input: {e}"
        return result
    if hasattr(X_t, "toarray"):
        X_t = X_t.toarray()
    X_t = np.array(X_t)

    # Try SHAP
    try:
        import shap
        # choose explainer
        explainer = None
        if model_name.lower().find("logistic") != -1:
            explainer = shap.LinearExplainer(model, X_t, feature_perturbation="interventional")
            shap_values = explainer.shap_values(X_t)
        elif any(k in model_name.lower() for k in ["random forest", "xgboost", "catboost", "tree"]):
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(X_t)
        else:
            # fallback to explainer on predict_proba
            # use a small background of zeros
            background = np.zeros((1, X_t.shape[1]))
            def f(x):
                if hasattr(model, "predict_proba"):
                    return model.predict_proba(x)[:, 1]
                return model.predict(x)
            explainer = shap.Explainer(f, background, feature_names=feature_names)
            sv = explainer(X_t)
            shap_values = sv.values

        # normalize shap_values shape
        if isinstance(shap_values, list):
            # for binary classification sometimes [class0, class1]
            sv = np.array(shap_values[1]) if len(shap_values) > 1 else np.array(shap_values[0])
        else:
            sv = np.array(shap_values)
        if sv.ndim > 2:
            sv = sv[:, :, -1]
        if sv.ndim == 1:
            sv = sv.reshape(1, -1)
        contrib = sv[0]

        base = 0.0
        try:
            bv = explainer.expected_value
            if isinstance(bv, (list, np.ndarray)):
                base = float(bv[1]) if len(np.ravel(bv)) > 1 else float(np.ravel(bv)[0])
            else:
                base = float(bv)
        except Exception:
            base = 0.0

        items = []
        for name, val, xval in zip(feature_names, contrib, X_t[0]):
            items.append({"feature": name, "shap_value": float(val), "feature_value": float(xval) if np.isscalar(xval) else str(xval),
                          "direction": "increases_risk" if val > 0 else "decreases_risk"})
        items.sort(key=lambda d: abs(d["shap_value"]), reverse=True)
        result["method"] = "SHAP"
        result["available"] = True
        result["base_value"] = base
        result["feature_contributions"] = items[:max_display]
        result["all_contributions"] = items
        result["shap_values"] = contrib.tolist()
        result["feature_names"] = feature_names
        result["note"] = "SHAP values show feature contribution to the model output (not causal proof)."
        return result
    except Exception as e:
        result["note"] = f"SHAP unavailable ({e}). Using fallback explanation."

    # Fallback: coefficients or feature importances or permutation
    try:
        if hasattr(model, "coef_"):
            coefs = np.ravel(model.coef_)
            contrib = coefs * X_t[0]
            items = [{"feature": n, "shap_value": float(v), "feature_value": float(x), "direction": "increases_risk" if v>0 else "decreases_risk"}
                     for n, v, x in zip(feature_names, contrib, X_t[0])]
            items.sort(key=lambda d: abs(d["shap_value"]), reverse=True)
            result.update({"method":"Linear coefficients (fallback)", "available":True, "feature_contributions":items[:max_display], "all_contributions":items,
                           "note":"Fallback explanation based on linear model coefficients * feature values. Not SHAP."})
            return result
        if hasattr(model, "feature_importances_"):
            imps = np.array(model.feature_importances_)
            # direction unknown; use global importance and show value
            items = [{"feature": n, "shap_value": float(v), "feature_value": float(x), "direction": "important_feature"}
                     for n, v, x in zip(feature_names, imps, X_t[0])]
            items.sort(key=lambda d: abs(d["shap_value"]), reverse=True)
            result.update({"method":"Feature importance (fallback)", "available":True, "feature_contributions":items[:max_display], "all_contributions":items,
                           "note":"Fallback: global feature importance (no per-prediction direction). Not SHAP."})
            return result
    except Exception as e:
        result["note"] = f"No explanation available: {e}"

    return result


def global_feature_importance(model, feature_names: list[str], X_sample=None, y_sample=None) -> pd.DataFrame:
    """Return global importance dataframe."""
    if hasattr(model, "feature_importances_"):
        vals = np.array(model.feature_importances_)
        df = pd.DataFrame({"feature": feature_names, "importance": vals})
        return df.sort_values("importance", ascending=False).reset_index(drop=True)
    if hasattr(model, "coef_"):
        vals = np.abs(np.ravel(model.coef_))
        df = pd.DataFrame({"feature": feature_names, "importance": vals})
        return df.sort_values("importance", ascending=False).reset_index(drop=True)
    # permutation fallback
    if X_sample is not None and y_sample is not None:
        try:
            from sklearn.inspection import permutation_importance
            r = permutation_importance(model, X_sample, y_sample, n_repeats=5, random_state=42, scoring='f1')
            df = pd.DataFrame({"feature": feature_names, "importance": r.importances_mean})
            return df.sort_values("importance", ascending=False).reset_index(drop=True)
        except Exception:
            pass
    return pd.DataFrame({"feature": feature_names, "importance": [0.0]*len(feature_names)})
