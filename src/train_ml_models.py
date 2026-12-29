"""Train and compare traditional ML models."""
from __future__ import annotations
import os
import joblib
import numpy as np
import pandas as pd
from typing import Dict, Any
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    balanced_accuracy_score, confusion_matrix, roc_curve
)
from .preprocessing import prepare_data, fit_transform, get_feature_names


def _safe_auc(y_true, y_prob):
    try:
        if len(np.unique(y_true)) < 2:
            return None
        return float(roc_auc_score(y_true, y_prob))
    except Exception:
        return None


def evaluate_model(name, model, X_test, y_test) -> Dict[str, Any]:
    y_pred = model.predict(X_test)
    y_prob = None
    if hasattr(model, "predict_proba"):
        try:
            y_prob = model.predict_proba(X_test)[:, 1]
        except Exception:
            y_prob = None
    elif hasattr(model, "decision_function"):
        try:
            scores = model.decision_function(X_test)
            y_prob = 1/(1+np.exp(-scores))
        except Exception:
            y_prob = None

    res = {
        "model": name,
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc": _safe_auc(y_test, y_prob) if y_prob is not None else None,
        "balanced_accuracy": float(balanced_accuracy_score(y_test, y_pred)),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
    }
    # roc curve points
    if y_prob is not None and len(np.unique(y_test)) > 1:
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        res["roc_curve"] = {"fpr": fpr.tolist()[:200], "tpr": tpr.tolist()[:200]}
    else:
        res["roc_curve"] = None
    res["y_pred"] = y_pred.tolist()
    res["y_prob"] = y_prob.tolist() if y_prob is not None else None
    return res


def train_models(df: pd.DataFrame, target_col: str = "default_flag", test_size: float = 0.2,
                 random_state: int = 42, use_smote: bool = False, models_dir: str = "models") -> Dict[str, Any]:
    prepared = prepare_data(df, target_col=target_col, test_size=test_size, random_state=random_state)
    X_train, X_test, y_train, y_test, feature_names = fit_transform(prepared, use_smote=use_smote)

    # handle degenerate target
    if len(np.unique(y_train)) < 2:
        raise ValueError("Training target has only one class. Need both default and non-default examples to train a classifier.")

    models = {}

    # Logistic Regression
    lr = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=random_state)
    lr.fit(X_train, y_train)
    models["Logistic Regression"] = lr

    # Random Forest
    rf = RandomForestClassifier(n_estimators=200, random_state=random_state, class_weight="balanced", n_jobs=-1)
    rf.fit(X_train, y_train)
    models["Random Forest"] = rf

    # XGBoost (optional)
    try:
        from xgboost import XGBClassifier
        # scale_pos_weight for imbalance
        pos = float((y_train == 1).sum())
        neg = float((y_train == 0).sum())
        spw = (neg / pos) if pos > 0 else 1.0
        xgb = XGBClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.9, colsample_bytree=0.9,
            reg_lambda=1.0, random_state=random_state, eval_metric="logloss", scale_pos_weight=spw,
            n_jobs=-1
        )
        xgb.fit(X_train, y_train)
        models["XGBoost"] = xgb
    except Exception as e:
        models["XGBoost"] = None
        xgb_error = str(e)
    else:
        xgb_error = None

    # CatBoost (optional)
    try:
        from catboost import CatBoostClassifier
        pos = float((y_train == 1).sum())
        neg = float((y_train == 0).sum())
        spw = (neg / pos) if pos > 0 else 1.0
        cb = CatBoostClassifier(
            iterations=400, depth=6, learning_rate=0.05, random_seed=random_state,
            verbose=False, loss_function="Logloss", scale_pos_weight=spw
        )
        cb.fit(X_train, y_train)
        models["CatBoost"] = cb
    except Exception as e:
        models["CatBoost"] = None
        cb_error = str(e)
    else:
        cb_error = None

    results = []
    fitted = {}
    for name, model in models.items():
        if model is None:
            results.append({"model": name, "status": "unavailable", "error": xgb_error if name=="XGBoost" else cb_error})
            continue
        res = evaluate_model(name, model, X_test, y_test)
        res["status"] = "ok"
        results.append(res)
        fitted[name] = model

    # save
    os.makedirs(models_dir, exist_ok=True)
    joblib.dump(prepared.preprocessor, os.path.join(models_dir, "preprocessor.joblib"))
    meta = {
        "feature_columns": prepared.feature_columns,
        "numeric_features": prepared.numeric_features,
        "categorical_features": prepared.categorical_features,
        "feature_names": feature_names,
        "target_col": target_col,
    }
    joblib.dump(meta, os.path.join(models_dir, "model_meta.joblib"))
    for name, model in fitted.items():
        safe = name.lower().replace(" ", "_")
        joblib.dump(model, os.path.join(models_dir, f"{safe}.joblib"))

    # also save comparison
    comparison = pd.DataFrame([{k:v for k,v in r.items() if k not in ("confusion_matrix","roc_curve","y_pred","y_prob")} for r in results])
    comparison.to_csv(os.path.join(models_dir, "model_comparison.csv"), index=False)

    return {
        "results": results,
        "comparison": comparison,
        "feature_names": feature_names,
        "prepared": prepared,
        "X_test": X_test,
        "y_test": y_test,
        "fitted_models": fitted,
    }
