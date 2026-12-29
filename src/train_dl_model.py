"""Train ANN/MLP model for tabular loan risk prediction."""
from __future__ import annotations
import os
import joblib
import numpy as np
import pandas as pd
from typing import Dict, Any
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, balanced_accuracy_score, confusion_matrix, roc_curve
from .preprocessing import prepare_data, fit_transform


def _safe_auc(y_true, y_prob):
    try:
        if len(np.unique(y_true)) < 2:
            return None
        return float(roc_auc_score(y_true, y_prob))
    except Exception:
        return None


def train_ann(df: pd.DataFrame, target_col: str = "default_flag", test_size: float = 0.2,
              random_state: int = 42, use_smote: bool = False, models_dir: str = "models") -> Dict[str, Any]:
    """Trains MLP (sklearn) as portable ANN. Uses TF/Keras if available for an extra model."""
    prepared = prepare_data(df, target_col=target_col, test_size=test_size, random_state=random_state)
    X_train, X_test, y_train, y_test, feature_names = fit_transform(prepared, use_smote=use_smote)

    if len(np.unique(y_train)) < 2:
        raise ValueError("Training target has only one class.")

    results = []
    models = {}

    # Sklearn MLP (always available)
    mlp = MLPClassifier(hidden_layer_sizes=(64, 32), activation='relu', solver='adam', max_iter=300,
                        random_state=random_state, early_stopping=True, validation_fraction=0.15)
    mlp.fit(X_train, y_train)
    y_pred = mlp.predict(X_test)
    y_prob = mlp.predict_proba(X_test)[:, 1]
    res = {
        "model": "ANN (MLPClassifier)",
        "status": "ok",
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc": _safe_auc(y_test, y_prob),
        "balanced_accuracy": float(balanced_accuracy_score(y_test, y_pred)),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
    }
    if len(np.unique(y_test)) > 1:
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        res["roc_curve"] = {"fpr": fpr.tolist()[:200], "tpr": tpr.tolist()[:200]}
    else:
        res["roc_curve"] = None
    res["y_pred"] = y_pred.tolist()
    res["y_prob"] = y_prob.tolist()
    # training loss curve
    if hasattr(mlp, 'loss_curve_'):
        res["loss_curve"] = [float(x) for x in mlp.loss_curve_]
    results.append(res)
    models["ANN (MLPClassifier)"] = mlp

    # Optional TensorFlow/Keras
    try:
        import tensorflow as tf
        from tensorflow import keras
        tf.random.set_seed(random_state)
        model = keras.Sequential([
            keras.layers.Input(shape=(X_train.shape[1],)),
            keras.layers.Dense(64, activation='relu'),
            keras.layers.Dropout(0.2),
            keras.layers.Dense(32, activation='relu'),
            keras.layers.Dropout(0.1),
            keras.layers.Dense(1, activation='sigmoid')
        ])
        model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
        # class weights
        pos = float((y_train == 1).sum()); neg = float((y_train == 0).sum())
        cw = {0: 1.0, 1: (neg/pos) if pos>0 else 1.0}
        hist = model.fit(X_train, y_train, validation_split=0.15, epochs=30, batch_size=32, verbose=0, class_weight=cw)
        y_prob_tf = model.predict(X_test, verbose=0).ravel()
        y_pred_tf = (y_prob_tf >= 0.5).astype(int)
        res2 = {
            "model": "ANN (Keras)",
            "status": "ok",
            "accuracy": float(accuracy_score(y_test, y_pred_tf)),
            "precision": float(precision_score(y_test, y_pred_tf, zero_division=0)),
            "recall": float(recall_score(y_test, y_pred_tf, zero_division=0)),
            "f1": float(f1_score(y_test, y_pred_tf, zero_division=0)),
            "roc_auc": _safe_auc(y_test, y_prob_tf),
            "balanced_accuracy": float(balanced_accuracy_score(y_test, y_pred_tf)),
            "confusion_matrix": confusion_matrix(y_test, y_pred_tf).tolist(),
            "y_pred": y_pred_tf.tolist(),
            "y_prob": y_prob_tf.tolist(),
            "loss_curve": [float(x) for x in hist.history.get('loss', [])],
            "val_loss_curve": [float(x) for x in hist.history.get('val_loss', [])],
        }
        if len(np.unique(y_test)) > 1:
            fpr, tpr, _ = roc_curve(y_test, y_prob_tf)
            res2["roc_curve"] = {"fpr": fpr.tolist()[:200], "tpr": tpr.tolist()[:200]}
        else:
            res2["roc_curve"] = None
        results.append(res2)
        os.makedirs(models_dir, exist_ok=True)
        model.save(os.path.join(models_dir, "ann_keras.keras"))
        models["ANN (Keras)"] = "saved_keras"
    except Exception as e:
        results.append({"model": "ANN (Keras)", "status": "unavailable", "error": str(e)})

    os.makedirs(models_dir, exist_ok=True)
    joblib.dump(mlp, os.path.join(models_dir, "ann_mlp.joblib"))
    # ensure preprocessor/meta saved
    joblib.dump(prepared.preprocessor, os.path.join(models_dir, "preprocessor.joblib"))
    meta = {
        "feature_columns": prepared.feature_columns,
        "numeric_features": prepared.numeric_features,
        "categorical_features": prepared.categorical_features,
        "feature_names": feature_names,
        "target_col": target_col,
    }
    joblib.dump(meta, os.path.join(models_dir, "model_meta.joblib"))

    comparison = pd.DataFrame([{k:v for k,v in r.items() if k not in ("confusion_matrix","roc_curve","y_pred","y_prob","loss_curve","val_loss_curve")} for r in results])
    return {"results": results, "comparison": comparison, "feature_names": feature_names, "prepared": prepared, "fitted_models": models}
