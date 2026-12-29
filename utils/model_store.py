"""Load/save model artifacts."""
from __future__ import annotations
import os
import joblib
import pandas as pd

MODELS_DIR = os.path.join('models')

def list_available_models(models_dir: str = MODELS_DIR):
    if not os.path.exists(models_dir):
        return []
    files = os.listdir(models_dir)
    names = []
    mapping = {
        'logistic_regression.joblib': 'Logistic Regression',
        'random_forest.joblib': 'Random Forest',
        'xgboost.joblib': 'XGBoost',
        'catboost.joblib': 'CatBoost',
        'ann_mlp.joblib': 'ANN (MLPClassifier)',
    }
    for f, name in mapping.items():
        if f in files:
            names.append(name)
    return names

def load_artifacts(models_dir: str = MODELS_DIR):
    meta_path = os.path.join(models_dir, 'model_meta.joblib')
    prep_path = os.path.join(models_dir, 'preprocessor.joblib')
    meta = joblib.load(meta_path) if os.path.exists(meta_path) else None
    preprocessor = joblib.load(prep_path) if os.path.exists(prep_path) else None
    return preprocessor, meta

def load_model(name: str, models_dir: str = MODELS_DIR):
    mapping = {
        'Logistic Regression': 'logistic_regression.joblib',
        'Random Forest': 'random_forest.joblib',
        'XGBoost': 'xgboost.joblib',
        'CatBoost': 'catboost.joblib',
        'ANN (MLPClassifier)': 'ann_mlp.joblib',
    }
    fname = mapping.get(name)
    if not fname:
        return None
    path = os.path.join(models_dir, fname)
    if not os.path.exists(path):
        return None
    return joblib.load(path)
