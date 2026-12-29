"""Preprocessing pipeline: split, impute, encode, scale. No leakage."""
from __future__ import annotations
import pandas as pd
import numpy as np
from dataclasses import dataclass
from typing import List, Optional, Tuple, Dict, Any
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from .feature_engineering import add_engineered_features, get_feature_columns


@dataclass
class PreparedData:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    feature_columns: List[str]
    categorical_features: List[str]
    numeric_features: List[str]
    preprocessor: ColumnTransformer
    raw_train: pd.DataFrame
    raw_test: pd.DataFrame


def _build_preprocessor(numeric_features: List[str], categorical_features: List[str]) -> ColumnTransformer:
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", num_pipe, numeric_features),
        ("cat", cat_pipe, categorical_features),
    ], remainder="drop")


def prepare_data(
    df: pd.DataFrame,
    target_col: str = "default_flag",
    test_size: float = 0.2,
    random_state: int = 42,
    use_smote: bool = False,
) -> PreparedData:
    data = add_engineered_features(df).copy()

    if target_col not in data.columns:
        raise ValueError(f"Target column '{target_col}' not found. Available: {list(data.columns)[:20]}...")

    # drop rows without target
    data = data[pd.to_numeric(data[target_col], errors="coerce").notna()].copy()
    data[target_col] = pd.to_numeric(data[target_col], errors="coerce").astype(int)
    data = data[data[target_col].isin([0, 1])].copy()
    if data.empty:
        raise ValueError("No valid rows with target 0/1 after cleaning.")

    # remove duplicates (exact) for training integrity but keep a copy note
    data = data.drop_duplicates()

    feature_cols = get_feature_columns(data)
    # ensure target not inside
    feature_cols = [c for c in feature_cols if c != target_col]

    X = data[feature_cols].copy()
    y = data[target_col].copy()

    # identify numeric/categorical
    numeric_features = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    categorical_features = [c for c in X.columns if c not in numeric_features]

    # drop extremely high-cardinality categoricals to avoid blowup
    keep_cat = []
    for c in categorical_features:
        nun = X[c].nunique(dropna=True)
        if nun <= 50:
            keep_cat.append(c)
    categorical_features = keep_cat
    used_cols = numeric_features + categorical_features
    X = X[used_cols]

    stratify = y if y.nunique() > 1 and y.value_counts().min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=stratify
    )

    preprocessor = _build_preprocessor(numeric_features, categorical_features)
    # fit happens in training code; we return unfitted preprocessor

    raw_train = data.loc[X_train.index].copy()
    raw_test = data.loc[X_test.index].copy()

    return PreparedData(
        X_train=X_train, X_test=X_test, y_train=y_train, y_test=y_test,
        feature_columns=used_cols, categorical_features=categorical_features,
        numeric_features=numeric_features, preprocessor=preprocessor,
        raw_train=raw_train, raw_test=raw_test,
    )


def fit_transform(prepared: PreparedData, use_smote: bool = False):
    X_train_t = prepared.preprocessor.fit_transform(prepared.X_train)
    X_test_t = prepared.preprocessor.transform(prepared.X_test)
    y_train = prepared.y_train.values
    y_test = prepared.y_test.values

    feature_names = get_feature_names(prepared.preprocessor, prepared.numeric_features, prepared.categorical_features)

    if use_smote:
        try:
            from imblearn.over_sampling import SMOTE
            # only apply if minority has enough samples
            min_class = min(pd.Series(y_train).value_counts())
            if min_class >= 6 and len(y_train) >= 20:
                k = min(5, min_class - 1)
                sm = SMOTE(random_state=42, k_neighbors=k)
                X_train_t, y_train = sm.fit_resample(X_train_t, y_train)
        except Exception:
            pass

    return X_train_t, X_test_t, y_train, y_test, feature_names


def get_feature_names(preprocessor: ColumnTransformer, numeric_features: List[str], categorical_features: List[str]) -> List[str]:
    names = list(numeric_features)
    try:
        ohe = preprocessor.named_transformers_["cat"].named_steps["onehot"]
        cat_names = ohe.get_feature_names_out(categorical_features).tolist()
        names.extend(cat_names)
    except Exception:
        names.extend(categorical_features)
    return names
