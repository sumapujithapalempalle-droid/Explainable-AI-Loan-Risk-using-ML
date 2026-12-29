"""Utility helpers for the Streamlit app."""
from __future__ import annotations
import os
import json
import pandas as pd
import streamlit as st

DATA_DIR = os.path.join("data")
ORIGINAL_DIR = os.path.join(DATA_DIR, "original")
SYNTHETIC_DIR = os.path.join(DATA_DIR, "synthetic")
PROCESSED_DIR = os.path.join(DATA_DIR, "processed")
MODELS_DIR = os.path.join("models")
REPORTS_DIR = os.path.join("reports")

for d in [ORIGINAL_DIR, SYNTHETIC_DIR, PROCESSED_DIR, MODELS_DIR, REPORTS_DIR]:
    os.makedirs(d, exist_ok=True)


def save_df(df: pd.DataFrame, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    return path


def load_df(path: str):
    if not os.path.exists(path):
        return None
    return pd.read_csv(path)


def set_state(key, value):
    st.session_state[key] = value


def get_state(key, default=None):
    return st.session_state.get(key, default)


def show_df_download(df: pd.DataFrame, filename: str, label: str = "Download CSV"):
    csv = df.to_csv(index=False).encode("utf-8")
    st.download_button(label, data=csv, file_name=filename, mime="text/csv")


def risk_category(prob_default: float, low_max: float = 0.30, med_max: float = 0.60) -> str:
    if prob_default < low_max:
        return "Low Risk"
    if prob_default < med_max:
        return "Medium Risk"
    return "High Risk"
