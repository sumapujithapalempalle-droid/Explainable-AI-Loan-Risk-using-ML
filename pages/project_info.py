"""Project information page."""
from __future__ import annotations
import streamlit as st

def render():
    st.title("ℹ️ Project Information")
    st.markdown("""
## Project Title
**Design and Evaluation of a Machine Learning-Based Explainable Loan Risk Dashboard for Predictive Decision Support**

## Purpose
This project is a research-oriented decision-support system for Indian banking loan scenarios. It estimates default risk and explains model outputs.
It does **not** make actual bank loan approval decisions.

## Supported Loan Types
- Education Loan
- Personal Loan
- Business Loan (supported as a category; can be evaluated with the personal/business flow)

## Core Features
- Dataset upload (CSV/XLSX/XLS)
- Intelligent dataset inspection and quality checks
- Column mapping to a canonical schema
- Synthetic data generation with documented assumptions
- Original + synthetic dataset integration with provenance (`data_source`)
- Preprocessing with leakage prevention (fit on training data only)
- ML models: Logistic Regression, Random Forest, XGBoost, CatBoost (optional)
- DL model: ANN/MLP (sklearn), optional Keras
- Evaluation: Accuracy, Precision, Recall, F1, ROC-AUC, Balanced Accuracy, Confusion Matrix
- Explainability: SHAP when supported, labeled fallback otherwise
- Applicant-level prediction with risk category and report export

## Risk Categories (configurable)
- Low Risk: default probability < 0.30 (default)
- Medium Risk: 0.30 to < 0.60 (default)
- High Risk: >= 0.60 (default)

Thresholds can be adjusted in the prediction page.

## Leakage Prevention
The following are excluded from model inputs:
- `default_flag`, `repayment_status`, `risk_category`, and target-derived fields.

## Synthetic Data Note
Synthetic records are generated from observed distributions/rules and clearly labeled with `data_source = Synthetic`.
If no real default target exists, synthetic labels are marked as research-simulated and must not be treated as real banking outcomes.

## Ethics / Disclaimer
- For academic/research decision support only.
- Predictions are probabilistic and may be wrong.
- Do not use as the sole basis for real lending decisions.
""")
