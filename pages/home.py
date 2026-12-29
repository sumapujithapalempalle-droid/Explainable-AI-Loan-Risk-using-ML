"""Home dashboard page."""
from __future__ import annotations
import streamlit as st
import pandas as pd


def render():
    st.title("🏦 Machine Learning-Based Explainable Loan Risk Dashboard")
    st.caption("Predictive decision support for Indian banking scenarios (research use only)")

    st.markdown(
        """
This dashboard supports **Education Loan** and **Personal/Business Loan** risk analysis with:
- dataset upload and intelligent inspection,
- synthetic data generation (based on dataset patterns + documented assumptions),
- original + synthetic dataset integration,
- ML/DL model training and comparison,
- SHAP-based explainability,
- applicant-level risk prediction and downloadable reports.
"""
    )

    col1, col2, col3, col4 = st.columns(4)
    df = st.session_state.get("combined_df")
    raw = st.session_state.get("raw_df")
    model_res = st.session_state.get("train_results")
    pred = st.session_state.get("last_prediction")

    with col1:
        st.metric("Uploaded Rows", len(raw) if raw is not None else 0)
    with col2:
        st.metric("Combined Rows", len(df) if df is not None else 0)
    with col3:
        n_models = 0
        if model_res and model_res.get("results"):
            n_models = sum(1 for r in model_res["results"] if r.get("status") == "ok")
        st.metric("Trained Models", n_models)
    with col4:
        st.metric("Last Predicted Risk", pred.get("risk_category") if pred else "—")

    st.markdown("---")
    st.subheader("Workflow")
    steps = [
        "Upload a dataset (CSV/Excel).",
        "Inspect quality, missing features, and target availability.",
        "Generate synthetic data for missing/underrepresented cases (optional but supported).",
        "Integrate original + synthetic data with provenance tracking.",
        "Preprocess and train ML/DL models.",
        "Evaluate models and view explainability.",
        "Predict risk for a new applicant and export reports.",
    ]
    for i, s in enumerate(steps, 1):
        st.write(f"{i}. {s}")

    if df is not None:
        st.markdown("---")
        st.subheader("Current Combined Dataset Snapshot")
        c1, c2, c3 = st.columns(3)
        with c1:
            st.write("**Loan types**")
            if "loan_type" in df.columns:
                st.dataframe(df["loan_type"].value_counts().rename_axis("loan_type").reset_index(name="count"), use_container_width=True)
            else:
                st.info("No loan_type column.")
        with c2:
            st.write("**Data source**")
            if "data_source" in df.columns:
                st.dataframe(df["data_source"].value_counts().rename_axis("data_source").reset_index(name="count"), use_container_width=True)
        with c3:
            st.write("**Target (default_flag)**")
            if "default_flag" in df.columns:
                st.dataframe(pd.to_numeric(df["default_flag"], errors="coerce").value_counts(dropna=False).rename_axis("default_flag").reset_index(name="count"), use_container_width=True)
            else:
                st.info("No default_flag column yet.")

    st.markdown("---")
    st.warning("Disclaimer: Outputs are probabilistic model estimates for research/decision support. They are **not** actual bank approval decisions.")