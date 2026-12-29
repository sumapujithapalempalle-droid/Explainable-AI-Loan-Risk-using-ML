"""Preprocessing page."""
from __future__ import annotations
import streamlit as st
import pandas as pd
from src.preprocessing import prepare_data
from src.feature_engineering import add_engineered_features
from utils.helpers import PROCESSED_DIR, save_df


def render():
    st.title("⚙️ Data Preprocessing")
    df = st.session_state.get("combined_df")
    if df is None:
        df = st.session_state.get("mapped_df")
    if df is None:
        st.info("Upload/inspect/integrate a dataset first.")
        return

    st.write("Configure preprocessing. Transformations are fit on training data only (no leakage).")

    c1, c2, c3 = st.columns(3)
    with c1:
        target_col = st.selectbox("Target column", options=[c for c in ["default_flag","defaulted"] if c in df.columns] + [c for c in df.columns if c not in ("default_flag","defaulted")], index=0)
        test_size = st.slider("Test size", 0.1, 0.4, 0.2, 0.05)
    with c2:
        use_smote = st.selectbox("Handle class imbalance with SMOTE (if available)", ["No", "Yes"], index=0) == "Yes"
        random_state = st.number_input("Random state", value=42, step=1)
    with c3:
        st.write("**Derived features included**")
        st.caption("Debt-to-Income Ratio, Existing EMI Burden, Total Available Monthly Income, Loan Amount to Annual Income Ratio, Education Loan Financial Support Ratio, Estimated Monthly Loan Burden, Total Obligation Ratio.")

    if st.button("Run Preprocessing Preview", type="primary"):
        try:
            prepared = prepare_data(df, target_col=target_col, test_size=float(test_size), random_state=int(random_state), use_smote=use_smote)
            st.session_state["prepared"] = prepared
            st.session_state["target_col"] = target_col
            st.success("Preprocessing prepared successfully.")
        except Exception as e:
            st.error(f"Preprocessing failed: {e}")
            return

    prepared = st.session_state.get("prepared")
    if prepared is None:
        # show engineered preview anyway
        st.subheader("Feature Engineering Preview")
        eng = add_engineered_features(df).head(30)
        st.dataframe(eng, use_container_width=True)
        return

    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Train Rows", len(prepared.X_train))
    c2.metric("Test Rows", len(prepared.X_test))
    c3.metric("Features Used", len(prepared.feature_columns))
    c4.metric("Target", "default_flag")

    st.subheader("Target distribution (train)")
    st.write(prepared.y_train.value_counts().rename_axis("default_flag").reset_index(name="count"))

    st.subheader("Feature types")
    a,b = st.columns(2)
    with a:
        st.write("**Numeric features**")
        st.write(prepared.numeric_features)
    with b:
        st.write("**Categorical features**")
        st.write(prepared.categorical_features)

    st.subheader("Engineered/Prepared training sample")
    st.dataframe(prepared.X_train.head(30), use_container_width=True)

    # save processed
    eng = add_engineered_features(df)
    save_df(eng, f"{PROCESSED_DIR}/feature_engineered_dataset.csv")
    st.caption("Saved feature-engineered dataset to data/processed/feature_engineered_dataset.csv")
