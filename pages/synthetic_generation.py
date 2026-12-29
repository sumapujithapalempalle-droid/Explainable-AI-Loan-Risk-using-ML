"""Synthetic data generation page."""
from __future__ import annotations
import os
import json
import pandas as pd
import streamlit as st
from src.synthetic_generator import generate_synthetic
from utils.helpers import SYNTHETIC_DIR, save_df


def render():
    st.title("🧪 Synthetic Data Generation")
    st.write("Generate synthetic loan records based on uploaded dataset patterns and documented risk assumptions. Original data is never overwritten.")

    base_df = st.session_state.get("mapped_df")
    if base_df is None:
        base_df = st.session_state.get("raw_df")
    if base_df is None:
        st.info("Upload and inspect a dataset first.")
        return

    has_target = "default_flag" in base_df.columns and pd.to_numeric(base_df["default_flag"], errors="coerce").notna().sum() > 0

    c1, c2 = st.columns(2)
    with c1:
        do_generate = st.selectbox("Generate Synthetic Data", ["Yes", "No"], index=0)
        n = st.number_input("Number of Synthetic Records", min_value=50, max_value=20000, value=500, step=50)
        loan_type = st.selectbox("Loan Type", ["Both", "Education", "Personal", "Business"], index=0)
        include_missing = st.selectbox("Include Missing Features", ["Yes", "No"], index=0) == "Yes"
    with c2:
        balance = st.selectbox("Balance Default and Non-Default Classes", ["Yes", "No"], index=0) == "Yes"
        preserve = st.selectbox("Preserve Original Data", ["Yes"], index=0)
        method = st.selectbox("Synthetic Generation Method", [
            "statistical_sampling (recommended fallback)",
            "conditional_sampling_from_dataset",
            "rule_based_risk_simulation",
        ], index=0)
        st.caption("SDV/CTGAN can be integrated as an optional method; this environment-safe implementation uses statistical/conditional sampling + documented risk simulation.")

    if not has_target:
        st.warning("The uploaded/mapped dataset has no usable `default_flag` target. You may generate a **synthetic research target** using a documented risk simulation. This must NOT be treated as real banking outcome data.")
        target_mode = st.selectbox("Target mode (no real target detected)", [
            "synthetic_research_target",
            "do_not_create_target"
        ], index=0)
    else:
        target_mode = "preserve_if_present"
        st.success("Real/default target detected in the base dataset. Synthetic rows will include simulated labels marked as synthetic; use with care when mixing with real labels.")

    if do_generate == "Yes" and st.button("Generate Synthetic Dataset", type="primary"):
        method_key = "statistical_sampling" if method.startswith("statistical") else ("conditional_sampling" if method.startswith("conditional") else "rule_based_risk_simulation")
        with st.spinner("Generating synthetic records..."):
            syn_df, report = generate_synthetic(
                original_df=base_df,
                n=int(n),
                loan_type=loan_type,
                include_missing_features=include_missing,
                balance_classes=balance,
                method=method_key,
                target_mode=target_mode,
                random_state=42,
            )
        st.session_state["synthetic_df"] = syn_df
        st.session_state["synthetic_report"] = report
        save_df(syn_df, os.path.join(SYNTHETIC_DIR, "synthetic_generated_dataset.csv"))
        with open(os.path.join(SYNTHETIC_DIR, "synthetic_generation_report.json"), "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        st.success(f"Generated {len(syn_df)} synthetic records.")

    syn_df = st.session_state.get("synthetic_df")
    report = st.session_state.get("synthetic_report", {})
    if syn_df is not None:
        st.subheader("Synthetic Dataset Preview")
        st.dataframe(syn_df.head(50), use_container_width=True)
        c1,c2,c3,c4 = st.columns(4)
        c1.metric("Synthetic Rows", len(syn_df))
        c2.metric("Columns", syn_df.shape[1])
        if "default_flag" in syn_df.columns:
            c3.metric("Default Rate", f"{pd.to_numeric(syn_df['default_flag'], errors='coerce').mean()*100:.1f}%")
        if "loan_type" in syn_df.columns:
            c4.metric("Loan Types", syn_df['loan_type'].nunique())
        st.write("**Generation report**")
        st.json(report)
        st.download_button("Download Synthetic CSV", data=syn_df.to_csv(index=False).encode("utf-8"), file_name="synthetic_generated_dataset.csv", mime="text/csv")
