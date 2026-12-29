"""Data integration page."""
from __future__ import annotations
import os
import json
import pandas as pd
import streamlit as st
from src.dataset_integrator import integrate_datasets
from src.data_validator import validate_dataframe
from src.dataset_analyzer import quality_issues
from src.report_generator import save_dataset_reports
from utils.helpers import PROCESSED_DIR, ORIGINAL_DIR, SYNTHETIC_DIR, REPORTS_DIR, save_df


def render():
    st.title("🔗 Dataset Integration")
    st.write("Merge the original (mapped) dataset with the synthetic dataset into a standardized, validated combined dataset.")

    original = st.session_state.get("mapped_df")
    if original is None:
        original = st.session_state.get("raw_df")
    synthetic = st.session_state.get("synthetic_df")

    if original is None:
        st.info("Upload a dataset first.")
        return

    c1, c2 = st.columns(2)
    c1.metric("Original Rows", len(original))
    c2.metric("Synthetic Rows", len(synthetic) if synthetic is not None else 0)

    include_missing = st.selectbox("Include missing schema features as columns", ["Yes", "No"], index=0) == "Yes"
    if st.button("Integrate Datasets", type="primary"):
        with st.spinner("Integrating..."):
            combined, report = integrate_datasets(original, synthetic, include_missing_features=include_missing)
            st.session_state["combined_df"] = combined
            st.session_state["integration_report"] = report

            # save outputs
            save_df(original, os.path.join(ORIGINAL_DIR, "uploaded_original_dataset.csv"))
            if synthetic is not None:
                save_df(synthetic, os.path.join(SYNTHETIC_DIR, "synthetic_generated_dataset.csv"))
            save_df(combined, os.path.join(PROCESSED_DIR, "combined_final_dataset.csv"))

            # reports
            issues = pd.DataFrame(quality_issues(combined))
            miss = st.session_state.get("missing_features", {})
            syn_report = st.session_state.get("synthetic_report", {})
            paths = save_dataset_reports(combined, issues, miss, syn_report, output_dir=REPORTS_DIR)
            st.session_state["report_paths"] = paths
        st.success("Integration complete.")
        st.json(report)

    combined = st.session_state.get("combined_df")
    if combined is not None:
        st.subheader("Combined Dataset")
        st.dataframe(combined.head(50), use_container_width=True)
        c1,c2,c3,c4 = st.columns(4)
        c1.metric("Total Rows", len(combined))
        c2.metric("Columns", combined.shape[1])
        c3.metric("Duplicates", int(combined.duplicated().sum()))
        if "default_flag" in combined.columns:
            rate = pd.to_numeric(combined["default_flag"], errors="coerce").mean()
            c4.metric("Default Rate", f"{rate*100:.1f}%" if pd.notna(rate) else "N/A")

        st.write("**Source breakdown**")
        if "data_source" in combined.columns:
            st.dataframe(combined["data_source"].value_counts().rename_axis("data_source").reset_index(name="count"), use_container_width=True)

        st.write("**Validation issues (sample)**")
        v = validate_dataframe(combined)
        if v.empty:
            st.success("No basic validation issues.")
        else:
            st.dataframe(v.head(200), use_container_width=True)
        st.download_button("Download Combined CSV", data=combined.to_csv(index=False).encode("utf-8"), file_name="combined_final_dataset.csv", mime="text/csv")
