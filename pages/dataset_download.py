"""Dataset download page."""
from __future__ import annotations
import os
import json
import streamlit as st
import pandas as pd
from utils.helpers import ORIGINAL_DIR, SYNTHETIC_DIR, PROCESSED_DIR, REPORTS_DIR


def _download_file(path, label):
    if os.path.exists(path):
        with open(path, 'rb') as f:
            st.download_button(label, data=f.read(), file_name=os.path.basename(path))
    else:
        st.caption(f"Not found yet: {path}")


def render():
    st.title("⬇️ Dataset Download & Reports")
    st.write("Download original, synthetic, combined datasets and generated reports.")

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Datasets")
        _download_file(os.path.join(ORIGINAL_DIR, 'uploaded_original_dataset.csv'), 'Download Original Uploaded Dataset (CSV)')
        _download_file(os.path.join(SYNTHETIC_DIR, 'synthetic_generated_dataset.csv'), 'Download Synthetic Dataset (CSV)')
        _download_file(os.path.join(PROCESSED_DIR, 'combined_final_dataset.csv'), 'Download Combined Final Dataset (CSV)')
        _download_file(os.path.join(PROCESSED_DIR, 'mapped_dataset.csv'), 'Download Mapped Dataset (CSV)')
        _download_file(os.path.join(PROCESSED_DIR, 'feature_engineered_dataset.csv'), 'Download Feature-Engineered Dataset (CSV)')

    with c2:
        st.subheader("Reports")
        _download_file(os.path.join(REPORTS_DIR, 'dataset_quality_report.csv'), 'Download Data Quality Report (CSV)')
        _download_file(os.path.join(REPORTS_DIR, 'missing_features_report.csv'), 'Download Missing Features Report (CSV)')
        _download_file(os.path.join(REPORTS_DIR, 'synthetic_generation_report.json'), 'Download Synthetic Generation Report (JSON)')
        _download_file(os.path.join(REPORTS_DIR, 'dataset_summary.json'), 'Download Dataset Summary (JSON)')
        _download_file(os.path.join('models', 'model_comparison.csv'), 'Download Model Comparison (CSV)')

    st.markdown("---")
    st.subheader("Session Data Preview")
    combined = st.session_state.get('combined_df')
    if combined is not None:
        st.dataframe(combined.head(100), use_container_width=True)
        st.download_button('Download current session combined CSV', data=combined.to_csv(index=False).encode('utf-8'), file_name='combined_final_dataset_session.csv')
    else:
        st.info('No combined dataset in session yet.')
