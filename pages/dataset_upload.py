"""Dataset upload page."""
from __future__ import annotations
import os
import pandas as pd
import streamlit as st
from utils.helpers import ORIGINAL_DIR, save_df


def _read_uploaded(file) -> pd.DataFrame:
    name = file.name.lower()
    if name.endswith(".csv"):
        return pd.read_csv(file)
    if name.endswith(".xlsx"):
        return pd.read_excel(file, engine="openpyxl")
    if name.endswith(".xls"):
        # xlrd needed for old xls; fallback
        try:
            return pd.read_excel(file, engine="xlrd")
        except Exception:
            return pd.read_excel(file)
    raise ValueError("Unsupported file type. Please upload CSV, XLSX, or XLS.")


def render():
    st.title("📤 Dataset Upload")
    st.write("Upload an existing loan dataset (CSV/XLSX/XLS). The original file is preserved; analysis works on a copy.")

    uploaded = st.file_uploader("Upload loan dataset", type=["csv", "xlsx", "xls"])
    if uploaded is not None:
        try:
            df = _read_uploaded(uploaded)
            st.session_state["raw_df"] = df.copy()
            st.session_state["raw_filename"] = uploaded.name
            # save original copy
            safe_name = os.path.splitext(os.path.basename(uploaded.name))[0]
            out_path = os.path.join(ORIGINAL_DIR, f"uploaded_original_dataset.csv")
            save_df(df, out_path)
            # also keep named copy
            save_df(df, os.path.join(ORIGINAL_DIR, f"{safe_name}_original_copy.csv"))
            st.success(f"Loaded '{uploaded.name}' with {df.shape[0]} rows and {df.shape[1]} columns.")
        except Exception as e:
            st.error(f"Could not read file: {e}")
            return

    df = st.session_state.get("raw_df")
    if df is None:
        st.info("No dataset loaded yet. Upload a file to begin.")
        return

    st.subheader("Preview")
    st.write(f"**File:** {st.session_state.get('raw_filename','')}")
    st.dataframe(df.head(50), use_container_width=True)

    c1, c2, c3 = st.columns(3)
    c1.metric("Rows", df.shape[0])
    c2.metric("Columns", df.shape[1])
    c3.metric("Duplicate Rows", int(df.duplicated().sum()))

    with st.expander("Column names and types"):
        dtypes = pd.DataFrame({"column": df.columns, "dtype": [str(t) for t in df.dtypes]})
        st.dataframe(dtypes, use_container_width=True)

    st.caption("Next step: go to **Dataset Inspection** to profile quality and map columns to the project schema.")