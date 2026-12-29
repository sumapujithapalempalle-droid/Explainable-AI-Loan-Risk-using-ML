"""Dataset inspection and mapping page."""
from __future__ import annotations
import pandas as pd
import streamlit as st
from src.dataset_analyzer import analyze_dataset, quality_issues
from src.column_mapper import suggest_mapping, apply_mapping, missing_required_columns
from src.data_validator import validate_dataframe, coerce_basic_types, normalize_default_flag
from utils.helpers import PROCESSED_DIR, save_df


def render():
    st.title("🔎 Dataset Inspection")
    df = st.session_state.get("raw_df")
    if df is None:
        st.info("Upload a dataset first.")
        return

    report = analyze_dataset(df, name=st.session_state.get("raw_filename", "uploaded_dataset"))

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", report["rows"])
    c2.metric("Columns", report["columns"])
    c3.metric("Duplicates", report["duplicate_rows"])
    c4.metric("Target", str(report.get("target_variable")))

    with st.expander("Dataset profile", expanded=True):
        colA, colB = st.columns(2)
        with colA:
            st.write("**Numerical features**")
            st.write(report["numerical_features"])
            st.write("**Categorical features**")
            st.write(report["categorical_features"])
        with colB:
            st.write("**Loan types present**")
            st.write(report["loan_types_present"] or "(not detected)")
            st.write("**Missing values (top)**")
            miss = pd.DataFrame([{"column":k,"missing":v,"missing_%":report["missing_percent"][k]} for k,v in report["missing_values"].items() if v>0])
            if miss.empty:
                st.success("No missing values.")
            else:
                st.dataframe(miss.sort_values("missing", ascending=False), use_container_width=True)

    st.subheader("Distributions")
    d1, d2 = st.columns(2)
    with d1:
        st.write("**Default / status distribution**")
        st.write(report.get("default_distribution") or "Not found")
        st.write("**Class balance**")
        st.write(report.get("class_balance") or "N/A")
    with d2:
        st.write("**Age summary**")
        st.write(report.get("age_distribution") or "Not found")
        st.write("**Credit score summary**")
        st.write(report.get("credit_score_distribution") or "Not found")
        st.write("**Income summary**")
        st.write(report.get("income_distribution") or "Not found")
        st.write("**Loan amount summary**")
        st.write(report.get("loan_amount_distribution") or "Not found")

    st.subheader("Quality Issues")
    issues = quality_issues(df)
    issues_df = pd.DataFrame(issues)
    st.dataframe(issues_df, use_container_width=True)

    # mapping
    st.subheader("Column Mapping (to project schema)")
    st.caption("Review suggested mappings. You can edit the suggested canonical column or uncheck include. High-confidence mappings are pre-filled.")
    if st.session_state.get("mapping_df") is None or st.session_state.get("mapping_source_name") != st.session_state.get("raw_filename"):
        st.session_state["mapping_df"] = suggest_mapping(df)
        st.session_state["mapping_source_name"] = st.session_state.get("raw_filename")

    mapping_df = st.data_editor(
        st.session_state["mapping_df"],
        use_container_width=True,
        num_rows="fixed",
        column_config={
            "include": st.column_config.CheckboxColumn("Include"),
            "confidence": st.column_config.TextColumn("Confidence"),
        },
        key="mapping_editor",
    )
    st.session_state["mapping_df"] = mapping_df

    col1, col2 = st.columns([1,1])
    with col1:
        apply = st.button("Apply Mapping / Refresh Analysis", type="primary")
    with col2:
        st.write("")

    if apply:
        mapped, rename = apply_mapping(df, mapping_df)
        mapped = coerce_basic_types(mapped)
        mapped = normalize_default_flag(mapped)
        st.session_state["mapped_df"] = mapped
        st.session_state["rename_map"] = rename
        save_df(mapped, f"{PROCESSED_DIR}/mapped_dataset.csv")
        st.success(f"Mapping applied. Renamed {len(rename)} columns.")

    mapped = st.session_state.get("mapped_df")
    if mapped is not None:
        st.subheader("Mapped Dataset Check")
        miss = missing_required_columns(mapped)
        c1, c2, c3 = st.columns(3)
        c1.write("**Missing required**")
        c1.write(miss["missing_required"] or "None")
        c2.write("**Missing optional**")
        c2.write(miss["missing_optional"][:15] or "None")
        if len(miss["missing_optional"]) > 15:
            c2.caption(f"+{len(miss['missing_optional'])-15} more")
        c3.write("**Target**")
        c3.write(miss["missing_target"] or "default_flag present")

        # validation
        vdf = validate_dataframe(mapped)
        st.write("**Row-level validation issues (sample)**")
        if vdf.empty:
            st.success("No row-level validation issues found by basic checks.")
        else:
            st.dataframe(vdf.head(200), use_container_width=True)
            st.caption(f"Showing first 200 of {len(vdf)} issues.")
        save_df(vdf, f"{PROCESSED_DIR}/validation_issues.csv")

        st.write("**Mapped preview**")
        st.dataframe(mapped.head(30), use_container_width=True)
        st.session_state["quality_issues_df"] = issues_df
        st.session_state["missing_features"] = miss
