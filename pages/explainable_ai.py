"""Explainable AI page."""
from __future__ import annotations
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from utils.model_store import list_available_models, load_artifacts, load_model
from src.shap_explainer import global_feature_importance, explain_prediction
from src.feature_engineering import add_engineered_features


def render():
    st.title("🧠 Explainable AI")
    st.write("Understand model behavior using SHAP (when supported) or a clearly labeled fallback explanation.")

    preprocessor, meta = load_artifacts()
    if preprocessor is None or meta is None:
        st.info("Train models first to see explanations.")
        return

    available = list_available_models()
    if not available:
        st.info("No trained models found.")
        return

    model_name = st.selectbox("Select model", available, index=available.index(st.session_state.get("selected_model_name")) if st.session_state.get("selected_model_name") in available else 0)
    model = load_model(model_name)
    if model is None:
        st.error("Could not load model.")
        return

    st.subheader("Global Feature Importance")
    # use sample from combined data
    df = st.session_state.get("combined_df")
    if df is None:
        st.warning("No combined dataset in session. Global importance may be limited to model-native importance.")
        X_sample = None
        y_sample = None
    else:
        from src.preprocessing import prepare_data
        try:
            prep = prepare_data(df, target_col="default_flag", test_size=0.2, random_state=42)
            Xs = prep.preprocessor.fit_transform(prep.X_train)
            ys = prep.y_train.values
            # but our saved preprocessor is the one to use; easier use saved preprocessor transform on sample
            eng = add_engineered_features(df).copy()
            eng = eng[pd.to_numeric(eng.get("default_flag"), errors="coerce").notna()]
            for c in meta["feature_columns"]:
                if c not in eng.columns:
                    eng[c] = np.nan
            Xdf = eng[meta["feature_columns"]].head(500)
            X_sample = preprocessor.transform(Xdf)
            y_sample = pd.to_numeric(eng["default_flag"], errors="coerce").head(500).values
        except Exception:
            X_sample = None
            y_sample = None

    fi = global_feature_importance(model, meta.get("feature_names", meta["feature_columns"]), X_sample=X_sample, y_sample=y_sample)
    topn = st.slider("Top N features", 5, 40, 15)
    show = fi.head(topn).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, max(4, topn*0.3)))
    ax.barh(show["feature"], show["importance"])
    ax.set_title(f"Global Feature Importance - {model_name}")
    ax.set_xlabel("Importance")
    fig.tight_layout()
    st.pyplot(fig)
    with st.expander("See importance table"):
        st.dataframe(fi.head(50), use_container_width=True)

    st.markdown("---")
    st.subheader("Explain Last / Sample Prediction")
    last_input = st.session_state.get("last_input_df")
    last_exp = st.session_state.get("last_explanation")

    if last_input is not None and last_exp is not None and st.checkbox("Show last applicant explanation", value=True):
        st.write(f"**Method:** {last_exp.get('method')}")
        st.caption(last_exp.get("note",""))
        contribs = last_exp.get("feature_contributions", [])
        if contribs:
            cdf = pd.DataFrame(contribs)
            st.dataframe(cdf[["feature","feature_value","shap_value","direction"]], use_container_width=True)
            # plot
            top = cdf.head(15).iloc[::-1]
            fig2, ax2 = plt.subplots(figsize=(8,5))
            colors = ["#c62828" if v>0 else "#1a7f37" for v in top["shap_value"]]
            ax2.barh(top["feature"], top["shap_value"], color=colors)
            ax2.set_title("Local Explanation (positive = increases default risk)")
            ax2.axvline(0, color='black', linewidth=0.8)
            fig2.tight_layout()
            st.pyplot(fig2)
    else:
        st.info("Run an applicant prediction in the **Applicant Risk Prediction** page to see a local SHAP explanation here.")

    st.markdown("---")
    st.caption("Interpretation note: feature importance/contributions explain model behavior, not real-world causation.")
