"""Model training page."""
from __future__ import annotations
import streamlit as st
import pandas as pd
from src.train_ml_models import train_models
from src.train_dl_model import train_ann
from utils.helpers import MODELS_DIR


def render():
    st.title("🤖 Model Training")
    df = st.session_state.get("combined_df")
    if df is None:
        df = st.session_state.get("mapped_df")
    if df is None:
        st.info("Upload/inspect/integrate a dataset first.")
        return

    if "default_flag" not in df.columns or pd.to_numeric(df["default_flag"], errors="coerce").notna().sum() == 0:
        st.error("No usable `default_flag` target found. Go to Dataset Inspection (map target) or Synthetic Data Generation (create a clearly labeled synthetic research target).")
        st.stop()

    c1,c2,c3 = st.columns(3)
    with c1:
        test_size = st.slider("Test size", 0.1, 0.4, 0.2, 0.05)
        random_state = int(st.number_input("Random state", value=42, step=1))
    with c2:
        use_smote = st.selectbox("Use SMOTE (if installed)", ["No","Yes"], index=0) == "Yes"
        train_dl = st.selectbox("Train ANN/MLP deep learning model", ["Yes","No"], index=0) == "Yes"
    with c3:
        st.write("**Models**")
        st.caption("Logistic Regression, Random Forest, XGBoost, CatBoost (if installed), ANN/MLP (and Keras if installed).")

    if st.button("Train Models", type="primary"):
        with st.spinner("Training models... this may take a moment"):
            try:
                ml = train_models(df, target_col="default_flag", test_size=float(test_size), random_state=random_state, use_smote=use_smote, models_dir=MODELS_DIR)
                st.session_state["train_results"] = ml
                st.session_state["fitted_models"] = ml.get("fitted_models", {})
                st.session_state["preprocessor"] = ml["prepared"].preprocessor
                st.session_state["model_meta"] = {
                    "feature_columns": ml["prepared"].feature_columns,
                    "numeric_features": ml["prepared"].numeric_features,
                    "categorical_features": ml["prepared"].categorical_features,
                    "feature_names": ml["feature_names"],
                    "target_col": "default_flag",
                }
                st.success("ML models trained.")
            except Exception as e:
                st.error(f"ML training failed: {e}")
                return

            if train_dl:
                try:
                    dl = train_ann(df, target_col="default_flag", test_size=float(test_size), random_state=random_state, use_smote=use_smote, models_dir=MODELS_DIR)
                    st.session_state["dl_results"] = dl
                    # merge fitted model reference
                    st.session_state["fitted_models"]["ANN (MLPClassifier)"] = dl.get("fitted_models",{}).get("ANN (MLPClassifier)")
                    st.success("ANN/MLP training completed.")
                except Exception as e:
                    st.warning(f"DL training issue: {e}")

    ml = st.session_state.get("train_results")
    dl = st.session_state.get("dl_results")
    if ml:
        st.subheader("ML Model Comparison")
        comp = ml["comparison"].copy()
        st.dataframe(comp, use_container_width=True)
        # pick best by f1 then recall
        ok = comp[comp.get("status","ok") == "ok"].copy() if "status" in comp.columns else comp.copy()
        if not ok.empty:
            ok["roc_auc_filled"] = pd.to_numeric(ok.get("roc_auc"), errors="coerce").fillna(-1)
            best = ok.sort_values(["f1","recall","roc_auc_filled"], ascending=False).iloc[0]["model"]
            st.session_state["selected_model_name"] = best
            st.info(f"Suggested best model (by F1 then recall): **{best}**. Review recall/false negatives before selecting.")
    if dl:
        st.subheader("Deep Learning Results")
        st.dataframe(dl["comparison"], use_container_width=True)

    if st.session_state.get("fitted_models"):
        st.success(f"Saved trained artifacts to `{MODELS_DIR}/` (preprocessor, metadata, model files).")
