"""Applicant risk prediction page."""
from __future__ import annotations
import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from src.feature_engineering import add_engineered_features
from src.shap_explainer import explain_prediction
from utils.model_store import list_available_models, load_artifacts, load_model
from utils.helpers import risk_category, REPORTS_DIR
from src.report_generator import generate_pdf_report


def _input_form():
    st.subheader("Applicant Input")
    with st.form("prediction_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            application_id = st.text_input("Application ID", value="APP-NEW-001")
            loan_type = st.selectbox("Loan Type", ["Education Loan", "Personal Loan", "Business Loan"])
            age = st.number_input("Age", min_value=18, max_value=75, value=24)
            state = st.text_input("State", value="Maharashtra")
            education_level = st.selectbox("Education Level", ["High School","Diploma","Graduate","Post Graduate","Doctorate","Other"])
            employment_type = st.selectbox("Employment Type", ["Student","Salaried","Self-employed","Contract","Unemployed","Retired"])
            employment_years = st.number_input("Employment Years", min_value=0.0, max_value=60.0, value=0.0, step=0.5)
        with c2:
            monthly_income = st.number_input("Monthly Income (INR)", min_value=0.0, value=15000.0, step=1000.0)
            monthly_expenses = st.number_input("Monthly Expenses (INR)", min_value=0.0, value=10000.0, step=1000.0)
            existing_emi = st.number_input("Existing Monthly EMI (INR)", min_value=0.0, value=0.0, step=500.0)
            credit_score = st.number_input("Credit Score", min_value=300, max_value=900, value=700)
            previous_loan_count = st.number_input("Previous Loan Count", min_value=0, max_value=50, value=0)
            previous_default_count = st.number_input("Previous Default Count", min_value=0, max_value=50, value=0)
            repayment_history = st.selectbox("Repayment History", ["No History","Good","Average","Poor"])
        with c3:
            coapp_available = st.selectbox("Co-applicant Available", ["No","Yes"])
            coapp_income = st.number_input("Co-applicant Monthly Income (INR)", min_value=0.0, value=0.0, step=1000.0)
            requested_amount = st.number_input("Requested Loan Amount (INR)", min_value=1000.0, value=500000.0, step=10000.0)
            loan_tenure = st.number_input("Loan Tenure (Months)", min_value=1, max_value=480, value=60)
            collateral_available = st.selectbox("Collateral Available", ["No","Yes"])

        st.markdown("**Education-loan specific**")
        e1,e2,e3,e4 = st.columns(4)
        with e1:
            parent_income = st.number_input("Parent Monthly Income (INR)", min_value=0.0, value=40000.0, step=1000.0)
            course = st.text_input("Course", value="B.Tech")
        with e2:
            institution = st.text_input("Institution", value="State University")
            annual_course_fee = st.number_input("Annual Course Fee (INR)", min_value=0.0, value=150000.0, step=5000.0)
        with e3:
            hostel_fee = st.number_input("Hostel Fee (INR)", min_value=0.0, value=50000.0, step=5000.0)
            course_duration = st.number_input("Course Duration (Years)", min_value=0, max_value=10, value=4)
        with e4:
            edu_purpose = st.selectbox("Education Loan Purpose", ["Tuition","Hostel","Books and Equipment","Study Abroad","Other Education Expenses","Not_Applicable"])

        st.markdown("**Personal/Business specific**")
        personal_purpose = st.selectbox("Personal/Business Loan Purpose", ["Medical","Marriage","Travel","Emergency","Home Expenses","Debt Consolidation","Business Expansion","Working Capital","Other Personal Financial Needs","Not_Applicable"])

        submitted = st.form_submit_button("Predict Risk", type="primary")

    if not submitted:
        return None

    # normalize based on loan type
    if loan_type == "Education Loan":
        purpose = edu_purpose
    else:
        purpose = personal_purpose
        # education fields not applicable
        parent_income = 0.0 if loan_type != "Education Loan" else parent_income
        course = "Not_Applicable"
        institution = "Not_Applicable"
        annual_course_fee = 0.0
        hostel_fee = 0.0
        course_duration = 0

    row = {
        "application_id": application_id,
        "loan_type": loan_type,
        "loan_purpose": purpose,
        "age": age,
        "state": state,
        "education_level": education_level,
        "employment_type": employment_type,
        "employment_years": employment_years,
        "monthly_income_inr": monthly_income,
        "parent_monthly_income_inr": parent_income,
        "coapplicant_available": coapp_available,
        "coapplicant_monthly_income_inr": coapp_income,
        "monthly_expenses_inr": monthly_expenses,
        "existing_monthly_emi_inr": existing_emi,
        "credit_score": credit_score,
        "previous_loan_count": previous_loan_count,
        "previous_default_count": previous_default_count,
        "repayment_history": repayment_history,
        "requested_loan_amount_inr": requested_amount,
        "loan_tenure_months": loan_tenure,
        "course": course,
        "institution": institution,
        "annual_course_fee_inr": annual_course_fee,
        "hostel_fee_inr": hostel_fee,
        "course_duration_years": course_duration,
        "collateral_available": collateral_available,
        "data_source": "User_Input",
    }
    return pd.DataFrame([row])


def render():
    st.title("🧾 Applicant Risk Prediction")
    st.caption("Research/decision-support prediction. Not an actual bank loan approval decision.")

    preprocessor, meta = load_artifacts()
    if preprocessor is None or meta is None:
        st.error("No trained preprocessor/model metadata found. Train models first in **Model Training**.")
        return

    available = list_available_models()
    if not available:
        st.error("No saved models found. Train models first.")
        return

    default_model = st.session_state.get("selected_model_name")
    idx = available.index(default_model) if default_model in available else 0
    model_name = st.selectbox("Model to use", available, index=idx)
    st.session_state["selected_model_name"] = model_name

    c1,c2 = st.columns(2)
    with c1:
        low_max = st.slider("Low risk max default probability", 0.05, 0.50, float(st.session_state.get("low_risk_max",0.30)), 0.01)
    with c2:
        med_max = st.slider("Medium risk max default probability", low_max+0.05, 0.95, float(st.session_state.get("med_risk_max",0.60)), 0.01)
    st.session_state["low_risk_max"] = low_max
    st.session_state["med_risk_max"] = med_max

    input_df = _input_form()
    if input_df is None:
        # show last prediction
        pred = st.session_state.get("last_prediction")
        if pred:
            st.subheader("Last Prediction")
            st.json(pred)
        return

    model = load_model(model_name)
    if model is None:
        st.error(f"Could not load model: {model_name}")
        return

    # prepare input
    eng = add_engineered_features(input_df)
    # ensure columns
    for c in meta["feature_columns"]:
        if c not in eng.columns:
            eng[c] = np.nan
    X = eng[meta["feature_columns"]].copy()

    try:
        X_t = preprocessor.transform(X)
    except Exception as e:
        st.error(f"Preprocessing failed for input: {e}")
        return

    if hasattr(model, "predict_proba"):
        prob_default = float(model.predict_proba(X_t)[0][1])
    else:
        pred_raw = float(model.predict(X_t)[0])
        prob_default = pred_raw if 0 <= pred_raw <= 1 else 1/(1+np.exp(-pred_raw))
    prob_repay = 1.0 - prob_default
    pred_label = int(prob_default >= 0.5)
    risk = risk_category(prob_default, low_max=low_max, med_max=med_max)

    # financial burden
    total_income = float(eng.get("total_available_monthly_income", pd.Series([0])).iloc[0])
    dti = float(eng.get("debt_to_income_ratio", pd.Series([0])).iloc[0])
    emi_burden = float(eng.get("existing_emi_burden_ratio", pd.Series([0])).iloc[0])
    lti = float(eng.get("loan_amount_to_annual_income_ratio", pd.Series([0])).iloc[0])

    explanation = explain_prediction(model, preprocessor, X, meta.get("feature_names", meta["feature_columns"]), model_name=model_name)

    result = {
        "application_id": input_df.iloc[0]["application_id"],
        "loan_type": input_df.iloc[0]["loan_type"],
        "model_used": model_name,
        "predicted_default_probability_pct": round(prob_default*100, 2),
        "predicted_repayment_probability_pct": round(prob_repay*100, 2),
        "predicted_label": "Default (1)" if pred_label==1 else "Non-Default (0)",
        "risk_category": risk,
        "debt_to_income_ratio": round(dti, 4),
        "existing_emi_burden_ratio": round(emi_burden, 4),
        "loan_amount_to_annual_income_ratio": round(lti, 4),
        "total_available_monthly_income": round(total_income, 2),
        "top_risk_factors": [f"{x['feature']} ({x['direction']}, {x['shap_value']:.4f})" for x in explanation.get("feature_contributions", []) if x.get("shap_value",0) > 0][:6],
        "top_positive_factors": [f"{x['feature']} ({x['direction']}, {x['shap_value']:.4f})" for x in explanation.get("feature_contributions", []) if x.get("shap_value",0) < 0][:6],
        "explanation_method": explanation.get("method"),
        "disclaimer": "Research/decision-support estimate only; not an actual bank loan approval decision.",
    }
    st.session_state["last_prediction"] = result
    st.session_state["last_explanation"] = explanation
    st.session_state["last_input_df"] = input_df

    # display
    st.subheader("Prediction Result")
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Default Probability", f"{prob_default*100:.2f}%")
    c2.metric("Repayment Probability", f"{prob_repay*100:.2f}%")
    c3.metric("Predicted", result["predicted_label"])
    c4.metric("Risk Category", risk)

    st.markdown("---")
    a,b = st.columns(2)
    with a:
        st.write("**Financial Burden Analysis**")
        st.write({
            "Total Available Monthly Income (INR)": round(total_income,2),
            "Debt-to-Income Ratio": round(dti,4),
            "Existing EMI Burden Ratio": round(emi_burden,4),
            "Loan Amount to Annual Income Ratio": round(lti,4),
        })
    with b:
        st.write("**Model / Explanation**")
        st.write({"Model": model_name, "Explanation method": explanation.get("method"), "Note": explanation.get("note")})

    colr, colp = st.columns(2)
    with colr:
        st.write("**Important Risk Factors (increase default risk)**")
        risks = [x for x in explanation.get("feature_contributions", []) if x.get("shap_value",0) > 0][:8]
        if risks:
            st.table(pd.DataFrame(risks)[["feature","feature_value","shap_value"]])
        else:
            st.info("No positive-risk contributors identified by the explanation method.")
    with colp:
        st.write("**Important Positive Factors (decrease default risk)**")
        pros = [x for x in explanation.get("feature_contributions", []) if x.get("shap_value",0) < 0][:8]
        if pros:
            st.table(pd.DataFrame(pros)[["feature","feature_value","shap_value"]])
        else:
            st.info("No negative-risk contributors identified by the explanation method.")

    # PDF report
    report_path = os.path.join(REPORTS_DIR, f"applicant_prediction_report_{input_df.iloc[0]['application_id']}.pdf")
    out = generate_pdf_report(
        summary={"application_id": result["application_id"], "loan_type": result["loan_type"], "model": model_name, "dti": round(dti,4)},
        model_comparison=None,
        prediction=result,
        out_path=report_path,
    )
    with open(out, "rb") as f:
        st.download_button("Download Prediction Report", data=f.read(), file_name=os.path.basename(out), mime="application/pdf" if out.endswith('.pdf') else "text/plain")
