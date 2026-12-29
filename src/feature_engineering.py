"""Feature engineering for loan risk modeling."""
from __future__ import annotations
import pandas as pd
import numpy as np
from .schema import NOT_APPLICABLE


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    # numeric coercions
    for c in ["monthly_income_inr","parent_monthly_income_inr","coapplicant_monthly_income_inr","monthly_expenses_inr",
              "existing_monthly_emi_inr","requested_loan_amount_inr","loan_tenure_months","annual_course_fee_inr","hostel_fee_inr"]:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce")

    income = out.get("monthly_income_inr", pd.Series(0, index=out.index)).fillna(0)
    parent = out.get("parent_monthly_income_inr", pd.Series(0, index=out.index)).fillna(0)
    coapp = out.get("coapplicant_monthly_income_inr", pd.Series(0, index=out.index)).fillna(0)
    expenses = out.get("monthly_expenses_inr", pd.Series(0, index=out.index)).fillna(0)
    emi = out.get("existing_monthly_emi_inr", pd.Series(0, index=out.index)).fillna(0)
    loan_amt = out.get("requested_loan_amount_inr", pd.Series(0, index=out.index)).fillna(0)
    tenure = out.get("loan_tenure_months", pd.Series(1, index=out.index)).replace(0, np.nan)

    is_edu = out.get("loan_type", pd.Series("", index=out.index)).astype(str).str.lower().str.contains("education")

    out["total_available_monthly_income"] = np.where(is_edu, income + coapp + parent, income + coapp)
    total_income = pd.to_numeric(out["total_available_monthly_income"], errors="coerce").replace(0, np.nan)

    # DTI
    out["debt_to_income_ratio"] = (emi / total_income).replace([np.inf, -np.inf], np.nan)
    # if missing income but emi exists, set high ratio
    out.loc[total_income.isna() & (emi > 0), "debt_to_income_ratio"] = 1.5
    out["debt_to_income_ratio"] = out["debt_to_income_ratio"].fillna(0).clip(0, 10)

    # Existing EMI burden (EMI + expenses relative to income)
    out["existing_emi_burden_ratio"] = ((emi + expenses) / total_income).replace([np.inf, -np.inf], np.nan).fillna(0).clip(0, 20)

    # Loan amount to annual income
    annual_income = total_income * 12
    out["loan_amount_to_annual_income_ratio"] = (loan_amt / annual_income).replace([np.inf, -np.inf], np.nan).fillna(0).clip(0, 200)

    # Education support ratio (parent+coapp) / (loan+fees) proxy
    support = (parent + coapp)
    edu_cost = (out.get("annual_course_fee_inr", pd.Series(0, index=out.index)).fillna(0) + out.get("hostel_fee_inr", pd.Series(0, index=out.index)).fillna(0))
    denom = (loan_amt.replace(0, np.nan))
    out["education_loan_financial_support_ratio"] = (support * 12 / denom).replace([np.inf, -np.inf], np.nan)
    # only meaningful for education loans
    out.loc[~is_edu, "education_loan_financial_support_ratio"] = 0.0
    out["education_loan_financial_support_ratio"] = out["education_loan_financial_support_ratio"].fillna(0).clip(0, 100)

    # affordability
    out["estimated_monthly_loan_burden"] = (loan_amt / tenure).replace([np.inf, -np.inf], np.nan).fillna(0)
    out["total_obligation_ratio"] = ((emi + out["estimated_monthly_loan_burden"]) / total_income).replace([np.inf,-np.inf], np.nan).fillna(0).clip(0,20)

    # flag negative/zero income with loan request
    out["has_income_support"] = ((total_income.fillna(0)) > 0).astype(int)

    return out


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """Return model input feature columns, excluding leakage/IDs/text IDs."""
    exclude = {
        "default_flag", "repayment_status", "risk_category", "application_id", "data_source",
        "synthetic_generation_method", "_default_flag_source", "_default_flag_note",
        "_synthetic_default_probability", "target_is_synthetic", "default_flag_note",
        "_is_duplicate", "meets_requirements", "risk_category_source",
    }
    # exclude raw text/high-cardinality IDs/addresses
    exclude.update({"residential_address", "application_date", "institution", "course"})
    # keep numeric and low-cardinality categoricals
    cols = []
    for c in df.columns:
        if c in exclude:
            continue
        if c.startswith("_"):
            continue
        # skip obvious leakage names
        if c.lower() in {"defaulted","loan_status","status"}:
            continue
        cols.append(c)
    return cols
