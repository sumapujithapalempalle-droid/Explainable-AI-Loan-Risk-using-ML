"""Map uploaded dataset columns to the project's canonical schema."""
from __future__ import annotations
import re
import pandas as pd
from typing import Dict, Tuple, List
from .schema import CANONICAL_COLUMNS, REQUIRED_INPUT_COLUMNS, OPTIONAL_COLUMNS, TARGET_COLUMN


def _norm(name: str) -> str:
    s = str(name).strip().lower()
    s = s.replace("₹", "inr").replace("(", "").replace(")", "")
    s = re.sub(r"[^a-z0-9]+", "_", s).strip("_")
    return s


NORM_MAP = {
    "account_no": "application_id", "application_id": "application_id", "loan_id": "application_id",
    "applicant_id": "application_id", "customer_id": "application_id", "id": "application_id",
    "loan_type": "loan_type", "type_of_loan": "loan_type",
    "loan_amount_inr": "requested_loan_amount_inr", "loan_amount": "requested_loan_amount_inr",
    "loan_amount_requested": "requested_loan_amount_inr", "requested_loan_amount_inr": "requested_loan_amount_inr",
    "requested_loan_amount": "requested_loan_amount_inr",
    "credit_score": "credit_score", "cibil_score": "credit_score",
    "existing_loans": "previous_loan_count", "previous_loan_count": "previous_loan_count",
    "monthly_salary_inr": "monthly_income_inr", "monthly_income": "monthly_income_inr",
    "monthly_income_inr": "monthly_income_inr", "income": "monthly_income_inr", "salary": "monthly_income_inr",
    "applicantincome": "monthly_income_inr",
    "employment": "employment_type", "employment_status": "employment_type", "employment_type": "employment_type",
    "job_type": "employment_type_detail",
    "meets_requirements": "meets_requirements",
    "risk_level": "risk_category_source",
    "existing_emi_inr": "existing_monthly_emi_inr", "existing_emi": "existing_monthly_emi_inr",
    "existing_emis_monthly": "existing_monthly_emi_inr", "existing_monthly_emi_inr": "existing_monthly_emi_inr",
    "late_payments": "previous_default_count", "previous_default_count": "previous_default_count",
    "tenure_months": "loan_tenure_months", "loan_tenure_months": "loan_tenure_months",
    "loan_term": "loan_tenure_months", "term": "loan_tenure_months",
    "interest_rate": "interest_rate", "interest_rate_offered": "interest_rate",
    "new_emi_inr": "new_emi_inr",
    "debt_to_income": "debt_to_income_ratio", "debt_to_income_ratio": "debt_to_income_ratio", "dti": "debt_to_income_ratio",
    "years_in_job": "employment_years", "employment_years": "employment_years", "experience": "employment_years",
    "collateral_value_inr": "collateral_value_inr",
    "loan_to_value": "loan_to_value_ratio",
    "age": "age", "applicant_age": "age",
    "dependents": "dependents_count", "number_of_dependents": "dependents_count",
    "co_applicant_income_inr": "coapplicant_monthly_income_inr", "coapplicant_income_inr": "coapplicant_monthly_income_inr",
    "coapplicant_monthly_income_inr": "coapplicant_monthly_income_inr",
    "defaulted": "default_flag", "default_flag": "default_flag", "default": "default_flag", "loan_default": "default_flag",
    "loan_status": "repayment_status", "repayment_status": "repayment_status", "status": "repayment_status",
    "purpose_of_loan": "loan_purpose", "loan_purpose": "loan_purpose", "purpose": "loan_purpose",
    "gender": "gender",
    "property_ownership_status": "property_ownership_status",
    "residential_address": "residential_address",
    "application_date": "application_date",
    "fraud_flag": "fraud_flag", "fraud_type": "fraud_type",
    "state": "state", "education_level": "education_level", "education": "education_level",
    "monthly_expenses_inr": "monthly_expenses_inr", "monthly_expenses": "monthly_expenses_inr",
    "parent_monthly_income_inr": "parent_monthly_income_inr", "parent_income": "parent_monthly_income_inr",
    "coapplicant_available": "coapplicant_available",
    "course": "course", "institution": "institution",
    "annual_course_fee_inr": "annual_course_fee_inr", "hostel_fee_inr": "hostel_fee_inr",
    "course_duration_years": "course_duration_years", "collateral_available": "collateral_available",
}


def suggest_mapping(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in df.columns:
        n = _norm(col)
        suggested = NORM_MAP.get(n)
        confidence = "high" if suggested else "none"
        note = ""
        if n in ("dependents", "number_of_dependents"):
            suggested = "dependents_count"
            confidence = "high"
            note = "Kept as dependents_count (not previous loan count)."
        if suggested is None:
            if "cibil" in n or ("credit" in n and "score" in n):
                suggested, confidence = "credit_score", "high"
            elif "income" in n and "co" in n:
                suggested, confidence = "coapplicant_monthly_income_inr", "medium"
            elif "income" in n or "salary" in n:
                suggested, confidence = "monthly_income_inr", "medium"
            elif "loan" in n and "amount" in n:
                suggested, confidence = "requested_loan_amount_inr", "medium"
            elif "emi" in n and ("exist" in n or "current" in n):
                suggested, confidence = "existing_monthly_emi_inr", "medium"
            elif "tenure" in n or "term" in n:
                suggested, confidence = "loan_tenure_months", "medium"
            elif n == "age" or "applicant_age" in n:
                suggested, confidence = "age", "high"
            elif "purpose" in n:
                suggested, confidence = "loan_purpose", "medium"
            elif "loan_type" in n or n == "type_of_loan":
                suggested, confidence = "loan_type", "high"
            elif "default" in n:
                suggested, confidence = "default_flag", "high"
            elif "status" in n:
                suggested, confidence = "repayment_status", "medium"
                note = "Review carefully: approval/rejection status is not the same as default/repayment."
        rows.append({
            "original_column": col,
            "normalized": n,
            "suggested_canonical": suggested or "(keep as-is)",
            "confidence": confidence,
            "include": True,
            "note": note,
        })
    return pd.DataFrame(rows)


def apply_mapping(df: pd.DataFrame, mapping_df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """Apply approved mapping. Returns (new_df, rename_dict)."""
    rename = {}
    for _, row in mapping_df.iterrows():
        if not row.get("include", True):
            continue
        orig = row["original_column"]
        tgt = row.get("suggested_canonical", "(keep as-is)")
        if not tgt or tgt == "(keep as-is)" or tgt == orig:
            continue
        if tgt in rename.values():
            continue
        rename[orig] = tgt
    out = df.rename(columns=rename).copy()
    # coalesce duplicate columns
    if out.columns.duplicated().any():
        deduped = {}
        for name in out.columns:
            if name in deduped:
                continue
            same = [i for i, col in enumerate(out.columns) if col == name]
            if len(same) == 1:
                deduped[name] = out.iloc[:, same[0]]
            else:
                block = out.iloc[:, same]
                deduped[name] = block.bfill(axis=1).iloc[:, 0]
        out = pd.DataFrame(deduped)
    return out, rename


def missing_required_columns(df: pd.DataFrame) -> Dict[str, List[str]]:
    cols = set(df.columns)
    required = [c for c in REQUIRED_INPUT_COLUMNS if c != "repayment_history"]
    missing_required = [c for c in required if c not in cols]
    missing_optional = [c for c in OPTIONAL_COLUMNS if c not in cols]
    if "repayment_status" in cols and TARGET_COLUMN not in cols:
        missing_target = [f"{TARGET_COLUMN} (repayment_status present but needs review/mapping)"]
    elif TARGET_COLUMN in cols:
        missing_target = []
    else:
        missing_target = [TARGET_COLUMN]
    return {
        "missing_required": missing_required,
        "missing_optional": missing_optional,
        "missing_target": missing_target,
    }
