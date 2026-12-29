"""Validation utilities for original and synthetic records."""
from __future__ import annotations
import pandas as pd
import numpy as np
from .schema import RANGES, NOT_APPLICABLE


def validate_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Return a row-level issues dataframe (empty if clean)."""
    issues = []

    def add(idx, col, issue, severity="warning"):
        issues.append({"row_index": int(idx) if isinstance(idx, (int, np.integer)) else -1, "column": col, "severity": severity, "issue": issue})

    if "age" in df.columns:
        s = pd.to_numeric(df["age"], errors="coerce")
        for idx in df.index[(s < RANGES["age"][0]) | (s > RANGES["age"][1])]:
            add(idx, "age", f"Age {df.at[idx, 'age']} outside {RANGES['age']}")

    if "age" in df.columns and "loan_type" in df.columns:
        s = pd.to_numeric(df["age"], errors="coerce")
        edu = df["loan_type"].astype(str).str.lower().str.contains("education")
        bad = df[edu & ((s < 18) | (s > 60))]
        for idx in bad.index:
            add(idx, "age", f"Education-loan age {df.at[idx,'age']} unusual (guideline 18-35; outside 18-60 flagged)")
        soft = df[edu & (s > 35) & (s <= 60)]
        for idx in soft.index:
            add(idx, "age", f"Education-loan age {df.at[idx,'age']} outside typical 18-35 guideline (kept)", "info")

    if "credit_score" in df.columns:
        s = pd.to_numeric(df["credit_score"], errors="coerce")
        for idx in df.index[(s.notna()) & ((s < RANGES["credit_score"][0]) | (s > RANGES["credit_score"][1]))]:
            add(idx, "credit_score", f"Credit score {df.at[idx,'credit_score']} outside 300-900")

    money_cols = [c for c in df.columns if any(k in c for k in ["income", "emi", "amount", "fee", "expenses", "collateral_value"])]
    for col in money_cols:
        s = pd.to_numeric(df[col], errors="coerce")
        for idx in df.index[s < 0]:
            add(idx, col, f"Negative value {df.at[idx,col]}")

    if "loan_tenure_months" in df.columns:
        s = pd.to_numeric(df["loan_tenure_months"], errors="coerce")
        for idx in df.index[(s.notna()) & ((s < 1) | (s > 600))]:
            add(idx, "loan_tenure_months", f"Invalid tenure {df.at[idx,'loan_tenure_months']}")

    if "default_flag" in df.columns:
        s = pd.to_numeric(df["default_flag"], errors="coerce")
        for idx in df.index[s.notna() & ~s.isin([0, 1])]:
            add(idx, "default_flag", f"default_flag must be 0 or 1, got {df.at[idx,'default_flag']}", "error")

    if "loan_type" in df.columns:
        known = {"education loan", "personal loan", "business loan", "home loan", "car loan", "gold loan", "auto loan", "vehicle loan"}
        for idx in df.index:
            v = str(df.at[idx, "loan_type"]).strip().lower()
            if v and v not in known and v != "nan":
                add(idx, "loan_type", f"Uncommon loan_type '{df.at[idx,'loan_type']}' (review)", "info")

    if "default_flag" not in df.columns and "repayment_status" not in df.columns:
        issues.append({"row_index": -1, "column": "default_flag", "severity": "error", "issue": "No target column present (default_flag/repayment_status)."})

    return pd.DataFrame(issues)


def coerce_basic_types(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    numeric_cols = [
        "age", "employment_years", "monthly_income_inr", "parent_monthly_income_inr", "coapplicant_monthly_income_inr",
        "monthly_expenses_inr", "existing_monthly_emi_inr", "credit_score", "previous_loan_count", "previous_default_count",
        "requested_loan_amount_inr", "loan_tenure_months", "annual_course_fee_inr", "hostel_fee_inr", "course_duration_years",
        "debt_to_income_ratio", "default_flag", "collateral_value_inr", "loan_to_value_ratio", "interest_rate", "new_emi_inr",
        "dependents_count",
    ]
    for c in numeric_cols:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce")
    for c in ["coapplicant_available", "collateral_available"]:
        if c in out.columns:
            out[c] = out[c].map(normalize_yes_no)
    if "loan_type" in out.columns:
        out["loan_type"] = out["loan_type"].map(normalize_loan_type)
    return out


def normalize_yes_no(v):
    if pd.isna(v):
        return np.nan
    s = str(v).strip().lower()
    if s in {"yes", "y", "1", "true", "t"}:
        return "Yes"
    if s in {"no", "n", "0", "false", "f"}:
        return "No"
    if s in {"not_applicable", "not applicable", "na", "n/a", ""}:
        return NOT_APPLICABLE
    return str(v).strip()


def normalize_loan_type(v):
    if pd.isna(v):
        return np.nan
    s = str(v).strip().lower()
    if "educat" in s or "student" in s:
        return "Education Loan"
    if "personal" in s or "consumer" in s:
        return "Personal Loan"
    if "business" in s or "msme" in s or "sme" in s:
        return "Business Loan"
    if "home" in s or "housing" in s or "mortgage" in s:
        return "Home Loan"
    if "car" in s or "auto" in s or "vehicle" in s:
        return "Vehicle Loan"
    if "gold" in s:
        return "Gold Loan"
    return str(v).strip().title()


def normalize_default_flag(df: pd.DataFrame) -> pd.DataFrame:
    """Create/normalize default_flag from known columns. Does NOT invent labels."""
    out = df.copy()
    if "default_flag" in out.columns:
        def map_default(x):
            if pd.isna(x):
                return np.nan
            s = str(x).strip().lower()
            if s in {"1", "yes", "y", "true", "default", "defaulted", "bad", "1.0"}:
                return 1
            if s in {"0", "no", "n", "false", "repaid", "non-default", "non default", "good", "fully paid", "0.0"}:
                return 0
            try:
                n = float(s)
                if n in (0.0, 1.0):
                    return int(n)
            except Exception:
                pass
            return np.nan
        out["default_flag"] = out["default_flag"].map(map_default)
        return out

    for cand in ["defaulted", "Defaulted", "default", "loan_default"]:
        if cand in out.columns:
            def map_d(x):
                if pd.isna(x):
                    return np.nan
                s = str(x).strip().lower()
                if s in {"yes", "y", "1", "true", "defaulted"}:
                    return 1
                if s in {"no", "n", "0", "false"}:
                    return 0
                return np.nan
            out["default_flag"] = out[cand].map(map_d)
            out["_default_flag_source"] = cand
            return out

    for cand in ["repayment_status", "loan_status", "status"]:
        if cand in out.columns:
            def map_status(x):
                if pd.isna(x):
                    return np.nan
                s = str(x).strip().lower()
                if s in {"default", "defaulted", "charged off", "charged_off", "npa", "written off"}:
                    return 1
                if s in {"fully paid", "fully_paid", "repaid", "paid", "closed", "non-default"}:
                    return 0
                # Ambiguous: approved/rejected/pending/current - do NOT map.
                return np.nan
            mapped = out[cand].map(map_status)
            if mapped.notna().sum() > 0 and mapped.notna().mean() > 0.3:
                out["default_flag"] = mapped
                out["_default_flag_source"] = f"mapped_from_{cand}_clear_values_only"
            else:
                out["_default_flag_note"] = f"Column '{cand}' exists but values are ambiguous for default prediction (e.g. Approved/Rejected != Default/Repaid)."
            return out
    return out
