"""Synthetic data generation based on uploaded dataset patterns + project rules."""
from __future__ import annotations
import json
import uuid
import numpy as np
import pandas as pd
from datetime import datetime
from typing import Dict, Any, List, Optional
from .schema import (
    CANONICAL_COLUMNS, NOT_APPLICABLE, EDUCATION_LOAN_PURPOSES, PERSONAL_LOAN_PURPOSES,
    LOAN_TYPES, EMPLOYMENT_TYPES, REPAYMENT_HISTORY_VALUES, EDUCATION_LEVELS, YES_NO, INDIAN_STATES
)

RNG = np.random.default_rng


def _safe_series(df: pd.DataFrame, col: str) -> pd.Series:
    if col in df.columns:
        return pd.to_numeric(df[col], errors="coerce")
    return pd.Series(dtype=float)


def _sample_from_existing(series: pd.Series, n: int, rng, fallback):
    s = series.dropna()
    if len(s) == 0:
        return np.array([fallback() for _ in range(n)])
    # sample with noise for numeric
    if pd.api.types.is_numeric_dtype(s):
        vals = rng.choice(s.values, size=n, replace=True)
        std = float(s.std()) if len(s) > 1 else 0.0
        noise = rng.normal(0, std * 0.05, size=n) if std > 0 else 0
        return vals + noise
    return rng.choice(s.astype(str).values, size=n, replace=True)


def _choice_weighted(options, weights, n, rng):
    weights = np.array(weights, dtype=float)
    weights = weights / weights.sum()
    return rng.choice(options, size=n, p=weights)


def generate_synthetic(
    original_df: pd.DataFrame,
    n: int,
    loan_type: str = "Both",  # Education / Personal / Both
    include_missing_features: bool = True,
    balance_classes: bool = False,
    method: str = "statistical_sampling",
    target_mode: str = "preserve_if_present",  # preserve_if_present | synthetic_research_target
    random_state: int = 42,
) -> tuple[pd.DataFrame, Dict[str, Any]]:
    rng = RNG(random_state)
    n = int(n)
    if n <= 0:
        return pd.DataFrame(columns=CANONICAL_COLUMNS), {"generated": 0}

    # decide loan types
    if loan_type == "Education":
        loan_types = ["Education Loan"]
    elif loan_type == "Personal":
        loan_types = ["Personal Loan"]
    elif loan_type == "Business":
        loan_types = ["Business Loan"]
    else:
        # Both => education + personal
        loan_types = ["Education Loan", "Personal Loan"]

    lt = rng.choice(loan_types, size=n)

    rows = []
    # precompute distributions
    inc = _safe_series(original_df, "monthly_income_inr")
    if inc.dropna().empty:
        inc = _safe_series(original_df, "Monthly Salary (₹)")
    age_s = _safe_series(original_df, "age")
    if age_s.dropna().empty:
        age_s = _safe_series(original_df, "Age")
    credit_s = _safe_series(original_df, "credit_score")
    if credit_s.dropna().empty:
        credit_s = _safe_series(original_df, "Credit Score")
    loan_amt_s = _safe_series(original_df, "requested_loan_amount_inr")
    if loan_amt_s.dropna().empty:
        loan_amt_s = _safe_series(original_df, "Loan Amount (₹)")
    emi_s = _safe_series(original_df, "existing_monthly_emi_inr")
    if emi_s.dropna().empty:
        emi_s = _safe_series(original_df, "Existing EMI (₹)")

    # class ratio from original
    orig_target = None
    if "default_flag" in original_df.columns:
        orig_target = pd.to_numeric(original_df["default_flag"], errors="coerce").dropna()
    elif "defaulted" in original_df.columns:
        m = original_df["defaulted"].astype(str).str.lower().map({"yes":1,"no":0,"1":1,"0":0})
        orig_target = m.dropna()
    base_default_rate = float(orig_target.mean()) if orig_target is not None and len(orig_target) else 0.25

    for i in range(n):
        ltype = lt[i]
        is_edu = ltype == "Education Loan"
        is_personal = ltype == "Personal Loan"

        # age
        if is_edu:
            age = int(np.clip(rng.normal(23, 3.5), 18, 35))
        else:
            age = int(np.clip(rng.normal(35, 9), 21, 65))

        # state
        state = str(rng.choice(INDIAN_STATES))

        # employment / income
        if is_edu:
            employment_type = _choice_weighted(["Student","Salaried","Self-employed","Unemployed"], [0.65,0.2,0.1,0.05], 1, rng)[0]
            if employment_type == "Student":
                monthly_income = float(max(0, rng.normal(8000, 6000)))
                employment_years = float(round(rng.uniform(0, 2), 1))
            elif employment_type == "Salaried":
                monthly_income = float(max(15000, rng.normal(35000, 15000)))
                employment_years = float(round(rng.uniform(0, 8), 1))
            else:
                monthly_income = float(max(10000, rng.normal(25000, 15000)))
                employment_years = float(round(rng.uniform(0, 6), 1))
            parent_income = float(max(15000, rng.normal(60000, 30000)))
            course = str(rng.choice(["B.Tech","MBA","MBBS","BSc","MSc","B.Com","BA","M.Tech","Diploma","Data Science","Nursing","Other"]))
            institution = str(rng.choice(["IIT","NIT","State University","Private University","Government College","Private College","Foreign University","Other"]))
            annual_course_fee = float(max(20000, rng.normal(250000, 200000)))
            hostel_fee = float(max(0, rng.normal(80000, 50000)))
            course_duration = int(rng.choice([2,3,4,5]))
            loan_purpose = str(rng.choice(EDUCATION_LOAN_PURPOSES))
            requested_amount = float(np.clip(rng.normal(annual_course_fee*course_duration*0.7 + hostel_fee*course_duration*0.5, 150000), 50000, 5000000))
            education_level = str(rng.choice(["Graduate","Post Graduate","High School","Diploma"]))
            collateral_available = str(rng.choice(["Yes","No"], p=[0.25,0.75]))
        else:
            employment_type = _choice_weighted(["Salaried","Self-employed","Contract","Unemployed","Retired"], [0.6,0.25,0.08,0.04,0.03], 1, rng)[0]
            if employment_type == "Salaried":
                monthly_income = float(max(15000, rng.normal(65000, 35000)))
                employment_years = float(round(np.clip(rng.normal(6,4), 0, 40),1))
            elif employment_type == "Self-employed":
                monthly_income = float(max(10000, rng.normal(70000, 45000)))
                employment_years = float(round(np.clip(rng.normal(7,5), 0, 40),1))
            elif employment_type == "Retired":
                monthly_income = float(max(8000, rng.normal(35000, 15000)))
                employment_years = float(round(np.clip(rng.normal(25,8), 0, 45),1))
            elif employment_type == "Unemployed":
                monthly_income = float(max(0, rng.normal(5000, 5000)))
                employment_years = 0.0
            else:
                monthly_income = float(max(10000, rng.normal(40000, 20000)))
                employment_years = float(round(np.clip(rng.normal(3,2), 0, 20),1))
            parent_income = 0.0
            course = NOT_APPLICABLE
            institution = NOT_APPLICABLE
            annual_course_fee = 0.0
            hostel_fee = 0.0
            course_duration = 0
            loan_purpose = str(rng.choice(PERSONAL_LOAN_PURPOSES if is_personal else ["Business Expansion","Working Capital","Equipment Purchase","Other Business Need"]))
            requested_amount = float(np.clip(rng.normal(max(monthly_income, 20000)*10, max(monthly_income,20000)*5), 25000, 5000000))
            education_level = str(rng.choice(EDUCATION_LEVELS[:-1]))
            collateral_available = str(rng.choice(["Yes","No"], p=[0.35,0.65]))

        # common financials
        coapp_available = str(rng.choice(["Yes","No"], p=[0.35,0.65]))
        coapp_income = float(max(0, rng.normal(max(monthly_income,20000)*0.6, 15000))) if coapp_available == "Yes" else 0.0

        monthly_expenses = float(max(5000, (monthly_income + (parent_income*0.2 if is_edu else 0))*rng.uniform(0.25,0.75) + rng.normal(5000,2000)))
        existing_emi = float(max(0, rng.normal(monthly_income*0.15, monthly_income*0.1)))
        if existing_emi > monthly_income * 0.8 and monthly_income > 0:
            existing_emi = float(monthly_income * rng.uniform(0.05,0.6))

        credit_score = int(np.clip(rng.normal(700, 70), 300, 900))
        # bias credit score by some sampled original distribution if available
        if len(credit_s.dropna()) > 20 and rng.random() < 0.5:
            credit_score = int(np.clip(float(rng.choice(credit_s.dropna().values)) + rng.normal(0,15), 300, 900))

        previous_loan_count = int(np.clip(rng.poisson(1.0 if not is_edu else 0.4), 0, 10))
        # previous defaults related to credit score
        p_default_hist = 0.03 if credit_score >= 750 else 0.08 if credit_score >= 700 else 0.18 if credit_score >= 650 else 0.35
        previous_default_count = int(np.sum(rng.random(previous_loan_count) < p_default_hist)) if previous_loan_count>0 else 0

        if previous_default_count > 0:
            repayment_history = str(_choice_weighted(["Poor","Average","Good"], [0.7,0.25,0.05],1,rng)[0])
        elif previous_loan_count == 0:
            repayment_history = str(_choice_weighted(["No History","Good","Average"], [0.6,0.3,0.1],1,rng)[0])
        else:
            repayment_history = str(_choice_weighted(["Good","Average","Poor"], [0.65,0.25,0.1],1,rng)[0])

        loan_tenure = int(rng.choice([12,24,36,48,60,84,120,180,240]) if not is_edu else rng.choice([36,60,84,120,180]))

        total_income = monthly_income + coapp_income + (parent_income if is_edu else 0)
        dti = (existing_emi / total_income) if total_income > 0 else 1.5
        loan_to_income = (requested_amount / (total_income*12 + 1))

        # risk score for synthetic label (documented assumption)
        risk = 0.0
        risk += (750 - credit_score) / 450 * 0.35
        risk += np.clip((dti - 0.25) / 0.8, -0.2, 1) * 0.25
        risk += np.clip(previous_default_count / 3, 0, 1) * 0.20
        risk += {"Good":-0.08,"Average":0.05,"Poor":0.18,"No History":0.02,NOT_APPLICABLE:0.02}.get(repayment_history,0.02)
        risk += np.clip((loan_to_income - 1.5) / 6, -0.1, 0.3) * 0.15
        if total_income < 20000: risk += 0.08
        if employment_type in ("Unemployed",): risk += 0.12
        if collateral_available == "Yes": risk -= 0.05
        # convert to probability
        prob_default = 1/(1+np.exp(-( -1.2 + risk*5 )))
        # blend with base rate a bit
        prob_default = float(np.clip(0.7*prob_default + 0.3*base_default_rate, 0.01, 0.99))

        rows.append({
            "application_id": f"SYN-{datetime.utcnow().strftime('%Y%m%d')}-{i+1:06d}-{uuid.uuid4().hex[:6].upper()}",
            "loan_type": ltype,
            "loan_purpose": loan_purpose,
            "age": age,
            "state": state,
            "education_level": education_level,
            "employment_type": employment_type,
            "employment_years": round(float(employment_years), 1),
            "monthly_income_inr": round(float(monthly_income), 2),
            "parent_monthly_income_inr": round(float(parent_income), 2),
            "coapplicant_available": coapp_available,
            "coapplicant_monthly_income_inr": round(float(coapp_income), 2),
            "monthly_expenses_inr": round(float(monthly_expenses), 2),
            "existing_monthly_emi_inr": round(float(existing_emi), 2),
            "credit_score": int(credit_score),
            "previous_loan_count": int(previous_loan_count),
            "previous_default_count": int(previous_default_count),
            "repayment_history": repayment_history,
            "requested_loan_amount_inr": round(float(requested_amount), 2),
            "loan_tenure_months": int(loan_tenure),
            "course": course,
            "institution": institution,
            "annual_course_fee_inr": round(float(annual_course_fee), 2),
            "hostel_fee_inr": round(float(hostel_fee), 2),
            "course_duration_years": int(course_duration),
            "collateral_available": collateral_available,
            "debt_to_income_ratio": round(float(dti), 4),
            "default_flag": int(rng.random() < prob_default),
            "repayment_status": "Synthetic_Simulated",
            "data_source": "Synthetic",
            "synthetic_generation_method": method,
            "_synthetic_default_probability": round(prob_default, 6),
        })

    syn = pd.DataFrame(rows)

    # handle target mode
    has_real_target = "default_flag" in original_df.columns and pd.to_numeric(original_df["default_flag"], errors="coerce").notna().sum() > 0
    if not has_real_target and target_mode != "synthetic_research_target":
        # still generate but mark clearly
        syn["default_flag_note"] = "Synthetic research label (no real target in uploaded data)"
    if not has_real_target:
        syn["target_is_synthetic"] = True
        syn["repayment_status"] = "Synthetic_Simulated"
    else:
        syn["target_is_synthetic"] = True  # synthetic rows are synthetic

    # balance classes if requested
    if balance_classes and "default_flag" in syn.columns:
        ones = syn[syn["default_flag"] == 1]
        zeros = syn[syn["default_flag"] == 0]
        if len(ones) > 0 and len(zeros) > 0:
            m = min(len(ones), len(zeros))
            # upsample minority to match majority
            if len(ones) < len(zeros):
                ones = ones.sample(len(zeros), replace=True, random_state=random_state)
            elif len(zeros) < len(ones):
                zeros = zeros.sample(len(ones), replace=True, random_state=random_state)
            syn = pd.concat([ones, zeros], ignore_index=True).sample(frac=1, random_state=random_state).reset_index(drop=True)
            syn["application_id"] = [f"SYN-{datetime.utcnow().strftime('%Y%m%d')}-{i+1:06d}-{uuid.uuid4().hex[:6].upper()}" for i in range(len(syn))]

    report = {
        "generated": int(len(syn)),
        "method": method,
        "loan_type": loan_type,
        "balance_classes": balance_classes,
        "target_mode": target_mode,
        "had_real_target_in_original": bool(has_real_target),
        "default_rate": float(pd.to_numeric(syn["default_flag"], errors="coerce").mean()) if len(syn) else None,
        "class_counts": syn["default_flag"].value_counts().to_dict() if len(syn) else {},
        "assumptions": [
            "Lower credit score increases simulated default probability.",
            "Higher debt-to-income ratio increases simulated default probability.",
            "Previous defaults and poor repayment history increase simulated default probability.",
            "Higher loan-amount-to-income ratio increases simulated default probability.",
            "Collateral availability slightly reduces simulated default probability.",
            "Education-loan applicants may have low personal income but can have parent/co-applicant support.",
            "Labels are synthetic research labels unless derived from real observed default data."
        ]
    }
    return syn, report
