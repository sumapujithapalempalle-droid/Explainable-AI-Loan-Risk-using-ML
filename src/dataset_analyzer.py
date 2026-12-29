"""Dataset profiling and quality analysis."""
from __future__ import annotations
import pandas as pd
import numpy as np
from typing import Dict, Any
from .schema import TARGET_COLUMN, LEAKAGE_COLUMNS


def analyze_dataset(df: pd.DataFrame, name: str = "dataset") -> Dict[str, Any]:
    report: Dict[str, Any] = {}
    report["dataset_name"] = name
    report["rows"] = int(df.shape[0])
    report["columns"] = int(df.shape[1])
    report["column_names"] = df.columns.tolist()
    report["dtypes"] = {c: str(df[c].dtype) for c in df.columns}
    report["missing_values"] = {c: int(df[c].isna().sum()) for c in df.columns}
    report["missing_percent"] = {c: round(float(df[c].isna().mean() * 100), 2) for c in df.columns}
    report["duplicate_rows"] = int(df.duplicated().sum())
    report["unique_values"] = {c: int(df[c].nunique(dropna=True)) for c in df.columns}

    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in df.columns if c not in num_cols]
    report["numerical_features"] = num_cols
    report["categorical_features"] = cat_cols

    target = None
    for cand in [TARGET_COLUMN, "defaulted", "Defaulted", "default", "loan_default", "loan_status", "repayment_status"]:
        if cand in df.columns:
            target = cand
            break
    report["target_variable"] = target

    lt_col = next((c for c in ["loan_type", "Loan Type", "Type of Loan"] if c in df.columns), None)
    report["loan_type_column"] = lt_col
    report["loan_types_present"] = sorted(df[lt_col].dropna().astype(str).unique().tolist()) if lt_col else []

    def dist(colnames):
        for c in colnames:
            if c in df.columns:
                return {str(k): int(v) for k, v in df[c].value_counts(dropna=False).head(20).items()}
        return {}

    report["default_distribution"] = dist(["default_flag", "defaulted", "Defaulted", "default", "loan_default", "loan_status", "repayment_status"])
    report["age_distribution"] = numeric_summary(df, ["age", "Age", "applicant_age"])
    report["credit_score_distribution"] = numeric_summary(df, ["credit_score", "Credit Score", "cibil_score"])
    report["income_distribution"] = numeric_summary(df, ["monthly_income_inr", "Monthly Salary (₹)", "monthly_income", "income", "salary"])
    report["loan_amount_distribution"] = numeric_summary(df, ["requested_loan_amount_inr", "Loan Amount (₹)", "loan_amount_requested", "loan_amount"])

    if target and target in df.columns:
        vc = df[target].value_counts(dropna=False)
        total = max(len(df), 1)
        report["class_balance"] = {str(k): {"count": int(v), "percent": round(float(v) * 100 / total, 2)} for k, v in vc.items()}
        if len(vc) >= 2:
            ratio = float(vc.min() / max(vc.max(), 1))
            report["imbalance_ratio_min_max"] = round(ratio, 4)
            report["is_imbalanced"] = ratio < 0.4
        else:
            report["is_imbalanced"] = False
    else:
        report["class_balance"] = {}
        report["is_imbalanced"] = None

    report["leakage_columns_found"] = [c for c in df.columns if c in LEAKAGE_COLUMNS and c != target]
    return report


def numeric_summary(df: pd.DataFrame, candidates):
    for c in candidates:
        if c in df.columns:
            s = pd.to_numeric(df[c], errors="coerce").dropna()
            if not s.empty:
                return {
                    "column": c,
                    "count": int(s.count()),
                    "min": float(s.min()),
                    "max": float(s.max()),
                    "mean": round(float(s.mean()), 2),
                    "median": round(float(s.median()), 2),
                    "std": round(float(s.std()), 2) if len(s) > 1 else 0.0,
                }
    return {}


def quality_issues(df: pd.DataFrame) -> list[dict]:
    issues = []
    dup = int(df.duplicated().sum())
    if dup:
        issues.append({"severity": "warning", "issue": "Duplicate rows", "detail": f"{dup} duplicate rows found."})

    miss = df.columns[df.isna().any()].tolist()
    if miss:
        top = sorted([(c, int(df[c].isna().sum())) for c in miss], key=lambda x: -x[1])[:10]
        issues.append({"severity": "warning", "issue": "Missing values", "detail": ", ".join([f"{c}:{n}" for c, n in top])})

    for col in ["age", "Age", "applicant_age"]:
        if col in df.columns:
            s = pd.to_numeric(df[col], errors="coerce")
            bad = int(((s < 18) | (s > 100)).sum())
            if bad:
                issues.append({"severity": "warning", "issue": "Invalid age values", "detail": f"{bad} rows outside 18-100 in {col}."})
            break

    for col in ["credit_score", "Credit Score", "cibil_score"]:
        if col in df.columns:
            s = pd.to_numeric(df[col], errors="coerce")
            bad = int(((s < 300) | (s > 900)).sum())
            if bad:
                issues.append({"severity": "warning", "issue": "Invalid credit score values", "detail": f"{bad} rows outside 300-900 in {col}."})
            break

    for col in df.columns:
        if any(k in col.lower() for k in ["income", "salary", "loan_amount", "emi", "fee"]):
            s = pd.to_numeric(df[col], errors="coerce")
            bad = int((s < 0).sum())
            if bad:
                issues.append({"severity": "error", "issue": "Negative monetary values", "detail": f"{bad} negative values in {col}."})

    for col in ["loan_tenure_months", "Tenure (Months)", "tenure", "loan_term"]:
        if col in df.columns:
            s = pd.to_numeric(df[col], errors="coerce")
            bad = int(((s <= 0) | (s > 600)).sum())
            if bad:
                issues.append({"severity": "warning", "issue": "Invalid tenure values", "detail": f"{bad} rows with invalid tenure in {col}."})
            break

    targets = [c for c in ["default_flag", "defaulted", "Defaulted", "default", "loan_status", "repayment_status"] if c in df.columns]
    if not targets:
        issues.append({"severity": "error", "issue": "Missing target variable", "detail": "No default_flag/repayment_status/loan_status column found. Supervised default prediction needs a target."})

    leaks = [c for c in df.columns if c.lower() in {"risk_category", "risk_level", "predicted_risk"}]
    if leaks:
        issues.append({"severity": "warning", "issue": "Possible leakage columns", "detail": f"Columns may leak target/risk info: {leaks}"})

    if not issues:
        issues.append({"severity": "info", "issue": "No critical issues detected", "detail": "Basic checks passed."})
    return issues
