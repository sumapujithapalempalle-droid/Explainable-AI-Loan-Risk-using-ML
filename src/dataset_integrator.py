"""Integrate original and synthetic datasets into a single aligned dataset."""
from __future__ import annotations
import pandas as pd
import numpy as np
from typing import Dict, Any, Tuple
from .schema import CANONICAL_COLUMNS, NOT_APPLICABLE, TARGET_COLUMN
from .data_validator import coerce_basic_types, normalize_default_flag, normalize_loan_type, normalize_yes_no


def standardize_original(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out = coerce_basic_types(out)
    out = normalize_default_flag(out)

    # ensure data_source
    if "data_source" not in out.columns:
        out["data_source"] = "Original"

    # normalize common fields
    if "loan_type" in out.columns:
        out["loan_type"] = out["loan_type"].map(normalize_loan_type)
    for c in ["coapplicant_available", "collateral_available"]:
        if c in out.columns:
            out[c] = out[c].map(normalize_yes_no)

    # make application_id
    if "application_id" not in out.columns:
        out["application_id"] = [f"ORIG-{i+1:06d}" for i in range(len(out))]
    out["application_id"] = out["application_id"].astype(str)
    # handle missing/duplicate ids
    missing_id = out["application_id"].isna() | (out["application_id"].str.strip() == "") | (out["application_id"].str.lower() == "nan")
    out.loc[missing_id, "application_id"] = [f"ORIG-{i+1:06d}" for i in range(missing_id.sum())]
    if out["application_id"].duplicated().any():
        counts = {}
        new_ids = []
        for v in out["application_id"]:
            counts[v] = counts.get(v, 0) + 1
            new_ids.append(v if counts[v] == 1 else f"{v}-{counts[v]}")
        out["application_id"] = new_ids

    # normalize repayment status text
    if "repayment_status" in out.columns:
        out["repayment_status"] = out["repayment_status"].astype(str).where(out["repayment_status"].notna(), np.nan)

    # derive coapplicant_available if missing
    if "coapplicant_available" not in out.columns and "coapplicant_monthly_income_inr" in out.columns:
        s = pd.to_numeric(out["coapplicant_monthly_income_inr"], errors="coerce").fillna(0)
        out["coapplicant_available"] = np.where(s > 0, "Yes", "No")

    return out


def align_to_schema(df: pd.DataFrame, include_missing_features: bool = True) -> pd.DataFrame:
    out = df.copy()
    # ensure canonical columns exist
    for col in CANONICAL_COLUMNS:
        if col not in out.columns and include_missing_features:
            out[col] = np.nan
    # keep extra columns too (documented) but put canonical first
    ordered = [c for c in CANONICAL_COLUMNS if c in out.columns] + [c for c in out.columns if c not in CANONICAL_COLUMNS]
    return out[ordered]


def integrate_datasets(original: pd.DataFrame, synthetic: pd.DataFrame | None, include_missing_features: bool = True) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    orig = standardize_original(original)
    orig = align_to_schema(orig, include_missing_features=include_missing_features)

    frames = [orig]
    syn_used = 0
    if synthetic is not None and len(synthetic) > 0:
        syn = synthetic.copy()
        if "data_source" not in syn.columns:
            syn["data_source"] = "Synthetic"
        syn = coerce_basic_types(syn)
        if "loan_type" in syn.columns:
            syn["loan_type"] = syn["loan_type"].map(normalize_loan_type)
        syn = align_to_schema(syn, include_missing_features=include_missing_features)
        # avoid id collisions
        existing = set(orig["application_id"].astype(str))
        if "application_id" in syn.columns:
            new_ids = []
            for i, v in enumerate(syn["application_id"].astype(str).fillna("")):
                cand = v if v and v.lower() != "nan" else f"SYN-{i+1:06d}"
                base = cand
                k = 2
                while cand in existing:
                    cand = f"{base}-{k}"
                    k += 1
                existing.add(cand)
                new_ids.append(cand)
            syn["application_id"] = new_ids
        frames.append(syn)
        syn_used = len(syn)

    combined = pd.concat(frames, ignore_index=True, sort=False)
    # ensure column order
    ordered = [c for c in CANONICAL_COLUMNS if c in combined.columns] + [c for c in combined.columns if c not in CANONICAL_COLUMNS]
    combined = combined[ordered]

    # coerce numerics again
    combined = coerce_basic_types(combined)

    # fill not-applicable for education-only fields on non-education loans
    if "loan_type" in combined.columns:
        non_edu = ~combined["loan_type"].astype(str).str.lower().str.contains("education")
        for c in ["course", "institution"]:
            if c in combined.columns:
                combined.loc[non_edu & combined[c].isna(), c] = NOT_APPLICABLE
        for c in ["annual_course_fee_inr", "hostel_fee_inr", "course_duration_years", "parent_monthly_income_inr"]:
            if c in combined.columns:
                combined.loc[non_edu & combined[c].isna(), c] = 0.0
    # for education loans, personal loan purpose can be N/A
    if "loan_type" in combined.columns:
        edu = combined["loan_type"].astype(str).str.lower().str.contains("education")
        # don't overwrite provided purpose

    # duplicates
    before = len(combined)
    dup_mask = combined.duplicated()
    dup_count = int(dup_mask.sum())
    # don't auto-drop; flag
    combined["_is_duplicate"] = dup_mask

    report = {
        "original_rows": int(len(orig)),
        "synthetic_rows": int(syn_used),
        "combined_rows": int(len(combined)),
        "duplicate_rows": dup_count,
        "columns": int(combined.shape[1]),
    }
    return combined, report
