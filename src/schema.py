"""Shared schema and constants for the Loan Risk Dashboard."""
from __future__ import annotations

# Canonical schema the project targets
CANONICAL_COLUMNS = [
    "application_id","loan_type","loan_purpose","age","state","education_level",
    "employment_type","employment_years","monthly_income_inr","parent_monthly_income_inr",
    "coapplicant_available","coapplicant_monthly_income_inr","monthly_expenses_inr",
    "existing_monthly_emi_inr","credit_score","previous_loan_count","previous_default_count",
    "repayment_history","requested_loan_amount_inr","loan_tenure_months","course","institution",
    "annual_course_fee_inr","hostel_fee_inr","course_duration_years","collateral_available",
    "debt_to_income_ratio","default_flag","repayment_status","data_source","synthetic_generation_method",
]

# Required for meaningful modeling (target handled separately)
REQUIRED_INPUT_COLUMNS = [
    "loan_type","age","monthly_income_inr","monthly_expenses_inr","existing_monthly_emi_inr",
    "credit_score","previous_loan_count","previous_default_count","repayment_history",
    "requested_loan_amount_inr","loan_tenure_months","employment_type","employment_years",
    "coapplicant_available","coapplicant_monthly_income_inr",
]

OPTIONAL_COLUMNS = [
    "application_id","loan_purpose","state","education_level","parent_monthly_income_inr",
    "course","institution","annual_course_fee_inr","hostel_fee_inr","course_duration_years",
    "collateral_available","repayment_status","debt_to_income_ratio",
]

TARGET_COLUMN = "default_flag"

# Common column name aliases -> canonical
COLUMN_ALIASES = {
    "account_no":"application_id","application_no":"application_id","loan_id":"application_id",
    "applicant_id":"application_id","id":"application_id","customer_id":"application_id",
    "loan_amount":"requested_loan_amount_inr","loan_amount_requested":"requested_loan_amount_inr",
    "loan_amount_(₹)":"requested_loan_amount_inr","loanamount":"requested_loan_amount_inr",
    "requested_loan_amount":"requested_loan_amount_inr","loanamountrequested":"requested_loan_amount_inr",
    "monthly_salary_(₹)":"monthly_income_inr","monthly_income":"monthly_income_inr",
    "income":"monthly_income_inr","salary":"monthly_income_inr","monthly_salary":"monthly_income_inr",
    "applicantincome":"monthly_income_inr","monthlyincome":"monthly_income_inr",
    "existing_emi_(₹)":"existing_monthly_emi_inr","existing_emi":"existing_monthly_emi_inr",
    "existing_emis_monthly":"existing_monthly_emi_inr","emi":"existing_monthly_emi_inr",
    "existing_monthly_emi":"existing_monthly_emi_inr",
    "tenure_(months)":"loan_tenure_months","tenure":"loan_tenure_months","loan_tenure":"loan_tenure_months",
    "loan_term":"loan_tenure_months","term":"loan_tenure_months",
    "cibil_score":"credit_score","creditscore":"credit_score","credit_score":"credit_score",
    "applicant_age":"age","age_years":"age",
    "employment":"employment_type","employment_status":"employment_type",
    "years_in_job":"employment_years","experience":"employment_years",
    "dependents":"previous_loan_count?no", # avoid wrong mapping; handled carefully
    "number_of_dependents":"dependents_count",
    "late_payments":"previous_default_count_proxy",
    "defaulted":"default_flag","default":"default_flag","loan_default":"default_flag",
    "loan_status":"repayment_status","status":"repayment_status",
    "co-applicant_income_(₹)":"coapplicant_monthly_income_inr","coapplicant_income":"coapplicant_monthly_income_inr",
    "co_applicant_income":"coapplicant_monthly_income_inr",
    "property_ownership_status":"collateral_available_proxy",
    "purpose_of_loan":"loan_purpose","purpose":"loan_purpose","loan_purpose":"loan_purpose",
    "gender":"gender","state":"state","education":"education_level","education_level":"education_level",
    "debt-to-income":"debt_to_income_ratio","dti":"debt_to_income_ratio","debt_to_income_ratio":"debt_to_income_ratio",
    "collateral_value_(₹)":"collateral_value_inr","loan-to-value":"loan_to_value_ratio",
    "interest_rate":"interest_rate","interest_rate_offered":"interest_rate",
    "new_emi_(₹)":"new_emi_inr",
}

# Values used to represent not applicable
NOT_APPLICABLE = "Not_Applicable"

EDUCATION_LOAN_PURPOSES = ["Tuition","Hostel","Books and Equipment","Study Abroad","Other Education Expenses"]
PERSONAL_LOAN_PURPOSES = ["Medical","Marriage","Travel","Emergency","Home Expenses","Debt Consolidation","Other Personal Financial Needs"]
LOAN_TYPES = ["Education Loan","Personal Loan","Business Loan"]
EMPLOYMENT_TYPES = ["Salaried","Self-employed","Student","Unemployed","Retired","Contract","Not_Applicable"]
REPAYMENT_HISTORY_VALUES = ["Good","Average","Poor","No History","Not_Applicable"]
EDUCATION_LEVELS = ["High School","Diploma","Graduate","Post Graduate","Doctorate","Other","Not_Applicable"]
YES_NO = ["Yes","No"]
INDIAN_STATES = ["Andhra Pradesh","Arunachal Pradesh","Assam","Bihar","Chhattisgarh","Goa","Gujarat","Haryana",
 "Himachal Pradesh","Jharkhand","Karnataka","Kerala","Madhya Pradesh","Maharashtra","Manipur","Meghalaya","Mizoram",
 "Nagaland","Odisha","Punjab","Rajasthan","Sikkim","Tamil Nadu","Telangana","Tripura","Uttar Pradesh","Uttarakhand",
 "West Bengal","Delhi","Jammu and Kashmir","Ladakh","Puducherry","Chandigarh","Other"]

# Ranges used for validation / synthetic generation (configurable assumptions)
RANGES = {
    "age": (18, 75),
    "education_loan_age": (18, 35),
    "credit_score": (300, 900),
    "monthly_income_inr": (0, 5_000_000),
    "requested_loan_amount_inr": (1000, 100_000_000),
    "loan_tenure_months": (1, 480),
    "employment_years": (0, 60),
    "interest_rate": (0, 40),
}

# Columns that must never be used as model inputs
LEAKAGE_COLUMNS = {"default_flag","repayment_status","risk_category","loan_status","defaulted","Defaulted"}
