"""Cleaning of the raw LendingClub file and leakage-safe column selection.

Design rules
------------
* The target is defined from the final loan status: Charged Off = 1,
  Fully Paid = 0. Every loan in the 2007-2011 file has reached a terminal state,
  so there are no "Current" loans whose outcome is still unknown.
* Only information available when the application is decided is kept as a
  predictor. All payment, recovery, settlement, hardship and "last_*" fields are
  recorded after origination and are dropped (see LEAKAGE_COLUMNS).
* Geographic fields (zip_code, addr_state) and free text (emp_title, desc,
  title) are excluded: geography can act as a proxy for protected
  characteristics (fair-lending / redlining risk) and free text is unvalidated.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import TRAIN_END, VALID_END, TARGET

# Fields that only exist after the loan is issued -> target leakage if used.
LEAKAGE_COLUMNS = [
    "funded_amnt_inv",  # investor funding is completed after listing
    "out_prncp", "out_prncp_inv", "total_pymnt", "total_pymnt_inv", "total_rec_prncp",
    "total_rec_int", "total_rec_late_fee", "recoveries", "collection_recovery_fee",
    "last_pymnt_d", "last_pymnt_amnt", "next_pymnt_d", "last_credit_pull_d",
    "pymnt_plan", "hardship_flag", "debt_settlement_flag", "debt_settlement_flag_date",
    "settlement_status", "settlement_date", "settlement_amount", "settlement_percentage",
    "settlement_term", "loan_status",
]

# Excluded for fairness / governance or because they carry no usable signal.
EXCLUDED_COLUMNS = {
    "zip_code": "geographic proxy (fair-lending risk)",
    "addr_state": "geographic proxy (fair-lending risk)",
    "emp_title": "free text, ~30k distinct values, unvalidated",
    "desc": "free text written by borrower, 69% missing",
    "title": "free text duplicate of purpose",
    "url": "identifier",
    "member_id": "empty in public file",
    "id": "empty in public file",
    "policy_code": "constant (1)",
    "initial_list_status": "constant ('f')",
    "application_type": "constant ('Individual')",
    "disbursement_method": "constant ('Cash')",
    "funded_amnt": "near-duplicate of loan_amnt (approved amount)",
    "collections_12_mths_ex_med": "constant 0 where present",
    "chargeoff_within_12_mths": "constant 0 where present",
    "acc_now_delinq": "almost always 0",
    "delinq_amnt": "almost always 0",
    "tax_liens": "almost always 0",
}

# Raw origination-time columns kept for modelling (before feature engineering).
ORIGINATION_COLUMNS = [
    "loan_amnt", "term", "int_rate", "installment", "grade", "sub_grade", "emp_length",
    "home_ownership", "annual_inc", "verification_status", "purpose", "dti",
    "delinq_2yrs", "earliest_cr_line", "inq_last_6mths", "mths_since_last_delinq",
    "mths_since_last_record", "open_acc", "pub_rec", "revol_bal", "revol_util",
    "total_acc", "pub_rec_bankruptcies",
]


def _pct_to_float(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.astype(str).str.replace("%", "", regex=False).str.strip(),
                         errors="coerce")


def _emp_length_years(s: pd.Series) -> pd.Series:
    mapping = {"< 1 year": 0, "1 year": 1, "10+ years": 10}
    for i in range(2, 10):
        mapping[f"{i} years"] = i
    return s.map(mapping).astype("float")


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Return one row per loan with typed origination fields, issue date and target."""
    df = raw.copy()

    # --- target ------------------------------------------------------------
    df[TARGET] = df["loan_status"].str.contains("Charged Off").astype(int)
    # Loans issued under LendingClub's earlier credit policy. Kept as loans
    # (they are real outcomes) but the flag is NOT used as a predictor because
    # it is encoded inside the outcome field.
    df["meets_credit_policy"] = (~df["loan_status"].str.startswith("Does not meet")).astype(int)

    # --- types ---------------------------------------------------------------
    df["issue_d"] = pd.to_datetime(df["issue_d"], format="%b-%y")
    df["earliest_cr_line"] = pd.to_datetime(df["earliest_cr_line"], format="%b-%y", errors="coerce")
    # two-digit years: anything parsed into the future belongs to the 1900s
    future = df["earliest_cr_line"] > df["issue_d"]
    df.loc[future, "earliest_cr_line"] = df.loc[future, "earliest_cr_line"] - pd.DateOffset(years=100)
    df["int_rate"] = _pct_to_float(df["int_rate"])
    df["revol_util"] = _pct_to_float(df["revol_util"])
    df["term"] = pd.to_numeric(df["term"].str.extract(r"(\d+)")[0])
    df["emp_length"] = _emp_length_years(df["emp_length"])
    df["home_ownership"] = df["home_ownership"].replace({"NONE": "OTHER"})

    # --- duplicates --------------------------------------------------------
    # The public file has no loan id (id/member_id are blank), so duplicates
    # are checked on the full origination record + issue date + outcome.
    key = ORIGINATION_COLUMNS + ["issue_d", "loan_status"]
    before = len(df)
    df = df.drop_duplicates(subset=key).copy()
    df.attrs["duplicates_removed"] = before - len(df)

    # --- invalid records -----------------------------------------------------
    df = df[(df["loan_amnt"] > 0) & (df["annual_inc"].fillna(1) > 0)]

    df = df.sort_values("issue_d", kind="stable").reset_index(drop=True)
    df.insert(0, "loan_ref", [f"LC{i:06d}" for i in range(1, len(df) + 1)])

    # Post-origination cash flows, renamed with a "post_" prefix. They are NEVER
    # model inputs; they are used only to estimate portfolio economics (average
    # loss on a charged-off loan, average return on a repaid loan) from the
    # training period, which sets the business-based High-risk threshold.
    df["post_funded_amnt"] = df["funded_amnt"]
    df["post_total_pymnt"] = df["total_pymnt"]

    keep = (["loan_ref", "issue_d", TARGET, "meets_credit_policy"] + ORIGINATION_COLUMNS
            + ["post_funded_amnt", "post_total_pymnt"])
    return df[keep]


def temporal_split(df: pd.DataFrame):
    """Out-of-time split: train <= 2010, validation = 2011H1, test = 2011H2."""
    train = df[df["issue_d"] <= TRAIN_END]
    valid = df[(df["issue_d"] > TRAIN_END) & (df["issue_d"] <= VALID_END)]
    test = df[df["issue_d"] > VALID_END]
    return train.copy(), valid.copy(), test.copy()


def missing_report(df: pd.DataFrame) -> pd.DataFrame:
    m = df.isna().mean().mul(100).round(2).rename("pct_missing").to_frame()
    m["n_missing"] = df.isna().sum()
    return m.sort_values("pct_missing", ascending=False)


def assert_no_leakage(columns) -> None:
    bad = sorted((set(columns) & set(LEAKAGE_COLUMNS))
                 | {c for c in columns if c.startswith("post_")}
                 | ({TARGET, "meets_credit_policy", "issue_d", "loan_ref"} & set(columns)))
    if bad:
        raise AssertionError(f"Post-origination columns found among predictors: {bad}")


__all__ = ["clean", "temporal_split", "missing_report", "assert_no_leakage",
           "LEAKAGE_COLUMNS", "EXCLUDED_COLUMNS", "ORIGINATION_COLUMNS", "np"]
