"""SHAP-based explanations, aggregated back to the original (business) features.

Contributions are on the model's log-odds scale. The Platt calibration applied
afterwards is a monotone transformation, so the sign and ranking of
contributions carry over to the calibrated probability of default.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import shap

READABLE = {
    "loan_amnt": "Loan amount", "term": "Loan term", "int_rate": "Interest rate",
    "installment": "Monthly installment", "emp_length": "Employment length",
    "annual_inc": "Annual income", "dti": "Debt-to-income ratio",
    "delinq_2yrs": "Delinquencies (2 yrs)", "inq_last_6mths": "Credit inquiries (6 mths)",
    "open_acc": "Open credit lines", "pub_rec": "Public derogatory records",
    "revol_bal": "Revolving balance", "revol_util": "Revolving utilisation",
    "total_acc": "Total credit lines", "pub_rec_bankruptcies": "Bankruptcies",
    "loan_to_income": "Loan-to-income ratio", "installment_to_income": "Installment-to-income ratio",
    "dti_incl_new_loan": "Debt burden incl. new loan", "revol_bal_to_income": "Revolving balance-to-income",
    "credit_history_years": "Length of credit history", "ever_delinquent": "Past delinquency on file",
    "has_public_record": "Public record / bankruptcy", "recent_delinquency": "Delinquency in last 24 mths",
    "open_to_total_acc": "Share of credit lines open", "emp_length_missing": "Employment length not stated",
    "grade": "LendingClub grade", "sub_grade": "LendingClub sub-grade",
    "home_ownership": "Home ownership", "verification_status": "Income verification",
    "purpose": "Loan purpose", "utilization_band": "Utilisation band",
    "emp_stability": "Employment stability",
}


def _feature_groups(preprocessor, original_cols):
    names = list(preprocessor.get_feature_names_out())
    cats = sorted(original_cols, key=len, reverse=True)
    groups = []
    for n in names:
        if n in original_cols:
            groups.append(n)
            continue
        groups.append(next((c for c in cats if n.startswith(c + "_")), n))
    return names, groups


def make_explainer(pipeline, background: pd.DataFrame):
    pre, model = pipeline.named_steps["pre"], pipeline.named_steps["model"]
    Xb = pre.transform(background)
    kind = type(model).__name__
    if kind == "LogisticRegression":
        return shap.LinearExplainer(model, Xb)
    return shap.TreeExplainer(model)


def contributions(pipeline, explainer, X: pd.DataFrame, original_cols) -> pd.DataFrame:
    """Per-row SHAP contributions (log-odds) summed per original feature."""
    pre = pipeline.named_steps["pre"]
    Xt = pre.transform(X)
    sv = explainer.shap_values(Xt)
    if isinstance(sv, list):  # older shap API for sklearn trees: [class0, class1]
        sv = sv[1]
    sv = np.asarray(sv)
    if sv.ndim == 3:  # (n, features, classes)
        sv = sv[:, :, 1]
    names, groups = _feature_groups(pre, original_cols)
    df = pd.DataFrame(sv, columns=names, index=X.index)
    return df.T.groupby(groups).sum().T


def global_importance(contrib: pd.DataFrame) -> pd.Series:
    imp = contrib.abs().mean().sort_values(ascending=False)
    imp.index = [READABLE.get(i, i) for i in imp.index]
    return imp


def top_factors(row_contrib: pd.Series, row: pd.Series, k: int = 3, increasing: bool = True):
    """Top-k features pushing PD up (increasing=True) or down, with the applicant's value."""
    s = row_contrib.sort_values(ascending=not increasing)
    s = s[s > 0] if increasing else s[s < 0]
    out = []
    for feat, val in s.head(k).items():
        v = row.get(feat)
        if isinstance(v, (float, np.floating)):
            v = round(float(v), 3)
        out.append({"feature": feat, "label": READABLE.get(feat, feat), "value": v,
                    "contribution": round(float(val), 4)})
    return out
