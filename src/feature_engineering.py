"""Derived borrower features and the reusable sklearn preprocessing pipeline."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Business meaning of every engineered feature (also rendered in methodology.md).
FEATURE_DOCS = {
    "monthly_income": "annual_inc / 12. Gross monthly income available to service debt.",
    "loan_to_income": "loan_amnt / annual_inc. Size of the request relative to earning power.",
    "installment_to_income": "installment / monthly_income. Share of gross income the new LC payment takes.",
    "monthly_debt": "dti/100 * monthly_income. Existing monthly debt payments (excl. mortgage and this loan).",
    "dti_incl_new_loan": "(monthly_debt + installment) / monthly_income * 100. Debt burden after taking the loan.",
    "revol_bal_to_income": "revol_bal / annual_inc. Revolving balance carried relative to income.",
    "credit_history_years": "Years between earliest credit line and loan issue date. Longer = more track record.",
    "ever_delinquent": "1 if the bureau shows any past delinquency (mths_since_last_delinq known or delinq_2yrs > 0).",
    "has_public_record": "1 if pub_rec > 0 or a bankruptcy is on file.",
    "recent_delinquency": "1 if the last delinquency was within 24 months.",
    "utilization_band": "revol_util bucketed: <30% low, 30-60% moderate, 60-80% high, >80% very high.",
    "emp_stability": "emp_length bucketed: unknown, <2y new, 2-5y established, 6-9y stable, 10+y long-tenure.",
    "open_to_total_acc": "open_acc / total_acc. Share of all credit lines that are still open.",
    "emp_length_missing": "1 if employment length was not reported (often self-employed / not stated).",
}

NUMERIC_FEATURES = [
    "loan_amnt", "term", "int_rate", "installment", "emp_length", "annual_inc", "dti",
    "delinq_2yrs", "inq_last_6mths", "open_acc", "pub_rec", "revol_bal", "revol_util",
    "total_acc", "pub_rec_bankruptcies",
    # engineered
    "loan_to_income", "installment_to_income", "dti_incl_new_loan", "revol_bal_to_income",
    "credit_history_years", "ever_delinquent", "has_public_record", "recent_delinquency",
    "open_to_total_acc", "emp_length_missing",
]
CATEGORICAL_FEATURES = [
    "grade", "sub_grade", "home_ownership", "verification_status", "purpose",
    "utilization_band", "emp_stability",
]
# Variant without LendingClub's own risk grade/price, to measure how much signal
# exists in borrower data alone.
LC_PRICING_FEATURES = ["grade", "sub_grade", "int_rate"]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    inc = out["annual_inc"].astype(float)
    out["monthly_income"] = inc / 12
    out["loan_to_income"] = out["loan_amnt"] / inc
    out["installment_to_income"] = out["installment"] / out["monthly_income"]
    out["monthly_debt"] = out["dti"] / 100 * out["monthly_income"]
    out["dti_incl_new_loan"] = (out["monthly_debt"] + out["installment"]) / out["monthly_income"] * 100
    out["revol_bal_to_income"] = out["revol_bal"] / inc
    out["credit_history_years"] = (out["issue_d"] - out["earliest_cr_line"]).dt.days / 365.25
    out["ever_delinquent"] = (out["mths_since_last_delinq"].notna()
                              | (out["delinq_2yrs"].fillna(0) > 0)).astype(int)
    out["recent_delinquency"] = (out["mths_since_last_delinq"] <= 24).astype(int)
    out["has_public_record"] = ((out["pub_rec"].fillna(0) > 0)
                                | (out["pub_rec_bankruptcies"].fillna(0) > 0)).astype(int)
    out["utilization_band"] = pd.cut(out["revol_util"], [-np.inf, 30, 60, 80, np.inf],
                                     labels=["low", "moderate", "high", "very_high"]).astype(str)
    out.loc[out["revol_util"].isna(), "utilization_band"] = "unknown"
    out["emp_stability"] = pd.cut(out["emp_length"], [-np.inf, 1, 5, 9, np.inf],
                                  labels=["new", "established", "stable", "long_tenure"]).astype(str)
    out.loc[out["emp_length"].isna(), "emp_stability"] = "unknown"
    out["open_to_total_acc"] = out["open_acc"] / out["total_acc"].replace(0, np.nan)
    out["emp_length_missing"] = out["emp_length"].isna().astype(int)
    out["income_group"] = pd.cut(inc, [0, 30_000, 50_000, 75_000, 100_000, 150_000, np.inf],
                                 labels=["<30k", "30-50k", "50-75k", "75-100k", "100-150k", "150k+"])
    return out


class Winsorizer(BaseEstimator, TransformerMixin):
    """Clip each numeric column to quantiles learned on the training data only."""

    def __init__(self, lower: float = 0.005, upper: float = 0.995):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.lo_ = np.nanquantile(X, self.lower, axis=0)
        self.hi_ = np.nanquantile(X, self.upper, axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lo_, self.hi_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


def feature_lists(include_lc_pricing: bool = True):
    num = [c for c in NUMERIC_FEATURES if include_lc_pricing or c not in LC_PRICING_FEATURES]
    cat = [c for c in CATEGORICAL_FEATURES if include_lc_pricing or c not in LC_PRICING_FEATURES]
    return num, cat


def build_preprocessor(include_lc_pricing: bool = True) -> ColumnTransformer:
    """Median-impute + winsorize + scale numerics; mode-impute + one-hot categoricals."""
    num, cat = feature_lists(include_lc_pricing)
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("winsorize", Winsorizer()),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=20, sparse_output=False)),
    ])
    return ColumnTransformer([("num", numeric, num), ("cat", categorical, cat)],
                             verbose_feature_names_out=False)
