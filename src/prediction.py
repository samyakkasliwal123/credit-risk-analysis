"""Load the champion model and score applicants (decision support, not an automated decision).

Run:  python -m src.prediction          # writes the applicant assessment file for the test window
"""
from __future__ import annotations

from datetime import date
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from src.config import CLEAN_FILE, DATA_PROCESSED, MODELS_DIR, REPORTS_DIR, TARGET
from src.explainability import contributions, make_explainer, top_factors
from src.feature_engineering import add_features
from src.preprocessing import temporal_split

ARTIFACT = MODELS_DIR / "credit_risk_model.joblib"

# Inputs an applicant form must collect: exactly the raw fields the model uses.
APPLICANT_FIELDS = {
    "loan_amnt": "Requested loan amount (USD)",
    "term": "Term in months (36 or 60)",
    "int_rate": "Offered interest rate (%)",
    "grade": "LendingClub grade (A-G)",
    "sub_grade": "LendingClub sub-grade (A1-G5)",
    "annual_inc": "Annual income (USD)",
    "emp_length": "Employment length in years (0-10, blank if unknown)",
    "home_ownership": "RENT / MORTGAGE / OWN / OTHER",
    "verification_status": "Not Verified / Source Verified / Verified",
    "purpose": "Loan purpose",
    "dti": "Debt-to-income ratio excl. this loan and mortgage (%)",
    "delinq_2yrs": "30+ day delinquencies in past 2 years",
    "inq_last_6mths": "Credit inquiries in past 6 months",
    "mths_since_last_delinq": "Months since last delinquency (blank if none)",
    "open_acc": "Open credit lines",
    "total_acc": "Total credit lines",
    "pub_rec": "Public derogatory records",
    "pub_rec_bankruptcies": "Public record bankruptcies",
    "revol_bal": "Revolving balance (USD)",
    "revol_util": "Revolving utilisation (%)",
    "credit_history_years": "Years since earliest credit line",
}

DISCLAIMER = ("Decision support only. The estimate is a statistical association learned from "
              "LendingClub loans issued 2007-2011; it is not a lending decision and must be "
              "reviewed by a credit officer together with information the model does not see.")


@lru_cache(maxsize=1)
def load_model(path=ARTIFACT):
    art = joblib.load(path)
    art["features"] = art["numeric_features"] + art["categorical_features"]
    art["explainer"] = make_explainer(art["pipeline"], art["explainer_background"])
    return art


def installment_for(loan_amnt: float, int_rate_pct: float, term: int) -> float:
    """Standard amortising payment, used when an applicant form does not supply it."""
    r = int_rate_pct / 100 / 12
    return loan_amnt * r / (1 - (1 + r) ** -term) if r > 0 else loan_amnt / term


def applicants_to_frame(records: list[dict]) -> pd.DataFrame:
    """Turn form-style applicant records into the model's raw input layout."""
    rows = []
    today = pd.Timestamp(date.today()).normalize()
    for rec in records:
        r = dict(rec)
        r.setdefault("installment", installment_for(r["loan_amnt"], r["int_rate"], int(r["term"])))
        r["issue_d"] = today
        years = r.pop("credit_history_years", None)
        r["earliest_cr_line"] = (today - pd.Timedelta(days=float(years) * 365.25)
                                 if years is not None else pd.NaT)
        r.setdefault("mths_since_last_record", np.nan)
        rows.append(r)
    df = pd.DataFrame(rows)
    text = {"grade", "sub_grade", "home_ownership", "verification_status", "purpose",
            "issue_d", "earliest_cr_line"}
    for c in df.columns:
        if c not in text:
            df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
    return df


def risk_band(pd_: np.ndarray, thresholds: dict) -> np.ndarray:
    return np.where(pd_ < thresholds["low_upper"], "Low Risk",
                    np.where(pd_ >= thresholds["high_lower"], "High Risk", "Medium Risk"))


def score(df_raw: pd.DataFrame, explain: bool = True, k: int = 3) -> pd.DataFrame:
    """Score loans/applicants. df_raw must hold the raw origination fields."""
    art = load_model()
    df = add_features(df_raw)
    raw = art["pipeline"].predict_proba(df[art["features"]])[:, 1]
    pd_ = art["calibrator"].transform(raw)
    out = pd.DataFrame({
        "applicant_id": df.get("loan_ref", pd.Series([f"APP{i + 1:05d}" for i in range(len(df))],
                                                     index=df.index)),
        "loan_amnt": df["loan_amnt"], "annual_inc": df["annual_inc"], "dti": df["dti"],
        "probability_of_default": np.round(pd_, 4),
        "risk_category": risk_band(pd_, art["thresholds"]),
    }, index=df.index)
    if np.isnan(pd_).any() or ((pd_ < 0) | (pd_ > 1)).any():
        raise ValueError("Invalid probability produced")
    if explain:
        contrib = contributions(art["pipeline"], art["explainer"], df[art["features"]], art["features"])
        ups, downs = [], []
        for idx in df.index:
            ups.append(top_factors(contrib.loc[idx], df.loc[idx], k, increasing=True))
            downs.append(top_factors(contrib.loc[idx], df.loc[idx], k, increasing=False))
        out["main_risk_indicators"] = ["; ".join(f"{f['label']} = {f['value']}" for f in u) for u in ups]
        out["main_mitigating_factors"] = ["; ".join(f"{f['label']} = {f['value']}" for f in d) for d in downs]
        out["_risk_factors"] = ups
        out["_mitigants"] = downs
    return out


def explain_text(row: pd.Series, thresholds: dict) -> str:
    p = row["probability_of_default"]
    ups = ", ".join(f["label"].lower() for f in row["_risk_factors"]) or "none stand out"
    downs = ", ".join(f["label"].lower() for f in row["_mitigants"]) or "none stand out"
    return (f"Estimated probability of default is {p:.1%}, which places the application in the "
            f"{row['risk_category']} band (Low < {thresholds['low_upper']:.1%} <= Medium < "
            f"{thresholds['high_lower']:.1%} <= High). Factors raising the estimate: {ups}. "
            f"Factors lowering it: {downs}. {DISCLAIMER}")


def write_assessments():
    df = pd.read_parquet(CLEAN_FILE)
    _, _, test = temporal_split(df)
    scored = score(test, explain=True)
    scored.insert(1, "issue_d", test["issue_d"].dt.date)
    scored["actual_default"] = test[TARGET].values
    cols = [c for c in scored.columns if not c.startswith("_")]
    path = REPORTS_DIR / "applicant_assessment_test.csv"
    scored[cols].to_csv(path, index=False)

    # Portfolio-wide scores (no SHAP) for SQL / dashboard. Train-period scores are
    # in-sample and flagged as such.
    allp = score(df, explain=False)
    allp["split"] = np.where(df["issue_d"] <= "2010-12-31", "train",
                             np.where(df["issue_d"] <= "2011-06-30", "validation", "test"))
    allp.to_parquet(DATA_PROCESSED / "scored_loans.parquet", index=False)
    return path


if __name__ == "__main__":
    print(write_assessments())
