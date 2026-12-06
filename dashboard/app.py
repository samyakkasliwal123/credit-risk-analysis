"""Credit Risk Dashboard (Streamlit).

Run from the project root:   streamlit run dashboard/app.py
Requires `python run_project.py` to have produced data/processed and models/.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import CLEAN_FILE, DATA_PROCESSED, FIGURES_DIR, REPORTS_DIR  # noqa: E402
from src.prediction import (DISCLAIMER, applicants_to_frame, explain_text, load_model,  # noqa: E402
                            score)

BLUE, ORANGE = "#257de0", "#f47230"
st.set_page_config(page_title="Credit Risk Dashboard", page_icon=None, layout="wide")


@st.cache_data
def load_data():
    loans = pd.read_parquet(CLEAN_FILE)
    scored = pd.read_parquet(DATA_PROCESSED / "scored_loans.parquet")
    loans = loans.merge(scored.rename(columns={"applicant_id": "loan_ref"})[
        ["loan_ref", "probability_of_default", "risk_category", "split"]], on="loan_ref")
    metrics = json.loads((REPORTS_DIR / "metrics.json").read_text())
    comparison = pd.read_csv(REPORTS_DIR / "model_comparison.csv")
    importance = pd.read_csv(REPORTS_DIR / "feature_importance.csv", index_col=0)
    return loans, metrics, comparison, importance


@st.cache_resource
def model():
    return load_model()


loans, metrics, comparison, importance = load_data()
art = model()
TH = art["thresholds"]

st.sidebar.title("Credit Risk Dashboard")
section = st.sidebar.radio("Section", [
    "1. Executive Overview", "2. Borrower Risk Analysis", "3. Model Performance",
    "4. Individual Borrower Assessment", "5. Business Recommendations"])
st.sidebar.caption("Data: LendingClub loans issued Jun-2007 to Dec-2011 (public LoanStats3a file). "
                   f"Champion model: {metrics['champion']} with Platt calibration.")
st.sidebar.info(DISCLAIMER)


def rate_chart(df, col, title, sort=None, min_n=50):
    t = (df.groupby(col, observed=True)["default"].agg(loans="size", default_rate="mean")
         .reset_index())
    t = t[t["loans"] >= min_n]
    t[col] = t[col].astype(str)
    base = alt.Chart(t).encode(
        x=alt.X(f"{col}:N", sort=sort or "-y", title=None),
        y=alt.Y("default_rate:Q", axis=alt.Axis(format="%"), title="Default rate"),
        tooltip=[col, alt.Tooltip("loans:Q", format=","), alt.Tooltip("default_rate:Q", format=".1%")])
    bars = base.mark_bar(color=BLUE, cornerRadiusTopLeft=4, cornerRadiusTopRight=4, size=28)
    rule = alt.Chart(pd.DataFrame({"y": [df["default"].mean()]})).mark_rule(
        color=ORANGE, strokeDash=[6, 4], size=2).encode(y="y:Q")
    return (bars + rule).properties(title=title, height=300)


# ---------------------------------------------------------------------------
if section.startswith("1"):
    st.header("Executive Overview")
    test = loans[loans["split"] == "test"]
    c = st.columns(3)
    c[0].metric("Total loans analysed", f"{len(loans):,}")
    c[1].metric("Total loan amount", f"${loans['loan_amnt'].sum() / 1e6:,.1f}M")
    c[2].metric("Overall default rate", f"{loans['default'].mean():.2%}")
    c = st.columns(3)
    c[0].metric("Average loan amount", f"${loans['loan_amnt'].mean():,.0f}")
    c[1].metric("Average interest rate", f"{loans['int_rate'].mean():.2f}%")
    c[2].metric("High-risk borrowers (out-of-time test window)",
                f"{(test['risk_category'] == 'High Risk').mean():.1%}")
    st.caption("High-risk share uses the 12,493 loans issued Jul-Dec 2011, which the model never saw "
               "during training or calibration.")
    q = loans.groupby(loans["issue_d"].dt.to_period("Q").astype(str)).agg(
        loans=("default", "size"), default_rate=("default", "mean")).reset_index()
    left, right = st.columns(2)
    left.altair_chart(alt.Chart(q).mark_bar(color=BLUE).encode(
        x=alt.X("issue_d:N", title="Issue quarter"), y=alt.Y("loans:Q", title="Loans issued"),
        tooltip=["issue_d", "loans"]).properties(title="Origination volume", height=280),
        width="stretch")
    right.altair_chart(alt.Chart(q).mark_line(color=BLUE, point=True, strokeWidth=2).encode(
        x=alt.X("issue_d:N", title="Issue quarter"),
        y=alt.Y("default_rate:Q", axis=alt.Axis(format="%"), title="Default rate"),
        tooltip=["issue_d", alt.Tooltip("default_rate:Q", format=".1%")]).properties(
        title="Default rate by issue quarter", height=280), width="stretch")

# ---------------------------------------------------------------------------
elif section.startswith("2"):
    st.header("Borrower Risk Analysis")
    test = loans[loans["split"] == "test"]
    bands = (test.groupby("risk_category").agg(loans=("default", "size"),
                                               observed_default_rate=("default", "mean"),
                                               mean_predicted_pd=("probability_of_default", "mean"))
             .reindex(["Low Risk", "Medium Risk", "High Risk"]).reset_index())
    left, right = st.columns([1, 1])
    left.altair_chart(alt.Chart(bands).mark_bar(color=BLUE, size=40).encode(
        x=alt.X("risk_category:N", sort=None, title=None), y=alt.Y("loans:Q", title="Loans"),
        tooltip=["risk_category", "loans"]).properties(
        title="Risk distribution (test window, Jul-Dec 2011)", height=300), width="stretch")
    right.dataframe(bands.style.format({"observed_default_rate": "{:.1%}", "mean_predicted_pd": "{:.1%}",
                                        "loans": "{:,}"}), hide_index=True, width="stretch")
    right.caption(f"Bands: Low < {TH['low_upper']:.1%} (training-period average default rate) <= Medium "
                  f"< {TH['high_lower']:.1%} (break-even PD) <= High.")
    loans = loans.copy()
    loans["income_group"] = pd.cut(loans["annual_inc"], [0, 30e3, 50e3, 75e3, 100e3, 150e3, 1e12],
                                   labels=["<30k", "30-50k", "50-75k", "75-100k", "100-150k", "150k+"])
    loans["emp_length_years"] = loans["emp_length"].map(
        lambda v: "unknown" if pd.isna(v) else ("10+" if v == 10 else ("<1" if v == 0 else str(int(v)))))
    a, b = st.columns(2)
    a.altair_chart(rate_chart(loans, "income_group", "Default rate by income",
                              sort=["<30k", "30-50k", "50-75k", "75-100k", "100-150k", "150k+"]),
                   width="stretch")
    b.altair_chart(rate_chart(loans, "emp_length_years", "Default rate by employment length (years)",
                              sort=["<1", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10+", "unknown"]),
                   width="stretch")
    a, b = st.columns(2)
    a.altair_chart(rate_chart(loans, "purpose", "Default rate by loan purpose"), width="stretch")
    b.altair_chart(rate_chart(loans, "grade", "Default rate by credit grade", sort=list("ABCDEFG")),
                   width="stretch")
    st.caption("Orange dashed line = portfolio default rate. These are observed associations, not causal effects.")

# ---------------------------------------------------------------------------
elif section.startswith("3"):
    st.header("Model Performance (out-of-time test: loans issued Jul-Dec 2011)")
    t = comparison[comparison["split"] == "test"].set_index("model")
    show = t[["roc_auc", "pr_auc", "ks", "brier", "ece", "threshold", "accuracy", "precision",
              "recall", "f1"]]
    st.dataframe(show.style.format("{:.3f}").highlight_max(subset=["roc_auc", "pr_auc", "ks", "f1"],
                                                            color="#d6e6fa"), width="stretch")
    st.caption("Threshold = F1-maximising cut-off chosen on the 2011 H1 validation window. Accuracy is "
               "shown for completeness only: predicting 'no default' for everyone would score 84.4%.")
    c = st.columns(3)
    c[0].image(str(FIGURES_DIR / "20_roc_curves.png"), caption="ROC curves")
    c[1].image(str(FIGURES_DIR / "21_pr_curves.png"), caption="Precision-recall")
    c[2].image(str(FIGURES_DIR / "22_calibration.png"), caption="Calibration")
    c = st.columns(3)
    c[0].image(str(FIGURES_DIR / "23_confusion_f1.png"))
    c[1].image(str(FIGURES_DIR / "24_confusion_high_risk.png"))
    c[2].image(str(FIGURES_DIR / "25_confusion_review.png"))
    imp = importance.head(15).reset_index().rename(columns={"index": "feature"})
    imp.columns = ["feature", "mean_abs_shap"]
    st.altair_chart(alt.Chart(imp).mark_bar(color=BLUE).encode(
        y=alt.Y("feature:N", sort="-x", title=None), x=alt.X("mean_abs_shap:Q", title="Mean |SHAP| (log-odds)"),
        tooltip=["feature", alt.Tooltip("mean_abs_shap:Q", format=".3f")]).properties(
        title=f"Global feature importance - {metrics['champion']}", height=420), width="stretch")
    s = metrics["sensitivity_without_lc_pricing"]
    st.subheader("How much does the model add beyond LendingClub's own grade?")
    st.dataframe(pd.DataFrame(s).T, width="stretch")

# ---------------------------------------------------------------------------
elif section.startswith("4"):
    st.header("Individual Borrower Assessment")
    st.caption("Only fields the model uses are collected. Protected characteristics (age, sex, race, "
               "marital status) and geography are not inputs.")
    grades = [f"{g}{i}" for g in "ABCDEFG" for i in range(1, 6)]
    with st.form("applicant"):
        c = st.columns(3)
        loan_amnt = c[0].number_input("Requested loan amount (USD)", 500, 35000, 12000, 500)
        term = c[0].selectbox("Term (months)", [36, 60])
        sub_grade = c[0].selectbox("LendingClub sub-grade", grades, index=7)
        int_rate = c[0].number_input("Offered interest rate (%)", 5.0, 25.0, 12.5, 0.1)
        purpose = c[0].selectbox("Loan purpose", sorted(loans["purpose"].unique()), index=2)
        annual_inc = c[1].number_input("Annual income (USD)", 4000, 2_000_000, 60000, 1000)
        emp = c[1].selectbox("Employment length (years)", ["<1", "1", "2", "3", "4", "5", "6", "7",
                                                           "8", "9", "10+", "Not stated"], index=4)
        home = c[1].selectbox("Home ownership", ["RENT", "MORTGAGE", "OWN", "OTHER"])
        verif = c[1].selectbox("Income verification", ["Not Verified", "Source Verified", "Verified"])
        dti = c[1].number_input("Debt-to-income ratio, excl. this loan (%)", 0.0, 30.0, 13.0, 0.1)
        hist = c[2].number_input("Years since first credit line", 0.5, 60.0, 12.0, 0.5)
        inq = c[2].number_input("Credit inquiries (last 6 months)", 0, 30, 1)
        delinq = c[2].number_input("30+ day delinquencies (last 2 years)", 0, 15, 0)
        last_delinq = c[2].number_input("Months since last delinquency (0 = never)", 0, 150, 0)
        revol_bal = c[2].number_input("Revolving balance (USD)", 0, 500_000, 12000, 500)
        revol_util = c[2].number_input("Revolving utilisation (%)", 0.0, 120.0, 50.0, 0.5)
        c2 = st.columns(4)
        open_acc = c2[0].number_input("Open credit lines", 1, 50, 9)
        total_acc = c2[1].number_input("Total credit lines", 1, 100, 22)
        pub_rec = c2[2].number_input("Public derogatory records", 0, 5, 0)
        bankrupt = c2[3].number_input("Bankruptcies on file", 0, 3, 0)
        submitted = st.form_submit_button("Assess applicant")
    if submitted:
        emp_map = {"<1": 0, "10+": 10, "Not stated": None}
        rec = dict(loan_amnt=float(loan_amnt), term=int(term), int_rate=float(int_rate),
                   grade=sub_grade[0], sub_grade=sub_grade, annual_inc=float(annual_inc),
                   emp_length=emp_map.get(emp, None if emp == "Not stated" else float(emp)),
                   home_ownership=home, verification_status=verif, purpose=purpose, dti=float(dti),
                   delinq_2yrs=float(delinq), inq_last_6mths=float(inq),
                   mths_since_last_delinq=(float(last_delinq) if last_delinq > 0 else None),
                   open_acc=float(open_acc), total_acc=float(max(total_acc, open_acc)),
                   pub_rec=float(pub_rec), pub_rec_bankruptcies=float(bankrupt),
                   revol_bal=float(revol_bal), revol_util=float(revol_util), credit_history_years=float(hist))
        r = score(applicants_to_frame([rec])).iloc[0]
        c = st.columns(3)
        c[0].metric("Estimated probability of default", f"{r['probability_of_default']:.1%}")
        c[1].metric("Risk category", r["risk_category"])
        c[2].metric("Portfolio average (training period)", f"{TH['low_upper']:.1%}")
        a, b = st.columns(2)
        a.subheader("Factors raising the estimate")
        a.table(pd.DataFrame(r["_risk_factors"]).astype({"value": str})[["label", "value", "contribution"]]
                if r["_risk_factors"] else pd.DataFrame({"label": ["none"]}))
        b.subheader("Factors lowering the estimate")
        b.table(pd.DataFrame(r["_mitigants"]).astype({"value": str})[["label", "value", "contribution"]]
                if r["_mitigants"] else pd.DataFrame({"label": ["none"]}))
        st.caption("Contribution = SHAP value on the log-odds scale relative to an average training applicant.")
        st.subheader("Model-generated assessment")
        st.write(explain_text(r, TH))

# ---------------------------------------------------------------------------
else:
    st.header("Business Recommendations")
    st.warning("All findings are statistical associations in historical LendingClub data (2007-2011). "
               "They do not establish that any borrower attribute causes default.")
    md = (REPORTS_DIR / "business_recommendations.md")
    st.markdown(md.read_text() if md.exists() else "Run `python run_project.py` to generate.")
