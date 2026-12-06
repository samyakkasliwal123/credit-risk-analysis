"""Exploratory data analysis: figures + a JSON of every number quoted in the reports."""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import FIGURES_DIR, REPORTS_DIR, TARGET

# Palette (validated reference categorical slots, light mode)
BLUE, ORANGE, AQUA, GRAY, TEXT = "#257de0", "#f47230", "#00b894", "#9c9c9c", "#191919"


def set_style():
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update({
        "axes.edgecolor": "#cccccc", "grid.color": "#ececec", "axes.titleweight": "bold",
        "axes.titlesize": 12, "axes.labelcolor": TEXT, "text.color": TEXT,
        "figure.dpi": 110, "savefig.bbox": "tight", "axes.spines.top": False,
        "axes.spines.right": False,
    })


def default_rate_table(df: pd.DataFrame, col: str, min_n: int = 1) -> pd.DataFrame:
    t = (df.groupby(col, observed=True)[TARGET]
         .agg(loans="size", defaults="sum", default_rate="mean").reset_index())
    t = t[t["loans"] >= min_n]
    t["default_rate"] = t["default_rate"].round(4)
    return t


def _rate_bar(ax, t, col, title, overall, order=None, horizontal=False):
    if order is not None:
        t = t.set_index(col).loc[[o for o in order if o in set(t[col])]].reset_index()
    labels = t[col].astype(str)
    vals = t["default_rate"] * 100
    if horizontal:
        ax.barh(labels, vals, color=BLUE, height=0.6)
        ax.axvline(overall * 100, color=ORANGE, lw=2, ls="--", label=f"Portfolio {overall:.1%}")
        ax.set_xlabel("Default rate (%)")
        for y, (v, n) in enumerate(zip(vals, t["loans"])):
            ax.text(v + 0.3, y, f"{v:.1f}%  (n={n:,})", va="center", fontsize=8, color=TEXT)
        ax.invert_yaxis()
    else:
        ax.bar(labels, vals, color=BLUE, width=0.6)
        ax.axhline(overall * 100, color=ORANGE, lw=2, ls="--", label=f"Portfolio {overall:.1%}")
        ax.set_ylabel("Default rate (%)")
        for x, v in enumerate(vals):
            ax.text(x, v + 0.4, f"{v:.1f}%", ha="center", fontsize=8, color=TEXT)
    ax.set_title(title)
    ax.legend(loc="best", frameon=False)


def run_eda(df: pd.DataFrame, out_dir=FIGURES_DIR) -> dict:
    """df: cleaned + feature-engineered loans (all periods)."""
    set_style()
    out_dir.mkdir(parents=True, exist_ok=True)
    overall = df[TARGET].mean()
    s: dict = {"n_loans": int(len(df)), "n_defaults": int(df[TARGET].sum()),
               "default_rate": round(float(overall), 4),
               "total_loan_amount": float(df["loan_amnt"].sum()),
               "avg_loan_amount": round(float(df["loan_amnt"].mean()), 2),
               "avg_int_rate": round(float(df["int_rate"].mean()), 3),
               "issue_date_min": str(df["issue_d"].min().date()),
               "issue_date_max": str(df["issue_d"].max().date())}

    # 1. Target distribution
    fig, ax = plt.subplots(figsize=(5, 3.5))
    counts = df[TARGET].value_counts().sort_index()
    ax.bar(["Fully paid (0)", "Charged off (1)"], counts.values, color=[BLUE, ORANGE], width=0.55)
    for i, v in enumerate(counts.values):
        ax.text(i, v + 300, f"{v:,}\n({v / len(df):.1%})", ha="center", fontsize=9)
    ax.set_title("Loan outcome distribution"); ax.set_ylabel("Loans")
    ax.set_ylim(0, counts.max() * 1.18)
    fig.savefig(out_dir / "01_target_distribution.png"); plt.close(fig)

    # 2. Grade
    g = default_rate_table(df, "grade")
    s["by_grade"] = g.to_dict("records")
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    _rate_bar(ax, g, "grade", "Default rate by LendingClub grade", overall)
    fig.savefig(out_dir / "02_default_by_grade.png"); plt.close(fig)

    # 3. Income group
    inc = default_rate_table(df, "income_group")
    s["by_income_group"] = inc.astype({"income_group": str}).to_dict("records")
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    _rate_bar(ax, inc.astype({"income_group": str}), "income_group",
              "Default rate by annual income group", overall)
    ax.set_xlabel("Annual income (USD)")
    fig.savefig(out_dir / "03_default_by_income.png"); plt.close(fig)

    # 4. Purpose
    pur = default_rate_table(df, "purpose").sort_values("default_rate", ascending=False)
    s["by_purpose"] = pur.to_dict("records")
    fig, ax = plt.subplots(figsize=(7.5, 5))
    _rate_bar(ax, pur, "purpose", "Default rate by loan purpose", overall, horizontal=True)
    fig.savefig(out_dir / "04_default_by_purpose.png"); plt.close(fig)

    # 5. Interest rate band
    df = df.copy()
    df["int_rate_band"] = pd.cut(df["int_rate"], [0, 8, 10, 12, 14, 16, 18, 20, 30],
                                 labels=["<8%", "8-10%", "10-12%", "12-14%", "14-16%",
                                         "16-18%", "18-20%", "20%+"])
    ir = default_rate_table(df, "int_rate_band").astype({"int_rate_band": str})
    s["by_int_rate_band"] = ir.to_dict("records")
    fig, ax = plt.subplots(figsize=(7, 3.8))
    _rate_bar(ax, ir, "int_rate_band", "Default rate by interest rate", overall)
    ax.set_xlabel("Interest rate")
    fig.savefig(out_dir / "05_default_by_int_rate.png"); plt.close(fig)

    # 6. Loan amount (deciles) and 7. DTI (bins): binned empirical default probability
    for fname, col, bins, label in [
        ("06_loan_amount_vs_default.png", "loan_amnt", 10, "Loan amount (USD, decile midpoint)"),
        ("07_dti_vs_default.png", "dti", 10, "Debt-to-income ratio (%, decile midpoint)"),
    ]:
        q = pd.qcut(df[col], bins, duplicates="drop")
        t = df.groupby(q, observed=True).agg(mid=(col, "median"), rate=(TARGET, "mean"),
                                             n=(TARGET, "size"))
        se = np.sqrt(t["rate"] * (1 - t["rate"]) / t["n"])
        fig, ax = plt.subplots(figsize=(6.5, 3.8))
        ax.fill_between(t["mid"], (t["rate"] - 1.96 * se) * 100, (t["rate"] + 1.96 * se) * 100,
                        color=BLUE, alpha=0.15, lw=0, label="95% CI")
        ax.plot(t["mid"], t["rate"] * 100, color=BLUE, lw=2, marker="o", ms=6, label="Observed")
        ax.axhline(overall * 100, color=ORANGE, lw=2, ls="--", label=f"Portfolio {overall:.1%}")
        ax.set_xlabel(label); ax.set_ylabel("Default rate (%)")
        ax.set_title(f"{col}: empirical default probability by decile")
        ax.legend(frameon=False)
        fig.savefig(out_dir / fname); plt.close(fig)
        s[f"by_{col}_decile"] = [{"median": float(m), "default_rate": round(float(r), 4),
                                  "loans": int(n)} for m, r, n in zip(t["mid"], t["rate"], t["n"])]

    # 8. Correlation heatmap (numeric origination features + target)
    num_cols = ["loan_amnt", "term", "int_rate", "installment", "annual_inc", "dti",
                "emp_length", "delinq_2yrs", "inq_last_6mths", "open_acc", "pub_rec",
                "revol_bal", "revol_util", "total_acc", "credit_history_years",
                "loan_to_income", "installment_to_income", TARGET]
    corr = df[num_cols].corr(method="spearman")
    s["spearman_with_default"] = corr[TARGET].drop(TARGET).round(4).sort_values(
        key=np.abs, ascending=False).to_dict()
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr, cmap="RdBu_r", center=0, vmin=-1, vmax=1, annot=True, fmt=".2f",
                annot_kws={"size": 7}, cbar_kws={"label": "Spearman correlation"}, ax=ax,
                linewidths=0.5, linecolor="white")
    ax.set_title("Spearman correlation: origination features and default")
    fig.savefig(out_dir / "08_correlation_heatmap.png"); plt.close(fig)

    # 9. Missing values
    raw_cols = ["mths_since_last_record", "mths_since_last_delinq", "pub_rec_bankruptcies",
                "emp_length", "revol_util", "inq_last_6mths", "earliest_cr_line", "pub_rec",
                "annual_inc", "dti", "loan_amnt"]
    miss = df[raw_cols].isna().mean().mul(100).sort_values()
    s["missing_pct"] = miss.round(2).to_dict()
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.barh(miss.index, miss.values, color=BLUE, height=0.6)
    for y, v in enumerate(miss.values):
        ax.text(v + 1, y, f"{v:.2f}%", va="center", fontsize=8)
    ax.set_xlabel("% of loans missing"); ax.set_title("Missing values in origination fields")
    ax.set_xlim(0, 105)
    fig.savefig(out_dir / "09_missing_values.png"); plt.close(fig)

    # 10. Employment length, home ownership, term, verification, time trend
    for col in ["emp_length", "home_ownership", "term", "verification_status", "emp_stability",
                "utilization_band", "ever_delinquent", "has_public_record", "inq_last_6mths"]:
        s[f"by_{col}"] = default_rate_table(df, col).astype({col: str}).to_dict("records")

    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
    el = default_rate_table(df, "emp_length").astype({"emp_length": str})
    el["emp_length"] = el["emp_length"].str.replace(".0", "", regex=False)
    _rate_bar(axes[0], el, "emp_length", "By employment length (years)", overall)
    ho = default_rate_table(df, "home_ownership", min_n=100)
    _rate_bar(axes[1], ho, "home_ownership", "By home ownership", overall)
    tm = default_rate_table(df, "term").astype({"term": str})
    _rate_bar(axes[2], tm, "term", "By term (months)", overall)
    fig.savefig(out_dir / "10_default_by_borrower_attributes.png"); plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
    ub = default_rate_table(df, "utilization_band")
    _rate_bar(axes[0], ub, "utilization_band", "By revolving utilisation",
              overall, order=["low", "moderate", "high", "very_high", "unknown"])
    iq = df.assign(inq=df["inq_last_6mths"].clip(upper=4).map(
        lambda v: "4+" if v == 4 else (str(int(v)) if pd.notna(v) else "NA")))
    _rate_bar(axes[1], default_rate_table(iq, "inq", min_n=50), "inq",
              "By credit inquiries (last 6 months)", overall)
    pr = default_rate_table(df, "has_public_record").astype({"has_public_record": str})
    pr["has_public_record"] = pr["has_public_record"].map({"0": "No", "1": "Yes"})
    _rate_bar(axes[2], pr, "has_public_record", "By public derogatory record", overall)
    fig.savefig(out_dir / "11_default_by_credit_attributes.png"); plt.close(fig)

    trend = df.groupby(df["issue_d"].dt.to_period("Q")).agg(
        loans=(TARGET, "size"), default_rate=(TARGET, "mean"))
    s["by_issue_quarter"] = {str(k): {"loans": int(v.loans), "default_rate": round(float(v.default_rate), 4)}
                             for k, v in trend.iterrows()}
    fig, axes = plt.subplots(2, 1, figsize=(9, 5.5), sharex=True)
    x = trend.index.astype(str)
    axes[0].bar(x, trend["loans"], color=BLUE, width=0.6); axes[0].set_ylabel("Loans issued")
    axes[0].set_title("Origination volume and default rate by issue quarter")
    axes[1].plot(x, trend["default_rate"] * 100, color=BLUE, lw=2, marker="o", ms=6)
    axes[1].axhline(overall * 100, color=ORANGE, lw=2, ls="--", label=f"Portfolio {overall:.1%}")
    axes[1].set_ylabel("Default rate (%)"); axes[1].legend(frameon=False)
    plt.setp(axes[1].get_xticklabels(), rotation=60, fontsize=8)
    fig.savefig(out_dir / "12_trend_by_quarter.png"); plt.close(fig)

    # Income vs repayment capacity: installment burden by outcome
    s["median_by_outcome"] = df.groupby(TARGET)[
        ["annual_inc", "loan_amnt", "dti", "int_rate", "installment_to_income", "loan_to_income",
         "revol_util", "credit_history_years"]].median().round(4).to_dict("index")
    s["installment_to_income_quintiles"] = default_rate_table(
        df.assign(iti_q=pd.qcut(df["installment_to_income"], 5)), "iti_q").astype(
        {"iti_q": str}).to_dict("records")
    s["loan_to_income_quintiles"] = default_rate_table(
        df.assign(lti_q=pd.qcut(df["loan_to_income"], 5)), "lti_q").astype(
        {"lti_q": str}).to_dict("records")

    # Realised lifetime return by grade (portfolio outcome analysis using
    # post-origination cash flows; never used as a model input).
    if {"post_total_pymnt", "post_funded_amnt"} <= set(df.columns):
        r = df.assign(ret=df["post_total_pymnt"] / df["post_funded_amnt"] - 1)
        s["realised_return_by_grade"] = (r.groupby("grade").agg(
            loans=("ret", "size"), default_rate=(TARGET, "mean"), avg_int_rate=("int_rate", "mean"),
            avg_lifetime_return=("ret", "mean")).round(4).reset_index().to_dict("records"))
        s["realised_return_by_term"] = (r.groupby("term").agg(
            default_rate=(TARGET, "mean"), avg_lifetime_return=("ret", "mean")).round(4)
            .reset_index().to_dict("records"))

    REPORTS_DIR.mkdir(exist_ok=True)
    with open(REPORTS_DIR / "eda_summary.json", "w") as fh:
        json.dump(s, fh, indent=2, default=str)
    return s
