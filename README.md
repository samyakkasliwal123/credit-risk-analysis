# Credit Risk Analysis & Loan Default Prediction

An end-to-end credit risk workflow on **42,535 real LendingClub consumer loans (2007–2011)**. It covers data validation, exploratory analysis, leakage-safe feature engineering, four out-of-time validated probability-of-default (PD) models, calibrated risk bands, SHAP explanations, a SQL analysis layer and a five-section Streamlit dashboard.

> **Decision support only.** The model estimates historical statistical associations. It is not a lending authority and is not deployed in production.

![Dashboard: borrower risk analysis](reports/screenshots/section_2.png)

## Business problem

A lender must decide which applicants to approve, at what terms, and how much scrutiny each one needs. This project answers:

1. Which borrowers are more likely to default?
2. Which characteristics are associated with higher default risk?
3. How does income affect repayment capability?
4. Does a larger loan raise default probability?
5. Which variables predict default most strongly?
6. Can applicants be classified into Low, Medium and High risk?
7. How can a lender use this in underwriting?

The answers, with numbers, are in [`reports/business_report.md`](reports/business_report.md).

## Dataset

| | |
|---|---|
| Source | LendingClub `LoanStats3a.csv` (loans issued Jun-2007 to Dec-2011) and `LCDataDictionary.xlsx` |
| Retrieved from | Public mirror in [aapatel09/handson-unsupervised-learning](https://github.com/aapatel09/handson-unsupervised-learning/tree/master/datasets/lending_club_data). LendingClub no longer hosts the download. |
| Integrity | MD5 `76c7879a91501dba47970338c5a6e3a4` (verified in code and tests) |
| Size | 42,535 loans, 145 raw columns; 6,431 charged off (**15.12 %**) |
| Target | `Charged Off` = 1, `Fully Paid` = 0 (all loans have a final outcome) |
| Terms | Data published by LendingClub Corporation under its website terms; used here for non-commercial education. The raw file is **not** committed to this repository. |

## Results (out-of-time test: loans issued Jul–Dec 2011, n = 12,493)

| Model | ROC-AUC | PR-AUC | KS | Brier | Recall @ F1 cut-off | Precision @ F1 cut-off |
|---|---|---|---|---|---|---|
| Logistic Regression (baseline) | 0.700 | 0.296 | 0.297 | 0.122 | 0.591 | 0.270 |
| Decision Tree | 0.677 | 0.260 | 0.268 | 0.125 | 0.581 | 0.253 |
| Random Forest | 0.700 | 0.300 | 0.295 | 0.123 | 0.628 | 0.254 |
| **XGBoost (champion)** | **0.703** | **0.306** | 0.294 | **0.122** | 0.554 | 0.277 |

* The three best models are statistically tied (bootstrap 95 % CI of XGBoost − LR AUC: −0.001 to +0.006). Validation AUC 0.704 matches test AUC 0.703.
* Calibrated PDs: expected calibration error is 1.1 %.
* AUC ≈ 0.70 is in line with this public file, which has no FICO scores.

**Risk bands (test window)**

| Band | PD rule | Share of loans | Observed default | Share of defaults |
|---|---|---|---|---|
| Low | < 15.06 % (training average) | 59.2 % | 9.1 % | 34.5 % |
| Medium | 15.06–29.64 % | 33.3 % | 22.0 % | 47.0 % |
| High | ≥ 29.64 % (break-even PD) | 7.5 % | 38.3 % | 18.5 % |

The break-even PD comes from training-period cash flows: repaid loans returned 18.2 % over their life, and defaulted loans lost 43.1 % of principal.

**Key findings** (associations, not causal effects)
* Default rises from 6.0 % (grade A) to 33.8 % (grade G), and from 5.4 % (rate < 8 %) to 34.2 % (rate ≥ 20 %).
* 60-month loans default at 23.2 % vs 12.3 % for 36-month loans. Small-business loans default at 27.7 %.
* Default falls from 19.2 % (income < $30k) to 11.3 % ($100–150k). Installment-to-income separates risk better: 12.5 % in the bottom quintile vs 19.7 % in the top.
* Borrowers with 0 inquiries in 6 months defaulted at 12.0 %; with 6 inquiries, 31.3 %. Utilisation above 80 % gives 20.6 %, vs 11.0 % below 30 %.
* Top SHAP drivers: interest rate, recent inquiries, income, term, purpose, revolving utilisation, grade, loan-to-income.

## Methodology

* **Leakage control.** Only origination-time fields are used. All payment, recovery, settlement and "last_*" fields are removed and blocked by a guard function and unit tests.
* **Fairness.** Geography (`zip_code`, `addr_state`) and free text are excluded. The data has no protected attributes.
* **Features.** 13 engineered features: loan-to-income, installment-to-income, DTI including the new loan, credit-history length, delinquency and public-record flags, and utilisation and employment-stability bands, among others.
* **Validation.** Out-of-time: train 2007–2010, tune and calibrate on 2011 H1, test on 2011 H2.
* **Imbalance.** Class weights are tuned as a hyper-parameter. Models are judged on PR-AUC and KS, re-calibrated with Platt scaling, and use business thresholds instead of 0.5.
* **Explainability.** SHAP TreeExplainer / LinearExplainer, aggregated back to business features, with the top risk-raising and risk-lowering factors given for each applicant.

**How each component works, with diagrams:** [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)

Details: [`methodology.md`](reports/methodology.md) · [`model_validation.md`](reports/model_validation.md) · [`business_report.md`](reports/business_report.md) · [`sql_results.md`](reports/sql_results.md)

## Repository structure

```
credit-risk-analysis/
├── data/raw/                 # LoanStats3a.csv + data dictionary (downloaded, git-ignored)
├── data/processed/           # cleaned parquet, scored loans, SQLite DB (generated)
├── notebooks/                # 01 exploration · 02 preprocessing · 03 model development (executed)
├── src/
│   ├── config.py             # paths, split dates, dataset provenance
│   ├── data_loader.py        # download + checksum + schema verification
│   ├── preprocessing.py      # cleaning, target, leakage list, temporal split
│   ├── feature_engineering.py# derived features + sklearn preprocessing pipeline
│   ├── eda.py                # EDA figures + eda_summary.json
│   ├── train.py              # tuning, calibration, comparison, thresholds, artefacts
│   ├── evaluate.py           # metrics (KS, ECE, bootstrap), plots, Platt calibrator
│   ├── explainability.py     # SHAP aggregation and per-applicant factors
│   ├── prediction.py         # scoring API + applicant assessment output
│   └── sql_analysis.py       # builds SQLite DB and runs sql/credit_analysis.sql
├── sql/credit_analysis.sql   # 9 documented business queries
├── dashboard/app.py          # Streamlit dashboard (5 sections)
├── models/                   # credit_risk_model.joblib + per-model artefacts (generated)
├── reports/                  # reports, figures/, screenshots/, metrics, applicant assessments
├── docs/                     # ARCHITECTURE.md + diagrams (Mermaid sources and PNGs)
├── tests/                    # pytest suite (16 tests)
├── run_project.py            # one-command pipeline
├── PROJECT_LOG.md · TODO.md · RESUME.md · INTERVIEW_PREP.md
└── requirements.txt
```

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m src.data_loader --download                   # ~29 MB, checksum-verified
python run_project.py                                  # ~2 min: train, EDA, scoring, SQL
pytest -q                                              # 16 tests
streamlit run dashboard/app.py                         # http://localhost:8501
```

## Dashboard

| Section | Content |
|---|---|
| 1. Executive Overview | Loans, volume, default rate, averages, high-risk share, vintage trend |
| 2. Borrower Risk Analysis | Band distribution; default by income, employment length, purpose, grade |
| 3. Model Performance | Comparison table, ROC/PR/calibration, confusion matrices, SHAP importance, grade sensitivity |
| 4. Individual Assessment | Form with only the model's inputs → PD, band, top factors, written explanation |
| 5. Business Recommendations | Segments, drivers, underwriting actions, monitoring |

Screenshots: [`reports/screenshots/`](reports/screenshots/).

## Technology

Python 3.13 · pandas · NumPy · Matplotlib · Seaborn · scikit-learn · XGBoost · SHAP · SQLite · Streamlit (Altair charts) · Jupyter · pytest · Git

## Limitations and future work

* Trained on approved loans only (no reject inference). Vintages from 2007–2011 include the financial crisis.
* No FICO or bureau score in this file version, which caps AUC around 0.70.
* LendingClub's own grade and price are the strongest inputs. Without them, AUC is 0.695.
* The break-even threshold uses portfolio-average economics, not loan-level pricing or the time value of money.
* No fairness test was possible: the data has no group labels. A disparate-impact analysis is required before any real use.
* Next steps: an LGD/EAD model for expected loss, survival modelling, a monotonic-constrained XGBoost or WOE scorecard, PSI monitoring, and recent vintages.
