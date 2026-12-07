# Project log

| # | Task | Outcome |
|---|---|---|
| 1 | Environment inspection | Python 3.13, 4 CPUs, 15 GB RAM. Installed scikit-learn, XGBoost, LightGBM, SHAP, Streamlit, Jupyter. |
| 2 | Dataset research | Kaggle, Hugging Face, UCI and lendingclub.com were blocked by the sandbox network policy (Kaggle also needs a login). GitHub raw content was reachable. |
| 3 | Dataset acquisition | Downloaded the original LendingClub `LoanStats3a.csv` (29.2 MB) and `LCDataDictionary.xlsx` from the public O'Reilly book repo mirror. Rejected the CRAN `creditmodel::lendingclub` sample (31,766 rows, pre-processed 2018 subset) as not raw. |
| 4 | Validation | 42,542 rows / 145 cols; 7 footer rows; 42,535 loans; header matches dictionary; MD5 recorded; FICO and id columns absent in this file version (documented). |
| 5 | Cleaning | Target defined (Charged Off = 1); 2,749 "does not meet credit policy" loans kept; 0 duplicates; leakage list and fairness exclusions defined. |
| 6 | EDA | 12 figures + `eda_summary.json`; interpretations in notebook 01 and the business report. |
| 7 | Features | 13 engineered features; winsorisation, imputation and encoding fitted on train only. |
| 8 | Modelling | LR, DT, RF, XGBoost; 50 tuning trials on the out-of-time validation window; Platt calibration; champion XGBoost (test AUC 0.703). |
| 9 | Bug found by guard | Feature originally named `post_loan_dti` tripped the `post_` leakage guard: renamed to `dti_incl_new_loan`. |
| 10 | Bug fixed | Calibrator pickled from `__main__` could not be loaded: moved `PlattCalibrator` into `src/evaluate.py`. |
| 11 | Risk bands | Low < 15.06 % (train base rate), High ≥ 29.64 % (break-even PD from train cash flows); monotone on validation and test. |
| 12 | Explainability | SHAP aggregated to business features; per-applicant top factors; applicant assessment CSV for the test window. |
| 13 | SQL | SQLite DB (`loans`, `predictions`), 9 queries, results in `reports/sql_results.md`. |
| 14 | Dashboard | 5-section Streamlit app; tested with `streamlit.testing.AppTest` and a live headless run; screenshots captured. Fixed deprecated `use_container_width` and an Arrow mixed-type table. |
| 15 | Tests | 16 pytest tests passing (data, leakage, split, preprocessing, training reproducibility, artefact load, prediction validity, SQL, dashboard). Fixed None-valued numeric inputs. |
| 16 | Reproducibility | Two full `run_project.py` runs gave an identical `metrics.json`; added bootstrap AUC CIs. |
| 17 | Documentation | README, methodology, model validation, business report, recommendations, resume text. |
| 18 | Git | Committed locally; pushed to github.com/samyakkasliwal123/credit-risk-analysis on 2026-12-07 with the owner's permission. |
