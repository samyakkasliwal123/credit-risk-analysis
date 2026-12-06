# Resume-ready project description

**Credit Risk Analysis & Loan Default Prediction System** | Python, scikit-learn, XGBoost, SHAP, SQL, Streamlit

- Built an end-to-end probability-of-default pipeline on 42,535 real LendingClub loans (2007–2011, $471.7M originated, 15.1% default rate), with checksum-verified data ingestion, leakage-safe origination-only features and 13 engineered affordability ratios.
- Compared logistic regression, decision tree, random forest and XGBoost under out-of-time validation (train 2007–10, test Jul–Dec 2011). The calibrated XGBoost model reached test ROC-AUC 0.703, KS 0.29, Gini 0.41 and 1.1% calibration error; bootstrap CIs showed it statistically tied with the logistic baseline.
- Designed Low/Medium/High risk bands from validation data and a break-even PD (29.6%) derived from historical loss-given-default (43%) and repaid-loan return (18%). On unseen loans the High band (7.5% of applicants) defaulted at 38.3%, vs 9.1% in the Low band (59%).
- Delivered SHAP per-applicant explanations, 9 documented SQLite business queries, a five-section Streamlit decision-support dashboard, 3 executed notebooks and a 16-test pytest suite covering leakage, reproducibility and artefact loading.
