# Concepts to understand for interviews

## Credit risk and finance
- **PD, LGD, EAD, Expected Loss** (EL = PD × LGD × EAD). This project models PD; LGD was measured at portfolio level (43 %).
- **Charge-off vs default definitions** (120+ days past due at LendingClub; 90+ DPD under Basel).
- **Risk-based pricing**: why interest rate and grade predict default, and why higher rates stop compensating at grades F–G.
- **Break-even PD**: p* = gain / (gain + loss), and its limits (no time value, funding cost or servicing).
- **Affordability metrics**: DTI, installment-to-income, loan-to-income, revolving utilisation.
- **Adverse selection** (60-month terms, selective income verification) and **association vs causation**.
- **Reject inference** and the accepted-loans-only bias.
- **Vintage analysis** and economic-cycle effects (2007–08 vintages).
- **Fair lending**: ECOA / Regulation B, disparate treatment vs disparate impact, redlining and geographic proxies, adverse-action reasons.
- **Model risk management** (SR 11-7): documentation, independent validation, monitoring, overrides.
- **Basel IRB** basics: why calibrated PDs matter for capital and provisioning (IFRS 9 / CECL).

## Data science and ML
- **Target leakage** and point-in-time features; how post-origination fields leak.
- **Out-of-time validation** vs random or stratified splits; concept and population drift.
- **Class imbalance**: why accuracy misleads; class weights vs SMOTE; threshold moving.
- **Metrics**: ROC-AUC, Gini = 2·AUC − 1, **KS statistic**, PR-AUC vs base rate, precision/recall/F1, confusion matrix, Brier score, calibration curves and ECE.
- **Probability calibration**: Platt scaling vs isotonic; why class weighting distorts PDs.
- **Bootstrap confidence intervals** and paired model comparison.
- **Logistic regression** (log-odds, regularisation C), **decision trees**, **random forests** (bagging), **gradient boosting / XGBoost** (depth, learning rate, min_child_weight, scale_pos_weight).
- **SHAP values**: additive attributions, TreeExplainer vs LinearExplainer, global vs local explanations.
- **Preprocessing pipelines**: fit on train only; imputation, winsorisation, one-hot encoding, scaling.
- **Population Stability Index (PSI)** for monitoring.
- **SQL**: aggregation with CASE bucketing, joins, HAVING, window functions for vintage curves.
- **Reproducibility**: seeds, pinned versions, artefact versioning, tests.
