# Methodology

This document describes how the data was sourced, cleaned and modelled. Every number quoted here is produced by the code in `src/` and stored in `reports/metrics.json`, `reports/eda_summary.json` or `reports/sql_results.md`.

## 1. Data source

| Item | Detail |
|---|---|
| Dataset | LendingClub "LoanStats3a": all loans issued June 2007 to December 2011 |
| Original publisher | LendingClub Corporation (formerly at `resources.lendingclub.com`, since withdrawn from public download) |
| Copy used | Unmodified mirror in the public code repository for O'Reilly's *Hands-On Unsupervised Learning Using Python* (A. Patel): `github.com/aapatel09/handson-unsupervised-learning/datasets/lending_club_data/` |
| Integrity | MD5 `76c7879a91501dba47970338c5a6e3a4`, checked by `src/data_loader.py` and by a unit test |
| Size | 42,542 rows × 145 columns, of which 42,535 are loans and 7 are LendingClub's summary/footer rows |
| Data dictionary | `LCDataDictionary.xlsx` (LendingClub), from the same mirror |
| Licence / terms | LendingClub released this loan data publicly to investors and the public, under its website terms of use. It has no open-data licence. This project uses it for non-commercial education and research. The raw file is **not** redistributed in this repository; `python -m src.data_loader --download` fetches it. |

**Why this dataset.** The brief preferred LendingClub. Kaggle, Hugging Face, the UCI archive and LendingClub's own site could not be reached from the build environment (Kaggle also needs a login), while this GitHub mirror could. Its structure (column set, the "Does not meet the credit policy" statuses, and the funded-amount footer lines) matches LendingClub's official export. The German Credit data (1,000 rows, anonymised codes) and Home Credit (needs a Kaggle login) were the fallbacks and were not needed.

**Authenticity checks performed.** The 145-column header matches the LendingClub data dictionary. Grade, sub-grade and interest rate are consistent (the median interest rate rises at every step from grade A, 7.49 %, to grade G, 20.48 %). Issue dates run from Jun-2007 to Dec-2011. The footer reports "Total amount funded in policy code 1: 460,296,150", the platform's figure for funded amounts.

**Known gaps in this file.** LendingClub removed `id`, `member_id` and FICO score ranges from this later version of the export. All columns introduced after 2012 (for example `all_util` and `mths_since_recent_inq`) are empty because they were not collected for these loans. A row index `loan_ref` (`LC000001`…) is created as the applicant ID.

## 2. Target definition

* `default = 1` when `loan_status` is **Charged Off**. LendingClub charges off a loan once it is 120+ days past due with no reasonable expectation of recovery.
* `default = 0` when `loan_status` is **Fully Paid**.
* 2,749 loans carry the prefix *"Does not meet the credit policy. Status: …"*. They were funded under LendingClub's earlier credit policy, and the suffix gives their outcome, so they are kept. The policy flag is not used as a predictor because it is encoded inside the outcome field.
* Every loan in the file has reached a final state, so no loan is right-censored ("Current").
* Result: 42,535 loans, 6,431 defaults, a **15.12 %** default rate.

## 3. Cleaning (`src/preprocessing.py`)

| Issue | Treatment |
|---|---|
| 7 footer / summary rows | Dropped (no `loan_status`) |
| Duplicates | Checked on the full origination record + issue date + status; **0 found** (the file has no loan ID, so an exact-record check is used) |
| Percent strings (`int_rate`, `revol_util`) | Parsed to floats |
| `term` "36 months" | Integer months |
| `emp_length` "10+ years", "< 1 year" | 10 and 0; "n/a" left missing (2.6 %) |
| Two-digit years in `earliest_cr_line` | Dates parsed into the future are moved back 100 years |
| `home_ownership` = NONE (8 loans) | Merged into OTHER |
| Invalid records | Loans with zero amount or non-positive income are removed (none found) |

### Target-leakage control

Only fields known when the application is decided are allowed as predictors. The following were removed because they are recorded **after** origination: `funded_amnt_inv`, `out_prncp*`, `total_pymnt*`, `total_rec_*`, `recoveries`, `collection_recovery_fee`, `last_pymnt_*`, `next_pymnt_d`, `last_credit_pull_d`, `pymnt_plan`, `hardship_*`, `debt_settlement_*`, `settlement_*` and `loan_status`. `assert_no_leakage()` enforces this in training, and `tests/test_data.py` checks it.

Two post-origination cash-flow fields (`funded_amnt` → `post_funded_amnt` and `total_pymnt` → `post_total_pymnt`) are kept, under a `post_` prefix that the leakage guard rejects. They are used only to measure portfolio economics on the training window (section 6), never as features.

### Fairness and governance exclusions

`zip_code` and `addr_state` are excluded because geography can stand in for race or ethnicity, which creates redlining risk under ECOA/Regulation B and the Fair Housing Act. `emp_title`, `desc` and `title` are excluded as unvalidated free text (`emp_title` has 30,658 distinct values). The file contains no age, sex, race or marital status. Constant columns (`policy_code`, `initial_list_status`, `application_type`, `disbursement_method`) and near-constant ones (`acc_now_delinq`, `delinq_amnt`, `tax_liens`, `collections_12_mths_ex_med`, `chargeoff_within_12_mths`) are dropped.

## 4. Feature engineering (`src/feature_engineering.py`)

| Feature | Definition | Business interpretation |
|---|---|---|
| `loan_to_income` | loan_amnt / annual_inc | Size of the request relative to earning power |
| `installment_to_income` | installment / (annual_inc/12) | Share of gross monthly income the new payment takes |
| `dti_incl_new_loan` | (dti/100 × monthly income + installment) / monthly income × 100 | Debt burden after taking this loan (the DTI field excludes it) |
| `revol_bal_to_income` | revol_bal / annual_inc | Revolving debt carried relative to income |
| `credit_history_years` | issue_d − earliest_cr_line | Length of the credit track record |
| `ever_delinquent` | any delinquency on file (`mths_since_last_delinq` present or `delinq_2yrs` > 0) | Past repayment problems |
| `recent_delinquency` | last delinquency ≤ 24 months ago | Recent repayment problems weigh more |
| `has_public_record` | pub_rec > 0 or bankruptcy > 0 | Derogatory public record (judgment, bankruptcy) |
| `utilization_band` | revol_util: <30 / 30–60 / 60–80 / >80 % | Credit utilisation category; high use signals stretched liquidity |
| `emp_stability` | emp_length: ≤1 new, 2–5 established, 6–9 stable, 10+ long tenure, unknown | Employment stability category |
| `open_to_total_acc` | open_acc / total_acc | Share of credit lines still open |
| `emp_length_missing` | employment length not stated | Often self-employed or unverifiable employment |
| `monthly_income`, `monthly_debt`, `income_group` | helper variables | Used for ratios and EDA only, not as separate model inputs |

**How missing values are handled.** `mths_since_last_delinq` (63 % missing) and `mths_since_last_record` (91 % missing) are missing because no event occurred, so they enter the model as flags, not as imputed numbers. The remaining numeric gaps (below 4 %) use median imputation and categorical gaps use mode imputation, both fitted on training data only.

**Outliers.** Income runs up to $6M and revolving balances are similarly heavy-tailed. Every numeric input is winsorised at the 0.5th and 99.5th percentiles of the **training** window (the `Winsorizer` transformer). Records are not deleted, because extreme but genuine applicants must still be scorable.

**Encoding and scaling.** Categoricals are one-hot encoded, with levels below 20 training observations grouped and unseen levels ignored. Numerics are standardised, which matters for logistic regression and does no harm to tree models.

## 5. Validation design

LendingClub's portfolio changed quickly: volume grew about 9x from 2008 to 2011, and the 2007–08 vintages defaulted far more often. A random split would mix the eras and overstate performance, so the evaluation is **out-of-time**:

| Window | Issue dates | Loans | Default rate | Used for |
|---|---|---|---|---|
| Train | Jun-2007 – Dec-2010 | 20,814 | 15.06 % | Fitting models, imputers, winsorisation bounds |
| Validation | Jan-2011 – Jun-2011 | 9,228 | 14.61 % | Hyper-parameter selection, calibration, thresholds |
| Test | Jul-2011 – Dec-2011 | 12,493 | 15.60 % | Final, untouched evaluation |

## 6. Models (`src/train.py`)

Logistic regression is the baseline, followed by a decision tree, a random forest and XGBoost. Each family is tuned with a small grid (listed in `SEARCH` in `train.py`; its 50 trials, plus 30 more for the sensitivity runs, are in `reports/tuning_results.csv`) and judged by validation ROC-AUC.

**Class imbalance (15 % positives).** The class weight (`class_weight` / `scale_pos_weight`) is a tuned hyper-parameter. The evaluation uses PR-AUC and KS as well as accuracy. Every model's output is then re-calibrated, and the decision thresholds come from validation and business economics, not 0.5. SMOTE-style oversampling was not used because it distorts predicted probabilities, and in credit risk the PD level matters for pricing and provisioning.

**Calibration.** Each model's score is passed through Platt scaling (a logistic regression on the logit of the score) fitted on the validation window. This corrects the inflation caused by class weighting and makes the PDs interpretable.

**Champion rule.** The highest validation ROC-AUC wins. A simpler model is preferred if it is within 0.005 AUC (parsimony, for explainability in credit decisions). XGBoost (validation AUC 0.7038) beat logistic regression (0.6988) by just over the margin. On the test set the two are statistically indistinguishable (see `model_validation.md`).

**Metrics.** Accuracy, precision, recall, F1, ROC-AUC, PR-AUC, KS (max TPR − FPR), Gini (2·AUC − 1), Brier score and expected calibration error (10 quantile bins), plus confusion matrices. The classification metrics use each model's F1-maximising threshold found on validation.

## 7. Risk bands

| Band | Rule | Rationale |
|---|---|---|
| Low Risk | PD < 15.06 % | Below the average training-period borrower |
| Medium Risk | 15.06 % ≤ PD < 29.64 % | Above-average risk but expected to be profitable at historical economics |
| High Risk | PD ≥ 29.64 % | Above break-even: expected loss exceeds expected return |

The break-even PD comes from training-window cash flows. Repaid loans returned on average **18.15 %** of the funded amount over their life, and charged-off loans lost on average **43.08 %**. Expected value is zero when p·0.4308 = (1−p)·0.1815, which gives p\* = 0.1815 / (0.1815 + 0.4308) = **0.2964**. The thresholds were fixed before the test set was examined. The bands are checked on validation and test for monotonic observed default rates and agreement between predicted and observed PD.

Caveat: the break-even uses portfolio averages, not loan-specific prices or a time value of money, and ignores servicing costs and capital. It is a transparent starting point, not a pricing model.

## 8. Explainability

SHAP values (`shap.TreeExplainer` for tree models, `shap.LinearExplainer` for logistic regression) are computed on the model's log-odds scale. One-hot columns are summed back to their original business feature. Global importance is the mean |SHAP| over 3,000 test loans. For each applicant, the three features that raise PD most and the three that lower it most are reported. Platt scaling is monotone, so the direction of each contribution carries through to the calibrated PD.

## 9. Reproducibility

`random_state = 42` everywhere. Running `python run_project.py` twice produced an identical `metrics.json` (verified). Software versions are pinned in `requirements.txt`.
