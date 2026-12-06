# Model validation report

**Scope.** Probability-of-default (PD) model for unsecured consumer instalment loans, built on LendingClub loans issued 2007–2011. Out-of-time test window: loans issued **Jul–Dec 2011** (12,493 loans, 15.60 % default), which the model never saw in training, tuning or calibration. Source of all figures: `reports/metrics.json`, `reports/model_comparison.csv`.

## 1. Discrimination and calibration (test window)

| Model | ROC-AUC | 95 % CI | PR-AUC | KS | Gini | Brier | ECE |
|---|---|---|---|---|---|---|---|
| Logistic Regression (baseline) | 0.700 | 0.689–0.715 | 0.296 | 0.297 | 0.401 | 0.122 | 0.011 |
| Decision Tree | 0.677 | 0.664–0.690 | 0.260 | 0.268 | 0.354 | 0.125 | 0.012 |
| Random Forest | 0.700 | 0.688–0.714 | 0.300 | 0.295 | 0.400 | 0.123 | 0.014 |
| **XGBoost (champion)** | **0.703** | 0.690–0.717 | **0.306** | 0.294 | 0.406 | **0.122** | 0.011 |

*No-skill PR-AUC is the base rate, 0.156. ECE = expected calibration error over 10 quantile bins. CIs come from 500 bootstrap resamples of the test set.*

**Reading.**
* XGBoost, random forest and logistic regression are effectively tied. The paired bootstrap difference between XGBoost and logistic regression is −0.001 to +0.006 AUC, which includes zero, and random forest vs logistic regression is −0.005 to +0.003. Only the decision tree is clearly worse (−0.031 to −0.016).
* XGBoost won under the pre-set rule (validation AUC 0.7038 vs 0.6988, just over the 0.005 parsimony margin). Logistic regression is an equally defensible production choice, and its coefficients are easier to explain to a regulator. The deciding factor should be governance preference, not accuracy.
* Validation and test AUCs are close (XGBoost 0.704 vs 0.703), so the model held up across the six-month time shift.
* After Platt scaling all models are well calibrated (ECE ≈ 1 %). On the reliability diagram (`figures/22_calibration.png`) the predicted deciles sit on the diagonal from about 3 % to 35 % PD.
* An AUC of about 0.70 is typical for this public file without FICO scores, which LendingClub removed from this version.

## 2. Classification at decision thresholds

Thresholds are fixed on validation, then applied to test.

| Champion cut-off | Flagged share | Precision | Recall | F1 | Accuracy | TP | FP | FN | TN |
|---|---|---|---|---|---|---|---|---|---|
| Review: PD ≥ 15.06 % (Medium + High) | 40.9 % | 0.250 | 0.655 | 0.362 | 0.640 | 1,276 | 3,827 | 673 | 6,717 |
| F1-optimal: PD ≥ 17.74 % | 31.2 % | 0.277 | 0.554 | 0.369 | 0.705 | 1,080 | 2,820 | 869 | 7,724 |
| High risk: PD ≥ 29.64 % | 7.5 % | 0.383 | 0.185 | 0.249 | 0.826 | 360 | 580 | 1,589 | 9,964 |

Accuracy is not a useful selection criterion here. Predicting "repays" for every applicant scores 84.4 % accuracy and catches no defaults.

### The false-positive / false-negative trade-off

* A **false negative** (a defaulter approved) costs on average about **43 %** of the funded amount (the training-window loss given default).
* A **false positive** (a good borrower declined or delayed) costs the forgone return, about **18 %** of the amount over the loan's life, plus customer friction.
* A missed default therefore costs about 2.4× as much as a wrongly flagged good loan. That favours catching defaults (recall) over avoiding false alarms (precision), up to the break-even PD. Above the break-even, the expected loss on an approval is negative; below it, declining gives up expected profit. This is why the bands are used for **routing** (approve / review / decline-or-restructure) rather than for a single accept/reject cut.

## 3. Risk-band validation

| Band | Window | Loans | Share | Mean predicted PD | Observed default | Share of all defaults |
|---|---|---|---|---|---|---|
| Low | validation | 5,466 | 59.2 % | 8.5 % | 8.4 % | 34.2 % |
| Medium | validation | 3,116 | 33.8 % | 20.8 % | 21.2 % | 49.0 % |
| High | validation | 646 | 7.0 % | 36.3 % | 35.0 % | 16.8 % |
| Low | **test** | 7,390 | 59.2 % | 8.7 % | 9.1 % | 34.5 % |
| Medium | **test** | 4,163 | 33.3 % | 20.8 % | 22.0 % | 47.0 % |
| High | **test** | 940 | 7.5 % | 35.8 % | 38.3 % | 18.5 % |

* The bands rank risk monotonically in both windows, and the test High band defaults at 2.5× the test portfolio rate (38.3 % vs 15.6 %).
* The test window ran slightly worse than predicted (15.6 % observed vs 14.6 % in validation), and Medium and High under-predict by 1–3 points. Monitoring should watch for this drift, and the calibration should be refreshed on recent vintages.
* The Low band still holds about a third of defaults. With AUC ≈ 0.70 the model separates risk, but it cannot isolate defaulters on its own.

## 4. Sensitivity: value added beyond LendingClub's own grade

| Variant (test window) | ROC-AUC |
|---|---|
| Sub-grade rank alone | 0.672 |
| Interest rate alone | 0.673 |
| Logistic regression without grade/sub-grade/interest rate | 0.690 |
| XGBoost without grade/sub-grade/interest rate | 0.695 |
| XGBoost champion (all features) | 0.703 |

Borrower data alone (income, ratios, inquiries, utilisation, term, purpose) beats LendingClub's grade as a single ranker, and adding the grade and price lifts AUC by about 0.008. The two carry largely overlapping information.

## 5. Explainability (SHAP, mean |contribution| on 3,000 test loans)

The top drivers are interest rate (0.36), credit inquiries in the last 6 months (0.18), annual income (0.15), loan term (0.14), loan purpose (0.11), revolving utilisation (0.11), grade (0.10) and loan-to-income (0.10). All of these are origination-time attributes, and their directions match the univariate analysis.

## 6. Technical checks performed

| Check | Result |
|---|---|
| Target leakage | Post-origination fields excluded and enforced by `assert_no_leakage`; unit-tested |
| Temporal ordering | Train < validation < test by issue date; unit-tested |
| Fit-on-train only | Imputers, winsoriser, scaler and encoders fitted on training data; unit-tested |
| Class imbalance | 15.1 % positives; handled via tuned class weights, PR-AUC/KS, calibration and business thresholds |
| Missing/invalid predictions | 0 NaN, all PDs in [0, 1] on all 42,535 loans; unit-tested |
| Artefact loading | `models/credit_risk_model.joblib` reloads and reproduces the test AUC to 1e-3; unit-tested |
| Reproducibility | Two full pipeline runs gave identical `metrics.json` |
| Monotonic sanity | A riskier synthetic applicant scores higher than a safer one; unit-tested |

## 7. Limitations

1. **Accepted-loans-only (reject inference).** The model only sees applicants LendingClub approved, so it may be unreliable for applicants outside that policy (for example DTI > 30 %).
2. **Old vintages.** 2007–2011 includes the financial crisis and an early-stage platform. Relationships may have shifted and need re-estimating on recent data.
3. **No FICO or bureau score** in this version of the file, which is the main reason AUC is moderate.
4. **Dependence on LendingClub's grade and price.** The strongest feature is LendingClub's own price. A lender without that grade would rely on the borrower-only variant (AUC 0.695).
5. **Break-even simplification.** The High-risk threshold uses average portfolio returns and losses, not loan-level pricing, funding costs or time value.
6. **Outcome window.** Charge-off is the only default definition available; 90+ days past due, the usual regulatory definition, cannot be reconstructed.
