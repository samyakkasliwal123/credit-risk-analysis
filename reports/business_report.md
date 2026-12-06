# Credit Risk Assessment: LendingClub Consumer Loans 2007–2011

*Prepared for: Credit Risk Management Committee (simulated)*
*Scope: historical analysis and a decision-support PD model. This is not a production deployment, and no claim is made about impact on any institution's actual losses or profit.*

---

## 1. Executive summary

* **Portfolio.** 42,535 unsecured 36- and 60-month consumer loans totalling **$471.7M**, issued Jun-2007 to Dec-2011. **15.12 %** were charged off ($76.1M of original principal).
* **Who defaults.** Default risk concentrates in loans with high interest rates / low grades, 60-month terms, small-business purpose, many recent credit inquiries, high revolving utilisation, public derogatory records, and low income relative to the loan. No single factor dominates: the strongest univariate rank correlation (interest rate) is only 0.20.
* **Model.** An XGBoost PD model, validated on later loans it never saw (Jul–Dec 2011), reaches **ROC-AUC 0.703, KS 0.29, Gini 0.41**, with well-calibrated probabilities (calibration error ≈ 1 %). A logistic-regression scorecard is statistically equivalent (AUC 0.700).
* **Segmentation.** On the test window the model sorts applicants into **Low (59 % of loans, 9.1 % default)**, **Medium (33 %, 22.0 %)** and **High (7.5 %, 38.3 %)** risk bands. The High-risk cut-off is the break-even PD (29.6 %) at which historical loss on a default outweighs historical return on a repaid loan.
* **Recommendation.** Use the model as a **routing tool**: fast-track Low, send Medium to standard underwriting with affordability checks, and send High to senior review with restructuring options (shorter term, smaller amount). Every decision stays with a credit officer.

## 2. Dataset

LendingClub's public loan export `LoanStats3a.csv` (42,542 rows × 145 columns; 42,535 loans). Every loan has a final outcome. The fields used are those known at application: loan terms, the borrower's stated income and employment, and credit-bureau attributes at origination. FICO scores, loan IDs and geography (excluded on purpose) are not used. Full provenance and licensing are in `methodology.md`.

## 3. Methodology (summary)

1. Leakage-safe cleaning: only origination-time fields; payment, recovery and settlement fields removed.
2. 13 engineered affordability and credit-behaviour features (loan-to-income, installment-to-income, DTI including the new loan, credit-history length, delinquency and public-record flags, utilisation and employment bands, and more).
3. Out-of-time validation: train 2007–2010, tune and calibrate on 2011 H1, test on 2011 H2.
4. Four model families compared; probabilities calibrated; thresholds set from validation data and historical economics.
5. SHAP explanations for every applicant.

## 4. Key borrower risk indicators

All rates below are observed default rates over the full 2007–2011 portfolio (base rate 15.1 %). They are **associations, not causal effects**: many of these attributes overlap (lower grades get higher rates and more often choose 60-month terms).

### 4.1 Which borrowers are more likely to default?

| Indicator | Lower-risk segment | Higher-risk segment |
|---|---|---|
| LendingClub grade | A: 6.0 % | F: 32.0 %, G: 33.8 % |
| Interest rate | < 8 %: 5.4 % | ≥ 20 %: 34.2 % |
| Term | 36 months: 12.3 % | 60 months: 23.2 % |
| Purpose | Major purchase 10.6 %, car 10.7 %, wedding 10.9 %, credit card 11.3 % | Small business 27.7 %, educational 20.8 % |
| Credit inquiries (6 months) | 0: 12.0 % | 3: 20.8 %; 5: 27.2 %; 6: 31.3 % |
| Revolving utilisation | < 30 %: 11.0 % | > 80 %: 20.6 % |
| Public record / bankruptcy | none: 14.6 % | any: 23.7 % |
| Past delinquency on file | none: 14.1 % | any: 16.8 % |
| Income verification | Not verified: 14.2 % | Verified: 16.6 %* |

\* Verified income shows *higher* default. LendingClub verified income selectively, for applicants it already considered riskier. This is a textbook case of an association that should not be read causally.

**Risk layering** (SQL query `q9`). Counting three warning signs (60-month term, 3+ inquiries, utilisation > 80 %): no sign 9.7 %, one sign 19.4 %, two signs 28.0 %, all three 34.5 %. The risk compounds.

### 4.2 How does income influence repayment capability?

| Annual income | < 30k | 30–50k | 50–75k | 75–100k | 100–150k | 150k+ |
|---|---|---|---|---|---|---|
| Default rate | 19.2 % | 16.9 % | 14.8 % | 12.6 % | 11.3 % | 12.5 % |

Default falls steadily with income up to $150k, then flattens. Affordability ratios separate risk better than income alone:

* **Installment-to-income**, bottom to top quintile: 12.5 % → 13.2 % → 14.3 % → 16.0 % → **19.7 %**
* **Loan-to-income**, bottom to top quintile: 12.4 % → 12.4 % → 13.7 % → 16.0 % → **21.3 %**
* Median income was $60,000 for repaid loans vs $53,000 for defaults. Median installment-to-income was 5.6 % vs 6.5 %.

Repayment capacity is about the payment *relative to* income, not income by itself.

### 4.3 Does a higher loan amount increase default probability?

Partly. Default stays between 12.5 % and 15.2 % for loans up to about $12k, then rises to 15.8 % around $15k, 17.1 % around $20k and **19.5 % around $25k** (median of the top decile). Larger loans are more often 60-month, lower-grade and higher loan-to-income, and in the multivariate model the loan amount itself carries little weight (SHAP rank 12) once loan-to-income and term are included. **The size of the loan relative to income matters more than the size itself.**

### 4.4 Debt-to-income

Default rises from about 12–13 % in the lowest DTI deciles to about 17 % in the highest. The gradient is modest because LendingClub capped DTI below 30 %, so the riskiest range was never approved.

### 4.5 Which variables are the strongest predictors?

Global SHAP importance (champion model, test loans): **interest rate**, **credit inquiries (6 months)**, **annual income**, **loan term**, **loan purpose**, **revolving utilisation**, **LendingClub grade**, **loan-to-income**, revolving balance-to-income and length of credit history. Employment length, home ownership and past delinquency contribute little.

## 5. Model comparison

| Model (test, Jul–Dec 2011) | ROC-AUC | PR-AUC | KS | Brier |
|---|---|---|---|---|
| Logistic Regression | 0.700 | 0.296 | 0.297 | 0.122 |
| Decision Tree | 0.677 | 0.260 | 0.268 | 0.125 |
| Random Forest | 0.700 | 0.300 | 0.295 | 0.123 |
| **XGBoost** | **0.703** | **0.306** | 0.294 | **0.122** |

The three strongest models are within statistical noise of each other (bootstrap CIs overlap; the XGBoost − LR difference CI is −0.001 to +0.006). The models were selected on ROC-AUC and calibration, not accuracy.

## 6. Model validation

* The out-of-time AUC (0.703) matches the validation AUC (0.704): no sign of overfitting or decay over six months.
* Calibrated PDs match observed default by decile (ECE 1.1 %). The test window ran about 1 point worse than validation, so the bands should be monitored.
* Leakage, reproducibility, artefact loading and prediction validity are tested automatically (16 tests). See `model_validation.md`.

## 7. Risk segmentation

| Band | PD rule | Test loans | Share | Observed default | Share of defaults | Avg loan |
|---|---|---|---|---|---|---|
| Low | < 15.06 % | 7,390 | 59.2 % | 9.1 % | 34.5 % | $10,774 |
| Medium | 15.06–29.64 % | 4,163 | 33.3 % | 22.0 % | 47.0 % | $14,813 |
| High | ≥ 29.64 % | 940 | 7.5 % | 38.3 % | 18.5 % | $17,655 |

**How the thresholds were set.** Low is below the average training-period borrower. High is above the PD at which the average loss on a default (43.1 % of principal) outweighs the average lifetime return on a repaid loan (18.2 %). Both cut-offs come from 2007–2010 data, not from the test results.

## 8. Business implications

1. **Pricing compensates only up to a point.** Realised lifetime return (total cash received ÷ funded amount − 1, not annualised) rises from 6.9 % in grade A to 13.9 % in grade E, then falls to 13.0 % (F) and 11.8 % (G) while defaults keep rising. At the bottom grades, extra interest no longer pays for extra losses.
2. **Term is a major risk lever.** 60-month loans default at nearly twice the 36-month rate. Steering High-risk applicants toward shorter terms or smaller amounts addresses both term and loan-to-income risk.
3. **Recent credit-seeking is the strongest borrower-behaviour signal.** Borrowers with six to nine inquiries in six months defaulted at 31–39 %.
4. **Small-business loans need a different process.** Their 27.7 % default rate reflects business cash-flow risk that personal-loan underwriting does not measure.
5. **The model adds most value at the edges.** It concentrates 18.5 % of defaults into 7.5 % of applicants (High) and clears 59 % of applicants with a 9.1 % default rate (Low).

## 9. Underwriting recommendations

| Band | Suggested handling (decision support) |
|---|---|
| Low | Standard automated checks (identity, fraud, document verification); faster turnaround |
| Medium | Full underwriting with an affordability check; verify income where installment-to-income > 10 %; consider a shorter term for loans over $15k |
| High | Senior credit officer review; offer a restructured loan (36-month term, lower amount) before a decline; document reasons using the SHAP factors; never decline automatically |

Additional controls:
* Add policy rules or overlays for 6 or more inquiries in 6 months, utilisation > 80 % combined with a 60-month term, and small-business purpose.
* Track adverse-action reasons from the SHAP top factors so declined applicants receive specific reasons (an ECOA/Reg B requirement in the U.S.).
* Monitor monthly: band mix (population stability index), observed vs predicted default by band, and the AUC of matured loans.

## 10. Fairness and regulatory considerations

* No protected characteristics (race, sex, age, marital status, religion, national origin) are in the data, and geography (`zip_code`, `addr_state`) was excluded deliberately because it can act as a proxy for them.
* Remaining features such as income, employment length and home ownership can still correlate with protected groups. Before any real use, a **disparate-impact test** would be needed. This dataset contains no group labels, so it could not be run here.
* Model risk management (SR 11-7 style) would require independent validation, documentation, ongoing monitoring and override tracking. This project supplies the documentation and validation evidence, but it is not a substitute for that process.
* The model is a **decision-support tool**. Final credit decisions and adverse-action notices remain the responsibility of qualified staff.

## 11. Model limitations

1. Trained on **approved** applicants only, with no reject inference.
2. Vintages from 2007–2011, including the financial crisis, may not represent today's borrowers.
3. **No FICO or bureau score** in this version of the data, which caps achievable AUC around 0.70.
4. The strongest feature is LendingClub's own price/grade. Without it, AUC is 0.695.
5. The break-even threshold uses portfolio averages and ignores funding cost, servicing and time value.
6. Default means charge-off; a 90-days-past-due definition cannot be reconstructed.

## 12. Potential improvements

* Add bureau scores and trended credit data, or a richer public dataset (later LendingClub vintages, Home Credit) where access allows.
* Reject inference and through-the-door population analysis.
* Loan-level profitability: price-adjusted break-even and expected-loss = PD × LGD × EAD with an LGD model.
* Survival / time-to-default modelling, which also handles still-active loans.
* Monotonic constraints on XGBoost, or a WOE-binned scorecard, to strengthen regulatory explainability.
* Fairness testing with proxy methods (for example BISG) where legally permissible.
