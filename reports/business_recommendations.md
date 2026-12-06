### Borrower segments that need closer assessment
| Segment | Observed default rate | Portfolio: 15.1 % |
|---|---|---|
| Model **High Risk** band (test window) | **38.3 %** | 7.5 % of applicants, 18.5 % of defaults |
| Small-business purpose | 27.7 % | 1,992 loans |
| 6–9 credit inquiries in 6 months | 31–39 % | 686 loans; 3 inquiries already 20.8 % |
| Grades F–G | 32.0–33.8 % | price rises, but realised return falls after grade E |
| 60-month term | 23.2 % | vs 12.3 % for 36-month |
| 60-month term + 3+ inquiries + utilisation > 80 % | 34.5 % | vs 9.7 % with none of these signs |

### Variables associated with higher default risk
Interest rate / grade, recent credit inquiries, lower income, 60-month term, loan purpose, high revolving utilisation, high loan-to-income and installment-to-income, and public derogatory records. These are the top drivers in the SHAP analysis and in the univariate default rates.

**These are statistical associations, not causes.** For example, *verified* income shows higher default (16.6 % vs 14.2 %) because LendingClub chose to verify applicants it already saw as riskier. Verification does not cause default.

### Potential underwriting improvements
1. **Route by band instead of accept/reject.** Fast-track Low (59 % of applicants, 9.1 % default), send Medium to full underwriting, and send High to senior review with restructuring offers.
2. **Restructure before declining.** For High-risk applicants, test a 36-month term or a smaller amount: both term and loan-to-income are among the largest risk drivers.
3. **Use affordability triggers.** Verify income and expenses when installment-to-income exceeds 10 % (the top quintile defaults at 19.7 %).
4. **Use a separate process for small-business loans**, with business cash-flow assessment.
5. **Give specific adverse-action reasons** using each applicant's top SHAP factors.

### Areas requiring additional monitoring
* **Calibration drift.** The 2011 H2 test window defaulted about 1 point above validation; the Medium and High bands under-predicted by 1–3 points.
* **Population stability.** Track the band mix and feature distributions (income, term mix, inquiries) monthly.
* **Fairness.** Run disparate-impact testing before any real use; the data has no protected-group labels.
* **Overrides.** Log every credit-officer override of the band suggestion and its outcome.

*Decision-support only. Figures come from historical LendingClub data (2007–2011) and do not describe any institution's current portfolio.*
