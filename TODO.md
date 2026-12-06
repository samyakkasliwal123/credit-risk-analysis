# TODO / remaining work

## Not done (needs a decision or a resource)
- [ ] Publish to GitHub: waiting for the owner's explicit permission (repo name and visibility).
- [ ] Fairness / disparate-impact test: the dataset has no protected-group labels; it would need proxy methods (e.g. BISG) where legally allowed.
- [ ] Add FICO/bureau data: removed from this public file version; would need a licensed source.

## Possible improvements
- [ ] LGD and EAD models for loan-level expected loss (PD × LGD × EAD) and price-adjusted break-even.
- [ ] Reject inference / through-the-door population analysis.
- [ ] Survival (time-to-default) model.
- [ ] Monotonic constraints in XGBoost, or a WOE-binned scorecard, for regulatory explainability.
- [ ] Population stability index (PSI) monitoring page in the dashboard.
- [ ] Re-estimate on later LendingClub vintages (2012–2018) if an accessible copy is found.
- [ ] CI workflow (GitHub Actions) running `pytest` on push.
