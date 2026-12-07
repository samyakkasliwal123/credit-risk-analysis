# How the project works: component by component

This guide explains what each part of the project does, in what order, and why. Diagram sources live in `docs/diagrams/*.mmd` (Mermaid) and are rendered to PNG next to them.

---

## 1. The big picture

![System overview](diagrams/01_system_overview.png)

Data moves left to right:

1. **Raw data in.** `data_loader.py` fetches LendingClub's loan file and checks it is the genuine, unmodified copy.
2. **Clean.** `preprocessing.py` turns the raw file into one tidy row per loan, defines what "default" means, and removes anything the bank would not have known when the loan was approved.
3. **Enrich.** `feature_engineering.py` adds ratios such as loan-to-income and builds the reusable preprocessing step every model shares.
4. **Understand.** `eda.py` produces the 12 analysis charts and a JSON file holding every number the reports quote.
5. **Learn.** `train.py` trains four kinds of model, picks the best, calibrates it, sets the risk bands and saves everything to `models/`. `evaluate.py` supplies the metrics and plots, and `explainability.py` supplies the SHAP explanations.
6. **Use.** `prediction.py` scores loans or new applicants. `sql_analysis.py` loads the results into a SQLite database and runs the business queries. `dashboard/app.py` puts everything on screen.

`run_project.py` runs steps 1–6 in order with one command.

---

## 2. `src/config.py`: one place for settings

This file holds the settings the other modules share:

* **Folder paths** (`data/raw`, `models/`, `reports/`, and so on).
* **Dataset sources:** the download URL and the MD5 checksum of the file the project was built on.
* **Split dates:** training runs to Dec-2010, validation is Jan–Jun 2011, and test is Jul–Dec 2011.
* **`RANDOM_STATE = 42`**, so every run gives identical results.

Changing a setting here changes it everywhere.

---

## 3. `src/data_loader.py`: get the data and prove it is genuine

| Function | What it does |
|---|---|
| `download()` | Downloads `LoanStats3a.csv` and the data dictionary into `data/raw/` and checks the checksum. A mismatch raises an error, so a corrupted or altered file is never used. |
| `load_raw()` | Reads the CSV, confirms the 26 required columns exist, and drops LendingClub's 7 summary lines at the bottom of the file ("Total amount funded…"), which are not loans. |
| `load_dictionary()` | Reads the official field definitions. |
| `verify()` | Prints a health report: checksum OK, 42,542 raw rows, 42,535 loans, date range, status counts. |

---

## 4. `src/preprocessing.py`: clean the data and block cheating

![Data cleaning flow](diagrams/02_data_cleaning.png)

**Defining default.** `Charged Off` = 1 and `Fully Paid` = 0. Every loan in the file has finished, so every outcome is known.

**Fixing formats.** `"13.5%"` becomes 13.5, `"36 months"` becomes 36, and `"10+ years"` becomes 10. Dates are parsed, and two-digit years that land in the future (for example "Jan-62" read as 2062) are moved back to the 1900s.

**Preventing target leakage, the most important rule.** Many columns describe what happened *after* the loan was made: total payments received, recoveries, last payment date and so on. A model that saw them would "predict" default by reading the outcome, which is useless at application time. They are listed in `LEAKAGE_COLUMNS`, and `assert_no_leakage()` stops training if one appears.

**Fairness exclusions.** `zip_code` and `addr_state` are removed because location can act as a stand-in for race or ethnicity (redlining). Free-text fields are removed because they are unverified.

**Out-of-time split.** `temporal_split()` divides loans by issue date:

![Temporal split](diagrams/05_temporal_split.png)

The model is trained on older loans and graded on newer ones, which mirrors real use, where a bank scores *future* applicants. A random split would let it peek at the same period it is tested on.

---

## 5. `src/feature_engineering.py`: build better signals

### 5.1 Derived features (`add_features`)

![Engineered features](diagrams/03_features.png)

A raw number such as income only means something relative to the loan, so ratios are built:

| Feature | Plain meaning |
|---|---|
| `loan_to_income` | How big the loan is compared with yearly income |
| `installment_to_income` | What share of monthly income the new payment takes |
| `dti_incl_new_loan` | Total debt burden *after* adding this loan (LendingClub's DTI leaves it out) |
| `revol_bal_to_income` | Credit-card-style debt compared with income |
| `credit_history_years` | How long the person has had credit |
| `ever_delinquent`, `recent_delinquency`, `has_public_record` | Yes/no flags for past repayment problems |
| `utilization_band`, `emp_stability` | Easy-to-read buckets of utilisation and job tenure |

### 5.2 The preprocessing pipeline (`build_preprocessor`)

![Preprocessor](diagrams/04_preprocessor.png)

Every model receives the data in the same prepared form:

* **Numbers:** missing values are filled with the median. Extreme values are clipped to the training range (the `Winsorizer`; for example, a $6M income is capped) and then standardised.
* **Categories** (grade, purpose, home ownership…): missing values are filled with the most common value, then one-hot encoded into 0/1 columns.

All of these steps **learn their settings from training loans only**. Validation and test loans are transformed with those settings, never refitted, which avoids a subtle form of leakage.

---

## 6. `src/eda.py`: exploratory analysis

`run_eda()` produces 12 charts in `reports/figures/`: default rate by grade, income, purpose, interest rate, loan size and DTI, plus a correlation heatmap, missing values and the trend over time. It also writes `reports/eda_summary.json`. Every number in the reports and README comes from that file, so nothing is typed by hand.

---

## 7. `src/train.py`: train, compare and choose the model

![Training and selection](diagrams/06_training.png)

**Step 1, try many settings.** Each model family has a small grid of settings: logistic regression with different regularisation strengths, trees of different depths, and so on. Each combination is trained on 2007–2010 loans and scored on the 2011 H1 validation loans by ROC-AUC (how well it ranks risky borrowers above safe ones). All 80 trials are logged to `reports/tuning_results.csv`.

**Step 2, calibrate.** A raw model score is not a true probability, especially when the model was told to weight defaults more heavily. `PlattCalibrator` maps scores to real probabilities using the validation loans, so "20 %" really means about 20 in 100 such borrowers default.

**Step 3, choose a threshold.** For the comparison table each model gets the cut-off that maximises F1 on validation.

**Step 4, pick the champion.** The highest validation AUC wins, but a simpler model is preferred if it is within 0.005. XGBoost won (0.7038 vs logistic regression 0.6988).

**Step 5, test once.** The untouched Jul–Dec 2011 loans are scored, giving a test AUC of 0.703.

**Step 6, set the risk bands.** See section 9.

**Step 7, sensitivity check.** The champion is retrained without LendingClub's own grade and interest rate. Its AUC drops only to 0.695, which shows the borrower data carries real signal of its own.

Everything is saved in `models/credit_risk_model.joblib`: the pipeline, the calibrator, the feature lists, the thresholds and a background sample for SHAP.

---

## 8. `src/evaluate.py`: measure quality honestly

| Metric | What it tells a bank |
|---|---|
| **ROC-AUC / Gini** | How well the model ranks bad borrowers above good ones (0.5 = coin flip, 1.0 = perfect) |
| **KS** | The largest gap between the score distributions of defaulters and payers; a classic credit-scoring measure |
| **PR-AUC** | Ranking quality focused on the rare class (defaults); the baseline is the 15.6 % default rate |
| **Brier / ECE** | Whether the probabilities are accurate (calibration) |
| Precision / Recall / F1 / Confusion matrix | What happens at a specific cut-off: defaults caught vs good customers wrongly flagged |
| **Bootstrap CI** | Whether a difference between models is real or just noise |

Accuracy is reported but not used for selection: "approve everyone" would score 84 % accuracy and catch zero defaults.

---

## 9. Risk bands: from a probability to an action

![Risk bands](diagrams/07_risk_bands.png)

* **Low/Medium line (15.06 %).** The average default rate of the training loans. Below it, the applicant is safer than a typical borrower.
* **Medium/High line (29.64 %).** The *break-even* PD. In the training data a repaid loan earned 18.15 % over its life and a defaulted loan lost 43.08 %. Above 29.64 % the expected loss outweighs the expected gain.

Both lines were fixed using training and validation data **before** the test set was examined.

---

## 10. `src/explainability.py`: why did the model say that?

SHAP splits each prediction into contributions from each feature. A positive contribution pushes the risk up; a negative one pulls it down. The module:

* uses `TreeExplainer` for tree models and `LinearExplainer` for logistic regression;
* adds the one-hot columns back together (for example, all the `purpose_*` columns become "Loan purpose");
* returns each applicant's top 3 risk-raising and top 3 risk-lowering factors, plus global importance across all loans.

This lets a credit officer give specific reasons for a decision, which fair-lending rules require.

---

## 11. `src/prediction.py`: scoring applicants

![Prediction sequence](diagrams/08_prediction_sequence.png)

| Function | Role |
|---|---|
| `load_model()` | Loads the saved model once and keeps it in memory |
| `applicants_to_frame()` | Converts form inputs into model inputs (for example, computes the monthly installment and turns "12 years of credit history" into a date) |
| `score()` | Engineer features → raw score → calibrated PD → band → SHAP factors; rejects any NaN or out-of-range output |
| `explain_text()` | Writes the plain-English assessment with the decision-support disclaimer |
| `write_assessments()` | Scores all test-window loans into `reports/applicant_assessment_test.csv` and every loan into `scored_loans.parquet` |

---

## 12. `sql/` + `src/sql_analysis.py`: the SQL layer

![SQL schema](diagrams/09_sql_schema.png)

* `build_database()` creates `data/processed/credit_risk.db` with two linked tables: **loans** (cleaned loan facts and outcome) and **predictions** (PD, band and which split the loan belongs to).
* `sql/credit_analysis.sql` holds 9 named queries, each with the business question it answers: overall default rate, by grade, by income, by purpose, exposure by risk band, a high-risk watch-list, the interest-rate distribution, the trend over time, and risk layering.
* `run_queries()` executes them and writes the results to `reports/sql_results.md`.

---

## 13. `dashboard/app.py`: the Streamlit app

![Dashboard](diagrams/10_dashboard.png)

The app reads the files produced by the pipeline (cached so it stays fast) and shows five sections chosen from the sidebar. Section 4 calls `prediction.score()` live on whatever is typed into the form. It collects only the fields the model uses and never asks for age, gender or location.

---

## 14. `run_project.py` and `tests/`: one command, verified

![Run and test](diagrams/11_run_and_test.png)

* `python run_project.py` rebuilds everything from the raw file in about 2 minutes.
* `pytest -q` runs 16 automated checks:
  * the data is genuine;
  * cleaning is correct;
  * the features compute correctly;
  * the leakage guard trips;
  * the train, validation and test periods do not overlap;
  * preprocessing is fitted on training loans only;
  * training is reproducible;
  * the saved model loads and reproduces its test score;
  * predictions are valid probabilities, and a riskier applicant scores higher;
  * the SQL queries run;
  * every dashboard section renders.

---

## 15. Notebooks

| Notebook | Purpose |
|---|---|
| `01_data_exploration.ipynb` | Walks through the EDA charts with a written interpretation under each |
| `02_data_preprocessing.ipynb` | Shows the leakage list, engineered features, split and pipeline output |
| `03_model_development.ipynb` | Model comparison, curves, risk bands, SHAP and a live re-check of the saved model |

The notebooks call the same `src/` functions, so they always agree with the pipeline.
