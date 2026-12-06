-- =============================================================================
-- Credit risk SQL analysis (SQLite)
-- Database: data/processed/credit_risk.db, built by `python -m src.sql_analysis`
-- Tables:
--   loans        one row per LendingClub loan (cleaned, origination fields + outcome)
--   predictions  model PD and risk band per loan; split = train/validation/test
--                (train-period scores are in-sample: use split = 'test' for
--                 honest out-of-time figures)
-- Each query is preceded by "-- name:" so the runner can label its output.
-- =============================================================================

-- name: q1_overall_default_rate
-- Business question: what share of funded loans was charged off? This is the
-- portfolio's baseline credit loss frequency that every segment is compared with.
SELECT COUNT(*)                                   AS loans,
       SUM("default")                             AS defaults,
       ROUND(100.0 * AVG("default"), 2)           AS default_rate_pct,
       ROUND(SUM(loan_amnt) / 1e6, 1)             AS total_loan_amount_musd,
       ROUND(SUM(CASE WHEN "default" = 1 THEN loan_amnt END) / 1e6, 1) AS defaulted_amount_musd
FROM loans;

-- name: q2_default_rate_by_grade
-- Business question: does LendingClub's grade rank risk monotonically, and is
-- the extra interest charged in lower grades proportional to the extra default?
SELECT grade,
       COUNT(*)                          AS loans,
       ROUND(100.0 * AVG("default"), 2)  AS default_rate_pct,
       ROUND(AVG(int_rate), 2)           AS avg_int_rate_pct,
       ROUND(AVG(loan_amnt), 0)          AS avg_loan_amnt
FROM loans
GROUP BY grade
ORDER BY grade;

-- name: q3_default_rate_by_income_category
-- Business question: how does repayment performance change with income level?
SELECT CASE
         WHEN annual_inc < 30000  THEN '1: <30k'
         WHEN annual_inc < 50000  THEN '2: 30-50k'
         WHEN annual_inc < 75000  THEN '3: 50-75k'
         WHEN annual_inc < 100000 THEN '4: 75-100k'
         WHEN annual_inc < 150000 THEN '5: 100-150k'
         ELSE '6: 150k+'
       END                                        AS income_category,
       COUNT(*)                                   AS loans,
       ROUND(100.0 * AVG("default"), 2)           AS default_rate_pct,
       ROUND(AVG(loan_amnt * 1.0 / annual_inc), 3) AS avg_loan_to_income
FROM loans
WHERE annual_inc IS NOT NULL
GROUP BY income_category
ORDER BY income_category;

-- name: q4_default_rate_by_purpose
-- Business question: which stated loan purposes carry the most risk?
-- (Segments with fewer than 100 loans are excluded as too small to read.)
SELECT purpose,
       COUNT(*)                          AS loans,
       ROUND(100.0 * AVG("default"), 2)  AS default_rate_pct,
       ROUND(AVG(loan_amnt), 0)          AS avg_loan_amnt
FROM loans
GROUP BY purpose
HAVING COUNT(*) >= 100
ORDER BY default_rate_pct DESC;

-- name: q5_avg_loan_amount_by_risk_category
-- Business question: how much exposure sits in each model risk band, and how
-- did each band actually perform? Out-of-time test window only.
SELECT p.risk_category,
       COUNT(*)                                     AS loans,
       ROUND(AVG(l.loan_amnt), 0)                   AS avg_loan_amnt,
       ROUND(SUM(l.loan_amnt) / 1e6, 2)             AS exposure_musd,
       ROUND(100.0 * AVG(p.probability_of_default), 2) AS avg_predicted_pd_pct,
       ROUND(100.0 * AVG(l."default"), 2)           AS observed_default_rate_pct
FROM predictions p
JOIN loans l USING (loan_ref)
WHERE p.split = 'test'
GROUP BY p.risk_category
ORDER BY avg_predicted_pd_pct;

-- name: q6_high_risk_borrowers
-- Business question: which applications should go to senior underwriting review
-- first? Top 20 test-window loans by predicted PD with their key ratios.
SELECT l.loan_ref, l.issue_d, l.loan_amnt, l.annual_inc, l.dti, l.int_rate, l.grade,
       l.purpose, l.inq_last_6mths, l.revol_util,
       ROUND(p.probability_of_default, 4) AS probability_of_default,
       p.risk_category,
       l."default" AS actual_default
FROM predictions p
JOIN loans l USING (loan_ref)
WHERE p.split = 'test' AND p.risk_category = 'High Risk'
ORDER BY p.probability_of_default DESC
LIMIT 20;

-- name: q7_loan_distribution_by_interest_rate
-- Business question: how is volume distributed across pricing tiers, and does
-- price rise in step with realised default?
SELECT CASE
         WHEN int_rate < 8  THEN '1: <8%'
         WHEN int_rate < 10 THEN '2: 8-10%'
         WHEN int_rate < 12 THEN '3: 10-12%'
         WHEN int_rate < 14 THEN '4: 12-14%'
         WHEN int_rate < 16 THEN '5: 14-16%'
         WHEN int_rate < 18 THEN '6: 16-18%'
         WHEN int_rate < 20 THEN '7: 18-20%'
         ELSE '8: 20%+'
       END                                      AS int_rate_band,
       COUNT(*)                                 AS loans,
       ROUND(100.0 * COUNT(*) / (SELECT COUNT(*) FROM loans), 2) AS share_of_loans_pct,
       ROUND(SUM(loan_amnt) / 1e6, 1)           AS volume_musd,
       ROUND(100.0 * AVG("default"), 2)         AS default_rate_pct
FROM loans
GROUP BY int_rate_band
ORDER BY int_rate_band;

-- name: q8_default_trend_by_issue_year_and_term
-- Business question: is credit quality of new originations stable over time,
-- and does it differ between 36- and 60-month loans?
SELECT substr(issue_d, 1, 4)             AS issue_year,
       term,
       COUNT(*)                          AS loans,
       ROUND(100.0 * AVG("default"), 2)  AS default_rate_pct,
       ROUND(AVG(int_rate), 2)           AS avg_int_rate_pct
FROM loans
GROUP BY issue_year, term
ORDER BY issue_year, term;

-- name: q9_risk_layering
-- Business question: how much does risk compound when several warning signs
-- appear together (60-month term, 3+ inquiries, utilisation > 80%)?
SELECT (term = 60) + (inq_last_6mths >= 3) + (revol_util > 80) AS warning_signs,
       COUNT(*)                          AS loans,
       ROUND(100.0 * AVG("default"), 2)  AS default_rate_pct
FROM loans
WHERE inq_last_6mths IS NOT NULL AND revol_util IS NOT NULL
GROUP BY warning_signs
ORDER BY warning_signs;
