-- Each query is run separately by explore.py in SQLite.
-- name: summary
SELECT COUNT(*) AS customers,
       SUM(Churn) AS churned,
       ROUND(AVG(Churn) * 100, 2) AS churn_pct,
       ROUND(AVG(MonthlyCharges), 2) AS mean_monthly_charges
FROM customers;

-- name: contracts
SELECT Contract, COUNT(*) AS customers, SUM(Churn) AS churned,
       ROUND(AVG(Churn) * 100, 2) AS churn_pct
FROM customers
GROUP BY Contract
ORDER BY churn_pct DESC;

-- name: tenure
WITH bands AS (
    SELECT CASE WHEN tenure < 6 THEN '01. 0-5 months'
                WHEN tenure < 12 THEN '02. 6-11 months'
                WHEN tenure < 24 THEN '03. 12-23 months'
                ELSE '04. 24+ months' END AS tenure_band, Churn
    FROM customers
)
SELECT tenure_band, COUNT(*) AS customers, SUM(Churn) AS churned,
       ROUND(AVG(Churn) * 100, 2) AS churn_pct
FROM bands GROUP BY tenure_band ORDER BY tenure_band;

-- name: internet
SELECT InternetService, COUNT(*) AS customers,
       ROUND(AVG(MonthlyCharges), 2) AS mean_monthly_charges,
       ROUND(AVG(Churn) * 100, 2) AS churn_pct
FROM customers GROUP BY InternetService ORDER BY churn_pct DESC;
