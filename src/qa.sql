-- 粒度：带标签的已放款样本，一行一个 UniqueID
-- 在 run.py 构造的 loans 表上执行
SELECT COUNT(*) AS n, COUNT(DISTINCT UniqueID) AS distinct_ids,
       SUM(loan_default) AS first_payment_defaults,
       AVG(1.0*loan_default) AS first_payment_default_rate
FROM loans;
-- 检查异常标签、金额与车价
SELECT SUM(CASE WHEN loan_default IS NULL OR loan_default NOT IN (0,1) THEN 1 ELSE 0 END) AS bad_label,
       SUM(CASE WHEN disbursed_amount IS NULL OR disbursed_amount<=0 THEN 1 ELSE 0 END) AS invalid_amount,
       SUM(CASE WHEN asset_cost IS NULL OR asset_cost<=0 THEN 1 ELSE 0 END) AS invalid_asset
FROM loans;
-- 各时间窗口的样本核对与起止日期
SELECT split, COUNT(*) AS n, COUNT(DISTINCT UniqueID) AS unique_ids,
       SUM(loan_default) AS first_payment_defaults, AVG(1.0*loan_default) AS first_payment_default_rate,
       SUM(disbursed_amount) AS disbursed_amount, MIN(date) AS start, MAX(date) AS end
FROM loans GROUP BY split;
-- 日期重叠检查：应返回 0 行
SELECT date FROM loans GROUP BY date HAVING COUNT(DISTINCT split)>1;
