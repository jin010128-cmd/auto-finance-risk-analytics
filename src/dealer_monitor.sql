-- 经销商周度监控（SQLite）。
-- 每周一只使用当时已满 30 天、标签可知的贷款，计算每家经销商近 28 天的首期违约率，
-- 再给出环比、排名、预警，以及预警后一周的实际表现。
-- 表 loans(dealer, d, y)：d 为放款日距 2018-08-01 的天数，y 为是否首期违约。
WITH asof AS (                                   -- 观察日：可用标签满 14 天之后的每个周一
    SELECT DISTINCT d - (d + 2) % 7 AS t         -- 2018-08-01 是周三，(d+2)%7=0 为周一
    FROM loans WHERE d - (d + 2) % 7 >= 44
),
window28 AS (                                    -- 每个观察日看到的近 28 天成熟贷款
    SELECT a.t, l.dealer, COUNT(*) AS n, SUM(l.y) AS bad
    FROM asof a JOIN loans l ON l.d < a.t - 30 AND l.d >= a.t - 58
    GROUP BY a.t, l.dealer
),
bench AS (                                       -- 同期整体违约率
    SELECT *, 1.0 * SUM(bad) OVER (PARTITION BY t) / SUM(n) OVER (PARTITION BY t) AS avg_rate
    FROM window28
),
rated AS (                                       -- 向整体平滑（先验强度 50）
    SELECT *, (bad + 50 * avg_rate) / (n + 50) AS smooth_rate
    FROM bench
),
trend AS (                                       -- 环比、连续性与排名
    SELECT *,
        smooth_rate - LAG(smooth_rate) OVER (PARTITION BY dealer ORDER BY t) AS change,
        RANK() OVER (PARTITION BY t ORDER BY smooth_rate DESC) AS risk_rank,
        SUM(CASE WHEN smooth_rate >= avg_rate + 0.05 THEN 1 ELSE 0 END)
            OVER (PARTITION BY dealer ORDER BY t ROWS BETWEEN 1 PRECEDING AND CURRENT ROW) AS high_weeks
    FROM rated
),
next_week AS (                                   -- 观察日之后 7 天的实际放款与违约
    SELECT a.t, l.dealer, COUNT(*) AS next_n, SUM(l.y) AS next_bad
    FROM asof a JOIN loans l ON l.d >= a.t AND l.d < a.t + 7
    GROUP BY a.t, l.dealer
)
SELECT w.t, w.dealer, r.n, r.bad, r.avg_rate, r.smooth_rate, r.change, r.risk_rank,
       CASE WHEN r.n IS NULL OR r.n < 30 THEN '证据不足'
            WHEN r.high_weeks = 2 THEN '持续预警'
            WHEN r.smooth_rate >= r.avg_rate + 0.05 THEN '新增预警'
            ELSE '正常' END AS status,
       w.next_n, w.next_bad
FROM next_week w LEFT JOIN trend r ON r.t = w.t AND r.dealer = w.dealer
ORDER BY w.t, r.risk_rank;
