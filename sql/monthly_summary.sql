-- Month-by-month performance. Months have different numbers of days in the data,
-- so revenue per day is the fair comparison.
SELECT
    order_month                                  AS month,
    COUNT(DISTINCT order_date)                   AS days,
    COUNT(*)                                     AS orders,
    SUM(revenue)                                 AS revenue,
    SUM(revenue) / COUNT(DISTINCT order_date)    AS revenue_per_day,
    AVG(revenue)                                 AS avg_order_value,
    AVG(is_cancelled::INT)                       AS cancel_rate,
    SUM(revenue) / COUNT(DISTINCT order_date)
      / LAG(SUM(revenue) / COUNT(DISTINCT order_date)) OVER (ORDER BY order_month) - 1 AS revenue_per_day_change
FROM f_orders
GROUP BY order_month
HAVING COUNT(DISTINCT order_date) >= 7          -- drop the single day of March
ORDER BY order_month;
