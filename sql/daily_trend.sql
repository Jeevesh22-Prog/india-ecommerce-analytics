-- Daily orders and revenue with a 7-day moving average (window function).
WITH daily AS (
    SELECT order_date,
           COUNT(*)                     AS orders,
           SUM(revenue)                 AS revenue,
           AVG(is_cancelled::INT)       AS cancel_rate
    FROM f_orders
    GROUP BY order_date
)
SELECT *,
       AVG(revenue) OVER (ORDER BY order_date ROWS BETWEEN 6 PRECEDING AND CURRENT ROW) AS revenue_7d_avg,
       AVG(orders)  OVER (ORDER BY order_date ROWS BETWEEN 6 PRECEDING AND CURRENT ROW) AS orders_7d_avg
FROM daily
ORDER BY order_date;
