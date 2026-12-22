-- Average orders and revenue by day of week.
WITH daily AS (
    SELECT order_date, COUNT(*) AS orders, SUM(revenue) AS revenue
    FROM f_orders GROUP BY order_date
)
SELECT ISODOW(order_date) AS weekday_num, STRFTIME(order_date, '%a') AS weekday,
       AVG(orders) AS avg_orders, AVG(revenue) AS avg_revenue
FROM daily
GROUP BY 1, 2
ORDER BY 1;
