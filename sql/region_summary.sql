-- Revenue by region of India.
SELECT region,
       COUNT(*)                                   AS orders,
       SUM(revenue)                               AS revenue,
       SUM(revenue) / SUM(SUM(revenue)) OVER ()   AS revenue_share,
       AVG(revenue)                               AS avg_order_value,
       AVG(is_cancelled::INT)                     AS cancel_rate
FROM f_orders
WHERE region <> 'Unknown'
GROUP BY region
ORDER BY revenue DESC NULLS LAST;
