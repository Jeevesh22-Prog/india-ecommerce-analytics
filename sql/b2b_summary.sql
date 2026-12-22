-- Business (B2B) vs consumer (B2C) orders.
SELECT CASE WHEN is_b2b THEN 'B2B' ELSE 'B2C' END AS segment,
       COUNT(*)                                   AS orders,
       SUM(revenue)                               AS revenue,
       SUM(revenue) / SUM(SUM(revenue)) OVER ()   AS revenue_share,
       AVG(revenue)                               AS avg_order_value,
       AVG(units)                                 AS avg_units
FROM f_orders
GROUP BY 1
ORDER BY revenue DESC;
