-- Orders with and without a promotion. Cancelled orders never carry promotion IDs in this
-- dataset, so the comparison uses non-cancelled orders only.
SELECT
    CASE WHEN has_promotion THEN 'With promotion' ELSE 'No promotion' END AS promotion,
    COUNT(*)                                      AS orders,
    COUNT(*) / SUM(COUNT(*)) OVER ()              AS order_share,
    AVG(revenue)                                  AS avg_order_value,
    AVG(units)                                    AS avg_units,
    AVG((fulfilment = 'Amazon')::INT)             AS amazon_fulfilled_share
FROM f_orders
WHERE NOT is_cancelled AND revenue > 0
GROUP BY 1
ORDER BY 1 DESC;
