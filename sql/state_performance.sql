-- Revenue, order value and cancellations by state.
SELECT
    state,
    region,
    COUNT(*)                                        AS orders,
    SUM(revenue)                                    AS revenue,
    SUM(revenue) / SUM(SUM(revenue)) OVER ()        AS revenue_share,
    AVG(revenue)                                    AS avg_order_value,
    AVG(is_cancelled::INT)                          AS cancel_rate,
    COUNT(DISTINCT city)                            AS cities
FROM f_orders
WHERE state <> 'Unknown'
GROUP BY state, region
ORDER BY revenue DESC NULLS LAST;
