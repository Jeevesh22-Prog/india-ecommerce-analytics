-- Top cities by revenue, with each city's rank inside its state.
SELECT
    city,
    state,
    COUNT(*)                                        AS orders,
    SUM(revenue)                                    AS revenue,
    SUM(revenue) / SUM(SUM(revenue)) OVER ()        AS revenue_share,
    AVG(revenue)                                    AS avg_order_value,
    AVG(is_cancelled::INT)                          AS cancel_rate,
    RANK() OVER (PARTITION BY state ORDER BY SUM(revenue) DESC NULLS LAST) AS rank_in_state
FROM f_orders
WHERE city IS NOT NULL
GROUP BY city, state
ORDER BY revenue DESC NULLS LAST
LIMIT 25;
