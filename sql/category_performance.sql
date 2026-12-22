-- Category revenue with a Pareto (cumulative share) column.
WITH cat AS (
    SELECT category,
           SUM(amount) FILTER (WHERE is_net_sale)         AS revenue,
           SUM(qty)    FILTER (WHERE is_net_sale)         AS units,
           COUNT(DISTINCT order_id)                       AS orders,
           SUM(amount) FILTER (WHERE is_net_sale) / NULLIF(SUM(qty) FILTER (WHERE is_net_sale), 0) AS avg_unit_price,
           AVG((status_group = 'Cancelled')::INT)         AS cancel_rate,
           COUNT(DISTINCT sku)                            AS skus
    FROM f_sales
    GROUP BY category
)
SELECT *,
       revenue / SUM(revenue) OVER ()                                                            AS revenue_share,
       SUM(revenue) OVER (ORDER BY revenue DESC ROWS UNBOUNDED PRECEDING) / SUM(revenue) OVER () AS cumulative_share,
       ROW_NUMBER() OVER (ORDER BY revenue DESC)                                                  AS rank
FROM cat
WHERE revenue > 0
ORDER BY revenue DESC;
