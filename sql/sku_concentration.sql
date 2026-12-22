-- How concentrated is revenue across products (SKUs)?
WITH sku AS (
    SELECT sku, ANY_VALUE(category) AS category, ANY_VALUE(size) AS size,
           SUM(amount) FILTER (WHERE is_net_sale) AS revenue,
           SUM(qty)    FILTER (WHERE is_net_sale) AS units
    FROM f_sales
    GROUP BY sku
    HAVING SUM(amount) FILTER (WHERE is_net_sale) > 0
)
SELECT *,
       ROW_NUMBER() OVER (ORDER BY revenue DESC)                                                 AS rank,
       SUM(revenue) OVER (ORDER BY revenue DESC ROWS UNBOUNDED PRECEDING) / SUM(revenue) OVER () AS cumulative_share,
       COUNT(*) OVER ()                                                                           AS total_skus
FROM sku
ORDER BY revenue DESC;
