-- Units sold for each category x size (for the heatmap).
SELECT category, size,
       LIST_POSITION(['XS', 'S', 'M', 'L', 'XL', 'XXL', '3XL', '4XL', '5XL', '6XL', 'Free'], size) AS size_order,
       SUM(qty) FILTER (WHERE is_net_sale) AS units
FROM f_sales
GROUP BY category, size
ORDER BY category, size_order;
