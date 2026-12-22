-- Demand and cancellations by size (sorted in size order, not alphabetically).
SELECT
    size,
    SUM(qty) FILTER (WHERE is_net_sale)                 AS units,
    SUM(amount) FILTER (WHERE is_net_sale)              AS revenue,
    SUM(qty) FILTER (WHERE is_net_sale) / SUM(SUM(qty) FILTER (WHERE is_net_sale)) OVER () AS unit_share,
    AVG((status_group = 'Cancelled')::INT)              AS cancel_rate,
    AVG((status_group = 'Returned')::INT) FILTER (WHERE fulfilment = 'Merchant'
        AND status_group IN ('Shipped', 'Delivered', 'Returned', 'Lost / damaged'))     AS merchant_return_rate,
    LIST_POSITION(['XS', 'S', 'M', 'L', 'XL', 'XXL', '3XL', '4XL', '5XL', '6XL', 'Free'], size) AS size_order
FROM f_sales
GROUP BY size
ORDER BY size_order;
