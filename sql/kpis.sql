-- Headline KPIs. Revenue = net sales (excludes cancelled, returned and lost lines), in INR.
SELECT
    COUNT(*)                                                        AS orders,
    SUM(units)                                                      AS units,
    SUM(revenue)                                                    AS revenue,
    AVG(revenue)                                                    AS avg_order_value,
    AVG(is_cancelled::INT)                                          AS cancel_rate,
    -- detailed delivery/return statuses exist only for merchant-shipped orders
    SUM(is_returned::INT) FILTER (WHERE fulfilment = 'Merchant')
      / NULLIF(SUM(was_shipped::INT) FILTER (WHERE fulfilment = 'Merchant'), 0) AS merchant_return_rate,
    AVG((fulfilment = 'Amazon')::INT)                               AS amazon_fulfilled_share,
    COUNT(DISTINCT city)                                            AS cities,
    COUNT(DISTINCT state) FILTER (WHERE state <> 'Unknown')         AS states,
    SUM(revenue) / NULLIF(COUNT(DISTINCT order_date), 0)            AS revenue_per_day
FROM f_orders;
