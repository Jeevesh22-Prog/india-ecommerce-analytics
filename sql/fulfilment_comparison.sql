-- Amazon-fulfilled (FBA, mostly Expedited) vs merchant-shipped (Easy Ship, Standard) orders.
SELECT
    fulfilment,
    COUNT(*)                                          AS orders,
    COUNT(*) / SUM(COUNT(*)) OVER ()                  AS order_share,
    SUM(revenue)                                      AS revenue,
    AVG(revenue)                                      AS avg_order_value,
    AVG(is_cancelled::INT)                            AS cancel_rate,
    AVG((service_level = 'Expedited')::INT)           AS expedited_share,
    CASE WHEN fulfilment = 'Merchant'
         THEN SUM(is_returned::INT) / NULLIF(SUM(was_shipped::INT), 0) END AS return_rate
FROM f_orders
GROUP BY fulfilment
ORDER BY orders DESC;
