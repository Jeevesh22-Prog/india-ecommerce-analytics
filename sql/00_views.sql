-- Data model for the Amazon India sales report.
-- {data_file} is replaced with the Parquet file path by analytics/db.py.

-- Loaded into memory once, so file access can be switched off afterwards (see analytics/db.py).
CREATE OR REPLACE TABLE raw_sales AS
SELECT * FROM read_parquet('{data_file}');

-- Standardise messy state names (69 spellings -> 36 states / union territories).
CREATE OR REPLACE VIEW state_map AS
SELECT * FROM (VALUES
    ('ANDAMAN & NICOBAR', 'Andaman & Nicobar', 'East'), ('ANDHRA PRADESH', 'Andhra Pradesh', 'South'),
    ('ARUNACHAL PRADESH', 'Arunachal Pradesh', 'Northeast'), ('AR', 'Arunachal Pradesh', 'Northeast'),
    ('ASSAM', 'Assam', 'Northeast'), ('BIHAR', 'Bihar', 'East'), ('CHANDIGARH', 'Chandigarh', 'North'),
    ('CHHATTISGARH', 'Chhattisgarh', 'Central'), ('DADRA AND NAGAR', 'Dadra & Nagar Haveli and Daman & Diu', 'West'),
    ('DELHI', 'Delhi', 'North'), ('NEW DELHI', 'Delhi', 'North'), ('GOA', 'Goa', 'West'), ('GUJARAT', 'Gujarat', 'West'),
    ('HARYANA', 'Haryana', 'North'), ('HIMACHAL PRADESH', 'Himachal Pradesh', 'North'),
    ('JAMMU & KASHMIR', 'Jammu & Kashmir', 'North'), ('JHARKHAND', 'Jharkhand', 'East'), ('KARNATAKA', 'Karnataka', 'South'),
    ('KERALA', 'Kerala', 'South'), ('LADAKH', 'Ladakh', 'North'), ('LAKSHADWEEP', 'Lakshadweep', 'South'),
    ('MADHYA PRADESH', 'Madhya Pradesh', 'Central'), ('MAHARASHTRA', 'Maharashtra', 'West'), ('MANIPUR', 'Manipur', 'Northeast'),
    ('MEGHALAYA', 'Meghalaya', 'Northeast'), ('MIZORAM', 'Mizoram', 'Northeast'), ('NAGALAND', 'Nagaland', 'Northeast'),
    ('NL', 'Nagaland', 'Northeast'), ('ODISHA', 'Odisha', 'East'), ('ORISSA', 'Odisha', 'East'),
    ('PUDUCHERRY', 'Puducherry', 'South'), ('PONDICHERRY', 'Puducherry', 'South'), ('PUNJAB', 'Punjab', 'North'),
    ('PB', 'Punjab', 'North'), ('PUNJAB/MOHALI/ZIRAKPUR', 'Punjab', 'North'), ('RAJASTHAN', 'Rajasthan', 'North'),
    ('RAJSHTHAN', 'Rajasthan', 'North'), ('RAJSTHAN', 'Rajasthan', 'North'), ('RJ', 'Rajasthan', 'North'),
    ('SIKKIM', 'Sikkim', 'Northeast'), ('TAMIL NADU', 'Tamil Nadu', 'South'), ('TELANGANA', 'Telangana', 'South'),
    ('TRIPURA', 'Tripura', 'Northeast'), ('UTTAR PRADESH', 'Uttar Pradesh', 'North'), ('UTTARAKHAND', 'Uttarakhand', 'North'),
    ('WEST BENGAL', 'West Bengal', 'East')
) AS t(raw_state, state, region);

-- One row per order line, cleaned.
CREATE OR REPLACE VIEW fact_sales AS
SELECT
    s."Order ID"                                   AS order_id,
    s."Date"                                       AS order_date,
    DATE_TRUNC('week', s."Date")::DATE             AS order_week,
    DATE_TRUNC('month', s."Date")::DATE            AS order_month,
    s."Status"                                     AS status,
    CASE
        WHEN s."Status" = 'Cancelled'                               THEN 'Cancelled'
        WHEN s."Status" IN ('Shipped - Returned to Seller', 'Shipped - Returning to Seller',
                            'Shipped - Rejected by Buyer')          THEN 'Returned'
        WHEN s."Status" IN ('Shipped - Lost in Transit', 'Shipped - Damaged') THEN 'Lost / damaged'
        WHEN s."Status" = 'Shipped - Delivered to Buyer'            THEN 'Delivered'
        WHEN s."Status" LIKE 'Pending%'                             THEN 'Pending'
        ELSE 'Shipped'
    END                                            AS status_group,
    s."Fulfilment"                                 AS fulfilment,       -- Amazon (FBA) or Merchant (Easy Ship)
    s."ship-service-level"                         AS service_level,    -- Expedited / Standard
    s."Sales Channel"                              AS channel,
    s."Style"                                      AS style,
    s."SKU"                                        AS sku,
    CASE LOWER(s."Category") WHEN 'set' THEN 'Set' WHEN 'kurta' THEN 'Kurta' ELSE s."Category" END AS category,
    s."Size"                                       AS size,
    s."Qty"                                        AS qty,
    COALESCE(s."Amount", 0)                        AS amount,           -- INR; missing mostly on cancelled lines
    ARRAY_TO_STRING(LIST_TRANSFORM(STRING_SPLIT(LOWER(TRIM(s."ship-city")), ' '),
                    lambda w: UPPER(LEFT(w, 1)) || SUBSTR(w, 2)), ' ')  AS city,   -- title case
    COALESCE(m.state, 'Unknown')                   AS state,
    COALESCE(m.region, 'Unknown')                  AS region,
    s."B2B"                                        AS is_b2b,
    s."promotion-ids" IS NOT NULL                  AS has_promotion,
    -- Net sale = not cancelled, not returned / lost, at least one unit and a positive amount
    (s."Status" <> 'Cancelled'
     AND s."Status" NOT IN ('Shipped - Returned to Seller', 'Shipped - Returning to Seller',
                            'Shipped - Rejected by Buyer', 'Shipped - Lost in Transit', 'Shipped - Damaged')
     AND s."Qty" > 0 AND COALESCE(s."Amount", 0) > 0) AS is_net_sale
FROM raw_sales s
LEFT JOIN state_map m ON m.raw_state = UPPER(TRIM(s."ship-state"))
WHERE s."Sales Channel" = 'Amazon.in';              -- 124 'Non-Amazon' lines are excluded

-- One row per order (an order can contain several lines). Written as a table macro so the
-- dashboard can build the same order view from the filtered lines (agg_orders('f_sales')).
CREATE OR REPLACE MACRO agg_orders(lines_table) AS TABLE
SELECT
    order_id,
    ANY_VALUE(order_date)                          AS order_date,
    ANY_VALUE(order_week)                          AS order_week,
    ANY_VALUE(order_month)                         AS order_month,
    ANY_VALUE(fulfilment)                          AS fulfilment,
    ANY_VALUE(service_level)                       AS service_level,
    ANY_VALUE(city)                                AS city,
    ANY_VALUE(state)                               AS state,
    ANY_VALUE(region)                              AS region,
    BOOL_OR(is_b2b)                                AS is_b2b,
    BOOL_OR(has_promotion)                         AS has_promotion,
    COUNT(*)                                       AS lines,
    SUM(qty) FILTER (WHERE is_net_sale)            AS units,
    SUM(amount) FILTER (WHERE is_net_sale)         AS revenue,
    BOOL_AND(status_group = 'Cancelled')           AS is_cancelled,
    BOOL_OR(status_group = 'Returned')             AS is_returned,
    BOOL_OR(status_group IN ('Shipped', 'Delivered', 'Returned', 'Lost / damaged')) AS was_shipped
FROM query_table(lines_table)
GROUP BY order_id;

CREATE OR REPLACE VIEW fact_orders AS SELECT * FROM agg_orders('fact_sales');
