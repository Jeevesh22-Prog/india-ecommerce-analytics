-- Where order lines end up.
SELECT status_group,
       COUNT(*)                              AS lines,
       COUNT(*) / SUM(COUNT(*)) OVER ()      AS share,
       SUM(amount)                           AS amount
FROM f_sales
GROUP BY status_group
ORDER BY lines DESC;
