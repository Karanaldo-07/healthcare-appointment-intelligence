WITH slots AS (
 SELECT CASE WHEN lead_days = 0 THEN 'Same day'
             WHEN lead_days <= 7 THEN '1–7 days'
             WHEN lead_days <= 21 THEN '8–21 days'
             ELSE '22+ days' END AS wait_band, lead_days, missed
 FROM bookings
)
SELECT wait_band, count(*) AS bookings, sum(missed) AS absent,
       avg(missed) AS rate FROM slots GROUP BY wait_band ORDER BY min(lead_days);
