-- =====================================================================
-- 02  Reporting views on top of the pipeline output
-- =====================================================================
-- These are what a planner (or a BI tool like Power BI / Tableau) would
-- query. Try them yourself:  duckdb data/warehouse.duckdb

-- Products at risk of running out, most urgent first
CREATE OR REPLACE VIEW v_at_risk AS
SELECT series_id, item_id, dept_id, cat_id, store_id, abc, risk_level, check_supply,
       on_hand, reorder_point, safety_stock, suggested_order_qty,
       days_of_cover, stockout_date, "stockout_risk_%", revenue_at_risk
FROM inventory_plan
WHERE risk_level IN ('Critical - runs out before resupply', 'High - reorder now')
ORDER BY risk_rank, revenue_at_risk DESC;

-- One line per store x category: how healthy is the shelf?
CREATE OR REPLACE VIEW v_category_summary AS
SELECT store_id, cat_id,
       COUNT(*)                                                         AS products,
       COUNT(*) FILTER (WHERE risk_level LIKE 'Critical%')              AS critical,
       COUNT(*) FILTER (WHERE risk_level LIKE 'High%')                  AS reorder_now,
       COUNT(*) FILTER (WHERE risk_level = 'Overstock')                 AS overstock,
       COUNT(*) FILTER (WHERE check_supply)                             AS check_supply,
       ROUND(SUM(forecast_next_28d))                                    AS forecast_units_28d,
       ROUND(SUM(on_hand))                                              AS units_on_hand,
       ROUND(SUM(revenue_at_risk), 2)                                   AS revenue_at_risk,
       SUM(suggested_order_qty)                                         AS units_to_order
FROM inventory_plan
GROUP BY store_id, cat_id
ORDER BY store_id, cat_id;

-- Weekly forecast per department (handy for capacity / truck planning)
CREATE OR REPLACE VIEW v_weekly_forecast AS
SELECT store_id, dept_id, date_trunc('week', date) AS week_start,
       ROUND(SUM(forecast)) AS forecast_units
FROM forecast
GROUP BY ALL
ORDER BY store_id, dept_id, week_start;

-- Products that stopped selling: usually a long stock-out, sometimes a
-- delisting. A planner confirms with the supplier before ordering.
CREATE OR REPLACE VIEW v_check_supply AS
SELECT series_id, item_id, dept_id, store_id, abc, days_without_sales,
       risk_level, on_hand, suggested_order_qty
FROM inventory_plan
WHERE check_supply
ORDER BY days_without_sales DESC;
