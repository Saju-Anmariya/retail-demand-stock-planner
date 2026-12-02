-- =====================================================================
-- 01  Load the raw M5 CSV files into DuckDB and clean them
-- =====================================================================
-- Placeholders in {curly braces} are filled in by stockplanner/data.py.
-- Statements are separated by ";" + blank line.

-- 1. Calendar: one row per day, with the day number as an integer
CREATE OR REPLACE TABLE calendar AS
SELECT
    CAST(date AS DATE)                          AS date,
    CAST(d AS VARCHAR)                          AS d,
    CAST(substr(d, 3) AS INTEGER)               AS d_num,
    CAST(wm_yr_wk AS INTEGER)                   AS wm_yr_wk,
    CAST(wday AS TINYINT)                       AS wday,       -- 1 = Saturday
    CAST(month AS TINYINT)                      AS month,
    CAST(year AS SMALLINT)                      AS year,
    COALESCE(CAST(event_name_1 AS VARCHAR), 'none') AS event_name_1,
    COALESCE(CAST(event_type_1 AS VARCHAR), 'none') AS event_type_1,
    CAST(snap_CA AS TINYINT)                    AS snap_CA,
    CAST(snap_TX AS TINYINT)                    AS snap_TX,
    CAST(snap_WI AS TINYINT)                    AS snap_WI
FROM read_csv('{calendar_csv}', header = true, auto_detect = true);

-- 2. Weekly shelf prices for the selected stores
CREATE OR REPLACE TABLE prices AS
SELECT
    CAST(store_id AS VARCHAR)   AS store_id,
    CAST(item_id AS VARCHAR)    AS item_id,
    CAST(wm_yr_wk AS INTEGER)   AS wm_yr_wk,
    CAST(sell_price AS DOUBLE)  AS sell_price
FROM read_csv('{prices_csv}', header = true, auto_detect = true)
WHERE {store_filter};

-- 3. Sales arrive "wide" (one column per day). Filter first, then unpivot
--    to a long table: one row per item x store x day.
CREATE OR REPLACE TEMP TABLE sales_wide AS
SELECT *
FROM read_csv('{sales_csv}', header = true, auto_detect = true)
WHERE {store_filter} AND {category_filter};

CREATE OR REPLACE TEMP TABLE sales_long_raw AS
SELECT item_id, dept_id, cat_id, store_id, state_id, d, CAST(sales AS INTEGER) AS sales
FROM (UNPIVOT sales_wide ON COLUMNS('^d_[0-9]+$') INTO NAME d VALUE sales);

-- 4. Clean:
--    a) drop the leading zeros before a product's first sale (it was not
--       on the shelf yet - these zeros are not real "zero demand")
--    b) keep only the look-back window we need (training + lag features)
--    c) attach price; forward-fill the rare missing week
--    d) flag days the store was closed (Christmas)
--    e) flag probable stock-outs: a run of >= 7 zero days for a product
--       that normally sells >= 2 units/day. Those zeros are lost sales,
--       not low demand, so we keep them out of model training.
CREATE OR REPLACE TABLE sales AS
WITH joined AS (
    SELECT s.item_id, s.dept_id, s.cat_id, s.store_id, s.state_id,
           c.d_num, c.date, c.wm_yr_wk, c.wday, c.month, c.year,
           c.event_name_1, c.event_type_1,
           CASE s.state_id WHEN 'CA' THEN c.snap_CA
                           WHEN 'TX' THEN c.snap_TX
                           ELSE c.snap_WI END AS snap,
           s.sales
    FROM sales_long_raw s
    JOIN calendar c USING (d)
),
launch AS (
    SELECT item_id, store_id, MIN(d_num) AS first_sale_d
    FROM joined
    WHERE sales > 0
    GROUP BY item_id, store_id
),
window_start AS (
    SELECT MAX(d_num) - {lookback_days} + 1 AS start_d FROM joined
),
trimmed AS (
    SELECT j.*
    FROM joined j
    JOIN launch l USING (item_id, store_id)
    WHERE j.d_num >= l.first_sale_d
      AND j.d_num >= (SELECT start_d FROM window_start)
),
priced AS (
    SELECT t.*,
           COALESCE(
               p.sell_price,
               LAST_VALUE(p.sell_price IGNORE NULLS) OVER (
                   PARTITION BY t.item_id, t.store_id ORDER BY t.d_num
                   ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)
           ) AS sell_price
    FROM trimmed t
    LEFT JOIN prices p USING (store_id, item_id, wm_yr_wk)
),
islands AS (
    SELECT *,
           d_num - ROW_NUMBER() OVER (
               PARTITION BY item_id, store_id, (sales = 0) ORDER BY d_num) AS grp
    FROM priced
),
runs AS (
    SELECT *,
           CASE WHEN sales = 0
                THEN COUNT(*) OVER (PARTITION BY item_id, store_id, (sales = 0), grp)
                ELSE 0 END AS zero_run_len,
           AVG(sales) OVER (PARTITION BY item_id, store_id) AS avg_daily_sales
    FROM islands
)
SELECT
    item_id || '_' || store_id                       AS series_id,
    item_id, dept_id, cat_id, store_id, state_id,
    d_num, date, wm_yr_wk, wday, month, year,
    event_name_1, event_type_1, snap,
    sell_price,
    sales,
    (month = 12 AND day(date) = 25)                  AS is_closed,
    (zero_run_len >= 7 AND avg_daily_sales >= 2)     AS probable_stockout
FROM runs
ORDER BY series_id, d_num;

-- 5. Product master data (one row per item x store)
CREATE OR REPLACE TABLE products AS
SELECT series_id, item_id, dept_id, cat_id, store_id, state_id,
       MIN(date) AS first_date, MAX(date) AS last_date,
       COUNT(*) AS n_days,
       SUM(sales) AS units_sold,
       SUM(sales * sell_price) AS revenue,
       AVG(sell_price) AS avg_price
FROM sales
GROUP BY ALL;

-- 6. Data quality summary, shown in the dashboard and README
CREATE OR REPLACE TABLE data_quality AS
SELECT 'raw rows (item x store x day)'   AS check_name,
       (SELECT COUNT(*) FROM sales_long_raw)::BIGINT AS value
UNION ALL SELECT 'rows kept after cleaning', (SELECT COUNT(*) FROM sales)
UNION ALL SELECT 'series (item x store)', (SELECT COUNT(*) FROM products)
UNION ALL SELECT 'zero-sales days (share %)',
       (SELECT ROUND(100 * AVG((sales = 0)::INT))::BIGINT FROM sales)
UNION ALL SELECT 'store-closed days flagged', (SELECT COUNT(*) FROM sales WHERE is_closed)
UNION ALL SELECT 'probable stock-out days flagged', (SELECT COUNT(*) FROM sales WHERE probable_stockout)
UNION ALL SELECT 'rows still without price', (SELECT COUNT(*) FROM sales WHERE sell_price IS NULL);
