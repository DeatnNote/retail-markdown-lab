-- Merchandising reporting on the history tables (DuckDB; BigQuery needs only minor syntax changes).
-- sales_weekly: one row per season x item x store x size x week, with begin_inventory and units_sold.

CREATE OR REPLACE VIEW sales_weekly AS SELECT * FROM read_parquet('data/sales_weekly.parquet');
CREATE OR REPLACE VIEW items        AS SELECT * FROM read_parquet('data/items.parquet');
CREATE OR REPLACE VIEW stores       AS SELECT * FROM read_parquet('data/stores.parquet');

-- name: sell_through_by_category
-- cumulative sell-through (units sold / units received) by category and week
WITH wk AS (
  SELECT s.season, i.category, s.week, SUM(s.units_sold) AS units
  FROM sales_weekly s JOIN items i USING (item_id) GROUP BY 1, 2, 3),
rcv AS (
  SELECT s.season, i.category, SUM(s.begin_inventory) AS received
  FROM sales_weekly s JOIN items i USING (item_id) WHERE s.week = 0 GROUP BY 1, 2)
SELECT wk.season, wk.category, wk.week,
       SUM(wk.units) OVER (PARTITION BY wk.season, wk.category ORDER BY wk.week) / rcv.received AS cum_sell_through
FROM wk JOIN rcv USING (season, category) ORDER BY 1, 2, 3;

-- name: stockout_rate_by_size_region
-- share of store-size-weeks with no stock, or that sold out during the week (demand was censored)
SELECT st.region, s.size,
       AVG(CASE WHEN s.begin_inventory = 0 THEN 1 ELSE 0 END) AS out_of_stock_share,
       AVG(CASE WHEN s.begin_inventory > 0 AND s.units_sold >= s.begin_inventory THEN 1 ELSE 0 END) AS sold_out_share
FROM sales_weekly s JOIN stores st USING (store_id)
GROUP BY 1, 2 ORDER BY 1, CASE s.size WHEN 'XS' THEN 1 WHEN 'S' THEN 2 WHEN 'M' THEN 3 WHEN 'L' THEN 4 ELSE 5 END;

-- name: weeks_of_supply
-- on-hand at the start of each week divided by the trailing 2-week average sales rate
WITH t AS (
  SELECT season, item_id, week, SUM(begin_inventory) AS on_hand, SUM(units_sold) AS units
  FROM sales_weekly GROUP BY 1, 2, 3)
SELECT season, item_id, week, on_hand,
       on_hand / NULLIF(AVG(units) OVER (PARTITION BY season, item_id ORDER BY week ROWS BETWEEN 2 PRECEDING AND 1 PRECEDING), 0)
         AS weeks_of_supply
FROM t ORDER BY 1, 2, 3;

-- name: markdown_depth_and_timing
-- first week each item was marked down and the share of units sold below full price
WITH s AS (
  SELECT sw.season, sw.item_id, sw.week, SUM(sw.units_sold) AS units, MIN(sw.price / i.full_price) AS price_ratio
  FROM sales_weekly sw JOIN items i USING (item_id) GROUP BY 1, 2, 3)
SELECT season, item_id,
       MIN(week) FILTER (WHERE price_ratio < 0.75) + 1 AS first_markdown_week,
       SUM(units) FILTER (WHERE price_ratio < 0.99)::DOUBLE / SUM(units) AS share_units_discounted,
       1 - SUM(units * price_ratio) / SUM(units) AS avg_discount_on_units
FROM s GROUP BY 1, 2 ORDER BY 1, 2;
