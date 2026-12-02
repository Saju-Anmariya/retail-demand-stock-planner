"""End-to-end pipeline: clean -> forecast -> stock plan -> DuckDB.

Usage
-----
    python -m stockplanner.pipeline                       # Kaggle M5 (Walmart) data in data/raw
    python -m stockplanner.pipeline --config my_config.yaml

    python -m stockplanner.pipeline --test-data           # synthetic data, only for automated tests/CI
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from stockplanner import data, inventory
from stockplanner.config import SQL_DIR, Config, load_config
from stockplanner.forecast import run_forecast
from stockplanner.sample_data import generate as generate_sample

log = logging.getLogger("stockplanner")


def _write(con, name: str, df: pd.DataFrame) -> None:
    con.register("_tmp_df", df)
    con.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT * FROM _tmp_df")
    con.unregister("_tmp_df")


def run(cfg: Config, sample: bool = False) -> dict:
    t0 = time.time()
    source = cfg.path("sample_dir") if sample else cfg.path("raw_dir")
    if sample:
        # synthetic test data: model all three test stores
        cfg.data["stores"] = []
        if not (source / "calendar.csv").exists():
            log.info("Generating synthetic TEST data (not Walmart data) in %s", source)
            generate_sample(source)

    warehouse = cfg.path("warehouse")
    tmp_path = warehouse.with_suffix(".building.duckdb")
    tmp_path.unlink(missing_ok=True)
    con = data.connect(tmp_path)
    try:
        # 1. clean ---------------------------------------------------------
        log.info("Step 1/4  Loading and cleaning data from %s", source)
        quality = data.build_warehouse(cfg, source, con)
        for _, r in quality.iterrows():
            log.info("          %-34s %s", r["check_name"], f"{int(r['value']):,}")
        sales = data.load_sales(con)
        future = data.load_future_frame(con, cfg.forecast["horizon_days"])

        # 2. forecast ------------------------------------------------------
        log.info("Step 2/4  Training LightGBM and back-testing on the last %d days",
                 cfg.forecast["horizon_days"])
        event_days = con.execute("SELECT d_num FROM calendar WHERE event_name_1 <> 'none'").df()["d_num"].to_numpy()
        result = run_forecast(sales, future, cfg.forecast, cfg.data["history_days"], event_days)
        log.info("          Back-test accuracy (lower is better):\n%s",
                 result.metrics.round(2).to_string(index=False))

        # 3. stock plan ----------------------------------------------------
        log.info("Step 3/4  Calculating safety stock, reorder points and risk")
        stats = con.execute(
            """
            SELECT series_id, store_id,
                   SUM(sales * sell_price) FILTER (WHERE d_num > (SELECT MAX(d_num) - 365 FROM sales)) AS revenue,
                   AVG(sales) FILTER (WHERE d_num > (SELECT MAX(d_num) - 28 FROM sales)) AS recent_avg,
                   (SELECT MAX(d_num) FROM sales)
                     - COALESCE(MAX(d_num) FILTER (WHERE sales > 0), MIN(d_num)) AS days_without_sales
            FROM sales GROUP BY series_id, store_id
            """
        ).df()
        stats["revenue"] = stats["revenue"].fillna(0)
        abc = inventory.abc_classes(stats[["series_id", "store_id", "revenue"]], cfg.inventory["abc_thresholds"])
        real_stock = data.load_on_hand(cfg)
        if real_stock is not None:
            log.info("          Using real stock levels from inventory.csv")
            on_hand = real_stock.set_index("series_id")["on_hand"]
            stock_source = "inventory.csv"
        else:
            on_hand = inventory.simulate_on_hand(
                stats.set_index("series_id")["recent_avg"].fillna(0), cfg.inventory["simulate_on_hand"]
            )
            stock_source = "simulated"
        sigma = result.series_error.set_index("series_id")["rmse"]
        products = con.execute("SELECT * FROM products").df()
        no_sales = stats.set_index("series_id")["days_without_sales"]
        # evidence for the "check supply" rule: of the products that had no sales for
        # N days at the back-test cut-off, how many sold again in the next month?
        flag_days, H = int(cfg.inventory["flag_no_sales_days"]), int(cfg.forecast["horizon_days"])
        comeback = con.execute(
            """
            WITH cut AS (SELECT MAX(d_num) - $h AS c FROM sales),
            quiet AS (
                SELECT series_id FROM sales, cut
                GROUP BY series_id, c
                HAVING MIN(d_num) <= c - $n
                   AND SUM(sales) FILTER (WHERE d_num > c - $n AND d_num <= c) = 0
            )
            SELECT COUNT(*) AS quiet,
                   COUNT(*) FILTER (WHERE sold_after > 0) AS came_back
            FROM (SELECT q.series_id, SUM(s.sales) AS sold_after
                  FROM quiet q JOIN sales s USING (series_id), cut
                  WHERE s.d_num > cut.c GROUP BY q.series_id)
            """,
            {"h": H, "n": flag_days},
        ).fetchall()[0]
        log.info("          Back-test check: %d of %d products with %d+ days without sales sold again "
                 "within %d days", comeback[1], comeback[0], flag_days, H)
        plan = inventory.build_plan(result.forecast, products, on_hand, sigma, abc, cfg.inventory,
                                    days_without_sales=no_sales)
        log.info("          %d products flagged 'check supply' (no sales for %d+ days)",
                 int(plan["check_supply"].sum()), cfg.inventory["flag_no_sales_days"])
        counts = plan["risk_level"].value_counts().reindex(inventory.RISK_ORDER, fill_value=0)
        for level, n in counts.items():
            log.info("          %-36s %d products", level, n)

        # 4. save ----------------------------------------------------------
        log.info("Step 4/4  Saving results to %s", warehouse)
        plan_inputs = pd.DataFrame({"series_id": products["series_id"]})
        plan_inputs["on_hand"] = plan_inputs["series_id"].map(on_hand).fillna(0)
        plan_inputs["sigma"] = plan_inputs["series_id"].map(sigma)
        plan_inputs["abc"] = plan_inputs["series_id"].map(abc).fillna("C")
        plan_inputs["days_without_sales"] = plan_inputs["series_id"].map(no_sales).fillna(0).astype(int)

        tables = {
            "forecast": result.forecast,
            "backtest": result.backtest,
            "metrics": result.metrics,
            "metrics_by_category": result.metrics_by_category,
            "feature_importance": result.feature_importance,
            "series_error": result.series_error,
            "plan_inputs": plan_inputs,
            "inventory_plan": plan,
        }
        for name, df in tables.items():
            _write(con, name, df)
        data.run_sql_file(con, SQL_DIR / "02_views.sql")

        last_date = pd.to_datetime(sales["date"]).max()
        info = {
            "run_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"),
            "data_source": "synthetic test data (not Walmart)" if sample else "Kaggle M5 (Walmart)",
            "stock_source": stock_source,
            "stores": sorted(products["store_id"].unique().tolist()),
            "categories": sorted(products["cat_id"].unique().tolist()),
            "n_series": int(len(products)),
            "last_sales_date": last_date.strftime("%Y-%m-%d"),
            "forecast_start": (last_date + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
            "horizon_days": int(cfg.forecast["horizon_days"]),
            "best_iteration": result.best_iteration,
            "no_sales_check": {"quiet_products": int(comeback[0]), "sold_again": int(comeback[1]),
                               "days": flag_days},
            "config": cfg.raw,
            "runtime_seconds": round(time.time() - t0, 1),
        }
        _write(con, "run_info", pd.DataFrame({"key": ["run_info"], "json": [json.dumps(info, default=str)]}))
        con.execute("CHECKPOINT")
    finally:
        con.close()

    # swap in the new warehouse only once everything succeeded
    tmp_path.replace(warehouse)
    log.info("Done in %.0f s.  Start the dashboard with:  streamlit run streamlit_app.py",
             time.time() - t0)
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description="Retail demand forecast & stock planner pipeline")
    parser.add_argument("--config", type=Path, default=None, help="path to config.yaml")
    parser.add_argument("--test-data", dest="sample", action="store_true",
                        help="use synthetic M5-format data (for automated tests/CI only)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")
    for noisy in ("lightgbm",):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    run(load_config(args.config), sample=args.sample)


if __name__ == "__main__":
    main()
