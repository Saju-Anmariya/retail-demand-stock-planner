"""Integration tests: cleaning SQL, features and the full pipeline on sample data."""
import duckdb
import numpy as np
import pandas as pd
import pytest

from stockplanner import data, forecast
from stockplanner.features import add_features


def test_missing_files_give_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="kaggle"):
        data.find_m5_files(tmp_path)


def test_cleaning_removes_leading_zeros_and_flags(cfg, sample_dir):
    con = duckdb.connect()
    data.build_warehouse(cfg, sample_dir, con)
    # no series starts with a zero (days before launch are removed)
    first = con.execute("""
        SELECT series_id, arg_min(sales, d_num) AS first_sales,
               MIN(d_num) AS first_d
        FROM sales GROUP BY series_id""").df()
    window_start = con.execute("SELECT MIN(d_num) FROM sales").fetchone()[0]
    launched_in_window = first[first["first_d"] > window_start]
    assert len(launched_in_window) > 0
    assert (launched_in_window["first_sales"] > 0).all()
    # Christmas flagged, prices filled
    assert con.execute("SELECT COUNT(*) FROM sales WHERE is_closed AND sales > 0").fetchone()[0] == 0
    assert con.execute("SELECT COUNT(*) FROM sales WHERE sell_price IS NULL").fetchone()[0] == 0
    # one row per series per day
    dup = con.execute("SELECT COUNT(*) - COUNT(DISTINCT (series_id, d_num)) FROM sales").fetchone()[0]
    assert dup == 0


def test_store_filter(cfg, sample_dir):
    con = duckdb.connect()
    cfg.data["stores"] = ["TX_1"]
    try:
        data.build_warehouse(cfg, sample_dir, con)
    finally:
        cfg.data["stores"] = []
    stores = con.execute("SELECT DISTINCT store_id FROM sales").fetchall()
    assert stores == [("TX_1",)]


def test_features_never_leak_the_future():
    """lag/rolling features for day t may only use sales from day t-28 or earlier."""
    n = 120
    df = pd.DataFrame({
        "series_id": "s", "item_id": "i", "dept_id": "d", "cat_id": "c", "store_id": "S",
        "state_id": "CA", "event_name_1": "none", "event_type_1": "none",
        "d_num": np.arange(n), "date": pd.date_range("2015-01-01", periods=n),
        "wday": 1, "month": 1, "snap": 0, "sell_price": 1.0,
        "sales": np.arange(n, dtype=float), "is_closed": False, "probable_stockout": False,
    })
    out = add_features(df, lags=[28, 35], windows=[7], horizon=28)
    row = out.iloc[100]
    assert row["lag_28"] == 72
    assert row["rmean_7"] == pytest.approx(np.mean(np.arange(66, 73)))   # days 66..72


def test_score_metrics():
    m = forecast.score(np.array([10, 0, 10]), np.array([8, 1, 12]))
    assert m["MAE"] == pytest.approx(5 / 3)
    assert m["WAPE_%"] == pytest.approx(25.0)
    assert m["Bias_%"] == pytest.approx(5.0)


def test_full_pipeline_outputs(warehouse, cfg):
    con = duckdb.connect(str(warehouse), read_only=True)
    tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
    for t in ("sales", "forecast", "backtest", "metrics", "inventory_plan", "v_at_risk", "run_info"):
        assert t in tables, t

    fc = con.execute("SELECT * FROM forecast").df()
    n_series = con.execute("SELECT COUNT(*) FROM products").fetchone()[0]
    assert len(fc) == n_series * cfg.forecast["horizon_days"]
    assert (fc["forecast"] >= 0).all() and fc["forecast"].notna().all()

    plan = con.execute("SELECT * FROM inventory_plan").df()
    assert len(plan) == n_series
    assert (plan["reorder_point"] >= plan["safety_stock"]).all()
    assert plan["risk_level"].isin(
        ["Critical - runs out before resupply", "High - reorder now",
         "Medium - reorder at next review", "OK", "Overstock"]).all()


def test_model_beats_naive_baseline(warehouse):
    con = duckdb.connect(str(warehouse), read_only=True)
    m = con.execute("SELECT * FROM metrics").df().set_index("model")
    assert m.loc["LightGBM (this project)", "RMSE"] < m.loc["Naive (repeat last month)", "RMSE"]
    assert m.loc["LightGBM (this project)", "Monthly_WAPE_%"] < m.loc["Naive (repeat last month)", "Monthly_WAPE_%"]


def test_event_distance():
    from stockplanner.features import _event_distance
    nxt, prev = _event_distance(np.array([10, 20]), np.array([5, 10, 15, 25]), cap=60)
    assert nxt.tolist() == [5, 0, 5, 60]
    assert prev.tolist() == [60, 0, 5, 5]

