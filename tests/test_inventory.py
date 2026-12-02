"""Unit tests for the stock-planning maths."""
import math

import numpy as np
import pandas as pd
import pytest

from stockplanner import inventory

INV_CFG = {
    "service_level_by_abc": {"A": 0.98, "B": 0.95, "C": 0.90},
    "lead_time_days_by_category": {"FOODS": 5, "HOUSEHOLD": 7},
    "lead_time_std_days_by_category": {"FOODS": 0.0, "HOUSEHOLD": 1.0},
    "review_period_days": 7,
    "overstock_days_of_cover": 60,
}


def _inputs(on_hand: dict, daily: float = 10.0, sigma: float = 3.0, cat: str = "FOODS"):
    ids = list(on_hand)
    products = pd.DataFrame({
        "series_id": ids, "item_id": ids, "dept_id": f"{cat}_1", "cat_id": cat, "store_id": "CA_1",
    })
    dates = pd.date_range("2016-05-23", periods=28)
    forecast = pd.DataFrame([
        {"series_id": s, "d_num": 1942 + i, "date": d, "forecast": daily, "sell_price": 2.0}
        for s in ids for i, d in enumerate(dates)
    ])
    sig = pd.Series(sigma, index=ids)
    abc = pd.Series("B", index=ids)
    return forecast, products, pd.Series(on_hand, dtype=float), sig, abc


def test_z_values_match_textbook():
    assert inventory.z_value(0.95) == pytest.approx(1.645, abs=1e-3)
    assert inventory.z_value(0.98) == pytest.approx(2.054, abs=1e-3)


def test_safety_stock_and_reorder_point_formula():
    fc, prod, oh, sig, abc = _inputs({"X": 100})
    plan = inventory.build_plan(fc, prod, oh, sig, abc, INV_CFG).set_index("series_id")
    L, z = 5, inventory.z_value(0.95)
    expected_ss = z * math.sqrt(L * 3.0**2)           # sigma_L = 0 for FOODS
    assert plan.loc["X", "safety_stock"] == pytest.approx(expected_ss, abs=0.01)
    assert plan.loc["X", "demand_lead_time"] == pytest.approx(50)
    assert plan.loc["X", "reorder_point"] == pytest.approx(50 + expected_ss, abs=0.01)


def test_lead_time_variability_increases_safety_stock():
    fc, prod, oh, sig, abc = _inputs({"X": 100}, cat="HOUSEHOLD")
    plan = inventory.build_plan(fc, prod, oh, sig, abc, INV_CFG).set_index("series_id")
    z, L, d, sL = inventory.z_value(0.95), 7, 10.0, 1.0
    assert plan.loc["X", "safety_stock"] == pytest.approx(
        z * math.sqrt(L * 9 + d**2 * sL**2), abs=0.01)


def test_risk_levels():
    # demand 10/day, lead time 5 -> D_L = 50, ROP ~ 61
    fc, prod, oh, sig, abc = _inputs({"empty": 0, "low": 55, "medium": 100, "ok": 300, "over": 2000})
    plan = inventory.build_plan(fc, prod, oh, sig, abc, INV_CFG).set_index("series_id")
    assert plan.loc["empty", "risk_level"].startswith("Critical")
    assert plan.loc["low", "risk_level"].startswith("High")
    assert plan.loc["medium", "risk_level"].startswith("Medium")
    assert plan.loc["ok", "risk_level"] == "OK"
    assert plan.loc["over", "risk_level"] == "Overstock"
    # only products at/below the reorder point get an order
    assert plan.loc["low", "suggested_order_qty"] > 0
    assert plan.loc["ok", "suggested_order_qty"] == 0


def test_order_brings_stock_to_order_up_to_level():
    fc, prod, oh, sig, abc = _inputs({"X": 20})
    p = inventory.build_plan(fc, prod, oh, sig, abc, INV_CFG).set_index("series_id").loc["X"]
    assert p["suggested_order_qty"] == math.ceil(p["order_up_to"] - p["on_hand"])
    assert p["order_up_to"] == pytest.approx(120 + p["safety_stock"], abs=0.01)   # (5+7)*10 + SS


def test_stockout_date_is_first_day_stock_runs_out():
    fc, prod, oh, sig, abc = _inputs({"X": 35})        # 10/day -> runs out on day 4
    p = inventory.build_plan(fc, prod, oh, sig, abc, INV_CFG).set_index("series_id").loc["X"]
    assert p["stockout_day"] == 4
    assert pd.Timestamp(p["stockout_date"]) == pd.Timestamp("2016-05-26")
    assert p["days_of_cover"] == pytest.approx(3.5)


def test_higher_service_level_means_more_safety_stock():
    fc, prod, oh, sig, abc = _inputs({"X": 100})
    low = inventory.build_plan(fc, prod, oh, sig, abc, INV_CFG, service_levels={"A": .9, "B": .9, "C": .9})
    high = inventory.build_plan(fc, prod, oh, sig, abc, INV_CFG, service_levels={"A": .99, "B": .99, "C": .99})
    assert high["safety_stock"].iloc[0] > low["safety_stock"].iloc[0]


def test_abc_classification():
    rev = pd.DataFrame({
        "series_id": list("abcde"), "store_id": "S",
        "revenue": [500, 300, 100, 60, 40],   # cumulative share before: 0, .5, .8, .9, .96
    })
    abc = inventory.abc_classes(rev, {"A": 0.80, "B": 0.95})
    assert abc.to_dict() == {"a": "A", "b": "A", "c": "B", "d": "B", "e": "C"}


def test_simulated_stock_is_reproducible():
    avg = pd.Series({"x": 5.0, "y": 2.0, "z": 0.0})
    cfg = {"seed": 1, "min_days_of_cover": 3, "max_days_of_cover": 50,
           "zero_stock_share": 0.03, "overstock_share": 0.08}
    a, b = inventory.simulate_on_hand(avg, cfg), inventory.simulate_on_hand(avg, cfg)
    assert a.equals(b)
    assert a["z"] == 0 and (a >= 0).all()


def test_missing_lead_time_raises():
    fc, prod, oh, sig, abc = _inputs({"X": 10}, cat="HOBBIES")
    with pytest.raises(ValueError, match="No lead time"):
        inventory.build_plan(fc, prod, oh, sig, abc, INV_CFG)


def test_normal_cdf():
    assert inventory.normal_cdf(np.array([0.0]))[0] == pytest.approx(0.5)
    assert inventory.normal_cdf(np.array([1.645]))[0] == pytest.approx(0.95, abs=1e-3)


def test_products_without_recent_sales_are_flagged_not_blocked():
    fc, prod, oh, sig, abc = _inputs({"quiet": 0, "normal": 0})
    cfg = {**INV_CFG, "flag_no_sales_days": 56}
    plan = inventory.build_plan(fc, prod, oh, sig, abc, cfg,
                                days_without_sales=pd.Series({"quiet": 90, "normal": 1})).set_index("series_id")
    assert bool(plan.loc["quiet", "check_supply"]) and not bool(plan.loc["normal", "check_supply"])
    # the forecast-based plan still applies (it's a stock-out until proven otherwise)
    assert plan.loc["quiet", "risk_level"].startswith("Critical")
