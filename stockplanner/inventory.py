"""Turn a demand forecast into a stock plan.

Key formulas (per product x store)
----------------------------------
    d        = average daily forecast for the coming month
    L        = supplier lead time in days, sigma_L its standard deviation
    sigma_d  = daily forecast error (RMSE measured in the back-test)
    z        = service-level factor, e.g. 95%  -> z = 1.645

    Demand during lead time   D_L = sum of the daily forecasts over the next L days
    Safety stock              SS  = z * sqrt(L * sigma_d^2 + d^2 * sigma_L^2)
    Reorder point             ROP = D_L + SS
    Order-up-to level         OUT = forecast over (L + review period) + SS
    Suggested order           Q   = OUT - on_hand          (when on_hand <= ROP)

The safety-stock formula covers BOTH demand uncertainty and supplier
delivery-time uncertainty.
"""
from __future__ import annotations

import math
import zlib
from statistics import NormalDist

import numpy as np
import pandas as pd

RISK_ORDER = [
    "Critical - runs out before resupply",
    "High - reorder now",
    "Medium - reorder at next review",
    "OK",
    "Overstock",
]
AT_RISK = RISK_ORDER[:2]


def z_value(service_level: float) -> float:
    return NormalDist().inv_cdf(service_level)


def normal_cdf(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return 0.5 * (1 + np.vectorize(math.erf)(x / math.sqrt(2)))


# ---------------------------------------------------------------------
# ABC classification
# ---------------------------------------------------------------------
def abc_classes(revenue: pd.DataFrame, thresholds: dict[str, float]) -> pd.Series:
    """A = products making the first 80% of a store's revenue, B = next 15%, C = rest."""
    df = revenue.sort_values(["store_id", "revenue"], ascending=[True, False]).copy()
    total = df.groupby("store_id")["revenue"].transform("sum").replace(0, np.nan)
    share_before = (df.groupby("store_id")["revenue"].cumsum() - df["revenue"]) / total
    share_before = share_before.fillna(1.0)
    df["abc"] = np.select(
        [share_before < thresholds["A"], share_before < thresholds["B"]], ["A", "B"], "C"
    )
    return df.set_index("series_id")["abc"]


# ---------------------------------------------------------------------
# current stock
# ---------------------------------------------------------------------
def simulate_on_hand(recent_avg: pd.Series, sim_cfg: dict) -> pd.Series:
    """M5 has no inventory data, so we create a reproducible stand-in.

    Each product gets a random 'days of cover' and on-hand = days x recent
    average daily sales. Seeded per product, so results never change between runs.
    """
    out = {}
    for series_id, avg in recent_avg.items():
        rng = np.random.default_rng(zlib.crc32(f"{series_id}-{sim_cfg['seed']}".encode()))
        u = rng.random()
        if u < sim_cfg["zero_stock_share"]:
            days = 0.0
        elif u < sim_cfg["zero_stock_share"] + sim_cfg["overstock_share"]:
            days = rng.uniform(70, 150)
        else:
            days = rng.uniform(sim_cfg["min_days_of_cover"], sim_cfg["max_days_of_cover"])
        units = int(round(days * max(float(avg), 0.0)))
        # a stocked shelf always shows a few units (minimum presentation stock)
        out[series_id] = 0 if days == 0 else max(units, int(sim_cfg.get("min_units", 0)))
    return pd.Series(out, name="on_hand")


# ---------------------------------------------------------------------
# the plan
# ---------------------------------------------------------------------
def build_plan(
    forecast: pd.DataFrame,
    products: pd.DataFrame,
    on_hand: pd.Series,
    sigma: pd.Series,
    abc: pd.Series,
    inv_cfg: dict,
    service_levels: dict[str, float] | None = None,
    lead_times: dict[str, float] | None = None,
    days_without_sales: pd.Series | None = None,
) -> pd.DataFrame:
    """Compute safety stock, reorder point, stock-out date and risk per product.

    `service_levels` / `lead_times` override the config (used by the dashboard
    what-if sliders).
    """
    service_levels = service_levels or inv_cfg["service_level_by_abc"]
    lead_times = lead_times or inv_cfg["lead_time_days_by_category"]
    lt_std = inv_cfg["lead_time_std_days_by_category"]
    review = int(inv_cfg["review_period_days"])

    fc = forecast.sort_values(["series_id", "d_num"]).copy()
    fc["day_ahead"] = fc.groupby("series_id").cumcount() + 1
    fc["cum_forecast"] = fc.groupby("series_id")["forecast"].cumsum()
    horizon = int(fc["day_ahead"].max())

    plan = products.set_index("series_id")[["item_id", "dept_id", "cat_id", "store_id"]].copy()
    plan["abc"] = abc.reindex(plan.index).fillna("C")
    plan["service_level"] = plan["abc"].map(service_levels).astype(float)
    plan["z"] = plan["service_level"].map(z_value)
    plan["lead_time_days"] = plan["cat_id"].map(lead_times).astype(float)
    plan["lead_time_std_days"] = plan["cat_id"].map(lt_std).astype(float)
    plan["review_days"] = review
    if plan["lead_time_days"].isna().any():
        missing = sorted(plan.loc[plan["lead_time_days"].isna(), "cat_id"].unique())
        raise ValueError(f"No lead time configured for categories: {missing}")

    by_series = fc.groupby("series_id")
    plan["forecast_next_28d"] = by_series["forecast"].sum()
    plan["avg_daily_forecast"] = by_series["forecast"].mean()
    plan["price"] = by_series["sell_price"].last()

    # demand over the lead time and over lead time + review period, read from the
    # day-by-day forecast (so promotions / weekdays inside the window count)
    def demand_within(days: pd.Series) -> pd.Series:
        n = days.clip(upper=horizon).round().astype(int).reindex(fc["series_id"]).to_numpy()
        inside = fc["day_ahead"].to_numpy() <= n
        return fc.loc[inside].groupby("series_id")["forecast"].sum().reindex(plan.index).fillna(0)

    plan["demand_lead_time"] = demand_within(plan["lead_time_days"])
    plan["demand_lt_plus_review"] = demand_within(plan["lead_time_days"] + review)

    d = plan["avg_daily_forecast"]
    plan["sigma_daily"] = np.maximum(sigma.reindex(plan.index).fillna(np.sqrt(d)), 0.5 * np.sqrt(d))
    L, sL = plan["lead_time_days"], plan["lead_time_std_days"]
    plan["sigma_lead_time"] = np.sqrt(L * plan["sigma_daily"] ** 2 + d**2 * sL**2)
    plan["safety_stock"] = plan["z"] * plan["sigma_lead_time"]
    plan["reorder_point"] = plan["demand_lead_time"] + plan["safety_stock"]
    plan["order_up_to"] = plan["demand_lt_plus_review"] + plan["safety_stock"]

    plan["on_hand"] = on_hand.reindex(plan.index).fillna(0).astype(float)
    plan["days_of_cover"] = np.where(d > 0, plan["on_hand"] / d.where(d > 0, 1), np.inf)

    # first day where cumulative forecast exceeds stock on hand
    run_out = fc[fc["cum_forecast"] > fc["series_id"].map(plan["on_hand"])]
    first = run_out.groupby("series_id").agg(stockout_day=("day_ahead", "min"), stockout_date=("date", "min"))
    plan = plan.join(first)

    # probability of running out before an order placed TODAY arrives
    with np.errstate(divide="ignore", invalid="ignore"):
        zscore = (plan["on_hand"] - plan["demand_lead_time"]) / plan["sigma_lead_time"]
    plan["stockout_risk_%"] = 100 * (1 - normal_cdf(np.nan_to_num(zscore, nan=10.0)))

    plan["units_short_before_resupply"] = (plan["demand_lead_time"] - plan["on_hand"]).clip(lower=0)
    plan["revenue_at_risk"] = plan["units_short_before_resupply"] * plan["price"].fillna(0)

    reorder_now = plan["on_hand"] <= plan["reorder_point"]
    plan["risk_level"] = np.select(
        [
            plan["on_hand"] < plan["demand_lead_time"],
            reorder_now,
            plan["on_hand"] <= plan["reorder_point"] + plan["demand_lt_plus_review"] - plan["demand_lead_time"],
            plan["days_of_cover"] > inv_cfg["overstock_days_of_cover"],
        ],
        RISK_ORDER[:3] + ["Overstock"],
        "OK",
    )
    plan["suggested_order_qty"] = np.where(
        reorder_now, np.ceil((plan["order_up_to"] - plan["on_hand"]).clip(lower=0)), 0
    ).astype(int)

    # no sales for weeks: usually a long stock-out, sometimes a delisting -> a planner checks
    if days_without_sales is not None:
        plan["days_without_sales"] = days_without_sales.reindex(plan.index).fillna(0).astype(int)
    else:
        plan["days_without_sales"] = 0
    plan["check_supply"] = plan["days_without_sales"] >= int(inv_cfg.get("flag_no_sales_days", 10**6))

    for col in ("forecast_next_28d", "demand_lead_time", "demand_lt_plus_review", "safety_stock",
                "reorder_point", "order_up_to", "sigma_daily", "sigma_lead_time",
                "avg_daily_forecast", "units_short_before_resupply", "revenue_at_risk",
                "stockout_risk_%"):
        plan[col] = plan[col].astype(float).round(2)
    plan["days_of_cover"] = plan["days_of_cover"].replace(np.inf, 999).round(1)
    plan["risk_rank"] = plan["risk_level"].map({r: i for i, r in enumerate(RISK_ORDER)})
    plan = plan.reset_index().rename(columns={"index": "series_id"})
    return plan.sort_values(["risk_rank", "revenue_at_risk", "stockout_risk_%"],
                            ascending=[True, False, False]).reset_index(drop=True)
