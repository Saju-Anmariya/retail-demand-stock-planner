"""Feature engineering for the demand model.

Design choice: every sales-based feature is lagged by at least the forecast
horizon (28 days). That lets ONE model predict all 28 future days in a
single pass ("direct" forecasting) without feeding its own predictions back
in, which is both faster and avoids compounding errors.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

CATEGORICAL = ["item_id", "dept_id", "cat_id", "store_id", "state_id", "event_name_1", "event_type_1"]
TARGET = "sales"


def _event_distance(event_days: np.ndarray, all_days: np.ndarray, cap: int = 60):
    """Days until the next / since the last calendar event (capped)."""
    ev = np.sort(np.asarray(event_days))
    if len(ev) == 0:
        full = np.full(len(all_days), cap, dtype="float32")
        return full, full
    pos = np.searchsorted(ev, all_days)                       # first event >= day
    nxt = np.where(pos < len(ev), ev[np.minimum(pos, len(ev) - 1)] - all_days, cap)
    pos_r = np.searchsorted(ev, all_days, side="right") - 1   # last event <= day
    prev = np.where(pos_r >= 0, all_days - ev[np.maximum(pos_r, 0)], cap)
    return np.minimum(nxt, cap).astype("float32"), np.minimum(prev, cap).astype("float32")


def add_features(df: pd.DataFrame, lags: list[int], windows: list[int], horizon: int,
                 event_days: np.ndarray | None = None) -> pd.DataFrame:
    """Add model features. `df` holds history (and optionally future rows with
    sales = NaN) for many series, one row per series per day. `event_days` are
    the d_num of calendar events (holidays etc.); taken from `df` if omitted."""
    df = df.sort_values(["series_id", "d_num"]).reset_index(drop=True)
    df[TARGET] = df[TARGET].astype("float32")
    g = df.groupby("series_id", sort=False, observed=True)

    # --- demand history -------------------------------------------------
    for lag in lags:
        df[f"lag_{lag}"] = g[TARGET].shift(lag).astype("float32")

    base = df[f"lag_{horizon}"]                      # sales `horizon` days ago
    gb = base.groupby(df["series_id"], sort=False, observed=True)
    for w in windows:
        df[f"rmean_{w}"] = (
            gb.rolling(w, min_periods=max(1, w // 2)).mean().reset_index(level=0, drop=True)
        ).astype("float32")
    df["rstd_28"] = (
        gb.rolling(28, min_periods=7).std().reset_index(level=0, drop=True)
    ).astype("float32")
    # share of zero-sales days in the last 28 known days (intermittency)
    # days since the last sale, as known `horizon` days ago (slow movers / intermittency)
    sold = base.gt(0).groupby(df["series_id"], sort=False, observed=True).cumsum()
    df["days_since_sale"] = (
        df.groupby([df["series_id"], sold], sort=False, observed=True).cumcount()
        .astype("float32").where(base.notna())
    )
    df["zero_share_28"] = (
        (base == 0).astype("float32").groupby(df["series_id"], sort=False, observed=True)
        .rolling(28, min_periods=7).mean().reset_index(level=0, drop=True)
    ).astype("float32")

    # --- price ----------------------------------------------------------
    price = df["sell_price"].astype("float32")
    df["price_rel_item"] = (price / g["sell_price"].transform("mean")).astype("float32")
    df["price_change_7"] = (price / g["sell_price"].shift(7) - 1).astype("float32")
    df["price_vs_regular"] = (price / g["sell_price"].transform("max")).astype("float32")
    dept_store_mean = df.groupby(["dept_id", "store_id", "d_num"], observed=True)["sell_price"].transform("mean")
    df["price_rel_dept"] = (price / dept_store_mean).astype("float32")

    # --- calendar -------------------------------------------------------
    date = pd.to_datetime(df["date"])
    df["day_of_month"] = date.dt.day.astype("int8")
    df["week_of_year"] = date.dt.isocalendar().week.astype("int8")
    df["is_weekend"] = df["wday"].isin([1, 2]).astype("int8")   # M5: 1=Sat, 2=Sun
    df["series_age_days"] = g.cumcount().astype("int32")
    # people shop ahead of holidays: distance to the next / last event
    if event_days is None:
        event_days = df.loc[df["event_name_1"].astype(str) != "none", "d_num"].unique()
    days = df["d_num"].to_numpy()
    df["days_to_event"], df["days_since_event"] = _event_distance(event_days, days)

    for col in CATEGORICAL:
        df[col] = df[col].astype("category")
    return df


def feature_columns(lags: list[int], windows: list[int]) -> list[str]:
    return (
        CATEGORICAL
        + [f"lag_{l}" for l in lags]
        + [f"rmean_{w}" for w in windows]
        + ["rstd_28", "zero_share_28", "days_since_sale"]
        + ["sell_price", "price_rel_item", "price_vs_regular", "price_change_7", "price_rel_dept"]
        + ["wday", "month", "day_of_month", "week_of_year", "is_weekend", "snap", "series_age_days",
           "days_to_event", "days_since_event"]
    )


def training_mask(df: pd.DataFrame, horizon: int) -> pd.Series:
    """Rows usable for training: real observed demand with enough history."""
    return (
        df[TARGET].notna()
        & ~df["is_closed"].astype(bool)
        & ~df["probable_stockout"].astype(bool)
        & df[f"lag_{horizon}"].notna()
        & np.isfinite(df["sell_price"])
    )
