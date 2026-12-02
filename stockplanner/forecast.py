"""LightGBM demand forecast with an honest back-test against simple baselines.

Flow
----
1. Back-test: hide the last 28 days. Train on everything before that
   (early-stopping on the 28 days just before the hidden window), then
   forecast the hidden 28 days and compare with what really sold.
2. Final model: retrain on all data with the best number of trees and
   forecast the next 28 days (the real "next month").

The back-test errors per product are also used later as the forecast
uncertainty (sigma) that drives safety stock.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd

from stockplanner.features import TARGET, add_features, feature_columns, training_mask

log = logging.getLogger(__name__)


@dataclass
class ForecastResult:
    forecast: pd.DataFrame            # next-month daily forecast per series
    backtest: pd.DataFrame            # hidden-month actual vs predictions
    metrics: pd.DataFrame             # model vs baselines
    metrics_by_category: pd.DataFrame
    series_error: pd.DataFrame        # per-series sigma for safety stock
    feature_importance: pd.DataFrame
    best_iteration: int


# ---------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------
def score(actual: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    actual = np.asarray(actual, dtype=float)
    pred = np.asarray(pred, dtype=float)
    err = pred - actual
    total = actual.sum()
    return {
        "RMSE": float(np.sqrt(np.mean(err**2))),
        "MAE": float(np.mean(np.abs(err))),
        # Weighted Absolute Percentage Error: total abs error / total units
        "WAPE_%": float(100 * np.abs(err).sum() / total) if total else np.nan,
        # Bias: + means we over-forecast in total
        "Bias_%": float(100 * err.sum() / total) if total else np.nan,
    }


# ---------------------------------------------------------------------
# model
# ---------------------------------------------------------------------
def _params(cfg_forecast: dict) -> tuple[dict, int, int]:
    p = dict(cfg_forecast["lightgbm"])
    rounds = int(p.pop("num_boost_round"))
    early = int(p.pop("early_stopping_rounds"))
    p.update({"seed": cfg_forecast["random_seed"], "verbosity": -1, "deterministic": True,
              "force_row_wise": True})
    return p, rounds, early


def _fit(train: pd.DataFrame, feats: list[str], params: dict, rounds: int,
         valid: pd.DataFrame | None = None, early: int | None = None) -> lgb.Booster:
    dtrain = lgb.Dataset(train[feats], train[TARGET], free_raw_data=True)
    if valid is None:
        return lgb.train(params, dtrain, num_boost_round=rounds)
    dvalid = lgb.Dataset(valid[feats], valid[TARGET], reference=dtrain)
    return lgb.train(
        params, dtrain, num_boost_round=rounds, valid_sets=[dvalid], valid_names=["valid"],
        callbacks=[lgb.early_stopping(early, verbose=False), lgb.log_evaluation(0)],
    )


def _predict(model: lgb.Booster, frame: pd.DataFrame, feats: list[str], iteration: int | None = None):
    pred = model.predict(frame[feats], num_iteration=iteration)
    pred = np.clip(pred, 0, None)
    return np.where(frame["is_closed"].astype(bool), 0.0, pred)


# ---------------------------------------------------------------------
# main entry point
# ---------------------------------------------------------------------
def run_forecast(sales: pd.DataFrame, future: pd.DataFrame, cfg_forecast: dict,
                 history_days: int, event_days: np.ndarray | None = None) -> ForecastResult:
    H = int(cfg_forecast["horizon_days"])
    lags, windows = cfg_forecast["lags"], cfg_forecast["rolling_windows"]
    feats = feature_columns(lags, windows)
    params, rounds, early = _params(cfg_forecast)

    frame = add_features(pd.concat([sales, future], ignore_index=True), lags, windows, H, event_days)
    last_d = int(sales["d_num"].max())
    cutoff = last_d - H                  # back-test: hide (cutoff, last_d]
    inner = cutoff - H                   # early stopping window: (inner, cutoff]
    usable = training_mask(frame, H)
    in_window = frame["d_num"] > last_d - history_days

    # ---------------- 1. back-test ------------------------------------
    tr = frame[usable & in_window & (frame["d_num"] <= inner)]
    va = frame[usable & (frame["d_num"] > inner) & (frame["d_num"] <= cutoff)]
    log.info("Back-test: training on %s rows, early-stopping on %s rows", f"{len(tr):,}", f"{len(va):,}")
    bt_model = _fit(tr, feats, params, rounds, va, early)
    best_iter = int(bt_model.best_iteration or rounds)
    log.info("Best number of trees: %d", best_iter)

    hold = frame[(frame["d_num"] > cutoff) & (frame["d_num"] <= last_d)].copy()
    hold["forecast"] = _predict(bt_model, hold, feats, best_iter)
    # Baselines a planner might use without any ML:
    hold["naive_last_month"] = hold[f"lag_{H}"].fillna(0)                 # repeat last month
    last_month_avg = (
        frame[(frame["d_num"] > cutoff - H) & (frame["d_num"] <= cutoff)]
        .groupby("series_id", observed=True)[TARGET].mean()
    )
    hold["moving_avg_28"] = hold["series_id"].map(last_month_avg).astype(float).fillna(0)
    if 364 in lags:
        hold["same_period_last_year"] = hold["lag_364"].fillna(hold["moving_avg_28"])
    # score only real demand: skip store-closed days and probable stock-outs
    hold = hold[~hold["is_closed"].astype(bool) & ~hold["probable_stockout"].astype(bool)]
    actual = hold[TARGET].to_numpy()

    models = {"LightGBM (this project)": "forecast",
              "Moving average (last 28 days)": "moving_avg_28",
              "Naive (repeat last month)": "naive_last_month"}
    if "same_period_last_year" in hold:
        models["Same period last year"] = "same_period_last_year"
    # Planners order for the month, so also score the 28-day TOTAL per product
    # ...and at department level (what a manufacturer / distribution centre ships)
    cols = [TARGET] + list(models.values())
    monthly = hold.groupby("series_id", observed=True)[cols].sum()
    dept_month = hold.groupby(["store_id", "dept_id"], observed=True)[cols].sum()
    dept_day = hold.groupby(["store_id", "dept_id", "d_num"], observed=True)[cols].sum()
    rows = []
    for name, col in models.items():
        daily = score(actual, hold[col].to_numpy())
        rows.append({
            "model": name, **daily,
            "Monthly_WAPE_%": score(monthly[TARGET], monthly[col])["WAPE_%"],
            "Dept_daily_WAPE_%": score(dept_day[TARGET], dept_day[col])["WAPE_%"],
            "Dept_monthly_WAPE_%": score(dept_month[TARGET], dept_month[col])["WAPE_%"],
        })
    metrics = pd.DataFrame(rows)
    metrics_by_cat = pd.DataFrame(
        [{"cat_id": cat, **score(g[TARGET], g["forecast"])}
         for cat, g in hold.groupby("cat_id", observed=True)]
    )

    # per-series forecast error -> sigma used for safety stock
    hold["sq_err"] = (hold["forecast"] - hold[TARGET]) ** 2
    series_error = hold.groupby("series_id", observed=True).agg(
        rmse=("sq_err", lambda s: float(np.sqrt(s.mean()))),
        bt_mean_forecast=("forecast", "mean"),
        bt_mean_actual=(TARGET, "mean"),
    ).reset_index()

    # ---------------- 2. final model + next-month forecast -------------
    tr_full = frame[usable & in_window]
    log.info("Final model: training on %s rows with %d trees", f"{len(tr_full):,}", best_iter)
    final_model = _fit(tr_full, feats, params, best_iter)
    fut = frame[frame["d_num"] > last_d].copy()
    fut["forecast"] = _predict(final_model, fut, feats)

    importance = pd.DataFrame({
        "feature": feats,
        "gain": final_model.feature_importance("gain"),
    }).sort_values("gain", ascending=False)
    importance["gain_share_%"] = 100 * importance["gain"] / importance["gain"].sum()

    keep = ["series_id", "item_id", "dept_id", "cat_id", "store_id", "d_num", "date"]
    for df_ in (fut, hold):
        for c in ("item_id", "dept_id", "cat_id", "store_id"):
            df_[c] = df_[c].astype(str)
    backtest_cols = keep + [TARGET, "forecast"] + [c for c in models.values() if c != "forecast"]
    return ForecastResult(
        forecast=fut[keep + ["sell_price", "forecast"]].reset_index(drop=True),
        backtest=hold[backtest_cols].rename(columns={TARGET: "actual"}).reset_index(drop=True),
        metrics=metrics,
        metrics_by_category=metrics_by_cat,
        series_error=series_error,
        feature_importance=importance.reset_index(drop=True),
        best_iteration=best_iter,
    )
