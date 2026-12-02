"""Generate a small SYNTHETIC dataset in the exact M5 file format - for tests only.

The project runs on the real Kaggle M5 (Walmart) data. The Kaggle files can't
be committed to GitHub (size and Kaggle's terms), so the automated tests and
the GitHub Actions build use this generator instead. It is NOT Walmart data;
it only mimics M5's file structure and typical retail behaviour:

* weekly pattern (weekends busier) and yearly seasonality
* SNAP (food stamp) days boosting FOODS sales
* holidays, including Christmas when stores are closed (zero sales)
* weekly prices with occasional promotions and price elasticity
* products launched at different dates (leading zeros, no price yet)
* intermittent slow movers and occasional stock-out streaks

Usage:
    python -m stockplanner.sample_data            # writes to data/sample (test data)
    python -m stockplanner.sample_data --out DIR
"""
from __future__ import annotations

import argparse
import zlib
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from dateutil.easter import easter

from stockplanner.config import load_config

START = date(2011, 1, 29)       # first day of M5 (a Saturday)
N_CALENDAR_DAYS = 1969          # calendar.csv covers d_1 .. d_1969
N_SALES_DAYS = 1941             # sales_train_evaluation covers d_1 .. d_1941

STORES = {"CA_1": "CA", "TX_1": "TX", "WI_1": "WI"}
# department -> (number of items, typical price range, mean demand range)
DEPARTMENTS = {
    "FOODS_1": (20, (1.0, 6.0), (1.0, 12.0)),
    "FOODS_3": (30, (0.5, 5.0), (2.0, 30.0)),
    "HOUSEHOLD_1": (25, (2.0, 15.0), (0.5, 8.0)),   # e.g. detergent, cleaners
    "HOUSEHOLD_2": (15, (3.0, 25.0), (0.2, 3.0)),   # e.g. razors, personal care
    "HOBBIES_1": (15, (2.0, 30.0), (0.1, 3.0)),
}

SNAP_DAYS = {
    "CA": set(range(1, 11)),
    "TX": {1, 3, 5, 6, 7, 9, 11, 12, 13, 15},
    "WI": {2, 3, 5, 6, 8, 9, 11, 12, 14, 15},
}


# ---------------------------------------------------------------------
# calendar
# ---------------------------------------------------------------------
def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    """n-th given weekday (Mon=0) of a month; n=-1 for the last one."""
    if n > 0:
        d = date(year, month, 1)
        d += timedelta(days=(weekday - d.weekday()) % 7)
        return d + timedelta(weeks=n - 1)
    nxt = date(year + (month == 12), month % 12 + 1, 1)
    d = nxt - timedelta(days=1)
    return d - timedelta(days=(d.weekday() - weekday) % 7)


def _events_for_year(year: int) -> dict[date, tuple[str, str]]:
    return {
        _nth_weekday(year, 2, 6, 1): ("SuperBowl", "Sporting"),
        date(year, 2, 14): ("ValentinesDay", "Cultural"),
        easter(year): ("Easter", "Cultural"),
        _nth_weekday(year, 5, 6, 2): ("Mother's day", "Cultural"),
        _nth_weekday(year, 5, 0, -1): ("MemorialDay", "National"),
        _nth_weekday(year, 6, 6, 3): ("Father's day", "Cultural"),
        date(year, 7, 4): ("IndependenceDay", "National"),
        _nth_weekday(year, 9, 0, 1): ("LaborDay", "National"),
        date(year, 10, 31): ("Halloween", "Cultural"),
        _nth_weekday(year, 11, 3, 4): ("Thanksgiving", "National"),
        date(year, 12, 25): ("Christmas", "National"),
        date(year, 1, 1): ("NewYear", "National"),
    }


def make_calendar() -> pd.DataFrame:
    dates = [START + timedelta(days=i) for i in range(N_CALENDAR_DAYS)]
    events: dict[date, tuple[str, str]] = {}
    for y in range(2011, 2017):
        events.update(_events_for_year(y))

    rows = []
    for i, d in enumerate(dates):
        week_idx = i // 7                       # Walmart weeks start on Saturday
        fiscal_year = 11 + week_idx // 52
        week_no = week_idx % 52 + 1
        ev = events.get(d, (None, None))
        rows.append(
            {
                "date": d.isoformat(),
                "wm_yr_wk": int(f"1{fiscal_year:02d}{week_no:02d}"),
                "weekday": d.strftime("%A"),
                "wday": (d.weekday() + 2) % 7 + 1,  # Saturday=1 ... Friday=7
                "month": d.month,
                "year": d.year,
                "d": f"d_{i + 1}",
                "event_name_1": ev[0],
                "event_type_1": ev[1],
                "event_name_2": None,
                "event_type_2": None,
                "snap_CA": int(d.day in SNAP_DAYS["CA"]),
                "snap_TX": int(d.day in SNAP_DAYS["TX"]),
                "snap_WI": int(d.day in SNAP_DAYS["WI"]),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------
# prices and sales
# ---------------------------------------------------------------------
def make_sales_and_prices(calendar: pd.DataFrame, seed: int = 2016):
    rng = np.random.default_rng(seed)
    cal = calendar.iloc[:N_CALENDAR_DAYS].reset_index(drop=True)
    dates = pd.to_datetime(cal["date"])
    t = np.arange(N_CALENDAR_DAYS)
    weeks = cal["wm_yr_wk"].to_numpy()
    unique_weeks, week_pos = np.unique(weeks, return_inverse=True)

    dow = dates.dt.dayofweek.to_numpy()             # Mon=0 .. Sun=6
    weekly = np.array([0.90, 0.85, 0.85, 0.90, 1.05, 1.25, 1.30])[dow]
    yearly_phase = 2 * np.pi * dates.dt.dayofyear.to_numpy() / 365.25
    is_christmas = (dates.dt.month.eq(12) & dates.dt.day.eq(25)).to_numpy()

    sales_rows, price_rows = [], []
    for store, state in STORES.items():
        store_scale = {"CA": 1.15, "TX": 0.95, "WI": 0.90}[state]
        snap = cal[f"snap_{state}"].to_numpy()
        for dept, (n_items, (p_lo, p_hi), (m_lo, m_hi)) in DEPARTMENTS.items():
            cat = dept.rsplit("_", 1)[0]
            for k in range(1, n_items + 1):
                item_id = f"{dept}_{k:03d}"
                item_rng = np.random.default_rng(zlib.crc32(f"{item_id}-{seed}".encode()))
                # item-level characteristics are shared across stores
                base_price = round(float(item_rng.uniform(p_lo, p_hi)), 2)
                base_rate = float(np.exp(item_rng.uniform(np.log(m_lo), np.log(m_hi))))
                elasticity = float(item_rng.uniform(-2.5, -1.0))
                season_amp = float(item_rng.uniform(0.0, 0.35))
                season_shift = float(item_rng.uniform(0, 2 * np.pi))
                trend = float(item_rng.normal(0, 0.25))     # change over full period
                launch = int(item_rng.choice([0] * 7 + list(range(30, 1400, 50))))

                # weekly price with promotions (store specific)
                week_price = np.full(len(unique_weeks), base_price)
                week_price *= 1 + np.cumsum(rng.normal(0.0004, 0.002, len(unique_weeks)))
                promo = rng.random(len(unique_weeks)) < 0.06
                week_price[promo] *= rng.uniform(0.70, 0.90, promo.sum())
                week_price = np.round(week_price, 2)
                launch_week = week_pos[launch]
                for wi in range(launch_week, len(unique_weeks)):
                    price_rows.append((store, item_id, int(unique_weeks[wi]), float(week_price[wi])))

                daily_price = week_price[week_pos]
                rate = (
                    base_rate * store_scale * weekly
                    * (1 + season_amp * np.sin(yearly_phase + season_shift))
                    * (1 + trend * t / N_CALENDAR_DAYS)
                    * (daily_price / base_price) ** elasticity
                )
                if cat == "FOODS":
                    rate = rate * np.where(snap == 1, 1.15, 1.0)
                rate = np.clip(rate, 0.01, None)

                # negative binomial noise = over-dispersed counts
                dispersion = 6.0 if base_rate > 1 else 1.5
                lam = rng.gamma(dispersion, rate / dispersion)
                y = rng.poisson(lam).astype(np.int32)

                y[:launch] = 0
                y[is_christmas] = 0
                for _ in range(rng.poisson(1.5)):       # stock-out streaks
                    s = int(rng.integers(launch, N_SALES_DAYS - 15))
                    y[s : s + int(rng.integers(3, 12))] = 0

                sales_rows.append(
                    [f"{item_id}_{store}_evaluation", item_id, dept, cat, store, state]
                    + y[:N_SALES_DAYS].tolist()
                )

    day_cols = [f"d_{i}" for i in range(1, N_SALES_DAYS + 1)]
    sales = pd.DataFrame(
        sales_rows, columns=["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"] + day_cols
    )
    prices = pd.DataFrame(price_rows, columns=["store_id", "item_id", "wm_yr_wk", "sell_price"])
    return sales, prices


def generate(out_dir: Path, seed: int = 2016) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    calendar = make_calendar()
    sales, prices = make_sales_and_prices(calendar, seed=seed)
    calendar.to_csv(out_dir / "calendar.csv", index=False)
    prices.to_csv(out_dir / "sell_prices.csv", index=False)
    sales.to_csv(out_dir / "sales_train_evaluation.csv", index=False)
    print(
        f"Sample M5-format data written to {out_dir}: "
        f"{len(sales)} series x {N_SALES_DAYS} days, {len(prices):,} price rows"
    )
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=None, help="output folder")
    parser.add_argument("--seed", type=int, default=2016)
    args = parser.parse_args()
    out = args.out or load_config().path("sample_dir")
    generate(out, seed=args.seed)


if __name__ == "__main__":
    main()
