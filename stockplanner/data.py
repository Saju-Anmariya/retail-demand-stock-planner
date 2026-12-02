"""Data layer: load M5 CSVs into a DuckDB warehouse and read them back."""
from __future__ import annotations

import shutil
import zipfile
from pathlib import Path

import duckdb
import pandas as pd

from stockplanner.config import SQL_DIR, Config

SALES_FILES = ("sales_train_evaluation.csv", "sales_train_validation.csv")


# ---------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------
NEEDED = ("calendar.csv", "sell_prices.csv", "sales_train_evaluation.csv", "sales_train_validation.csv")


def _extract_kaggle_zip(folder: Path) -> None:
    """If the user dropped the Kaggle zip into the folder, unpack the files we need."""
    if (folder / "calendar.csv").exists():
        return
    for zpath in sorted(folder.glob("*.zip")):
        with zipfile.ZipFile(zpath) as zf:
            members = [m for m in zf.namelist() if Path(m).name in NEEDED]
            for m in members:
                with zf.open(m) as src, open(folder / Path(m).name, "wb") as dst:
                    shutil.copyfileobj(src, dst)
            if members:
                return


def find_m5_files(folder: Path) -> dict[str, Path]:
    """Locate the M5 files, preferring the longer 'evaluation' sales file."""
    folder = Path(folder)
    if folder.exists():
        _extract_kaggle_zip(folder)
    files = {"calendar": folder / "calendar.csv", "prices": folder / "sell_prices.csv"}
    for name in SALES_FILES:
        if (folder / name).exists():
            files["sales"] = folder / name
            break
    missing = [k for k, p in files.items() if not Path(p).exists()] + (
        [] if "sales" in files else ["sales"]
    )
    if missing:
        raise FileNotFoundError(
            f"M5 files not found in {folder} (missing: {', '.join(missing)}).\n"
            "Download the Walmart data from Kaggle first:\n"
            "  bash scripts/download_m5.sh\n"
            "or download m5-forecasting-accuracy.zip from\n"
            "  https://www.kaggle.com/competitions/m5-forecasting-accuracy/data\n"
            "and put the zip (or the CSV files) into data/raw/."
        )
    return files


def _sql_list_filter(column: str, values: list[str]) -> str:
    """Build a safe `column IN (...)` filter; empty list means no filter."""
    if not values:
        return "TRUE"
    quoted = ", ".join("'" + str(v).replace("'", "''") + "'" for v in values)
    return f"{column} IN ({quoted})"


def run_sql_file(con: duckdb.DuckDBPyConnection, path: Path, **params) -> None:
    # drop full-line comments, fill the {placeholders}, split on ';' at line ends
    lines = [
        ln for ln in path.read_text(encoding="utf-8").splitlines()
        if not ln.strip().startswith("--")
    ]
    sql = "\n".join(lines).format(**params)
    for stmt in sql.split(";\n"):
        if stmt.strip():
            con.execute(stmt)


def lookback_days(cfg: Config) -> int:
    """History needed = training window + longest lag + longest rolling window."""
    f = cfg.forecast
    return cfg.data["history_days"] + max(f["lags"]) + max(f["rolling_windows"]) + f["horizon_days"]


def connect(path: Path, read_only: bool = False) -> duckdb.DuckDBPyConnection:
    path = Path(path)
    if not read_only:
        path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(path), read_only=read_only)
    con.execute("SET enable_progress_bar = false")
    return con


# ---------------------------------------------------------------------
# build the warehouse
# ---------------------------------------------------------------------
def build_warehouse(cfg: Config, source_dir: Path, con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Load + clean the M5 files into DuckDB. Returns the data-quality table."""
    files = find_m5_files(source_dir)
    run_sql_file(
        con,
        SQL_DIR / "01_load_and_clean.sql",
        calendar_csv=files["calendar"].as_posix(),
        prices_csv=files["prices"].as_posix(),
        sales_csv=files["sales"].as_posix(),
        store_filter=_sql_list_filter("store_id", cfg.data.get("stores") or []),
        category_filter=_sql_list_filter("cat_id", cfg.data.get("categories") or []),
        lookback_days=lookback_days(cfg),
    )
    n = con.execute("SELECT COUNT(*) FROM sales").fetchall()[0][0]
    if n == 0:
        raise ValueError(
            "No sales rows left after filtering - check `stores` and `categories` in config.yaml"
        )
    return con.execute("SELECT * FROM data_quality").df()


def load_sales(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    return con.execute("SELECT * FROM sales ORDER BY series_id, d_num").df()


def load_future_frame(con: duckdb.DuckDBPyConnection, horizon: int) -> pd.DataFrame:
    """Calendar + price rows for the next `horizon` days for every series."""
    return con.execute(
        """
        WITH last_day AS (SELECT MAX(d_num) AS d FROM sales),
        last_price AS (
            SELECT series_id, arg_max(sell_price, d_num) AS last_price
            FROM sales WHERE sell_price IS NOT NULL GROUP BY series_id
        ),
        fut AS (
            SELECT * FROM calendar
            WHERE d_num > (SELECT d FROM last_day)
              AND d_num <= (SELECT d FROM last_day) + $h
        )
        SELECT p.series_id, p.item_id, p.dept_id, p.cat_id, p.store_id, p.state_id,
               c.d_num, c.date, c.wm_yr_wk, c.wday, c.month, c.year,
               c.event_name_1, c.event_type_1,
               CASE p.state_id WHEN 'CA' THEN c.snap_CA
                               WHEN 'TX' THEN c.snap_TX
                               ELSE c.snap_WI END AS snap,
               COALESCE(pr.sell_price, lp.last_price) AS sell_price,
               CAST(NULL AS INTEGER) AS sales,
               (c.month = 12 AND day(c.date) = 25) AS is_closed,
               FALSE AS probable_stockout
        FROM products p
        CROSS JOIN fut c
        LEFT JOIN prices pr ON pr.store_id = p.store_id AND pr.item_id = p.item_id
                           AND pr.wm_yr_wk = c.wm_yr_wk
        LEFT JOIN last_price lp ON lp.series_id = p.series_id
        ORDER BY p.series_id, c.d_num
        """,
        {"h": horizon},
    ).df()


def load_on_hand(cfg: Config) -> pd.DataFrame | None:
    """Optional real stock levels from data/raw/inventory.csv."""
    path = cfg.path("raw_dir") / "inventory.csv"
    if not path.exists():
        return None
    inv = pd.read_csv(path)
    required = {"store_id", "item_id", "on_hand"}
    if not required.issubset(inv.columns):
        raise ValueError(f"{path} must have columns {sorted(required)}")
    inv["series_id"] = inv["item_id"] + "_" + inv["store_id"]
    return inv[["series_id", "on_hand"]]
