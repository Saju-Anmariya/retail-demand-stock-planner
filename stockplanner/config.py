"""Load and validate config.yaml."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = PROJECT_ROOT / "config.yaml"
SQL_DIR = PROJECT_ROOT / "sql"


@dataclass
class Config:
    raw: dict[str, Any]

    # ---- convenience accessors -------------------------------------
    @property
    def data(self) -> dict[str, Any]:
        return self.raw["data"]

    @property
    def forecast(self) -> dict[str, Any]:
        return self.raw["forecast"]

    @property
    def inventory(self) -> dict[str, Any]:
        return self.raw["inventory"]

    def path(self, key: str) -> Path:
        """Resolve a path from the `data` section relative to the project root."""
        p = Path(self.data[key])
        return p if p.is_absolute() else PROJECT_ROOT / p


def load_config(path: str | Path | None = None) -> Config:
    path = Path(path) if path else DEFAULT_CONFIG
    with open(path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)

    # lets tests / deployments point the app at another warehouse file
    if os.environ.get("STOCKPLANNER_WAREHOUSE"):
        raw["data"]["warehouse"] = os.environ["STOCKPLANNER_WAREHOUSE"]

    for section in ("data", "forecast", "inventory"):
        if section not in raw:
            raise ValueError(f"config is missing the '{section}' section")

    horizon = raw["forecast"]["horizon_days"]
    if min(raw["forecast"]["lags"]) < horizon:
        raise ValueError(
            "All lags must be >= horizon_days so the whole month can be "
            "forecast in one pass without feeding predictions back in."
        )
    for level in raw["inventory"]["service_level_by_abc"].values():
        if not 0.5 <= level < 1:
            raise ValueError("service levels must be between 0.5 and 0.999")
    return Config(raw)
