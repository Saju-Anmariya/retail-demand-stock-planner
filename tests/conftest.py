"""Shared fixtures. The tests use small SYNTHETIC data in the M5 file format,
so they run anywhere (including GitHub Actions) without the Kaggle files."""
from pathlib import Path

import pytest

from stockplanner.config import load_config
from stockplanner.pipeline import run
from stockplanner.sample_data import generate


@pytest.fixture(scope="session")
def sample_dir(tmp_path_factory) -> Path:
    return generate(tmp_path_factory.mktemp("m5"))


@pytest.fixture(scope="session")
def cfg(tmp_path_factory, sample_dir):
    cfg = load_config()
    cfg.data["sample_dir"] = str(sample_dir)
    cfg.data["warehouse"] = str(tmp_path_factory.mktemp("wh") / "warehouse.duckdb")
    cfg.forecast["lightgbm"]["num_boost_round"] = 150       # keep CI fast
    return cfg


@pytest.fixture(scope="session")
def warehouse(cfg) -> Path:
    run(cfg, sample=True)
    return Path(cfg.data["warehouse"])
