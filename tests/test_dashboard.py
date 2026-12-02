"""Smoke test: the Streamlit app renders and the what-if controls work."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "streamlit_app.py")


def test_dashboard_renders_and_reacts(warehouse, monkeypatch):
    monkeypatch.setenv("STOCKPLANNER_WAREHOUSE", str(warehouse))   # never touch the real results
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception
    assert "At risk of running out" in [m.label for m in at.metric]

    at.slider(key="sl_A").set_value(0.995).run()
    assert not at.exception
    at.multiselect[0].set_value([at.multiselect[0].options[0]]).run()
    assert not at.exception
    at.selectbox[0].set_value(at.selectbox[0].options[1]).run()
    assert not at.exception


def test_dashboard_without_results_shows_instructions(tmp_path, monkeypatch):
    monkeypatch.setenv("STOCKPLANNER_WAREHOUSE", str(tmp_path / "missing.duckdb"))
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert "download" in at.warning[0].value.lower()
