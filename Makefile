PY ?= python3
VENV = .venv
BIN = $(VENV)/bin

.PHONY: setup data pipeline dashboard test clean

setup:            ## create the virtual env and install everything
	$(PY) -m venv $(VENV)
	$(BIN)/pip install --upgrade pip
	$(BIN)/pip install -r requirements.txt

data:             ## download the Walmart M5 data from Kaggle into data/raw
	PATH="$(BIN):$$PATH" bash scripts/download_m5.sh

pipeline:         ## clean -> forecast -> stock plan on the M5 data
	$(BIN)/python -m stockplanner.pipeline

dashboard:        ## open the Streamlit dashboard
	$(BIN)/streamlit run streamlit_app.py

test:             ## run the test suite (uses small synthetic test data)
	$(BIN)/python -m pytest -q

clean:            ## remove generated results
	rm -rf data/sample data/*.duckdb
