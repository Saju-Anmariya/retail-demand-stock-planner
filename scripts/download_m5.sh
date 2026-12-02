#!/usr/bin/env bash
# Download the M5 Forecasting (Walmart) data from Kaggle into data/raw.
#
# One-time setup:
#   1. Sign in to Kaggle and open
#      https://www.kaggle.com/competitions/m5-forecasting-accuracy/rules
#      -> click "I Understand and Accept" (without it, the download fails with 403).
#   2. Kaggle -> Settings -> API -> "Create New Token".
#      * Older accounts get a kaggle.json file:
#          mkdir -p ~/.kaggle && mv ~/Downloads/kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json
#      * Newer accounts get an API token string:
#          export KAGGLE_API_TOKEN=<your token>
#
# No CLI? Download m5-forecasting-accuracy.zip from the competition's "Data" tab
# and drop the zip into data/raw/ - the pipeline unpacks it automatically.
set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p data/raw

if ! command -v kaggle >/dev/null 2>&1; then
  echo "The Kaggle CLI is missing. Activate the virtual env (source .venv/bin/activate)"
  echo "or install it with:  pip install kaggle"
  exit 1
fi

if [[ ! -f ~/.kaggle/kaggle.json && -z "${KAGGLE_API_TOKEN:-}" && ! -f ~/.kaggle/access_token ]]; then
  echo "No Kaggle credentials found - see the setup steps at the top of this script."
  exit 1
fi

echo "Downloading m5-forecasting-accuracy (~45 MB zipped, ~450 MB unzipped)..."
if ! kaggle competitions download -c m5-forecasting-accuracy -p data/raw; then
  echo
  echo "Download failed. If the error is 403 Forbidden, accept the competition rules first:"
  echo "  https://www.kaggle.com/competitions/m5-forecasting-accuracy/rules"
  exit 1
fi

unzip -o -q data/raw/m5-forecasting-accuracy.zip -d data/raw
rm -f data/raw/m5-forecasting-accuracy.zip

echo "Done. Files in data/raw:"
ls -lh data/raw/*.csv
