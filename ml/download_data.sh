#!/usr/bin/env bash
# Fetch the two public datasets into ml/data/raw.
set -euo pipefail
cd "$(dirname "$0")/data"
mkdir -p raw/uci
curl -sSL -o raw/indian.parquet \
  "https://huggingface.co/datasets/Ridham115/indian-scam-sms-synthetic-audited/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet"
curl -sSL -o raw/smsspam.zip "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
unzip -o -q raw/smsspam.zip -d raw/uci
echo "datasets saved in ml/data/raw"
