#!/usr/bin/env bash
# load_to_bigquery.sh
# Uploads data/raw/*.csv to Cloud Storage and loads each file into BigQuery dataset `raw`.
# Prerequisites: gcloud CLI installed, `gcloud auth login`, billing enabled on the project.
# Usage: PROJECT_ID=my-gcp-project BUCKET=my-bucket-name bash scripts/load_to_bigquery.sh
set -euo pipefail

: "${PROJECT_ID:?set PROJECT_ID}"
: "${BUCKET:?set BUCKET}"
LOCATION="${LOCATION:-asia-south1}"     # Mumbai region: keeps client data in India

gcloud config set project "$PROJECT_ID"

# 1. one-time setup: bucket + datasets (raw -> staging -> marts)
gsutil ls -b "gs://$BUCKET" >/dev/null 2>&1 || gsutil mb -l "$LOCATION" "gs://$BUCKET"
for ds in raw staging marts; do
  bq --location="$LOCATION" show "$PROJECT_ID:$ds" >/dev/null 2>&1 || \
    bq --location="$LOCATION" mk --dataset "$PROJECT_ID:$ds"
done

# 2. upload and load every CSV (replace = idempotent reruns)
for f in data/raw/*.csv; do
  table=$(basename "$f" .csv)
  gsutil cp "$f" "gs://$BUCKET/raw/$table/$(date +%Y%m%d)/$table.csv"
  bq load --replace --source_format=CSV --skip_leading_rows=1 --autodetect \
    "$PROJECT_ID:raw.$table" "gs://$BUCKET/raw/$table/$(date +%Y%m%d)/$table.csv"
  echo "loaded raw.$table"
done

bq query --use_legacy_sql=false \
  "SELECT table_name, row_count FROM \`$PROJECT_ID.raw.__TABLES__\` ORDER BY table_name" || true
