#!/usr/bin/env bash
# deploy_commands.sh - build the scoring container, create a Cloud Run job,
# and schedule it every Friday 18:00 IST (before Monday's look-ahead meeting).
# Run step by step the first time so you can read each output.
set -euo pipefail
: "${PROJECT_ID:?set PROJECT_ID}"
REGION="${REGION:-asia-south1}"
REPO=construction-delay
IMAGE="$REGION-docker.pkg.dev/$PROJECT_ID/$REPO/scorer:latest"
SA="delay-scorer@$PROJECT_ID.iam.gserviceaccount.com"

# 0. enable services (one time)
gcloud services enable run.googleapis.com cloudscheduler.googleapis.com \
  artifactregistry.googleapis.com cloudbuild.googleapis.com bigquery.googleapis.com

# 1. service account with least privilege: write to BigQuery only
gcloud iam service-accounts create delay-scorer --display-name="Delay scoring job" || true
gcloud projects add-iam-policy-binding "$PROJECT_ID" --member="serviceAccount:$SA" --role=roles/bigquery.dataEditor
gcloud projects add-iam-policy-binding "$PROJECT_ID" --member="serviceAccount:$SA" --role=roles/bigquery.jobUser

# 2. build and push the image (run from repo root)
gcloud artifacts repositories create "$REPO" --repository-format=docker --location="$REGION" || true
gcloud builds submit --tag "$IMAGE" -f deploy/Dockerfile .   # or: docker build + docker push

# 3. create (or update) the Cloud Run job
gcloud run jobs deploy delay-scorer --image "$IMAGE" --region "$REGION" \
  --service-account "$SA" --memory 1Gi --task-timeout 900 --max-retries 1

# 4. schedule: every Friday 18:00 India time
gcloud scheduler jobs create http delay-scorer-weekly --location "$REGION" \
  --schedule "0 18 * * 5" --time-zone "Asia/Kolkata" \
  --uri "https://$REGION-run.googleapis.com/apis/run.googleapis.com/v1/namespaces/$PROJECT_ID/jobs/delay-scorer:run" \
  --http-method POST --oauth-service-account-email "$SA"

# 5. test it now
gcloud run jobs execute delay-scorer --region "$REGION" --wait
