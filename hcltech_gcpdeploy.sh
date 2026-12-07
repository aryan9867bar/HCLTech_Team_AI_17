#!/usr/bin/env bash
# Deploy ResortIQ to Google Cloud Run.
#
# Cloud Build builds the image from ./Dockerfile (trains the model inside the image),
# pushes it to Artifact Registry and deploys it as a public Cloud Run service.
#
# Usage (from the repo root):
#   ./hcltech_gcpdeploy.sh                 # deploy with the defaults below
#   REGION=us-central1 ./hcltech_gcpdeploy.sh
#   ./hcltech_gcpdeploy.sh --skip-setup    # redeploy only (APIs and IAM already done); used by GitHub Actions
#
# Safe to re-run: every setup step is idempotent.

set -euo pipefail

PROJECT_ID="${PROJECT_ID:-hcltech-516910}"
REGION="${REGION:-asia-south1}"
SERVICE="${SERVICE:-resortiq}"
MEMORY="${MEMORY:-2Gi}"
CPU="${CPU:-1}"
SKIP_SETUP=false
[[ "${1:-}" == "--skip-setup" ]] && SKIP_SETUP=true

step() { printf '\n\033[1;34m==> %s\033[0m\n' "$*"; }
fail() { printf '\n\033[1;31mERROR: %s\033[0m\n' "$*" >&2; exit 1; }

cd "$(dirname "$0")"
[[ -f Dockerfile && -f app.py && -f uc1/data/raw/hotels.csv ]] \
  || fail "Run this from the HCLTech repo root (Dockerfile, app.py and uc1/data/raw/hotels.csv must exist)."

step "1/6 Checking gcloud and login"
command -v gcloud >/dev/null || fail "gcloud not found. Install: https://cloud.google.com/sdk/docs/install"
if [[ -z "$(gcloud auth list --filter=status:ACTIVE --format='value(account)')" ]]; then
  [[ -n "${CI:-}" ]] && fail "Not authenticated to Google Cloud (CI): check the google-github-actions/auth step."
  gcloud auth login
fi
echo "Logged in as: $(gcloud auth list --filter=status:ACTIVE --format='value(account)')"

step "2/6 Selecting project $PROJECT_ID"
gcloud config set project "$PROJECT_ID" >/dev/null

if [[ "$SKIP_SETUP" == false ]]; then
  PROJECT_NUMBER="$(gcloud projects describe "$PROJECT_ID" --format='value(projectNumber)')"
  echo "Project number: $PROJECT_NUMBER"

  step "3/6 Checking billing"
  if [[ "$(gcloud billing projects describe "$PROJECT_ID" --format='value(billingEnabled)' 2>/dev/null)" != "True" ]]; then
    fail "Billing is not enabled for $PROJECT_ID. Link a billing account in the console (Billing), then re-run."
  fi
  echo "Billing enabled."

  step "4/6 Enabling Cloud Run, Cloud Build and Artifact Registry APIs"
  gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com

  step "5/6 Allowing the build service account to build and deploy"
  gcloud projects add-iam-policy-binding "$PROJECT_ID" \
    --member="serviceAccount:${PROJECT_NUMBER}-compute@developer.gserviceaccount.com" \
    --role="roles/run.builder" --condition=None --quiet >/dev/null
  echo "Granted roles/run.builder."
else
  step "3-5/6 Skipping setup (--skip-setup)"
fi

step "6/6 Building and deploying $SERVICE to $REGION (about 5-8 minutes)"
gcloud run deploy "$SERVICE" \
  --source . \
  --region "$REGION" \
  --allow-unauthenticated \
  --memory "$MEMORY" --cpu "$CPU" \
  --port 8080 \
  --session-affinity \
  --timeout 300 \
  --quiet

URL="$(gcloud run services describe "$SERVICE" --region "$REGION" --format='value(status.url)')"

step "Health check"
for _ in $(seq 1 10); do
  if [[ "$(curl -s "$URL/_stcore/health" || true)" == "ok" ]]; then
    printf '\n\033[1;32mDeployed and healthy: %s\033[0m\n' "$URL"
    exit 0
  fi
  sleep 5
done

cat <<EOF

The service deployed but the health check did not answer "ok": $URL
- If the page says "403 Forbidden", your organisation may block public access. Try:
    gcloud run services add-iam-policy-binding $SERVICE --region $REGION --member=allUsers --role=roles/run.invoker
- Logs: gcloud run services logs read $SERVICE --region $REGION --limit 50
EOF
exit 1
