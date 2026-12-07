#!/usr/bin/env bash
# One-time setup so GitHub Actions can deploy ResortIQ to Cloud Run WITHOUT any key file.
#
# Creates (idempotent, safe to re-run):
#   - service account  github-deployer@PROJECT.iam.gserviceaccount.com  with the roles needed to deploy
#   - Workload Identity pool "github-pool" + provider "github-provider" that trust ONLY this GitHub repo
# Then prints the 4 values to add as GitHub repository variables.
#
# Usage (from the repo root, after ./hcltech_gcpdeploy.sh has worked once):
#   ./hcltech_gcp_cicd_setup.sh
#   GITHUB_REPO=owner/repo ./hcltech_gcp_cicd_setup.sh

set -euo pipefail

PROJECT_ID="${PROJECT_ID:-hcltech-516910}"
REGION="${REGION:-asia-south1}"
GITHUB_REPO="${GITHUB_REPO:-aryan9867bar/HCLTech_Team_AI_17}"
SA_NAME="github-deployer"
POOL="github-pool"
PROVIDER="github-provider"

step() { printf '\n\033[1;34m==> %s\033[0m\n' "$*"; }

gcloud config set project "$PROJECT_ID" >/dev/null
PROJECT_NUMBER="$(gcloud projects describe "$PROJECT_ID" --format='value(projectNumber)')"
SA_EMAIL="${SA_NAME}@${PROJECT_ID}.iam.gserviceaccount.com"

step "1/5 Enabling IAM Credentials and Security Token Service APIs"
gcloud services enable iamcredentials.googleapis.com sts.googleapis.com iam.googleapis.com

step "2/5 Service account $SA_EMAIL"
if ! gcloud iam service-accounts describe "$SA_EMAIL" >/dev/null 2>&1; then
  gcloud iam service-accounts create "$SA_NAME" --display-name="GitHub Actions deployer (ResortIQ)"
fi

step "3/5 Granting deploy roles (this project only)"
for role in roles/run.admin roles/cloudbuild.builds.editor roles/artifactregistry.admin \
            roles/storage.admin roles/serviceusage.serviceUsageConsumer roles/iam.serviceAccountUser \
            roles/logging.viewer; do
  gcloud projects add-iam-policy-binding "$PROJECT_ID" --member="serviceAccount:$SA_EMAIL" \
    --role="$role" --condition=None --quiet >/dev/null
  echo "  $role"
done

step "4/5 Workload Identity pool and provider (trusts only $GITHUB_REPO)"
if ! gcloud iam workload-identity-pools describe "$POOL" --location=global >/dev/null 2>&1; then
  gcloud iam workload-identity-pools create "$POOL" --location=global --display-name="GitHub Actions"
fi
if ! gcloud iam workload-identity-pools providers describe "$PROVIDER" --location=global \
     --workload-identity-pool="$POOL" >/dev/null 2>&1; then
  gcloud iam workload-identity-pools providers create-oidc "$PROVIDER" \
    --location=global --workload-identity-pool="$POOL" --display-name="GitHub OIDC" \
    --issuer-uri="https://token.actions.githubusercontent.com" \
    --attribute-mapping="google.subject=assertion.sub,attribute.repository=assertion.repository,attribute.ref=assertion.ref" \
    --attribute-condition="assertion.repository == '${GITHUB_REPO}'"
fi

step "5/5 Letting $GITHUB_REPO act as the deployer"
gcloud iam service-accounts add-iam-policy-binding "$SA_EMAIL" \
  --role="roles/iam.workloadIdentityUser" \
  --member="principalSet://iam.googleapis.com/projects/${PROJECT_NUMBER}/locations/global/workloadIdentityPools/${POOL}/attribute.repository/${GITHUB_REPO}" \
  --quiet >/dev/null

WIF_PROVIDER="projects/${PROJECT_NUMBER}/locations/global/workloadIdentityPools/${POOL}/providers/${PROVIDER}"

cat <<EOF

$(printf '\033[1;32m')Done.$(printf '\033[0m') Add these 4 repository VARIABLES on GitHub:
  https://github.com/${GITHUB_REPO}/settings/variables/actions  ->  "New repository variable"

  GCP_PROJECT_ID     ${PROJECT_ID}
  GCP_REGION         ${REGION}
  GCP_WIF_PROVIDER   ${WIF_PROVIDER}
  GCP_DEPLOY_SA      ${SA_EMAIL}

Then push to main (or Actions -> CI/CD -> Run workflow) and the deploy job runs after the tests pass.
EOF
