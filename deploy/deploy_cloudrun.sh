#!/usr/bin/env bash
# Public, cost-conservative PhishNet deployment. Live Tier 2 remains available
# for controlled local evaluation via docker-compose; not part of this deploy.
# Prerequisites: authenticated gcloud CLI, Docker.
set -euo pipefail

PROJECT_ID="${PROJECT_ID:-phishnet-prod}"
REGION="${REGION:-us-central1}"
REPO="${REPO:-phishnet-repo}"
TAG="${TAG:-latest}"
EXTENSION_IDS="${PHISHNET_EXTENSION_ID:-*}"

if [[ "${PHISHNET_TIER2_MODE:-disabled}" != "disabled" ]]; then
  echo "Public deployment only supports disabled Tier 2; use local evaluation for live mode." >&2
  exit 1
fi

gcloud services enable run.googleapis.com artifactregistry.googleapis.com --project="${PROJECT_ID}" >/dev/null
if ! gcloud artifacts repositories describe "${REPO}" --project="${PROJECT_ID}" --location="${REGION}" >/dev/null 2>&1; then
  gcloud artifacts repositories create "${REPO}" --project="${PROJECT_ID}" \
    --repository-format=docker --location="${REGION}" --description="PhishNet container images"
fi
gcloud auth configure-docker "${REGION}-docker.pkg.dev" --quiet

SERVING_IMAGE="${REGION}-docker.pkg.dev/${PROJECT_ID}/${REPO}/serving:${TAG}"
docker build -f backend/Dockerfile -t "${SERVING_IMAGE}" .
docker push "${SERVING_IMAGE}"

# No fetcher build, Groq key, or secret-manager mutation is needed.
gcloud run deploy phishnet-serving \
  --project="${PROJECT_ID}" --region="${REGION}" --platform=managed \
  --image="${SERVING_IMAGE}" --memory=512Mi --cpu=1 --concurrency=80 \
  --min-instances=0 --max-instances=2 --cpu-throttling --timeout=30 \
  --allow-unauthenticated \
  --set-env-vars="^@^PHISHNET_TIER2_MODE=disabled@PHISHNET_TIER2_FAILURE_POLICY=mechanism@PHISHNET_EXTENSION_ID=${EXTENSION_IDS}@PHISHNET_ML_ASSETS_DIR=/app/models@PHISHNET_THRESHOLDS_FILE=/app/reports/phase4.json@PYTHONUNBUFFERED=1"

# If a fetcher exists from a previous deployment, require private access.
# Fail loudly on list/update failures; never silently leave its ingress public.
existing="$(gcloud run services list --project="${PROJECT_ID}" --region="${REGION}" \
  --filter='metadata.name=phishnet-fetcher' --format='value(metadata.name)')"
if [[ "${existing}" == "phishnet-fetcher" ]]; then
  gcloud run services update phishnet-fetcher --project="${PROJECT_ID}" --region="${REGION}" \
    --ingress=internal --invoker-iam-check --min-instances=0 --cpu-throttling
  # Remove any existing public invoker grants without touching other members.
  for member in allUsers allAuthenticatedUsers; do
    granted="$(gcloud run services get-iam-policy phishnet-fetcher \
      --project="${PROJECT_ID}" --region="${REGION}" --flatten='bindings[].members' \
      --filter="bindings.role=roles/run.invoker AND bindings.members=${member}" \
      --format='value(bindings.members)')"
    if [[ "${granted}" == "${member}" ]]; then
      gcloud run services remove-iam-policy-binding phishnet-fetcher \
        --project="${PROJECT_ID}" --region="${REGION}" --member="${member}" --role=roles/run.invoker
    fi
  done
fi

SERVING_URL="$(gcloud run services describe phishnet-serving \
  --project="${PROJECT_ID}" --region="${REGION}" --format='value(status.url)')"
echo "==> serving: ${SERVING_URL}"
echo "==> next: SERVING_URL=${SERVING_URL} bash deploy/smoke.sh"
