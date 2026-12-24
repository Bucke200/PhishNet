#!/usr/bin/env bash
# Switch an existing Cloud Run deployment to Tier-1-only mode, without builds.
set -euo pipefail
PROJECT_ID="${PROJECT_ID:-phishnet-prod}"
REGION="${REGION:-us-central1}"

gcloud run services update phishnet-serving --project="${PROJECT_ID}" --region="${REGION}" \
  --update-env-vars=PHISHNET_TIER2_MODE=disabled --min-instances=0 --cpu-throttling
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
SERVING_URL="${SERVING_URL}" bash "$(dirname "${BASH_SOURCE[0]}")/smoke.sh"
