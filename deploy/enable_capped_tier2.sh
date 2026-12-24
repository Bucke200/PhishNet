#!/usr/bin/env bash
# Explicit opt-in: deploy capped Tier 2, never an unbounded public live mode.
# Existing project, serving/fetcher services, Artifact Registry and Groq secret
# are required. No BigQuery, Firestore, VPC connector, or paid plan activation.
# Creates one private regional quota bucket and dedicated service identities.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

PROJECT_ID="${PROJECT_ID:-phishnet-prod}"
REGION="${REGION:-us-central1}"
REPO="${REPO:-phishnet-repo}"
BUCKET="${PHISHNET_TIER2_QUOTA_BUCKET:-${PROJECT_ID}-tier2-quota-v1}"
SA_NAME="phishnet-serving-capped"
SA="${SA_NAME}@${PROJECT_ID}.iam.gserviceaccount.com"
FETCHER_SA_NAME="phishnet-fetcher-isolated"
FETCHER_SA="${FETCHER_SA_NAME}@${PROJECT_ID}.iam.gserviceaccount.com"
TAG="capped-$(date -u +%Y%m%d%H%M%S)"
IMAGE="${REGION}-docker.pkg.dev/${PROJECT_ID}/${REPO}/serving:${TAG}"
FETCHER_IMAGE="${REGION}-docker.pkg.dev/${PROJECT_ID}/${REPO}/fetcher:${TAG}"
OBJ="gs://${BUCKET}/tier2-quota-v1.json"
COMMON=(--project="${PROJECT_ID}" --region="${REGION}")
test "${REGION}" = us-central1 || {
  echo "Expected us-central1 (regional Cloud Storage free tier)." >&2
  exit 1
}

# Validate existing resources first; no API key is read or printed.
gcloud secrets describe groq-api-key --project="${PROJECT_ID}" >/dev/null
gcloud run services describe phishnet-serving "${COMMON[@]}" >/dev/null
FETCHER_URL="$(gcloud run services describe phishnet-fetcher "${COMMON[@]}" \
  --format='value(status.url)')"
[[ "${FETCHER_URL}" == https://*.run.app ]] || exit 1

# Prepare code/image before changing live configuration.
gcloud auth configure-docker "${REGION}-docker.pkg.dev" --quiet
docker build -f backend/Dockerfile -t "${IMAGE}" .
docker push "${IMAGE}"
docker build -f backend/fetcher/Dockerfile -t "${FETCHER_IMAGE}" .
docker push "${FETCHER_IMAGE}"

# Provision new state once. An existing bucket with a missing/corrupt state
# is NOT initialized again: resetting it would allow over-quota calls.
if ! gcloud storage buckets describe "gs://${BUCKET}" --project="${PROJECT_ID}" >/dev/null 2>&1; then
  gcloud storage buckets create "gs://${BUCKET}" --project="${PROJECT_ID}" \
    --location="${REGION}" --uniform-bucket-level-access --public-access-prevention \
    --soft-delete-duration=0s
  tmp="$(mktemp)"
  trap 'rm -f "${tmp}"' EXIT
  printf 'PhishNet shared quota state; do not delete or reset.\n' > "${tmp}"
  gcloud storage cp "${tmp}" "${OBJ}" --project="${PROJECT_ID}" \
    --if-generation-match=0 --custom-metadata='phishnet-attempts=[]'
fi
gcloud storage objects describe "${OBJ}" --project="${PROJECT_ID}" >/dev/null
# Dedicated bucket only; do not grant project-wide storage access.
if ! gcloud iam service-accounts describe "${SA}" --project="${PROJECT_ID}" >/dev/null 2>&1; then
  gcloud iam service-accounts create "${SA_NAME}" --project="${PROJECT_ID}" \
    --display-name="PhishNet capped serving identity"
fi
gcloud storage buckets add-iam-policy-binding "gs://${BUCKET}" \
  --project="${PROJECT_ID}" --member="serviceAccount:${SA}" --role=roles/storage.objectUser
gcloud secrets add-iam-policy-binding groq-api-key --project="${PROJECT_ID}" \
  --member="serviceAccount:${SA}" --role=roles/secretmanager.secretAccessor

# Remove public principals BEFORE allowing service-to-service routing.
# Cloud Run-to-Cloud Run internal ingress would require VPC routing.
# Ingress=all is necessary here; IAM remains enforced.
for member in allUsers allAuthenticatedUsers; do
  granted="$(gcloud run services get-iam-policy phishnet-fetcher "${COMMON[@]}" \
    --flatten='bindings[].members' \
    --filter="bindings.role=roles/run.invoker AND bindings.members=${member}" \
    --format='value(bindings.members)')"
  if [[ -n "${granted}" ]]; then
    gcloud run services remove-iam-policy-binding phishnet-fetcher "${COMMON[@]}" \
      --member="${member}" --role=roles/run.invoker
  fi
done
# Always deploy the hardened image and dedicated identity, not a legacy revision.
if ! gcloud iam service-accounts describe "${FETCHER_SA}" --project="${PROJECT_ID}" >/dev/null 2>&1; then
  gcloud iam service-accounts create "${FETCHER_SA_NAME}" --project="${PROJECT_ID}" \
    --display-name="PhishNet isolated fetcher identity"
fi
roles="$(gcloud projects get-iam-policy "${PROJECT_ID}" \
  --flatten='bindings[].members' \
  --filter="bindings.members=serviceAccount:${FETCHER_SA}" --format='value(bindings.role)')"
if [[ -n "${roles}" ]]; then
  echo "Fetcher identity has project-wide roles; refusing to deploy." >&2
  exit 1
fi
gcloud run deploy phishnet-fetcher "${COMMON[@]}" --image="${FETCHER_IMAGE}" \
  --service-account="${FETCHER_SA}" --update-env-vars=PHISHNET_FETCHER_RENDER=0 \
  --ingress=all --invoker-iam-check --min-instances=0 --max-instances=2 --cpu-throttling
# Explicitly route to the ready revision even if the previous rollout was pinned.
fetcher_revision="$(gcloud run services describe phishnet-fetcher "${COMMON[@]}" \
  --format='value(status.latestReadyRevisionName)')"
test -n "${fetcher_revision}"
gcloud run services update-traffic phishnet-fetcher "${COMMON[@]}" \
  --to-revisions="${fetcher_revision}=100"
code="$(curl --max-time 15 -s -o /dev/null -w '%{http_code}' "${FETCHER_URL}/health")"
if [[ "${code}" != 401 && "${code}" != 403 ]]; then
  echo "Unauthenticated fetcher was not rejected (HTTP ${code}); refusing to enable Tier 2." >&2
  exit 1
fi

gcloud run services add-iam-policy-binding phishnet-fetcher "${COMMON[@]}" \
  --member="serviceAccount:${SA}" --role=roles/run.invoker

# The existing serving service continues to carry all live traffic until the
# capped revision passes health checks. Never publish an uncapped revision.
gcloud run deploy phishnet-serving "${COMMON[@]}" --image="${IMAGE}" \
  --service-account="${SA}" --min-instances=0 --max-instances=2 \
  --cpu-throttling --timeout=60 --no-traffic --tag=capped-check \
  --update-env-vars="PHISHNET_TIER2_MODE=capped,PHISHNET_TIER2_QUOTA_BUCKET=${BUCKET},PHISHNET_FETCHER_URL=${FETCHER_URL}/fetch,PHISHNET_TIER2_FAILURE_POLICY=mechanism" \
  --update-secrets="GROQ_API_KEY=groq-api-key:latest"

service="$(gcloud run services describe phishnet-serving "${COMMON[@]}" --format=json)"
read -r revision check_url < <(printf '%s' "${service}" | python3 -c '
import json,sys
entries=json.load(sys.stdin)["status"]["traffic"]
target=next(t for t in entries if t.get("tag")=="capped-check")
print(target["revisionName"],target["url"])
')
# Native Windows Python emits CRLF when invoked by Git Bash.
check_url="${check_url%$'\r'}"
curl --fail --max-time 30 -sS "${check_url}/health" | python3 -c '
import json,sys
h=json.load(sys.stdin)
assert h["status"]=="ok" and h["tier2_mode"]=="capped",h
assert h["tier2_daily_limit"]==200 and h["tier2_minute_limit"] is None,h
print("Capped revision health verified; zero paid requests sent.")
'
gcloud run services update-traffic phishnet-serving "${COMMON[@]}" \
  --to-revisions="${revision}=100" --remove-tags=capped-check
url="$(gcloud run services describe phishnet-serving "${COMMON[@]}" --format='value(status.url)')"
curl --fail --max-time 30 -sS "${url}/health"
echo
echo "Capped Tier 2 deployed; fetcher requires IAM and quota persists across instances."
