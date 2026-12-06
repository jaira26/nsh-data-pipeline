#!/usr/bin/env bash
# Deploy the registry's production model to Cloud Run (phase 3, Hiral). See docs/deployment.md.
# The same script runs on your machine (your gcloud login) and in .github/workflows/deploy.yml (keyless WIF).
#
#   GCP_PROJECT_ID=nsh-capstone-hiral bash deploy/deploy.sh
#
#   1 stage      production model (+ warehouse) from the registry into build/serve/   (nsh_pipeline.deploy.stage)
#   2 skip       already serving this exact image? record "skipped" and stop          (FORCE=1 deploys anyway)
#   3 build      Dockerfile.serve for linux/amd64, push to Artifact Registry
#   4 candidate  new revision with NO traffic, reachable only at its "candidate" tag URL
#   5 smoke      /health + /predict on the candidate                                   (nsh_pipeline.deploy.smoke)
#                  fail -> traffic never moved: record "failed", alert, exit 1
#   6 promote    100% of traffic to the new revision, smoke test the live URL
#                  fail -> traffic back to the previous revision: record "rolled_back", alert, exit 1
#   7 record     reports/deploy/deployment.json + Cloud Logging (log arp-deployments)   (nsh_pipeline.deploy.record)
#                + the scheduled reports job arp-reports moves to the same image          (deploy/reports_job.sh)
#
# Options (env): FORCE=1 redeploy the same image · DEMO_FAIL=candidate|live make that smoke test fail on purpose
# (to show the safe failure / automatic rollback) · ID_TOKEN token for the smoke tests (default: your gcloud login).
set -euo pipefail
export CLOUDSDK_CORE_DISABLE_PROMPTS=1   # gcloud never waits for a y/N answer: scripts must not hang

PROJECT="${GCP_PROJECT_ID:?set GCP_PROJECT_ID, e.g. nsh-capstone-hiral}"
export GCP_PROJECT_ID="$PROJECT"
export REGISTRY_BACKEND="${REGISTRY_BACKEND:-gcp}"   # deploy what the real registry calls production
PARAMS="${PARAMS:-params.yaml}"
PY="${PYTHON:-python}"
STAGE_DIR="${STAGE_DIR:-build/serve}"
FORCE="${FORCE:-0}"
DEMO_FAIL="${DEMO_FAIL:-}"

eval "$("$PY" - "$PARAMS" <<'PYEOF'
import shlex, sys, yaml
d = yaml.safe_load(open(sys.argv[1]))["deploy"]
for key in ("service", "region", "docker_repository", "image", "runtime_service_account", "cpu", "memory",
            "min_instances", "max_instances", "concurrency", "timeout_seconds", "record_file"):
    name = "IMAGE_NAME" if key == "image" else key.upper()
    print(f"{name}={shlex.quote(str(d[key]))}")
PYEOF
)"
REGION="${GCP_REGION:-$REGION}"
REPORT_DIR="$(dirname "$RECORD_FILE")"
RUN_SA="${RUNTIME_SERVICE_ACCOUNT}@${PROJECT}.iam.gserviceaccount.com"
mkdir -p "$REPORT_DIR"

step() { echo; echo "== $*"; }
json_get() { "$PY" -c "import json, sys; print(json.load(open(sys.argv[1]))[sys.argv[2]] or '')" "$@"; }
service_json() { gcloud run services describe "$SERVICE" --region "$REGION" --project "$PROJECT" --format json; }
# From the service's traffic list: the revision serving traffic, or the URL of a tag.
serving_revision() { service_json | "$PY" -c "import json, sys; t = json.load(sys.stdin)['status'].get('traffic', []); print(next((x['revisionName'] for x in t if x.get('percent')), ''))"; }
tag_url() { service_json | "$PY" -c "import json, sys; t = json.load(sys.stdin)['status'].get('traffic', []); print(next((x['url'] for x in t if x.get('tag') == sys.argv[1]), ''))" "$1"; }

IMAGE="" NEW_REVISION="" PREVIOUS_REVISION="" LIVE_URL=""
record() {  # record <status> [--smoke file] [--reason text]: deployment.json + Cloud Logging (+ alert on failure)
  local status="$1"; shift
  local line
  line="$("$PY" -m nsh_pipeline.deploy.record --params "$PARAMS" --stage "$STAGE_DIR/stage.json" --status "$status" \
      --image "$IMAGE" --revision "$NEW_REVISION" --previous-revision "$PREVIOUS_REVISION" --url "$LIVE_URL" \
      --alert "$@")"
  echo "$line"
  local severity=INFO
  [[ "$status" == failed || "$status" == rolled_back ]] && severity=ERROR
  gcloud logging write arp-deployments "$line" --payload-type=json --severity="$severity" --project "$PROJECT" \
      >/dev/null || echo "  (could not write to Cloud Logging; deployment.json is still written)"
  if [[ -n "${GITHUB_STEP_SUMMARY:-}" ]]; then
    { echo "### Deployment: $status"; echo; echo '```json'; cat "$RECORD_FILE"; echo '```'; } >> "$GITHUB_STEP_SUMMARY"
  fi
}

step "1/7 Stage the production model ($REGISTRY_BACKEND registry)"
"$PY" -m nsh_pipeline.deploy.stage --params "$PARAMS" --out "$STAGE_DIR" >/dev/null
VERSION="$(json_get "$STAGE_DIR/stage.json" model_version)"
TAG="$(json_get "$STAGE_DIR/stage.json" image_tag)"
IMAGE="${REGION}-docker.pkg.dev/${PROJECT}/${DOCKER_REPOSITORY}/${IMAGE_NAME}:${TAG}"
echo "  model $VERSION -> $IMAGE"

step "2/7 What is live now"
PREVIOUS_REVISION="$(serving_revision)"
LIVE_URL="$(service_json | "$PY" -c "import json, sys; print(json.load(sys.stdin)['status']['url'])")"
# Cloud Run stores the image by digest, so compare the labels each deploy sets: model-version + git-sha = TAG.
LIVE_TAG="$(gcloud run revisions describe "$PREVIOUS_REVISION" --region "$REGION" --project "$PROJECT" --format json \
    2>/dev/null | "$PY" -c "import json, sys; l = json.load(sys.stdin)['metadata'].get('labels', {}); print(l.get('model-version', '') + '-' + l.get('git-sha', ''))" || true)"
echo "  serving $PREVIOUS_REVISION (model-commit: $LIVE_TAG)"
if [[ "$LIVE_TAG" == "$TAG" && "$FORCE" != 1 ]]; then
  NEW_REVISION="$PREVIOUS_REVISION"
  record skipped --reason "already serving $IMAGE"
  exit 0
fi

step "3/7 Build and push the serving image (linux/amd64)"
gcloud auth configure-docker "${REGION}-docker.pkg.dev" --quiet >/dev/null 2>&1
docker buildx build --platform linux/amd64 -f Dockerfile.serve -t "$IMAGE" --push .

step "4/7 New revision with no traffic (tag: candidate)"
SUFFIX="$(echo "${TAG#v}" | tr 'A-Z_.' 'a-z--' | cut -c1-40)-$(date -u +%H%M%S)"
NEW_REVISION="${SERVICE}-${SUFFIX}"
if ! gcloud run deploy "$SERVICE" --image "$IMAGE" --region "$REGION" --project "$PROJECT" \
    --service-account "$RUN_SA" --no-traffic --tag candidate --revision-suffix "$SUFFIX" \
    --cpu "$CPU" --memory "$MEMORY" --min-instances "$MIN_INSTANCES" --max-instances "$MAX_INSTANCES" \
    --concurrency "$CONCURRENCY" --timeout "$TIMEOUT_SECONDS" \
    --update-env-vars "API_STORE_BACKEND=firestore,GCP_PROJECT_ID=${PROJECT}" \
    --labels "model-version=${VERSION},git-sha=${TAG##*-}" --quiet; then
  record failed --reason "revision $NEW_REVISION did not start (see Cloud Run logs)"
  exit 1
fi
CANDIDATE_URL="$(tag_url candidate)"
echo "  $NEW_REVISION at $CANDIDATE_URL"

export ID_TOKEN="${ID_TOKEN:-$(gcloud auth print-identity-token)}"
EXPECT="$VERSION"

step "5/7 Smoke test the candidate (traffic still on $PREVIOUS_REVISION)"
[[ "$DEMO_FAIL" == candidate ]] && EXPECT="v-demo-failure" && echo "  DEMO_FAIL=candidate: expecting a wrong version"
if ! "$PY" -m nsh_pipeline.deploy.smoke --params "$PARAMS" --url "$CANDIDATE_URL" --expect-version "$EXPECT" \
    --out "$REPORT_DIR/smoke_candidate.json" >/dev/null; then
  record failed --smoke "$REPORT_DIR/smoke_candidate.json"
  echo "  candidate failed: traffic was never moved"
  exit 1
fi
echo "  passed"

step "6/7 Move 100% of traffic to $NEW_REVISION and smoke test the live URL"
gcloud run services update-traffic "$SERVICE" --region "$REGION" --project "$PROJECT" \
    --to-revisions "${NEW_REVISION}=100" --quiet >/dev/null
[[ "$DEMO_FAIL" == live ]] && EXPECT="v-demo-failure" && echo "  DEMO_FAIL=live: expecting a wrong version"
if ! "$PY" -m nsh_pipeline.deploy.smoke --params "$PARAMS" --url "$LIVE_URL" --expect-version "$EXPECT" \
    --out "$REPORT_DIR/smoke_live.json" >/dev/null; then
  echo "  live smoke test failed: rolling traffic back to $PREVIOUS_REVISION"
  gcloud run services update-traffic "$SERVICE" --region "$REGION" --project "$PROJECT" \
      --to-revisions "${PREVIOUS_REVISION}=100" --quiet >/dev/null
  record rolled_back --smoke "$REPORT_DIR/smoke_live.json"
  exit 1
fi
echo "  passed"

step "7/7 Record (and move the scheduled reports job to the same image)"
if ! PARAMS="$PARAMS" PYTHON="$PY" GCP_PROJECT_ID="$PROJECT" bash "$(dirname "$0")/reports_job.sh" "$IMAGE"; then
  echo "::warning::the API is live, but the reports job $IMAGE update failed; rerun deploy/reports_job.sh $IMAGE"
fi
record deployed --smoke "$REPORT_DIR/smoke_live.json"
echo
echo "Live: $LIVE_URL serves $VERSION ($NEW_REVISION)"
