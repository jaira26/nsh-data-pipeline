#!/usr/bin/env bash
# Deploy the text-to-SQL model to Cloud Run as the Ollama service arp-llm, then (optionally) switch the API to it
# (final phase, Hiral; decisions 187-189). CPU only: no GPU quota is needed for the 1.5B model.
#
#   GCP_PROJECT_ID=nsh-capstone-hiral bash deploy/llm_deploy.sh
#
#   1 model      registry production version (or MODEL=<version>), else the untuned base model (MODEL=base)
#   2 skip       arp-llm already serves this exact image (FORCE=1 redeploys)
#   3 build      Dockerfile.llm -> Artifact Registry nsh-docker/arp-llm:<version>-<git sha>
#   4 candidate  new arp-llm revision with no traffic (tag: candidate)
#   5 smoke      the model is listed and answers a one-line SQL prompt within deploy.llm.smoke_max_seconds
#                  fail -> traffic never moved: record "failed", exit 1
#   6 promote    100% of arp-llm traffic to the new revision, smoke test the live URL
#                  fail -> traffic back to the previous revision: record "rolled_back", exit 1
#   7 API        a revision of arp-api (same image) with API_ENGINE=nl2sql pointing at arp-llm, no traffic
#                (tag: llm), smoke tested with /health, /predict and /ask (deploy.smoke_test.ask_question).
#                SWITCH_API=1 and it passed -> 100% of API traffic, live smoke test, roll back on failure;
#                the scheduled reports job gets the same engine settings.
#   8 record     reports/deploy/llm_deployment.json + Cloud Logging log arp-deployments (service arp-llm)
#
# Options (env): MODEL=auto|production|base|<version> (auto: production if the registry has one, else base) ·
# SWITCH_API=0|1 · FORCE=1 · LLM_ID_TOKEN token for arp-llm (audience arp-llm) · ID_TOKEN token for arp-api
# (audience arp-api); both default to your gcloud login.
set -euo pipefail
export CLOUDSDK_CORE_DISABLE_PROMPTS=1

PROJECT="${GCP_PROJECT_ID:?set GCP_PROJECT_ID, e.g. nsh-capstone-hiral}"
export GCP_PROJECT_ID="$PROJECT"
export REGISTRY_BACKEND="${REGISTRY_BACKEND:-gcp}"
PARAMS="${PARAMS:-params.yaml}"
PY="${PYTHON:-python}"
MODEL="${MODEL:-auto}"
SWITCH_API="${SWITCH_API:-0}"
FORCE="${FORCE:-0}"
BUILD_DIR="${BUILD_DIR:-build/llm}"

eval "$("$PY" - "$PARAMS" <<'PYEOF'
import shlex, sys, yaml
d = yaml.safe_load(open(sys.argv[1]))["deploy"]
llm = d["llm"]
out = {"REGION": d["region"], "DOCKER_REPOSITORY": d["docker_repository"], "API_SERVICE": d["service"],
       "API_SA": d["runtime_service_account"], "API_TIMEOUT": d["timeout_seconds"],
       "JOB_NAME": d["reports_job"]["name"]}
for key in ("service", "image", "runtime_service_account", "audience", "model_name", "base_model", "cpu", "memory",
            "min_instances", "max_instances", "concurrency", "timeout_seconds", "smoke_max_seconds",
            "ask_timeout_seconds", "record_file"):
    out["LLM_" + key.upper()] = llm[key]
for name, value in out.items():
    print(f"{name}={shlex.quote(str(value))}")
PYEOF
)"
REGION="${GCP_REGION:-$REGION}"
LLM_SA="${LLM_RUNTIME_SERVICE_ACCOUNT}@${PROJECT}.iam.gserviceaccount.com"
REPORT_DIR="$(dirname "$LLM_RECORD_FILE")"
mkdir -p "$REPORT_DIR"
GIT_SHA="$(git rev-parse --short=7 HEAD 2>/dev/null || echo nogit)"

step() { echo; echo "== $*"; }
service_json() { gcloud run services describe "$1" --region "$REGION" --project "$PROJECT" --format json 2>/dev/null; }
serving_revision() { service_json "$1" | "$PY" -c "import json, sys; t = json.load(sys.stdin)['status'].get('traffic', []); print(next((x['revisionName'] for x in t if x.get('percent')), ''))"; }
tag_url() { service_json "$1" | "$PY" -c "import json, sys; t = json.load(sys.stdin)['status'].get('traffic', []); print(next((x['url'] for x in t if x.get('tag') == sys.argv[1]), ''))" "$2"; }
service_url() { service_json "$1" | "$PY" -c "import json, sys; print(json.load(sys.stdin)['status']['url'])"; }
revision_image() { gcloud run revisions describe "$1" --region "$REGION" --project "$PROJECT" --format 'value(spec.containers[0].image)'; }

VERSION="" MODEL_SHA="" IMAGE="" NEW_REVISION="" PREVIOUS_REVISION="" LIVE_URL="" API_STATUS="not_tested"
API_REVISION="" SMOKE_SECONDS="" ASK_LATENCY_MS="" REASON=""
export VERSION MODEL_SHA IMAGE NEW_REVISION PREVIOUS_REVISION LIVE_URL API_STATUS API_REVISION SMOKE_SECONDS \
    ASK_LATENCY_MS REASON
record() {  # record <status>: llm_deployment.json + Cloud Logging (the arp_deployments metric and its alert)
  local status="$1" severity=INFO line
  [[ "$status" == failed || "$status" == rolled_back ]] && severity=ERROR
  line="$(STATUS="$status" "$PY" - <<'PYEOF'
import json, os
from datetime import datetime, timezone
e = os.environ.get
record = {"event": "deployment", "service": e("LLM_SERVICE"), "severity": "ERROR" if e("STATUS") in ("failed", "rolled_back") else "INFO",
          "status": e("STATUS"), "model_version": e("VERSION") or None, "model_name": e("LLM_MODEL_NAME"),
          "model_sha256": e("MODEL_SHA") or None, "image": e("IMAGE") or None, "revision": e("NEW_REVISION") or None,
          "previous_revision": e("PREVIOUS_REVISION") or None, "url": e("LIVE_URL") or None,
          "smoke_seconds": float(e("SMOKE_SECONDS")) if e("SMOKE_SECONDS") else None,
          "api": {"status": e("API_STATUS"), "revision": e("API_REVISION") or None,
                  "ask_latency_ms": float(e("ASK_LATENCY_MS")) if e("ASK_LATENCY_MS") else None},
          "reason": e("REASON") or None, "git_sha": e("GIT_SHA"),
          "deployed_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
open(e("LLM_RECORD_FILE"), "w").write(json.dumps(record, indent=2) + "\n")
print(json.dumps(record))
PYEOF
)"
  echo "$line"
  gcloud logging write arp-deployments "$line" --payload-type=json --severity="$severity" --project "$PROJECT" \
      >/dev/null || echo "  (could not write to Cloud Logging; $LLM_RECORD_FILE is still written)"
  if [[ -n "${GITHUB_STEP_SUMMARY:-}" ]]; then
    { echo "### LLM deployment: $status"; echo; echo '```json'; cat "$LLM_RECORD_FILE"; echo '```'; } >> "$GITHUB_STEP_SUMMARY"
  fi
}
export LLM_SERVICE LLM_MODEL_NAME LLM_RECORD_FILE GIT_SHA

step "1/8 Model"
rm -rf "$BUILD_DIR" && mkdir -p "$BUILD_DIR"
if [[ "$MODEL" == auto ]]; then
  if "$PY" -m nsh_pipeline.registry.llm --params "$PARAMS" production 2>/dev/null | grep -q '"version"'; then
    MODEL=production
  else
    MODEL=base
  fi
fi
if [[ "$MODEL" == base ]]; then
  VERSION="base" MODEL_SHA="$LLM_BASE_MODEL"
  echo "  untuned base model $LLM_BASE_MODEL (no fine-tuned version in the registry yet)"
else
  "$PY" -m nsh_pipeline.registry.llm --params "$PARAMS" fetch --version "$MODEL" --dest "$BUILD_DIR" > "$BUILD_DIR/manifest.out"
  VERSION="$("$PY" -c "import json; print(json.load(open('$BUILD_DIR/manifest.json'))['version'])")"
  MODEL_SHA="$("$PY" -c "import json; print(json.load(open('$BUILD_DIR/manifest.json'))['gguf_sha256'])")"
  echo "  registry version $VERSION ($MODEL_SHA)"
fi
export VERSION MODEL_SHA
TAG="$(echo "$VERSION" | tr 'A-Z_.' 'a-z--')-${GIT_SHA}"
IMAGE="${REGION}-docker.pkg.dev/${PROJECT}/${DOCKER_REPOSITORY}/${LLM_IMAGE}:${TAG}"
export IMAGE

step "2/8 Skip if already live"
EXISTS=0
if service_json "$LLM_SERVICE" >/dev/null; then
  EXISTS=1
  PREVIOUS_REVISION="$(serving_revision "$LLM_SERVICE")"
  LIVE_URL="$(service_url "$LLM_SERVICE")"
  export PREVIOUS_REVISION LIVE_URL
  if [[ -n "$PREVIOUS_REVISION" && "$(revision_image "$PREVIOUS_REVISION")" == "$IMAGE" && "$FORCE" != 1 \
        && "$SWITCH_API" != 1 ]]; then
    REASON="already serving $IMAGE ($PREVIOUS_REVISION)"; export REASON
    echo "  $REASON"
    record skipped
    exit 0
  fi
fi
echo "  deploying $IMAGE"

step "3/8 Build and push $IMAGE"
gcloud auth configure-docker "${REGION}-docker.pkg.dev" --quiet >/dev/null 2>&1
docker buildx build --platform linux/amd64 -f Dockerfile.llm --build-arg "BASE_MODEL=$LLM_BASE_MODEL" \
    --build-arg "MODEL_NAME=$LLM_MODEL_NAME" -t "$IMAGE" --push .

step "4/8 New arp-llm revision (tag: candidate)"
SUFFIX="$(echo "$TAG" | cut -c1-40)-$(date -u +%H%M%S)"
NEW_REVISION="${LLM_SERVICE}-${SUFFIX}"
export NEW_REVISION
TRAFFIC=(--no-traffic)
PRIVATE=()                           # an existing service keeps its IAM (set by setup.sh; CI may not change it)
if [[ "$EXISTS" == 0 ]]; then
  TRAFFIC=()                         # the first revision of a new service always gets the traffic
  PRIVATE=(--no-allow-unauthenticated)
fi
if ! gcloud run deploy "$LLM_SERVICE" --image "$IMAGE" --region "$REGION" --project "$PROJECT" \
    --service-account "$LLM_SA" ${PRIVATE[@]+"${PRIVATE[@]}"} ${TRAFFIC[@]+"${TRAFFIC[@]}"} --tag candidate \
    --revision-suffix "$SUFFIX" --port 8080 --cpu "$LLM_CPU" --memory "$LLM_MEMORY" --cpu-boost \
    --min-instances "$LLM_MIN_INSTANCES" --max-instances "$LLM_MAX_INSTANCES" --concurrency "$LLM_CONCURRENCY" \
    --timeout "$LLM_TIMEOUT_SECONDS" --execution-environment gen2 \
    --labels "model-version=$(echo "$VERSION" | tr 'A-Z_.' 'a-z--'),git-sha=${GIT_SHA}" --quiet; then
  REASON="revision $NEW_REVISION did not start (see Cloud Run logs)"; export REASON
  record failed
  exit 1
fi
AUDIENCES="$(service_json "$LLM_SERVICE" | "$PY" -c "import json, sys; print(json.load(sys.stdin)['metadata'].get('annotations', {}).get('run.googleapis.com/custom-audiences', ''))")"
if [[ "$AUDIENCES" != *"\"$LLM_AUDIENCE\""* ]]; then
  gcloud run services update "$LLM_SERVICE" --region "$REGION" --project "$PROJECT" \
      --add-custom-audiences "$LLM_AUDIENCE" --quiet >/dev/null
fi
LIVE_URL="$(service_url "$LLM_SERVICE")"
CANDIDATE_URL="$(tag_url "$LLM_SERVICE" candidate)"
export LIVE_URL
echo "  $NEW_REVISION at $CANDIDATE_URL"

LLM_ID_TOKEN="${LLM_ID_TOKEN:-$(gcloud auth print-identity-token)}"
llm_smoke() {  # llm_smoke <url>: the model is listed and answers a one-line SQL prompt in time; prints seconds
  URL="$1" TOKEN="$LLM_ID_TOKEN" MODEL_NAME="$LLM_MODEL_NAME" MAX="$LLM_SMOKE_MAX_SECONDS" "$PY" - <<'PYEOF'
import json, os, sys, time, urllib.request
url, token, model, limit = os.environ["URL"], os.environ["TOKEN"], os.environ["MODEL_NAME"], float(os.environ["MAX"])
def call(path, body=None, timeout=60):
    req = urllib.request.Request(url + path, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())
start = time.perf_counter()
for attempt in range(6):   # cold start: Cloud Run starts the container, Ollama loads the model
    try:
        names = [m.get("name", "").split(":")[0] for m in call("/api/tags").get("models", [])]
        break
    except Exception as exc:
        if attempt == 5:
            sys.exit(f"  /api/tags failed: {exc}")
        time.sleep(10)
if model not in names:
    sys.exit(f"  {model} is not served (models: {names})")
body = call("/api/chat", {"model": model, "stream": False, "format": "json", "options": {"temperature": 0, "seed": 42},
                          "messages": [{"role": "user", "content": 'Reply with JSON {"sql": "SELECT 1"} and nothing else.'}]},
            timeout=limit)
seconds = round(time.perf_counter() - start, 1)
if not body.get("message", {}).get("content"):
    sys.exit("  empty answer from /api/chat")
if seconds > limit:
    sys.exit(f"  took {seconds} s > {limit} s")
print(seconds)
PYEOF
}

step "5/8 Smoke test the candidate (traffic still on ${PREVIOUS_REVISION:-nothing: new service})"
if ! SMOKE_SECONDS="$(llm_smoke "$CANDIDATE_URL")"; then
  REASON="candidate smoke test failed"; export REASON
  if [[ "$EXISTS" == 0 ]]; then REASON="$REASON (new service: it has no previous revision)"; fi
  record failed
  exit 1
fi
export SMOKE_SECONDS
echo "  passed: listed and answered in ${SMOKE_SECONDS} s"

step "6/8 Move 100% of arp-llm traffic to $NEW_REVISION and smoke test the live URL"
gcloud run services update-traffic "$LLM_SERVICE" --region "$REGION" --project "$PROJECT" \
    --to-revisions "${NEW_REVISION}=100" --quiet >/dev/null
if ! llm_smoke "$LIVE_URL" >/dev/null; then
  echo "  live smoke test failed"
  if [[ -n "$PREVIOUS_REVISION" ]]; then
    gcloud run services update-traffic "$LLM_SERVICE" --region "$REGION" --project "$PROJECT" \
        --to-revisions "${PREVIOUS_REVISION}=100" --quiet >/dev/null
  fi
  REASON="live smoke test failed; traffic back to ${PREVIOUS_REVISION:-none}"; export REASON
  record rolled_back
  exit 1
fi
echo "  passed"

step "7/8 The API with the nl2sql engine on arp-llm (tag: llm)"
rm -f "$REPORT_DIR/llm_api_smoke.json" "$REPORT_DIR/llm_api_smoke_live.json"
API_PREVIOUS="$(serving_revision "$API_SERVICE")"
API_IMAGE="$(revision_image "$API_PREVIOUS")"
API_URL="$(service_url "$API_SERVICE")"
DENIAL_VERSION="$(gcloud run revisions describe "$API_PREVIOUS" --region "$REGION" --project "$PROJECT" \
    --format 'value(metadata.labels.model-version)')"
LLM_ENV="API_ENGINE=nl2sql,LLM_BASE_URL=${LIVE_URL},LLM_MODEL=${LLM_MODEL_NAME},LLM_AUTH=google,LLM_AUDIENCE=${LLM_AUDIENCE}"
API_SUFFIX="llm-$(echo "$TAG" | cut -c1-30)-$(date -u +%H%M%S)"
API_REVISION="${API_SERVICE}-${API_SUFFIX}"
export API_REVISION
export ID_TOKEN="${ID_TOKEN:-$(gcloud auth print-identity-token)}"
if gcloud run deploy "$API_SERVICE" --image "$API_IMAGE" --region "$REGION" --project "$PROJECT" --no-traffic \
    --tag llm --revision-suffix "$API_SUFFIX" --timeout "$API_TIMEOUT" --update-env-vars "$LLM_ENV" --quiet \
    >/dev/null && API_LLM_URL="$(tag_url "$API_SERVICE" llm)" && "$PY" -m nsh_pipeline.deploy.smoke --params "$PARAMS" --expect-engine nl2sql \
    --url "$API_LLM_URL" --expect-version "$DENIAL_VERSION" --ask-timeout "$LLM_ASK_TIMEOUT_SECONDS" \
    --out "$REPORT_DIR/llm_api_smoke.json" >/dev/null; then
  API_STATUS="candidate_passed"
else
  API_STATUS="candidate_failed"
  [[ -f "$REPORT_DIR/llm_api_smoke.json" ]] && cat "$REPORT_DIR/llm_api_smoke.json"
fi
ASK_LATENCY_MS="$("$PY" -c "import json; print(json.load(open('$REPORT_DIR/llm_api_smoke.json')).get('ask_latency_ms') or '')" 2>/dev/null || true)"
export API_STATUS ASK_LATENCY_MS
echo "  /ask on $API_REVISION: $API_STATUS (${ASK_LATENCY_MS:-?} ms); live API still on $API_PREVIOUS"

if [[ "$SWITCH_API" == 1 && "$API_STATUS" == candidate_passed ]]; then
  gcloud run services update-traffic "$API_SERVICE" --region "$REGION" --project "$PROJECT" \
      --to-revisions "${API_REVISION}=100" --quiet >/dev/null
  if "$PY" -m nsh_pipeline.deploy.smoke --params "$PARAMS" --expect-engine nl2sql --url "$API_URL" --expect-version "$DENIAL_VERSION" \
      --ask-timeout "$LLM_ASK_TIMEOUT_SECONDS" --out "$REPORT_DIR/llm_api_smoke_live.json" >/dev/null; then
    API_STATUS="switched"
    gcloud run jobs update "$JOB_NAME" --region "$REGION" --project "$PROJECT" --update-env-vars "$LLM_ENV" \
        --quiet >/dev/null || echo "::warning::the API is on nl2sql, but the reports job could not be updated"
  else
    gcloud run services update-traffic "$API_SERVICE" --region "$REGION" --project "$PROJECT" \
        --to-revisions "${API_PREVIOUS}=100" --quiet >/dev/null
    API_STATUS="rolled_back"
  fi
  export API_STATUS
  echo "  API: $API_STATUS"
elif [[ "$SWITCH_API" == 1 ]]; then
  echo "  API not switched: the candidate failed its smoke test"
fi

step "8/8 Record"
STATUS=deployed
[[ "$API_STATUS" == rolled_back ]] && STATUS=rolled_back && REASON="API live smoke test failed; API back on $API_PREVIOUS" && export REASON
record "$STATUS"
echo
echo "arp-llm: $LIVE_URL serves $LLM_MODEL_NAME $VERSION ($NEW_REVISION); API: $API_STATUS"
[[ "$STATUS" == deployed ]]
