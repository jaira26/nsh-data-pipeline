#!/usr/bin/env bash
# Deploy the reporting app to the private Cloud Run service arp-ui (final phase, Hiral; decision 191).
# The app is Het's Streamlit app (src/nsh_pipeline/ui). It runs from the same image as the live arp-api revision
# (same code), started with `streamlit run`, and calls the private API with a Google ID token from its own
# service account arp-ui-run (ARP_API_AUTH=google). Nothing is public: people open it with
#   gcloud run services proxy arp-ui --region us-east1      (then http://localhost:8080; needs run.invoker)
# The service, its identity and who may open it come from deploy/ui_setup.sh (setup.sh step 14; run it once).
#
#   GCP_PROJECT_ID=nsh-capstone-hiral bash deploy/ui_deploy.sh [image]   # default: the live arp-api image
#
#   1 inputs     image, the API's URL, what arp-ui serves now
#   2 skip       already serving this image for this API URL? record "skipped"            (FORCE=1 deploys anyway)
#   3 candidate  new revision with NO traffic, reachable only at its "candidate" tag URL
#   4 smoke      app health + page, then the app asks demo question 1 through the live API  (deploy.ui_smoke)
#                  fail -> traffic never moved: record "failed", alert, exit 1
#   5 promote    100% of traffic to the new revision, smoke test the live URL
#                  fail -> traffic back to the previous revision: record "rolled_back", alert, exit 1
#   6 record     reports/deploy/ui_deployment.json + Cloud Logging (log arp-deployments, service arp-ui)
#
# Options (env): FORCE=1 · SKIP_IF_MISSING=1 (warn, do not fail, before setup) · UI_ID_TOKEN token for the app (audience arp-ui) · ID_TOKEN token for the API
# (audience arp-api); both default to your gcloud login.
set -euo pipefail
export CLOUDSDK_CORE_DISABLE_PROMPTS=1

PROJECT="${GCP_PROJECT_ID:?set GCP_PROJECT_ID, e.g. nsh-capstone-hiral}"
PARAMS="${PARAMS:-params.yaml}"
PY="${PYTHON:-python}"
FORCE="${FORCE:-0}"

eval "$("$PY" - "$PARAMS" <<'PYEOF'
import shlex, sys, yaml
d = yaml.safe_load(open(sys.argv[1]))["deploy"]
print(f"REGION={shlex.quote(str(d['region']))}")
print(f"API_SERVICE={shlex.quote(str(d['service']))}")
for key in ("service", "runtime_service_account", "audience", "api_audience", "cpu", "memory", "min_instances",
            "max_instances", "concurrency", "timeout_seconds", "record_file"):
    print(f"UI_{key.upper()}={shlex.quote(str(d['ui'][key]))}")
PYEOF
)"
REGION="${GCP_REGION:-$REGION}"
UI_SA="${UI_RUNTIME_SERVICE_ACCOUNT}@${PROJECT}.iam.gserviceaccount.com"
REPORT_DIR="$(dirname "$UI_RECORD_FILE")"
mkdir -p "$REPORT_DIR"

step() { echo; echo "== $*"; }
service_json() { gcloud run services describe "$1" --region "$REGION" --project "$PROJECT" --format json; }
serving_revision() { service_json "$1" | "$PY" -c "import json, sys; t = json.load(sys.stdin)['status'].get('traffic', []); print(next((x['revisionName'] for x in t if x.get('percent')), ''))"; }
tag_url() { service_json "$UI_SERVICE" | "$PY" -c "import json, sys; t = json.load(sys.stdin)['status'].get('traffic', []); print(next((x['url'] for x in t if x.get('tag') == sys.argv[1]), ''))" "$1"; }
revision_field() {  # revision_field <revision> <python expression on the revision JSON `r`>
  gcloud run revisions describe "$1" --region "$REGION" --project "$PROJECT" --format json 2>/dev/null \
    | "$PY" -c "import json, sys; r = json.load(sys.stdin); print($2)" 2>/dev/null || true
}

IMAGE="" GIT_SHA="" NEW_REVISION="" PREVIOUS_REVISION="" LIVE_URL="" API_URL=""
record() {  # record <status> [smoke json] [reason]
  local status="$1" smoke="${2:-}" reason="${3:-}" line severity=INFO
  line="$(STATUS="$status" SMOKE="$smoke" REASON="$reason" IMAGE="$IMAGE" REVISION="$NEW_REVISION" \
      PREVIOUS="$PREVIOUS_REVISION" URL="$LIVE_URL" GIT_SHA="$GIT_SHA" API_URL="$API_URL" SERVICE="$UI_SERVICE" REGION="$REGION" \
      OUT="$UI_RECORD_FILE" "$PY" - <<'PYEOF'
import json, os
from datetime import datetime, timezone
from pathlib import Path
e = os.environ
smoke = json.loads(Path(e["SMOKE"]).read_text()) if e["SMOKE"] and Path(e["SMOKE"]).exists() else None
record = {"event": "deployment", "service": e["SERVICE"], "region": e["REGION"], "status": e["STATUS"],
          "image": e["IMAGE"], "git_sha": e["GIT_SHA"] or None,
          "revision": e["REVISION"], "previous_revision": e["PREVIOUS"], "url": e["URL"], "api_url": e["API_URL"],
          "reason": e["REASON"] or (smoke or {}).get("reason"), "smoke": smoke,
          "at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
Path(e["OUT"]).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
if e["STATUS"] in ("failed", "rolled_back"):
    from nsh_pipeline.utils.alerts import send_alert
    send_alert(f"[NSH] App deployment {e['STATUS']} ({e['SERVICE']})",
               f"The reporting app's deployment {e['STATUS']}: {record['reason']}. Traffic stays on "
               f"{e['PREVIOUS'] or 'the previous revision'}. Runbook: docs/runbooks.md (App deployment failed).",
               {k: record[k] for k in ("service", "status", "image", "revision", "previous_revision", "url")})
print(json.dumps(record))
PYEOF
)"
  echo "$line"
  [[ "$status" == failed || "$status" == rolled_back ]] && severity=ERROR
  gcloud logging write arp-deployments "$line" --payload-type=json --severity="$severity" --project "$PROJECT" \
      >/dev/null || echo "  (could not write to Cloud Logging; $UI_RECORD_FILE is still written)"
  if [[ -n "${GITHUB_STEP_SUMMARY:-}" ]]; then
    { echo "### App deployment ($UI_SERVICE): $status"; echo; echo '```json'; cat "$UI_RECORD_FILE"; echo '```'; } \
      >> "$GITHUB_STEP_SUMMARY"
  fi
}

step "1/6 Inputs"
if ! service_json "$UI_SERVICE" >/dev/null 2>&1; then
  if [[ "${SKIP_IF_MISSING:-0}" == 1 ]]; then   # the deploy workflow, before the one-time setup
    echo "::warning::Cloud Run service $UI_SERVICE does not exist yet: run deploy/ui_setup.sh once; app not deployed"
    exit 0
  fi
  echo "::error::Cloud Run service $UI_SERVICE does not exist: run deploy/ui_setup.sh once first"
  exit 1
fi
API_URL="$(service_json "$API_SERVICE" | "$PY" -c "import json, sys; print(json.load(sys.stdin)['status']['url'])")"
API_REVISION="$(serving_revision "$API_SERVICE")"
# Cloud Run stores the API's image by digest (arp-api@sha256:...), so the commit comes from the git-sha label that
# deploy/deploy.sh sets on every revision; an image given as an argument carries it in its tag (<model>-<sha>).
if [[ -n "${1:-}" ]]; then
  IMAGE="$1"
  TAG="${IMAGE##*:}"; [[ "$IMAGE" == *@* ]] && TAG=""
  GIT_SHA="${TAG##*-}"
else
  IMAGE="$(revision_field "$API_REVISION" "r['spec']['containers'][0]['image']")"
  GIT_SHA="$(revision_field "$API_REVISION" "r['metadata'].get('labels', {}).get('git-sha', '')")"
fi
test -n "$IMAGE" || { echo "::error::no image given and none found on $API_REVISION"; exit 1; }
GIT_SHA="$(echo "${GIT_SHA:-}" | tr -cd 'a-z0-9' | cut -c1-7)"
GIT_SHA="${GIT_SHA:-unknown}"
LIVE_URL="$(service_json "$UI_SERVICE" | "$PY" -c "import json, sys; print(json.load(sys.stdin)['status']['url'])")"
PREVIOUS_REVISION="$(serving_revision "$UI_SERVICE")"
echo "  image   $IMAGE (git $GIT_SHA)"
echo "  API     $API_URL ($API_REVISION)"
echo "  app     $LIVE_URL serving $PREVIOUS_REVISION"

step "2/6 Already serving this image for this API?"
LIVE_IMAGE="$(revision_field "$PREVIOUS_REVISION" "r['spec']['containers'][0]['image']")"
LIVE_API="$(revision_field "$PREVIOUS_REVISION" "next((v.get('value', '') for v in r['spec']['containers'][0].get('env', []) if v['name'] == 'ARP_API_URL'), '')")"
if [[ "$LIVE_IMAGE" == "$IMAGE" && "$LIVE_API" == "$API_URL" && "$FORCE" != 1 ]]; then
  NEW_REVISION="$PREVIOUS_REVISION"
  record skipped "" "already serving $IMAGE for $API_URL"
  exit 0
fi
echo "  no (live image: ${LIVE_IMAGE:-none})"

step "3/6 New revision with no traffic (tag: candidate)"
SUFFIX="${GIT_SHA}-$(date -u +%H%M%S)"   # revision names: lowercase letters, digits and hyphens only
NEW_REVISION="${UI_SERVICE}-${SUFFIX}"
if ! gcloud run deploy "$UI_SERVICE" --image "$IMAGE" --region "$REGION" --project "$PROJECT" \
    --service-account "$UI_SA" --no-traffic --tag candidate --revision-suffix "$SUFFIX" \
    --command streamlit \
    "--args=run,src/nsh_pipeline/ui/app.py,--server.port=8080,--server.address=0.0.0.0,--server.headless=true,--server.fileWatcherType=none,--browser.gatherUsageStats=false" \
    --port 8080 --cpu "$UI_CPU" --memory "$UI_MEMORY" --min-instances "$UI_MIN_INSTANCES" \
    --max-instances "$UI_MAX_INSTANCES" --concurrency "$UI_CONCURRENCY" --timeout "$UI_TIMEOUT_SECONDS" \
    --session-affinity \
    --set-env-vars "ARP_API_URL=${API_URL},ARP_API_AUTH=google,ARP_API_AUDIENCE=${UI_API_AUDIENCE}" \
    --labels "git-sha=${GIT_SHA}" --quiet; then
  record failed "" "revision $NEW_REVISION did not start (see Cloud Run logs)"
  exit 1
fi
CANDIDATE_URL="$(tag_url candidate)"
echo "  $NEW_REVISION at $CANDIDATE_URL"

export UI_ID_TOKEN="${UI_ID_TOKEN:-$(gcloud auth print-identity-token)}"
export ID_TOKEN="${ID_TOKEN:-$UI_ID_TOKEN}"

step "4/6 Smoke test the candidate: open the app, ask demo question 1 (traffic still on $PREVIOUS_REVISION)"
if ! "$PY" -m nsh_pipeline.deploy.ui_smoke --params "$PARAMS" --url "$CANDIDATE_URL" --api-url "$API_URL" \
    --out "$REPORT_DIR/ui_smoke_candidate.json" >/dev/null; then
  record failed "$REPORT_DIR/ui_smoke_candidate.json"
  echo "  candidate failed: traffic was never moved"
  exit 1
fi
echo "  passed"

step "5/6 Move 100% of traffic to $NEW_REVISION and smoke test the live URL"
gcloud run services update-traffic "$UI_SERVICE" --region "$REGION" --project "$PROJECT" \
    --to-revisions "${NEW_REVISION}=100" --quiet >/dev/null
if ! "$PY" -m nsh_pipeline.deploy.ui_smoke --params "$PARAMS" --url "$LIVE_URL" --api-url "$API_URL" \
    --out "$REPORT_DIR/ui_smoke_live.json" >/dev/null; then
  echo "  live smoke test failed: rolling traffic back to $PREVIOUS_REVISION"
  gcloud run services update-traffic "$UI_SERVICE" --region "$REGION" --project "$PROJECT" \
      --to-revisions "${PREVIOUS_REVISION}=100" --quiet >/dev/null
  record rolled_back "$REPORT_DIR/ui_smoke_live.json"
  exit 1
fi
echo "  passed"

step "6/6 Record"
record deployed "$REPORT_DIR/ui_smoke_live.json"
echo
echo "Live (private): $LIVE_URL serves $IMAGE ($NEW_REVISION)"
echo "Open it: gcloud run services proxy $UI_SERVICE --region $REGION --project $PROJECT   then http://localhost:8080"
