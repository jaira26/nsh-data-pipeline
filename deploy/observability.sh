#!/usr/bin/env bash
# Observability for the Cloud Run deployment (final phase, Hiral). See docs/deployment.md (Observability) and
# docs/runbooks.md. Called by deploy/setup.sh step 12; safe to run on its own and to run again.
#
#   GCP_PROJECT_ID=nsh-capstone-hiral bash deploy/observability.sh
#   DRY_RUN=1 GCP_PROJECT_ID=nsh-capstone-hiral bash deploy/observability.sh
#
#   1 log-based metrics   deploy/monitoring/log_metrics.yaml (audit lines, deployments, quality)   create or update
#   2 email channel(s)    one per address in the Secret Manager secret alert-email-to (no address in the repo)
#   3 alert policies      deploy/monitoring/alerts.yaml                                        create or update
#   4 dashboard           deploy/monitoring/dashboard.json                                     create or update
set -euo pipefail
export CLOUDSDK_CORE_DISABLE_PROMPTS=1

PROJECT="${GCP_PROJECT_ID:?set GCP_PROJECT_ID, e.g. nsh-capstone-hiral}"
PY="${PYTHON:-python}"
DRY_RUN="${DRY_RUN:-0}"
ALERT_SECRET="${ALERT_SECRET:-alert-email-to}"
HERE="$(cd "$(dirname "$0")" && pwd)"
MON="$HERE/monitoring"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

run() { echo "  + $*"; if [[ "$DRY_RUN" != 1 ]]; then "$@"; fi; }
exists() { "$@" >/dev/null 2>&1; }

echo "-- log-based metrics"
"$PY" - "$MON/log_metrics.yaml" "$TMP" <<'PYEOF'
import json, sys, yaml
for name, config in yaml.safe_load(open(sys.argv[1])).items():
    json.dump(config, open(f"{sys.argv[2]}/metric_{name}.json", "w"))
PYEOF
for file in "$TMP"/metric_*.json; do
  name="$(basename "$file" .json)"; name="${name#metric_}"
  if exists gcloud logging metrics describe "$name" --project "$PROJECT"; then
    run gcloud logging metrics update "$name" --config-from-file "$file" --project "$PROJECT" --quiet
  else
    run gcloud logging metrics create "$name" --config-from-file "$file" --project "$PROJECT" --quiet
  fi
done

echo "-- email notification channel(s) from the secret $ALERT_SECRET"
CHANNELS=()
RECIPIENTS="$(gcloud secrets versions access latest --secret "$ALERT_SECRET" --project "$PROJECT" 2>/dev/null || true)"
n=0
for address in $(echo "$RECIPIENTS" | tr ',;' '  '); do
  n=$((n + 1))
  channel="$(gcloud beta monitoring channels list --project "$PROJECT" \
      --filter "type=\"email\" AND labels.email_address=\"$address\"" --format 'value(name)' 2>/dev/null | head -1)"
  if [[ -n "$channel" ]]; then
    echo "  recipient $n: channel exists"
  elif [[ "$DRY_RUN" == 1 ]]; then
    echo "  + gcloud beta monitoring channels create --type email (recipient $n; address not printed)"
    channel="projects/$PROJECT/notificationChannels/DRY_RUN_$n"
  else
    echo "  + gcloud beta monitoring channels create --type email (recipient $n; address not printed)"
    channel="$(gcloud beta monitoring channels create --project "$PROJECT" --display-name "NSH alerts $n" \
        --type email --channel-labels "email_address=$address" --format 'value(name)')"
  fi
  CHANNELS+=("$channel")
done
if [[ ${#CHANNELS[@]} -eq 0 ]]; then echo "  no recipients in $ALERT_SECRET: alerts are created without email"; fi

echo "-- alert policies"
"$PY" - "$MON/alerts.yaml" "$TMP" ${CHANNELS[@]+"${CHANNELS[@]}"} <<'PYEOF'
import json, sys, yaml
alerts, out, channels = yaml.safe_load(open(sys.argv[1])), sys.argv[2], sys.argv[3:]
for i, a in enumerate(alerts):
    policy = {
        "displayName": a["displayName"], "severity": a["severity"], "combiner": "OR",
        "documentation": {"content": a["documentation"], "mimeType": "text/markdown"},
        "conditions": [{"displayName": a["displayName"], "conditionThreshold": {
            "filter": " ".join(a["filter"].split()),
            "aggregations": [{"alignmentPeriod": a["period"], "perSeriesAligner": a["aligner"],
                              "crossSeriesReducer": a["reducer"]}],
            "comparison": "COMPARISON_GT", "thresholdValue": a["threshold"], "duration": a["duration"],
            "trigger": {"count": 1}}}],
        "alertStrategy": {"autoClose": "1800s"},
        "notificationChannels": channels,
    }
    json.dump(policy, open(f"{out}/alert_{i}.json", "w"))
    open(f"{out}/alert_{i}.name", "w").write(a["displayName"])
PYEOF
for file in "$TMP"/alert_*.json; do
  display="$(cat "${file%.json}.name")"
  existing="$(gcloud monitoring policies list --project "$PROJECT" --filter "displayName=\"$display\"" \
      --format 'value(name)' 2>/dev/null | head -1)"
  if [[ -n "$existing" && ${#CHANNELS[@]} -gt 0 ]]; then
    # Keep thresholds and text in step with alerts.yaml (only when the email channels are known, so an update
    # never drops them).
    run gcloud monitoring policies update "$existing" --policy-from-file "$file" --project "$PROJECT" --quiet
  elif [[ -n "$existing" ]]; then
    echo "  exists: $display (not updated: no email channels known)"
  else
    # A log-based metric created a moment ago can take a minute to be usable in a policy: retry once.
    run gcloud monitoring policies create --policy-from-file "$file" --project "$PROJECT" --quiet \
      || { echo "  retrying in 60 s (new log-based metric not ready yet)"; sleep 60;
           run gcloud monitoring policies create --policy-from-file "$file" --project "$PROJECT" --quiet; }
  fi
done

echo "-- dashboard"
DISPLAY_NAME="$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["displayName"])' "$MON/dashboard.json")"
DASHBOARD="$(gcloud monitoring dashboards list --project "$PROJECT" --filter "displayName=\"$DISPLAY_NAME\"" \
    --format 'value(name)' 2>/dev/null | head -1)"
if [[ -n "$DASHBOARD" ]]; then
  ETAG="$(gcloud monitoring dashboards describe "$DASHBOARD" --project "$PROJECT" --format 'value(etag)')"
  "$PY" -c 'import json,sys; d=json.load(open(sys.argv[1])); d["etag"]=sys.argv[2]; json.dump(d, open(sys.argv[3],"w"))' \
      "$MON/dashboard.json" "$ETAG" "$TMP/dashboard.json"
  run gcloud monitoring dashboards update "$DASHBOARD" --config-from-file "$TMP/dashboard.json" --project "$PROJECT" --quiet
else
  run gcloud monitoring dashboards create --config-from-file "$MON/dashboard.json" --project "$PROJECT" --quiet
fi
echo "  https://console.cloud.google.com/monitoring/dashboards?project=$PROJECT"
