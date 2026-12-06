#!/usr/bin/env bash
# One-time setup for the reporting app on Cloud Run (final phase, Hiral; decision 191). deploy/setup.sh step 14
# runs it; on its own it is the quick way to add the app to a project that is already set up. Idempotent.
#
#   GCP_PROJECT_ID=nsh-capstone-hiral INVOKERS="user:a@example.com,user:b@example.com" bash deploy/ui_setup.sh
#   DRY_RUN=1 ...                                                            # only print the changes
#
#   identity   arp-ui-run: the app's service account; its only role is run.invoker on arp-api
#   service    arp-ui: private placeholder (Google's hello image) with custom audience arp-ui, until the first
#              deploy/ui_deploy.sh; CI may deploy as arp-ui-run
#   warm-up    arp-warmup: Cloud Scheduler's identity on demo day (deploy/demo_day.sh); run.invoker on arp-api, arp-ui
#   who        run.invoker on arp-ui for CI (smoke tests), arp-warmup and INVOKERS (the team, given at run time,
#              never in the repository). Nothing is public: there is no allUsers binding anywhere.
set -euo pipefail
export CLOUDSDK_CORE_DISABLE_PROMPTS=1

PROJECT="${GCP_PROJECT_ID:?set GCP_PROJECT_ID, e.g. nsh-capstone-hiral}"
PARAMS="${PARAMS:-params.yaml}"
PY="${PYTHON:-python}"
DRY_RUN="${DRY_RUN:-0}"
INVOKERS="${INVOKERS:-}"

eval "$("$PY" - "$PARAMS" <<'PYEOF'
import shlex, sys, yaml
d = yaml.safe_load(open(sys.argv[1]))["deploy"]
print(f"REGION={shlex.quote(str(d['region']))}")
print(f"API_SERVICE={shlex.quote(str(d['service']))}")
for key in ("service", "runtime_service_account", "audience"):
    print(f"UI_{key.upper()}={shlex.quote(str(d['ui'][key]))}")
print(f"WARMUP_ACCOUNT={shlex.quote(str(d['demo']['warmup_service_account']))}")
PYEOF
)"
REGION="${GCP_REGION:-$REGION}"
CI_SA="${GCP_CI_SERVICE_ACCOUNT:-nsh-model-ci@${PROJECT}.iam.gserviceaccount.com}"
UI_SA="${UI_RUNTIME_SERVICE_ACCOUNT}@${PROJECT}.iam.gserviceaccount.com"
WARMUP_SA="${WARMUP_ACCOUNT}@${PROJECT}.iam.gserviceaccount.com"

run() { echo "  + $*"; if [[ "$DRY_RUN" != 1 ]]; then "$@"; fi; }
exists() { "$@" >/dev/null 2>&1; }
account() {  # account <name> <description>
  if exists gcloud iam service-accounts describe "$1@${PROJECT}.iam.gserviceaccount.com" --project "$PROJECT"; then
    echo "  $1 exists"
  else
    run gcloud iam service-accounts create "$1" --project "$PROJECT" --display-name "$2"
  fi
}
invoker() {  # invoker <service> <member>
  run gcloud run services add-iam-policy-binding "$1" --region "$REGION" --project "$PROJECT" \
      --member "$2" --role roles/run.invoker --quiet >/dev/null
}

echo "  identities"
account "$UI_RUNTIME_SERVICE_ACCOUNT" "Cloud Run runtime: $UI_SERVICE (only run.invoker on $API_SERVICE)"
account "$WARMUP_ACCOUNT" "Cloud Scheduler on demo day: warm-up calls to $API_SERVICE and $UI_SERVICE"
run gcloud iam service-accounts add-iam-policy-binding "$UI_SA" --project "$PROJECT" \
    --member "serviceAccount:$CI_SA" --role roles/iam.serviceAccountUser --quiet >/dev/null

echo "  service $UI_SERVICE"
if exists gcloud run services describe "$UI_SERVICE" --region "$REGION" --project "$PROJECT"; then
  echo "  $UI_SERVICE exists"
else
  run gcloud run deploy "$UI_SERVICE" --image us-docker.pkg.dev/cloudrun/container/hello --region "$REGION" \
      --project "$PROJECT" --service-account "$UI_SA" --no-allow-unauthenticated --min-instances 0 \
      --max-instances 1 --add-custom-audiences "$UI_AUDIENCE" --quiet
fi

echo "  who may call what (roles/run.invoker)"
invoker "$API_SERVICE" "serviceAccount:$UI_SA"
invoker "$API_SERVICE" "serviceAccount:$WARMUP_SA"
invoker "$UI_SERVICE" "serviceAccount:$WARMUP_SA"
invoker "$UI_SERVICE" "serviceAccount:$CI_SA"
if [[ -n "$INVOKERS" ]]; then
  IFS=',' read -r -a members <<< "$INVOKERS"
  for member in "${members[@]}"; do invoker "$UI_SERVICE" "$member"; done
else
  echo "  INVOKERS not set: only CI and the warm-up identity may open $UI_SERVICE (add the team with INVOKERS=...)"
fi
echo "  done: open the app with  gcloud run services proxy $UI_SERVICE --region $REGION --project $PROJECT"
