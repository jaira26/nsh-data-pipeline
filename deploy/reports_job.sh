#!/usr/bin/env bash
# Cloud Run job that re-runs and emails the saved reports that are due (final phase, Hiral). See docs/deployment.md.
# It uses the same image as the live arp-api revision (same code, engine and warehouse) with another command:
#   python -m nsh_pipeline.api.reports run-due --params params.yaml
# Cloud Scheduler starts it every hour (deploy/setup.sh step 11). Called by setup.sh (first time, with the live
# image) and by deploy/deploy.sh after every successful deploy, so the job never runs older code than the API.
#
#   GCP_PROJECT_ID=nsh-capstone-hiral bash deploy/reports_job.sh <image>
#
# SMTP_HOST, SMTP_PORT, SMTP_USER and ALERT_EMAIL_FROM come from the environment (the deploy workflow sets them);
# the password comes from Secret Manager at run time. Without SMTP_HOST the job logs the emails instead of sending.
set -euo pipefail
export CLOUDSDK_CORE_DISABLE_PROMPTS=1

IMAGE="${1:?usage: reports_job.sh <image>}"
PROJECT="${GCP_PROJECT_ID:?set GCP_PROJECT_ID, e.g. nsh-capstone-hiral}"
PARAMS="${PARAMS:-params.yaml}"
PY="${PYTHON:-python}"
DRY_RUN="${DRY_RUN:-0}"

eval "$("$PY" - "$PARAMS" <<'PYEOF'
import shlex, sys, yaml
d = yaml.safe_load(open(sys.argv[1]))["deploy"]
print(f"REGION={shlex.quote(str(d['region']))}")
for key in ("name", "service_account", "smtp_secret", "cpu", "memory", "timeout_seconds"):
    print(f"JOB_{key.upper()}={shlex.quote(str(d['reports_job'][key]))}")
PYEOF
)"
REGION="${GCP_REGION:-$REGION}"
JOB_SA="${JOB_SERVICE_ACCOUNT}@${PROJECT}.iam.gserviceaccount.com"

ENV_VARS="API_STORE_BACKEND=firestore,GCP_PROJECT_ID=${PROJECT}"
for name in SMTP_HOST SMTP_PORT SMTP_USER ALERT_EMAIL_FROM; do
  if [[ -n "${!name:-}" ]]; then ENV_VARS+=",${name}=${!name}"; fi
done
SECRETS=()
if [[ -n "${SMTP_HOST:-}" ]]; then
  SECRETS=(--set-secrets "SMTP_PASSWORD=${JOB_SMTP_SECRET}:latest")
else
  echo "  SMTP_HOST is not set: the job will log report emails instead of sending them"
fi

cmd=(gcloud run jobs deploy "$JOB_NAME" --image "$IMAGE" --region "$REGION" --project "$PROJECT"
     --service-account "$JOB_SA" --command python
     "--args=-m,nsh_pipeline.api.reports,run-due,--params,params.yaml"
     --set-env-vars "$ENV_VARS" ${SECRETS[@]+"${SECRETS[@]}"}
     --cpu "$JOB_CPU" --memory "$JOB_MEMORY" --tasks 1 --max-retries 0 --task-timeout "${JOB_TIMEOUT_SECONDS}s"
     --labels "git-sha=${IMAGE##*-}" --quiet)
echo "  + ${cmd[*]}"
if [[ "$DRY_RUN" != 1 ]]; then "${cmd[@]}"; fi
