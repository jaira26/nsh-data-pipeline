#!/usr/bin/env bash
# GCP infrastructure for the Cloud Run deployment (phase 3, Hiral). See docs/deployment.md.
# Idempotent: creates only what is missing, so a second run changes nothing. Settings: params.yaml -> deploy.
#
#   GCP_PROJECT_ID=nsh-capstone-hiral bash deploy/setup.sh             # create / update
#   DRY_RUN=1 GCP_PROJECT_ID=nsh-capstone-hiral bash deploy/setup.sh   # only print the changes
#   INVOKERS="user:a@example.com,user:b@example.com" ...               # optional: who may call the service
#   FINETUNERS="user:a@example.com" ...                                 # optional: who may submit Vertex AI jobs
set -euo pipefail
export CLOUDSDK_CORE_DISABLE_PROMPTS=1   # gcloud never waits for a y/N answer: scripts must not hang

PROJECT="${GCP_PROJECT_ID:?set GCP_PROJECT_ID, e.g. nsh-capstone-hiral}"
PARAMS="${PARAMS:-params.yaml}"
PY="${PYTHON:-python}"
DRY_RUN="${DRY_RUN:-0}"
INVOKERS="${INVOKERS:-}"
FINETUNERS="${FINETUNERS:-}"

# Read params.yaml -> deploy into shell variables (SERVICE, REGION, DOCKER_REPOSITORY, ...).
eval "$("$PY" - "$PARAMS" <<'PYEOF'
import shlex, sys, yaml
d = yaml.safe_load(open(sys.argv[1]))["deploy"]
for key in ("service", "region", "docker_repository", "runtime_service_account", "cpu", "memory",
            "min_instances", "max_instances", "concurrency", "timeout_seconds", "keep_images", "budget_usd"):
    print(f"{key.upper()}={shlex.quote(str(d[key]))}")
v = yaml.safe_load(open(sys.argv[1])).get("finetune", {}).get("vertex", {})
for key in ("region", "staging_bucket", "service_account"):
    print(f"VERTEX_{key.upper()}={shlex.quote(str(v.get(key) or ''))}")
PYEOF
)"
REGION="${GCP_REGION:-$REGION}"
CI_SA="${GCP_CI_SERVICE_ACCOUNT:-nsh-model-ci@${PROJECT}.iam.gserviceaccount.com}"
RUN_SA="${RUNTIME_SERVICE_ACCOUNT}@${PROJECT}.iam.gserviceaccount.com"
VERTEX_REGION="${VERTEX_REGION:-us-central1}"
VERTEX_BUCKET="${VERTEX_STAGING_BUCKET:-gs://${PROJECT}-vertex}"           # params: finetune.vertex.staging_bucket
FT_SA="${VERTEX_SERVICE_ACCOUNT:-nsh-finetune@${PROJECT}.iam.gserviceaccount.com}"  # finetune.vertex.service_account

run() { echo "  + $*"; if [[ "$DRY_RUN" != 1 ]]; then "$@"; fi; }
exists() { "$@" >/dev/null 2>&1; }
step() { echo; echo "== $*"; }

echo "project=$PROJECT region=$REGION service=$SERVICE repo=$DOCKER_REPOSITORY dry_run=$DRY_RUN"

step "1/9 Enable APIs"
run gcloud services enable run.googleapis.com artifactregistry.googleapis.com iam.googleapis.com \
    logging.googleapis.com monitoring.googleapis.com billingbudgets.googleapis.com \
    aiplatform.googleapis.com storage.googleapis.com --project "$PROJECT"

step "2/9 Docker repository $DOCKER_REPOSITORY (serving images) + cleanup policy"
if exists gcloud artifacts repositories describe "$DOCKER_REPOSITORY" --location "$REGION" --project "$PROJECT"; then
  echo "  exists"
else
  run gcloud artifacts repositories create "$DOCKER_REPOSITORY" --repository-format=docker \
      --location "$REGION" --project "$PROJECT" --description "Serving images for Cloud Run (phase 3)"
fi
POLICY_FILE="$(mktemp)"
trap 'rm -f "$POLICY_FILE"' EXIT
cat > "$POLICY_FILE" <<JSON
[
  {"name": "keep-newest", "action": {"type": "Keep"}, "mostRecentVersions": {"keepCount": $KEEP_IMAGES}},
  {"name": "delete-older", "action": {"type": "Delete"}, "condition": {"tagState": "any", "olderThan": "1d"}}
]
JSON
run gcloud artifacts repositories set-cleanup-policies "$DOCKER_REPOSITORY" --location "$REGION" \
    --project "$PROJECT" --policy "$POLICY_FILE" --no-dry-run

step "3/9 Runtime service account $RUN_SA (no roles: the model is inside the image)"
if exists gcloud iam service-accounts describe "$RUN_SA" --project "$PROJECT"; then
  echo "  exists"
else
  run gcloud iam service-accounts create "$RUNTIME_SERVICE_ACCOUNT" --project "$PROJECT" \
      --display-name "Cloud Run runtime: $SERVICE"
fi

step "4/9 Extra roles for the CI identity $CI_SA (least privilege)"
run gcloud artifacts repositories add-iam-policy-binding "$DOCKER_REPOSITORY" --location "$REGION" \
    --project "$PROJECT" --member "serviceAccount:$CI_SA" --role roles/artifactregistry.writer --quiet
run gcloud projects add-iam-policy-binding "$PROJECT" --member "serviceAccount:$CI_SA" \
    --role roles/run.developer --condition None --quiet
run gcloud iam service-accounts add-iam-policy-binding "$RUN_SA" --project "$PROJECT" \
    --member "serviceAccount:$CI_SA" --role roles/iam.serviceAccountUser --quiet
run gcloud projects add-iam-policy-binding "$PROJECT" --member "serviceAccount:$CI_SA" \
    --role roles/logging.logWriter --condition None --quiet     # deploy records -> Cloud Logging

step "5/9 Cloud Run service $SERVICE (placeholder image until the first deploy)"
if exists gcloud run services describe "$SERVICE" --region "$REGION" --project "$PROJECT"; then
  echo "  exists (each deploy applies the settings from params.yaml)"
else
  run gcloud run deploy "$SERVICE" --image us-docker.pkg.dev/cloudrun/container/hello \
      --region "$REGION" --project "$PROJECT" --service-account "$RUN_SA" --no-allow-unauthenticated \
      --cpu "$CPU" --memory "$MEMORY" --min-instances "$MIN_INSTANCES" --max-instances "$MAX_INSTANCES" \
      --concurrency "$CONCURRENCY" --timeout "$TIMEOUT_SECONDS" --quiet
fi

step "6/9 Custom audience \"$SERVICE\" (one CI identity token works for the candidate tag URL and the live URL)"
AUDIENCES="$(gcloud run services describe "$SERVICE" --region "$REGION" --project "$PROJECT" \
    --format 'value(metadata.annotations["run.googleapis.com/custom-audiences"])' 2>/dev/null || true)"
if [[ "$AUDIENCES" == *"\"$SERVICE\""* ]]; then
  echo "  exists"
else
  run gcloud run services update "$SERVICE" --region "$REGION" --project "$PROJECT" \
      --add-custom-audiences "$SERVICE" --quiet
fi

step "7/9 Who may call the service (roles/run.invoker)"
run gcloud run services add-iam-policy-binding "$SERVICE" --region "$REGION" --project "$PROJECT" \
    --member "serviceAccount:$CI_SA" --role roles/run.invoker --quiet
if [[ -n "$INVOKERS" ]]; then
  IFS=',' read -r -a extra_invokers <<< "$INVOKERS"
  for member in "${extra_invokers[@]}"; do
    run gcloud run services add-iam-policy-binding "$SERVICE" --region "$REGION" --project "$PROJECT" \
        --member "$member" --role roles/run.invoker --quiet
  done
fi

step "8/9 Budget alert: $BUDGET_USD USD a month for $PROJECT (email at 50 %, 90 %, 100 % and forecast 100 %)"
BILLING_ACCOUNT="$(gcloud billing projects describe "$PROJECT" --format 'value(billingAccountName)' 2>/dev/null || true)"
BILLING_ACCOUNT="${BILLING_ACCOUNT#billingAccounts/}"
BUDGET_NAME="$PROJECT monthly"
if [[ -z "$BILLING_ACCOUNT" ]]; then
  echo "  no billing account linked to $PROJECT: skipped"
elif gcloud billing budgets list --billing-account "$BILLING_ACCOUNT" --format 'value(displayName)' 2>/dev/null \
    | grep -qxF "$BUDGET_NAME"; then
  echo "  exists"
else
  # Emails go to the billing account's admins and users (the project owner): no address in the repository.
  run gcloud billing budgets create --billing-account "$BILLING_ACCOUNT" --display-name "$BUDGET_NAME" \
      --budget-amount "${BUDGET_USD}USD" --filter-projects "projects/$PROJECT" \
      --threshold-rule percent=0.5 --threshold-rule percent=0.9 --threshold-rule percent=1.0 \
      --threshold-rule percent=1.0,basis=forecasted-spend
fi

step "9/9 Vertex AI fine-tuning: bucket $VERTEX_BUCKET ($VERTEX_REGION), job identity $FT_SA"
if exists gcloud storage buckets describe "$VERTEX_BUCKET" --project "$PROJECT"; then
  echo "  bucket exists"
else
  run gcloud storage buckets create "$VERTEX_BUCKET" --project "$PROJECT" --location "$VERTEX_REGION" \
      --uniform-bucket-level-access --public-access-prevention
fi
if exists gcloud iam service-accounts describe "$FT_SA" --project "$PROJECT"; then
  echo "  job service account exists"
else
  run gcloud iam service-accounts create "${FT_SA%%@*}" --project "$PROJECT" \
      --display-name "Vertex AI fine-tuning jobs"
fi
# The job reads and writes its bucket and writes logs; nothing else.
run gcloud storage buckets add-iam-policy-binding "$VERTEX_BUCKET" --project "$PROJECT" \
    --member "serviceAccount:$FT_SA" --role roles/storage.objectAdmin --quiet
run gcloud projects add-iam-policy-binding "$PROJECT" --member "serviceAccount:$FT_SA" \
    --role roles/logging.logWriter --condition None --quiet
# Who may submit jobs: CI (finetune.yml) and FINETUNERS (e.g. Kalpan from a laptop).
submitters=("serviceAccount:$CI_SA")
if [[ -n "$FINETUNERS" ]]; then
  IFS=',' read -r -a extra_submitters <<< "$FINETUNERS"
  submitters+=("${extra_submitters[@]}")
fi
for member in "${submitters[@]}"; do
  run gcloud projects add-iam-policy-binding "$PROJECT" --member "$member" --role roles/aiplatform.user \
      --condition None --quiet
  run gcloud iam service-accounts add-iam-policy-binding "$FT_SA" --project "$PROJECT" --member "$member" \
      --role roles/iam.serviceAccountUser --quiet
  run gcloud storage buckets add-iam-policy-binding "$VERTEX_BUCKET" --project "$PROJECT" --member "$member" \
      --role roles/storage.objectAdmin --quiet
done

echo
echo "Done. Service URL:"
if [[ "$DRY_RUN" != 1 ]]; then
  gcloud run services describe "$SERVICE" --region "$REGION" --project "$PROJECT" --format 'value(status.url)'
else
  echo "  (dry run: nothing created)"
fi