#!/usr/bin/env bash
# The LLM service arp-llm on Cloud Run (final phase, Kalpan): Ollama + the fine-tuned SQL model, CPU only, private.
# Runs in the serving project (Hiral's); the model was fine-tuned elsewhere and published to its registry.
# See docs/finetuning.md ("Serving") and docs/deployment.md.
#
#   GCP_PROJECT_ID=nsh-capstone-hiral MODEL_VERSION=<run> bash deploy/deploy_llm.sh   # published model
#   GCP_PROJECT_ID=nsh-capstone-hiral MODEL_DIR=models/llm/<run> bash deploy/deploy_llm.sh   # a local export
#   GCP_PROJECT_ID=nsh-capstone-hiral bash deploy/deploy_llm.sh        # no fine-tuned model yet: the base model
#   DRY_RUN=1 ...                                                      # print the commands, change nothing
#   CONNECT_API=0 ...                                                  # do not point arp-api at the new service
#
#   1 model    bundle into build/llm/ (finetune.publish --fetch, or a copy of MODEL_DIR, or empty = base model)
#   2 build    Dockerfile.llm for linux/amd64, push to Artifact Registry (same Docker repository as arp-api)
#   3 identity runtime service account arp-llm-run (no roles)
#   4 deploy   arp-llm: no unauthenticated access, CPU/memory/instances from params.yaml -> deploy.llm
#   5 access   arp-api's service account may call arp-llm (roles/run.invoker), and so may you (smoke test)
#   6 smoke    /api/tags lists the model, and one chat reply comes back
#   7 connect  arp-api uses the engine with this service: API_ENGINE=nl2sql, LLM_BASE_URL, LLM_MODEL,
#              LLM_AUTH=gcp_id_token (environment variables survive later deploy.sh runs)
set -euo pipefail
export CLOUDSDK_CORE_DISABLE_PROMPTS=1

PROJECT="${GCP_PROJECT_ID:?set GCP_PROJECT_ID, e.g. nsh-capstone-hiral}"
PARAMS="${PARAMS:-params.yaml}"
PY="${PYTHON:-python}"
DRY_RUN="${DRY_RUN:-0}"
CONNECT_API="${CONNECT_API:-1}"
MODEL_VERSION="${MODEL_VERSION:-}"
MODEL_DIR="${MODEL_DIR:-}"
BUNDLE_DIR="build/llm"

eval "$("$PY" - "$PARAMS" <<'PYEOF'
import shlex, sys, yaml
d = yaml.safe_load(open(sys.argv[1]))["deploy"]
llm = d["llm"]
values = {"REGION": d["region"], "DOCKER_REPOSITORY": d["docker_repository"], "API_SERVICE": d["service"],
          "API_SA": d["runtime_service_account"], **{k.upper(): v for k, v in llm.items()}}
for key, value in values.items():
    print(f"{key}={shlex.quote(str(value))}")
PYEOF
)"
REGION="${GCP_REGION:-$REGION}"
LLM_SA="${RUNTIME_SERVICE_ACCOUNT}@${PROJECT}.iam.gserviceaccount.com"
API_SA_EMAIL="${API_SA}@${PROJECT}.iam.gserviceaccount.com"
TAG="${MODEL_VERSION:-$(basename "${MODEL_DIR:-base-${BASE_MODEL//[:.]/-}}")}-$(git rev-parse --short=7 HEAD)"
IMAGE_URI="${REGION}-docker.pkg.dev/${PROJECT}/${DOCKER_REPOSITORY}/${IMAGE}:${TAG}"

run() { echo "  + $*"; if [[ "$DRY_RUN" != 1 ]]; then "$@"; fi; }
exists() { "$@" >/dev/null 2>&1; }
step() { echo; echo "== $*"; }
echo "project=$PROJECT region=$REGION service=$SERVICE image=$IMAGE_URI dry_run=$DRY_RUN"

step "1/7 Model bundle -> $BUNDLE_DIR"
run rm -rf "$BUNDLE_DIR"
run mkdir -p "$BUNDLE_DIR"
if [[ -n "$MODEL_VERSION" ]]; then
  run "$PY" -m nsh_pipeline.finetune.publish --params "$PARAMS" --fetch "$MODEL_VERSION" --out "$BUNDLE_DIR"
elif [[ -n "$MODEL_DIR" ]]; then
  for f in model.gguf Modelfile model_card.md run.json; do run cp "$MODEL_DIR/$f" "$BUNDLE_DIR/"; done
else
  echo "  no MODEL_VERSION / MODEL_DIR: the image carries the base model $BASE_MODEL"
  run touch "$BUNDLE_DIR/.base-model"
fi

step "2/7 Build and push $IMAGE_URI"
run gcloud auth configure-docker "${REGION}-docker.pkg.dev" --quiet
run docker buildx build --platform linux/amd64 -f Dockerfile.llm --build-arg "BASE_MODEL=$BASE_MODEL" \
    --build-arg "MODEL_NAME=$MODEL_NAME" --build-arg "OLLAMA_VERSION=$OLLAMA_VERSION" -t "$IMAGE_URI" --push .

step "3/7 Runtime identity $LLM_SA (no roles)"
if exists gcloud iam service-accounts describe "$LLM_SA" --project "$PROJECT"; then
  echo "  exists"
else
  run gcloud iam service-accounts create "$RUNTIME_SERVICE_ACCOUNT" --project "$PROJECT" \
      --display-name "Cloud Run runtime: $SERVICE"
fi

step "4/7 Deploy $SERVICE (private, CPU only)"
run gcloud run deploy "$SERVICE" --image "$IMAGE_URI" --region "$REGION" --project "$PROJECT" \
    --service-account "$LLM_SA" --no-allow-unauthenticated --port 8080 --cpu "$CPU" --memory "$MEMORY" \
    --min-instances "$MIN_INSTANCES" --max-instances "$MAX_INSTANCES" --concurrency "$CONCURRENCY" \
    --timeout "$TIMEOUT_SECONDS" --no-cpu-throttling --labels "model-version=${TAG//[^a-z0-9_-]/-}" --quiet

step "5/7 Who may call $SERVICE"
run gcloud run services add-iam-policy-binding "$SERVICE" --region "$REGION" --project "$PROJECT" \
    --member "serviceAccount:$API_SA_EMAIL" --role roles/run.invoker --quiet
run gcloud run services add-iam-policy-binding "$SERVICE" --region "$REGION" --project "$PROJECT" \
    --member "user:$(gcloud config get-value account 2>/dev/null)" --role roles/run.invoker --quiet

if [[ "$DRY_RUN" == 1 ]]; then echo; echo "(dry run: steps 6-7 skipped)"; exit 0; fi
URL="$(gcloud run services describe "$SERVICE" --region "$REGION" --project "$PROJECT" --format 'value(status.url)')"

step "6/7 Smoke test $URL"
TOKEN="$(gcloud auth print-identity-token)"
curl -sf -H "Authorization: Bearer $TOKEN" "$URL/api/tags" | grep -q "\"$MODEL_NAME" \
  || { echo "  FAILED: $MODEL_NAME is not listed by $URL/api/tags"; exit 1; }
curl -sf -m 120 -H "Authorization: Bearer $TOKEN" "$URL/api/chat" -d "{\"model\": \"$MODEL_NAME\", \"stream\": false,
  \"messages\": [{\"role\": \"user\", \"content\": \"Reply with the JSON {\\\"ok\\\": true}\"}]}" >/dev/null \
  || { echo "  FAILED: no chat reply from $URL"; exit 1; }
echo "  ok: $MODEL_NAME answers"

step "7/7 Point $API_SERVICE at $SERVICE"
if [[ "$CONNECT_API" == 1 ]] && exists gcloud run services describe "$API_SERVICE" --region "$REGION" --project "$PROJECT"; then
  run gcloud run services update "$API_SERVICE" --region "$REGION" --project "$PROJECT" --quiet \
      --update-env-vars "API_ENGINE=nl2sql,LLM_BASE_URL=${URL},LLM_MODEL=${MODEL_NAME},LLM_AUTH=gcp_id_token"
else
  echo "  skipped (CONNECT_API=0 or no $API_SERVICE service)"
fi
echo; echo "Done: $SERVICE serves $MODEL_NAME at $URL"
