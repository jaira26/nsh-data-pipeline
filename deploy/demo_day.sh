#!/usr/bin/env bash
# Demo day switch (final phase, Hiral; decision 191). Same as python -m nsh_pipeline.deploy.demo; see its docstring.
#
#   GCP_PROJECT_ID=nsh-capstone-hiral bash deploy/demo_day.sh on       # min instances 1, warm-ups (app 5 min,
#                                                                       # questions 10 min, one per minute),
#                                                                       # demo answers cached, rollback tagged
#   bash deploy/demo_day.sh status
#   bash deploy/demo_day.sh rollback arp-api                           # only if the live version misbehaves
#   bash deploy/demo_day.sh off                                        # after the demo
set -euo pipefail
export CLOUDSDK_CORE_DISABLE_PROMPTS=1
export GCP_PROJECT_ID="${GCP_PROJECT_ID:-nsh-capstone-hiral}"
PY="${PYTHON:-python}"
command="${1:?usage: demo_day.sh on|off|status|rollback <service>}"
if [[ "$command" == rollback ]]; then
  exec "$PY" -m nsh_pipeline.deploy.demo rollback --service "${2:?usage: demo_day.sh rollback arp-api|arp-llm|arp-ui}" \
      --params "${PARAMS:-params.yaml}"
fi
exec "$PY" -m nsh_pipeline.deploy.demo "$command" --params "${PARAMS:-params.yaml}"
