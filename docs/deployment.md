# Cloud deployment & CD on GCP (phase 3)

Owner: Hiral Hitesh Rana · Guidelines §2, §3.1–3.3, §6.1–6.2, §6.4 · Settings: `params.yaml → deploy`

## Decision

| Question | Decision | Why |
|---|---|---|
| Cloud or edge | **Cloud** | The model scores card swipes for NSH's central reporting and operations systems; no device constraint, so edge (guidelines §4) does not apply |
| Provider | **Google Cloud Platform**, project `nsh-capstone-hiral` | Already hosts the model registry (Artifact Registry), keyless GitHub login (WIF) and the alert secrets |
| Service | **Cloud Run**, service `arp-api` (the Ask API: `/predict`, `/health`, `/metrics`, …) | One container per version, HTTPS, scale to zero, per-request billing, revision history with instant rollback, Cloud Logging and Monitoring built in. GKE adds cluster work we don't need; Vertex AI endpoints keep a node running |
| Model in the service | **Baked into the image** at build time | The workflow fetches the production bundle and adds it to the image as a local registry (`REGISTRY_BACKEND=local`). One image = one model version, so rolling back a revision also rolls back the model; no gcloud CLI and no GCP roles in the container |
| Access | **Authenticated** (Cloud Run IAM, `roles/run.invoker`) | The API returns denial-risk scores; it is not public |

## Service settings

| Setting | Value | Reason |
|---|---|---|
| Region | us-east1 | Same as the registry |
| CPU / memory | 1 vCPU / 2 GiB | pandas, scikit-learn, LightGBM and DuckDB in one process |
| Instances | min 0, max 3 | Scale to zero when idle; cap the cost |
| Concurrency | 20 | Requests are small and quick |
| Timeout | 60 s | Batch `/predict` of up to 1000 swipes |
| Image | `us-east1-docker.pkg.dev/<project>/nsh-docker/arp-api:<model_version>-<sha7>` | Every tag names its model and code |
| Runtime identity | `arp-api-run` service account, no roles | The model is inside the image |

## How a deployment happens (planned, steps 3–7)

1. `.github/workflows/deploy.yml` starts when the model pipeline on `main` promotes a model, when serving code changes, or by hand.
2. Keyless login (WIF) → read the production pointer → fetch its bundle.
3. Build `Dockerfile.serve` with the bundle inside → push it to `nsh-docker`.
4. Deploy a new Cloud Run revision with no traffic → smoke test `/health` (expected model version) and `/predict`.
5. Pass → move 100% of traffic to it. Fail → traffic stays on the previous revision and an alert email goes out.
6. Every attempt is written to `reports/deploy/deployment.json` and Cloud Logging.

## Call the service

```bash
URL=$(gcloud run services describe arp-api --region us-east1 --format 'value(status.url)')
curl -H "Authorization: Bearer $(gcloud auth print-identity-token)" "$URL/health"
```