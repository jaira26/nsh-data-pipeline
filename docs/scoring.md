# Denial-risk scoring (`swipe_risk`)

Final phase, Kalpan. The phase-2 denial model, used in the product: every swipe gets a denial-risk score
from the **production** model, so the text-to-SQL assistant can answer risk questions ("which clients have the
most high-risk swipes this month?") through the semantic layer.

```bash
python -m nsh_pipeline.scoring.run --processed-dir data/processed --params params.yaml   # DVC stage: scoring
python -m nsh_pipeline.scoring.run --model-dir models/best --threshold 0.55              # local model, no registry
```

## Output: `data/scoring/swipe_risk.parquet`

| Column | Type | Meaning |
|---|---|---|
| `swipe_id` | string | joins to `swipes` |
| `risk_score` | float64 | predicted denial probability, 0–1 |
| `risk_flag` | bool | `risk_score >= threshold` (the threshold the production model was promoted with) |
| `model_version` | string | registry version, e.g. `v20261205-…`; `local:<model_name>` with `--model-dir` |
| `scored_at` | timestamp (UTC) | one value per run |

Plus `data/scoring/swipe_risk.json`: rows, flagged count and rate, mean risk, model version, threshold.

The output is in its own folder (not `data/processed/`) because `data/processed` is the preprocess stage's
DVC output; the warehouse loads `swipe_risk` from `params.yaml → scoring.out_dir` (governed view `swipe_risk`,
see `docs/semantic_layer.md`).

## How it works
- **Model:** the registry's production version (`params.yaml → registry`; `REGISTRY_BACKEND=gcp` reads Artifact
  Registry), with its recorded threshold. The validation gate, the bias gate, the registry and scoring all use
  the same threshold (`model_validation.threshold_method`), so `risk_flag` means the same thing everywhere.
- **Rows:** every swipe, **pended ones included** (they have no label yet, so they are not training rows, but they
  are exactly the ones worth scoring). Features come from `modeling.features.build_feature_frame`, the same code
  that builds the training set (tested: identical feature values for every decided swipe). A swipe missing a
  feature (no medical plan, orphan member) is left out and counted in the log.
- **When:** the `scoring` DVC stage runs after `register` and is `always_changed`, because the production model
  lives in the registry, outside DVC. After a retrain promotes a new version, rerun it.

## Tests
`tests/scoring/`: every scorable swipe scored (pended included), the output contract, feature parity with
training, threshold checks, registry and local models, a missing production model, the CLI.
