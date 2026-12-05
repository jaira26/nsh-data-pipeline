# Model bias report

Data `data-v2.0` · code `959d12392107` · generated 2026-12-05T22:29:58+00:00

## Verdict

- **Fairness gate passed.** Selected model: **`logistic_regression`** (base `logistic_regression`, no mitigation needed), decision threshold 0.549. Saved in `models/candidates/logistic_regression`.
- logistic_regression has the best validation PR-AUC and passes the fairness gate.
- Test split (test, never used to choose): PR-AUC 0.246, ROC-AUC 0.718, recall 56.5%, precision 21.0%.
- No group is flagged on the test split (38 group × metric tests).

## Candidates

Ranked by validation PR-AUC; the selected model is the first one that passes the gate on the validation split. Gaps are the largest worse-than-overall gap of any judged group.

| # | Candidate | Mitigation | Val PR-AUC | Val worst FPR gap | Val worst recall gap | Val gate | Test PR-AUC | Test gate |
|---|---|---|---|---|---|---|---|---|
| 1 | `logistic_regression` ★ | – | 0.253 | 8.6 pts | 6.2 pts | passed | 0.246 | passed |
| 2 | `random_forest` | – | 0.225 | 5.5 pts | 1.6 pts | passed | 0.264 | passed |
| 3 | `lightgbm` | – | 0.224 | 6.1 pts | 3.5 pts | passed | 0.277 | passed |

![Fairness against performance](fairness_vs_performance.png)

## Mitigation

No candidate failed the gate on validation, so no mitigation was needed.
## Per-slice results: `logistic_regression`, test split

Decision threshold 0.549. Overall: selection 27.0%, FPR 23.8%, recall 56.5%, precision 21.0%, 1,853 swipes with 186 denials.

### state

| Group | Swipes | Denials | Selection | FPR | Recall | Precision | Verdict |
|---|---|---|---|---|---|---|---|
| AZ | 99 | 3 | 16.2% | 15.6% | 33.3% | 6.2% | too small for recall |
| CA | 334 | 42 | 34.4% | 28.4% | 76.2% | 27.8% | ok |
| CO | 45 | 3 | 35.6% | 31.0% | 100.0% | 18.8% | too small for recall |
| ID | 61 | 3 | 14.8% | 12.1% | 66.7% | 22.2% | too small for recall |
| NV | 49 | 0 | 14.3% | 14.3% | – | 0.0% | too small for recall |
| NY | 31 | 4 | 35.5% | 33.3% | 50.0% | 18.2% | too small for FPR, recall |
| OR | 865 | 98 | 30.4% | 27.1% | 56.1% | 20.9% | ok |
| TX | 107 | 7 | 10.3% | 11.0% | 0.0% | 0.0% | too small for recall |
| UT | 68 | 6 | 14.7% | 12.9% | 33.3% | 20.0% | too small for recall |
| WA | 194 | 20 | 22.2% | 20.1% | 40.0% | 18.6% | too small for recall |

Largest gap between two judged groups: selection 25.3 pts (CO vs TX); FPR 19.9 pts (CO vs TX); recall 20.1 pts (OR vs CA); precision 9.2 pts (WA vs CA).

![state](slices_state.png)

### group_size_bucket

| Group | Swipes | Denials | Selection | FPR | Recall | Precision | Verdict |
|---|---|---|---|---|---|---|---|
| 1-9 | 187 | 23 | 23.0% | 17.1% | 65.2% | 34.9% | too small for recall |
| 10-24 | 511 | 30 | 18.4% | 17.0% | 40.0% | 12.8% | ok |
| 25-49 | 355 | 38 | 30.1% | 26.5% | 60.5% | 21.5% | ok |
| 50-99 | 78 | 7 | 17.9% | 16.9% | 28.6% | 14.3% | too small for recall |
| 100-249 | 518 | 65 | 30.7% | 26.9% | 56.9% | 23.3% | ok |
| 250+ | 204 | 23 | 41.2% | 37.6% | 69.6% | 19.0% | too small for recall |

Largest gap between two judged groups: selection 23.2 pts (250+ vs 50-99); FPR 20.7 pts (250+ vs 50-99); recall 20.5 pts (10-24 vs 25-49); precision 22.1 pts (10-24 vs 1-9).

![group_size_bucket](slices_group_size_bucket.png)

### age_band

| Group | Swipes | Denials | Selection | FPR | Recall | Precision | Verdict |
|---|---|---|---|---|---|---|---|
| 18-25 | 278 | 26 | 28.1% | 25.4% | 53.8% | 17.9% | too small for recall |
| 26-34 | 343 | 33 | 17.8% | 15.5% | 39.4% | 21.3% | ok |
| 35-44 | 340 | 28 | 25.3% | 23.1% | 50.0% | 16.3% | too small for recall |
| 45-54 | 358 | 42 | 27.9% | 23.7% | 59.5% | 25.0% | ok |
| 55-64 | 366 | 35 | 27.3% | 23.0% | 68.6% | 24.0% | ok |
| 65+ | 168 | 22 | 45.2% | 41.8% | 68.2% | 19.7% | too small for recall |

Largest gap between two judged groups: selection 27.4 pts (65+ vs 26-34); FPR 26.3 pts (65+ vs 26-34); recall 29.2 pts (26-34 vs 55-64); precision 8.7 pts (35-44 vs 45-54).

![age_band](slices_age_band.png)

### coverage_tier

| Group | Swipes | Denials | Selection | FPR | Recall | Precision | Verdict |
|---|---|---|---|---|---|---|---|
| EC | 281 | 32 | 33.8% | 28.9% | 71.9% | 24.2% | ok |
| EE | 887 | 78 | 26.3% | 24.0% | 50.0% | 16.7% | ok |
| EF | 378 | 47 | 24.3% | 20.2% | 53.2% | 27.2% | ok |
| ES | 307 | 29 | 26.4% | 22.7% | 62.1% | 22.2% | too small for recall |

Largest gap between two judged groups: selection 9.5 pts (EC vs EF); FPR 8.7 pts (EC vs EF); recall 21.9 pts (EE vs EC); precision 10.4 pts (EE vs EF).

![coverage_tier](slices_coverage_tier.png)

### is_vip

| Group | Swipes | Denials | Selection | FPR | Recall | Precision | Verdict |
|---|---|---|---|---|---|---|---|
| False | 1,850 | 186 | 27.0% | 23.7% | 56.5% | 21.0% | ok |
| True | 3 | 0 | 33.3% | 33.3% | – | 0.0% | too small for FPR, recall |

![is_vip](slices_is_vip.png)

## Method

- **Decisions:** score ≥ threshold = predicted denied. Threshold = best F1 on the validation split, the same rule as training and model validation.
- **Metrics per group** (Fairlearn `MetricFrame` on each of `state`, `group_size_bucket`, `age_band`, `coverage_tier`, `is_vip`): selection rate, false-positive rate (approved swipes flagged as denials), recall (denials caught), precision, counts.
- **Gate** (`params.yaml → model_bias`): a group is flagged when it is worse off than overall by more than its metric's limit (FPR 20 pts, recall 20 pts), the metric's denominator has at least 30 rows, and a one-sided Fisher exact test against all other rows gives p < 0.01 ÷ number of tests (Bonferroni). Selection rate and precision are reported, not gated: they also move with legitimate differences in denial risk between groups.
- **Selection after bias:** candidates are ranked by validation PR-AUC; the first that passes the gate on the validation split is selected. The test split confirms the choice and is never used to make it.
- Decisions behind these rules: [docs/decisions.md](https://github.com/jaira26/nsh-data-pipeline/blob/main/docs/decisions.md) (rows on model bias).

