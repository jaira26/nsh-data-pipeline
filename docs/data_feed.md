# Monthly data feed and the latest training window (denial-model loop)

Step 1 of the denial-model loop: *a new month of swipes arrives; labels arrive later*. This page covers the
feed (`data/stream/<YYYY-MM>/`) and `build_latest_window`, the training set the retraining step uses.
Monitoring (drift, performance, the retrain decision) and the retraining itself read these; they are
described in their own docs.

```
data/processed ──stream stage──► data/stream/2025-01/ … 2025-06/ ──build_latest_window("2025-06")──► data/training
   (all data)                     one folder per month,               only months ≤ through and           train / validation /
                                  labels held back                    labels arrived by its last day      test + dataset_card
```

## Run it

```bash
dvc repro stream                                                       # every month of data/processed
python -m nsh_pipeline.stream.feed --processed-dir data/processed --period 2025-05     # one month
python -m nsh_pipeline.stream.window --through 2025-06 --out-dir data/training        # latest window
```

```python
from nsh_pipeline.stream.feed import load_feed, load_labels
from nsh_pipeline.stream.window import build_latest_window

tables = load_feed("data/stream", "2025-04")         # processed tables as known on 2025-04-30
labels = load_labels("data/stream", "2025-05-31")    # every label that had arrived by that date
card = build_latest_window("2025-06", "data/stream", "data/training", params=params)
```

## A month folder

What arrives at the end of the month (`as_of` = its last day):

| File | Contents |
|---|---|
| `swipes.parquet` | the month's swipes; **`status`, `paid_usd`, `denied_usd` empty** (the outcome is not known yet) |
| `labels.parquet` | `swipe_id, service_date, status, paid_usd, denied_usd, denied, label_available_date` |
| `claims`, `tickets` | created in the month; a close after `as_of` is not known yet (`closed_at` empty) |
| `bill_lines`, `reserves`, `ledger`, `commissions` | billing / posting month in the month (`commissions` from generator 2.0) |
| `clients`, `members`, `member_benefits` | snapshot at `as_of`: nobody hired, enrolled or onboarded later; later terminations unknown |
| `manifest.json` | `period, as_of, label_delay_days, labels_available_at_as_of, labels_complete_on`, rows and SHA-256 per file |

**Labels.** `label_available_date = service_date + label_delay_days` (params `data_feed.label_delay_days`,
default 30: the time for a denial or approval to be confirmed and posted). `denied` is 1 for Denied, 0 for
Approved or Partial, empty for Pended (same rule as the phase-2 training set). A swipe on 15 May has its label
on 14 June, so monitoring for May can check drift at once but performance only once the labels are in.

**No randomness.** The feed only cuts the processed data by date, so the same data (same seed) gives
byte-identical months (tested through the manifest hashes).

## `build_latest_window(through_period)`

The denial training set as it could have been built on the last day of `through_period`:

1. `load_feed(stream_dir, through)`: months up to `through`, outcomes filled only for labels that had arrived.
2. Phase-2 features and label (`modeling.features.build_training_frame`), unchanged. Swipes without an arrived
   label count as undecided and drop out; history features (`prior_denials_90d`) only see known denials.
3. Window dates (params `data_feed.latest_window`):

| | Rule | `through = 2025-06`, delay 30 |
|---|---|---|
| `labelled_through` | `as_of − label_delay_days` | 2025-05-31 |
| test | last `test_days` (30) up to `labelled_through` | 2025-05-02 … 2025-05-31 |
| validation | the `validation_days` (30) before test | 2025-04-02 … 2025-05-01 |
| train | everything earlier, or the last `train_months` | from the first month |

4. Written in the phase-2 format (`modeling.split`): `train / validation / test.parquet` + `dataset_card.json`,
   with an extra `window` block (`through_period, as_of, labelled_through, label_delay_days, …`). The existing
   train → validation gate → bias gate → registry pipeline runs on it as is.

Sizes on the small releases: v1.1 through 2025-06 → 2,167 / 825 / 1,015 rows; v2.0 (36 months) through 2025-06 →
13,994 / 678 / 767 rows. With 36 months, a longer `test_days` gives a steadier gate.

## Tests (`tests/stream/`)

Every swipe delivered exactly once; rows stay in their month; outcomes only in `labels.parquet`; labels arrive
exactly `label_delay_days` later; snapshots hold nothing from after the month; later closes unknown; same input →
identical months; `load_feed` hides labels not yet arrived; the window's splits are ordered and disjoint, end at
`labelled_through`, use the phase-2 columns, and carry the same labels and history features as the phase-2
builder on the full data.
