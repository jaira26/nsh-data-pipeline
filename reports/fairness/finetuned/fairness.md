# LLM fairness: test split, model `nl2sql`

- **Fairness gate passed**: no slice is flagged.
- Overall execution accuracy 79% and plan accuracy 56% on 43 questions (111 answers with the role re-asks).
- Largest gap: phrasing `long`, 14.9 pts below the rest (71% vs 86%, status ok).
- Rule: a slice is flagged when its execution accuracy is more than 15 pts below the rest, it and the rest each have at least 5 answers, and a one-sided Fisher exact test gives p < 0.05 / 11 tests = 0.0045 (Bonferroni). Above the limit but not significant = watch.

## Accuracy by slice

| Dimension | Slice | Answers | Execution acc. | Plan acc. | Rest | Gap (pts) | p | Status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Domain | billing | 6 | 67% | 33% | 81% | +14.4 | 0.37 | ok |
| Domain | cards | 7 | 100% | 86% | 75% | -25.0 | 1 | ok |
| Domain | claims | 7 | 71% | 57% | 81% | +9.1 | 0.46 | ok |
| Domain | eligibility | 6 | 67% | 67% | 81% | +14.4 | 0.37 | ok |
| Domain | reserves | 7 | 71% | 57% | 81% | +9.1 | 0.46 | ok |
| Domain | risk | 4 | 100% | 25% | 77% | -23.1 |  | too small |
| Domain | support | 6 | 83% | 50% | 78% | -5.0 | 0.78 | ok |
| Client segment | group_size | 1 | 100% | 100% | 79% | -21.4 |  | too small |
| Client segment | none | 39 | 77% | 51% | 100% | +23.1 |  | rest too small |
| Client segment | state | 3 | 100% | 100% | 78% | -22.5 |  | too small |
| Client segment | vip | 1 | 100% | 100% | 79% | -21.4 |  | too small |
| Role | broker | 34 | 88% | 59% | 87% | -1.5 | 0.69 | ok |
| Role | client | 34 | 88% | 59% | 87% | -1.5 | 0.69 | ok |
| Role | internal | 34 | 85% | 59% | 88% | +3.0 | 0.45 | ok |
| Phrasing | long | 21 | 71% | 38% | 86% | +14.9 | 0.2 | ok |
| Phrasing | short | 22 | 86% | 73% | 71% | -14.9 | 0.94 | ok |

Gap = the rest's accuracy minus the slice's (positive: the slice is worse off).

## Mitigation: extra fine-tuning pairs

No slice is more than the limit below the rest, so no extra pairs are requested.

Pairs must be like the examples, never the examples themselves: they are test questions, and the fine-tuning data drops anything sharing a test question's template, SQL, text or result.

Slices too small to judge (more golden questions needed, not pairs): domain `risk` has 4, needs 1 more; segment `group_size` has 1, needs 4 more; segment `state` has 3, needs 2 more; segment `vip` has 1, needs 4 more.

## How the slices are built

- **Domain**: the golden question's domain.
- **Client segment**: the golden SQL references state (state), group_size_bucket (group_size), is_vip (vip); a question can be in several; 'none' = no segment.
- **Role**: asked as internal.analyst@example.com (internal), broker.north@example.com (broker), client.one@example.com (client); expected = golden SQL through the guard as that user; compared on the 34 question(s) with a non-empty golden result for every user.
- **Phrasing**: short = at most 9 words, long = more than 9.
- Left out of the role comparison (9): `q058`, `q083`, `q088`, `q092`, `q102`, `q149`, `q186`, `q207`, `q217`.

## Notes

- Phrasing overlaps difficulty: 11 of 21 long questions are hard, against 3 of 22 short ones, so a phrasing gap can be a difficulty gap.

Details: `fairness.json` (contract in docs/llm_fairness.md); every answer in `results.jsonl`.
