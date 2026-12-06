"""The short Markdown summary written next to fairness.json (reports/fairness/fairness.md)."""
from __future__ import annotations

from nsh_pipeline.fairness.slices import DIMENSIONS

DIMENSION_LABELS = {"domain": "Domain", "segment": "Client segment", "role": "Role", "phrasing": "Phrasing"}
STATUS_LABELS = {"flagged": "**FLAGGED**", "watch": "watch", "ok": "ok", "too_small": "too small"}


def _pct(value) -> str:
    return "n/a" if value is None else f"{100 * value:.0f}%"


def _pts(value) -> str:
    return "n/a" if value is None else f"{value:+.1f}"


def _p(value) -> str:
    return "" if value is None else f"{value:.2g}"


def _headline(report: dict) -> list[str]:
    gate, overall = report["gate"], report["overall"]
    flagged = report["flagged_slices"]
    verdict = ("**Fairness gate passed**: no slice is flagged." if report["passed"] else
               f"**Fairness gate FAILED**: {len(flagged)} slice(s) flagged: "
               + ", ".join(f"{f['dimension']}={f['slice']}" for f in flagged) + ".")
    largest = report["largest_gap"]
    lines = [
        f"# LLM fairness: {', '.join(report['splits'])} split, model `{report['model']}`", "",
        f"- {verdict}",
        f"- Overall execution accuracy {_pct(overall['execution_accuracy'])} and plan accuracy "
        f"{_pct(overall['plan_accuracy'])} on {overall['n']} questions ({report['n_answers']} answers with the "
        "role re-asks).",
    ]
    if largest:
        lines.append(f"- Largest gap: {DIMENSION_LABELS[largest['dimension']].lower()} `{largest['slice']}`, "
                     f"{largest['gap_pts']:.1f} pts below the rest ({_pct(largest['execution_accuracy'])} vs "
                     f"{_pct(largest['rest_execution_accuracy'])}, status {largest['status']}).")
    else:
        lines.append("- Largest gap: none; no judged slice is below the rest.")
    lines += [
        f"- Rule: a slice is flagged when its execution accuracy is more than {gate['max_gap_pts']:g} pts below the "
        f"rest, it and the rest each have at least {gate['min_slice_size']} answers, and a one-sided Fisher exact "
        f"test gives p < {gate['alpha']:g} / {gate['n_tests']} tests = {gate['alpha_corrected']:.2g} (Bonferroni). "
        "Above the limit but not significant = watch.", "",
    ]
    return lines


def _table(report: dict) -> list[str]:
    lines = ["## Accuracy by slice", "",
             "| Dimension | Slice | Answers | Execution acc. | Plan acc. | Rest | Gap (pts) | p | Status |",
             "|---|---|---:|---:|---:|---:|---:|---:|---|"]
    minimum = report["gate"]["min_slice_size"]
    for dimension in DIMENSIONS:
        for name, row in report["accuracy"][dimension].items():
            status = STATUS_LABELS[row["status"]]
            if row["status"] == "too_small" and row["n"] >= minimum:
                status = "rest too small"
            lines.append(f"| {DIMENSION_LABELS[dimension]} | {name} | {row['n']} | {_pct(row['execution_accuracy'])} "
                         f"| {_pct(row['plan_accuracy'])} | {_pct(row['rest_execution_accuracy'])} "
                         f"| {_pts(row['gap_pts'])} | {_p(row['p_value'])} | {status} |")
    lines += ["", "Gap = the rest's accuracy minus the slice's (positive: the slice is worse off).", ""]
    return lines


def _requests(report: dict) -> list[str]:
    mitigation = report["mitigation"]
    lines = ["## Mitigation: extra fine-tuning pairs", ""]
    if not mitigation["requests"]:
        lines.append("No slice is more than the limit below the rest, so no extra pairs are requested.")
    for r in mitigation["requests"]:
        examples = ", ".join(f"`{qid}`" for qid in r["example_question_ids"]) or "none"
        if r["action"] == "extra_finetuning_pairs":
            lines.append(f"- **{r['priority']}**: {r['dimension']} `{r['slice']}` ({r['gap_pts']:.1f} pts): "
                         f"**{r['extra_pairs']} extra pairs** ({mitigation['pairs_per_wrong_answer']} per wrong "
                         f"answer x {r['wrong_answers']}) like {examples}; views {', '.join(r['views']) or 'n/a'}.")
        else:
            lines.append(f"- **{r['priority']}**: role `{r['slice']}` ({r['gap_pts']:.1f} pts): review the guard's "
                         f"tenant rewrite on {examples} ({r['reason']}).")
    lines += ["", "Pairs must be like the examples, never the examples themselves: they are test questions, and "
              "the fine-tuning data drops anything sharing a test question's template, SQL, text or result.", ""]
    if mitigation["golden_requests"]:
        lines += ["Slices too small to judge (more golden questions needed, not pairs): "
                  + "; ".join(f"{g['dimension']} `{g['slice']}` has {g['questions']}, needs {g['more_needed']} more"
                              for g in mitigation["golden_requests"]) + ".", ""]
    return lines


def _footer(report: dict) -> list[str]:
    lines = ["## How the slices are built", ""]
    lines += [f"- **{DIMENSION_LABELS[d]}**: {report['slicing'][d]}." for d in DIMENSIONS]
    excluded = report["roles"]["excluded"]
    if excluded:
        lines.append(f"- Left out of the role comparison ({len(excluded)}): " + ", ".join(f"`{qid}`" for qid in
                                                                                      sorted(excluded)) + ".")
    if report["notes"]:
        lines += ["", "## Notes", ""] + [f"- {note}" for note in report["notes"]]
    return lines + ["", "Details: `fairness.json` (contract in docs/llm_fairness.md); every answer in `results.jsonl`.",
                    ""]


def markdown(report: dict) -> str:
    return "\n".join(_headline(report) + _table(report) + _requests(report) + _footer(report))
