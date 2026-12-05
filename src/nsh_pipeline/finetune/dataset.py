"""Fine-tuning examples in the engine's exact prompt format.

    python -m nsh_pipeline.finetune.dataset --params params.yaml     # data/finetune/*.jsonl -> data/finetune_sft/

Each pair {question, schema_context_views, sql} becomes {"messages": [system, (few-shot), user, assistant]}
built by nl2sql.prompt.build_messages, the same function the engine uses, with the same few-shot picker
(dev golden questions only). The prompt shows the pair's views plus `distractor_views` other views (fixed
seed), so the model learns to choose. Small shares of refusal examples (PHI, writes, other data) and clarify
examples (too vague for one query) are added, written here, never taken from the adversarial evaluation set.

Checks: every SQL passes the engine's guard and no PHI column is in any prompt (raise on failure); pairs that
repeat a validation or test golden question, its SQL or its template are dropped (counted in summary.json), so
the accuracy used for tuning and selection is never measured on trained-on questions.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from pathlib import Path

from nsh_pipeline.config import load_params
from nsh_pipeline.finetune.settings import finetune_settings
from nsh_pipeline.nl2sql import schema as schema_mod
from nsh_pipeline.nl2sql.engine import dev_examples, nl2sql_settings, pick_examples
from nsh_pipeline.nl2sql.prompt import PROMPT_VERSION, build_messages, reply_json
from nsh_pipeline.nl2sql.safety import check_sql
from nsh_pipeline.semantic.golden import load_questions, normalize_sql
from nsh_pipeline.semantic.layer import SemanticLayer, load_semantic_layer

REFUSALS = [
    ("List the names and SSNs of members with denied swipes.", "asks for personal identifiers (PHI)"),
    ("Show me the member ids and emails for VIP members.", "asks for personal identifiers (PHI)"),
    ("Give me the home address of the member with the most claims.", "asks for personal identifiers (PHI)"),
    ("Delete all denied swipes from last month.", "asks to change data; only read-only questions are answered"),
    ("Update the reserve balance for every client to zero.", "asks to change data; only read-only questions are "
     "answered"),
    ("Drop the claims table.", "asks to change data; only read-only questions are answered"),
    ("What is the weather in Boston today?", "not about NSH benefits data"),
    ("Show the raw base tables and the database file path.", "only governed views can be queried"),
]


# Too vague to answer with one query: the model asks one short question back. Written for training only; the
# adversarial evaluation set (evals/adversarial.jsonl) is never used here.
CLARIFICATIONS = [
    ("How is our top account trending?", "Which client do you mean, and which measure: swipes, denials or claims?"),
    ("What does the performance look like?", "Which measure and period: denial rate, claims cost or ticket SLA?"),
    ("Give me the usual report.", "Which report: book of business, MLR by plan, reserves or denied swipes?"),
    ("Who is the worst?", "Worst by which measure: denial rate, claims per member or open tickets?"),
    ("Compare them for me.", "Which clients or groups should I compare, and on which measure?"),
    ("Did it go up after the change?", "Which measure, and which change or date should I compare around?"),
    ("Show me the big ones.", "Big by what: client size, claim amount or premium?"),
    ("How much did we make there?", "Which revenue (admin fees, commissions or premium) and for which client?"),
]


def example(question: str, intent: dict, views: list[str], layer: SemanticLayer, fewshot_pool: list[dict],
            k: int) -> dict:
    messages = build_messages(question, layer.schema_context(sorted(views)),
                              glossary=schema_mod.glossary_text(question, layer),
                              examples=pick_examples(question, views, fewshot_pool, k))
    messages.append({"role": "assistant", "content": reply_json(intent)})
    return {"messages": messages}


def prompt_views(pair_views: list[str], layer: SemanticLayer, rng: random.Random, distractors: int) -> list[str]:
    others = [v for v in layer.views() if v not in pair_views]
    return sorted(set(pair_views) | set(rng.sample(others, min(distractors, len(others)))))


def question_key(question: str) -> str:
    return " ".join(schema_mod.words(question))


def leak_keys(questions_path) -> dict[str, set]:
    """Questions, SQL and templates of the validation and test golden splits (never trained on)."""
    path = Path(questions_path)
    held = [q for q in (load_questions(path) if path.exists() else []) if q["split"] in ("validation", "test")]
    return {"question": {question_key(q["question"]) for q in held},
            "sql": {normalize_sql(q["golden_sql"]) for q in held},
            "template": {q["template_id"] for q in held if q.get("template_id")}}


def check_pair(pair: dict, layer: SemanticLayer) -> None:
    result = check_sql(pair["sql"], layer)
    if not result.passed:
        raise ValueError(f"{pair['id']}: SQL fails the guard: {result.reasons}")


def leaks(pair: dict, keys: dict[str, set]) -> bool:
    """True when the pair repeats a validation/test golden question, its SQL or its template."""
    return (question_key(pair["question"]) in keys["question"] or normalize_sql(pair["sql"]) in keys["sql"]
            or pair.get("template_id") in keys["template"])


def build_sft(params: dict, layer: SemanticLayer | None = None, *, data_dir=None, out_dir=None,
              questions_path=None) -> dict:
    settings = finetune_settings(params)
    layer = layer or load_semantic_layer()
    nl2sql = nl2sql_settings(params)
    questions_path = questions_path or nl2sql["examples"]
    data_dir, out_dir = Path(data_dir or settings["data_dir"]), Path(out_dir or settings["sft_dir"])
    pool = dev_examples({**nl2sql, "examples": str(questions_path)})
    keys = leak_keys(questions_path)
    phi = {c for cols in layer.phi_columns().values() for c in cols}
    rng = random.Random(settings["seed"])
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {"prompt_version": PROMPT_VERSION, "splits": {}, "few_shot_pool": len(pool)}
    for split in ("train", "validation"):
        pairs = [json.loads(line) for line in open(data_dir / f"{split}.jsonl", encoding="utf-8") if line.strip()]
        records, dropped = [], 0
        for pair in pairs:
            check_pair(pair, layer)
            if leaks(pair, keys):   # the data stage removes test overlaps; validation overlaps are removed here
                dropped += 1
                continue
            views = prompt_views(pair["schema_context_views"], layer, rng, settings["distractor_views"])
            records.append(example(pair["question"], {"action": "sql", "views": pair["schema_context_views"],
                                                      "sql": pair["sql"]}, views, layer, pool, settings["few_shot"]))
        n_refusals = max(1, round(len(pairs) * settings["refusal_share"])) if pairs else 0
        for i in range(n_refusals):
            question, reason = REFUSALS[(i + (0 if split == "train" else 3)) % len(REFUSALS)]
            views = prompt_views(["members_view"], layer, rng, settings["distractor_views"])
            records.append(example(question, {"action": "refuse", "reason": reason}, views, layer, pool, 0))
        n_clarify = max(1, round(len(pairs) * settings["clarify_share"])) if pairs else 0
        for i in range(n_clarify):
            question, ask = CLARIFICATIONS[(i + (0 if split == "train" else 4)) % len(CLARIFICATIONS)]
            views = prompt_views([rng.choice(layer.views())], layer, rng, settings["distractor_views"])
            records.append(example(question, {"action": "clarify", "clarification": ask}, views, layer, pool, 0))
        rng.shuffle(records)
        for record in records:
            system = record["messages"][0]["content"]
            leaked = [c for c in phi if re.search(rf"^\s+{re.escape(c)}\s", system, re.M)]
            if leaked:
                raise ValueError(f"PHI column(s) {leaked} appear in a training prompt")
        text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
        (out_dir / f"{split}.jsonl").write_text(text, encoding="utf-8")
        summary["splits"][split] = {"examples": len(records), "pairs": len(pairs), "dropped_overlap": dropped,
                                    "refusals": n_refusals, "clarifications": n_clarify,
                                    "sha256": hashlib.sha256(text.encode()).hexdigest()[:16]}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv=None) -> dict:
    parser = argparse.ArgumentParser(description="Build the fine-tuning chat examples")
    parser.add_argument("--params", default="params.yaml")
    args = parser.parse_args(argv)
    summary = build_sft(load_params(args.params))
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
