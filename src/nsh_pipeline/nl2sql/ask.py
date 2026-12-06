"""Ask one question from the command line.

    python -m nsh_pipeline.nl2sql.ask "What is the denial rate by service category?" --role internal
    python -m nsh_pipeline.nl2sql.ask "Swipes per month" --role broker --client-ids C001 C002 --json
"""
from __future__ import annotations

import argparse
import json

from nsh_pipeline.config import load_params
from nsh_pipeline.nl2sql.contracts import Answer, UserContext
from nsh_pipeline.nl2sql.engine import load_engine


def render(answer: Answer, max_rows: int = 20) -> str:
    lines = [f"status: {answer.status}  ({answer.latency_ms:.0f} ms, {answer.attempts} attempt(s), "
             f"{answer.model}, prompt {answer.prompt_version})"]
    if answer.clarification:
        lines.append(f"clarify: {answer.clarification}")
    if answer.reasons:
        lines.append("reasons: " + "; ".join(answer.reasons))
    if answer.error:
        lines.append(f"error: {answer.error}")
    if answer.sql_executed or answer.sql_generated:
        lines.append(f"sql: {answer.sql_executed or answer.sql_generated}")
    if answer.columns:
        lines.append(" | ".join(answer.columns))
        lines.extend(" | ".join(str(v) for v in row) for row in answer.rows[:max_rows])
        more = answer.row_count - min(len(answer.rows), max_rows)
        if more > 0:
            lines.append(f"... {more} more row(s)")
    return "\n".join(lines)


def main(argv=None) -> Answer:
    parser = argparse.ArgumentParser(description="Ask the text-to-SQL engine one question")
    parser.add_argument("question")
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--role", default="internal", choices=["internal", "broker", "client"])
    parser.add_argument("--client-ids", nargs="*", default=[])
    parser.add_argument("--json", action="store_true", help="print the full Answer as JSON")
    args = parser.parse_args(argv)
    engine = load_engine(load_params(args.params))
    answer = engine.ask(args.question, UserContext(user_id="cli", role=args.role, client_ids=tuple(args.client_ids)))
    print(json.dumps(answer.model_dump(), indent=2, default=str) if args.json else render(answer))
    return answer


if __name__ == "__main__":
    main()
