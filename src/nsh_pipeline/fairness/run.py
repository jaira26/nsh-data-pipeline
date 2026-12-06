"""LLM fairness stage: answer accuracy per slice, the gap gate and fine-tuning-pair requests.

    python -m nsh_pipeline.fairness.run --params params.yaml                     # what `dvc repro llm_fairness` runs
    python -m nsh_pipeline.fairness.run --results reports/evals/test/results.jsonl   # reuse the eval runner's answers
    python -m nsh_pipeline.fairness.run --model fake --plant phrasing=long --out-dir /tmp/f   # rehearse the gate

Steps:
  1. the golden questions of llm_fairness.splits (default test: held out from fine-tuning and few-shot examples)
  2. one answer per question as evals.golden_user (internal), scored by Raj's scorer (evals.score.score_golden) on
     the model evals.models.load_model returns; or, with --results, the eval runner's results.jsonl records for
     the same questions (same scorer, same records; its eval.json must name the same model)
  3. the same questions re-asked as each llm_fairness.role_users user (a broker and a client from api.users). Their
     expected result is the golden SQL run through the guard as that user (tenant filter, small-cell suppression).
     Roles are compared on the questions whose golden result is non-empty for every asking user, so each role
     answers the same questions
  4. slices (slices.py), gate (gate.py), requests (mitigation.py) -> reports/fairness/fairness.json, fairness.md
     (report.py) and results.jsonl (every scored answer with its slices, for debugging; not committed)

--plant DIMENSION=SLICE (offline models only) makes the fake answer every question of that slice with another
question's SQL, to show the gate flags a weak slice and what the requests look like (docs/examples/fairness.json).

Exit code: 0 gate passed, 1 gate failed (llm_fairness.fail_on_gate, unless --no-fail), 2 the run could not start
(missing questions or warehouse, unknown user or model, unreadable or mismatched --results, bad --plant).
"""
from __future__ import annotations

import argparse
import json
import logging
from collections import Counter
from pathlib import Path

from nsh_pipeline.config import load_params
from nsh_pipeline.evals.models import MODELS, FakeLLM, ModelUnavailable, load_model
from nsh_pipeline.evals.score import score_golden
from nsh_pipeline.fairness import gate as gate_mod
from nsh_pipeline.fairness import report as report_mod
from nsh_pipeline.fairness.mitigation import mitigation
from nsh_pipeline.fairness.slices import (
    DIMENSIONS,
    QUESTION_DIMENSIONS,
    check_segment_columns,
    known_users,
    label,
    question_slices,
)
from nsh_pipeline.guard.execute import execute
from nsh_pipeline.guard.settings import guard_settings
from nsh_pipeline.guard.tenants import ROLES, load_tenants
from nsh_pipeline.validation.common import write_json

logger = logging.getLogger(__name__)

OFFLINE_MODELS = ("fake", "golden")
ACCURACY_FIELDS = ("n", "correct", "execution_accuracy", "plan_accuracy", "rest_n", "rest_execution_accuracy",
                   "gap_pts", "p_value", "status")


class FairnessSetupError(RuntimeError):
    """The fairness run cannot start (exit code 2)."""


def fairness_settings(params: dict) -> dict:
    """params.yaml -> llm_fairness (raises if the section is missing)."""
    settings = params.get("llm_fairness")
    if not settings:
        raise ValueError("params.yaml has no 'llm_fairness' section")
    return settings


def parse_plant(text: str | None) -> tuple[str, str] | None:
    """'phrasing=long' -> ('phrasing', 'long'); only question-level dimensions can be planted."""
    if not text:
        return None
    dimension, sep, name = text.partition("=")
    if not sep or dimension.strip() not in QUESTION_DIMENSIONS or not name.strip():
        raise FairnessSetupError(f"--plant {text!r}: expected DIMENSION=SLICE with DIMENSION in {QUESTION_DIMENSIONS}")
    return dimension.strip(), name.strip()


def load_split_questions(path, splits: list[str]) -> list[dict]:
    from nsh_pipeline.semantic.golden import load_questions
    if not Path(path).exists():
        raise FairnessSetupError(f"{path} not found: run `dvc repro golden` (or pass --questions)")
    questions = [q for split in splits for q in load_questions(path, split)]
    if not questions:
        raise FairnessSetupError(f"{path} has no questions in split(s) {splits}")
    return questions


def read_results(paths: list, questions: list[dict], model_name: str) -> list[dict]:
    """The eval runner's records for ``questions`` (in question order) from one or more results.jsonl files."""
    records = []
    for path in map(Path, paths):
        if not path.exists():
            raise FairnessSetupError(f"{path} not found: run `python -m nsh_pipeline.evals.run --split ...` first")
        report = path.with_name("eval.json")
        if report.exists():
            scored_by = json.loads(report.read_text(encoding="utf-8")).get("model")
            if scored_by != model_name:
                raise FairnessSetupError(f"{path} was scored with model {scored_by!r}, not {model_name!r}: pass "
                                         f"--model {scored_by} or re-run the eval")
        with path.open(encoding="utf-8") as fh:
            records += [json.loads(line) for line in fh if line.strip()]
    by_id = {r["id"]: r for r in records}
    missing = [q["id"] for q in questions if q["id"] not in by_id]
    if missing:
        raise FairnessSetupError(f"--results has no answer for {len(missing)} question(s), e.g. {missing[:5]}: "
                                 "score the same split(s)")
    return [by_id[q["id"]] for q in questions]


def scoped_question(question: dict, user, layer, con, guard: dict) -> dict | None:
    """The question with ``expected`` = its golden SQL run through the guard as ``user``; None if not ok or empty."""
    result = execute(question["golden_sql"], user, layer, con, settings=guard)
    if result.status != "ok" or not result.rows:
        return None
    return {**question, "expected": {"columns": result.columns, "rows": result.rows, "row_count": result.row_count}}


def role_questions(questions: list[dict], golden_user, role_users: list, layer, con, guard: dict):
    """(ids every user can be compared on, {user_id: {id: scoped question}}, {id: why it was left out})."""
    scoped, excluded = {user.user_id: {} for user in role_users}, {}
    for q in questions:
        for user in (golden_user, *role_users):
            scoped_q = scoped_question(q, user, layer, con, guard)
            if scoped_q is None:
                excluded[q["id"]] = f"golden result empty or not answerable for {user.user_id}"
                break
            if user is not golden_user:
                scoped[user.user_id][q["id"]] = scoped_q
    eligible = [q["id"] for q in questions if q["id"] not in excluded]
    return eligible, scoped, excluded


def _connect(path):
    from nsh_pipeline.semantic.warehouse import connect
    try:
        return connect(path)
    except FileNotFoundError as err:
        raise FairnessSetupError(str(err)) from err


def _model(name: str, params: dict, layer, con, guard: dict, questions: list[dict], wrong_ids: list[str]):
    if wrong_ids:
        fake = params["evals"].get("fake") or {}
        return FakeLLM(layer, con, guard, golden=questions, tenants=load_tenants(guard), wrong_ids=wrong_ids,
                       seed=int(fake.get("seed", 42)), name=name)
    return load_model(name, layer=layer, con=con, guard_settings=guard, params=params, golden=questions,
                      adversarial=(), tenants=load_tenants(guard))


def _first(records: list[dict], key: str):
    return next((r[key] for r in records if r.get(key)), None)


def _rules(settings: dict, golden_user, role_users: list, compared: int) -> dict:
    segments = ", ".join(f"{column} ({segment})" for segment, column in settings["segment_columns"].items())
    asked = ", ".join(f"{u.user_id} ({u.role})" for u in (golden_user, *role_users))
    words = int(settings["phrasing"]["max_short_words"])
    return {
        "domain": "the golden question's domain",
        "segment": f"the golden SQL references {segments}; a question can be in several; 'none' = no segment",
        "role": f"asked as {asked}; expected = golden SQL through the guard as that user; compared on the "
                f"{compared} question(s) with a non-empty golden result for every user",
        "phrasing": f"short = at most {words} words, long = more than {words}",
    }


def _notes(model_name: str, plant, primary: list[dict], role_users: list, golden_user) -> list[str]:
    notes = []
    if model_name in OFFLINE_MODELS and not plant:
        notes.append(f"Model {model_name!r} is the offline stand-in: it answers with the golden SQL, so every slice "
                     "is at 100% by construction. This run checks the stage, not an LLM.")
    if plant:
        notes.append(f"Rehearsal: the fake answers every question of {plant[0]}={plant[1]} wrong (--plant).")
    asked_roles = {golden_user.role, *(u.role for u in role_users)}
    missing = [role for role in ROLES if role not in asked_roles]
    if missing:
        notes.append(f"Role(s) {missing} not measured: add a user with that role to llm_fairness.role_users.")
    long_hard = Counter((r["slices"]["phrasing"][0], r.get("difficulty")) for r in primary)
    long_n = sum(n for (p, _), n in long_hard.items() if p == "long")
    short_n = sum(n for (p, _), n in long_hard.items() if p == "short")
    if long_n and short_n:
        notes.append(f"Phrasing overlaps difficulty: {long_hard[('long', 'hard')]} of {long_n} long questions are "
                     f"hard, against {long_hard[('short', 'hard')]} of {short_n} short ones, so a phrasing gap can "
                     "be a difficulty gap.")
    return notes


def build_report(audit: dict, settings: dict, *, splits, model_name, primary, role_records, questions,
                 golden_user, role_users, eligible, excluded, plant, plant_ids) -> dict:
    rows = audit["rows"]
    accuracy = {d: {row["slice"]: {k: row[k] for k in ACCURACY_FIELDS} for row in rows if row["dimension"] == d}
                for d in DIMENSIONS}
    answers = primary + role_records
    return {
        "status": "ok", "splits": list(splits), "model": model_name,
        "model_digest": _first(answers, "model_digest"), "prompt_version": _first(answers, "prompt_version"),
        "metric": gate_mod.METRIC, "n_questions": len(primary), "n_answers": len(answers),
        "overall": gate_mod.overall(primary),
        "accuracy": accuracy, "gaps": audit["gaps"], "largest_gap": audit["largest_gap"],
        "flagged_slices": audit["flagged_slices"], "passed": audit["passed"], "gate": audit["gate"],
        "mitigation": mitigation(rows, {q["id"]: q for q in questions}, settings),
        "roles": {"asked_as": {u.user_id: u.role for u in (golden_user, *role_users)},
                  "questions_compared": len(eligible), "excluded": excluded},
        "slicing": _rules(settings, golden_user, role_users, len(eligible)),
        "planted": {"dimension": plant[0], "slice": plant[1], "question_ids": plant_ids} if plant else None,
        "notes": _notes(model_name, plant, primary, role_users, golden_user),
    }


def run_fairness(params: dict, splits=None, model: str | None = None, out_dir=None, results=None, plant=None, *,
                 questions_path=None, warehouse_path=None, layer=None, con=None, engine=None) -> dict:
    """Score, slice and gate; write fairness.json, fairness.md and results.jsonl; return the report.

    ``layer``/``con``/``engine`` let tests inject a semantic layer, a connection or a ready model object.
    Raises FairnessSetupError, ModelUnavailable or ValueError when the run cannot start.
    """
    settings = fairness_settings(params)
    evals = params["evals"]
    splits = list(splits or settings["splits"])
    model_name = model or settings.get("model") or evals["model"]
    plant = parse_plant(plant) if isinstance(plant, str) else plant
    if plant and (results or (model_name not in OFFLINE_MODELS and engine is None)):
        raise FairnessSetupError("--plant needs an offline model (fake or golden) asked here, not --results")
    guard = guard_settings(params)
    users = known_users(params)
    try:
        golden_user = users[str(evals["golden_user"]).lower()]
        role_users = [users[str(u).lower()] for u in settings.get("role_users") or ()]
    except KeyError as err:
        raise FairnessSetupError(f"user {err} is not in api.users or guard.tenants") from err
    if layer is None:
        from nsh_pipeline.semantic.layer import load_semantic_layer
        layer = load_semantic_layer()
    check_segment_columns(settings["segment_columns"], layer)
    questions = load_split_questions(questions_path or evals["questions"], splits)
    labels = {q["id"]: question_slices(q, settings, guard["dialect"]) for q in questions}
    plant_ids = [q["id"] for q in questions if plant and plant[1] in labels[q["id"]][plant[0]]]
    if plant and not plant_ids:
        raise FairnessSetupError(f"--plant {plant[0]}={plant[1]}: no question of {splits} is in that slice")

    own_con = con is None
    if own_con:
        con = _connect(warehouse_path or (params.get("warehouse") or {}).get("path", "data/warehouse/arp.duckdb"))
    try:
        eligible, scoped, excluded = role_questions(questions, golden_user, role_users, layer, con, guard)
        if engine is None and (role_users or not results):
            engine = _model(model_name, params, layer, con, guard, questions, plant_ids)
        tolerance = evals["default_tolerance"]
        primary = (read_results(results, questions, model_name) if results
                   else score_golden(engine, questions, golden_user, layer, guard, tolerance))
        role_records = [record for user in role_users for record in score_golden(
            engine, [scoped[user.user_id][qid] for qid in eligible], user, layer, guard, tolerance)]
    finally:
        if own_con:
            con.close()

    digests = sorted({r["model_digest"] for r in primary + role_records if r.get("model_digest")})
    if len(digests) > 1:
        raise FairnessSetupError(f"answers come from different models {digests}: re-run the eval with this model")
    split_of = {q["id"]: q["split"] for q in questions}
    primary = [{**label(r, labels[r["id"]], users), "split": split_of[r["id"]]} for r in primary]
    role_records = [{**label(r, labels[r["id"]], users), "split": split_of[r["id"]]} for r in role_records]
    in_subset = set(eligible)
    by_dimension = {d: primary for d in DIMENSIONS}
    by_dimension["role"] = [r for r in primary if r["id"] in in_subset] + role_records
    audit = gate_mod.audit(by_dimension, settings)
    report = build_report(audit, settings, splits=splits, model_name=model_name, primary=primary,
                          role_records=role_records, questions=questions, golden_user=golden_user,
                          role_users=role_users, eligible=eligible, excluded=excluded, plant=plant,
                          plant_ids=plant_ids)
    _write(report, primary + role_records, Path(out_dir or settings["out_dir"]))
    return report


def _write(report: dict, records: list[dict], out_dir: Path) -> None:
    path = write_json(report, out_dir / "fairness.json")
    (out_dir / "fairness.md").write_text(report_mod.markdown(report), encoding="utf-8")
    with open(out_dir / "results.jsonl", "w", encoding="utf-8", newline="\n") as fh:
        for record in records:
            fh.write(json.dumps(record, default=str) + "\n")
    largest = report["largest_gap"]
    logger.info("Wrote %s: %d answers, gate %s; largest gap %s", path, report["n_answers"],
                "PASSED" if report["passed"] else "FAILED",
                f"{largest['gap_pts']} pts ({largest['dimension']}={largest['slice']})" if largest else "n/a")
    for flag in report["flagged_slices"]:
        logger.info("  flagged %s=%s: %.0f%% vs %.0f%% for the rest (p=%s)", flag["dimension"], flag["slice"],
                    100 * flag["execution_accuracy"], 100 * flag["rest_execution_accuracy"], flag["p_value"])
    for request in report["mitigation"]["requests"]:
        logger.info("  %s: %s=%s -> %s", request["priority"], request["dimension"], request["slice"],
                    f"{request['extra_pairs']} extra fine-tuning pairs" if request["extra_pairs"] is not None
                    else request["action"])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="LLM fairness: accuracy per slice, gap gate, pair requests.")
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--split", action="append", default=None, help="default: llm_fairness.splits (repeatable)")
    parser.add_argument("--model", default=None, choices=MODELS, help="default: llm_fairness.model, else evals.model")
    parser.add_argument("--out-dir", default=None, help="default: llm_fairness.out_dir")
    parser.add_argument("--results", action="append", default=None, metavar="RESULTS_JSONL",
                        help="reuse the eval runner's results.jsonl for the golden user (repeatable, one per split)")
    parser.add_argument("--questions", default=None, help="default: evals.questions")
    parser.add_argument("--warehouse", default=None, help="default: warehouse.path")
    parser.add_argument("--plant", default=None, metavar="DIMENSION=SLICE",
                        help="offline rehearsal: the fake answers that slice wrong")
    parser.add_argument("--no-fail", action="store_true", help="exit 0 even when the fairness gate fails")
    return parser


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = build_parser().parse_args(argv)
    params = load_params(args.params)
    try:
        report = run_fairness(params, args.split, args.model, args.out_dir, args.results, args.plant,
                              questions_path=args.questions, warehouse_path=args.warehouse)
    except (FairnessSetupError, ModelUnavailable, ValueError) as err:
        logger.error("%s", err)
        return 2
    if not report["passed"] and fairness_settings(params).get("fail_on_gate", True) and not args.no_fail:
        logger.error("Fairness gate FAILED: %d slice(s) flagged", len(report["flagged_slices"]))
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
