"""Demo day (final phase, Hiral; decision 191): warm services, cached demo answers, a rollback one command away.

    python -m nsh_pipeline.deploy.demo on        # the day before / the morning of the demo
    python -m nsh_pipeline.deploy.demo status
    python -m nsh_pipeline.deploy.demo rollback --service arp-api     # only if the live version misbehaves
    python -m nsh_pipeline.deploy.demo off       # after the demo (min instances cost a few dollars a day)
    (deploy/demo_day.sh on|status|rollback|off is the same thing)

on
  1 min instances 1 on arp-api, arp-llm and arp-ui (service-level `--min`: no new revision, traffic unchanged)
  2 Cloud Scheduler as arp-warmup: GET the app's health every 5 minutes (arp-warmup-ui) and POST /ask with each
    demo question (arp-warmup-q1..q7) every 10 minutes, each question in its own minute (q1 at :00, :10, ...,
    q2 at :01, :11, ...). An answer the API has cached comes back in milliseconds; when the hour-long cache entry
    expires the next ping asks the model again, so a presenter never waits for the CPU model. Staggered because
    the pre-fill caches all 7 answers within minutes, so they expire together: on one shared schedule the 7
    re-asks hit arp-llm at once (4 slots: 2 instances x concurrency 2) and it answered 429 to everyone, the
    presenter included (2026-12-07, decision 193).
  3 pre-fill: ask the 7 demo questions now, with your login, and print each answer's status and time; a question
    that does not answer ok should be swapped in params.yaml -> deploy.demo.questions before the demo
  4 rollback ready: tag the previous good revision of each service `previous` (from the deployment records in
    Cloud Logging, log arp-deployments) and print the one command that moves traffic back to it
off: service-level min instances removed (back to params: 0), warm-up jobs deleted. The `previous` tags stay.

The demo questions are params.yaml -> deploy.demo.questions; question 1 is also the app's deploy smoke test.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

import requests

from nsh_pipeline.config import load_params

JOB_PREFIX = "arp-warmup"
PREVIOUS_TAG = "previous"


def settings(params: dict, project: str) -> dict:
    d = params["deploy"]
    return {"project": project, "region": os.environ.get("GCP_REGION") or d["region"],
            "services": [d["service"], d["llm"]["service"], d["ui"]["service"]],
            "api": d["service"], "ui": d["ui"]["service"], "api_audience": d["ui"]["api_audience"],
            "ui_audience": d["ui"]["audience"], "questions": list(d["demo"]["questions"]),
            "schedule": d["demo"]["warmup_schedule"], "min_instances": int(d["demo"]["min_instances"]),
            "question_every": int(d["demo"]["question_warmup_every_minutes"]),
            "warmup_sa": f"{d['demo']['warmup_service_account']}@{project}.iam.gserviceaccount.com",
            "ask_timeout": float(d["ui"]["smoke_ask_timeout_seconds"])}


def question_schedule(n: int, every: int) -> str:
    """Demo question n's cron: every `every` minutes, in minute n-1 of each window, so no two re-asks start in the
    same minute (with more questions than minutes, the extra ones share a minute with the first ones)."""
    return f"{(n - 1) % every}-59/{every} * * * *"


def warmup_jobs(s: dict, api_url: str, ui_url: str | None) -> list[dict]:
    """The Cloud Scheduler jobs: the app's health, then one /ask per demo question, each in its own minute."""
    jobs = []
    if ui_url:
        jobs.append({"name": f"{JOB_PREFIX}-ui", "uri": f"{ui_url}/_stcore/health", "method": "GET", "body": None,
                     "audience": s["ui_audience"], "schedule": s["schedule"],
                     "description": "Demo day: keep the app warm"})
    for i, question in enumerate(s["questions"], start=1):
        jobs.append({"name": f"{JOB_PREFIX}-q{i}", "uri": f"{api_url}/ask", "method": "POST",
                     "body": json.dumps({"question": question}), "audience": s["api_audience"],
                     "schedule": question_schedule(i, s["question_every"]),
                     "description": f"Demo day: keep demo question {i}'s answer cached"})
    return jobs


def job_command(s: dict, job: dict) -> list[str]:
    cmd = ["gcloud", "scheduler", "jobs", "create", "http", job["name"], "--location", s["region"],
           "--project", s["project"], "--schedule", job["schedule"], "--time-zone", "UTC", "--uri", job["uri"],
           "--http-method", job["method"], "--oidc-service-account-email", s["warmup_sa"],
           "--oidc-token-audience", job["audience"], "--attempt-deadline", "300s",
           "--description", job["description"], "--quiet"]
    if job["body"]:
        cmd += ["--headers", "Content-Type=application/json", "--message-body", job["body"]]
    return cmd


def previous_revision(service: str, serving: str, records: list[dict]) -> str | None:
    """The revision live before `serving`: its deployment record's previous_revision, else the newest other
    revision this service was deployed at (the API switched to the LLM by LLM deploy has no record of its own)."""
    mine = [r for r in records if r.get("service") == service and r.get("status") == "deployed"]
    for record in mine:
        if record.get("revision") == serving and record.get("previous_revision"):
            return record["previous_revision"]
    return next((r["revision"] for r in mine if r.get("revision") and r["revision"] != serving), None)


def prefill(api_url: str, token: str | None, questions: list[str], session=requests, timeout: float = 300,
            clock=time.monotonic) -> list[dict]:
    """Ask each demo question once (the API caches ok answers for an hour); one result per question."""
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    results = []
    for i, question in enumerate(questions, start=1):
        start = clock()
        try:
            response = session.post(f"{api_url}/ask", json={"question": question}, headers=headers, timeout=timeout)
            body = response.json() if response.status_code == 200 else {}
            status = body.get("status") if response.status_code == 200 else f"HTTP {response.status_code}"
        except requests.RequestException as error:
            body, status = {}, type(error).__name__
        results.append({"n": i, "question": question, "status": status, "rows": body.get("row_count"),
                        "cached": body.get("cached"), "seconds": round(clock() - start, 1)})
    return results


class Cloud:
    """The gcloud calls (a runner is injected in tests)."""

    def __init__(self, s: dict, runner=subprocess.run):
        self.s, self.runner = s, runner

    def _run(self, *args: str, check: bool = True) -> str:
        cmd = list(args) if args[0] == "gcloud" else ["gcloud", *args]
        if "--project" not in cmd:
            cmd += ["--project", self.s["project"]]
        out = self.runner(cmd, capture_output=True, text=True)
        if check and out.returncode != 0:
            raise RuntimeError(f"{' '.join(cmd[:6])} ... failed: {out.stderr.strip()[-300:]}")
        return out.stdout if out.returncode == 0 else ""

    def service(self, name: str) -> dict | None:
        text = self._run("run", "services", "describe", name, "--region", self.s["region"], "--format", "json",
                         check=False)
        return json.loads(text) if text.strip() else None

    def set_min(self, name: str, value: str) -> None:
        self._run("run", "services", "update", name, "--region", self.s["region"], f"--min={value}", "--quiet")

    def tag(self, name: str, revision: str) -> None:
        self._run("run", "services", "update-traffic", name, "--region", self.s["region"],
                  "--update-tags", f"{PREVIOUS_TAG}={revision}", "--quiet")

    def to_tag(self, name: str) -> None:
        self._run("run", "services", "update-traffic", name, "--region", self.s["region"],
                  "--to-tags", f"{PREVIOUS_TAG}=100", "--quiet")

    def records(self) -> list[dict]:
        text = self._run("logging", "read", f'logName="projects/{self.s["project"]}/logs/arp-deployments" AND '
                         'jsonPayload.event="deployment"', "--limit", "100", "--format", "json", check=False)
        return [e.get("jsonPayload") or {} for e in json.loads(text or "[]")]

    def jobs(self) -> list[str]:
        text = self._run("scheduler", "jobs", "list", "--location", self.s["region"], "--format", "value(name)",
                         check=False)
        return [line.rsplit("/", 1)[-1] for line in text.split() if line.rsplit("/", 1)[-1].startswith(JOB_PREFIX)]

    def replace_job(self, job: dict) -> None:
        if job["name"] in self.jobs():
            self.delete_job(job["name"])
        self._run(*job_command(self.s, job))

    def delete_job(self, name: str) -> None:
        self._run("scheduler", "jobs", "delete", name, "--location", self.s["region"], "--quiet")


def serving(service: dict | None) -> str | None:
    traffic = ((service or {}).get("status") or {}).get("traffic") or []
    return next((t["revisionName"] for t in traffic if t.get("percent")), None)


def url_of(service: dict | None) -> str | None:
    return ((service or {}).get("status") or {}).get("url")


def service_min(service: dict | None) -> str:
    annotations = ((service or {}).get("metadata") or {}).get("annotations") or {}
    return annotations.get("run.googleapis.com/minScale", "default")


def demo_on(cloud: Cloud, token: str | None, session=requests, out=print) -> dict:
    s = cloud.s
    described = {name: cloud.service(name) for name in s["services"]}
    present = [name for name, d in described.items() if d]
    out(f"1 min instances {s['min_instances']}: {', '.join(present)}")
    for name in present:
        cloud.set_min(name, str(s["min_instances"]))
    api_url, ui_url = url_of(described[s["api"]]), url_of(described.get(s["ui"]))
    jobs = warmup_jobs(s, api_url, ui_url)
    out(f"2 warm-up as {s['warmup_sa']}: the app on {s['schedule']} (UTC); each demo question every "
        f"{s['question_every']} minutes in its own minute: {', '.join(j['name'] for j in jobs)}")
    for job in jobs:
        cloud.replace_job(job)
    out("3 pre-fill: asking the demo questions now (the CPU model can take a minute each)")
    answers = prefill(api_url, token, s["questions"], session=session, timeout=s["ask_timeout"])
    for a in answers:
        out(f"  q{a['n']} {a['status']:<8} rows={a['rows']} {a['seconds']:>6}s  {a['question'][:70]}")
    out("4 rollback ready")
    records, rollback = cloud.records(), {}
    for name in present:
        live = serving(described[name])
        previous = previous_revision(name, live, records)
        if previous and previous != live:
            cloud.tag(name, previous)
            rollback[name] = previous
            out(f"  {name}: live {live}, previous {previous} -> python -m nsh_pipeline.deploy.demo rollback "
                f"--service {name}")
        else:
            out(f"  {name}: live {live}, no earlier deployed revision on record")
    failed = [a["n"] for a in answers if a["status"] != "ok"]
    if failed:
        out(f"Demo questions {failed} did not answer ok: swap them in params.yaml -> deploy.demo.questions")
    return {"min_instances": present, "jobs": [j["name"] for j in jobs], "answers": answers, "rollback": rollback}


def demo_off(cloud: Cloud, out=print) -> dict:
    present = [name for name in cloud.s["services"] if cloud.service(name)]
    for name in present:
        cloud.set_min(name, "default")
    jobs = cloud.jobs()
    for name in jobs:
        cloud.delete_job(name)
    out(f"min instances back to the revisions' own setting (params: 0): {', '.join(present)}")
    out(f"warm-up jobs deleted: {', '.join(jobs) or 'none'}")
    return {"services": present, "deleted_jobs": jobs}


def demo_status(cloud: Cloud, out=print) -> dict:
    status = {}
    for name in cloud.s["services"]:
        d = cloud.service(name)
        if not d:
            out(f"{name}: not deployed")
            continue
        tags = {t["tag"]: t["revisionName"] for t in d["status"].get("traffic", []) if t.get("tag")}
        status[name] = {"serving": serving(d), "min": service_min(d), "previous": tags.get(PREVIOUS_TAG)}
        out(f"{name}: serving {status[name]['serving']}, min instances {status[name]['min']}, "
            f"previous {status[name]['previous'] or '-'}")
    jobs = cloud.jobs()
    out(f"warm-up jobs: {', '.join(jobs) or 'none (demo mode off)'}")
    return {"services": status, "jobs": jobs}


def main(argv=None, *, runner=subprocess.run, session=requests) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["on", "off", "status", "rollback"])
    parser.add_argument("--service", help="rollback: arp-api, arp-llm or arp-ui")
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--project", default=os.environ.get("GCP_PROJECT_ID", "nsh-capstone-hiral"))
    args = parser.parse_args(argv)
    cloud = Cloud(settings(load_params(args.params), args.project), runner=runner)
    if args.command == "on":
        token = os.environ.get("ID_TOKEN") or cloud._run("auth", "print-identity-token", check=False).strip() or None
        demo_on(cloud, token, session=session)
    elif args.command == "off":
        demo_off(cloud)
    elif args.command == "status":
        demo_status(cloud)
    else:
        if args.service not in cloud.s["services"]:
            parser.error(f"--service must be one of {cloud.s['services']}")
        cloud.to_tag(args.service)
        print(f"{args.service}: 100% of traffic on its `{PREVIOUS_TAG}` revision. Undo: redeploy, or "
              f"gcloud run services update-traffic {args.service} --to-revisions <revision>=100")
    return 0


if __name__ == "__main__":
    sys.exit(main())
