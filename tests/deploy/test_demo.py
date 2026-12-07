"""Demo day: min instances, warm-up jobs, pre-filled answers, rollback to the previous good revision."""
import json
import subprocess

from nsh_pipeline.config import load_params
from nsh_pipeline.deploy import demo

S = demo.settings(load_params("params.yaml"), "p")


def rec(service, status, revision, previous=None):
    return {"event": "deployment", "service": service, "status": status, "revision": revision,
            "previous_revision": previous}


RECORDS = [rec("arp-llm", "deployed", "llm-3", "llm-2"), rec("arp-api", "deployed", "api-golden", "api-1"),
           rec("arp-api", "failed", "api-broken"), rec("arp-api", "deployed", "api-1", "api-0")]


def service(name, revision, url, min_scale=None):
    annotations = {"run.googleapis.com/minScale": min_scale} if min_scale else {}
    return {"metadata": {"annotations": annotations},
            "status": {"url": url, "traffic": [{"percent": 100, "revisionName": revision}]}}


class FakeGcloud:
    def __init__(self, services, jobs=()):
        self.services, self.jobs, self.calls = services, list(jobs), []

    def __call__(self, cmd, capture_output=True, text=True):
        self.calls.append(cmd)
        out = ""
        if cmd[1:4] == ["run", "services", "describe"]:
            found = self.services.get(cmd[4])
            out = json.dumps(found) if found else ""
            return subprocess.CompletedProcess(cmd, 0 if found else 1, out, "")
        if cmd[1:3] == ["logging", "read"]:
            out = json.dumps([{"jsonPayload": r} for r in RECORDS])
        if cmd[1:4] == ["scheduler", "jobs", "list"]:
            out = "\n".join(f"projects/p/locations/us-east1/jobs/{j}" for j in self.jobs + ["other-job"])
        if cmd[1:3] == ["auth", "print-identity-token"]:
            out = "tok\n"
        return subprocess.CompletedProcess(cmd, 0, out, "")

    def ran(self, *words):
        return [c for c in self.calls if all(w in c for w in words)]


class AskSession:
    def __init__(self):
        self.asked = []

    def post(self, url, json=None, headers=None, timeout=None):
        self.asked.append((url, json["question"], headers))

        class Response:
            status_code = 200

            @staticmethod
            def json():
                return {"status": "failed" if "SLA" in json["question"] else "ok", "row_count": 4, "cached": False}
        return Response()


def test_warmup_jobs_ping_the_app_and_ask_each_demo_question():
    jobs = demo.warmup_jobs(S, "https://api", "https://ui")
    assert [j["name"] for j in jobs] == ["arp-warmup-ui"] + [f"arp-warmup-q{i}" for i in range(1, 8)]
    assert jobs[0]["uri"] == "https://ui/_stcore/health" and jobs[0]["audience"] == "arp-ui"
    assert json.loads(jobs[1]["body"])["question"] == S["questions"][0] and jobs[1]["audience"] == "arp-api"
    cmd = demo.job_command(S, jobs[1])
    assert cmd[cmd.index("--oidc-service-account-email") + 1] == "arp-warmup@p.iam.gserviceaccount.com"
    assert cmd[cmd.index("--schedule") + 1] == "0-59/10 * * * *" and "--message-body" in cmd
    ui = demo.job_command(S, jobs[0])
    assert ui[ui.index("--schedule") + 1] == "*/5 * * * *" and "--message-body" not in ui
    assert [j["name"] for j in demo.warmup_jobs(S, "https://api", None)][0] == "arp-warmup-q1"


def test_demo_questions_are_re_asked_one_per_minute():
    # 2026-12-07: all 7 on one schedule re-asked the model at once and arp-llm (4 slots) answered 429 to everyone
    jobs = [j for j in demo.warmup_jobs(S, "https://api", "https://ui") if j["name"] != "arp-warmup-ui"]
    minutes = [int(j["schedule"].split("-")[0]) for j in jobs]
    assert minutes == list(range(7)) and len(set(minutes)) == len(jobs)
    assert {j["schedule"].split()[0].split("/")[1] for j in jobs} == {"10"}
    assert demo.question_schedule(12, 10) == "1-59/10 * * * *"      # more questions than minutes: they share


def test_previous_revision_comes_from_the_deployment_records():
    assert demo.previous_revision("arp-llm", "llm-3", RECORDS) == "llm-2"
    assert demo.previous_revision("arp-api", "api-golden", RECORDS) == "api-1"
    # the API switched to the LLM by LLM deploy has no record of its own: the last deployed revision is the way back
    assert demo.previous_revision("arp-api", "api-llm-switch", RECORDS) == "api-golden"
    assert demo.previous_revision("arp-ui", "ui-1", RECORDS) is None


def test_demo_on_sets_min_instances_jobs_prefill_and_rollback_tags():
    gcloud = FakeGcloud({"arp-api": service("arp-api", "api-golden", "https://api"),
                         "arp-llm": service("arp-llm", "llm-3", "https://llm"),
                         "arp-ui": service("arp-ui", "ui-1", "https://ui")}, jobs=["arp-warmup-q1"])
    session, lines = AskSession(), []
    result = demo.demo_on(demo.Cloud(S, runner=gcloud), "tok", session=session, out=lines.append)
    assert len(gcloud.ran("services", "update", "--min=1")) == 3
    assert len(gcloud.ran("scheduler", "jobs", "create")) == 8
    assert gcloud.ran("scheduler", "jobs", "delete", "arp-warmup-q1")     # an old job is replaced, not duplicated
    assert len(session.asked) == 7 and session.asked[0][2] == {"Authorization": "Bearer tok"}
    assert result["rollback"] == {"arp-api": "api-1", "arp-llm": "llm-2"}
    assert gcloud.ran("update-traffic", "arp-api", "previous=api-1")
    assert any("Demo questions [7] did not answer ok" in line for line in lines)


def test_demo_off_status_and_rollback_through_the_cli(capsys):
    gcloud = FakeGcloud({"arp-api": service("arp-api", "api-golden", "https://api", min_scale="1"),
                         "arp-llm": service("arp-llm", "llm-3", "https://llm")},
                        jobs=["arp-warmup-ui", "arp-warmup-q1"])
    assert demo.main(["off"], runner=gcloud) == 0
    assert len(gcloud.ran("--min=default")) == 2 and len(gcloud.ran("scheduler", "jobs", "delete")) == 2
    assert not gcloud.ran("delete", "other-job")
    demo.main(["status"], runner=gcloud)
    assert "arp-api: serving api-golden, min instances 1" in capsys.readouterr().out
    demo.main(["rollback", "--service", "arp-llm"], runner=gcloud)
    assert gcloud.ran("update-traffic", "arp-llm", "--to-tags", "previous=100")
    session = AskSession()
    demo.main(["on"], runner=gcloud, session=session)
    assert session.asked[0][2] == {"Authorization": "Bearer tok"}
