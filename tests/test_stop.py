"""Stopping a run: from inside (the stop file), from the web page, and on shutdown."""
import json

from fakes import CONFIG_DIR, FakeProvider, make_run
from fastapi.testclient import TestClient

from triage.web.app import create_app

REQUEST = "wide band gap stable non-toxic high-k oxides"


class StopsAtFirstRead(FakeProvider):
    """Asks the run to stop when the first paper is read, like a click on Stop mid-run."""
    run = None

    def complete(self, role, system, user, schema):
        if role == "reader" and self.run is not None:
            self.run.request_stop()
        return super().complete(role, system, user, schema)


def test_a_stop_request_ends_the_run_with_what_was_gathered(tmp_path):
    provider = StopsAtFirstRead()
    run = make_run(tmp_path, provider=provider)
    run.prepare(REQUEST)
    provider.run = run
    assert run.execute() == []
    status = run.ws.read_json("status.json")
    assert status["state"] == "stopped"
    assert not run.ws.path("ranking.json").exists()
    report = run.ws.path("report_pi.md").read_text()
    assert report.startswith("# Stopped") and "Nothing was scored or ranked" in report
    calls = [json.loads(x) for x in run.ws.path("llm.jsonl").read_text().splitlines()]
    reads = [c for c in calls if c.get("role") == "reader"]
    assert len(reads) <= 1                 # nothing new is sent once the stop is seen


def test_stop_page_and_states(tmp_path):
    client = TestClient(create_app(CONFIG_DIR, tmp_path,
                                   run_factory=lambda i: make_run(tmp_path, i)))
    url = client.post("/runs", data={"text": REQUEST}, follow_redirects=False).headers["location"]
    run_id = url.rsplit("/", 1)[1]
    assert client.post(url + "/stop").status_code == 409            # under review: nothing to stop
    # A run left 'running' by a server that was killed: stopping it records the stop at once.
    (tmp_path / run_id / "status.json").write_text(json.dumps({"state": "literature", "message": ""}))
    page = client.get(url).text
    assert "/stop" in page and "Stop" in page
    assert client.post(url + "/stop", follow_redirects=False).status_code == 303
    assert json.loads((tmp_path / run_id / "status.json").read_text())["state"] == "stopped"
    shown = client.get(url).text
    assert "Stopped." in shown and "interrupted" in shown
    assert 'class="dot stopped"' in shown
    assert client.post(url + "/stop").status_code == 409            # already stopped
    assert "event: end" in client.get(url + "/events").text


def test_shutdown_marks_runs_in_progress_as_stopped(tmp_path):
    app = create_app(CONFIG_DIR, tmp_path, run_factory=lambda i: make_run(tmp_path, i))
    with TestClient(app) as client:
        url = client.post("/runs", data={"text": REQUEST}, follow_redirects=False).headers["location"]
        run_id = url.rsplit("/", 1)[1]
        # Pretend this server started the run and it is mid-way.
        (tmp_path / run_id / "status.json").write_text(json.dumps({"state": "literature", "message": ""}))
        app.state.busy.add(run_id)
    status = json.loads((tmp_path / run_id / "status.json").read_text())
    assert status == {"state": "stopped", "message": "the server was shut down"}
    assert "shut down" in (tmp_path / run_id / "report_pi.md").read_text()
