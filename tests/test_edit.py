"""Plan edits in plain language: a diff, then a rescore from saved evidence when possible."""
import json

from fakes import FakeProvider, make_run, plan_draft

from triage.orchestrator.rescore import edit_run

REQUEST = "Synthetic request about oxide dielectrics for thin films."


def finished(tmp_path, edit):
    provider = FakeProvider(plan=plan_draft())
    provider.edit = edit
    run = make_run(tmp_path, provider=provider)
    run.prepare(REQUEST)
    run.execute()
    return run


def criteria(run, change):
    out = [c.model_dump() for c in run.load_plan().criteria]
    change(out)
    return out


def test_a_weight_change_is_rescored_from_saved_evidence(tmp_path):
    run = finished(tmp_path, {})
    def stop_ranking_on_gap(cs):
        for c in cs:
            if c["property"] == "band_gap" and c["kind"] == "soft":
                c["weight"] = 0
    run.llm.providers["planner"].edit = {"criteria": criteria(run, stop_ranking_on_gap),
                                         "summary": "band gap no longer ranks"}
    calls = len(run.ws.path("network.jsonl").read_text().splitlines())
    result, message = edit_run(run, "stop ranking on band gap", apply=True)
    assert result.rescorable and message.startswith("rescored")
    assert "weight: 0" in result.diff
    out = run.ws.dir / "rescores" / "01"
    report = (out / "report_pi.md").read_text()
    assert "Rescored after a plan edit" in report and "band gap no longer ranks" in report
    assert len(run.ws.path("network.jsonl").read_text().splitlines()) == calls   # no network
    ranking = json.loads((out / "ranking.json").read_text())
    assert all("band_gap" not in s["parts"] for s in ranking)


def test_an_edit_needing_new_evidence_is_shown_not_applied(tmp_path):
    run = finished(tmp_path, {})
    added = criteria(run, lambda cs: cs.append(
        {"property": "refractive_index", "kind": "soft", "direction": "max", "weight": 0.2}))
    run.llm.providers["planner"].edit = {"criteria": added, "summary": "add refractive index"}
    result, message = edit_run(run, "also rank on refractive index", apply=True)
    assert not result.rescorable and "new properties" in result.reasons[0]
    assert message.startswith("not applied") and not (run.ws.dir / "rescores").exists()


def test_an_unknown_property_or_an_unstated_condition_is_dropped(tmp_path):
    run = finished(tmp_path, {})
    cs = criteria(run, lambda cs: cs.append(
        {"property": "made_up_quantity", "kind": "soft", "direction": "max", "weight": 1}))
    for c in cs:
        if c["property"] == "band_gap" and c["kind"] == "soft":
            c["at"] = {"temperature": "500 K"}
    run.llm.providers["planner"].edit = {"criteria": cs, "summary": "s"}
    result, _ = edit_run(run, "rank on band gap", apply=False)
    assert all(c.property != "made_up_quantity" for c in result.plan.criteria)
    assert all(not c.at for c in result.plan.criteria)
    assert any("not a known property" in n for n in result.notes)


def test_web_edit_and_rescore(tmp_path, monkeypatch):
    import time

    from fastapi.testclient import TestClient
    from fakes import CONFIG_DIR

    from triage.web.app import create_app
    client = TestClient(create_app(CONFIG_DIR, tmp_path,
                                   run_factory=lambda i: make_run(tmp_path, i)))
    url = client.post("/runs", data={"text": REQUEST}, follow_redirects=False).headers["location"]
    assert "Edit the plan in plain language" in client.get(url).text
    client.post(url + "/confirm", data={}, follow_redirects=False)
    status = tmp_path / url.rsplit("/", 1)[1] / "status.json"
    for _ in range(200):
        if json.loads(status.read_text())["state"] in ("done", "failed"):
            break
        time.sleep(0.05)
    cs = [c for c in plan_draft()["criteria"]]
    for c in cs:
        if c["property"] == "literature_support":
            c["weight"] = 0
    monkeypatch.setattr(FakeProvider, "edit", {"criteria": cs, "summary": "papers no longer rank"})
    shown = client.post(url + "/edit", data={"instruction": "ignore paper counts"}).text
    assert "Proposed plan change" in shown and "Rescore from saved evidence" in shown
    r = client.post(url + "/edit", data={"instruction": "ignore paper counts", "apply": "1"},
                    follow_redirects=False)
    assert r.status_code == 303 and "/rescores/01" in r.headers["location"]
    assert "Rescored after a plan edit" in client.get(r.headers["location"]).text
    assert "rescore 01" in client.get(url).text
