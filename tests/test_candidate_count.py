"""The number of candidates: 8 by default, or what the request, a plan edit or the review
form asks for, within the site's limit."""
import json

from fakes import CONFIG_DIR, FakeProvider, make_run, plan_draft
from fastapi.testclient import TestClient

from triage.orchestrator.rescore import edit_run
from triage.web.app import create_app

REQUEST = "Synthetic request about oxide dielectrics for thin films."


def planned(tmp_path, **draft):
    run = make_run(tmp_path, provider=FakeProvider(plan=plan_draft(**draft)))
    return run, run.prepare(REQUEST)


def test_default_is_eight(tmp_path):
    _, plan = planned(tmp_path)
    assert plan.top_n == 8


def test_a_number_in_the_request_is_used_within_the_limit(tmp_path):
    _, plan = planned(tmp_path / "a", requested_count=5)
    assert plan.top_n == 5
    _, plan = planned(tmp_path / "b", requested_count=50)
    assert plan.top_n == 20 and any("at most 20" in n for n in plan.sorting_notes)


def test_a_plan_edit_can_change_the_count_before_the_run(tmp_path):
    run, plan = planned(tmp_path)
    run.llm.providers["planner"].edit = {
        "criteria": [c.model_dump() for c in plan.criteria], "top_n": 12,
        "summary": "research 12 candidates"}
    result, message = edit_run(run, "look at 12 candidates", apply=True)
    assert "-candidates: 8" in result.diff and "+candidates: 12" in result.diff
    assert run.load_plan().top_n == 12 and "replaced" in message


def test_changing_the_count_after_a_run_needs_a_new_run(tmp_path):
    run, plan = planned(tmp_path)
    run.execute()
    run.llm.providers["planner"].edit = {
        "criteria": [c.model_dump() for c in plan.criteria], "top_n": 15, "summary": "more"}
    result, message = edit_run(run, "show 15 candidates", apply=True)
    assert not result.rescorable and "number of candidates" in result.reasons[0]
    assert message.startswith("not applied")


def test_the_review_form_sets_the_count(tmp_path):
    client = TestClient(create_app(CONFIG_DIR, tmp_path,
                                   run_factory=lambda i: make_run(tmp_path, i)))
    url = client.post("/runs", data={"text": REQUEST}, follow_redirects=False).headers["location"]
    page = client.get(url).text
    assert 'name="top_n"' in page and 'value="8"' in page
    assert client.post(url + "/confirm", data={"top_n": "0"}).status_code == 422
    assert client.post(url + "/confirm", data={"top_n": "21"}).status_code == 422
    assert client.post(url + "/confirm", data={"top_n": "x"}).status_code == 422
    assert client.post(url + "/confirm", data={"top_n": "3"}, follow_redirects=False).status_code == 303
    plan_file = tmp_path / url.rsplit("/", 1)[1] / "plan.yaml"
    assert "top_n: 3" in plan_file.read_text()
