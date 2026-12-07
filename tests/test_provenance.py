"""Claim provenance in the web UI: citation superscripts with popovers, and the evidence graph
view. SYNTHETIC: every run here uses fake papers and models."""
import json
import re
import time

from fastapi.testclient import TestClient
from fakes import CONFIG_DIR, make_run

from triage.reports.render import md, rationale
from triage.web import evidence
from triage.web.app import create_app


def test_template_citations_are_marked_and_escaped_labels_are_not():
    text = ("- LaAlO3 \\[\\#74\\]: k 24 [#12]\n- also [#3, #4] and [claims 5, 6; doi 10.1/x]\n"
            "- **#25** HfO2 E_hull (computed, PBE, claim 7)\n### 2. NdGaO3\n"
            "- a paper wrote " + md("[#99] and #98 in its text") + "\n")
    marked = evidence.mark_citations(text)
    assert evidence.cited_ids(marked) == {12, 3, 4, 5, 6, 25, 7}
    assert "\\[\\#74\\]" in marked and "\\[\\#99\\]" in marked and "\\#98" in marked
    assert "(doi 10.1/x)" in marked and "### 2. NdGaO3" in marked
    html = evidence.render_citations(marked, {12, 3})
    assert html.count('class="cite"') == 2 and "#4" in html     # unknown ids stay as text


def test_a_narrator_sentence_keeps_its_citations_and_escapes_the_rest():
    assert rationale("HfO2 has k [24] in films [#3, #4]") == "HfO2 has k \\[24\\] in films [#3, #4]"
    assert rationale("No refs [here]") == "No refs \\[here\\]"


def test_script_json_cannot_close_its_script_element():
    assert "</script>" not in evidence.script_json({"q": "</script><script>alert(1)</script>"})


def finished(tmp_path):
    client = TestClient(create_app(CONFIG_DIR, tmp_path,
                                   run_factory=lambda i: make_run(tmp_path, i)))
    url = client.post("/runs", data={"text": "Synthetic request about oxide dielectrics for "
                                             "thin films."},
                      follow_redirects=False).headers["location"]
    client.post(url + "/confirm", data={}, follow_redirects=False)
    status = tmp_path / url.rsplit("/", 1)[1] / "status.json"
    for _ in range(200):
        if json.loads(status.read_text())["state"] in ("done", "failed"):
            break
        time.sleep(0.05)
    assert json.loads(status.read_text())["state"] == "done", status.read_text()
    return client, url, tmp_path / url.rsplit("/", 1)[1]


def test_reports_show_citations_with_their_claims(tmp_path):
    client, url, run_dir = finished(tmp_path)
    for tab in ("pi", "audit", "matrix"):
        page = client.get(url + f"?tab={tab}").text
        cited = {int(i) for i in re.findall(r'data-c="(\d+)"', page)}
        assert cited, tab
        data = json.loads(re.search(r'id="claims-data">(.*?)</script>', page, re.S)[1])
        assert {int(k) for k in data} >= cited
        one = data[str(min(cited))]
        assert one["source"]["id"] and "snippet" in one and one["tier"]
    assert "Evidence graph" in client.get(url).text


def test_the_graph_holds_candidates_sources_and_every_claim(tmp_path):
    client, url, run_dir = finished(tmp_path)
    g = client.get(url + "/graph.json").json()
    kinds = {n["kind"] for n in g["nodes"]}
    assert "candidate" in kinds and kinds & {"paper", "database"}
    ids = {n["id"] for n in g["nodes"]}
    assert all(e["source"] in ids and e["target"] in ids for e in g["edges"])
    in_edges = {i for e in g["edges"] for i in e["claims"]}
    assert in_edges and in_edges <= {int(k) for k in g["claims"]}
    evidence_edges = [e for e in g["edges"] if e["kind"] == "evidence"]
    assert evidence_edges and all(e["claims"] for e in evidence_edges)
    page = client.get(url + "?tab=graph").text
    assert 'id="gsvg"' in page and "graph.json" in page


def test_the_graph_waits_for_the_run_to_finish(tmp_path):
    client = TestClient(create_app(CONFIG_DIR, tmp_path,
                                   run_factory=lambda i: make_run(tmp_path, i)))
    url = client.post("/runs", data={"text": "Synthetic request about oxide dielectrics for "
                                             "thin films."},
                      follow_redirects=False).headers["location"]
    assert client.get(url + "/graph.json").status_code == 409
