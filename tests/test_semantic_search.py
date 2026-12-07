"""OpenAlex semantic search beside keyword search, and the citation-balanced frontier.
SYNTHETIC: every work, DOI and number here is invented and means nothing."""
import json

import httpx
from fakes import make_run, plan_draft

from triage.literature.landscape import find_frontier, find_reviews
from triage.net.client import NetClient

CONTEXT = "oxide dielectric thin film"
TOPIC = "Invented study of an oxide dielectric thin film"


def work(n, year=2024, pct=None, title=TOPIC):
    return {"id": f"https://openalex.org/W{n}", "doi": f"https://doi.org/10.0000/w{n}",
            "title": f"{title} {n}", "publication_year": year, "cited_by_count": 0,
            "citation_normalized_percentile": None if pct is None else {"value": pct}}


def client(tmp_path, answer):
    asked = []

    def handler(request):
        q = dict(request.url.params)
        asked.append(q)
        if request.url.host == "export.arxiv.org":
            return httpx.Response(404)
        status, results = answer(q)
        return httpx.Response(status, json={"results": results})
    net = NetClient(["api.openalex.org", "export.arxiv.org"], tmp_path / "raw",
                    tmp_path / "n.jsonl", transport=httpx.MockTransport(handler),
                    sleep=lambda s: None)
    return net, asked


def test_reviews_pool_both_searches_and_rank_by_citation_percentile(tmp_path):
    def answer(q):
        if "search.semantic" in q:
            return 200, [work(3, pct=0.99), work(1, pct=0.2)]
        return 200, [work(1, pct=0.2), work(2, pct=None)]
    net, asked = client(tmp_path, answer)
    found = find_reviews(net, CONTEXT, 5, None, semantic=True)
    assert [p.doi for p in found.reviews] == ["10.0000/w1", "10.0000/w3", "10.0000/w2"]
    assert found.reviews[1].cited_percentile == 0.99
    semantic = next(q for q in asked if "search.semantic" in q)
    assert semantic["filter"] == "type:review" and semantic["search.semantic"] == CONTEXT


def test_a_failed_semantic_search_leaves_keyword_results_and_a_note(tmp_path):
    net, _ = client(tmp_path, lambda q: (400, []) if "search.semantic" in q
                    else (200, [work(1)]))
    found = find_reviews(net, CONTEXT, 5, None, semantic=True)
    assert [p.doi for p in found.reviews] == ["10.0000/w1"]
    assert "semantic unavailable" in found.notes[0] and "HTTP 400" in found.notes[0]


def test_semantic_search_off_sends_no_semantic_request(tmp_path):
    net, asked = client(tmp_path, lambda q: (200, [work(1)]))
    find_reviews(net, CONTEXT, 5, None)
    find_frontier(net, CONTEXT, ["W9"], 2026, 8, None)
    assert not any("search.semantic" in q for q in asked)


def test_the_frontier_takes_each_year_in_turn_and_citations_skip_the_current_year(tmp_path):
    def answer(q):
        f = q.get("filter", "")
        if "cites:" in f:      # keyword search for works citing the reviews: date range allowed
            assert "search.semantic" not in q
            return 200, [work(10, 2025, 0.1), work(11, 2025, 0.95), work(12, 2026, None)]
        year = int(f.removeprefix("publication_year:"))
        return 200, {2026: [work(20, 2026, 0.0), work(21, 2026, 0.9)],
                     2025: [work(11, 2025, 0.95)],
                     2024: [work(30, 2024, 0.5), work(31, 2024, 0.5, title="Unrelated catalysis")],
                     2023: []}[year]
    net, asked = client(tmp_path, answer)
    papers, notes = find_frontier(net, CONTEXT, ["W1"], 2026, 8, None, semantic=True)
    years = [q["filter"] for q in asked if "search.semantic" in q]
    assert years == [f"publication_year:{y}" for y in (2026, 2025, 2024, 2023)]
    dois = [p.doi.removeprefix("10.0000/") for p in papers]
    # 2026 by relevance only (w12 first in keyword, w20 first in semantic); 2025 with
    # citations, so w11 (found by both, 95th percentile) leads; then 2024; years interleaved.
    assert dois[:3] == ["w12", "w11", "w30"]
    assert "w31" not in dois and "1 recent papers found by semantic search" in notes[0]
    assert set(dois) == {"w10", "w11", "w12", "w20", "w21", "w30"}


def test_seeding_searches_by_meaning_and_candidate_searches_do_not(tmp_path):
    run = make_run(tmp_path, plan=plan_draft(candidate_mode="hybrid"))
    run.prepare("oxides for thin-film dielectrics with a wide band gap")
    run.execute()
    urls = [json.loads(x)["url"] for x in run.ws.path("network.jsonl").read_text().splitlines()
            if "api.openalex.org" in x]
    semantic = [u for u in urls if "search.semantic" in u]
    assert semantic
    assert not any(f in u for u in semantic for f in ("HfO2", "Al2O3", "Y2O3"))
