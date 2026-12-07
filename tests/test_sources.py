"""The added search services. SYNTHETIC responses: DOIs, text and values are invented."""
import json

import fakes
import httpx
import pytest
from fakes import GOOD, claim, make_run

from triage.graph.store import EvidenceStore
from triage.literature.search import (arxiv_query, is_full_text, merge, search_arxiv,
                                      search_crossref, search_europepmc)
from triage.literature.text import extract
from triage.net.client import NetClient

FT_XML = ("<?xml version='1.0'?><article><front><journal-title>J</journal-title></front><body>"
          f"<sec><title>Results</title><p>{GOOD}</p><p>Leakage fell to 10<sup>−7</sup> A.</p>"
          + "<p>Synthetic body text. </p>" * 400 + "</sec></body><back><ref-list><ref>Ref 1999 12.3"
          "</ref></ref-list></back></article>")
ATOM = """<?xml version="1.0"?><feed xmlns="http://www.w3.org/2005/Atom"
 xmlns:arxiv="http://arxiv.org/schemas/atom"><entry><id>http://arxiv.org/abs/2001.00001v2</id>
 <title>Synthetic preprint</title><summary>An invented abstract.</summary>
 <published>2020-01-01T00:00:00Z</published><arxiv:doi>10.0000/SYNTHETIC.1</arxiv:doi>
 <link href="https://arxiv.org/pdf/2001.00001v2" rel="related" title="pdf"/></entry>
 <entry><id>http://arxiv.org/abs/2002.00002v1</id><title>No journal version</title>
 <summary>x</summary><published>2020-02-01T00:00:00Z</published></entry></feed>"""


def services(request):
    host, path = request.url.host, request.url.path
    if host == "api.crossref.org":
        return httpx.Response(200, json={"message": {"items": [
            {"DOI": "10.0000/Synthetic.1", "title": ["Synthetic <i>test</i> paper"],
             "abstract": "<jats:p>A longer invented abstract from Crossref.</jats:p>",
             "published": {"date-parts": [[2001]]}}]}})
    if host == "www.ebi.ac.uk" and path.endswith("/search"):
        return httpx.Response(200, json={"resultList": {"result": [
            {"doi": "10.0000/synthetic.1", "title": "Synthetic test paper", "pmcid": "PMC1",
             "isOpenAccess": "Y", "abstractText": "short", "pubYear": "2001"},
            {"title": "no doi, skipped", "pmcid": "PMC2", "isOpenAccess": "Y"}]}})
    if host == "www.ebi.ac.uk" and path.endswith("/fullTextXML"):
        return httpx.Response(200, text=FT_XML, headers={"content-type": "application/xml"})
    if host == "www.ebi.ac.uk" and path == "/robots.txt":
        return httpx.Response(200, text="User-agent: *\nDisallow: /*private*\n")
    if host == "export.arxiv.org":
        return httpx.Response(200, text=ATOM, headers={"content-type": "application/atom+xml"})
    return fakes.handler(request)


def client(tmp_path, handler=services):
    return NetClient(["api.crossref.org", "www.ebi.ac.uk", "arxiv.org", "doi.org",
                      "api.openalex.org"], tmp_path / "raw", tmp_path / "n.jsonl",
                     transport=httpx.MockTransport(handler), sleep=lambda s: None)


def test_each_service_is_parsed(tmp_path):
    net = client(tmp_path)
    cr, = search_crossref(net, "q", 5)
    assert (cr.doi, cr.title, cr.year) == ("10.0000/synthetic.1", "Synthetic test paper", 2001)
    assert "<" not in cr.abstract and cr.oa_urls == []          # no publisher text-mining links
    ep = search_europepmc(net, "q", 5)
    assert [p.doi for p in ep] == ["10.0000/synthetic.1"] and ep[0].oa_urls[0].endswith("PMC1/fullTextXML")
    ax = search_arxiv(net, "q", 5)
    assert [p.doi for p in ax] == ["10.0000/synthetic.1", "10.48550/arxiv.2002.00002"]
    assert ax[0].oa_urls == ["https://arxiv.org/pdf/2001.00001v2"]


def test_hits_for_one_doi_merge():
    from triage.literature.search import Paper
    m = merge([Paper(doi="d", title="", abstract="short", sources=["a"], oa_urls=["u1"]),
               Paper(doi="d", title="T", abstract="the longer one", sources=["b"], oa_urls=["u2", "u1"])])
    assert (m.title, m.abstract, m.oa_urls, m.sources) == ("T", "the longer one", ["u1", "u2"], ["a", "b"])


def test_jats_full_text_keeps_exponents_and_drops_references():
    text = extract(FT_XML.encode(), "application/xml")
    from triage.literature.text import normalize
    assert "10^-7" in normalize(text) and "Ref 1999" not in text and GOOD in text
    assert is_full_text(text, FT_XML.encode())


def test_arxiv_query_uses_terms():
    assert arxiv_query("HfO2 thin film dielectric") == "all:HfO2 AND all:thin AND all:film AND all:dielectric"


def test_a_run_reads_europe_pmc_full_text(tmp_path, monkeypatch):
    monkeypatch.setattr(fakes, "handler", services.__wrapped__ if hasattr(services, "__wrapped__")
                        else _with_original(services))
    run = make_run(tmp_path, claims=[claim()])
    run.prepare("synthetic")
    run.execute()
    store = EvidenceStore(run.ws.dir / "evidence.sqlite")
    paper = next(s for s in (store.source(c.source_id) for c in store.claims()) if s.kind == "paper")
    assert paper.coverage == "full_text"
    assert "ebi.ac.uk" in paper.text_url or "arxiv.org" in paper.text_url   # an open copy first
    assert set(paper.found_by) >= {"openalex", "europepmc", "crossref", "arxiv"}
    store.close()
    assert json.loads(run.ws.path("incomplete.json").read_text()) == {}


def _with_original(new):
    original = fakes.handler
    return lambda request: new(request) if request.url.host in (
        "api.crossref.org", "www.ebi.ac.uk", "export.arxiv.org") else original(request)


@pytest.mark.parametrize("down,incomplete", [({"api.crossref.org"}, False),
                                             ({"api.crossref.org", "www.ebi.ac.uk",
                                               "export.arxiv.org", "api.openalex.org"}, True)])
def test_one_source_down_is_noted_but_all_down_is_incomplete(tmp_path, monkeypatch, down, incomplete):
    base = _with_original(services)
    monkeypatch.setattr(fakes, "handler", lambda r: httpx.Response(503) if r.url.host in down
                        else base(r))
    run = make_run(tmp_path, claims=[])
    run.prepare("synthetic")
    run.execute()
    broken = json.loads(run.ws.path("incomplete.json").read_text())
    assert bool(broken.get("searches")) is incomplete
    assert "source crossref unavailable" in run.ws.path("report_audit.md").read_text()
