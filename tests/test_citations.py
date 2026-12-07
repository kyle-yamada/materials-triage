"""Following citations from papers that state a relation to papers that state more of them."""
import re
from types import SimpleNamespace

from triage.graph.store import Claim, EvidenceStore, Source
from triage.literature import citations
from triage.literature.search import Paper


def test_a_host_is_recognized_however_papers_write_it():
    host = citations.host_pattern(["HfO2", "ZrO2"])
    rel = re.compile(citations.RELATION_WORDS["stabilizes"][0])
    for title in ["Ferroelectricity in Si-doped hafnium oxide thin films",
                  "Improvement of ferroelectricity in Ce-doped Hf0.5Zr0.5O2 thin films",
                  "Flexoelectricity-stabilized ferroelectric phase in ultrathin La:HfO2 films",
                  "Phase analysis in yttria-stabilized zirconia"]:
        assert citations.on_topic(Paper(doi="x", title=title), rel, host), title
    for title in ["Al-doped ZnO by atomic layer deposition",            # another host
                  "Dielectric properties of HfO2 gate stacks"]:          # no relation words
        assert not citations.on_topic(Paper(doi="x", title=title), rel, host), title


def _w(i, title, cited=0):
    return {"id": f"https://openalex.org/W{i}", "doi": f"https://doi.org/10.1/{i}",
            "title": title, "cited_by_count": cited}


class _Net:
    """Seeds s1 and s2. Both cite W10 (on topic); s1 also cites W11 (off topic) and W12 (on
    topic). Works citing W10 include W20 (on topic) and W21 (off topic)."""
    def __init__(self):
        self.calls = []

    def get(self, url, params=None, headers=None):
        params = params or {}
        self.calls.append((url, dict(params)))
        if url.endswith("doi:10.1/s1"):
            data = {"referenced_works": ["https://openalex.org/W10", "https://openalex.org/W11",
                                         "https://openalex.org/W12"]}
        elif url.endswith("doi:10.1/s2"):
            data = {"referenced_works": ["https://openalex.org/W10"]}
        elif params.get("filter", "").startswith("openalex_id:"):
            ws = {"W10": _w(10, "Y-doped HfO2: stabilized tetragonal phase", 900),
                  "W11": _w(11, "Growth of ZnO by atomic layer deposition", 5000),
                  "W12": _w(12, "Gd-doped HfO2 ferroelectric phase", 50)}
            data = {"results": [ws[i] for i in params["filter"][12:].split("|")]}
        elif params.get("filter") == "cites:W10":
            assert params["search"] == "doped stabilized phase"
            data = {"results": [_w(20, "La-doped HfO2 stabilizes the orthorhombic phase"),
                                _w(21, "Transistors with 2D channels")]}
        else:
            data = {"results": []}
        return SimpleNamespace(status=200, json=lambda: data)


def _store(tmp_path):
    store = EvidenceStore(tmp_path / "e.sqlite")
    for s in ("s1", "s2"):
        store.add_source(Source(id=f"doi:10.1/{s}", kind="paper"))
        store.add_claim(Claim(subject="Y", property="relation:stabilizes", value=True,
                              tier="measured", method="literature", source_id=f"doi:10.1/{s}",
                              verified=True, agent="relation_reader",
                              conditions={"to": "HfO2 [tetragonal]"}))
    return store


def test_the_walk_keeps_on_topic_neighbours_and_puts_shared_ones_first(tmp_path):
    net = _Net()
    papers, notes = citations.walk(net, _store(tmp_path), ["stabilizes"], ["HfO2"],
                                   "dopants that stabilize a phase", None, limit=10,
                                   max_seeds=4, expand=1, read=set())
    dois = [p.doi for p in papers]
    assert dois[0] == "10.1/10"                  # cited by both seeds
    assert set(dois) == {"10.1/10", "10.1/12", "10.1/20"}   # ZnO and 2D-channel papers dropped
    assert papers[0].sources == ["cited by 10.1/s1", "cited by 10.1/s2"]
    assert next(p for p in papers if p.doi == "10.1/20").sources == ["cites 10.1/10"]
    # Only the most shared on-topic reference was expanded forward.
    assert [c for c in net.calls if c[1].get("filter", "").startswith("cites:")] \
        == [(citations.OPENALEX, {"filter": "cites:W10", "search": "doped stabilized phase",
                                  "per_page": citations.CITERS, "api_key": None})]
    assert "2 cited works and 1 citing works were on topic" in notes[-1]


def test_the_walk_skips_papers_already_read_and_respects_the_budget(tmp_path):
    papers, _ = citations.walk(_Net(), _store(tmp_path), ["stabilizes"], ["HfO2"], "", None,
                               limit=1, max_seeds=4, expand=1, read={"10.1/10"})
    assert len(papers) == 1 and papers[0].doi != "10.1/10"


def test_with_no_relation_paper_nothing_is_followed(tmp_path):
    papers, notes = citations.walk(_Net(), EvidenceStore(tmp_path / "e.sqlite"), ["stabilizes"],
                                   ["HfO2"], "", None, 5, 4, 1, set())
    assert papers == [] and "no citations were followed" in notes[0]


def test_a_relation_about_another_material_is_no_seed(tmp_path):
    store = _store(tmp_path)
    store.add_source(Source(id="doi:10.1/zno", kind="paper"))
    for _ in range(3):
        store.add_claim(Claim(subject="Al", property="relation:stabilizes", value=True,
                              tier="measured", method="literature", source_id="doi:10.1/zno",
                              verified=True, agent="relation_reader",
                              conditions={"to": "ZnO [wurtzite]"}))
    host = citations.host_pattern(["HfO2"])
    assert citations.seeds(store, "stabilizes", host, 4) == ["10.1/s1", "10.1/s2"]
    assert citations.seeds(store, "precursor_for", host, 4) == []
    # A relation the reader marked unclear (inferred tier) seeds nothing.
    store.add_source(Source(id="doi:10.1/unclear", kind="paper"))
    store.add_claim(Claim(subject="Al", property="relation:stabilizes", value=True,
                          tier="inferred", method="literature", source_id="doi:10.1/unclear",
                          verified=True, agent="relation_reader",
                          conditions={"to": "HfO2 [rutile]"}))
    assert "10.1/unclear" not in citations.seeds(store, "stabilizes", host, 4)


def test_citing_works_come_before_cited_ones_when_overlap_is_equal(tmp_path):
    store = EvidenceStore(tmp_path / "e.sqlite")
    store.add_source(Source(id="doi:10.1/s1", kind="paper"))
    store.add_claim(Claim(subject="Y", property="relation:stabilizes", value=True,
                          tier="measured", method="literature", source_id="doi:10.1/s1",
                          verified=True, agent="relation_reader",
                          conditions={"to": "HfO2 [tetragonal]"}))
    papers, _ = citations.walk(_Net(), store, ["stabilizes"], ["HfO2"], "", None, limit=10,
                               max_seeds=4, expand=1, read=set())
    assert papers[0].doi == "10.1/20"            # cites W10; the rest are cited by s1


class _RefNet:
    def get(self, url, params=None, headers=None):
        if "doi:" in url:
            data = {"referenced_works": ["https://openalex.org/W1", "https://openalex.org/W2",
                                         "https://openalex.org/W3"]}
        else:
            data = {"results": [
                _w(1, "Permittivity of orthorhombic Hf0.5Zr0.5O2 films"),
                _w(2, "Ferroelectric switching in Hf0.5Zr0.5O2"),           # no property
                _w(3, "Dielectric constant of SrTiO3")]}                     # another host
        return SimpleNamespace(status=200, json=lambda: data)


def test_a_missing_phase_value_is_looked_for_in_the_relation_papers_references(tmp_path):
    store = EvidenceStore(tmp_path / "e.sqlite")
    store.add_source(Source(id="doi:10.1/rel", kind="paper"))
    store.add_claim(Claim(subject="Y", property="relation:stabilizes", value=True,
                          tier="measured", method="literature", source_id="doi:10.1/rel",
                          verified=True, agent="relation_reader",
                          conditions={"to": "Hf0.5Zr0.5O2 [orthorhombic]"}))
    papers = citations.value_sources(_RefNet(), store, "Hf0.5Zr0.5O2 [orthorhombic]",
                                     ["dielectric constant", "permittivity", "k"], None, 3, set())
    assert [p.doi for p in papers] == ["10.1/1"]
    assert papers[0].sources == ["cited by 10.1/rel"]
    assert citations.value_sources(_RefNet(), store, "ZrO2 [tetragonal]",
                                   ["dielectric constant"], None, 3, set()) == []


def test_a_page_number_left_mid_sentence_does_not_break_a_quote():
    from triage.literature.text import normalize, without_page_numbers
    page = "a value which is as high as that obtained\n11\nfor the cubic phase, 44.4."
    quote = "a value which is as high as that obtained for the cubic phase, 44.4"
    assert quote not in normalize(page)
    assert quote in normalize(without_page_numbers(page))
    table = "k\n25\n26\n27\nZrO2"                     # cells on their own lines stay
    assert without_page_numbers(table) == table
