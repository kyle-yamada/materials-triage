"""Second-hand values traced to the primary papers their source cites."""
from types import SimpleNamespace

from fakes import CONFIG_DIR

from triage.graph.matrix import build_cell
from triage.graph.store import Claim, EvidenceStore, Source
from triage.literature import trace
from triage.literature.search import Paper
from triage.registry import Registry

REG = Registry.load(CONFIG_DIR, ["registry/catalog.yaml"])


def _claim(i, value, secondary="", source="doi:10.1/review"):
    cond = {"material_as_written": "HfO2"}
    if secondary:
        cond["secondary_source"] = secondary
    return Claim(id=i, subject="HfO2", property="dielectric_constant", value=value,
                 tier="measured", method="literature", source_id=source, verified=True,
                 agent="reader", snippet=f"s{i}", conditions=cond)


def test_a_first_hand_value_outranks_a_second_hand_one():
    entry = REG.get("dielectric_constant")
    cell = build_cell([_claim(1, 25.0, "review"), _claim(2, 18.0)], entry, "", ["measured"])
    assert cell.claim_ids == [2]


def test_likely_sources_name_material_and_property():
    refs = [Paper(doi="a", title="Growth of ZrO2 films"),
            Paper(doi="b", title="Dielectric constant of HfO2 thin films", abstract="")]
    picked = trace.likely_sources(_claim(1, 25.0, "review"), refs, "dielectric constant")
    assert [p.doi for p in picked] == ["b"]


class _Net:
    def get(self, url, params=None, headers=None):
        if "doi:" in url:
            data = {"referenced_works": ["https://openalex.org/W1"]}
        else:
            data = {"results": [{"doi": "https://doi.org/10.1/primary",
                                 "title": "HfO2 dielectric constant measured",
                                 "best_oa_location": {"pdf_url": "https://arxiv.org/abs/x"}}]}
        return SimpleNamespace(status=200, json=lambda: data)


def test_trace_links_a_matching_first_hand_value(tmp_path):
    store = EvidenceStore(tmp_path / "e.sqlite")
    store.add_source(Source(id="doi:10.1/review", kind="paper"))
    store.add_claim(_claim(None, 25.0, "review"))

    def read_many(searching_for, papers, query, admit, *a):
        store.add_source(Source(id="doi:10.1/primary", kind="paper"))
        store.add_claim(_claim(None, 25.0, source="doi:10.1/primary"))
        return []

    lit = SimpleNamespace(store=store, net=_Net(), openalex_key=None, read_dois=set(),
                          wanted={"dielectric_constant": REG.get("dielectric_constant")},
                          _readable=lambda p: True, _read_many=read_many)
    notes = trace.trace(lit, 3)
    links = store.relations("traced_to")
    assert len(links) == 1 and links[0]["to_entity"] == "claim:2"
    assert "traced to a first-hand value: 1" in notes[-1]
