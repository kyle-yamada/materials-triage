"""The gap check and the per-kind choice of what to search in papers."""
import json

from fakes import CONFIG_DIR, FakeProvider, make_run, plan_draft

from triage.graph.store import Claim, EvidenceStore, Source
from triage.literature.gaps import clean_words
from triage.orchestrator.run import Run
from triage.registry import Registry
from triage.screen.db_screen import Candidate

REG = Registry.load(CONFIG_DIR, ["registry/catalog.yaml"])


def lookup(tmp_path, gap_words):
    provider = FakeProvider(claims=[], plan=plan_draft(
        scope={"description": "synthetic", "material_class": "crystalline_inorganic"},
        candidate_mode="given", given_materials=[{"name": "HfO2"}], suggested_materials=[],
        criteria=[{"property": "dielectric_constant", "kind": "soft", "direction": "max",
                   "weight": 1}]))
    provider.gap_words = gap_words
    run = make_run(tmp_path, provider=provider)
    run.prepare("What is the dielectric constant of HfO2?")
    run.execute()
    return run, provider


def test_a_gap_check_search_uses_the_suggested_words(tmp_path):
    run, provider = lookup(tmp_path, {"dielectric_constant": ["permittivity", "CV", "42"]})
    assert any(r == "scope_checker" and "Missing properties" in u for r, u in provider.calls)
    urls = [json.loads(x)["url"] for x in run.ws.path("network.jsonl").read_text().splitlines()]
    assert any("permittivity" in u and "CV" in u for u in urls)
    store = EvidenceStore(run.ws.dir / "evidence.sqlite")
    notes = [a["note"] for a in store.attempts()]
    store.close()
    assert any("gap check: searched" in n and "no value" in n for n in notes), notes
    assert json.loads(run.ws.path("incomplete.json").read_text()) == {}


def test_a_gap_check_may_stop(tmp_path):
    run, _ = lookup(tmp_path, {})
    store = EvidenceStore(run.ws.dir / "evidence.sqlite")
    assert any("gap check: stopped" in a["note"] for a in store.attempts())
    store.close()


def test_suggested_words_are_cleaned():
    assert clean_words(["dielectric permittivity", "C-V", "12.5", "x"]) == ["dielectric",
                                                                             "permittivity", "C-V"]


def test_an_intrinsic_value_from_a_collection_is_not_searched_again(tmp_path):
    store = EvidenceStore(tmp_path / "e.sqlite")
    store.add_source(Source(id="collection:supercon:2", kind="collection"))
    store.add_claim(Claim(subject="MgB2", property="critical_temperature", value=39, unit="K",
                          tier="measured", method="c", source_id="collection:supercon:2",
                          verified=True, agent="collection"))
    c = Candidate(id="MgB2", name="MgB2", key="MgB2", formula="MgB2")
    wanted = [REG.get("critical_temperature"), REG.get("breakdown_field")]
    skip = Run._no_paper_search(c, wanted, store)
    assert "critical_temperature" in skip and "breakdown_field" not in skip
    other = Candidate(id="Nb", name="Nb", key="Nb", formula="Nb")
    assert Run._no_paper_search(other, wanted, store) == {}
