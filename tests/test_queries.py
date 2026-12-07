"""The same question must search the same way, however the planner words its plan."""
import pytest
from fakes import CONFIG_DIR, plan_draft

from triage import config as config_mod
from triage.literature.queries import property_terms, search_context
from triage.planner.plan import PlanDraft
from triage.planner.planner import finalize
from triage.registry import AdHocProperty, Registry

REG = Registry.load(CONFIG_DIR, ["registry/catalog.yaml"])
REQUEST = "oxide dielectrics for the gate of a transistor, as thin films"


@pytest.mark.parametrize("anchors", [
    {"family": "oxides", "function": "gate dielectric for a transistor", "form": "thin film"},
    {"family": "metal oxide", "function": "dielectric", "form": "thin films",
     "application": "transistor gate"},
    {"family": "oxide materials", "application": "gate dielectric of a transistor",
     "form": "film, thin", "function": "dielectric"}])
def test_planner_phrasing_and_field_choice_do_not_change_the_search(anchors):
    p = finalize(PlanDraft(**plan_draft(anchors=anchors)), REG, config_mod.load(CONFIG_DIR), REQUEST)
    assert p.search_context == "oxide dielectric gate transistor thin film"


def test_only_words_the_scientist_wrote_reach_the_search():
    assert search_context(["semiconductor heterostructure"], "oxide films") == ""


def test_property_terms_ignore_drafted_synonyms_and_order():
    def entries(synonyms, order):
        reg = REG.with_adhoc([AdHocProperty(name="thermal_conductivity", definition="d",
                                            unit="W/mK", synonyms=synonyms)])
        return [reg.get(n) for n in order]
    a = property_terms(entries(["heat transport"], ["thermal_conductivity", "band_gap"]))
    b = property_terms(entries(["lattice kappa", "x"], ["band_gap", "thermal_conductivity"]))
    assert a == b == ["band gap", "thermal conductivity"]


def test_a_concept_the_planner_leaves_out_is_still_missing_from_the_search():
    """A known limit: the words come from the request, but the anchors decide which ones."""
    p = finalize(PlanDraft(**plan_draft(anchors={"family": "oxides"})), REG,
                 config_mod.load(CONFIG_DIR), REQUEST)
    assert p.search_context == "oxide"


@pytest.mark.parametrize("word,expected", [("porous", "porous"), ("films", "film"),
                                           ("glass", "glass"), ("analysis", "analysis"),
                                           ("oxides", "oxide")])
def test_singular(word, expected):
    from triage.words import singular
    assert singular(word) == expected


def test_named_material_searches_carry_no_context(tmp_path):
    import json
    from fakes import make_run
    run = make_run(tmp_path, plan=plan_draft(
        candidate_mode="given", given_materials=[{"name": "HfO2"}], suggested_materials=[],
        anchors={"family": "oxide", "function": "dielectric"}), claims=[])
    run.prepare("what is the dielectric constant of an oxide dielectric")
    run.execute()
    searches = [json.loads(x)["url"] for x in run.ws.path("network.jsonl").read_text().splitlines()
                if "api.openalex.org" in x]
    assert searches and all("oxide" not in u for u in searches)


def test_a_seed_material_the_request_names_is_searched():
    p = finalize(PlanDraft(**plan_draft(anchors={"function": "dielectric",
                                                 "seed_materials": ["HfO2"]})), REG,
                 config_mod.load(CONFIG_DIR), "something that replaced HfO2 as a dielectric")
    assert "hfo2" in p.search_context


def test_abbreviations_are_spelled_out_in_the_search_context():
    """Found by the core gate: 'alpha fe2o3 thin film ald' found papers on iron in the liver."""
    from triage.literature.queries import abbreviations
    expand = abbreviations(CONFIG_DIR)
    ctx = search_context(["alpha-Fe2O3", "thin film", "ALD"],
                         "Which precursors have been used to grow alpha-Fe2O3 thin films by ALD?",
                         expand)
    assert ctx.endswith("atomic layer deposition") and " ald" not in f" {ctx}"
    assert search_context(["ALD"], "films by ALD") == "ald"      # no table, no change


def test_an_abbreviation_matches_an_anchor_that_spells_it_out_and_high_k_stays_whole():
    """Found on the doped high-k request: the anchor said 'atomic layer deposition', the request
    'ALD', so ALD was dropped; and 'high-k' split into 'high' and 'k', both too short to keep.
    The context was 'oxide deposited below 300'."""
    from triage.literature.queries import abbreviations
    ctx = search_context(["doped high-k metal oxides (e.g. HfO2, ZrO2 polymorphs)",
                          "high-permittivity dielectric", "atomic layer deposition below 300 C"],
                         "High-k oxide phases that can be stabilized by doping and deposited by "
                         "ALD below 300 C.", abbreviations(CONFIG_DIR))
    assert ctx.startswith("high-k oxide") and "atomic layer deposition" in ctx
    # A hyphenated term whose parts survive on their own is still split, as before.
    assert search_context(["alpha-Fe2O3"], "alpha-Fe2O3 films") == "alpha fe2o3"
    # Kept whole only when an anchor states it.
    assert "high-k" not in search_context(["metal oxides"], "high-k metal oxides")


def test_every_search_spells_out_abbreviations():
    """Found by the core gate: in a named-material plan the context is empty and 'ald' came in
    through a drafted property name ('ald growth per cycle')."""
    from triage.literature.queries import abbreviations, spell_out
    table = abbreviations(CONFIG_DIR)
    assert spell_out("alpha Fe2O3 ald growth per cycle", table) == \
        "alpha Fe2O3 atomic layer deposition growth per cycle"
    assert spell_out("atomic layer deposition (ALD) of Fe2O3", table) == \
        "atomic layer deposition of Fe2O3"
    assert spell_out("Fe2O3 ald", None) == "Fe2O3 ald"


def test_the_run_gives_its_network_client_the_table(tmp_path):
    from fakes import make_run
    run = make_run(tmp_path)
    assert run.net.abbreviations.get("ald") == "atomic layer deposition"


def test_a_stated_condition_adds_a_search_and_replaces_none():
    from types import SimpleNamespace
    from triage.literature.pipeline import LiteratureStep
    from triage.literature.queries import condition_text
    from triage.registry import PropertyEntry
    assert condition_text({"temperature": "150 C", "substrate": "SrTiO3"}) == "150 °C"
    assert condition_text({"frequency": "1 kHz"}) == "1 kHz"
    step = LiteratureStep.__new__(LiteratureStep)
    step.wanted = {n: PropertyEntry(name=n, coverage="literature_only")
                   for n in ("loss_tangent", "band_gap")}
    step.stated = {"loss_tangent": {"temperature": "150 C"}}
    assert step._at_conditions("polyimide", list(step.wanted)) == ["polyimide loss tangent 150 °C"]
    asked = []
    step.context, step.read_dois, step.admit_found = "film capacitor", set(), None
    step.config = SimpleNamespace(site=SimpleNamespace(budgets=SimpleNamespace(
        max_papers_per_candidate=3)))
    step._search = lambda queries, q, limit: (asked.extend(queries), ([], 0, []))[1]
    step._read_many = lambda *a: []
    step.label = lambda c: "polyimide"
    step.run(SimpleNamespace(id="polyimide"))
    assert asked == ["polyimide band gap film capacitor", "polyimide loss tangent film capacitor",
                     "polyimide loss tangent 150 °C"]
