"""Evidence never moves between crystal forms. SYNTHETIC data: values mean nothing."""
import json

import fakes
import httpx
import pytest
from fakes import CONFIG_DIR, claim, make_run, mp_doc, plan_draft

from triage import config as config_mod
from triage.evaluation import check_forms
from triage.graph.entities import Resolver
from triage.graph.forms import Form, matches
from triage.graph.store import Claim, EvidenceStore
from triage.registry import Registry
from triage.screen import db_screen

RES = Resolver.load(CONFIG_DIR)


@pytest.mark.parametrize("name,formula,group", [
    ("diamond", "C", 227), ("Diamond", "C", 227), ("graphite", "C", 194),
    ("\u03b2-Ga2O3", "Ga2O3", 12), ("beta-Ga2O3", "Ga2O3", 12), ("rutile TiO2", "TiO2", 136),
    ("TiO2 (anatase)", "TiO2", 141), ("m-HfO2", "HfO2", 14), ("corundum", "Al2O3", 167),
    ("C", "C", None), ("Ga2O3", "Ga2O3", None),
    ("\u03b3-Ga2O3", "Ga2O3", None),              # unlisted label: never guessed
    ("cubic HfO2", "HfO2", None)])
def test_names_keep_the_form_they_imply(name, formula, group):
    r = RES.resolve(name)
    assert (r.formula, r.spacegroup) == (formula, group)


def test_a_database_form_accepts_only_its_own_space_group():
    own = Form()
    assert matches(Form(spacegroup=227, label="diamond"), 227, own, True)
    for other in (Form(), Form(spacegroup=194), Form(label="cubic"), Form(label="diamond-like")):
        assert not matches(other, 227, own, True)


def test_screen_keeps_every_form_and_drops_only_same_form_duplicates():
    docs = [mp_doc("mp-1", "C", ["C"], 0.0, 0.0, spg=194, crystal="Hexagonal"),
            mp_doc("mp-2", "C", ["C"], 0.1, 4.1, spg=227, crystal="Cubic"),
            mp_doc("mp-3", "C", ["C"], 0.2, 4.0, spg=227, crystal="Cubic"),
            mp_doc("mp-4", "C", ["C"], 0.3, 1.6, spg=0, crystal=""),
            mp_doc("mp-5", "C", ["C"], 0.4, 1.7, spg=0, crystal="")]
    from triage.planner.plan import ScreeningPlan
    plan = ScreeningPlan(scope={"description": "x", "material_class": "crystalline_inorganic"},
                         candidate_mode="db_seeded", assumptions=[], criteria=[])
    reg = Registry.load(CONFIG_DIR, ["registry/catalog.yaml"])
    kept, cuts = db_screen.to_candidates(docs, "mp_summary", plan, reg, config_mod.load(CONFIG_DIR))
    assert sorted(c.id for c in kept) == ["C [#194]", "C [#227]", "C [mp-4]", "C [mp-5]"]
    assert [c["mp_id"] for c in cuts] == ["mp-3"]


DIAMOND = "Invented: diamond showed a band gap of 5.5 eV in this made-up test sentence."
BARE = "Invented: C showed a band gap of 2.0 eV in this other made-up test sentence."


def carbon_run(tmp_path, monkeypatch, claims, criteria=None, **plan_kw):
    """The best-ranked carbon form here is NOT diamond."""
    monkeypatch.setattr(fakes, "DOCS", [
        mp_doc("mp-g", "C", ["C"], 0.0, 1.6, spg=194, crystal="Hexagonal"),
        mp_doc("mp-d", "C", ["C"], 0.1, 4.1, spg=227, crystal="Cubic")])
    monkeypatch.setattr(fakes, "FULL_TEXT", fakes.FULL_TEXT.replace(
        "<body>", f"<body><p>{DIAMOND}</p><p>{BARE}</p>"))
    real = fakes.handler

    def handler(request):
        if request.url.host == "jarvis.nist.gov":       # a low gap, for the non-diamond form only
            return httpx.Response(200, json={"data": [{"id": "j", "attributes": {
                "_jarvis_spg_number": "194", "_jarvis_mbj_bandgap": 0.25, "_jarvis_ehull": 0}}]})
        return real(request)

    monkeypatch.setattr(fakes, "handler", handler)
    plan = plan_draft(
        scope={"description": "synthetic", "material_class": "crystalline_inorganic"},
        criteria=criteria or [
            {"property": "band_gap", "kind": "hard", "op": ">=", "value": 3.0},
            {"property": "band_gap", "kind": "soft", "direction": "max", "weight": 1}],
        **{"suggested_materials": [{"name": "diamond"}], **plan_kw})
    run = make_run(tmp_path, plan=plan, claims=claims, out_of_scope=())
    run.prepare("synthetic")
    run.execute()
    return run


def gap(name, value, line, **kw):
    return claim(material_name=name, property="band_gap", value=value, unit="eV", snippet=line, **kw)


def test_diamond_is_not_removed_by_another_carbon_forms_values(tmp_path, monkeypatch):
    run = carbon_run(tmp_path, monkeypatch, [gap("diamond", 5.5, DIAMOND), gap("C", 2.0, BARE)])
    shown = json.loads(run.ws.path("candidates.json").read_text())
    assert [(c["spacegroup"], c["database_form"]) for c in shown.values()] == [(227, True)]
    cid = next(iter(shown))
    matrix = json.loads(run.ws.path("matrix.json").read_text())
    assert matrix[cid]["band_gap"]["value"] == 5.5          # its own paper value
    store = EvidenceStore(run.ws.dir / "evidence.sqlite")
    assert [c.value for c in store.claims("C [form not stated]")] == [2.0]
    assert 0.25 not in [c.value for c in store.claims(cid)]  # the other form's JARVIS value
    parents = store.db.execute(
        "select to_entity from relation where type='part_of'").fetchall()
    assert ("C",) in [tuple(p) for p in parents]
    store.close()
    pi = run.ws.path("report_pi.md").read_text()
    audit = run.ws.path("report_audit.md").read_text()
    assert "space group 227" in pi
    related = audit.split("## Related evidence, not applied")[1].split("\n## ")[0]
    assert "= 2 eV" in related and "- none" not in related   # the bare-C value, shown not applied
    assert "another form of this composition" in audit
    assert check_forms(run, run.ws.dir) == []


def test_a_recalled_formula_with_no_database_match_gets_no_database_values(tmp_path, monkeypatch):
    run = carbon_run(tmp_path, monkeypatch, [], candidate_mode="literature_seeded",
                     suggested_materials=[{"name": "C"}])
    assert not any("materialsproject" in json.loads(x)["url"]
                   for x in run.ws.path("network.jsonl").read_text().splitlines())
    store = EvidenceStore(run.ws.dir / "evidence.sqlite")
    assert not [c for c in store.claims() if c.source_id.startswith(("mp:", "jarvis:"))]


def test_a_value_for_one_form_cannot_remove_a_candidate_with_no_stated_form(tmp_path, monkeypatch):
    line = "Invented: graphite showed a band gap of 2.0 eV in this made-up test sentence."
    monkeypatch.setattr(fakes, "FULL_TEXT",
                        fakes.FULL_TEXT.replace("<body>", f"<body><p>{line}</p>"))
    run = make_run(tmp_path, plan=plan_draft(
        scope={"description": "synthetic", "material_class": "mixed"},
        candidate_mode="literature_seeded", suggested_materials=[{"name": "C"}],
        criteria=[{"property": "band_gap", "kind": "hard", "op": ">=", "value": 30.0},
                  {"property": "literature_support", "kind": "soft", "direction": "max",
                   "weight": 1}]),
        claims=[gap("C", 2.0, line, phase="graphite")], out_of_scope=())
    run.prepare("synthetic")
    assert [s.id for s in run.execute()] == ["C"]


@pytest.mark.parametrize("basis,text,merged", [
    ("molar", "the molar ratio was varied", True),
    ("molar", "no statement about the ratio", False),     # the reader's claim needs support
    ("cycle", "the cycle ratio was varied", False),
    (None, "the molar ratio was varied", False)])
def test_ratio_names_merge_only_when_the_basis_is_stated(basis, text, merged):
    from triage.literature.pipeline import LiteratureStep
    from triage.literature.reader import ExtractedClaim
    entity = RES.resolve("5:5 HfO2-ZrO2")
    assert entity.kind == "variant" and entity.possible == RES.resolve("Hf0.5Zr0.5O2").key
    step = LiteratureStep.__new__(LiteratureStep)
    step.resolver = RES
    extracted = ExtractedClaim(**claim(material_name="5:5 HfO2-ZrO2", ratio_basis=basis))
    result, doubt = step._ratio(entity, extracted, text)
    assert (result.key == entity.possible) is merged
    assert bool(doubt) is not merged


def test_atomic_ratios_need_equal_cation_counts():
    from triage.literature.pipeline import LiteratureStep
    from triage.literature.reader import ExtractedClaim
    step = LiteratureStep.__new__(LiteratureStep)
    step.resolver = RES
    extracted = ExtractedClaim(**claim(material_name="1:1 Al2O3-HfO2", ratio_basis="atomic"))
    entity = RES.resolve("1:1 Al2O3-HfO2")
    assert step._ratio(entity, extracted, "atomic ratio")[0].key == entity.key


def test_the_gate_catches_a_value_on_the_wrong_form(tmp_path, monkeypatch):
    run = carbon_run(tmp_path, monkeypatch, [gap("diamond", 5.5, DIAMOND)])
    cid = next(iter(json.loads(run.ws.path("candidates.json").read_text())))
    store = EvidenceStore(run.ws.dir / "evidence.sqlite")
    source = next(c.source_id for c in store.claims(cid) if c.agent == "reader")
    store.add_claim(Claim(subject=cid, property="band_gap", value=2.0, tier="measured",
                          source_id=source, snippet=BARE, verified=True, agent="reader",
                          conditions={"material_as_written": "C"}))
    store.close()
    assert any("does not identify this form" in p for p in check_forms(run, run.ws.dir))


def test_a_recalled_formula_gets_its_established_form_not_its_best_scoring_one(tmp_path, monkeypatch):
    exotic = mp_doc("mp-x", "Al2O3", ["Al", "O"], 0.02, 9.9, spg=33)
    exotic["database_IDs"] = {}                                      # no synthesis record
    usual = mp_doc("mp-u", "Al2O3", ["Al", "O"], 0.0, 5.0, spg=167)
    monkeypatch.setattr(fakes, "DOCS", [exotic, usual])
    run = make_run(tmp_path, plan=plan_draft(
        suggested_materials=[{"name": "Al2O3"}],
        criteria=[{"property": "band_gap", "kind": "soft", "direction": "max", "weight": 1}]),
        claims=[], out_of_scope=())
    run.prepare("synthetic")
    run.execute()
    shown = json.loads(run.ws.path("candidates.json").read_text())
    assert [(c["spacegroup"], "suggested" in c["origins"]) for c in shown.values()] == [(167, True)]


def test_a_recorded_synthesis_comes_before_lower_energy():
    def form(i, icsd, hull):
        return db_screen.Candidate(id=i, name="X", key="X", db_source="mp_summary",
                                   in_icsd=icsd, hull=hull)
    forms = [form("never_made", False, 0.0), form("made", True, 0.03), form("made2", True, 0.05)]
    assert db_screen.established_form(forms).id == "made"


def test_no_other_form_stands_in_when_the_established_one_fails_a_limit(tmp_path, monkeypatch):
    exotic = mp_doc("mp-x", "Al2O3", ["Al", "O"], 0.02, 5.0, spg=33, e_total=80.0)
    exotic["database_IDs"] = {}
    usual = mp_doc("mp-u", "Al2O3", ["Al", "O"], 0.0, 5.0, spg=167, e_total=10.0)
    monkeypatch.setattr(fakes, "DOCS", [exotic, usual])
    run = make_run(tmp_path, plan=plan_draft(
        suggested_materials=[{"name": "Al2O3"}], criteria=[
            {"property": "dielectric_constant", "kind": "hard", "op": ">=", "value": 50},
            {"property": "band_gap", "kind": "soft", "direction": "max", "weight": 1}]),
        claims=[], out_of_scope=())
    run.prepare("synthetic")
    run.execute()
    shown = json.loads(run.ws.path("candidates.json").read_text())
    assert [(c["spacegroup"], "suggested" in c["origins"]) for c in shown.values()] == [(33, False)]
    assert "form it most likely means" in run.ws.path("report_audit.md").read_text()


def test_variant_names_carry_the_elements_they_mention():
    from triage.graph.entities import Resolver
    r = Resolver.load(CONFIG_DIR)
    assert r.resolve("Y-doped HfO2").elements == ["Hf", "O", "Y"]
    assert r.resolve("yttrium-doped hafnia").elements == ["Hf", "O", "Y"]
    assert "Pb" in r.resolve("Pb-doped ZnO").elements          # so the blocked list sees it
    assert r.resolve("PVDF/PMMA blend").elements == []         # acronyms are not formulas


def test_wurtzite_and_bracketed_form_labels_resolve():
    from triage.graph.entities import Resolver
    r = Resolver.load(CONFIG_DIR)
    assert (r.resolve("wurtzite GaN").key, r.resolve("wurtzite GaN").spacegroup) == ("GaN", 186)
    assert r.resolve("GaN (wurtzite)").spacegroup == 186
    assert r.resolve("SiC (wurtzite)").spacegroup is None        # not listed, never guessed
