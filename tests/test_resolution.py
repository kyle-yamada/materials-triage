"""Entity resolution layers 2-3: shortlist by spelling, model verdict, code vetoes, alias table."""
import json

import fakes
from fakes import CONFIG_DIR, FakeProvider, claim, make_run, plan_draft

from triage.graph.entities import Resolver
from triage.graph.resolution import AliasTable, apply_approved, conflict, shortlist
from triage.graph.store import EvidenceStore
from triage.screen.db_screen import Candidate

RES = Resolver.load(CONFIG_DIR)
PAR = "Invented: PAR kept a dielectric constant of 3.2 at room temperature in this test line."
YDOPED = "Invented: Y-doped HfO2 reached a dielectric constant of 30.0 in this test line."


def named(name):
    return Candidate(id=name, name=name, key=name.lower())


def test_the_shortlist_finds_spellings_and_acronyms():
    pool = [named("polyetherimide"), named("polyimide"), Candidate(id="HfO2", name="HfO2",
                                                                  key="HfO2", formula="HfO2")]
    assert [c.id for c in shortlist("PEI", pool)][:1] in (["polyetherimide"], ["polyimide"])
    assert shortlist("poly(ether imide)", pool)[0].id == "polyetherimide"
    assert shortlist("hafnium", pool) == []


def test_code_vetoes_what_cannot_be_the_same():
    hf = Candidate(id="HfO2", name="HfO2", key="HfO2", formula="HfO2")
    assert "variant" in conflict(RES, "Y-doped HfO2", hf)
    assert "compositions" in conflict(RES, "ZrO2", hf)
    assert conflict(RES, "hafnia", hf) == ""


def lookup(tmp_path, given, line, name, verdicts):
    provider = FakeProvider(claims=[claim(material_name=name, value=float(line.split("of ")[1].split()[0]),
                                          snippet=line)],
                            plan=plan_draft(
        scope={"description": "synthetic", "material_class": "crystalline_inorganic"},
        candidate_mode="given", given_materials=[{"name": given}], suggested_materials=[],
        criteria=[{"property": "dielectric_constant", "kind": "soft", "direction": "max",
                   "weight": 1}]))
    provider.name_verdicts = verdicts
    original = fakes.FULL_TEXT
    fakes.FULL_TEXT = original.replace("<body>", f"<body><p>{line}</p>")
    try:
        run = make_run(tmp_path, provider=provider)
        run.prepare("synthetic lookup")
        run.execute()
    finally:
        fakes.FULL_TEXT = original
    return run


def test_a_same_verdict_merges_and_proposes_an_alias(tmp_path, monkeypatch):
    run = lookup(tmp_path, "polyarylate", PAR, "PAR", {"PAR": "same"})
    store = EvidenceStore(run.ws.dir / "evidence.sqlite")
    merged = [c for c in store.claims("polyarylate") if c.agent == "reader"]
    store.close()
    assert merged and "same as polyarylate" in merged[0].conditions["matched_by_model"]
    import os
    from pathlib import Path
    table = json.loads((Path(os.environ["TRIAGE_SITE_DIR"]) / "aliases.json").read_text())
    assert table[0]["alias"] == "PAR" and table[0]["status"] == "pending"


def test_a_doped_variant_is_never_merged_into_its_host(tmp_path):
    run = lookup(tmp_path, "HfO2", YDOPED, "Y-doped HfO2", {"Y-doped HfO2": "same"})
    store = EvidenceStore(run.ws.dir / "evidence.sqlite")
    assert not [c for c in store.claims("HfO2") if c.agent == "reader" and c.value == 30.0]
    store.close()


def test_approved_aliases_become_deterministic(tmp_path):
    table = AliasTable(tmp_path / "aliases.json")
    table.propose("hafnium(IV) oxide", "HfO2", "same", "r", "run")
    table.rows[0]["status"] = "approved"
    r = Resolver.load(CONFIG_DIR)
    assert apply_approved(r, table) == 1
    assert r.resolve("hafnium(IV) oxide").formula == "HfO2"


def test_polymer_names_are_not_read_as_elements():
    from fakes import CONFIG_DIR
    from triage.graph.entities import Resolver
    r = Resolver.load(CONFIG_DIR)
    for name in ["ArPTU", "ArPU", "P(VDF-TrFE)", "P (VDF-HFP)", "PVDF-TrFE-CFE/ArPTU (95/5)"]:
        assert r.resolve(name).elements == [], name
    # The element rules still see real formulas, including blocklisted ones.
    for name, element in [("UO2", "U"), ("UN", "U"), ("CsPbI3", "Pb"), ("PbS/PVP film", "Pb"),
                          ("XeF2", "Xe"), ("HfO2 (HZO)", "Hf"), ("P", "P")]:
        assert element in r.resolve(name).elements, name
