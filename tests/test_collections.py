"""Curated collections: local, versioned, second-hand values with their original references."""
from pathlib import Path

from fakes import CONFIG_DIR

from triage.collections import Collection, CollectionSpec, add_collection_claims, screen
from triage.graph.entities import Resolver
from triage.graph.store import EvidenceStore
from triage.planner.plan import Criterion, ScreeningPlan
from triage.registry import Registry
from triage.screen.db_screen import make_candidate
from triage.units import Units

REG = Registry.load(CONFIG_DIR, ["registry/catalog.yaml"])
RES = Resolver.load(CONFIG_DIR)
UNITS = Units.load(CONFIG_DIR)
HEAD = "num\tchemical formula\tTc\tmethod\tpmax\tsg\ttitle\tjournal\tyear"
ROWS = ["codes\tformula\ttc\tm\tp\ts\tt\tj\ty",        # second header row, skipped
        "1\tMgB2\t39\tR\t\t191\tInvented paper A\tInvented J., 1(2001)1\t2001",
        "2\tMgB2\t38.5\t\t\t\tInvented paper B\tInvented J., 2(2003)2\t2003",
        "3\tNb3Sn\t18\t\t\t\tInvented paper C\tInvented J., 3(1990)3\t1990",
        "4\tYBa2Cu3O7-Y\t92\t\t\t\tInvented paper D\tInvented J., 4(1988)4\t1988",
        "5\tNb1\t9.2\t\t2.5\t\tInvented paper E\tInvented J., 5(1980)5\t1980",
        "6\tnot a formula\t30\t\t\t\tInvented paper F\tInvented J., 6(1999)6\t1999"]


def collection(tmp_path) -> Collection:
    (tmp_path / "c").mkdir()
    (tmp_path / "c" / "t.tsv").write_text("\n".join([HEAD, *ROWS]) + "\n")
    spec = CollectionSpec(
        id="supercon", title="Invented collection", version="1", doi="10.0000/x",
        licence="CC BY 4.0", citation="c", file="c/t.tsv", skip_rows=1,
        formula="chemical formula", space_group="sg",
        reference={"title": "title", "journal": "journal", "year": "year"},
        properties=[{"property": "critical_temperature", "column": "Tc", "unit": "K",
                     "method_column": "method", "conditions": {"pressure_study_max": "pmax"}}])
    return Collection.load(spec, tmp_path)


def test_rows_are_read_with_formula_references_and_conditions(tmp_path):
    c = collection(tmp_path)
    assert set(c.by_formula) == {"MgB2", "Nb3Sn", "Ba2YCu3O7", "Nb"}
    assert "1 rows" in c.note
    nb = c.by_formula["Nb"][0]
    assert nb.conditions == {"pressure_study_max": "2.5"}
    assert Collection.load(c.spec, tmp_path).by_formula.keys() == c.by_formula.keys()   # index


def test_claims_cite_the_collection_and_the_original_paper(tmp_path):
    c = collection(tmp_path)
    store = EvidenceStore(tmp_path / "e.sqlite")
    cand = make_candidate(RES.resolve("MgB2"), "MgB2", "test")
    add_collection_claims(store, cand, ["critical_temperature"], REG, {"supercon": c}, UNITS)
    claims = store.claims("MgB2")
    assert sorted(x.value for x in claims) == [38.5, 39.0]
    assert all(x.tier == "measured" and x.agent == "collection" for x in claims)
    assert all("Invented collection Ver.1" in x.conditions["secondary_source"] for x in claims)
    assert any("Invented J., 2(2003)2" in x.conditions["secondary_source"] for x in claims)


def test_a_stated_form_takes_only_rows_of_its_space_group(tmp_path):
    c = collection(tmp_path)
    store = EvidenceStore(tmp_path / "e.sqlite")
    cand = make_candidate(RES.resolve("MgB2"), "MgB2", "test").model_copy(
        update={"db_source": "mp_summary", "spacegroup_number": 191, "id": "MgB2 [191]"})
    add_collection_claims(store, cand, ["critical_temperature"], REG, {"supercon": c}, UNITS)
    assert [x.value for x in store.claims("MgB2 [191]")] == [39.0]


def test_the_screen_applies_hard_limits_and_orders_by_documentation(tmp_path):
    c = collection(tmp_path)
    plan = ScreeningPlan(
        scope={"description": "x", "material_class": "crystalline_inorganic"},
        candidate_mode="hybrid", assumptions=[], criteria=[
            Criterion(property="critical_temperature", kind="hard", op=">=", value=15)])
    found, notes = screen(plan, REG, {"supercon": c}, RES)
    names = [f for _, f, _ in found]
    assert names[0] == "MgB2" and set(names[1:]) == {"Nb3Sn", "Ba2YCu3O7"}   # two references first
    assert "3 compositions" in notes[0]


def test_a_missing_collection_is_noted_not_fatal(tmp_path):
    spec = collection(tmp_path).spec.model_copy(update={"file": "absent.tsv"})
    c = Collection.load(spec, tmp_path)
    assert not c.available and "not installed" in c.note
