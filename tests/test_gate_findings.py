"""Fixes from the 2026-12-02 core gate: each case is a real spelling or value the run lost."""
from pathlib import Path

from fakes import CONFIG_DIR

from triage import config as config_mod
from triage.graph.entities import Resolver, reduced_formula, search_formula
from triage.graph.matrix import bases, condition_key, same_condition
from triage.graph.store import Claim
from triage.literature.verifier import _header_at, normalize, numbers_in
from triage.planner.plan import ScreeningPlan
from triage.registry import PropertyEntry
from triage.screen.db_screen import element_violation
from triage.units import Units
from triage.words import singular


def test_formulas_are_written_as_papers_write_them():
    assert reduced_formula("LiNi0.5Mn1.5O4") == "LiMn1.5Ni0.5O4"          # no 'Li1', 'P1'
    assert reduced_formula("LiMn0.8Fe0.2PO4") == "LiMn0.8Fe0.2PO4"
    assert reduced_formula("Li10GeP2S12") == "Li10Ge(PS6)2"
    assert search_formula("LiMn1.5Ni0.5O4", "LiNi0.5Mn1.5O4") == "LiNi0.5Mn1.5O4"
    assert search_formula("Li10Ge(PS6)2") == "Li10GeP2S12"
    assert search_formula("HfO2", "hafnia") == "HfO2"


def test_plurals_in_search_words():
    assert [singular(w) for w in ["batteries", "processes", "oxides", "glasses", "species"]] \
        == ["battery", "process", "oxide", "glass", "species"]


def test_formula_spellings_with_abbreviations_and_oxygen_deficiency():
    r = Resolver()
    assert r.resolve("La0.9Sr0.1Ga0.8Mg0.2O3 (LSGM)").formula == reduced_formula("La0.9Sr0.1Ga0.8Mg0.2O3")
    assert r.resolve("Ce 0.9 Gd 0.1 O 2− δ (GDC)").formula == reduced_formula("Ce0.9Gd0.1O2")
    assert r.resolve("Gd0.1Ce0.9O2-δ").formula == reduced_formula("Ce0.9Gd0.1O2")
    assert r.resolve("SrTiO3-x").formula == "SrTiO3"


def test_capital_abbreviations_are_not_formulas():
    assert [reduced_formula(x) for x in ["PPS", "PEEK", "CNT", "PP"]] == [None] * 4
    assert [reduced_formula(x) for x in ["BN", "CO", "KOH", "SiC"]] == ["BN", "CO", "KHO", "SiC"]
    assert "U" not in Resolver().resolve("rGO-PU/BN-PU").elements


def test_names_with_unknown_elements_are_not_cut_for_missing_ones():
    cfg = config_mod.load(CONFIG_DIR)
    plan = ScreeningPlan.model_validate({
        "scope": {"description": "polymers", "material_class": "polymer", "require_elements": ["C"]},
        "candidate_mode": "literature_seeded", "criteria": [], "assumptions": []})
    assert element_violation(["Mo", "S"], plan, cfg, complete=False) is None
    assert "lacks" in element_violation(["Mo", "S"], plan, cfg, complete=True)
    assert "blocklisted" in element_violation(["Pb"], plan, cfg, complete=False)


def test_requested_ranges_and_kelvin():
    assert same_condition("500-700 C", "773 K") and same_condition("500 to 700 °C", "600 °C")
    assert not same_condition("500–700 °C", "1000 °C")
    assert same_condition("1-10 kHz", "5 kHz") and not same_condition("1-10 kHz", "50 kHz")
    assert condition_key("773 K") == condition_key("500 °C") == "500c"


def test_a_property_drafted_for_the_run_compares_on_the_pinned_condition():
    entry = PropertyEntry(name="oxide_ion_conductivity", definition="d", unit="S/cm",
                          kind="condition_dependent", coverage="literature_only")
    a = Claim(id=1, subject="CeO2", property="oxide_ion_conductivity", value=0.1, unit="S/cm",
              tier="measured", source_id="doi:a", snippet="x", verified=True, agent="reader",
              conditions={"temperature": "773 K"})
    b = a.model_copy(update={"id": 2, "source_id": "doi:b", "conditions": {"temperature": "500 °C"}})
    assert set(bases([a], entry, ["temperature"])) & set(bases([b], entry, ["temperature"])) \
        == {"conditions:temperature=500c"}
    assert not set(bases([a], entry)) & set(bases([b], entry))      # nothing pinned: apart


def test_units_written_as_reciprocal_powers():
    u = Units.load(Path(CONFIG_DIR))
    assert u.convert(1.0, "S cm −1", "S/cm") == 1.0
    assert u.convert(1.0, "mS cm⁻¹", "S/cm") == 0.001
    assert u.convert(1.0, "W m-1 K-1", "W/mK") == 1.0
    # Breakdown fields in MV/m (found by the core gate: 6 values were dropped as unconvertible).
    assert u.convert(800.0, "MV/m", "MV/cm") == 8.0 and u.convert(500.0, "MV m−1", "MV/cm") == 5.0


def test_thousands_separators_and_split_table_headers():
    assert 46680.0 in numbers_in("increasing to 3475, 5657, and 46,680 for the")
    src = normalize("Table 1 Props.\nThickness (um)\n Mechanical Properties\n Dielectric Properties\n"
                    " Tensile (MPa)\n k @1 kHz\n 10/0\n 57\n 11.5\n 1.51\n")
    row = normalize("10/0 57 11.5 1.51")
    cols = ["Thickness (um)", "Tensile (MPa)", "k @1 kHz"]
    assert _header_at(src, [normalize(c) for c in cols], 0, src.find(row)) >= 0
    assert _header_at(src, [normalize(c) for c in ["k @1 kHz", "Thickness (um)"]], 0, src.find(row)) < 0


def test_a_formula_with_spaced_subscripts_is_named():
    """PDF text sets subscripts apart: 'in HfO 2 films doped with Ce or La' names HfO2."""
    from triage.literature.verifier import names_material
    text = "in HfO 2  films doped with Ce or La, a tetragonal phase forms; Ce 0.9 Gd 0.1 O 2 too"
    assert names_material(text, "HfO2")
    assert names_material(text, "HfO 2")
    assert names_material(text, "Ce0.9Gd0.1O2")
    assert not names_material("HfO 23 films", "HfO2")
    assert not names_material("ZrO2 films", "HfO2")


def test_the_dropped_gate_relation_now_verifies():
    from triage.graph.relations import ExtractedRelation, check_relation
    text = ("Several groups reported this. Moreover, in HfO 2  films doped with Ce or La, a "
            "tetragonal phase has been reported to form when the grain size is below ~4 nm.")
    r = ExtractedRelation(subject="Ce or La", relation="stabilizes", object="tetragonal HfO2",
                          host="HfO2", phase="tetragonal", evidence_type="experimental",
                          snippet="in HfO 2  films doped with Ce or La, a tetragonal phase has "
                                  "been reported to form")
    assert check_relation(r, text) is None


def test_growth_per_cycle_units_convert():
    from triage.units import Units
    u = Units.load(CONFIG_DIR)
    assert u.convert(1.7, "Å/cy", "Å/cycle") == 1.7
    assert abs(u.convert(0.016, "nm/cycle", "Å/cycle") - 0.16) < 1e-9


def test_a_capitals_abbreviation_matches_in_lower_case():
    from triage.literature.verifier import names_property
    from triage.registry import PropertyEntry
    e = PropertyEntry(name="ald_growth_per_cycle", unit="Å/cycle", synonyms=["GPC", "Pr"],
                      coverage="literature_only")
    assert names_property("gpc(Fe2O3) = 0.016 nm/cycle", e)
    assert not names_property("the pr value", e)
