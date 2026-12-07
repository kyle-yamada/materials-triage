"""Powers of ten, lookups, replacements, sample labels and flagged gaps. SYNTHETIC data."""
import json

import fakes
import pytest
from fakes import CONFIG_DIR, claim, make_run, mp_doc, plan_draft

from triage.literature.text import extract, normalize
from triage.literature.verifier import ambiguous_power, numbers_in, read_as_flattened
from triage.orchestrator.run import replay
from triage.units import Units

UNITS = Units.load(CONFIG_DIR)


@pytest.mark.parametrize("text", ["lasted 10\u00b9\u2070 cycles", "lasted 10<sup>10</sup> cycles",
                                  "lasted 10 <sup> 10 </sup> cycles", "lasted 10^10 cycles"])
def test_a_power_is_one_number_and_never_flattens(text):
    assert "1010" not in normalize(text)
    assert numbers_in(text) == [1e10]


def test_powers_with_a_multiplier_and_negative_exponents():
    assert 5e12 in numbers_in("a density of 5 \u00d7 10\u00b9\u00b2 per area")
    assert numbers_in("leakage of 10\u207b\u2077 A") == [pytest.approx(1e-7)]


def test_unit_superscripts_are_left_alone():
    assert normalize("2.5 W m\u207b\u00b9 K\u207b\u00b9") == "2.5 W m-1 K-1"


def test_html_extraction_keeps_exponents():
    assert "10^10" in extract(b"<p>endured 10<sup>10</sup> cycles</p>", "text/html")


@pytest.mark.parametrize("snippet,value,unit,doubt", [
    ("fatigue during the 1010 write/read cycles", 1010, "cycles", True),
    ("a trap density of 5 x 1012 was found", 1012, "cm-2", True),
    ("a transition at 1012 K was seen", 1012, "K", False),
    ("a strength of 1012 MPa", 1012, "MPa", False),
    ("it survived 2500 cycles", 2500, "cycles", False),
    ("it survived 10^10 cycles", 1e10, "cycles", False)])
def test_flattened_powers_are_flagged(snippet, value, unit, doubt):
    assert ambiguous_power(snippet, value, unit, UNITS.magnitudes) is doubt


@pytest.mark.parametrize("snippet,value,found", [
    ("a peak trap density of 6.2x10 12 eV -1cm -2 at 0.48eV", 6.2e12, "6.2x10 12"),
    ("a leakage current density of 2.5 \u00d7 10 -7 A/cm2", 2.5e-7, "2.5 \u00d7 10 -7"),
    ("5 x 10 12 cm-2", 5e11, "")])
def test_a_power_written_with_a_space_is_taken_as_written(snippet, value, found):
    from triage.literature.verifier import read_as_spaced_power
    assert read_as_spaced_power(snippet, value) == found


@pytest.mark.parametrize("snippet,value,found", [
    ("The bulk conductivity reaches 10-2 S cm-1 at 431 °C", 0.01, "10-2"),
    ("a conductivity of 10\u22123 S/cm", 0.001, "10-3"),        # minus sign normalised
    ("between 5-10-2 S cm-1", 0.01, "")])                      # part of a longer range
def test_a_bare_negative_power_before_a_unit_is_found_and_flagged(snippet, value, found):
    assert read_as_flattened(snippet, value) == found


def with_text(line):
    original = fakes.FULL_TEXT
    fakes.FULL_TEXT = original.replace("<body>", f"<body><p>{line}</p>")
    return original


def lookup_plan(**kw):
    return plan_draft(
        scope={"description": "synthetic", "material_class": "crystalline_inorganic"},
        candidate_mode="given", given_materials=[{"name": "HfO2"}], suggested_materials=[], **kw)


def test_a_suspect_number_is_shown_but_never_used(tmp_path):
    line = "Invented: HfO2 endurance ended in fatigue after 1010 write cycles in this test line."
    original = with_text(line)
    try:
        run = make_run(tmp_path, plan=lookup_plan(
            adhoc_properties=[{"name": "endurance", "definition": "d", "unit": "cycles",
                               "synonyms": []}],
            criteria=[{"property": "endurance", "kind": "soft", "direction": "max", "weight": 1}]),
            claims=[claim(material_name="HfO2", property="endurance", value=1010, unit="cycles",
                          snippet=line)])
        run.prepare("synthetic")
        run.execute()
    finally:
        fakes.FULL_TEXT = original
    cell = json.loads(run.ws.path("matrix.json").read_text())["HfO2"]["endurance"]
    assert cell["value"] is None and cell["set_aside"]
    audit = run.ws.path("report_audit.md").read_text()
    section = audit.split("## Values not combined or not used")[1].split("\n## ")[0]
    assert "needs\\_check" in section and "power of ten" in section


def test_a_lookup_keeps_a_property_with_no_better_direction(tmp_path):
    run = make_run(tmp_path, plan=lookup_plan(
        adhoc_properties=[{"name": "thermal_conductivity", "definition": "d", "unit": "W/mK",
                           "synonyms": []}],
        criteria=[{"property": "thermal_conductivity", "kind": "soft", "weight": 1}]), claims=[])
    plan = run.prepare("what is it")
    assert [(c.property, c.weight, c.direction) for c in plan.criteria] == [
        ("thermal_conductivity", 0.0, None)]
    assert run.execute()[0].rank is None
    assert replay(run.ws.dir, CONFIG_DIR)[0]


def test_sample_labels_are_not_materials(tmp_path):
    line = "Invented: the sample reached a half-life of 6.5 min in this made-up sentence."
    original = with_text(line)
    try:
        run = make_run(tmp_path, plan=plan_draft(
            scope={"description": "synthetic", "material_class": "framework"},
            candidate_mode="literature_seeded", suggested_materials=[],
            adhoc_properties=[{"name": "half_life", "definition": "d", "unit": "min",
                               "synonyms": []}],
            criteria=[{"property": "half_life", "kind": "soft", "direction": "min", "weight": 1}]),
            claims=[claim(material_name=name, property="half_life", value=6.5, unit="min",
                          snippet=line, is_paper_label=flag)
                    for name, flag in [("ABC-1", True), ("xyz_pu@q", False)]])
        run.prepare("synthetic")
        assert run.execute() == []
    finally:
        fakes.FULL_TEXT = original
    assert run.ws.path("report_audit.md").read_text().count("not a material") >= 2


def test_removed_candidates_are_replaced(tmp_path, monkeypatch):
    # Ten oxides; the best-ranked ones will fail a limit only JARVIS knows about.
    docs = [mp_doc(f"mp-{i}", f, [f[:2] if f[1].islower() else f[0], "O"], 0.0, 9.0 - i / 10,
                   e_total=20.0)
            for i, f in enumerate(["MgO", "CaO", "SrO", "BaO", "ZnO", "BeO", "NiO", "CuO"])]
    monkeypatch.setattr(fakes, "DOCS", docs)
    real = fakes.handler

    def handler(request):
        import httpx
        if request.url.host == "jarvis.nist.gov":
            formula = str(request.url.params.get("filter")).split('"')[1]
            gap = 2.0 if formula in ("MgO", "CaO") else 9.0
            return httpx.Response(200, json={"data": [{"id": formula, "attributes": {
                "_jarvis_spg_number": "14", "_jarvis_mbj_bandgap": gap, "_jarvis_ehull": 0}}]})
        return real(request)

    monkeypatch.setattr(fakes, "handler", handler)
    run = make_run(tmp_path, plan=plan_draft(suggested_materials=[], criteria=[
        {"property": "band_gap", "kind": "hard", "op": ">=", "value": 8.0},
        {"property": "band_gap", "kind": "soft", "direction": "max", "weight": 1}]),
        claims=[], out_of_scope=())
    plan = run.prepare("band gap above 8")
    run.save_plan(plan.model_copy(update={"top_n": 3}))
    ids = {s.id for s in run.execute()}
    assert len(ids) == 3 and not ids & {"MgO", "CaO"}
    audit = run.ws.path("report_audit.md").read_text()
    assert "candidates were evaluated" in audit


def test_replacement_work_is_bounded(tmp_path):
    from triage.orchestrator.pool import PoolBuilder
    builder = PoolBuilder.__new__(PoolBuilder)
    builder.reserve_db, builder.unchecked_db, builder.reserve_extras = [], [], []
    builder.in_play = set()
    assert builder.replacements(5) == []


def test_a_ranking_without_key_evidence_says_so(tmp_path):
    run = make_run(tmp_path, plan=plan_draft(
        suggested_materials=[],
        adhoc_properties=[{"name": "thermal_conductivity", "definition": "d", "unit": "W/mK",
                           "synonyms": []}],
        criteria=[{"property": "band_gap", "kind": "soft", "direction": "max", "weight": 0.5},
                  {"property": "thermal_conductivity", "kind": "soft", "direction": "max",
                   "weight": 0.5}]), claims=[], out_of_scope=())
    run.prepare("synthetic")
    run.execute()
    pi = run.ws.path("report_pi.md").read_text()
    assert "Missing key evidence" in pi and "ranking ignores it" in pi


@pytest.mark.parametrize("written,unit", [
    ("W/m-K", "W/mK"), ("W m\u22121 K\u22121", "W/m-K"), ("Wm-1 K-1", "W/m\u00b7K"),
    ("ohm-cm", "ohm cm")])
def test_hyphen_between_units_is_a_product(written, unit):
    assert UNITS.convert(10.0, written, unit) == 10.0


def test_hyphen_exponents_still_mean_powers():
    assert UNITS.convert(60.0, "h-1", "min-1") == 1.0


def verify(snippet, value, unit="cycles"):
    from triage.graph.entities import Resolver
    from triage.literature.reader import ExtractedClaim
    from triage.literature.verifier import check
    from triage.registry import PropertyEntry
    entry = PropertyEntry(name="endurance", unit=unit, coverage="literature_only")
    return check(ExtractedClaim(**claim(property="endurance", value=value, unit=unit,
                                        snippet=snippet, material_name="HfO2")),
                 snippet, {"endurance": entry}, Resolver.load(CONFIG_DIR), UNITS)


@pytest.mark.parametrize("snippet,value", [
    ("Invented: endurance without degradation up to 1010 measured cycles.", 1e10),
    ("Invented: switching endurance was up to 4 \u00d7 1010.", 4e10)])
def test_a_reader_reconstructed_power_is_kept_only_as_needing_a_check(snippet, value):
    verified, reason = verify(snippet, value)
    assert verified and "assumes" in verified.needs_check, reason


@pytest.mark.parametrize("value", [1e11, 2e10, 10000.0])
def test_a_value_the_text_cannot_support_is_still_rejected(value):
    assert verify("Invented: endurance without degradation up to 1010 measured cycles.", value)[0] is None
