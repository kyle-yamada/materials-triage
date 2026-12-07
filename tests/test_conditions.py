"""Condition-dependent properties: values are ranked against each other only when their
conditions are known to match (design note section 5)."""
import json

import fakes
from fakes import CONFIG_DIR, claim, make_run, plan_draft

from triage.evaluation import check_conditions_ranked
from triage.graph.matrix import build_cell
from triage.graph.store import Claim, EvidenceStore, Source
from triage.planner.plan import Criterion, ScreeningPlan
from triage.registry import AdHocProperty, Registry
from triage.scoring.score import score

REG = Registry.load(CONFIG_DIR, ["registry/catalog.yaml"])
ENTRY = REG.get("gravimetric_capacity")          # condition_dependent, compare_on rate + window


def paper(i, value, source="doi:a", **conditions):
    return Claim(id=i, subject="x", property=ENTRY.name, value=value, tier="measured",
                 method="literature", source_id=source, verified=True, agent="reader",
                 snippet=f"passage {i}", conditions=conditions)


def cell(*claims):
    return build_cell(list(claims), ENTRY, "", ["measured", "computed"])


def ranks(**cells):
    plan = ScreeningPlan(scope={"description": "x", "material_class": "crystalline_inorganic"},
                         candidate_mode="given", assumptions=[], criteria=[Criterion(
                             property=ENTRY.name, kind="soft", direction="max", weight=1)])
    return {s.id: s for s in score({k: {ENTRY.name: v} for k, v in cells.items()}, plan,
                                   ["measured", "computed"])}


def test_every_catalog_property_has_a_kind_and_ad_hoc_ones_default_to_condition_dependent():
    assert [n for n, e in REG.entries.items() if e.kind is None] == ["literature_support"]
    reg = REG.with_adhoc([AdHocProperty(name="endurance", definition="d", unit="cycles",
                                        synonyms=[])])
    assert reg.get("endurance").kind == "condition_dependent"


def test_values_from_different_papers_with_unstated_conditions_are_shown_not_ranked():
    by = ranks(A=cell(paper(1, 200, "doi:a")), B=cell(paper(2, 150, "doi:b")))
    assert by["A"].rank is None and by["B"].rank is None
    assert by["A"].not_comparable == [ENTRY.name] and by["A"].parts == {}
    assert by["A"].neutral == {} and by["B"].neutral == {}


def test_one_paper_under_the_same_conditions_ranks():
    by = ranks(A=cell(paper(1, 200, rate="0.1C")), B=cell(paper(2, 150, rate="0.1 C")))
    assert (by["A"].rank, by["B"].rank) == (1, 2)


def test_one_paper_under_different_conditions_does_not_rank():
    by = ranks(A=cell(paper(1, 200, rate="0.1C")), B=cell(paper(2, 150, rate="1C")))
    assert by["A"].rank is None and by["A"].not_comparable


def test_different_papers_rank_only_when_every_compare_on_condition_matches():
    both = dict(rate="0.1C", voltage_window="2.0-4.3 V")
    by = ranks(A=cell(paper(1, 200, "doi:a", **both)),
               B=cell(paper(2, 150, "doi:b", **both, temperature="25 C")))
    assert (by["A"].rank, by["B"].rank) == (1, 2)
    by = ranks(A=cell(paper(1, 200, "doi:a", rate="0.1C")),
               B=cell(paper(2, 150, "doi:b", rate="0.1C")))
    assert by["A"].rank is None


def test_database_values_compare_with_each_other_but_not_with_papers():
    db = lambda i, v: Claim(id=i, subject="x", property=ENTRY.name, value=v, tier="computed",
                            method="theoretical", source_id=f"mp:{i}", verified=True, agent="code")
    assert ranks(A=cell(db(1, 200)), B=cell(db(2, 150)))["A"].rank == 1
    assert ranks(A=cell(db(1, 200)), B=cell(paper(2, 150, rate="0.1C")))["A"].rank is None


def test_intrinsic_properties_not_split_by_form_keep_the_old_behaviour():
    entry = REG.get("band_gap")
    c = build_cell([paper(1, 20).model_copy(update={"property": entry.name})], entry, "",
                   ["measured"])
    assert c.bases is None


FIELD_A = "Invented: HfO2 film showed a remanent polarization of 20.0 uC/cm2 at 3 MV/cm."
FIELD_B = "Invented: ZrO2 film showed a remanent polarization of 10.0 uC/cm2 at 2 MV/cm."


def compare(tmp_path, field_b):
    plan = plan_draft(
        scope={"description": "synthetic", "material_class": "crystalline_inorganic"},
        candidate_mode="given", given_materials=[{"name": "HfO2"}, {"name": "ZrO2"}],
        suggested_materials=[], adhoc_properties=[{
            "name": "remanent_polarization", "definition": "d", "unit": "uC/cm2",
            "synonyms": [], "condition_keys": ["electric_field"]}],
        criteria=[{"property": "remanent_polarization", "kind": "soft", "direction": "max",
                   "weight": 1}])
    line_b = FIELD_B.replace("2 MV/cm", field_b)
    original = fakes.FULL_TEXT
    fakes.FULL_TEXT = original.replace("<body>", f"<body><p>{FIELD_A}</p><p>{line_b}</p>")
    try:
        run = make_run(tmp_path, plan=plan, claims=[
            claim(material_name="HfO2", property="remanent_polarization", value=20.0,
                  unit="uC/cm2", snippet=FIELD_A,
                  conditions=[{"key": "electric_field", "value": "3 MV/cm"}]),
            claim(material_name="ZrO2", property="remanent_polarization", value=10.0,
                  unit="uC/cm2", snippet=line_b,
                  conditions=[{"key": "electric_field", "value": field_b}])])
        run.prepare("Compare HfO2 and ZrO2 films for remanent polarization.")
        ranking = run.execute()
    finally:
        fakes.FULL_TEXT = original
    return run, ranking


def test_report_shows_mismatched_conditions_side_by_side(tmp_path):
    run, ranking = compare(tmp_path, "2 MV/cm")
    assert all(s.rank is None for s in ranking)
    pi = run.ws.path("report_pi.md").read_text()
    section = run.ws.path("report_audit.md").read_text().split("## Not ranked: conditions differ")[1]
    assert r"20 uC/cm2; electric\_field: 3 MV/cm" in section
    assert r"10 uC/cm2; electric\_field: 2 MV/cm" in section
    assert "Missing key evidence" not in pi
    assert check_conditions_ranked(run, run.ws.dir) == []


def test_same_paper_same_conditions_ranks_end_to_end(tmp_path):
    run, ranking = compare(tmp_path, "3 MV/cm")
    assert [s.rank for s in ranking] == [1, 2]
    assert "conditions differ" not in run.ws.path("report_pi.md").read_text()


def test_gate_catches_a_ranking_across_mismatched_conditions(tmp_path):
    run, _ = compare(tmp_path, "3 MV/cm")
    assert check_conditions_ranked(run, run.ws.dir) == []
    store = EvidenceStore(run.ws.dir / "evidence.sqlite")
    store.add_source(Source(id="doi:other", kind="paper"))
    other = store.add_claim(Claim(subject="x", property="remanent_polarization", value=10,
                                  tier="measured", method="literature", source_id="doi:other",
                                  snippet="s", verified=True, agent="reader"))
    store.close()
    matrix = json.loads(run.ws.path("matrix.json").read_text())
    second = json.loads(run.ws.path("ranking.json").read_text())[1]["id"]
    matrix[second]["remanent_polarization"]["claim_ids"] = [other]
    run.ws.write_json("matrix.json", matrix)
    assert check_conditions_ranked(run, run.ws.dir)


def test_values_along_different_crystal_directions_are_kept_apart_not_averaged():
    # Replaces the ga2o3_thermal_conductivity query, which left the core gate on 2026-12-02.
    entry = REG.get("thermal_conductivity")

    def along(i, value, direction, source):
        return Claim(id=i, subject="Ga2O3", property=entry.name, value=value, tier="measured",
                     method="literature", source_id=source, verified=True, agent="reader",
                     snippet=f"passage {i}", conditions={"direction": direction,
                                                         "temperature": "300 K"})

    for second in ("doi:a", "doi:b"):
        got = build_cell([along(1, 27.0, "[010]", "doi:a"), along(2, 10.9, "[100]", second)],
                         entry, "", ["measured", "computed"])
        assert got.status == "varies" and got.value is None and got.claim_ids == [1, 2]
