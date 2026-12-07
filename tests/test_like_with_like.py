"""Ranking like with like: condition spellings, films apart from bulk samples, and ranking within
the largest group whose values share a basis. SYNTHETIC: every value here is invented."""
from fakes import CONFIG_DIR

from triage.graph.conditions import BULK, FILM
from triage.graph.matrix import build_cell, condition_key, same_condition
from triage.graph.store import Claim
from triage.planner.plan import Criterion, ScreeningPlan
from triage.registry import Registry
from triage.scoring import pareto
from triage.scoring.score import score

REG = Registry.load(CONFIG_DIR, ["registry/catalog.yaml"])
VALUES = REG.conditions
K = REG.get("dielectric_constant")              # measured_intrinsic, split by form
CAP = REG.get("gravimetric_capacity")           # condition_dependent
TIERS = ["measured", "computed"]


def paper(i, value, entry=K, source=None, **conditions):
    return Claim(id=i, subject="x", property=entry.name, value=value, tier="measured",
                 method="literature", source_id=source or f"doi:{i}", verified=True,
                 agent="reader", snippet=f"passage {i}", conditions=conditions)


def db(i, value, entry=K, method="DFPT"):
    return Claim(id=i, subject="x", property=entry.name, value=value, tier="computed",
                 method=method, source_id=f"mp:{i}", verified=True, agent="code")


def cell(*claims, entry=K):
    return build_cell(list(claims), entry, "", TIERS, values=VALUES)


def ranks(entry=K, policy="auto", **cells):
    plan = ScreeningPlan(scope={"description": "x", "material_class": "crystalline_inorganic"},
                         candidate_mode="given", assumptions=[], criteria=[Criterion(
                             property=entry.name, kind="soft", direction="max", weight=1)])
    matrix = {k: {entry.name: v} for k, v in cells.items()}
    return {s.id: s for s in score(matrix, plan, TIERS, policy)}, matrix, plan


def test_spellings_of_one_condition_value_match_and_kinds_of_it_do_not():
    key = lambda v: condition_key(v, "deposition_method", VALUES)
    assert key("atomic layer deposition") == key("ALD") == key("Atomic-Layer Deposition")
    assert key("thermal ALD") != key("ALD") and key("PEALD") != key("ALD")
    assert condition_key("2.0–4.3 V") == condition_key("2.0-4.3V")
    assert same_condition("laser flash", "LFA", "measurement_method", VALUES)
    assert not same_condition("laser flash", "LFA")            # no table, no match
    a = paper(1, 20, deposition_method="ALD", frequency="1 kHz")
    b = paper(2, 22, deposition_method="atomic layer deposition", frequency="1 kHz")
    assert cell(a, b).status == "ok" and cell(a, b).value == 21


def test_the_sample_form_is_read_from_what_the_claim_states():
    form = lambda **c: VALUES.form_of(paper(1, 1, **c), {"DFPT"})
    assert VALUES.form_of(db(1, 1), {"DFPT"}) == BULK
    assert form(sample_form="single crystal") == BULK
    assert form(sample_form="polycrystalline thin film") == FILM
    assert form(sample_form="powder") == "powder"
    assert form(deposition_method="ALD") == FILM
    assert form(deposition_method="solid-state reaction") == BULK
    assert form(substrate="Si") == FILM
    assert form(thickness="12.8 nm") == FILM and form(thickness="ca. 15 μm") == FILM
    assert form(thickness="1 mm") is None and form(thickness="0.8 vol% QDs") is None
    assert form(material_as_written="HfO2 thin film") == FILM
    assert form(material_as_written="BaTiO3 ceramics") == BULK
    assert form(material_as_written="HfO2") is None


def test_one_candidate_never_combines_a_film_value_with_a_bulk_one():
    c = cell(paper(1, 20, material_as_written="HfO2 film"),
             paper(2, 30, material_as_written="HfO2 ceramic"))
    assert c.status == "varies" and "(bulk and film)" in c.notes[-1]


def test_films_and_bulk_samples_rank_apart_and_the_largest_group_is_ranked():
    by, _, _ = ranks(
        A=cell(paper(1, 25, thickness="20 nm")),                 # film only: left out
        B=cell(paper(2, 40, sample_form="ceramic")),             # bulk
        C=cell(db(3, 20)),                                       # database: bulk
        D=cell(db(4, 10)),
        E=cell(paper(5, 15)))                                    # form unstated: either group
    assert [k for k in "BCDE" if by[k].rank] == list("BCDE") and by["A"].rank is None
    assert by["A"].not_comparable == [K.name] and by["A"].parts == {}
    assert by["B"].rank == 1 and by["B"].ranked_within[K.name] == (
        "values from bulk samples or databases")
    # A film value outside the group counts as unknown: a placeholder when values are sparse.
    by, _, _ = ranks(policy="neutral", A=cell(paper(1, 25, thickness="20 nm")),
                     B=cell(db(2, 40)), C=cell(db(3, 20)))
    assert by["A"].neutral == {K.name: 0.5}


def test_a_film_value_outside_the_group_ranks_on_the_candidates_database_value():
    a = cell(paper(1, 25, thickness="20 nm", frequency="1 kHz"), db(2, 18))
    assert a.value == 25 and a.alternate.value == 18 and a.alternate.claim_ids == [2]
    by, matrix, plan = ranks(A=a, B=cell(db(3, 20)), C=cell(db(4, 10)))
    assert by["A"].substituted == {K.name: [2]} and by["A"].values == {K.name: 18.0}
    assert [by[k].rank for k in "BAC"] == [1, 2, 3]
    front = {r["id"]: r["values"] for r in pareto.pareto_set(matrix, list(by.values()), plan,
                                                               TIERS)}
    assert front["A"] == {K.name: 18.0}


def test_condition_dependent_values_rank_within_the_largest_matching_group():
    one = dict(rate="0.1C", voltage_window="2.0-4.3 V")
    by, _, _ = ranks(CAP,
                     A=cell(paper(1, 200, CAP, "doi:a", **one), entry=CAP),
                     B=cell(paper(2, 150, CAP, "doi:b", **one), entry=CAP),
                     C=cell(paper(3, 300, CAP, "doi:c", rate="1C"), entry=CAP))
    assert (by["A"].rank, by["B"].rank, by["C"].rank) == (1, 2, None)
    assert by["C"].not_comparable == [CAP.name]
    assert "rate 0.1c" in by["A"].ranked_within[CAP.name]


def test_a_group_of_one_ranks_no_one():
    by, _, _ = ranks(CAP, A=cell(paper(1, 200, CAP, "doi:a"), entry=CAP),
                     B=cell(paper(2, 150, CAP, "doi:b"), entry=CAP),
                     C=cell(paper(3, 300, CAP, "doi:c"), entry=CAP))
    assert not any(s.rank for s in by.values())
    assert all(s.not_comparable == [CAP.name] and not s.neutral for s in by.values())


def test_a_run_ranks_the_matching_group_and_reports_the_one_left_out(tmp_path):
    import fakes
    from fakes import claim, make_run, plan_draft
    from triage.evaluation import check_conditions_ranked
    lines = {"HfO2": ("20.0", "3 MV/cm"), "ZrO2": ("10.0", "3 MV/cm"), "Al2O3": ("30.0", "2 MV/cm")}
    text = {m: f"Invented: {m} film showed a remanent polarization of {v} uC/cm2 at {f}."
            for m, (v, f) in lines.items()}
    plan = plan_draft(
        scope={"description": "synthetic", "material_class": "crystalline_inorganic"},
        candidate_mode="given", given_materials=[{"name": m} for m in lines],
        suggested_materials=[], adhoc_properties=[{
            "name": "remanent_polarization", "definition": "d", "unit": "uC/cm2",
            "synonyms": [], "condition_keys": ["electric_field"]}],
        criteria=[{"property": "remanent_polarization", "kind": "soft", "direction": "max",
                   "weight": 1}])
    original = fakes.FULL_TEXT
    fakes.FULL_TEXT = original.replace("<body>", "<body>" + "".join(
        f"<p>{t}</p>" for t in text.values()))
    try:
        run = make_run(tmp_path, plan=plan, claims=[
            claim(material_name=m, property="remanent_polarization", value=float(v),
                  unit="uC/cm2", snippet=text[m], conditions=[{"key": "electric_field", "value": f}])
            for m, (v, f) in lines.items()])
        run.prepare("Compare HfO2, ZrO2 and Al2O3 films for remanent polarization.")
        ranking = {s.id: s.rank for s in run.execute()}
    finally:
        fakes.FULL_TEXT = original
    assert (ranking["HfO2"], ranking["ZrO2"], ranking["Al2O3"]) == (1, 2, None)
    section = run.ws.path("report_audit.md").read_text().split("## Not ranked: conditions differ")[1]
    assert "the ranking used 2 candidates' values from one source" in section
    assert r"30 uC/cm2; electric\_field: 2 MV/cm" in section
    assert check_conditions_ranked(run, run.ws.dir) == []


def test_a_permittivity_at_low_frequency_or_high_temperature_is_shown_not_scored():
    low = paper(1, 8925.64, frequency="1 Hz", temperature="150 °C")
    c = cell(low)
    assert c.status == "missing" and c.set_aside == [1]
    assert "frequency 1 Hz" in c.notes[0] and "temperature 150 °C" in c.notes[0]
    assert cell(paper(2, 20, frequency="1 kHz", temperature="room temperature")).value == 20
    assert cell(paper(3, 20, temperature="423 K")).status == "missing"     # 150 °C
    assert cell(paper(4, 20, frequency="100 Hz - 1 MHz")).value == 20       # a range: not judged
    # The request asks for that frequency: the scientist wants it, so it counts.
    asked = build_cell([paper(5, 30, frequency="100 Hz")], K, "", TIERS, {"frequency": "100 Hz"},
                       VALUES)
    assert asked.value == 30


def test_a_value_given_in_another_si_prefix_of_the_written_unit_is_in_the_quote():
    from triage.literature.verifier import read_with_prefix
    quote = "a leakage current density of 6 nA/cm 2 at 2 MV/cm was measured"
    assert read_with_prefix(quote, 6e-09, "A/cm2") == "6 nA"
    assert read_with_prefix(quote, 6e-06, "mA/cm2") == "6 nA"
    assert not read_with_prefix(quote, 6e-06, "A/cm2")           # wrong factor
    assert not read_with_prefix(quote, 6e-09, "S/cm")            # another unit
    assert read_with_prefix("conductivity of 5 mS/cm at 600 C", 0.005, "S/cm")
