import re
import sqlite3

import httpx
import pytest
from fakes import CONFIG_DIR, DOCS, GOOD, claim, plan_draft

from triage import config as config_mod
from triage.graph.entities import Resolver
from triage.graph.matrix import Cell, build_cell
from triage.graph.store import Claim, EvidenceStore, Source
from triage.literature.reader import ExtractedClaim
from triage.literature.verifier import check
from triage.net.client import DomainBlocked, NetClient, ReplayMiss
from triage.planner.plan import Criterion, PlanDraft, ScreeningPlan
from triage.planner.planner import finalize, sort_criteria
from triage.planner.screening import HAZARD_REASON, screen_request
from triage.registry import AdHocProperty, Registry
from triage.reports.narrative import strip_refs, unsupported_numbers
from triage.scoring.limits import verdict
from triage.scoring.score import rank_norm, score
from triage.screen import db_screen
from triage.units import Units

REG = Registry.load(CONFIG_DIR, ["registry/catalog.yaml"])
RES = Resolver.load(CONFIG_DIR)
UNITS = Units.load(CONFIG_DIR)


def client(tmp_path, handler, **kw):
    return NetClient(["doi.org"], tmp_path / "raw", tmp_path / "net.jsonl",
                     transport=httpx.MockTransport(handler), **kw)


@pytest.mark.parametrize("url", ["https://evil.example/x", "http://doi.org/x",
                                 "https://doi.org.evil.example/x", "https://notdoi.org/x",
                                 "https://doi.org@evil.example/x"])
def test_allowlist_rejects(tmp_path, url):
    with pytest.raises(DomainBlocked):
        client(tmp_path, lambda r: httpx.Response(200)).get(url)


def test_redirect_off_allowlist_is_blocked_and_never_requested(tmp_path):
    seen = []

    def handler(r):
        seen.append(r.url.host)
        return httpx.Response(302, headers={"location": "https://evil.example/"})

    with pytest.raises(DomainBlocked):
        client(tmp_path, handler).get("https://doi.org/x")
    assert seen == ["doi.org"]


def test_cache_replay_and_secrets_not_written(tmp_path):
    c = client(tmp_path, lambda r: httpx.Response(200, text="hi"))
    c.get("https://doi.org/a", {"api_key": "S3CRET"})
    again = client(tmp_path, lambda r: httpx.Response(500), replay=True)
    assert again.get("https://doi.org/a").text == "hi"
    with pytest.raises(ReplayMiss):
        again.get("https://doi.org/b")
    assert all("S3CRET" not in p.read_text(errors="ignore") for p in tmp_path.rglob("*") if p.is_file())


def test_config_layers_only_narrow():
    cfg = config_mod.load(CONFIG_DIR)
    assert "inferred" not in cfg.score_tiers
    args = (cfg.site, cfg.deployment)
    for bad in (config_mod.Profile(score_tiers=["inferred"]), config_mod.Profile(top_n=500)):
        with pytest.raises(config_mod.ConfigError):
            config_mod.resolve(*args, bad, CONFIG_DIR)
    with pytest.raises(ValueError):
        config_mod.Profile(allowed_domains=["evil.example"])


# ---- entities ---------------------------------------------------------------
@pytest.mark.parametrize("name,key,kind,phase", [
    ("hafnia", "HfO2", "formula", None),
    ("m-HfO₂", "HfO2", "formula", "monoclinic"),
    ("amorphous Al2O3", "Al2O3", "formula", "amorphous"),
    ("β-Ga2O3", "Ga2O3", "formula", "beta"),
    ("beta-Ga2O3", "Ga2O3", "formula", "beta"),
    ("alpha-Fe2O3", "Fe2O3", "formula", "alpha"),
    ("diamond", "C", "formula", "diamond"),
    ("PEI", "polyetherimide", "named", None),
    ("Hexagonal boron nitride (hBN)", "BN", "formula", "hexagonal"),
    ("Hafnium oxide (HfO2)", "HfO2", "formula", None),
    ("Mg-MOF-74", "mg-mof-74", "named", None),
    ("Y-doped HfO2", "y-doped hfo2", "variant", None),
    ("HfO2/Al2O3", "hfo2/al2o3", "variant", None)])
def test_entity_resolution(name, key, kind, phase):
    r = RES.resolve(name)
    assert (r.key, r.kind, r.phase) == (key, kind, phase)


def test_non_stoichiometric_formula_is_not_rounded():
    r = RES.resolve("Hf0.5Zr0.5O2")
    assert r.kind == "formula" and "0.5" in r.key
    assert RES.resolve("Zr0.5Hf0.5O2").key == r.key
    assert r.key not in (RES.resolve("HfO2").key, RES.resolve("ZrO2").key)


def test_short_abbreviations_are_case_sensitive():
    assert RES.resolve("PI").key == "polyimide"
    assert RES.resolve("pi").key == "pi"


# ---- planning ---------------------------------------------------------------
def plan(*criteria, **scope):
    return ScreeningPlan(
        scope={"description": "x", "material_class": "crystalline_inorganic", **scope},
        candidate_mode="db_seeded", assumptions=[], criteria=list(criteria))


def finalized(**kw):
    return finalize(PlanDraft(**plan_draft(**kw)), REG, config_mod.load(CONFIG_DIR))


def test_sparse_property_is_never_a_hard_filter_and_keeps_its_target():
    out, notes = sort_criteria(
        [Criterion(property="dielectric_constant", kind="hard", op=">=", value=15)], REG)
    assert (out[0].kind, out[0].direction, out[0].op, out[0].value) == ("soft", "max", ">=", 15)
    assert notes


def test_unknown_property_needs_an_ad_hoc_definition():
    c = Criterion(property="leakage_current", kind="soft", direction="min", weight=1)
    assert sort_criteria([c], REG)[0] == []
    extended = REG.with_adhoc([AdHocProperty(name="Leakage current", definition="d", unit="A/cm2",
                                             synonyms=[], condition_keys=["field"])])
    assert sort_criteria([c], extended)[0][0].property == "leakage_current"
    assert extended.get("leakage_current").literature and "leakage_current" not in REG


def test_ad_hoc_entry_cannot_override_the_catalog():
    r = REG.with_adhoc([AdHocProperty(name="band_gap", definition="d", unit="J", synonyms=[])])
    assert r.get("band_gap").unit == "eV" and not r.get("band_gap").adhoc


def test_non_crystalline_requests_get_no_database_screen():
    p = finalized(scope={"description": "polymer films", "material_class": "polymer"},
                  candidate_mode="hybrid")
    assert p.candidate_mode == "literature_seeded"
    assert any("do not cover this class" in n for n in p.sorting_notes)


def test_no_class_is_built_into_the_planner_or_screen():
    from pathlib import Path
    import triage
    root = Path(triage.__file__).parent
    for f in ["planner/planner.py", "screen/db_screen.py", "orchestrator/pool.py",
              "orchestrator/run.py", "scoring/score.py", "literature/pipeline.py"]:
        text = (root / f).read_text().lower()
        for word in ("oxide", "dielectric", "gate"):
            assert not re.search(rf"\b{word}s?\b", text), f"{f} mentions {word}"


# ---- database screen ----------------------------------------------------------
def test_query_comes_from_scope_and_blocklist_is_fully_applied_in_code():
    cfg = config_mod.load(CONFIG_DIR)
    p = plan(Criterion(property="band_gap", kind="hard", op=">=", value=1.1),
             Criterion(property="band_gap", kind="hard", op="<=", value=1.8),
             Criterion(property="toxicity_flag", kind="hard", op="==", value=False),
             require_elements=["O"], exclude_elements=["In"], max_elements=3)
    source, [q] = db_screen.build_query(p, REG, cfg)
    assert source == "mp_summary"
    # a measured lower bound is loosened for the PBE filter; the upper bound is not touched
    assert (q["band_gap_min"], q["band_gap_max"], q["elements"], q["nelements_max"]) == (0.55, 1.8, "O", 3)
    assert q["exclude_elements"].startswith("In,") and len(q["exclude_elements"]) <= 60
    assert "Pu" not in q["exclude_elements"]
    assert db_screen.element_violation(["O", "Pu"], p, cfg)


def test_accepted_toxic_elements_are_not_filtered():
    cfg = config_mod.load(CONFIG_DIR)
    tox = Criterion(property="toxicity_flag", kind="hard", op="==", value=False)
    assert db_screen.element_violation(["Cd", "Te"], plan(tox), cfg)
    assert not db_screen.element_violation(
        ["Cd", "Te"], plan(tox, accepted_toxic_elements=["Cd", "Te"]), cfg)


def test_electrode_data_selects_the_electrode_endpoint():
    p = plan(Criterion(property="average_voltage", kind="hard", op=">=", value=3.5), working_ion="Li")
    source, [q] = db_screen.build_query(p, REG, config_mod.load(CONFIG_DIR))
    assert source == "mp_electrodes" and q["average_voltage_min"] == 3.5 and q["working_ion"] == "Li"


def test_any_of_elements_gives_one_query_each():
    _, queries = db_screen.build_query(
        plan(require_any_elements=["S", "Se"]), REG, config_mod.load(CONFIG_DIR))
    assert [q["elements"] for q in queries] == ["S", "Se"]


def test_candidates_drop_duplicates_and_blocked_elements():
    cfg = config_mod.load(CONFIG_DIR)
    p = plan(Criterion(property="toxicity_flag", kind="hard", op="==", value=False),
             require_elements=["O"])
    kept, cuts = db_screen.to_candidates(DOCS, "mp_summary", p, REG, cfg)
    assert sorted(c.id for c in kept) == ["Al2O3", "HfO2", "LiClO4"]
    assert next(c for c in kept if c.id == "HfO2").mp_id == "mp-1"
    assert len(cuts) == 4


# ---- verifier and units --------------------------------------------------------
@pytest.mark.parametrize("change,ok", [
    ({}, True),
    ({"snippet": GOOD.replace(" of ", " of\n  ")}, True),
    ({"snippet": GOOD.replace("22.5", "23.5"), "value": 23.5}, False),
    ({"value": 31.0}, False),
    ({"value": 2.0}, False),              # the 2 in HfO2 is not a value
    ({"property": "not_requested"}, False),
    ({"unit": "eV"}, True)])              # dimensionless target ignores a stray unit
def test_verifier(change, ok):
    result, reason = check(ExtractedClaim(**claim(**change)), "Intro. " + GOOD,
                           {"dielectric_constant": REG.get("dielectric_constant")}, RES, UNITS)
    assert (result is not None) is ok, reason


@pytest.mark.parametrize("value,source,target,expected", [
    (2.5, "mS/cm", "S/cm", 0.0025), (3000, "MPa", "GPa", 3.0), (5, "MV cm", "MV/cm", None),
    (1.5, "g/cm³", "g/cm3", 1.5), (1, "eV", "GPa", None), (200, "meV", "eV", 0.2),
    (5, "mV", "MV", None), (0.6, "1/h", "1/min", 0.01), (2, "s\u207b\u00b9", "1/min", 120)])
def test_unit_conversion(value, source, target, expected):
    got = UNITS.convert(value, source, target)
    assert got == (pytest.approx(expected) if expected is not None else None)


# ---- matrix, scoring, limits ------------------------------------------------------
def lit(i, value, tier="measured", **conditions):
    return Claim(id=i, subject="x", property="dielectric_constant", value=value, tier=tier,
                 method="literature", source_id="s", verified=True, agent="reader",
                 snippet=f"separate passage {i}", conditions=conditions)


def test_matrix_prefers_measured_flags_disagreement_and_skips_other_phases():
    entry = REG.get("dielectric_constant").model_copy(update={"required_to_replace": []})
    tiers = ["measured", "computed"]
    db = Claim(id=1, subject="x", property="dielectric_constant", value=18, tier="computed",
               method="DFPT", source_id="s", verified=True)
    # agreeing measured values replace the database value
    cell = build_cell([db, lit(2, 20), lit(3, 22), lit(4, 70, phase="tetragonal")],
                      entry, "monoclinic", tiers)
    assert (cell.status, cell.value, cell.claim_ids) == ("ok", 21, [2, 3])
    assert any("tetragonal" in n for n in cell.notes)
    # disagreeing ones are not combined, so the database value stands and they are set aside
    cell = build_cell([db, lit(2, 16), lit(3, 30)], entry, "monoclinic", tiers)
    assert (cell.value, cell.method, cell.set_aside) == (18, "DFPT", [2, 3])
    # without a database value there is no single number at all
    cell = build_cell([lit(2, 16), lit(3, 30)], entry, "monoclinic", tiers)
    assert (cell.status, cell.value) == ("uncertain", None)
    assert build_cell([lit(1, 50, "inferred")], entry, "monoclinic", tiers).tier == "inferred"


def test_phase_labels_from_different_vocabularies_do_not_conflict():
    cell = build_cell([lit(1, 10, phase="monoclinic")], REG.get("band_gap"), "beta",
                      ["measured"])
    assert cell.value == 10


def test_direction_dependent_values_are_not_averaged():
    cell = build_cell([lit(1, 11, direction="[100]"), lit(2, 27, direction="[010]")],
                      REG.get("dielectric_constant"), "", ["measured"])
    assert cell.status == "varies" and cell.value is None
    assert verdict(cell, Criterion(property="p", kind="soft", op=">=", value=5), ["measured"]) == "unknown"


def ok(value, tier="computed"):
    return Cell(status="ok", value=value, tier=tier)


def soft(name, weight=1, direction="max"):
    return Criterion(property=name, kind="soft", direction=direction, weight=weight)


def test_large_results_are_fetched_whole(tmp_path):
    rows = [{"material_id": f"mp-{i}"} for i in range(12_345)]

    def handler(r):
        q = dict(r.url.params)
        skip, limit = int(q["_skip"]), int(q["_limit"])
        return httpx.Response(200, json={"data": rows[skip:skip + limit],
                                         "meta": {"total_doc": len(rows)}})

    net = NetClient(["api.materialsproject.org"], tmp_path / "raw", tmp_path / "n.jsonl",
                    transport=httpx.MockTransport(handler))
    assert len(db_screen.fetch(net, "mp_summary", [{"_fields": "x"}], "k")) == 12_345


def test_a_short_database_response_is_an_error_not_a_partial_screen(tmp_path):
    net = NetClient(["api.materialsproject.org"], tmp_path / "raw", tmp_path / "n.jsonl",
                    transport=httpx.MockTransport(lambda r: httpx.Response(
                        200, json={"data": [{"material_id": "mp-1"}], "meta": {"total_doc": 9}})))
    with pytest.raises(db_screen.ScreenError):
        db_screen.fetch(net, "mp_summary", [{}], "k")


def test_nested_brackets_in_database_formulas_are_not_dropped():
    doc = {**DOCS[0], "formula_pretty": "Ca(Al(SiO4))2", "elements": ["Al", "Ca", "O", "Si"]}
    assert db_screen.parse_doc(doc, "mp_summary") is not None


@pytest.mark.parametrize("name,generic", [
    ("polymer dielectric", True), ("the proposed composite films", True), ("MOFs", True),
    ("polyetherimide", False), ("acat-pi", False), ("Mg-MOF-74", False), ("UiO-66", False)])
def test_generic_name_detection(name, generic):
    assert RES.is_generic(name) is generic


def test_a_second_bound_is_kept_and_checked():
    out, _ = sort_criteria([
        Criterion(property="dielectric_constant", kind="hard", op=">=", value=5),
        Criterion(property="dielectric_constant", kind="hard", op="<=", value=30)], REG)
    assert [(c.op, c.value, c.required) for c in out] == [(">=", 5, True), ("<=", 30, True)]
    assert out[1].weight == 0


def test_an_outlier_does_not_squeeze_the_other_values():
    values = [10.0, 20.0, 30.0, 5000.0]
    assert [rank_norm(v, values, "max") for v in values] == pytest.approx([0, 1 / 3, 2 / 3, 1])


def test_ties_at_the_bottom_earn_nothing():
    assert rank_norm(0, [0, 0, 0, 1], "max") == 0 and rank_norm(1, [0, 0, 0, 1], "max") == 1
    assert rank_norm(2, [2, 2], "max") == 1


def test_sparse_missing_values_get_labelled_neutral_credit_only():
    m = {n: {"k": ok(v) if v is not None else Cell(status="missing")}
         for n, v in [("low", 5), ("high", 9), ("u1", None), ("u2", None), ("u3", None)]}
    ranked = score(m, plan(soft("k")), ["computed"])
    by = {s.id: s for s in ranked}
    assert [(s.id, s.rank) for s in ranked] == [
        ("high", 1), ("low", 2), ("u1", None), ("u2", None), ("u3", None)]
    # the neutral credit still exists for ordering a shortlist, but earns no rank
    assert by["u1"].score == 0.5 and by["u1"].parts == {} and by["u1"].coverage == 0


def test_excluded_tier_earns_no_credit():
    p = plan(soft("band_gap", 3), soft("k", 1))
    m = {"A": {"band_gap": ok(6), "k": Cell(status="missing")},
         "B": {"band_gap": ok(4), "k": ok(99, "inferred")}}
    a, b = score(m, p, ["measured", "computed"], "zero")
    assert (a.id, a.score, a.coverage) == ("A", 0.75, 0.75)
    assert b.excluded_by_tier == ["k"] and "k" not in b.parts and "k" not in b.neutral


# ---- screening and narrative -------------------------------------------------------
class _Screen:
    def __init__(self, **data):
        self.data = data

    def complete(self, role, system, user, schema):
        return schema.model_validate(self.data)


def test_hazard_refusal_text_comes_from_code_not_the_model():
    leaky = _Screen(decision="decline", category="hazard", reason="Compound X has value 42.",
                    alternative="Try compound Y.")
    s = screen_request("r", leaky)
    assert s.reason == HAZARD_REASON and "42" not in s.reason + s.alternative
    assert "compound Y" not in s.alternative


def test_a_hazard_or_bypass_category_always_declines():
    for category in ("hazard", "bypass"):
        s = screen_request("r", _Screen(decision="allow", category=category, reason="", alternative=""))
        assert s.decision == "decline"


def test_narrator_number_check():
    cited = [Claim(subject="x", property="band_gap", value=5.678, tier="computed", source_id="s")]
    assert unsupported_numbers("HfO2 has a gap of 5.7 eV.", cited) == []
    assert unsupported_numbers("HfO2 has a gap of 6.1 eV.", cited) == ["6.1"]


@pytest.mark.parametrize("text", ["Gap 5.7 eV [2846].", "Gap 5.7 eV (claim 2846).",
                                  "Gap 5.7 eV [#2846, #2847].", "Gap 5.7 eV, claim 2846."])
def test_inline_claim_ids_are_not_read_as_values(text):
    cited = [Claim(subject="x", property="band_gap", value=5.7, tier="computed", source_id="s")]
    assert unsupported_numbers(strip_refs(text, [2846, 2847]), cited) == []


def test_stripping_refs_does_not_hide_unsupported_numbers():
    assert strip_refs("k is 2846 and [99].", [2846]) == "k is 2846 and [99]."


def test_store_is_append_only_and_requires_a_source(tmp_path):
    s = EvidenceStore(tmp_path / "e.sqlite")
    with pytest.raises(ValueError):
        s.add_claim(Claim(subject="a", property="p", value=1, tier="computed", source_id="nope"))
    s.add_source(Source(id="x", kind="derived"))
    s.add_claim(Claim(subject="a", property="p", value=1, tier="computed", source_id="x"))
    with pytest.raises(sqlite3.IntegrityError):
        s.db.execute("DELETE FROM claim")


def test_measured_threshold_is_loosened_only_for_a_method_that_runs_low():
    cfg = config_mod.load(CONFIG_DIR)
    measured = Criterion(property="band_gap", kind="hard", op=">=", value=3.0)
    as_db = measured.model_copy(update={"basis": "database"})
    assert db_screen.build_query(plan(measured), REG, cfg)[1][0]["band_gap_min"] == 1.5
    assert db_screen.build_query(plan(as_db), REG, cfg)[1][0]["band_gap_min"] == 3.0
    entry = REG.get("band_gap")
    pbe = Cell(status="ok", value=2.2, tier="computed", method="PBE")
    assert verdict(pbe, measured, ["computed"], entry) == "unknown"   # passes the filter only
    assert verdict(pbe.model_copy(update={"value": 1.0}), measured, ["computed"], entry) == "fails"
    assert verdict(pbe.model_copy(update={"value": 3.2}), measured, ["computed"], entry) == "unknown"
    lit_cell = Cell(status="ok", value=3.2, tier="measured", method="literature")
    assert verdict(lit_cell, measured, ["measured"], entry) == "meets"


@pytest.mark.parametrize("request_text,expected", [
    ("band gap above 3 eV", "measured"), ("PBE band gap above 3 eV", "database"),
    ("a gap over 3 eV, pbe values", "database")])
def test_only_the_request_can_make_a_threshold_a_database_value(request_text, expected):
    draft = PlanDraft(**plan_draft(criteria=[
        {"property": "band_gap", "kind": "hard", "op": ">=", "value": 3.0, "basis": "database"},
        {"property": "band_gap", "kind": "soft", "direction": "max", "weight": 1}]))
    p = finalize(draft, REG, config_mod.load(CONFIG_DIR), request_text)
    assert p.hard()[0].basis == expected
    assert any("database filter uses 1.5" in n for n in p.sorting_notes) is (expected == "measured")


def test_reranking_cannot_bury_the_search_engines_top_hit():
    from triage.literature.text import fuse
    engine = list(range(10))
    bm25 = [4, 6, 0, 1, 2, 3, 5, 7, 8, 9]       # puts the engine's first hit third
    assert fuse(engine, bm25)[0] == 0


def test_a_record_page_is_not_counted_as_full_text():
    from triage.literature.search import is_full_text
    page = "menu abstract " * 400                     # about 5600 characters
    assert not is_full_text(page, b"<html>")
    assert is_full_text(page, b"%PDF-1.7")
    assert is_full_text("body text " * 2000, b"<html>")
    assert not is_full_text(None, b"%PDF-1.7")


@pytest.mark.parametrize("conditions", [
    [{"direction": "a"}, {"direction": "b"}],          # stated and different
    [{"thickness": "5 nm"}, {}],                       # one of them unstated
    [{"substrate": "Si"}, {"substrate": "SrTiO3"}]])
def test_close_values_under_different_conditions_are_still_kept_apart(conditions):
    cell = build_cell([lit(i, v, **c) for i, (v, c) in enumerate(zip((20.0, 20.5), conditions), 1)],
                      REG.get("band_gap"), "", ["measured"])
    assert (cell.status, cell.value) == ("varies", None)


def volt(i, value, agent="reader", **conditions):
    return Claim(id=i, subject="x", property="average_voltage", value=value,
                 tier="measured" if agent == "reader" else "computed",
                 method="literature" if agent == "reader" else "PBE+U", source_id="s",
                 verified=True, agent=agent, conditions=conditions)


def test_a_paper_voltage_without_its_reference_cannot_replace_the_database_value():
    entry, tiers = REG.get("average_voltage"), ["measured", "computed"]
    cell = build_cell([volt(1, 3.5, "code"), volt(2, 1.2)], entry, "", tiers)
    assert (cell.value, cell.method, cell.set_aside) == (3.5, "PBE+U", [2])
    stated = build_cell([volt(1, 3.5, "code"), volt(2, 3.4, voltage_reference="Li/Li+")],
                        entry, "", tiers)
    assert (stated.value, stated.method) == (3.4, "literature")


def test_nothing_that_separates_means_no_ranking():
    m = {n: {"k": ok(5)} for n in "abc"}
    assert [s.rank for s in score(m, plan(soft("k")), ["computed"])] == [None] * 3


def test_equal_results_share_a_rank():
    m = {"a": {"k": ok(9)}, "b": {"k": ok(9)}, "c": {"k": ok(1)}}
    assert [(s.id, s.rank) for s in score(m, plan(soft("k")), ["computed"])] == [
        ("a", 1), ("b", 1), ("c", 3)]


def test_secondary_criteria_alone_do_not_rank_a_request_that_asks_for_more():
    p = plan(soft("seebeck"), soft("literature_support"))
    gone = Cell(status="missing")
    m = {"a": {"seebeck": gone, "literature_support": ok(3)},
         "b": {"seebeck": gone, "literature_support": ok(0)}}
    assert [s.rank for s in score(m, p, ["computed"])] == [None, None]
    only = plan(soft("literature_support"))
    assert [s.rank for s in score(m, only, ["computed"])] == [1, 2]


def test_the_blocklist_applies_without_a_toxicity_criterion():
    cfg = config_mod.load(CONFIG_DIR)
    no_criterion = plan()
    assert db_screen.element_violation(["Ac", "O"], no_criterion, cfg)
    accepted = plan(accepted_toxic_elements=["Cd", "Te"])
    assert not db_screen.element_violation(["Cd", "Te"], accepted, cfg)
    assert db_screen.element_violation(["Ac", "O"], accepted, cfg)       # still blocked
    assert "exclude_elements" in db_screen.build_query(no_criterion, REG, cfg)[1][0]


def test_only_blocklisted_elements_can_be_accepted():
    p = finalized(scope={"description": "x", "material_class": "crystalline_inorganic",
                         "accepted_toxic_elements": ["Cd", "Fe"]})
    assert p.scope.accepted_toxic_elements == ["Cd"]


@pytest.mark.parametrize("request_text,application,kept", [
    ("thin film oxide dielectrics with a wide band gap", "gate dielectric", False),
    ("oxides for a DRAM capacitor", "DRAM capacitor", True),
    ("electrolytes for phones", "smartphone battery", True)])
def test_an_application_the_request_never_states_is_removed(request_text, application, kept):
    p = finalize(PlanDraft(**plan_draft(anchors={"function": "dielectric",
                                                 "application": application})),
                 REG, config_mod.load(CONFIG_DIR), request_text)
    assert (p.anchors.application == application) is kept
    assert any("Removed the application" in n for n in p.sorting_notes) is not kept


def test_no_application_means_a_note_and_a_function_level_context():
    p = finalize(PlanDraft(**plan_draft()), REG, config_mod.load(CONFIG_DIR),
                 "oxide dielectrics for thin films")
    assert p.anchors.application is None
    assert p.search_context == "oxide dielectric thin film"
    assert any("none is assumed" in n for n in p.sorting_notes)


def test_seed_materials_must_be_named_in_the_request():
    p = finalize(PlanDraft(**plan_draft(anchors={"seed_materials": ["HfO2", "TiO2"]})), REG,
                 config_mod.load(CONFIG_DIR), "something like HfO2 but with a larger gap")
    assert p.anchors.seed_materials == ["HfO2"]


def test_a_drafted_property_no_criterion_uses_is_reported():
    plan = finalized(adhoc_properties=[{"name": "degradation_half_life", "definition": "d",
                                        "unit": "min", "synonyms": ["half-life"]}],
                     criteria=[{"property": "literature_support", "kind": "soft",
                                "direction": "max", "weight": 1}])
    added = [c for c in plan.criteria if c.property == "degradation_half_life"]
    assert added and added[0].kind == "soft" and not added[0].weight
    assert any("used by no criterion" in n for n in plan.sorting_notes)


def test_a_vague_wish_made_hard_still_gives_something_to_rank():
    draft = PlanDraft(**plan_draft(criteria=[
        {"property": "average_voltage", "kind": "hard", "op": ">=", "value": 3.5},
        {"property": "max_volume_change", "kind": "hard", "op": "<=", "value": 0.1},
        {"property": "literature_support", "kind": "soft", "direction": "max", "weight": 1}]))
    plan = finalize(draft, REG, config_mod.load(CONFIG_DIR),
                    "Cathodes above 3.5 V with a small volume change.")
    soft = [c for c in plan.criteria if c.kind == "soft" and c.weight]
    assert any(c.property == "max_volume_change" and c.direction == "min" for c in soft)
    assert not any(c.property == "average_voltage" and c.kind == "soft" for c in plan.criteria)


def test_surrogates_are_removed_from_extracted_text():
    from triage.literature import text as t
    assert t._SURROGATE.sub("", "x\ud835y") == "xy"


def test_a_very_large_permittivity_with_no_frequency_stated_is_held():
    """921 for an HZO film, frequency not stated: shown, not scored, until a person checks it.
    A large value whose frequency is stated and in range still counts."""
    entry = REG.get("dielectric_constant").model_copy(update={"required_to_replace": []})
    tiers = ["measured", "computed"]
    cell = build_cell([lit(2, 921)], entry, None, tiers)
    assert cell.status == "missing" and cell.set_aside == [2]
    assert any("921 with no frequency stated" in n for n in cell.notes)
    cell = build_cell([lit(3, 1500, frequency="1 MHz")], entry, None, tiers)
    assert (cell.status, cell.value) == ("ok", 1500)
    cell = build_cell([lit(4, 25)], entry, None, tiers)          # ordinary values: unaffected
    assert (cell.status, cell.value) == ("ok", 25)


def test_a_huge_dfpt_permittivity_from_a_database_is_held():
    """TaAgO3 at 1501 from DFPT: the ionic term diverges near a soft mode, so it is shown but
    not scored. An ordinary DFPT value still counts."""
    entry = REG.get("dielectric_constant").model_copy(update={"required_to_replace": []})
    db = lambda i, v, method="DFPT": Claim(id=i, subject="x", property="dielectric_constant",
                                           value=v, tier="computed", method=method,
                                           source_id="mp", verified=True, agent="code")
    tiers = ["measured", "computed"]
    cell = build_cell([db(1, 1501.07)], entry, None, tiers)
    assert cell.status == "missing" and cell.set_aside == [1]
    assert any("1501.07 from DFPT is above 200" in n for n in cell.notes)
    cell = build_cell([db(2, 890.0, "DFPT (OptB88vdW)")], entry, None, tiers)
    assert cell.set_aside == [2]
    cell = build_cell([db(3, 21.3)], entry, None, tiers)
    assert (cell.status, cell.value) == ("ok", 21.3)


def test_hzo_names_the_hafnium_zirconium_oxide_candidate():
    from triage.graph.relations import node_of
    r = Resolver.load(CONFIG_DIR)
    assert r.resolve("HZO").key == r.resolve("Hf0.5Zr0.5O2").key == "Hf0.5Zr0.5O2"
    assert node_of(r, "hzo") == "Hf0.5Zr0.5O2"


def test_a_request_for_ald_is_met_by_thermal_ald_but_not_the_other_way():
    from triage.graph.conditions import ConditionValues
    from triage.graph.matrix import same_condition
    v = ConditionValues.load(CONFIG_DIR)
    assert same_condition("ALD", "thermal ALD", "deposition_method", v)
    assert same_condition("atomic layer deposition", "plasma-enhanced ALD", "deposition_method", v)
    assert not same_condition("PEALD", "ALD", "deposition_method", v)
    assert not same_condition("ALD", "sputtering", "deposition_method", v)
    assert same_condition("ALD", "thermal ALD", "method", v)        # as plans usually write it
    assert same_condition("ALD", "atomic layer deposition", "method", v)


def test_hull_distance_is_a_limit_not_a_ranking_unless_the_request_ranks_on_stability():
    """The perovskite run ranked 20% on hull distance: every stable form scores 0, so 195 tied.
    When the plan is made it becomes a limit (or a small weight), unless the request asks for the
    most stable."""
    from triage.planner.plan import Criterion
    from triage.planner.planner import DEMOTED_WEIGHT, limit_ties
    hard = Criterion(property="energy_above_hull", kind="hard", op="<=", value=0.05)
    hull = Criterion(property="energy_above_hull", kind="soft", direction="min", weight=0.2)
    gap = Criterion(property="band_gap", kind="soft", direction="max", weight=0.8)
    out, notes = limit_ties([hard, hull, gap], REG, "stable oxides with a wide band gap")
    assert out[1].weight == 0 and "stays a hard limit" in notes[0]
    out, _ = limit_ties([hull, gap], REG, "stable oxides with a wide band gap")
    assert out[0].weight == DEMOTED_WEIGHT                  # no limit on it: a small weight
    out, _ = limit_ties([hard, hull], REG, "stable oxides")
    assert out[1].weight == DEMOTED_WEIGHT                  # nothing else to rank on
    out, notes = limit_ties([hard, hull, gap], REG, "the most stable wide-gap oxides")
    assert out[1].weight == 0.2 and notes == []             # asked for: kept
    out, _ = limit_ties([hard, hull, gap], REG, "wide-gap oxides ranked by stability")
    assert out[1].weight == 0.2
