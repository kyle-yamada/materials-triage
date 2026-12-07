"""A database-led plan whose ranking weight sits mostly on properties the screen cannot rank on
becomes hybrid, so papers propose candidates too."""
from fakes import CONFIG_DIR, plan_draft

from triage import config as config_mod
from triage.planner.plan import PlanDraft
from triage.planner.planner import finalize
from triage.registry import Registry

REG = Registry.load(CONFIG_DIR, ["registry/catalog.yaml"])
REQUEST = ("stable oxides for thin films with a high breakdown field (at least 5 MV/cm) and a "
           "wide band gap")


def plan(criteria, **kw):
    return finalize(PlanDraft(**plan_draft(criteria=criteria, **kw)), REG,
                    config_mod.load(CONFIG_DIR), REQUEST)


HULL = {"property": "energy_above_hull", "kind": "hard", "op": "<=", "value": 0.05}


def soft(prop, weight):
    return {"property": prop, "kind": "soft", "direction": "max", "weight": weight}


def test_mostly_paper_weight_makes_a_database_plan_hybrid():
    p = plan([HULL, soft("breakdown_field", 0.6), soft("band_gap", 0.4)])
    assert p.candidate_mode == "hybrid"
    assert any("breakdown_field" in n and "hybrid" in n for n in p.sorting_notes)


def test_mostly_database_weight_stays_database_led():
    p = plan([HULL, soft("breakdown_field", 0.4), soft("band_gap", 0.6)])
    assert p.candidate_mode == "db_seeded"
    assert not any("hybrid" in n for n in p.sorting_notes)


def test_a_field_of_another_database_is_not_seen_by_the_screen():
    # Seebeck coefficients come from JARVIS, fetched only for shortlisted candidates.
    p = plan([HULL, soft("seebeck_n_type", 0.7), soft("band_gap", 0.3)])
    assert p.candidate_mode == "hybrid"


def test_secondary_criteria_count_on_neither_side():
    # Paper count alone must not switch the mode: it is not a main criterion.
    p = plan([HULL, soft("literature_support", 0.9), soft("band_gap", 0.1)])
    assert p.candidate_mode == "db_seeded"


def test_no_stated_preference_stays_database_led():
    # The default "order by literature support" preference is added after routing.
    p = plan([HULL])
    assert p.candidate_mode == "db_seeded"


def test_other_modes_are_left_alone():
    p = plan([soft("breakdown_field", 1.0)], candidate_mode="literature_seeded")
    assert p.candidate_mode == "literature_seeded"


def test_a_must_the_screen_cannot_check_makes_it_hybrid():
    # A hard limit on a paper-only property becomes a low-weight required preference, so the
    # weight rule alone would not switch.
    p = plan([HULL, {"property": "breakdown_field", "kind": "hard", "op": ">=", "value": 5},
              soft("band_gap", 0.85)])
    must = next(c for c in p.criteria if c.property == "breakdown_field")
    assert must.required and must.kind == "soft"
    assert p.candidate_mode == "hybrid"
    assert any("required limit" in n for n in p.sorting_notes)


def test_without_a_search_context_it_stays_database_led_and_says_why():
    p = plan([HULL, soft("breakdown_field", 0.6), soft("band_gap", 0.4)], anchors={})
    assert p.search_context == ""
    assert p.candidate_mode == "db_seeded"
    assert any(n.startswith("Kept database-led") and "no context" in n for n in p.sorting_notes)


class EditLLM:
    def __init__(self, criteria):
        self.criteria = criteria

    def complete(self, role, system, user, schema):
        return schema(criteria=self.criteria, summary="moved weight to breakdown field")


def test_an_edit_that_moves_weight_off_the_screen_makes_it_hybrid_and_needs_a_new_run():
    from triage.planner.edit import edit_plan
    before = plan([HULL, soft("breakdown_field", 0.2), soft("band_gap", 0.8)])
    assert before.candidate_mode == "db_seeded"
    after = [HULL, soft("breakdown_field", 0.8), soft("band_gap", 0.2)]
    result = edit_plan(EditLLM(after), before, REG, "weight breakdown field more", REQUEST)
    assert result.plan.candidate_mode == "hybrid"
    assert "+candidate mode: hybrid" in result.diff
    assert not result.rescorable and any("candidate mode changed" in r for r in result.reasons)


def test_an_edit_that_keeps_the_mode_does_not_show_it():
    from triage.planner.edit import edit_plan
    before = plan([HULL, soft("breakdown_field", 0.2), soft("band_gap", 0.8)])
    after = [HULL, soft("breakdown_field", 0.3), soft("band_gap", 0.7)]
    result = edit_plan(EditLLM(after), before, REG, "a bit more breakdown field", REQUEST)
    assert result.plan.candidate_mode == "db_seeded" and "candidate mode" not in result.diff


def test_a_hand_edited_database_plan_is_kept_with_a_note(tmp_path):
    from fakes import FakeProvider, make_run
    draft = plan_draft(criteria=[HULL, soft("breakdown_field", 0.6), soft("band_gap", 0.4)])
    run = make_run(tmp_path, provider=FakeProvider(plan=draft))
    p = run.prepare(REQUEST)
    assert p.candidate_mode == "hybrid"
    run.save_plan(p.model_copy(update={"candidate_mode": "db_seeded"}))   # the scientist's choice
    run.execute()
    assert run.ws.read_json("status.json")["state"] == "done"
    audit = run.ws.path("report_audit.md").read_text()
    assert "Kept database-led as the plan states" in audit
    # Database-seeded plans with a search context also read the landscape (design note §4).
    assert any("landscape" in x for x in run.ws.path("events.jsonl").read_text().splitlines())
