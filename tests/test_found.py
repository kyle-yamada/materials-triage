"""Materials that papers give a verified value join the evaluation (design note section 4)."""
import json

import fakes
from fakes import claim, make_run, plan_draft

from triage.literature.search import Paper
from triage.orchestrator.pool import FOUND

CORUNDUM = "Invented: corundum showed a dielectric constant of 9.5 in this test line."
TANTALA = "Invented: Ta2O5 films reached a dielectric constant of 25.0 in this test line."
CLAIMS = [claim(),
          claim(material_name="corundum", value=9.5, snippet=CORUNDUM),
          claim(material_name="Ta2O5", value=25.0, snippet=TANTALA)]
SOFT_K = {"property": "dielectric_constant", "kind": "soft", "direction": "max", "weight": 0.5}


def run_with(tmp_path, mode):
    base = plan_draft()
    plan = plan_draft(candidate_mode=mode, suggested_materials=[],
                      criteria=[c for c in base["criteria"] if c["kind"] == "hard"
                                and c["property"] != "dielectric_constant"] + [SOFT_K])
    original = fakes.FULL_TEXT
    fakes.FULL_TEXT = original.replace("<body>", f"<body><p>{CORUNDUM}</p><p>{TANTALA}</p>")
    try:
        run = make_run(tmp_path, plan=plan, claims=CLAIMS)
        run.config.top_n = 1                                 # a shortlist of one
        run.prepare("Synthetic request about oxide dielectrics for thin films.")
        run.execute()
    finally:
        fakes.FULL_TEXT = original
    return run, json.loads(run.ws.path("candidates.json").read_text())


def test_a_screened_material_outside_the_shortlist_joins_with_its_value(tmp_path):
    run, shown = run_with(tmp_path, "db_seeded")
    found = [k for k, v in shown.items() if FOUND in v["origins"]]
    assert any(k.startswith("Al2O3") for k in found), shown
    # a database-led plan admits only screened materials
    assert not any(k.startswith("Ta2O5") for k in shown)
    attempts = run.ws.path("report_audit.md").read_text()
    assert "not searched for itself" in attempts


def test_a_literature_led_plan_admits_new_materials_with_values(tmp_path):
    _, shown = run_with(tmp_path, "hybrid")
    assert any(k.startswith("Ta2O5") and FOUND in v["origins"] for k, v in shown.items()), shown


def test_papers_with_open_text_come_first_among_similar_ones(tmp_path):
    run = make_run(tmp_path)
    run.prepare("synthetic")
    from triage.literature.pipeline import LiteratureStep
    step = LiteratureStep.__new__(LiteratureStep)
    step.config, step.read_dois = run.config, set()
    closed = [Paper(doi=f"10.1/c{i}", title=f"closed {i}") for i in range(3)]
    open_ = Paper(doi="10.1/o", title="open", oa_urls=["https://arxiv.org/pdf/x"])
    elsewhere = Paper(doi="10.1/e", title="elsewhere", oa_urls=["https://not-allowed.example/x"])
    assert step._readable(open_) and not step._readable(elsewhere)
    step._source = lambda name, q: [*closed, elsewhere, open_]
    papers, _, _ = step._search(["q"], "", 2)
    assert papers[0].doi == "10.1/o"


DOPED = "Invented: Y-doped HfO2 films reached a dielectric constant of 30.0 in this test line."


def test_a_seed_is_a_reference_and_its_variants_join_from_papers(tmp_path):
    base = plan_draft()
    plan = plan_draft(candidate_mode="hybrid", suggested_materials=[],
                      anchors={"function": "dielectric", "form": "thin film",
                               "seed_materials": ["HfO2"]},
                      criteria=[c for c in base["criteria"] if c["kind"] == "hard"
                                and c["property"] != "dielectric_constant"] + [SOFT_K])
    original = fakes.FULL_TEXT
    fakes.FULL_TEXT = original.replace("<body>", f"<body><p>{DOPED}</p>")
    try:
        run = make_run(tmp_path, plan=plan, claims=[
            claim(), claim(material_name="Y-doped HfO2", value=30.0, snippet=DOPED)])
        run.prepare("Something like HfO2 for thin-film dielectrics.")
        run.execute()
    finally:
        fakes.FULL_TEXT = original
    shown = json.loads(run.ws.path("candidates.json").read_text())
    from triage.orchestrator.pool import SEED_REF, SEED_VARIANT
    assert any(SEED_REF in v["origins"] for v in shown.values()), shown
    assert any(k == "y-doped hfo2" and SEED_VARIANT in v["origins"] for k, v in shown.items()), shown
    assert "variants of the seed materials" in run.ws.path("report_audit.md").read_text()
