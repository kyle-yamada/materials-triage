"""The gate's own checks must catch bad output, even if the code that builds it regresses."""
import json

from fakes import claim, make_run, plan_draft

from triage.evaluation import check_comparable, check_ranking_basis
from triage.graph.store import Claim, EvidenceStore, Source


def finished_run(tmp_path):
    run = make_run(tmp_path, plan=plan_draft(suggested_materials=[], criteria=[
        {"property": "dielectric_constant", "kind": "soft", "direction": "max", "weight": 1}]),
        claims=[])
    run.prepare("synthetic request")
    run.execute()
    return run


def edit(run, name, change):
    data = json.loads(run.ws.path(name).read_text())
    change(data)
    run.ws.write_json(name, data)


def test_merged_unlike_values_are_caught(tmp_path):
    run = finished_run(tmp_path)
    assert check_comparable(run, run.ws.dir) == []
    store = EvidenceStore(run.ws.dir / "evidence.sqlite")
    store.add_source(Source(id="doi:x", kind="paper"))
    ids = [store.add_claim(Claim(subject="HfO2", property="dielectric_constant", value=v,
                                 tier="measured", method="literature", source_id="doi:x",
                                 snippet="one sentence with both values", verified=True,
                                 agent="reader")) for v in (10, 20)]
    store.close()
    edit(run, "matrix.json", lambda m: m["HfO2"]["dielectric_constant"].update(
        value=15, method="literature", claim_ids=ids))
    problems = " | ".join(check_comparable(run, run.ws.dir))
    assert "one passage" in problems and "replaced a database value" in problems


def test_a_rank_without_a_basis_is_caught(tmp_path):
    run = finished_run(tmp_path)
    assert check_ranking_basis(run, run.ws.dir) == []

    def blank(m):
        for row in m.values():
            row["dielectric_constant"].update(value=None, status="missing")

    edit(run, "matrix.json", blank)
    edit(run, "ranking.json", lambda r: r[0].update(rank=1))
    assert check_ranking_basis(run, run.ws.dir)


def test_a_run_with_failed_model_calls_cannot_pass(tmp_path):
    from fakes import CONFIG_DIR, FakeProvider

    from triage.evaluation import evaluate, load_queries
    from triage.llm.base import LLMError

    class OutOfQuota(FakeProvider):
        def complete(self, role, system, user, schema):
            if role in ("reader", "scope_checker"):
                raise LLMError(f"{role}: HTTP 429: quota (synthetic)")
            return super().complete(role, system, user, schema)

    spec = next(s for s in load_queries() if s["id"] == "pi_oxide_dielectric")
    run = make_run(tmp_path, provider=OutOfQuota())
    failures, _ = evaluate({**spec, "expect": {}}, run, CONFIG_DIR)
    assert any("incomplete run" in f for f in failures), failures
    assert "This run is incomplete" in run.ws.path("report_pi.md").read_text()


def test_evidence_counts_follow_each_paper_value(tmp_path):
    from triage.evaluation import evidence_counts
    run = finished_run(tmp_path)
    counts = evidence_counts(run.ws.dir)
    dropped = sum(counts["dropped"].values())
    assert counts["values found"] == (counts["attached to a shown candidate"]
                                      + counts["kept aside"] + dropped)
    assert counts["papers"] >= 1


def test_a_scope_verdict_with_a_shortened_id_lands_only_on_the_material_it_names():
    """The perovskite run: the model wrote "#14" for "Ag2B8O13 [#14]", a space group several
    listed forms share, and the cut was lost. It counts when its reason singles out one form,
    and is dropped when it could mean either."""
    from triage.screen.scope_check import match_id
    ids = ["Ag2B8O13 [#14]", "Al(PO3)3 [#14]", "Ba3(PO4)2 [#14]", "SrHfO3 [#62]",
           "Ba2FeMoO6 [#225]", "Sr2MgWO6 [#225]"]
    assert match_id("#14", "Ag2B8O13 is a borate, not a perovskite.", ids) == "Ag2B8O13 [#14]"
    assert match_id("#14", "Aluminum metaphosphate, not a perovskite.", ids) == "Al(PO3)3 [#14]"
    assert match_id("#14", "Barium phosphate, not a perovskite.", ids) == "Ba3(PO4)2 [#14]"
    assert match_id("#14", "A phosphate, not a perovskite.", ids) is None      # Al or Ba
    assert match_id("#225", "Double perovskite, not ABO3-like.", ids) is None
    assert match_id("#62", "Wrong structure.", ids) == "SrHfO3 [#62]"          # only one #62
    assert match_id("SrHfO3", "Wrong structure.", ids) == "SrHfO3 [#62]"
    assert match_id("TiO2", "Wrong structure.", ids) is None                   # not listed
