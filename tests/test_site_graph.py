"""The site-level graph: a later run starts from what earlier runs verified."""
import json

from fakes import CONFIG_DIR, make_run, plan_draft

from triage.evaluation import check_snippets
from triage.graph.store import EvidenceStore
from triage.orchestrator.run import replay

REQUEST = "wide band gap stable non-toxic high-k oxides"


def test_a_second_run_imports_earlier_evidence_and_replays(tmp_path):
    first = make_run(tmp_path / "a")
    first.prepare(REQUEST)
    first.execute()
    second = make_run(tmp_path / "b")
    # the second run finds no papers itself, so only the site graph can supply the value
    second.config.site.budgets.max_papers_per_candidate = 0
    second.prepare(REQUEST)
    second.execute()
    # The paper's values come back from the site graph: checked again from the cached reading
    # (2026-12-05), or imported as they were stored when no reading is cached.
    def reused(run):
        store = EvidenceStore(run.ws.path("evidence.sqlite"))
        out = [c for c in store.claims() if c.method == "literature"]
        store.close()
        return out
    assert reused(second), "the second run should reuse the first run's verified values"
    assert "checked again from their cached readings" in second.ws.path(
        "report_audit.md").read_text()
    assert check_snippets(second.ws.dir) == []
    same, again = replay(second.ws.dir, CONFIG_DIR)
    assert same
    assert [c.value for c in reused(again)] == [c.value for c in reused(second)], \
        "the replay should reuse the same earlier values as the run it replays"
    assert check_snippets(again.ws.dir) == []
    assert json.loads(second.ws.path("site_imported.json").read_text())


def test_an_imported_value_is_skipped_when_this_run_holds_a_different_text(tmp_path):
    """Found by the core gate: an earlier run read a paper's full text, this run only its
    abstract under the same file name; the reused value then cited a quote not in the text."""
    from triage.graph.site_graph import import_claims
    from triage.graph.store import Source
    run_dir, texts = tmp_path / "run", tmp_path / "site_texts"
    (run_dir / "texts").mkdir(parents=True)
    texts.mkdir()
    (run_dir / "texts" / "p.txt").write_text("Abstract only: ZnO films for UV sensors.")
    (texts / "p.txt").write_text("Full text. ZnO, with its wide direct bandgap (~ 3.37 eV), absorbs UV.")
    store = EvidenceStore(run_dir / "evidence.sqlite")
    src = Source(id="doi:10/x", kind="paper", title="t", url="https://doi.org/10/x", doi="10/x",
                 text_path="texts/p.txt", coverage="abstract_only")
    store.add_source(src)
    full = src.model_copy(update={"coverage": "passages"}).model_dump()
    claim = {"subject": "ZnO", "property": "band_gap", "value": 3.37, "unit": "eV",
             "tier": "measured", "method": "literature", "source_id": "doi:10/x",
             "snippet": "ZnO, with its wide direct bandgap (~ 3.37 eV)", "verified": True,
             "agent": "reader", "conditions": {}}
    assert import_claims(store, [{"source": full, "claim": claim, "run_id": "earlier"}],
                         set(), run_dir, texts) == 0
    assert store.claims() == []
    store.close()


def test_a_verified_value_is_kept_when_a_new_reading_of_the_paper_misses_it(tmp_path):
    """The multi-hop rerun: the paper was read again, the reader gave one value of two, and the
    one verified the night before was ignored."""
    from triage.graph.site_graph import import_claims
    from triage.graph.store import Claim, Source
    (tmp_path / "texts").mkdir()
    text = "ZrO2 has k = 25.9 (monoclinic), k = 55.8 (tetragonal), and k = 99.0 (a misprint)."
    (tmp_path / "texts" / "p.txt").write_text(text)
    store = EvidenceStore(tmp_path / "evidence.sqlite")
    src = Source(id="doi:10/x", kind="paper", title="t", url="https://doi.org/10/x", doi="10/x",
                 text_path="texts/p.txt", coverage="full_text")
    store.add_source(src)

    def claim(value, prop="dielectric_constant", snippet=text):
        return dict(subject="ZrO2", property=prop, value=value, unit="", tier="computed",
                    method="literature", source_id="doi:10/x", snippet=snippet, verified=True,
                    agent="reader", conditions={})
    store.add_claim(Claim(**claim(25.9)))
    store.drop("ZrO2", "doi:10/x", "rejected by this run",
               {"property": "dielectric_constant", "value": 99.0})
    rows = [{"source": src.model_dump(), "claim": c, "run_id": "earlier"} for c in (
        claim(25.9), claim(55.8), claim(99.0), claim(77.0, snippet="not in the text at all"),
        claim(True, "relation:stabilizes"))]
    assert import_claims(store, rows, {"10/x"}, tmp_path) == 1
    assert sorted(c.value for c in store.claims()) == [25.9, 55.8]
    store.close()


def test_an_earlier_quote_split_by_a_page_number_still_counts(tmp_path):
    from triage.graph.site_graph import _quotes
    path = tmp_path / "p.txt"
    path.write_text("a value which is as high as that obtained\n11\nfor the cubic phase, 44.4.")
    assert _quotes(path, "as high as that obtained for the cubic phase, 44.4")
    assert not _quotes(path, "as high as that obtained for the cubic phase, 55.8")
