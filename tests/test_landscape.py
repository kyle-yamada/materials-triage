"""The literature landscape. SYNTHETIC reviews: every statement below is invented."""
import json
import re

import fakes
import httpx
import pytest
from fakes import CONFIG_DIR, FakeProvider, make_run, mp_doc, plan_draft

from triage.evaluation import check_snippets
from triage.graph.entities import Resolver
from triage.graph.store import EvidenceStore
from triage.literature.landscape import Finding, attach_context, brief, check_finding
from triage.llm.base import LLMError, Usage
from triage.orchestrator.run import replay

RES = Resolver.load(CONFIG_DIR)
EST = "In this invented review, HfO2 is the established material for the synthetic gate dielectric."
GONE = "In this invented review, TiO2 was abandoned because of a made-up leakage problem."
FOM = "In this invented review, interface trap density is a key figure of merit for devices."
NEW = "This invented recent paper calls LaAlO3 an emerging candidate for the synthetic use."
REVIEW_TEXT = "<html><body><p>" + "</p><p>".join([EST, GONE, FOM, NEW]) + "</p><p>" \
    + "Synthetic filler text. " * 800 + "</p></body></html>"
REQUEST = "oxide dielectrics for thin films"


def findings():
    def role(name, kind, snippet, **kw):
        return {"kind": "role", "material_name": name, "role": kind, "snippet": snippet, **kw}
    return [role("HfO2", "established", EST, reason="made-up reason",
                 context="gate oxide dielectric thin film"),
            role("TiO2", "abandoned", GONE),
            role("LaAlO3", "emerging", NEW),
            {"kind": "figure_of_merit", "figure": "interface trap density", "snippet": FOM},
            role("ZrO2", "established", EST),                  # passage does not name it
            role("HfO2", "established", "An invented sentence that is not in the text at all."),
            role("the film", "frontier", EST)]                 # generic


class LandscapeProvider(FakeProvider):
    refuse: tuple = ()           # materials the fake second check rejects
    wrong_setting: tuple = ()
    silent: tuple = ()           # materials the fake check returns no verdict for

    def complete(self, role, system, user, schema):
        if schema.__name__ == "RoleVerdicts":
            self.calls.append(("role_check", user))
            verdicts = []
            for index, name in re.findall(r'<item index="(\d+)">\nmaterial: (.+)\n', user):
                if name in self.silent:
                    continue
                verdicts.append({"index": int(index), "setting": f"setting of {name}",
                                 "passage_supports_role": name not in self.refuse,
                                 "fits_question": name not in self.wrong_setting,
                                 "reason": "synthetic verdict"})
            return schema.model_validate({"verdicts": verdicts}), Usage()
        if schema.__name__ == "Findings":
            self.calls.append(("review_reader", user))
            return schema.model_validate({"findings": findings()}), Usage()
        return super().complete(role, system, user, schema)


def web(request):
    q = dict(request.url.params)
    if request.url.host == "api.openalex.org" and "type:review" in q.get("filter", ""):
        return httpx.Response(200, json={"results": [
            {"id": "https://openalex.org/W1", "doi": "https://doi.org/10.0000/review.1",
             "title": "Synthetic review of oxide dielectric thin films", "publication_year": 2020, "cited_by_count": 100,
             "best_oa_location": {"pdf_url": "https://arxiv.org/abs/review"}}]})
    if request.url.host == "api.openalex.org" and "cites:W1" in q.get("filter", ""):
        return httpx.Response(200, json={"results": []})
    if request.url.host == "api.openalex.org" and q.get("search", "").startswith('"'):
        count = 1 if "Al2O3" in q["search"] else 500
        return httpx.Response(200, json={"results": [], "meta": {"count": count}})
    if request.url.host == "arxiv.org" and request.url.path == "/abs/review":
        return httpx.Response(200, text=REVIEW_TEXT, headers={"content-type": "text/html"})
    if request.url.host in ("export.arxiv.org", "api.crossref.org", "www.ebi.ac.uk"):
        return httpx.Response(404)
    return fakes_handler(request)


fakes_handler = fakes.handler


def landscape_run(tmp_path, monkeypatch, docs=None, provider_kw=None, use_labels=True,
                  **plan_kw):
    monkeypatch.setattr(fakes, "handler", web)
    if docs:
        monkeypatch.setattr(fakes, "DOCS", docs)
    provider = LandscapeProvider(plan=plan_draft(
        **{"candidate_mode": "hybrid", "suggested_materials": [], **plan_kw}),
        claims=[], out_of_scope=())
    for key, value in (provider_kw or {}).items():
        setattr(provider, key, value)
    run = make_run(tmp_path, provider=provider)
    run.config.site.landscape_use_labels = use_labels
    plan = run.prepare(REQUEST)
    run.execute()
    return run, plan, provider


DOCS = [mp_doc("mp-h", "HfO2", ["Hf", "O"], 0.0, 4.0, e_total=20.0),
        mp_doc("mp-a", "Al2O3", ["Al", "O"], 0.0, 5.8, spg=167),
        mp_doc("mp-t", "TiO2", ["Ti", "O"], 0.0, 3.2, spg=136)]


@pytest.mark.parametrize("change,ok", [
    ({}, True), ({"snippet": "not present anywhere in the synthetic text at all"}, False),
    ({"material_name": "ZrO2"}, False), ({"material_name": "the film"}, False),
    ({"role": None}, False)])
def test_a_role_finding_must_be_quoted_and_name_its_material(change, ok):
    f = Finding(**{**findings()[0], **change})
    _, reason = check_finding(f, "Intro. " + EST, RES)
    assert (reason is None) is ok, reason


def test_figure_of_merit_must_be_mentioned_by_the_passage():
    ok = Finding(kind="figure_of_merit", figure="interface trap density", snippet=FOM)
    assert check_finding(ok, FOM, RES)[1] is None
    bad = ok.model_copy(update={"figure": "breakdown voltage"})
    assert check_finding(bad, FOM, RES)[1]


def test_contexts_link_only_when_the_source_says_more_than_the_anchor(tmp_path):
    store = EvidenceStore(tmp_path / "e.sqlite")
    base, _ = attach_context(store, "oxide dielectric", None)
    narrow, _ = attach_context(store, "oxide dielectric", "gate oxide dielectric")
    other, _ = attach_context(store, "oxide dielectric", "optical coatings")
    same, _ = attach_context(store, "oxide dielectric", "oxide dielectrics")
    links = [tuple(r) for r in store.db.execute(
        "select from_entity, type, to_entity from relation")]
    assert same == base and links == [(narrow, "part_of", base)]
    assert other != base


def test_landscape_roles_brief_labels_and_candidates(tmp_path, monkeypatch):
    run, plan, provider = landscape_run(tmp_path, monkeypatch, docs=DOCS)
    assert plan.search_context == "oxide dielectric thin film"
    store = EvidenceStore(run.ws.dir / "evidence.sqlite")
    roles = {(c.subject, c.property) for c in store.claims() if c.agent == "review_reader"}
    assert ("HfO2", "landscape:established") in roles and ("TiO2", "landscape:abandoned") in roles
    assert ("LaAlO3", "landscape:emerging") in roles
    assert not any(s == "ZrO2" for s, _ in roles)
    edges = {r[0] for r in store.db.execute("select type from relation")}
    assert {"established_for", "abandoned_for", "emerging_for", "figure_of_merit", "part_of"} <= edges
    assert all(c.tier == "inferred" for c in store.claims() if c.agent == "review_reader")
    reasons = " ".join(d["reason"] for d in store.dropped())
    assert "does not name the material" in reasons and "not found in the cached source text" in reasons
    store.close()
    shown = json.loads(run.ws.path("candidates.json").read_text())
    by_formula = {c["formula"]: c for c in shown.values()}
    assert by_formula["HfO2"]["roles"] == ["established"] and "landscape" in by_formula["HfO2"]["origins"]
    # a database candidate the landscape never reached, with almost no mentions
    assert by_formula["Al2O3"]["exploration"].startswith("unexplored")
    # an abandoned material is shown with that role but is not a landscape suggestion
    if "TiO2" in by_formula:
        assert "landscape" not in by_formula["TiO2"]["origins"]
    audit = run.ws.path("report_audit.md").read_text()
    section = audit.split("## Literature landscape")[1].split("\n## ")[0]
    assert "**figures of merit**" in section and "interface trap density" in section
    assert "10.0000/review.1" in section
    assert check_snippets(run.ws.dir) == []
    assert replay(run.ws.dir, CONFIG_DIR)[0]


def test_every_brief_line_traces_to_stored_claims(tmp_path, monkeypatch):
    run, _, _ = landscape_run(tmp_path, monkeypatch, docs=DOCS)
    data = json.loads(run.ws.path("landscape.json").read_text())
    store = EvidenceStore(run.ws.dir / "evidence.sqlite")
    ids = {c.id for c in store.claims() if c.agent == "review_reader"}
    lines = [i for s in data["sections"] for i in s["items"]]
    assert lines and all(i["claims"] and set(i["claims"]) <= ids and i["dois"] for i in lines)


def test_landscape_roles_never_count_toward_scores_or_evidence(tmp_path, monkeypatch):
    run, _, _ = landscape_run(tmp_path, monkeypatch, docs=[], candidate_mode="literature_seeded")
    ranking = json.loads(run.ws.path("ranking.json").read_text())
    assert all(not s["parts"] or "literature_support" in s["parts"] for s in ranking)
    audit = run.ws.path("report_audit.md").read_text()
    assert "HfO2" in audit


def test_no_context_means_no_landscape(tmp_path, monkeypatch):
    run, plan, provider = landscape_run(tmp_path, monkeypatch, docs=DOCS,
                                        anchors={"family": "sulfide"})
    assert plan.search_context == ""
    assert not any(r == "review_reader" for r, _ in provider.calls)
    assert "No literature landscape" in run.ws.path("report_audit.md").read_text()


def test_a_failed_review_read_makes_the_run_incomplete(tmp_path, monkeypatch):
    class Broken(LandscapeProvider):
        def complete(self, role, system, user, schema):
            if schema.__name__ == "Findings":
                raise LLMError("synthetic failure")
            return super().complete(role, system, user, schema)

    monkeypatch.setattr(fakes, "handler", web)
    run = make_run(tmp_path, provider=Broken(plan=plan_draft(candidate_mode="hybrid",
                   suggested_materials=[]), claims=[], out_of_scope=()))
    run.prepare(REQUEST)
    run.execute()
    assert json.loads(run.ws.path("incomplete.json").read_text()).get("paper reads")


def test_review_readings_are_reused_across_runs(tmp_path, monkeypatch):
    first = landscape_run(tmp_path, monkeypatch, docs=DOCS)[2]
    second = landscape_run(tmp_path, monkeypatch, docs=DOCS)[2]
    assert sum(r == "review_reader" for r, _ in first.calls) >= 1
    assert sum(r == "review_reader" for r, _ in second.calls) == 0


@pytest.mark.parametrize("kw,why", [({"refuse": ("HfO2",)}, "not confirmed"),
                                    ({"wrong_setting": ("HfO2",)}, "not confirmed"),
                                    ({"silent": ("HfO2",)}, "unchecked")])
def test_a_label_the_second_check_does_not_confirm_is_shown_but_not_used(
        tmp_path, monkeypatch, kw, why):
    run, _, _ = landscape_run(tmp_path, monkeypatch, docs=DOCS, provider_kw=kw)
    data = json.loads(run.ws.path("landscape.json").read_text())
    assert not any(i["name"] == "HfO2" for s in data["sections"] for i in s["items"])
    assert [(r["name"], r["check"]) for r in data["rejected"]] == [("HfO2", why)]
    shown = json.loads(run.ws.path("candidates.json").read_text())
    assert all("landscape" not in c["origins"] for c in shown.values() if c["formula"] == "HfO2")
    store = EvidenceStore(run.ws.dir / "evidence.sqlite")
    edges = [tuple(r) for r in store.db.execute(
        "select from_entity, type from relation where type='established_for'")]
    assert edges == [] and any(c.subject == "HfO2" and c.conditions["check"] == why
                               for c in store.claims() if c.agent == "review_reader")
    store.close()
    audit = run.ws.path("report_audit.md").read_text()
    unconfirmed = audit.split("**Labels not confirmed by the second check (not used):**")[1]
    assert unconfirmed.split("\n\n")[0].strip().startswith(f"- HfO2 as established: {why}")
    assert replay(run.ws.dir, CONFIG_DIR)[0]


def test_the_check_sees_the_question_and_the_surrounding_text(tmp_path, monkeypatch):
    run, _, provider = landscape_run(tmp_path, monkeypatch, docs=DOCS)
    prompt = next(user for role, user in provider.calls if role == "role_check")
    assert prompt.startswith(f"Question: {REQUEST}")
    assert "abandoned because of a made-up leakage problem" in prompt and "text around it" in prompt
    audit = run.ws.path("report_audit.md").read_text()
    assert "setting: setting of HfO2" in audit.split("## Literature landscape")[1]


def test_a_failed_role_check_admits_nothing_and_marks_the_run_incomplete(tmp_path, monkeypatch):
    class Broken(LandscapeProvider):
        def complete(self, role, system, user, schema):
            if schema.__name__ == "RoleVerdicts":
                raise LLMError("synthetic")
            return super().complete(role, system, user, schema)

    monkeypatch.setattr(fakes, "handler", web)
    monkeypatch.setattr(fakes, "DOCS", DOCS)
    run = make_run(tmp_path, provider=Broken(plan=plan_draft(
        candidate_mode="hybrid", suggested_materials=[]), claims=[], out_of_scope=()))
    run.config.site.landscape_use_labels = True
    run.prepare(REQUEST)
    run.execute()
    assert json.loads(run.ws.path("incomplete.json").read_text())["role checks"] == 1
    shown = json.loads(run.ws.path("candidates.json").read_text())
    assert all("landscape" not in c["origins"] for c in shown.values())


# ---- choosing reviews ---------------------------------------------------------
def test_readable_extras_skip_what_is_already_read_and_stop_when_enough(monkeypatch):
    from triage.literature import landscape as module
    from triage.literature.search import Paper
    coverage = {"b": "full_text", "c": "abstract_only", "d": "full_text", "e": "full_text"}
    tried = []

    def fake_fetch(net, paper, email):
        tried.append(paper.doi)
        return "t", coverage[paper.doi], [], ""

    monkeypatch.setattr(module, "fetch_text", fake_fetch)
    papers = [Paper(doi=d, title=d) for d in "abcde"]
    assert [p.doi for p in module.readable_extras(None, papers, {"a"}, 2, "")] == ["b", "d"]
    assert tried == ["b", "c", "d"]
    assert module.readable_extras(None, papers, set(), 0, "") == []


def test_the_number_of_download_attempts_is_bounded(monkeypatch):
    from triage.literature import landscape as module
    from triage.literature.search import Paper
    tried = []
    monkeypatch.setattr(module, "fetch_text",
                        lambda n, p, e: (tried.append(p.doi), ("", "abstract_only", [], ""))[1])
    module.readable_extras(None, [Paper(doi=str(i), title="x") for i in range(60)], set(), 2, "")
    assert len(tried) == 10


def test_the_most_relevant_review_is_read_even_when_only_its_abstract_is_open(tmp_path, monkeypatch):
    closed = {"id": "https://openalex.org/W2", "doi": "https://doi.org/10.0000/review.closed",
              "title": "The key closed review of oxide dielectric thin films", "publication_year": 2020, "cited_by_count": 9000,
              "abstract_inverted_index": {"synthetic": [0]}}

    def with_closed(request):
        q = dict(request.url.params)
        if request.url.host == "api.openalex.org" and q.get("filter") == "type:review":
            return httpx.Response(200, json={"results": [closed]})
        return web(request)                            # the open review stays an extra

    monkeypatch.setattr(fakes, "handler", with_closed)
    run = make_run(tmp_path, provider=LandscapeProvider(plan=plan_draft(
        candidate_mode="hybrid", suggested_materials=[]), claims=[], out_of_scope=()))
    run.config.site.budgets.landscape_reviews = 1
    run.prepare(REQUEST)
    run.execute()
    read = json.loads(run.ws.path("landscape.json").read_text())["read"]
    reviews = {r["title"]: r["coverage"] for r in read if r["kind"] == "review"}
    assert reviews["The key closed review of oxide dielectric thin films"] == "abstract_only"
    assert reviews.get("Synthetic review of oxide dielectric thin films") in ("full_text", "passages")


def test_important_reviews_not_read_in_full_are_listed(tmp_path, monkeypatch):
    closed = {"id": "https://openalex.org/W2", "doi": "https://doi.org/10.0000/review.closed",
              "title": "A much cited closed review of oxide dielectric thin films", "publication_year": 2019,
              "cited_by_count": 9000}

    def with_closed(request):
        q = dict(request.url.params)
        if request.url.host == "api.openalex.org" and q.get("filter") == "type:review":
            base = web(request).json()["results"]
            return httpx.Response(200, json={"results": [closed, *base]})
        return web(request)

    monkeypatch.setattr(fakes, "handler", with_closed)
    run = make_run(tmp_path, provider=LandscapeProvider(plan=plan_draft(
        candidate_mode="hybrid", suggested_materials=[]), claims=[], out_of_scope=()))
    run.prepare(REQUEST)
    run.execute()
    data = json.loads(run.ws.path("landscape.json").read_text())
    assert [r["title"] for r in data["not_read_in_full"]] == ["A much cited closed review of oxide dielectric thin films"]
    reviews = run.ws.path("report_audit.md").read_text().split(
        "**Important reviews not read in full:**")[1].split("\n\n")[0]
    assert "A much cited closed review of oxide dielectric thin films" in reviews


# ---- labels off (the default) ---------------------------------------------------
def test_labels_are_off_by_default():
    from triage import config as config_mod
    assert config_mod.load(CONFIG_DIR).site.landscape_use_labels is False


def test_untrusted_labels_are_only_mentions_and_add_nothing(tmp_path, monkeypatch):
    run, _, _ = landscape_run(tmp_path, monkeypatch, docs=DOCS, use_labels=False)
    data = json.loads(run.ws.path("landscape.json").read_text())
    assert data["labels_used"] is False
    assert [s["title"] for s in data["sections"]] == ["figures of merit"]
    names = {m["name"] for m in data["mentions"]}
    assert {"HfO2", "TiO2", "LaAlO3"} <= names
    store = EvidenceStore(run.ws.dir / "evidence.sqlite")
    types = {r[0] for r in store.db.execute("select type from relation")}
    assert not types & {"established_for", "emerging_for", "frontier_for", "replaced",
                        "abandoned_for"}
    store.close()
    shown = json.loads(run.ws.path("candidates.json").read_text())
    assert all("landscape" not in c["origins"] and not c["roles"] for c in shown.values())
    hf = next((c for c in shown.values() if c["formula"] == "HfO2"), None)
    assert hf is None or hf["exploration"] == ""        # a mentioned material is not "unexplored"
    pi = run.ws.path("report_pi.md").read_text()
    section = run.ws.path("report_audit.md").read_text().split(
        "## Literature landscape")[1].split("\n## ")[0]
    assert "Mentions to review, not conclusions" in section and EST[:60] in section
    for word in ("**established", "**abandoned", "**emerging"):
        assert word not in section
    audit = run.ws.path("report_audit.md").read_text()
    assert "unverified model judgments" in audit and "established \\(" not in pi
    assert replay(run.ws.dir, CONFIG_DIR)[0]


def candidates_and_unsupported(run):
    shown = json.loads(run.ws.path("candidates.json").read_text())
    return shown, run.ws.path("report_audit.md").read_text()


def test_quoted_materials_join_as_mentions_with_no_role(tmp_path, monkeypatch):
    run, _, _ = landscape_run(tmp_path, monkeypatch, docs=DOCS, use_labels=False,
                              provider_kw={"refuse": ("HfO2",)})
    shown, audit = candidates_and_unsupported(run)
    hf = next(c for c in shown.values() if c["formula"] == "HfO2")
    # quoted in a review: it joins whatever the role check said, and carries no role
    assert "mentioned in reviews" in hf["origins"] and hf["roles"] == []
    assert "suggested" not in hf["origins"]          # the model never suggested it
    assert hf["database_form"] and hf["spacegroup"] == 14
    # no property evidence for LaAlO3 here: it is listed, not ranked
    pi = run.ws.path("report_pi.md").read_text()
    audit = run.ws.path("report_audit.md").read_text()
    assert "LaAlO3" in pi.split("Also considered, not ranked")[1]
    unsupported = audit.split("## Not ranked: no property values found")[1].split("\n## ")[0]
    assert "- LaAlO3 (mentioned in reviews): no evidence found" in unsupported   # no labels
    assert "says nothing about its merit" in audit.split("## Literature landscape")[1]
    for word in ("established)", "abandoned)", "emerging)"):
        assert word not in pi and word not in unsupported
    assert replay(run.ws.dir, CONFIG_DIR)[0]


def test_mentions_can_be_switched_off(tmp_path, monkeypatch):
    monkeypatch.setattr(fakes, "handler", web)
    monkeypatch.setattr(fakes, "DOCS", DOCS)
    run = make_run(tmp_path, provider=LandscapeProvider(plan=plan_draft(
        candidate_mode="hybrid", suggested_materials=[]), claims=[], out_of_scope=()))
    run.config.site.landscape_mentions_join = False
    run.prepare(REQUEST)
    run.execute()
    shown = json.loads(run.ws.path("candidates.json").read_text())
    assert not any(o.startswith("mentioned") for c in shown.values() for o in c["origins"])


def test_a_mentioned_material_obeys_the_blocklist_and_scope_check(tmp_path, monkeypatch):
    run, _, _ = landscape_run(tmp_path, monkeypatch, docs=DOCS, use_labels=False)
    from triage.evaluation import check_blocklist
    assert check_blocklist(run, run.ws.dir) == []
    # the scope check sees mentioned materials too
    checked = " ".join(user for role, user in run.llm.providers["scope_checker"].calls
                       if role == "scope_checker")
    assert "LaAlO3" in checked


def test_recalled_materials_queue_ahead_of_mentions():
    from triage.orchestrator.pool import PoolBuilder
    from triage.screen.db_screen import Candidate
    from types import SimpleNamespace
    builder = PoolBuilder.__new__(PoolBuilder)
    builder.db_pool, builder.db_ranked, builder.cuts = {}, [], []
    builder.recalled, builder.other_forms, builder.db_separates = {}, {}, True
    builder.model_recalled = set()
    builder.plan = SimpleNamespace(suggested_materials=[])
    builder.resolver = RES
    builder.suggested = [Candidate(id="S", name="S", key="S", origins=["suggested"])]
    builder.literature = [Candidate(id="A", name="A", key="A", origins=["mentioned in reviews"])]
    builder._check = lambda items: set()
    assert [c.id for c in builder.select(1, lambda cid: 0)] == ["S"]


def test_readable_reviews_are_read_for_values_marked_second_hand(tmp_path, monkeypatch):
    import sys
    line = "In this invented review table, LaAlO3 has a dielectric constant of 24.0 in films."
    module = sys.modules[__name__]
    monkeypatch.setattr(module, "REVIEW_TEXT", REVIEW_TEXT.replace("<body>", f"<body><p>{line}</p>"))
    provider_claims = [fakes.claim(material_name="LaAlO3", value=24.0, snippet=line)]
    run, _, _ = landscape_run(tmp_path, monkeypatch, docs=DOCS,
                              provider_kw={"claims": provider_claims})
    store = EvidenceStore(run.ws.dir / "evidence.sqlite")
    from_review = [c for c in store.claims() if c.agent == "reader"
                   and c.source_id == "doi:10.0000/review.1"]
    store.close()
    assert from_review and all(c.conditions["secondary_source"] == "review" for c in from_review)
    assert "readable reviews from the landscape step" in run.ws.path("report_audit.md").read_text()


def test_off_topic_search_results_are_skipped():
    from triage.literature.landscape import on_topic
    from triage.literature.search import Paper
    ctx = "semiconductor power electronic"
    assert on_topic(Paper(doi="a", title="Wide band gap semiconductors for power electronics"), ctx)
    assert not on_topic(Paper(doi="b", title="Sodium hypochlorite irrigation in root canal therapy"), ctx)
    assert not on_topic(Paper(doi="c", title="Superconducting logic gates and electronic drivers"), ctx)


def test_a_figure_of_merit_named_twice_is_added_as_report_only():
    from types import SimpleNamespace

    from triage.orchestrator.run import Run
    from triage.planner.plan import Criterion, ScreeningPlan
    from triage.registry import Registry
    reg = Registry.load(CONFIG_DIR, ["registry/catalog.yaml"])
    plan = ScreeningPlan(scope={"description": "x", "material_class": "crystalline_inorganic"},
                         candidate_mode="hybrid", assumptions=[], criteria=[
                             Criterion(property="band_gap", kind="soft", direction="max", weight=1)])
    land = SimpleNamespace(notes=[], figures=lambda: {
        "thermal conductivity": {"doi:a", "doi:b"}, "breakdown field": {"doi:a"},
        "interface trap density": {"doi:a", "doi:b"}})
    lit = SimpleNamespace(wanted={})
    added = Run._figures_to_plan(plan, reg, land, lit, RES)
    assert added == ["thermal_conductivity"]          # one paper is not enough; no catalog match
    assert "thermal_conductivity" in lit.wanted and "report-only" in land.notes[0]


# ---- database-seeded plans (design note §4) -----------------------------------
def db_seeded_run(tmp_path, monkeypatch, gap=7.0, **budget):
    criteria = [{"property": "energy_above_hull", "kind": "hard", "op": "<=", "value": 0.05},
                {"property": "band_gap", "kind": "hard", "op": ">=", "value": gap},
                {"property": "band_gap", "kind": "soft", "direction": "max", "weight": 1}]
    monkeypatch.setattr(fakes, "handler", web)
    monkeypatch.setattr(fakes, "DOCS", DOCS)
    from triage.screen import snapshots     # Materials Project alone, whatever is installed
    monkeypatch.setattr(snapshots, "installed", lambda config: ())
    monkeypatch.setattr(snapshots, "load_all", lambda config, registry: {})
    run = make_run(tmp_path, provider=LandscapeProvider(plan=plan_draft(
        candidate_mode="db_seeded", suggested_materials=[], criteria=criteria),
        claims=[], out_of_scope=()))
    run.config.site.landscape_use_labels = False
    for k, v in budget.items():
        setattr(run.config.site.budgets, k, v)
    run.prepare(REQUEST)
    run.execute()
    return run


def test_a_database_seeded_run_reads_the_landscape_and_adds_what_the_screen_missed(
        tmp_path, monkeypatch):
    run = db_seeded_run(tmp_path, monkeypatch)
    assert run.load_plan().candidate_mode == "db_seeded"
    assert run.ws.path("landscape.json").exists()
    # TiO2's computed gap (3.2 eV) fails the screen; papers could settle it, so it joins
    # with its database form, and is then judged on counted evidence like any candidate.
    # LaAlO3 is in no database here and joins without values.
    cuts = [json.loads(x) for x in run.ws.path("cuts.jsonl").read_text().splitlines()]
    assert any(x["id"].startswith("TiO2") and x["reason"].startswith("evidence fails")
               for x in cuts)
    pi = run.ws.path("report_pi.md").read_text()
    audit = run.ws.path("report_audit.md").read_text()
    assert "LaAlO3" in pi.split("Also considered, not ranked")[1]
    assert "- LaAlO3 (mentioned in reviews)" in audit.split(
        "## Not ranked: no property values found")[1].split("\n## ")[0]
    section = audit.split("missed by the database screen")[1].split("\nFrom ")[0]
    assert "TiO2: in Materials Project as mp-t" in section and "added so that values" in section
    assert "LaAlO3" in section
    assert "not in Materials Project" in section
    assert replay(run.ws.dir, CONFIG_DIR)[0]


def test_quoted_materials_the_screen_missed_are_capped(tmp_path, monkeypatch):
    run = db_seeded_run(tmp_path, monkeypatch, landscape_mentions_db=0)
    shown = json.loads(run.ws.path("candidates.json").read_text())
    assert {c["formula"] for c in shown.values()
            if any(o.startswith("mentioned") for o in c["origins"])} <= {"Al2O3", "HfO2"}
    section = run.ws.path("report_audit.md").read_text().split(
        "missed by the database screen")[1].split("\nFrom ")[0]
    assert "limit on quoted materials was reached (not added)" in section


def test_a_quoted_material_failing_a_limit_papers_cannot_change_is_not_added():
    from types import SimpleNamespace
    from triage.orchestrator.pool import PoolBuilder
    from triage.registry import Registry
    builder = PoolBuilder.__new__(PoolBuilder)
    builder.registry = Registry.load(CONFIG_DIR, ["registry/catalog.yaml"])
    assert builder._papers_can_settle(["band_gap >= 5 (found 4.1, PBE)"])
    assert not builder._papers_can_settle(["energy_above_hull <= 0.05 (found 0.08, PBE)"])


def test_when_more_forms_tie_than_there_are_places_recall_goes_first_and_picks_are_named():
    """The perovskite run: thousands of stable forms tie on hull distance, so database places
    were taken by name. With more ties than places, recalled materials take places first and the
    report names the database picks as arbitrary."""
    from triage.orchestrator.pool import PoolBuilder
    from triage.screen.db_screen import Candidate
    from types import SimpleNamespace
    builder = PoolBuilder.__new__(PoolBuilder)
    forms = [Candidate(id=f"D{i}", name=f"D{i}", key=f"D{i}", origins=["database"])
             for i in range(5)]
    builder.db_pool = {c.id: c for c in forms}
    builder.db_ranked, builder.cuts, builder.notes = [c.id for c in forms], [], []
    builder.recalled, builder.other_forms, builder.db_separates = {}, {}, True
    builder.model_recalled = set()
    builder.plan = SimpleNamespace(suggested_materials=[])
    builder.resolver = RES
    builder._one_form_each = lambda support: forms
    builder.suggested = [Candidate(id=f"S{i}", name=f"S{i}", key=f"S{i}", origins=["suggested"])
                         for i in range(3)]
    builder.literature = []
    builder._check = lambda items: set()
    builder.db_top_tie = 2                                  # no more ties than places
    assert [c.id for c in builder.select(4, lambda cid: 0)] == ["D0", "D1", "S0", "S1"]
    builder.db_top_tie = 5                                  # more ties than places
    assert [c.id for c in builder.select(4, lambda cid: 0)] == ["D0", "S0", "S1", "S2"]
    assert any("5 screened forms tie" in n and "D0" in n and "arbitrary" in n
               for n in builder.notes)


def test_known_and_paper_found_materials_take_turns_when_literature_led():
    """The polymer run: every place went to materials with a value, and all the suggested ones
    were cut unsearched."""
    from types import SimpleNamespace
    from triage.orchestrator.pool import FOUND, SEED_REF, PoolBuilder
    from triage.screen.db_screen import Candidate
    builder = PoolBuilder.__new__(PoolBuilder)
    builder.db_pool, builder.db_ranked, builder.cuts = {}, [], []
    builder.recalled, builder.other_forms, builder.db_separates = {}, {}, True
    builder.model_recalled = set()
    builder.plan = SimpleNamespace(suggested_materials=[])
    builder.resolver = RES
    make = lambda i, o: Candidate(id=i, name=i, key=i, origins=[o])
    builder.suggested = [make(f"S{i}", "suggested") for i in range(3)]
    builder.literature = [make("R", SEED_REF)] + [make(f"P{i}", FOUND) for i in range(5)]
    builder._check = lambda items: set()
    support = lambda cid: cid.startswith("P")
    assert [c.id for c in builder.select(5, support)] == ["R", "S0", "P0", "S1", "P1"]
    assert [c.id for c in builder.reserve_extras] == ["S2", "P2", "P3", "P4"]
    builder.suggested = []
    assert [c.id for c in builder.select(3, support)] == ["R", "P0", "P1"]
