"""Typed relations and multi-hop path queries (design note §5)."""
import fakes
from fakes import CONFIG_DIR, FakeProvider, claim, make_run, plan_draft

from triage.graph import paths
from triage.graph.relations import ExtractedRelation, check_relation
from triage.graph.store import Claim, EvidenceStore, Source
from triage.planner.plan import PathQuery
from triage.planner.planner import settle_paths
from triage.registry import Registry

REG = Registry.load(CONFIG_DIR, ["registry/catalog.yaml"])
REL = "Invented: in this test line, yttrium doping stabilizes the cubic phase of HfO2 films."
CUBIC = "Invented: the cubic HfO2 film showed a dielectric constant of 27.0 in this test line."
QUERY = {"description": "a dopant that stabilizes a phase of the host with k of at least 25",
         "start": "host",
         "hops": [{"source": "dopant", "relation": "stabilizes", "target": "phase"},
                  {"source": "phase", "relation": "form_of", "target": "host"}],
         "require": {"var": "phase", "property": "dielectric_constant", "op": ">=", "value": 25},
         "hypothesis": "{dopant}-doped {host}", "search": "dopant stabilized cubic HfO2"}
RELATION = {"subject": "yttrium", "relation": "stabilizes", "object": "cubic phase",
            "host": "HfO2", "phase": "cubic", "evidence_type": "experimental",
            "snippet": REL}


def test_a_relation_must_be_quoted_and_name_both_materials():
    r = ExtractedRelation(**RELATION)
    assert check_relation(r, f"<p>{REL}</p>") is None
    assert "not found" in check_relation(r, "<p>other text</p>")
    wrong = ExtractedRelation(**{**RELATION, "host": "ZrO2"})
    assert "ZrO2" in check_relation(wrong, REL)


def test_path_requirement_number_must_be_in_the_request():
    q = PathQuery(**QUERY)
    (kept,), notes = settle_paths([q], REG, "doped oxides with k above 30")
    assert kept.require.value is None and any("not in the request" in n for n in notes)
    (kept,), _ = settle_paths([q], REG, "doped oxides with k of at least 25")
    assert kept.require.value == 25


def test_engine_finds_chain_and_records_an_inferred_claim(tmp_path):
    store = EvidenceStore(tmp_path / "e.sqlite")
    store.add_source(Source(id="doi:x", kind="paper"))
    rel = store.add_claim(Claim(subject="Y", property="relation:stabilizes", value=True,
                                tier="measured", source_id="doi:x", snippet=REL, verified=True,
                                agent="relation_reader", conditions={"to": "HfO2 [cubic]"}))
    store.link("Y", "stabilizes", "HfO2 [cubic]", rel)
    k = store.add_claim(Claim(subject="HfO2 [other form: cubic]", property="dielectric_constant",
                              value=27.0, tier="measured", source_id="doi:x", snippet=CUBIC,
                              verified=True, agent="reader", conditions={"phase": "cubic"}))
    chains = paths.run_query(store, PathQuery(**QUERY), 0, ["HfO2"])
    assert [(c.hypothesis, c.claim_ids, c.requirement) for c in chains] == [
        ("Y-doped HfO2", [rel], k)]
    cid = paths.record(store, chains[0], PathQuery(**QUERY))
    stored = [c for c in store.claims() if c.id == cid][0]
    assert stored.tier == "inferred" and stored.conditions["path"] == f"#{rel} > #{k}"
    # a value too low breaks the chain
    low = PathQuery(**{**QUERY, "require": {**QUERY["require"], "value": 30}})
    assert paths.run_query(store, low, 0, ["HfO2"]) == []


def test_end_to_end_a_chain_adds_a_hypothesis_candidate(tmp_path):
    original = fakes.FULL_TEXT
    fakes.FULL_TEXT = original.replace("<body>", f"<body><p>{REL}</p><p>{CUBIC}</p>")
    provider = FakeProvider(
        plan=plan_draft(path_queries=[QUERY]),
        claims=[claim(), claim(material_name="cubic HfO2", value=27.0, phase="cubic",
                               snippet=CUBIC)])
    provider.relations = [RELATION]
    try:
        run = make_run(tmp_path, provider=provider)
        run.prepare("doped high-k oxides with k of at least 25")
        run.execute()
    finally:
        fakes.FULL_TEXT = original
    store = EvidenceStore(run.ws.path("evidence.sqlite"))
    inferred = [c for c in store.claims() if c.property.startswith("path:")]
    assert [c.subject for c in inferred] == ["Y-doped HfO2"]
    store.close()
    audit = run.ws.path("report_audit.md").read_text()
    assert "Y-doped HfO2" in audit and REL[:40] in audit
    pi = run.ws.path("report_pi.md").read_text()
    assert "Y-doped HfO2" in pi and "hypothes" in pi.lower()
    assert "**Possibly new.**" in pi                             # the fake index counts 1
    assert "**Possibly new:** 1 indexed works name it" in audit
    from triage.evaluation import check_chains, check_snippets
    assert check_chains(run.ws.dir) == [] and check_snippets(run.ws.dir) == []
    from triage.orchestrator.run import replay
    assert replay(run.ws.dir, CONFIG_DIR)[0]


def test_form_of_written_backwards_still_matches(tmp_path):
    store = EvidenceStore(tmp_path / "e.sqlite")
    store.add_source(Source(id="doi:x", kind="paper"))
    rel = store.add_claim(Claim(subject="Y", property="relation:stabilizes", value=True,
                                tier="measured", source_id="doi:x", snippet=REL, verified=True,
                                agent="relation_reader", conditions={"to": "HfO2 [cubic]"}))
    store.link("Y", "stabilizes", "HfO2 [cubic]", rel)
    q = PathQuery(**{**QUERY, "require": None,
                     "hops": [{"source": "dopant", "relation": "stabilizes", "target": "phase"},
                              {"source": "host", "relation": "form_of", "target": "phase"}]})
    assert [c.hypothesis for c in paths.run_query(store, q, 0, ["HfO2"])] == ["Y-doped HfO2"]


def _relation(store, subject, rel, to, tier="measured", source="doi:x", **conditions):
    cid = store.add_claim(Claim(subject=subject, property=f"relation:{rel}", value=True,
                                tier=tier, source_id=source, snippet=REL, verified=True,
                                agent="relation_reader", conditions={"to": to, **conditions}))
    store.link(subject, rel, to, cid)
    return cid


def test_a_relation_the_reader_marked_unclear_carries_no_chain(tmp_path):
    store = EvidenceStore(tmp_path / "e.sqlite")
    store.add_source(Source(id="doi:x", kind="paper"))
    _relation(store, "Y", "stabilizes", "HfO2 [cubic]", tier="inferred")
    q = PathQuery(**{**QUERY, "require": None})
    assert paths.run_query(store, q, 0, ["HfO2"]) == []
    _relation(store, "Y", "stabilizes", "HfO2 [cubic]", tier="measured")
    assert len(paths.run_query(store, q, 0, ["HfO2"])) == 1


PRECURSOR = {"description": "ALD precursors that deposit the host at or below 300 C",
             "start": "host",
             "hops": [{"source": "precursor", "relation": "precursor_for", "target": "host"}],
             "require": {"var": "host", "property": "ald_deposition_temperature", "op": "<=",
                         "value": 300},
             "hypothesis": "{host} by ALD from {precursor}", "search": "HfO2 ALD precursor"}


def test_a_process_chain_annotates_its_candidate_from_one_paper(tmp_path):
    from triage.graph.entities import Resolver
    from triage.literature.multihop import execute
    store = EvidenceStore(tmp_path / "e.sqlite")
    for sid in ("doi:a", "doi:b"):
        store.add_source(Source(id=sid, kind="paper"))
    rel = _relation(store, "tdmahf", "precursor_for", "HfO2", source="doi:a",
                    method="ALD", co_reactant="water")
    temp = lambda source: store.add_claim(Claim(
        subject="HfO2", property="ald_deposition_temperature", value=250.0, tier="measured",
        source_id=source, snippet="Invented: the substrate was held at 250 C.", verified=True,
        agent="reader"))
    temp("doi:b")                             # another paper's temperature never pairs with it
    resolver = Resolver.load(CONFIG_DIR)
    q = PathQuery(**PRECURSOR)
    assert execute(store, [q], ["HfO2"], ("measured", "computed"), resolver)[0] == []
    same = temp("doi:a")
    (chain,), _ = execute(store, [q], ["HfO2"], ("measured", "computed"), resolver)
    assert chain.annotates == "HfO2" and chain.requirement == same
    stored = next(c for c in store.claims() if c.property.startswith("path:"))
    assert stored.subject == "HfO2" and stored.conditions["route"] == "HfO2 by ALD from tdmahf"
    assert stored.conditions["route_conditions"] == "method: ALD; co_reactant: water"
    assert stored.conditions["path"] == f"#{rel} > #{same}"
    # a doped variant is a new material: that chain still proposes a candidate
    from triage.literature.multihop import proposes_material
    proposes = proposes_material(resolver)
    assert proposes("Y-doped HfO2", "HfO2") and not proposes("HfO2 via TDMAHf", "HfO2")


def test_a_candidate_found_late_is_a_start_for_the_path_queries(tmp_path):
    """Al2O3 joins only after the shortlist, as a material papers gave a value; the path
    queries run after that, so the chain from it is found."""
    from test_found import CLAIMS, CORUNDUM, SOFT_K, TANTALA
    line = "Invented: in this test line, yttrium doping stabilizes the cubic phase of Al2O3."
    base = plan_draft()
    plan = plan_draft(candidate_mode="db_seeded", suggested_materials=[],
                      path_queries=[{**QUERY, "require": None}],
                      criteria=[c for c in base["criteria"] if c["kind"] == "hard"
                                and c["property"] != "dielectric_constant"] + [SOFT_K])
    provider = FakeProvider(plan=plan, claims=CLAIMS)
    provider.relations = [{**RELATION, "host": "Al2O3", "snippet": line}]
    original = fakes.FULL_TEXT
    fakes.FULL_TEXT = original.replace(
        "<body>", f"<body><p>{CORUNDUM}</p><p>{TANTALA}</p><p>{line}</p>")
    try:
        run = make_run(tmp_path, provider=provider)
        run.config.top_n = 1
        run.prepare("Synthetic request about oxide dielectrics for thin films.")
        run.execute()
    finally:
        fakes.FULL_TEXT = original
    import json
    shown = json.loads(run.ws.path("candidates.json").read_text())
    assert any(k.startswith("Al2O3") and "found with values in papers" in v["origins"]
               for k, v in shown.items())
    store = EvidenceStore(run.ws.path("evidence.sqlite"))
    subjects = [c.subject for c in store.claims() if c.property.startswith("path:")]
    store.close()
    assert "Y-doped Al2O3" in subjects


def test_a_route_does_not_pass_a_chain_gate(tmp_path):
    """The high-k eval query needs a chain that proposes a material; routes alone fail it."""
    import json
    from triage.evaluation import check_expect
    store = EvidenceStore(tmp_path / "evidence.sqlite")
    store.add_source(Source(id="doi:a", kind="paper"))
    store.add_claim(Claim(subject="HfO2", property="path:1", value=True, tier="inferred",
                          source_id="doi:a", agent="code",
                          conditions={"route": "HfO2 by ALD from tdmahf", "path": "#1"}))
    store.close()
    (tmp_path / "ranking.json").write_text(json.dumps([]))
    problems = check_expect({"min_chains": 1, "min_routes": 1}, tmp_path)
    assert problems == ["only 0 chain(s) proposing a material, expected at least 1"]


def test_a_phase_a_paper_names_is_the_database_form_it_identifies(tmp_path):
    """"TiO2 [rutile]" in a paper and the database form "TiO2 [#136]" are one form: the chain
    reaches the form and its measured k; anatase (#141) is a different form."""
    from triage.graph.entities import Resolver
    from triage.literature.multihop import execute
    resolver = Resolver.load(CONFIG_DIR)
    assert resolver.phase_matches("TiO2", "rutile", 136)
    assert not resolver.phase_matches("TiO2", "rutile", 141)
    assert resolver.phase_matches("HfO2", "tetragonal", 137)
    assert not resolver.phase_matches("HfO2", "cubic", 137)      # listed: exact group only
    assert resolver.phase_matches("SnO2", "tetragonal", 136)     # unlisted: crystal system
    assert not resolver.phase_matches("SnO2", "cassiterite", 136)
    store = EvidenceStore(tmp_path / "e.sqlite")
    store.add_source(Source(id="doi:x", kind="paper"))
    store.add_source(Source(id="doi:k", kind="paper"))
    rel = _relation(store, "Al", "stabilizes", "TiO2 [rutile]")
    k = store.add_claim(Claim(subject="TiO2 [#136]", property="dielectric_constant", value=97.0,
                              tier="measured", source_id="doi:k", verified=True, agent="reader",
                              snippet="Invented: the rutile film had a dielectric constant of 97."))
    q = PathQuery(**QUERY)
    assert paths.run_query(store, q, 0, ["TiO2 [#136]"]) == []   # without the resolver
    (chain,), _ = execute(store, [q], ["TiO2 [#136]", "TiO2 [#141]"], ("measured", "computed"),
                          resolver)
    assert chain.hypothesis == "Al-doped TiO2" and chain.bindings["host"] == "TiO2 [#136]"
    assert chain.claim_ids == [rel] and chain.requirement == k and not chain.annotates


def test_a_value_whose_source_names_no_phase_completes_the_chain_with_a_caveat(tmp_path):
    """The HZO case: Y stabilizes the orthorhombic phase; the only k values name no phase. The
    chain is kept, labelled; a value stated for another phase never counts."""
    from triage.graph.entities import Resolver
    from triage.literature.multihop import execute
    store = EvidenceStore(tmp_path / "e.sqlite")
    for sid in ("doi:x", "doi:k"):
        store.add_source(Source(id=sid, kind="paper"))
    _relation(store, "Y", "stabilizes", "HfO2 [cubic]")
    mono = store.add_claim(Claim(subject="HfO2", property="dielectric_constant", value=30.0,
                                 tier="measured", source_id="doi:k", verified=True,
                                 agent="reader", conditions={"phase": "monoclinic"},
                                 snippet="Invented: monoclinic HfO2 had k of 30."))
    q = PathQuery(**QUERY)
    assert execute(store, [q], ["HfO2"], ("measured", "computed"), Resolver.load(CONFIG_DIR))[0] == []
    store.add_claim(Claim(subject="HfO2", property="dielectric_constant", value=921.0,
                          tier="measured", source_id="doi:k", verified=True, agent="reader",
                          snippet="Invented: k of 921, no frequency given."))
    assert execute(store, [q], ["HfO2"], ("measured", "computed"), Resolver.load(CONFIG_DIR),
                   REG)[0] == []                            # held for checking: never counts
    k = store.add_claim(Claim(subject="HfO2", property="dielectric_constant", value=27.0,
                              tier="measured", source_id="doi:k", verified=True, agent="reader",
                              snippet="Invented: the HfO2 film had k of 27."))
    (chain,), _ = execute(store, [q], ["HfO2"], ("measured", "computed"),
                          Resolver.load(CONFIG_DIR), REG)
    assert chain.requirement == k != mono and chain.phase_unstated
    path = next(c for c in store.claims() if c.property.startswith("path:"))
    assert "states no phase" in path.conditions["caveat"]


def test_relation_reading_searches_each_host_and_keeps_room_for_the_queries(monkeypatch):
    from types import SimpleNamespace

    from triage.literature import multihop
    assert multihop.host_names(["HfO2 [#14]", "HfO2", "ZrO2 [#14]", "r-ato (in hfo2 bilayer)"]
                               ) == ["HfO2", "ZrO2"]
    searched = []

    class Lit:
        texts = {f"doi:held{i}": (f"text {i}", f"t{i}") for i in range(20)}
        store = SimpleNamespace(sources=lambda: [])
        config = SimpleNamespace(site=SimpleNamespace(budgets=SimpleNamespace(parallel_reads=1)))
        llm = None

        def _search(self, phrases, rank, limit):
            searched.append((phrases[0], limit))
            return [], 0, []
    lit = Lit()
    monkeypatch.setattr(multihop, "read_relations", lambda *a, **k: [])   # no reading here
    lit.ws = SimpleNamespace(path=lambda n: SimpleNamespace(read_text=lambda: ""))
    q = PathQuery(**QUERY)
    papers, _, _ = multihop.gather_relations(lit, [q], 8, ["HfO2", "ZrO2"], targeted=4)
    assert papers == 4                                   # held papers: half the budget
    assert searched[0] == (QUERY["search"], 4)           # the query's phrase: the other half
    assert ("HfO2 doped stabilized phase", 2) in searched
    assert ("ZrO2 doped stabilized phase", 2) in searched


def test_a_word_like_high_k_lets_the_planner_set_the_threshold():
    """The request says "high-k" and gives no number: the planner's own threshold is kept when it
    names those words, and the plan says it is the planner's reading. An unstated number with no
    such words is still dropped."""
    req = {"var": "phase", "property": "dielectric_constant", "op": ">=", "value": 10}
    q = PathQuery(**{**QUERY, "require": {**req, "reads": "high-k"}})
    (kept,), notes = settle_paths([q], REG, "High-k oxide phases stabilized by doping")
    assert (kept.require.op, kept.require.value) == (">=", 10)
    assert any('read "high-k"' in n and ">= 10" in n and "its own reading" in n for n in notes)
    (kept,), _ = settle_paths([q], REG, "doped oxide phases for ALD")
    assert kept.require.value is None                   # the words are not in the request
    (kept,), _ = settle_paths([PathQuery(**{**QUERY, "require": req})], REG,
                              "High-k oxide phases stabilized by doping")
    assert kept.require.value is None                   # a number interpreting nothing


def test_a_passage_with_several_values_meets_a_requirement_only_with_all_of_them(tmp_path):
    """The ZrO2 case: one passage gives k for four film thicknesses. The first value quoted is
    not the material's; the chain needs every value to meet the requirement, and says it varies."""
    store = EvidenceStore(tmp_path / "e.sqlite")
    for sid in ("doi:x", "doi:k"):
        store.add_source(Source(id=sid, kind="paper"))
    _relation(store, "Y", "stabilizes", "HfO2 [cubic]")
    passage = "Invented: for 13, 16 and 29 nm cubic HfO2 films, k was 6.1, 11.0 and 27.0."
    for v in (6.1, 11.0, 27.0):
        store.add_claim(Claim(subject="HfO2 [cubic]", property="dielectric_constant", value=v,
                              tier="measured", source_id="doi:k", verified=True, agent="reader",
                              snippet=passage))
    q = PathQuery(**{**QUERY, "require": {**QUERY["require"], "value": 10}})
    assert paths.run_query(store, q, 0, ["HfO2"]) == []     # 6.1 is below 10
    q = PathQuery(**{**QUERY, "require": {**QUERY["require"], "value": 5}})
    (chain,) = paths.run_query(store, q, 0, ["HfO2"])
    paths.record(store, chain, q)
    path = next(c for c in store.claims() if c.property.startswith("path:"))
    assert "gives 3 values (6.1 to 27)" in path.conditions["caveat"]


def test_a_chain_missing_only_its_requirement_names_what_to_search_for(tmp_path):
    """The live doped high-k run: 'Y2O3 stabilizes tetragonal ZrO2' was verified, but no k for
    tetragonal ZrO2 was ever looked for. Such a chain is reported as a gap to search, and a
    value found by that search completes it."""
    from triage.literature.multihop import requirement_gaps
    store = EvidenceStore(tmp_path / "e.sqlite")
    for sid in ("doi:x", "doi:k"):
        store.add_source(Source(id=sid, kind="paper"))
    _relation(store, "Y", "stabilizes", "HfO2 [cubic]")
    q = PathQuery(**QUERY)
    assert requirement_gaps(store, [q], ["HfO2"], ("measured",)) == [(0, "HfO2", "HfO2 [cubic]")]
    assert requirement_gaps(store, [q], ["ZrO2"], ("measured",)) == []    # hops fail: no gap
    store.add_claim(Claim(subject="HfO2 [other form: cubic]", property="dielectric_constant",
                          value=27.0, tier="measured", source_id="doi:k", snippet=CUBIC,
                          verified=True, agent="reader", conditions={"phase": "cubic"}))
    assert requirement_gaps(store, [q], ["HfO2"], ("measured",)) == []
    assert len(paths.run_query(store, q, 0, ["HfO2"], ("measured",))) == 1


def test_a_hypothesis_is_counted_under_the_names_papers_use():
    """Whether a chain found something new: the most indexed works naming the hypothesis as
    written, with a space for the hyphen, or with the element dopant spelled out."""
    from triage.literature.multihop import hypothesis_mentions, mention_names
    chain = paths.Chain(0, {"host": "HfO2", "dopant": "Y", "phase": "HfO2 [cubic]"}, [1],
                        hypothesis="Y-doped HfO2")
    names = mention_names(chain)
    assert names[0] == "Y-doped HfO2"
    assert {"yttrium-doped HfO2", "Y doped HfO2", "yttrium doped HfO2"} <= set(names)

    class Net:
        def get(self, url, params, **kw):
            n = {'"yttrium-doped HfO2" ': 140}.get(params["search"], 2)
            return type("R", (), {"status": 200, "json": lambda self: {"meta": {"count": n}}})()
    assert hypothesis_mentions(Net(), chain, None) == (140, names)


def test_a_relation_from_an_earlier_run_is_resolved_again_with_todays_aliases():
    from triage.graph.entities import Resolver
    from triage.graph.relations import reresolve
    from triage.graph.store import Claim
    r = Resolver(formulas={"hzo": "Hf0.5Zr0.5O2"})
    c = Claim(subject="Y", property="relation:stabilizes", value=True, tier="measured",
              method="literature", source_id="s", snippet="x",
              conditions={"to": "hzo [orthorhombic]", "subject_as_written": "yttrium",
                          "object_as_written": "orthorhombic phase", "host_as_written": "HZO"})
    reresolve(r, c)
    assert c.subject == "Y"
    assert c.conditions["to"] == "Hf0.5Zr0.5O2 [orthorhombic]"


def test_a_host_a_relation_names_can_start_a_chain(tmp_path):
    """The HZO case: "Ce stabilizes orthorhombic HZO" was verified, but HZO was not a candidate,
    so no chain could start from it. A host a verified 'stabilizes' relation names is a start
    when the request's element rules allow it; one they rule out is not."""
    from types import SimpleNamespace

    from triage.orchestrator.run import Run
    store = EvidenceStore(tmp_path / "e.sqlite")
    store.add_source(Source(id="doi:x", kind="paper"))
    for subject, to, tier in [("Ce", "Hf0.5Zr0.5O2 [orthorhombic]", "measured"),
                              ("La", "Hf0.5Zr0.5O2 [orthorhombic]", "measured"),
                              ("Y", "HfO2 [cubic]", "measured"),           # already a start
                              ("Mg", "ZnO [rocksalt]", "measured"),         # ruled out below
                              ("Al", "TiO2 [rutile]", "unclear")]:          # tier not counted
        store.add_claim(Claim(subject=subject, property="relation:stabilizes", value=True,
                              tier=tier, source_id="doi:x", snippet=REL, verified=True,
                              agent="relation_reader", conditions={"to": to}))

    def chain_start(name):
        if "Zn" in name:
            return None, f"'{name}' is out of scope: contains Zn"
        return SimpleNamespace(key=name), ""
    run = SimpleNamespace(config=SimpleNamespace(site=SimpleNamespace(
        budgets=SimpleNamespace(relation_start_hosts=4))))
    named, notes = Run._relation_starts(run, store, SimpleNamespace(chain_start=chain_start),
                                        ["HfO2"], ("measured", "computed"))
    assert [c.key for c in named] == ["Hf0.5Zr0.5O2"]
    assert "Not a chain start: 'ZnO' is out of scope: contains Zn" in notes
    assert notes[-1].endswith("name: Hf0.5Zr0.5O2.")
    # With HZO a start, the chain completes once the phase's value is known.
    k = store.add_claim(Claim(subject="Hf0.5Zr0.5O2 [other form: orthorhombic]",
                              property="dielectric_constant", value=30.0, tier="measured",
                              source_id="doi:x", snippet=CUBIC, verified=True, agent="reader",
                              conditions={"phase": "orthorhombic"}))
    for c in store.claims():
        if c.property == "relation:stabilizes":
            store.link(c.subject, "stabilizes", c.conditions["to"], c.id)
    chains = paths.run_query(store, PathQuery(**QUERY), 0, ["HfO2", "Hf0.5Zr0.5O2"])
    assert {c.hypothesis for c in chains if c.requirement == k} == {
        "Ce-doped Hf0.5Zr0.5O2", "La-doped Hf0.5Zr0.5O2"}


def test_a_dopant_is_an_element_or_a_composition():
    """From a live run: "a RuO2 upper layer stabilizes rutile TiO2" became the hypothesis
    "ruo2 upper layer-doped TiO2", labelled possibly new; "terbium ions" and "zirconium oxide"
    named nothing, so the Tb-stabilized zirconia relation was lost."""
    from triage.graph.entities import Resolver
    from triage.graph.relations import node_of, not_a_dopant
    res = Resolver.load(CONFIG_DIR)
    assert [node_of(res, n) for n in ["terbium ions", "Tb3+ ions", "Y dopant",
                                      "zirconium oxide"]] == ["Tb", "Tb", "Y", "ZrO2"]
    rel = lambda subject: ExtractedRelation(**{**RELATION, "subject": subject})
    assert not_a_dopant(res, rel("ruo2 upper layer"))
    assert not_a_dopant(res, rel("rare earth"))
    assert not_a_dopant(res, rel("terbium ions")) is None
    assert not_a_dopant(res, rel("Y2O3")) is None
