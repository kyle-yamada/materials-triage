"""Registered analysis tools, the analysis sandbox, and the Pareto-optimal set."""
import pytest
from fakes import CONFIG_DIR, FakeProvider, make_run, plan_draft

from triage.analysis import sandbox, tools
from triage.graph.matrix import Cell
from triage.graph.store import Claim, EvidenceStore, Source
from triage.planner.plan import ScreeningPlan
from triage.scoring import pareto
from triage.scoring.score import Scored

needs_sandbox = pytest.mark.skipif(not sandbox.available(), reason="no OS network sandbox here")


def _store(tmp_path, points):
    store = EvidenceStore(tmp_path / "e.sqlite")
    store.add_source(Source(id="doi:x", kind="paper"))
    for t, v in points:
        store.add_claim(Claim(subject="P", property="dielectric_constant", value=v,
                              tier="measured", source_id="doi:x", verified=True, agent="reader",
                              snippet="s", conditions={"temperature": t}))
    return store


def test_trend_fit_interpolates_inside_the_range_only(tmp_path):
    store = _store(tmp_path, [("25 C", 4.0), ("100 C", 3.7), ("200 C", 3.3)])
    cid = tools.trend_fit(store, "P", "dielectric_constant", "temperature", "150 C", ["measured"])
    fit = [c for c in store.claims() if c.id == cid][0]
    assert fit.tier == "inferred" and 3.4 < fit.value < 3.6 and fit.conditions["temperature"] == "150 C"
    assert tools.trend_fit(store, "P", "dielectric_constant", "temperature", "300 C",
                           ["measured"]) is None          # never extrapolates


def test_trend_fit_needs_three_points(tmp_path):
    store = _store(tmp_path, [("25 C", 4.0), ("200 C", 3.3)])
    assert tools.trend_fit(store, "P", "dielectric_constant", "temperature", "150 C",
                           ["measured"]) is None


def test_lattice_mismatch_of_matching_cubic_cells():
    from pymatgen.core import Lattice, Structure
    mgo = Structure.from_spacegroup("Fm-3m", Lattice.cubic(4.212), ["Mg", "O"],
                                    [[0, 0, 0], [0.5, 0.5, 0.5]])
    same = tools.mismatch(mgo, mgo)
    assert same is not None and same[0] < 1e-6


@needs_sandbox
def test_sandbox_blocks_network_and_writes_outside_scratch():
    ev = {"candidates": [], "claims": []}
    _, err = sandbox.run_code("import socket\nsocket.create_connection(('1.1.1.1', 80))", ev)
    assert "blocked" in err or "not permitted" in err
    _, err = sandbox.run_code("open('/tmp/triage_sandbox_probe', 'w').write('x')", ev)
    assert "blocked" in err or "not permitted" in err
    out, err = sandbox.run_code("import json; print(json.dumps({'results': []}))", ev)
    assert out == {"results": []} and err == ""


@needs_sandbox
def test_analysis_results_must_rest_on_the_evidence(tmp_path):
    store = _store(tmp_path, [("25 C", 4.0)])
    provider = FakeProvider()
    provider.analysis_code = (
        "import json\nd = json.load(open('evidence.json'))\nc = d['claims'][0]\n"
        "print(json.dumps({'results': [{'subject': 'P', 'property': 'double_k', "
        "'value': 2 * c['value'], 'inputs': [c['id']]}, {'subject': 'P', 'property': 'made_up', "
        "'value': 9, 'inputs': []}]}))")
    run = make_run(tmp_path / "r", provider=provider)
    ids, notes = sandbox.analyse(run.llm, store, "twice k", ["P"], ["dielectric_constant"],
                                 tmp_path / "out", 1)
    got = [c for c in store.claims() if c.id in ids]
    assert [(c.property, c.value, c.tier) for c in got] == [("analysis:double_k", 8.0, "inferred")]
    assert "1 dropped" in notes[0]


def _cell(v):
    return Cell(status="ok", value=v, tier="measured", method="m", claim_ids=[1])


def test_pareto_set_never_beats_a_candidate_on_an_unknown():
    plan = ScreeningPlan(**plan_draft(criteria=[
        {"property": "band_gap", "kind": "soft", "direction": "max", "weight": 0.5},
        {"property": "dielectric_constant", "kind": "soft", "direction": "max", "weight": 0.5}]))
    missing = Cell(status="missing")
    matrix = {"A": {"band_gap": _cell(5.0), "dielectric_constant": _cell(10.0)},
              "B": {"band_gap": _cell(4.0), "dielectric_constant": _cell(9.0)},
              "C": {"band_gap": _cell(3.0), "dielectric_constant": _cell(30.0)},
              "D": {"band_gap": _cell(6.0), "dielectric_constant": missing}}
    ranking = [Scored(id=k, score=0, coverage=1, missing=[], excluded_by_tier=[], parts={},
                      rank=1) for k in matrix]
    front = {r["id"]: r["dominated_by"] for r in pareto.pareto_set(matrix, ranking, plan,
                                                                   ["measured"])}
    assert front == {"A": [], "C": [], "D": [], "B": ["A"]}


def test_output_mode_auto_switches_on_uneven_coverage():
    s = lambda c: Scored(id=str(c), score=0, coverage=c, missing=[], excluded_by_tier=[],
                         parts={}, rank=1)
    assert pareto.choose_output("auto", [s(1.0), s(0.25)], 0.5) == "pareto"
    assert pareto.choose_output("auto", [s(1.0), s(0.75)], 0.5) == "ranking"
    assert pareto.choose_output("ranking", [s(1.0), s(0.0)], 0.5) == "ranking"


def test_lattice_mismatch_end_to_end(tmp_path, monkeypatch):
    import fakes
    import httpx
    from pymatgen.core import Lattice, Structure
    cubic = lambda a: Structure.from_spacegroup("Fm-3m", Lattice.cubic(a), ["Mg", "O"],
                                                [[0, 0, 0], [0.5, 0.5, 0.5]]).as_dict()
    original = fakes.handler

    def handler(request):
        q = dict(request.url.params)
        if "structure" in q.get("_fields", ""):
            a = 3.905 if q.get("formula") == "SrTiO3" else 4.0
            return httpx.Response(200, json={"data": [
                {"material_id": "mp-s", "energy_above_hull": 0, "structure": cubic(a)}]})
        return original(request)

    monkeypatch.setattr(fakes, "handler", handler)
    plan = plan_draft(criteria=[
        {"property": "energy_above_hull", "kind": "hard", "op": "<=", "value": 0.05},
        {"property": "lattice_mismatch", "kind": "soft", "direction": "min", "weight": 1.0,
         "at": {"substrate": "SrTiO3"}}])
    run = make_run(tmp_path, plan=plan)
    run.prepare("Stable oxides for epitaxial films on SrTiO3 with the smallest lattice mismatch")
    run.execute()
    store = EvidenceStore(run.ws.path("evidence.sqlite"))
    got = [c for c in store.claims() if c.property == "lattice_mismatch"]
    store.close()
    assert got and all(c.method == "tool:lattice_mismatch@1" and c.conditions["substrate"] == "SrTiO3"
                       for c in got)
    # Zur-McGill matching may find a supercell with less strain than the plain cell ratio (2.4%)
    assert all(0 < c.value <= 100 * abs(4.0 / 3.905 - 1) + 0.5 for c in got)
    assert "tool:lattice\\_mismatch@1" in run.ws.path("report_audit.md").read_text()
