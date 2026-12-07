import json

from fakes import CONFIG_DIR, FakeProvider, claim, make_run, plan_draft

from triage.literature.reader_cache import ReaderCache, signature
from triage.orchestrator.run import replay
from triage.registry import PropertyEntry


def entry(name, unit="", **kw):
    return PropertyEntry(name=name, unit=unit, coverage="literature_only", literature=True, **kw)


def reader_calls(provider):
    return sum(role == "reader" for role, _ in provider.calls)


def test_only_missing_properties_are_read_again(tmp_path):
    from triage.literature.reader import ExtractedClaim
    cache = ReaderCache(tmp_path / "run1", "m", tmp_path / "site")
    k, gap = entry("k"), entry("band_gap", "eV")
    assert cache.lookup("10.1/x", "text", [k]) == ([], [k])
    cache.store("10.1/x", "text", [k], [ExtractedClaim(**claim(property="k"))])
    later = ReaderCache(tmp_path / "run2", "m", tmp_path / "site")
    found, missing = later.lookup("10.1/x", "text", [k, gap])
    assert [c.property for c in found] == ["k"] and missing == [gap] and later.reused == 1
    assert (tmp_path / "run2" / "reader_cache").exists()          # the run keeps its copy


def test_a_different_text_model_or_property_definition_is_read_fresh(tmp_path):
    from triage.literature.reader import ExtractedClaim
    k = entry("k")
    ReaderCache(tmp_path / "r", "m", tmp_path / "site").store(
        "d", "text", [k], [ExtractedClaim(**claim(property="k"))])
    for model, text, prop in [("other", "text", k), ("m", "changed text", k),
                              ("m", "text", entry("k", "F/m")), ("m", "text", entry("k", conditions=["frequency"]))]:
        assert ReaderCache(tmp_path / "q", model, tmp_path / "site").lookup("d", text, [prop])[1] == [prop]
    # planner wording that varies between runs does not force a new reading
    assert signature(entry("tc", "W/m-K", definition="a", synonyms=["x"])) == signature(
        entry("tc", "W/m*K", definition="b", synonyms=["y"]))
    assert signature(entry("tc", "W/mK")) != signature(entry("tc", "W/mK", conditions=["temperature"]))


def test_a_second_run_reuses_readings_and_both_replay(tmp_path):
    first_provider = FakeProvider()
    first = make_run(tmp_path, provider=first_provider)
    first.prepare("synthetic")
    first.execute()
    assert reader_calls(first_provider) >= 1
    second_provider = FakeProvider()
    second = make_run(tmp_path, provider=second_provider)
    second.prepare("synthetic")
    second.execute()
    assert reader_calls(second_provider) == 0
    audit = second.ws.path("report_audit.md").read_text()
    # the paper's values come back either from the reading cache or from the site graph
    assert "reused from earlier reads" in audit or "reused from the site's evidence graph" in audit
    assert json.loads(first.ws.path("ranking.json").read_text()) == json.loads(
        second.ws.path("ranking.json").read_text())
    for run in (first, second):
        assert replay(run.ws.dir, CONFIG_DIR)[0]


def test_a_changed_property_list_reads_only_the_new_property(tmp_path):
    first = make_run(tmp_path)
    first.prepare("synthetic")
    first.execute()
    provider = FakeProvider(plan=plan_draft(
        adhoc_properties=[{"name": "breakdown_field", "definition": "d", "unit": "MV/cm",
                           "synonyms": []}],
        criteria=[*plan_draft()["criteria"],
                  {"property": "breakdown_field", "kind": "soft", "direction": "max",
                   "weight": 0.2}]))
    second = make_run(tmp_path, provider=provider)
    second.prepare("synthetic")
    second.execute()
    asked = [user for role, user in provider.calls if role == "reader"]
    assert asked and all("breakdown_field" in u and "- dielectric_constant" not in u for u in asked)



EXTRA = "Invented: the synthetic HfO2 film kept a dielectric constant of 40.0 in a second test line."


def test_an_earlier_reading_is_checked_again_when_the_verifier_has_improved(tmp_path, monkeypatch):
    """A run reuses an earlier run's values for a paper it does not find itself. If the reading is
    cached, the paper is checked again with today's verifier, so a value an older verifier
    dropped (a quote split by a page number, 2026-12-05) is kept, with no model call."""
    import httpx
    import fakes
    from triage import config as config_mod
    from triage.graph.store import EvidenceStore
    from triage.literature import pipeline
    from triage.orchestrator.run import Run
    monkeypatch.setattr(fakes, "FULL_TEXT", fakes.FULL_TEXT.replace("<body>",
                                                                    f"<body><p>{EXTRA}</p>"))
    claims = [claim(), claim(value=40.0, snippet=EXTRA)]
    real_check = pipeline.check
    with monkeypatch.context() as m:                     # an older, stricter verifier
        m.setattr(pipeline, "check", lambda x, *a: (None, "older verifier") if x.value == 40.0
                  else real_check(x, *a))
        first = make_run(tmp_path, claims=claims)
        first.prepare("synthetic")
        first.execute()

    def values(run):
        return sorted(c.value for c in EvidenceStore(run.ws.path("evidence.sqlite")).claims()
                      if c.property == "dielectric_constant" and c.method == "literature")
    assert values(first) == [22.5]

    def no_search(request):                             # the second run does not find the paper
        if request.url.host == "api.openalex.org":
            return httpx.Response(200, json={"results": [], "meta": {"count": 0}})
        return fakes.handler(request)
    provider = FakeProvider(claims=claims)
    cfg = config_mod.load(CONFIG_DIR)
    second = Run(cfg, tmp_path, None, sleep=lambda s: None,
                 providers={r: provider for r in cfg.site.llm},
                 transport=httpx.MockTransport(no_search), env={"MP_API_KEY": "secret-test-key"})
    second.prepare("synthetic")
    second.execute()
    assert reader_calls(provider) == 0
    assert values(second) == [22.5, 40.0]               # its own reading, not the imported copy
    assert "checked again from their cached readings" in second.ws.path(
        "report_audit.md").read_text()
    assert replay(second.ws.dir, CONFIG_DIR)[0]
