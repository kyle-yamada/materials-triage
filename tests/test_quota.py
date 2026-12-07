import httpx
import pytest
from fakes import CONFIG_DIR, FakeProvider, make_run
from pydantic import BaseModel

from triage import config as config_mod
from triage.config import RoleModel
from triage.evaluation import fit_to_quota, load_queries, request_bound, run_evals
from triage.llm.adapters import OpenAICompatibleProvider
from triage.llm.base import LLMError
from triage.llm.quota import DailyQuotaExceeded, Ledger


class Out(BaseModel):
    n: int


OK = lambda: httpx.Response(200, json={"choices": [{"message": {"content": '{"n": 1}'}}]})
DAILY = lambda: httpx.Response(429, text='{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier",'
                                         ' "retryDelay": "13474s"}')


def provider(responses, ledger, waits, sent):
    queue = iter(responses)

    def handler(request):
        sent.append(1)
        return next(queue)

    spec = RoleModel(provider="openai_compatible", model="m", base_url="https://x.invalid/v1")
    return OpenAICompatibleProvider(spec, httpx.MockTransport(handler), waits.append, ledger)


def test_requests_are_counted_and_the_limit_stops_before_sending(tmp_path):
    ledger, sent = Ledger({"m": 2}, tmp_path / "u.json"), []
    p = provider([OK(), OK(), OK()], ledger, [], sent)
    p.complete("r", "s", "u", Out)
    p.complete("r", "s", "u", Out)
    with pytest.raises(DailyQuotaExceeded):
        p.complete("r", "s", "u", Out)
    assert len(sent) == 2 and ledger.used("m") == 2


def test_the_providers_daily_limit_stops_at_once_and_is_remembered(tmp_path):
    ledger, waits, sent = Ledger({}, tmp_path / "u.json"), [], []
    p = provider([DAILY(), OK()], ledger, waits, sent)
    for _ in range(2):
        with pytest.raises(DailyQuotaExceeded):
            p.complete("r", "s", "u", Out)
    assert len(sent) == 1 and waits == [] and ledger.remaining("m") == 0


def test_a_per_minute_limit_is_still_waited_out(tmp_path):
    waits = []
    p = provider([httpx.Response(429, text='{"quotaId": "PerMinute", "retryDelay": "7s"}'), OK()],
                 Ledger({}, tmp_path / "u.json"), waits, [])
    assert p.complete("r", "s", "u", Out)[0].n == 1 and waits == [7.0]


def test_the_count_resets_on_a_new_day(tmp_path):
    day = ["2000-01-01"]
    ledger = Ledger({"m": 1}, tmp_path / "u.json", day=lambda: day[0])
    ledger.count("m")
    ledger.exhaust("m")
    assert ledger.remaining("m") == 0
    day[0] = "2000-01-02"
    assert ledger.remaining("m") == 1


def test_a_daily_limit_cannot_be_skipped_like_an_ordinary_model_error(tmp_path):
    assert not issubclass(DailyQuotaExceeded, LLMError)

    class Exhausted(FakeProvider):
        def complete(self, role, system, user, schema):
            if role == "reader":
                raise DailyQuotaExceeded("synthetic")
            return super().complete(role, system, user, schema)

    run = make_run(tmp_path, provider=Exhausted())
    run.prepare("synthetic")
    with pytest.raises(DailyQuotaExceeded):
        run.execute()
    assert run.ws.read_json("status.json")["state"] == "failed"
    assert not run.ws.path("report_pi.md").exists()


def no_fallback(cfg):
    for spec in cfg.site.llm.values():
        spec.fallback_model, spec.fallbacks = None, []
    return cfg


def test_a_large_run_is_sized_to_what_is_left(tmp_path):
    cfg = no_fallback(config_mod.load(CONFIG_DIR))
    gate = load_queries()
    model = cfg.site.llm["reader"].model
    bound = max(request_bound(gate[0], cfg).values())
    ledger = Ledger({m.model: bound + 3 for m in cfg.site.llm.values()}, tmp_path / "u.json")
    fits, skipped = fit_to_quota(gate, cfg, ledger)
    assert fits and skipped and len(fits) + len(skipped) == len(gate)
    ledger.exhaust(model)
    assert all(model not in request_bound(q, cfg) for q in fit_to_quota(gate, cfg, ledger)[0])


def test_eval_stops_at_the_limit_and_says_the_result_is_incomplete(tmp_path, capsys):
    class Exhausted(FakeProvider):
        def complete(self, role, system, user, schema):
            raise DailyQuotaExceeded("synthetic")

    code = run_evals(str(CONFIG_DIR), str(tmp_path), ["lims_and_sputter", "pi_oxide_dielectric"],
                     make_run=lambda: make_run(tmp_path, provider=Exhausted()),
                     ledger=Ledger({}, tmp_path / "u.json"))
    out = capsys.readouterr().out
    assert code == 1 and "STOPPED" in out and "2 NOT RUN" in out


def test_a_fallback_with_no_limit_keeps_every_query_in(tmp_path):
    cfg = config_mod.load(CONFIG_DIR)
    # every pipeline role (the chat assistant runs on Claude only, outside the pipeline)
    assert all(spec.fallbacks for role, spec in cfg.site.llm.items() if role != "assistant")
    gate = load_queries()
    ledger = Ledger({m.model: 1 for m in cfg.site.llm.values()}, tmp_path / "u.json")
    fits, skipped = fit_to_quota(gate, cfg, ledger)
    assert len(fits) == len(gate) and not skipped
