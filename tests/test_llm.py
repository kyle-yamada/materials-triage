import httpx
import pytest
from pydantic import BaseModel

from triage.config import RoleModel
from triage.env import load_dotenv
from triage.llm.adapters import OpenAICompatibleProvider
from triage.llm.base import LLMError, Usage


class Out(BaseModel):
    n: int


def reply(content, finish="stop"):
    return httpx.Response(200, json={"usage": {"prompt_tokens": 3, "completion_tokens": 1},
                                     "choices": [{"finish_reason": finish,
                                                  "message": {"content": content}}]})


def provider(responses, waits):
    queue = iter(responses)
    spec = RoleModel(provider="openai_compatible", model="m", base_url="https://x.invalid/v1/")
    return OpenAICompatibleProvider(spec, httpx.MockTransport(lambda r: next(queue)), waits.append)


def test_waits_for_the_stated_delay_after_a_rate_limit():
    waits = []
    p = provider([httpx.Response(429, text='[{"retryDelay": "17s"}]'),
                  httpx.Response(503, headers={"retry-after": "3"}), reply('{"n": 1}')], waits)
    assert p.complete("reader", "s", "u", Out)[0].n == 1
    assert waits == [17.0, 3.0]


@pytest.mark.parametrize("response", [
    httpx.Response(401, text="bad key"),
    httpx.Response(429, text='{"retryDelay": "3600s"}')])   # daily quota: do not wait
def test_gives_up_at_once_when_waiting_cannot_help(response):
    waits = []
    with pytest.raises(LLMError):
        provider([response], waits).complete("reader", "s", "u", Out)
    assert waits == []


def test_retries_invalid_output_once_and_counts_both_calls():
    out, usage = provider([reply('{"x": 1}'), reply('```json\n{"n": 2}\n```')], []).complete(
        "reader", "s", "u", Out)
    assert out.n == 2 and usage.input_tokens == 6
    with pytest.raises(LLMError):
        provider([reply("no"), reply("no")], []).complete("reader", "s", "u", Out)


def test_missing_key_is_reported(monkeypatch):
    monkeypatch.delenv("NOPE_KEY", raising=False)
    with pytest.raises(LLMError, match="NOPE_KEY"):
        OpenAICompatibleProvider(RoleModel(provider="openai_compatible", model="m",
                                           base_url="https://x.invalid", api_key_env="NOPE_KEY"))


def test_dotenv_does_not_override_the_shell(tmp_path, monkeypatch):
    import os
    monkeypatch.setenv("T_A", "shell")
    monkeypatch.delenv("T_B", raising=False)
    (tmp_path / ".env").write_text('# c\nT_A=file\nexport T_B="two"\n')
    load_dotenv(tmp_path / ".env")
    assert (os.environ["T_A"], os.environ["T_B"]) == ("shell", "two")
    monkeypatch.delenv("T_B")


def test_a_dropped_connection_is_retried_then_reported():
    waits, calls = [], []

    def handler(request):
        calls.append(1)
        if len(calls) < 3:
            raise httpx.RemoteProtocolError("server disconnected", request=request)
        return reply('{"n": 4}')

    spec = RoleModel(provider="openai_compatible", model="m", base_url="https://x.invalid/v1/")
    p = OpenAICompatibleProvider(spec, httpx.MockTransport(handler), waits.append)
    assert p.complete("planner", "s", "u", Out)[0].n == 4 and waits == [5.0, 10.0]

    def always(request):
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(LLMError):
        OpenAICompatibleProvider(spec, httpx.MockTransport(always), waits.append).complete(
            "planner", "s", "u", Out)


def test_a_reasoning_block_before_the_json_is_skipped():
    from triage.llm.adapters import _unfence
    assert _unfence('<thought>weighing it</thought>\n{"a": 1}') == '{"a": 1}'
    assert _unfence('Sure. {"a": {"b": 2}} done') == '{"a": {"b": 2}}'
    assert _unfence('```json\n{"a": 1}\n```') == '{"a": 1}'


def fallback_provider(primary_status, body=""):
    import json as _json
    seen = []

    def handler(request):
        model = _json.loads(request.content)["model"]
        seen.append(model)
        if model == "primary":
            return httpx.Response(primary_status, text=body or "busy")
        return reply('{"n": 7}')

    spec = RoleModel(provider="openai_compatible", model="primary", fallback_model="backup",
                     base_url="https://x.invalid/v1/")
    return OpenAICompatibleProvider(spec, httpx.MockTransport(handler), lambda s: None), seen


def test_an_overloaded_model_falls_back_and_says_so():
    p, seen = fallback_provider(503)
    out, usage = p.complete("reader", "s", "u", Out)
    assert out.n == 7 and usage.model == "backup"
    assert seen.count("primary") == OpenAICompatibleProvider.MAX_TRIES and seen[-1] == "backup"


def test_a_used_up_daily_quota_falls_back_at_once():
    p, seen = fallback_provider(429, '{"error": "quota exceeded: GenerateRequestsPerDay"}')
    out, usage = p.complete("reader", "s", "u", Out)
    assert usage.model == "backup" and seen == ["primary", "backup"]


def test_without_a_fallback_the_error_stands():
    spec = RoleModel(provider="openai_compatible", model="primary", base_url="https://x.invalid/v1/")
    p = OpenAICompatibleProvider(spec, httpx.MockTransport(lambda r: httpx.Response(503, text="busy")),
                                 lambda s: None)
    with pytest.raises(LLMError, match="503"):
        p.complete("reader", "s", "u", Out)


def chain_provider():
    import json as _json
    seen = []

    def handler(request):
        model = _json.loads(request.content)["model"]
        seen.append((request.url.host, model))
        if model == "primary":
            return httpx.Response(429, text='{"error": "GenerateRequestsPerDay exceeded"}')
        return reply('{"n": 3}')

    small = RoleModel(provider="openai_compatible", model="fast", base_url="https://fast.invalid/v1/",
                      tokens_per_minute=200)
    big = RoleModel(provider="openai_compatible", model="slow", base_url="https://slow.invalid/v1/")
    spec = RoleModel(provider="openai_compatible", model="primary", base_url="https://x.invalid/v1/",
                     fallbacks=[small, big])
    return OpenAICompatibleProvider(spec, httpx.MockTransport(handler), lambda s: None), seen


def test_the_chain_skips_a_model_whose_token_limit_is_too_small():
    p, seen = chain_provider()
    _, usage = p.complete("reader", "s", "u" * 2000, Out)      # about 600 tokens
    assert usage.model == "slow" and ("fast.invalid", "fast") not in seen


def test_a_small_request_goes_to_the_first_fallback():
    p, seen = chain_provider()
    _, usage = p.complete("reader", "s", "u", Out)
    assert usage.model == "fast" and seen[-1] == ("fast.invalid", "fast")


def test_a_reply_cut_off_moves_to_the_next_model():
    import json as _json

    def handler(request):
        model = _json.loads(request.content)["model"]
        return reply('{"n": 1', "length") if model == "primary" else reply('{"n": 2}')

    spec = RoleModel(provider="openai_compatible", model="primary", base_url="https://x.invalid/v1/",
                     fallbacks=[RoleModel(provider="openai_compatible", model="next",
                                          base_url="https://y.invalid/v1/")])
    out, usage = OpenAICompatibleProvider(spec, httpx.MockTransport(handler),
                                          lambda s: None).complete("scope", "s", "u", Out)
    assert out.n == 2 and usage.model == "next"


def timeout_provider(models_that_hang):
    import json as _json
    seen = []

    def handler(request):
        model = _json.loads(request.content)["model"]
        seen.append(model)
        if model in models_that_hang:
            raise httpx.ReadTimeout("slow", request=request)
        return reply('{"n": 7}')

    spec = RoleModel(provider="openai_compatible", model="primary", fallback_model="backup",
                     base_url="https://x.invalid/v1/")
    return OpenAICompatibleProvider(spec, httpx.MockTransport(handler), lambda s: None), seen


def test_a_timeout_moves_to_the_next_model_without_retrying():
    p, seen = timeout_provider({"primary"})
    out, usage = p.complete("reader", "s", "u", Out)
    assert out.n == 7 and usage.model == "backup" and seen == ["primary", "backup"]


def test_a_timeout_on_every_model_is_reported_as_a_timeout():
    from triage.llm.base import LLMTimeout
    p, _ = timeout_provider({"primary", "backup"})
    with pytest.raises(LLMTimeout):
        p.complete("reader", "s", "u", Out)


def test_null_conditions_from_a_reader_mean_none():
    from triage.literature.reader import ReaderOutput
    out = ReaderOutput.model_validate({"claims": [{
        "material_name": "SnSe", "property": "zT", "value": 2.6, "unit": "", "evidence_type":
        "experimental", "from_this_work": True, "conditions": None, "snippet": "zT of 2.6"}]})
    assert out.claims[0].conditions == []


def test_a_borderline_request_is_sent_and_moves_on_if_refused():
    import json as _json
    seen = []

    def handler(request):
        model = _json.loads(request.content)["model"]
        seen.append(model)
        return (httpx.Response(413, text="request too large") if model == "border"
                else reply('{"n": 4}'))

    small = RoleModel(provider="openai_compatible", model="border", base_url="https://border.invalid/v1/",
                      tokens_per_minute=200)
    big = RoleModel(provider="openai_compatible", model="slow", base_url="https://slow.invalid/v1/")
    spec = RoleModel(provider="openai_compatible", model="border", base_url="https://border.invalid/v1/",
                     tokens_per_minute=200, fallbacks=[big])
    p = OpenAICompatibleProvider(spec, httpx.MockTransport(handler), lambda s: None)
    _, usage = p.complete("planner", "s", "u" * 650, Out)    # about 200 tokens: sent, refused
    assert seen[0] == "border" and usage.model == "slow"


def test_a_shared_cache_answers_a_second_run_and_is_copied_into_it(tmp_path):
    from triage.llm.base import LLM

    class Counting:
        calls = 0

        def complete(self, role, system, user, schema):
            Counting.calls += 1
            return schema(n=5), Usage()

    def llm(run, replay=False):
        return LLM({"reader": Counting()}, {"reader": "m"}, tmp_path / run / "cache",
                   tmp_path / run / "log.jsonl", replay, shared_cache=tmp_path / "shared")

    assert llm("a").complete("reader", "s", "u", Out).n == 5
    assert llm("b").complete("reader", "s", "u", Out).n == 5 and Counting.calls == 1
    # run b now holds its own copy, so it replays without the shared cache
    assert llm("b", replay=True).complete("reader", "s", "u", Out).n == 5
    # a replay never reads the shared cache
    with pytest.raises(LLMError, match="replay"):
        llm("c", replay=True).complete("reader", "s", "u", Out)
