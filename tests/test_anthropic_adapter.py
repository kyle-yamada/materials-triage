"""The Anthropic adapter, with a fake client: refusals, the fallback chain, the answering model."""
import httpx
import pytest
from pydantic import BaseModel

from triage.config import RoleModel
from triage.llm.adapters import AnthropicProvider, Chain, OpenAICompatibleProvider
from triage.llm.base import LLM, LLMError, LLMRefusal


class Out(BaseModel):
    n: int


class Reply:
    def __init__(self, stop="end_turn", parsed=None, model="claude-sonnet-5-5", category=None,
                 text=""):
        self.stop_reason, self.parsed_output, self.model = stop, parsed, model
        self.content = [type("T", (), {"type": "text", "text": text})()]
        self.stop_details = type("D", (), {"category": category})() if category else None
        self.usage = type("U", (), {"input_tokens": 10, "output_tokens": 2})()


class FakeClient:
    def __init__(self, outcome):
        self.outcome, self.calls = outcome, []
        self.beta = type("B", (), {"messages": self})()

    def parse(self, **kwargs):
        self.calls.append(kwargs)
        outcome = self.outcome.pop(0) if isinstance(self.outcome, list) else self.outcome
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    create = parse


def claude(outcome, model="claude-sonnet-5-5", fallbacks=(), monkeypatch=None):
    monkeypatch.setenv("FAKE_ANTHROPIC_KEY", "x")
    spec = RoleModel(provider="anthropic", model=model, api_key_env="FAKE_ANTHROPIC_KEY",
                     effort="low", fallbacks=list(fallbacks))
    p = AnthropicProvider(spec)
    p.client = FakeClient(outcome)
    return p, spec


def backup(seen):
    def handler(request):
        seen.append(request.url.host)
        return httpx.Response(200, json={"usage": {}, "choices": [
            {"finish_reason": "stop", "message": {"content": '{"n": 9}'}}]})
    spec = RoleModel(provider="openai_compatible", model="backup", base_url="https://b.invalid/v1/")
    return spec, httpx.MockTransport(handler)


def test_the_schema_and_effort_are_sent_and_the_server_fallback_is_asked_for(monkeypatch):
    p, _ = claude(Reply(parsed=Out(n=1)), monkeypatch=monkeypatch)
    out, usage = p.complete("screener", "s", "u", Out)
    sent = p.client.calls[0]
    assert out.n == 1 and usage.model is None
    assert sent["output_format"] is Out and sent["output_config"] == {"effort": "low"}
    assert sent["fallbacks"] == "default"


def test_haiku_gets_no_server_fallback(monkeypatch):
    p, _ = claude(Reply(parsed=Out(n=1), model="claude-haiku-5-5"), "claude-haiku-5-5",
                  monkeypatch=monkeypatch)
    p.complete("reader", "s", "u", Out)
    assert "fallbacks" not in p.client.calls[0]


def test_an_answer_from_the_server_side_fallback_is_recorded(monkeypatch):
    p, _ = claude(Reply(parsed=Out(n=1), model="claude-sonnet-5"), monkeypatch=monkeypatch)
    assert p.complete("reader", "s", "u", Out)[1].model == "claude-sonnet-5"


def test_a_refusal_is_never_sent_to_another_provider(monkeypatch):
    seen = []
    fb, transport = backup(seen)
    p, spec = claude(Reply(stop="refusal", category="cyber"), fallbacks=[fb], monkeypatch=monkeypatch)
    chain = Chain(p, spec)
    chain.rest = [("backup", OpenAICompatibleProvider(fb, transport, lambda s: None))]
    with pytest.raises(LLMRefusal, match="cyber"):
        chain.complete("reader", "s", "u", Out)
    assert seen == []


def test_an_overloaded_claude_moves_to_the_next_model(monkeypatch):
    import anthropic
    seen = []
    fb, transport = backup(seen)
    busy = anthropic.InternalServerError(
        "overloaded", response=httpx.Response(529, request=httpx.Request("POST", "https://x")),
        body=None)
    p, spec = claude(busy, fallbacks=[fb], monkeypatch=monkeypatch)
    chain = Chain(p, spec)
    chain.rest = [("backup", OpenAICompatibleProvider(fb, transport, lambda s: None))]
    out, usage = chain.complete("reader", "s", "u", Out)
    assert out.n == 9 and usage.model == "backup" and seen == ["b.invalid"]


def test_a_cut_off_reply_is_an_error_that_moves_on(monkeypatch):
    p, _ = claude(Reply(stop="max_tokens"), monkeypatch=monkeypatch)
    with pytest.raises(LLMError, match="cut off at the output limit"):
        p.complete("reader", "s", "u", Out)


def test_a_screener_refusal_is_a_decline_explained_by_code(tmp_path):
    from triage.planner.screening import HAZARD_REASON, screen_request

    class Refuses:
        def complete(self, *a):
            raise LLMRefusal("screener: declined")

    llm = LLM({"screener": Refuses()}, {"screener": "m"}, tmp_path / "c", tmp_path / "l.jsonl")
    s = screen_request("some request", llm)
    assert s.decision == "decline" and s.category == "hazard" and s.reason == HAZARD_REASON


def test_a_schema_too_large_for_structured_output_goes_in_the_prompt(monkeypatch):
    import anthropic
    from triage.llm.adapters import AnthropicProvider as AP
    AP._too_large.discard("Out")
    refused = anthropic.BadRequestError(
        "The compiled grammar is too large, which would cause performance issues.",
        response=httpx.Response(400, request=httpx.Request("POST", "https://x")), body=None)
    p, _ = claude([refused, Reply(text='{"n": 3}'), Reply(text='```json\n{"n": 4}\n```')],
                  monkeypatch=monkeypatch)
    assert p.complete("planner", "s", "u", Out)[0].n == 3
    assert "output_format" in p.client.calls[0] and "output_format" not in p.client.calls[1]
    assert "JSON Schema" in p.client.calls[1]["system"]
    # remembered: the next call goes straight to the prompt form
    assert p.complete("planner", "s", "u", Out)[0].n == 4 and len(p.client.calls) == 3
    AP._too_large.discard("Out")


def test_a_prompt_form_reply_that_does_not_fit_is_retried_once(monkeypatch):
    from triage.llm.adapters import AnthropicProvider as AP
    AP._too_large.add("Out")
    p, _ = claude([Reply(text='{"n": "x"}'), Reply(text='{"n": 5}')], monkeypatch=monkeypatch)
    assert p.complete("planner", "s", "u", Out)[0].n == 5
    assert p.client.calls[1]["messages"][-1]["content"].startswith("Your reply did not match")
    AP._too_large.discard("Out")


def test_without_an_anthropic_key_the_role_starts_at_its_first_fallback(monkeypatch):
    from triage.llm.adapters import _Lazy
    monkeypatch.delenv("FAKE_ANTHROPIC_KEY", raising=False)
    seen = []
    fb, transport = backup(seen)
    spec = RoleModel(provider="anthropic", model="claude-haiku-5-5",
                     api_key_env="FAKE_ANTHROPIC_KEY", fallbacks=[fb])
    lazy = _Lazy(spec)
    import triage.llm.adapters as ad
    real = ad.OpenAICompatibleProvider
    monkeypatch.setattr(ad, "_PROVIDERS", {**ad._PROVIDERS, "openai_compatible":
                        lambda s, **k: real(s, transport, lambda x: None)})
    out, usage = lazy.complete("reader", "s", "u", Out)
    assert out.n == 9 and usage.model == "backup" and seen == ["b.invalid"]
