import json
import os
import re
import threading
import time

import httpx
from pydantic import ValidationError

from ..config import RoleModel, SiteConfig
from .base import LLMError, LLMRefusal, LLMTimeout, Provider, Usage
from .quota import DailyQuotaExceeded, Ledger

# Models that accept the server-side refusal fallback.
_FALLBACK_MODELS = ("claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5", "claude-fable-5")


class AnthropicProvider:
    # Schemas the API refused to compile for structured output (too large): these are sent in
    # the prompt instead, and the reply is validated by code.
    _too_large: set[str] = set()

    def __init__(self, spec: RoleModel):
        import anthropic
        if spec.api_key_env and not os.environ.get(spec.api_key_env):
            raise LLMError(f"{spec.api_key_env} is not set (add it to .env)")
        self.spec = spec
        key = os.environ.get(spec.api_key_env) if spec.api_key_env else None
        # The SDK's default (10 minutes, retried twice) let one stalled call hold a run for half
        # an hour. Haiku answers the high-volume reads in seconds; the planner and the chat think
        # for longer (a planner call ran past 3 minutes), so they get more time and one retry.
        quick = "haiku" in spec.model
        opts = {"timeout": 180.0 if quick else 600.0, "max_retries": 2 if quick else 1}
        self.client = anthropic.Anthropic(api_key=key, **opts) if key else anthropic.Anthropic(**opts)

    def complete(self, role, system, user, schema):
        if schema.__name__ in self._too_large:
            return self._complete_in_prompt(role, system, user, schema)
        try:
            return self._complete_structured(role, system, user, schema)
        except LLMError as e:
            if "grammar is too large" not in str(e):
                raise
            self._too_large.add(schema.__name__)
            return self._complete_in_prompt(role, system, user, schema)

    def _request(self, role, **kwargs):
        import anthropic
        if self.spec.effort:
            kwargs["output_config"] = {**kwargs.get("output_config", {}), "effort": self.spec.effort}
        if self.spec.model.startswith(_FALLBACK_MODELS):
            # A refusal is re-run on the model Anthropic routes it to, inside the same call.
            kwargs.update(betas=["server-side-fallback-2026-07-01"], fallbacks="default")
        try:
            call = (self.client.beta.messages.parse if "output_format" in kwargs
                    else self.client.beta.messages.create)
            r = call(model=self.spec.model, max_tokens=16000, **kwargs)
        except anthropic.APITimeoutError as e:
            raise LLMTimeout(f"{role}: {self.spec.model} timed out") from e
        except anthropic.APIConnectionError as e:
            raise LLMError(f"{role}: HTTP 503: connection failed: {e}") from e
        except anthropic.APIStatusError as e:
            # Status in the message, so the chain moves on for 413/429/5xx and stops for others.
            raise LLMError(f"{role}: HTTP {e.status_code}: {str(e)[:300]}") from e
        if r.stop_reason == "refusal":
            details = getattr(r, "stop_details", None)
            category = getattr(details, "category", None) if details else None
            raise LLMRefusal(f"{role}: {r.model} declined (safety category: {category or 'none given'})")
        if r.stop_reason == "max_tokens":
            raise LLMError(f"{role}: reply was cut off at the output limit")
        return r

    def _usage(self, r) -> Usage:
        return Usage(input_tokens=r.usage.input_tokens, output_tokens=r.usage.output_tokens,
                     model=r.model if r.model != self.spec.model else None)

    def _complete_in_prompt(self, role, system, user, schema):
        system = (f"{system}\n\nReply with one JSON object matching this JSON Schema, and "
                  f"nothing else:\n{json.dumps(schema.model_json_schema())}")
        messages = [{"role": "user", "content": user}]
        usage = Usage()
        for attempt in (1, 2):             # one retry when the reply does not fit the schema
            r = self._request(role, system=system, messages=messages)
            u = self._usage(r)
            usage.input_tokens += u.input_tokens
            usage.output_tokens += u.output_tokens
            usage.model = u.model
            text = "".join(b.text for b in r.content if getattr(b, "type", "") == "text")
            try:
                return schema.model_validate_json(_unfence(text)), usage
            except ValidationError as e:
                if attempt == 2:
                    raise LLMError(f"{role}: invalid reply: {e}") from e
                messages = messages + [{"role": "assistant", "content": text},
                                       {"role": "user", "content":
                    f"Your reply did not match the schema ({str(e)[:500]}). "
                    "Reply again with only the corrected JSON object."}]

    def _complete_structured(self, role, system, user, schema):
        # parse() sends the schema as output_config.format, merged with the effort setting.
        try:
            r = self._request(role, system=system, messages=[{"role": "user", "content": user}],
                              output_format=schema)
        except ValidationError as e:
            raise LLMError(f"{role}: invalid reply: {e}") from e
        if r.parsed_output is None:
            raise LLMError(f"{role}: invalid reply: no structured output")
        return r.parsed_output, self._usage(r)


def movable(e: Exception) -> bool:
    """Whether a failed request should go on to the next model in the chain. A refusal never is."""
    if isinstance(e, LLMRefusal):
        return False
    return isinstance(e, (DailyQuotaExceeded, LLMTimeout)) or bool(re.search(
        r"HTTP (413|429|500|502|503|504|529)|cut off at the output limit", str(e)))


class Chain:
    """A first model from one provider, then the spec's fallbacks (any provider) in order."""

    def __init__(self, first, spec: RoleModel, ledger: Ledger | None = None):
        self.first, self.spec, self.ledger = first, spec, ledger
        self.rest: list | None = None

    def complete(self, role, system, user, schema):
        if self.rest is None:
            self.rest = []
            for fb in self.spec.fallbacks:
                try:
                    kwargs = {"ledger": self.ledger} if fb.provider == "openai_compatible" else {}
                    self.rest.append((fb.model, _PROVIDERS[fb.provider](fb, **kwargs)))
                except LLMError:
                    continue                        # e.g. its key is not set: skip it
        errors = []
        # No first model when it could not be set up (e.g. its key is not set).
        steps = ([(self.spec.model, self.first)] if self.first else []) + self.rest
        if not steps:
            raise LLMError(f"{role}: no model is set up (check the keys in .env)")
        for i, (model, provider) in enumerate(steps):
            try:
                result, usage = provider.complete(role, system, user, schema)
            except (LLMError, DailyQuotaExceeded) as e:
                if not movable(e) or i == len(steps) - 1:
                    raise
                errors.append(f"{model}: {str(e)[:120]}")
                continue
            if model != self.spec.model and not usage.model:
                usage.model = model
            return result, usage
        raise LLMError(f"{role}: no model could take the request: " + " | ".join(errors))


class OpenAICompatibleProvider:
    """Any /chat/completions endpoint with JSON mode: Gemini, local servers and others."""

    MAX_TRIES = 5          # per request, for rate limits and server errors
    MAX_WAIT = 90.0        # a longer wait means a daily quota: give up instead
    _last_call: dict[tuple[str, str], float] = {}   # shared by roles that use the same model
    _tokens: dict[tuple[str, str], list[tuple[float, int]]] = {}   # (time, tokens) in the last minute
    _pace_locks: dict[tuple[str, str], threading.Lock] = {}
    _locks_guard = threading.Lock()

    def __init__(self, spec: RoleModel, transport: httpx.BaseTransport | None = None,
                 sleep=time.sleep, ledger: Ledger | None = None):
        if not spec.base_url:
            raise LLMError("openai_compatible needs base_url")
        if spec.api_key_env and not os.environ.get(spec.api_key_env):
            raise LLMError(f"{spec.api_key_env} is not set (add it to .env)")
        self.spec, self.sleep, self.ledger = spec, sleep, ledger
        self.transport = transport
        self.http = httpx.Client(timeout=300, transport=transport)
        self._chain: list | None = None

    def _pace(self, model: str, tokens: int = 0) -> None:
        # One lock per model: parallel readers wait their turn here, and the request itself
        # is sent outside the lock.
        key = (self.spec.base_url, model)
        with self._locks_guard:
            lock = self._pace_locks.setdefault(key, threading.Lock())
        with lock:
            self._pace_locked(model, tokens)

    def _pace_locked(self, model: str, tokens: int) -> None:
        if self.spec.tokens_per_minute and tokens:
            key = (self.spec.base_url, model)
            window = self._tokens.setdefault(key, [])
            while True:
                now = time.monotonic()
                window[:] = [(t, n) for t, n in window if now - t < 60]
                if sum(n for _, n in window) + tokens <= self.spec.tokens_per_minute or not window:
                    break
                self.sleep(max(0.5, 60 - (now - window[0][0])))
            window.append((time.monotonic(), tokens))
        if not self.spec.requests_per_minute:
            return
        key = (self.spec.base_url, model)
        wait = self._last_call.get(key, -1e9) + 60 / self.spec.requests_per_minute - time.monotonic()
        if wait > 0:
            self.sleep(wait)
        self._last_call[key] = time.monotonic()

    def _post(self, role: str, body: dict) -> dict:
        key = os.environ.get(self.spec.api_key_env or "", "")
        model = body["model"]
        tokens = _estimate_tokens(*(m["content"] for m in body["messages"]))
        tries = self.spec.max_tries or self.MAX_TRIES
        for attempt in range(1, tries + 1):
            if self.ledger:
                self.ledger.check(model)
            self._pace(model, tokens)
            try:
                r = self.http.post(f"{self.spec.base_url.rstrip('/')}/chat/completions", json=body,
                                   headers={"Authorization": f"Bearer {key}"} if key else {})
            except (httpx.RemoteProtocolError, httpx.ConnectError) as e:
                # A dropped or refused connection is usually momentary.
                if attempt == tries:
                    raise LLMError(f"{role}: {type(e).__name__}: {e}") from e
                self.sleep(min(5.0 * 2 ** (attempt - 1), 60.0))
                continue
            except httpx.TimeoutException as e:
                raise LLMTimeout(f"{role}: {model} timed out: {type(e).__name__}") from e
            except httpx.HTTPError as e:
                raise LLMError(f"{role}: {type(e).__name__}: {e}") from e
            if r.status_code == 200:
                if self.ledger:
                    self.ledger.count(model)
                return r.json()
            if r.status_code == 429 and _daily_limit(r):
                if self.ledger:
                    self.ledger.exhaust(model)
                raise DailyQuotaExceeded(f"{role}: the provider says the daily request limit for "
                                         f"{model} is used up: {r.text[:300]}")
            wait = _retry_after(r) or min(5.0 * 2 ** (attempt - 1), 60.0)
            if (r.status_code not in (429, 500, 502, 503, 504) or attempt == tries
                    or wait > self.MAX_WAIT):
                raise LLMError(f"{role}: HTTP {r.status_code}: {r.text[:500]}")
            self.sleep(wait)

    def chain(self) -> list[tuple["OpenAICompatibleProvider", str]]:
        """(provider, model) in the order they are tried."""
        if self._chain is None:
            self._chain = [(self, self.spec.model)]
            if self.spec.fallback_model:
                self._chain.append((self, self.spec.fallback_model))
            for fb in self.spec.fallbacks:
                try:
                    p = OpenAICompatibleProvider(fb, self.transport, self.sleep, self.ledger)
                except LLMError:
                    continue                    # e.g. its key is not set: skip it
                self._chain.append((p, fb.model))
                if fb.fallback_model:
                    self._chain.append((p, fb.fallback_model))
        return self._chain

    def complete(self, role, system, user, schema):
        """The role's model, then each fallback in turn when one is out of quota, stays
        unavailable after retries, or cannot take a request this large."""
        size = _estimate_tokens(system, user, schema)
        errors = []
        for provider, model in self.chain():
            limit = provider.spec.tokens_per_minute
            # The estimate runs high (about 1.4x Groq's count for the planner), so only a
            # request well over the allowance is skipped unsent; a provider that refuses a
            # borderline one answers 413 or 429, and the request moves on.
            if limit and size > SKIP_FACTOR * limit:
                errors.append(f"{model}: request of about {size} tokens exceeds its "
                              f"{limit} tokens per minute")
                continue
            try:
                result, usage = provider._complete(model, role, system, user, schema)
            except (LLMError, DailyQuotaExceeded) as e:
                if not movable(e) or (provider, model) == self.chain()[-1]:
                    raise
                errors.append(f"{model}: {str(e)[:120]}")
                continue
            if model != self.spec.model:
                usage.model = model
            return result, usage
        raise LLMError(f"{role}: no model could take the request: " + " | ".join(errors))

    def _complete(self, model, role, system, user, schema):
        system = (f"{system}\n\nReply with one JSON object matching this JSON Schema:\n"
                  f"{json.dumps(schema.model_json_schema())}")
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        body = {"model": model, "response_format": {"type": "json_object"},
                "messages": messages}
        if self.spec.effort and model == self.spec.model:
            body["reasoning_effort"] = self.spec.effort
        usage = Usage()
        for attempt in (1, 2):             # one retry when the reply does not fit the schema
            try:
                data = self._post(role, body)
                u = data.get("usage") or {}
                usage.input_tokens += u.get("prompt_tokens", 0)
                usage.output_tokens += u.get("completion_tokens", 0)
                choice = data["choices"][0]
                text = choice["message"]["content"] or ""
                if choice.get("finish_reason") == "length":
                    raise LLMError(f"{role}: reply was cut off at the output limit")
                return schema.model_validate_json(_unfence(text)), usage
            except (ValidationError, KeyError, IndexError, ValueError) as e:
                if attempt == 2:
                    raise LLMError(f"{role}: invalid reply: {type(e).__name__}: {e}") from e
                body["messages"] = messages + [{"role": "user", "content":
                    f"Your previous reply did not match the schema ({str(e)[:500]}). "
                    "Reply again with only the corrected JSON object."}]


SKIP_FACTOR = 1.25


def _estimate_tokens(*parts) -> int:
    """A rough count (about 3.5 characters a token), enough to respect per-minute limits."""
    text = "".join(p if isinstance(p, str) else json.dumps(p.model_json_schema()) for p in parts)
    return int(len(text) / 3.5) + 1


def _retry_after(r: httpx.Response) -> float | None:
    """Seconds from the Retry-After header or a "retryDelay": "37s" field in the body."""
    header = r.headers.get("retry-after", "")
    if header.isdigit():
        return float(header)
    m = re.search(r'"retryDelay"\s*:\s*"(\d+(?:\.\d+)?)s"', r.text)
    return float(m.group(1)) if m else None


def _daily_limit(r: httpx.Response) -> bool:
    """A per-day quota, as opposed to a per-minute one that is worth waiting out."""
    return bool(re.search(r"PerDay|requests per day", r.text, re.I))


def _unfence(text: str) -> str:
    """The JSON object in a reply: without a code fence, and after any reasoning block some
    models write first."""
    text = re.sub(r"<(thought|think|thinking)>.*?</\1>", "", text, flags=re.S).strip()
    m = re.fullmatch(r"\s*```(?:json)?\s*(.*?)\s*```\s*", text, re.S)
    if m:
        return m.group(1)
    if not text.startswith("{") and "{" in text:
        return text[text.index("{"):text.rindex("}") + 1]
    return text


_PROVIDERS = {"anthropic": AnthropicProvider, "openai_compatible": OpenAICompatibleProvider}


class _Lazy:
    """Build the client on first live call, so replay needs no credentials."""

    def __init__(self, spec: RoleModel, ledger: Ledger | None = None):
        self.spec, self.ledger, self._p = spec, ledger, None

    def complete(self, *args):
        if self._p is None:
            kwargs = {"ledger": self.ledger} if self.spec.provider == "openai_compatible" else {}
            try:
                self._p = _PROVIDERS[self.spec.provider](self.spec, **kwargs)
            except LLMError:
                if not self.spec.fallbacks:
                    raise
                self._p = None                   # e.g. no key: start at the first fallback
            # The OpenAI-compatible provider runs its own chain (with token-size checks);
            # any other provider gets the generic one when the role has fallbacks.
            if self._p is None or (self.spec.provider != "openai_compatible"
                                   and self.spec.fallbacks):
                self._p = Chain(self._p, self.spec, self.ledger)
        return self._p.complete(*args)


def providers_for(site: SiteConfig) -> dict[str, Provider]:
    unknown = {s.provider for s in site.llm.values()} - set(_PROVIDERS)
    if unknown:
        raise LLMError(f"unknown providers: {sorted(unknown)}")
    ledger = Ledger(site.daily_request_limits)
    return {role: _Lazy(spec, ledger) for role, spec in site.llm.items()}
