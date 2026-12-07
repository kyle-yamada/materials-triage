"""Provider-agnostic LLM interface. Everything that feeds code is schema-validated.

Responses are cached by a hash of the full request, so a run replays without a model.
"""
import hashlib
import json
import threading
import time
from pathlib import Path
from typing import Protocol, TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


class LLMError(RuntimeError):
    pass


class RunStopped(BaseException):
    """The scientist asked to stop the run. Deliberately not an Exception: steps that carry on
    past a failed call must not carry on past this."""


class LLMRefusal(LLMError):
    """The model declined on safety grounds. Never sent on to another provider: the screener
    treats it as a decline, other steps skip the item with a note."""


class LLMTimeout(LLMError):
    """No reply within the time limit. The step is skipped (with a note), not failed."""


class Usage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    model: str | None = None       # set when another model than the role's answered
    seconds: float = 0.0           # wall time of the call, waits for rate limits included


class Provider(Protocol):
    def complete(self, role: str, system: str, user: str, schema: type[T]) -> tuple[T, Usage]: ...


class LLM:
    def __init__(self, providers: dict[str, Provider], models: dict[str, str],
                 cache_dir: Path, log_path: Path, replay: bool = False,
                 shared_cache: Path | None = None):
        self.providers, self.models, self.replay = providers, models, replay
        self.cache_dir, self.log_path = Path(cache_dir), Path(log_path)
        self.should_stop = None        # set by a run: checked before each model call
        # Opt-in, for repeated evaluation runs: responses to identical requests are reused
        # across runs, so a rerun pays only for requests whose input changed. Never in replay.
        self.shared_cache = None if replay or shared_cache is None else Path(shared_cache)
        if self.shared_cache:
            self.shared_cache.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()

    @property
    def last_fallback(self) -> bool:
        """Whether this thread's last call was answered by a fallback model."""
        return getattr(self._local, "fallback", False)

    @last_fallback.setter
    def last_fallback(self, value: bool) -> None:
        self._local.fallback = value

    def complete(self, role: str, system: str, user: str, schema: type[T]) -> T:
        blob = json.dumps([role, self.models[role], system, user, schema.model_json_schema()],
                          sort_keys=True)
        name = f"{hashlib.sha256(blob.encode()).hexdigest()}.json"
        path = self.cache_dir / name
        shared = self.shared_cache / name if self.shared_cache else None
        if not path.exists() and shared and shared.exists():
            path.write_text(shared.read_text())      # copied in, so the run replays on its own
        if path.exists():
            self._log(role, Usage(), cached=True)
            self.last_fallback = False
            return schema.model_validate_json(path.read_text())
        if self.replay:
            raise LLMError(f"replay: no cached {role} response")
        if self.should_stop and self.should_stop():
            raise RunStopped()
        start = time.monotonic()
        result, usage = self.providers[role].complete(role, system, user, schema)
        usage.seconds = round(time.monotonic() - start, 1)
        path.write_text(result.model_dump_json())
        if shared:
            shared.write_text(result.model_dump_json())
        self._log(role, usage, cached=False)
        self.last_fallback = bool(usage.model and usage.model != self.models[role])
        return result

    def _log(self, role: str, usage: Usage, cached: bool) -> None:
        with self.log_path.open("a") as f:
            data = usage.model_dump()
            data["model"] = data["model"] or self.models[role]
            data["fallback"] = data["model"] != self.models[role]
            f.write(json.dumps({"role": role, "cached": cached, **data}) + "\n")
