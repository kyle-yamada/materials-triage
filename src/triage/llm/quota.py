"""Counts this app's model requests per day and stops when a daily limit is reached.

Only requests made through this app are counted: other users of the same API project are
invisible here, so the provider's own limit error is also honoured and remembered.
"""
import json
import os
import threading
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

RESET_ZONE = ZoneInfo("America/Los_Angeles")      # Gemini daily quotas reset at midnight Pacific
DEFAULT_PATH = Path(__file__).resolve().parents[3] / "runs" / "usage.json"
_lock = threading.Lock()


class DailyQuotaExceeded(RuntimeError):
    """Not an LLMError on purpose: no step may skip it and carry on."""


def today() -> str:
    return datetime.now(RESET_ZONE).date().isoformat()


class Ledger:
    def __init__(self, limits: dict[str, int] | None = None, path: Path | str | None = None,
                 day=today):
        self.limits = limits or {}
        self.path = Path(path or os.environ.get("TRIAGE_USAGE_FILE") or DEFAULT_PATH)
        self.day = day

    def _load(self) -> dict:
        data = json.loads(self.path.read_text()) if self.path.exists() else {}
        return data if data.get("day") == self.day() else {
            "day": self.day(), "requests": {}, "exhausted": []}

    def _save(self, data: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps(data, indent=2))
        tmp.replace(self.path)

    def used(self, model: str) -> int:
        return self._load()["requests"].get(model, 0)

    def remaining(self, model: str) -> int | None:
        """None when no limit is configured and the provider has not reported one."""
        data = self._load()
        if model in data["exhausted"]:
            return 0
        limit = self.limits.get(model)
        return None if limit is None else max(0, limit - data["requests"].get(model, 0))

    def check(self, model: str) -> None:
        if self.remaining(model) == 0:
            raise DailyQuotaExceeded(
                f"daily request limit reached for {model} ({self.used(model)} counted by this app "
                "today). It resets at midnight Pacific time.")

    def count(self, model: str) -> None:
        with _lock:
            data = self._load()
            data["requests"][model] = data["requests"].get(model, 0) + 1
            self._save(data)

    def exhaust(self, model: str) -> None:
        with _lock:
            data = self._load()
            if model not in data["exhausted"]:
                data["exhausted"].append(model)
            self._save(data)
