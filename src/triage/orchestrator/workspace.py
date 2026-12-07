import hashlib
import json
import re
import secrets
import time
from pathlib import Path

RUN_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def safe_name(text: str) -> str:
    """A folder name for any candidate id (names from papers can hold slashes and the like)."""
    base = re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("._")[:40] or "x"
    return f"{base}-{hashlib.sha256(text.encode()).hexdigest()[:8]}"


class Workspace:
    def __init__(self, root: Path | str, run_id: str | None = None):
        run_id = run_id or time.strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(3)
        if not RUN_ID.match(run_id):
            raise ValueError("invalid run id")
        self.id, self.dir = run_id, Path(root) / run_id
        for sub in ("candidates", "raw", "llm_cache", "texts"):
            (self.dir / sub).mkdir(parents=True, exist_ok=True)

    def path(self, name: str) -> Path:
        return self.dir / name

    def write(self, name: str, content: str) -> None:
        p = self.path(name)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_text(content, errors="replace")     # never fail a run over one odd character
        tmp.replace(p)

    def write_json(self, name: str, data) -> None:
        self.write(name, json.dumps(data, indent=2, sort_keys=True))

    def read_json(self, name: str):
        return json.loads(self.path(name).read_text())
