"""Site-level cache of paper readings, shared across runs (design note §4).

A reading is reused only when the paper text shown, the reader's instructions and output
schema, and the model all match. Claims are stored per requested property, so a later run that
needs other properties reads only those. Every reading a run uses is also copied into the run
folder, which keeps the run replayable without the site cache.
"""
import hashlib
import json
import os
import re
from pathlib import Path

from ..registry import PropertyEntry
from ..units import canon
from .reader import SYSTEM, ExtractedClaim, ReaderOutput

# Changes whenever the reader's prompt or output schema changes, so old readings are not reused.
READER_VERSION = hashlib.sha256(
    (SYSTEM + json.dumps(ReaderOutput.model_json_schema(), sort_keys=True)).encode()).hexdigest()[:12]
DEFAULT_SITE = Path(__file__).resolve().parents[3] / "site"


def site_dir(configured: str | None = None) -> Path:
    return Path(os.environ.get("TRIAGE_SITE_DIR") or configured or DEFAULT_SITE)


def signature(p: PropertyEntry) -> str:
    """What identifies the property for the reader: its name, unit and the conditions it must
    record. Wording the planner varies from run to run (definition, synonyms, unit spelling)
    does not count, or nothing drafted per run could ever be reused."""
    data = [p.name, canon(p.unit).lower(), sorted(p.conditions + p.separate_by)]
    return hashlib.sha256(json.dumps(data).encode()).hexdigest()[:16]


class ReaderCache:
    def __init__(self, run_dir: Path, model: str, shared: Path | None):
        self.run_dir = Path(run_dir) / "reader_cache"
        self.shared = Path(shared) / "reader_cache" if shared else None
        self.model = model
        self.reused = 0                  # properties answered from earlier readings

    def _key(self, doi: str, shown: str) -> str:
        text = hashlib.sha256(shown.encode()).hexdigest()
        digest = hashlib.sha256(f"{READER_VERSION}|{self.model}|{text}".encode()).hexdigest()[:20]
        return f"{re.sub(r'[^a-z0-9]+', '_', doi.lower())[:60]}-{digest}.json"

    def _load(self, key: str) -> dict:
        for folder in (self.run_dir, self.shared):
            if folder and (folder / key).exists():
                return json.loads((folder / key).read_text())
        return {"version": READER_VERSION, "model": self.model, "properties": {}, "claims": []}

    def _save(self, key: str, entry: dict) -> None:
        for folder in (self.run_dir, self.shared):
            if folder:
                folder.mkdir(parents=True, exist_ok=True)
                tmp = folder / (key + ".tmp")
                tmp.write_text(json.dumps(entry, indent=1, sort_keys=True))
                tmp.replace(folder / key)

    def lookup(self, doi: str, shown: str, wanted: list[PropertyEntry]
               ) -> tuple[list[ExtractedClaim], list[PropertyEntry]]:
        """(claims already read for covered properties, properties still to read)."""
        key = self._key(doi, shown)
        entry = self._load(key)
        covered = {p.name for p in wanted if entry["properties"].get(p.name) == signature(p)}
        if covered:
            self.reused += len(covered)
            self._save(key, entry)          # the run keeps a copy of what it used
        claims = [ExtractedClaim(**c) for c in entry["claims"] if c["property"] in covered]
        return claims, [p for p in wanted if p.name not in covered]

    def covers(self, doi: str, shown: str, wanted: list[PropertyEntry]) -> bool:
        """Whether an earlier reading of this exact text covers every wanted property, so the
        paper can be checked again without a model call."""
        entry = self._load(self._key(doi, shown))
        return bool(wanted) and all(entry["properties"].get(p.name) == signature(p)
                                    for p in wanted)

    def _review_key(self, doi: str, chunk: str, context: str) -> str:
        from .landscape import Findings, SYSTEM as REVIEW_SYSTEM
        version = hashlib.sha256((REVIEW_SYSTEM + json.dumps(
            Findings.model_json_schema(), sort_keys=True)).encode()).hexdigest()
        digest = hashlib.sha256(f"{version}|{self.model}|{context}|{chunk}".encode()).hexdigest()[:20]
        return f"review-{re.sub(r'[^a-z0-9]+', '_', doi.lower())[:50]}-{digest}.json"

    def lookup_review(self, doi: str, chunk: str, context: str) -> list[dict] | None:
        key = self._review_key(doi, chunk, context)
        for folder in (self.run_dir, self.shared):
            if folder and (folder / key).exists():
                entry = json.loads((folder / key).read_text())
                self.reused += 1
                self._save(key, entry)
                return entry["findings"]
        return None

    def store_review(self, doi: str, chunk: str, context: str, findings: list[dict]) -> None:
        self._save(self._review_key(doi, chunk, context),
                   {"doi": doi, "context": context, "findings": findings})

    def store(self, doi: str, shown: str, read: list[PropertyEntry],
              claims: list[ExtractedClaim]) -> None:
        key = self._key(doi, shown)
        entry = self._load(key)
        names = {p.name for p in read}
        entry["claims"] = [c for c in entry["claims"] if c["property"] not in names] + [
            c.model_dump() for c in claims if c.property in names]
        entry["properties"].update({p.name: signature(p) for p in read})
        entry["doi"] = doi
        self._save(key, entry)
