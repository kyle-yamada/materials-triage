"""The site-level evidence graph (design note §5): one graph shared by every run.

Each finished run publishes its verified paper claims, landscape findings and relations here,
tagged with its run id. A later run imports what the graph already holds about its candidates
(same material id, same property), so follow-up questions start from earlier evidence and
search only for the gaps. Imported claims keep their original source, snippet and conditions,
plus the run that found them. A run saves what it imported, so it replays without the graph.
"""
import json
import shutil
import sqlite3
from pathlib import Path

from ..literature.text import normalize, without_page_numbers
from .store import Claim, EvidenceStore, Source

_SCHEMA = """
CREATE TABLE IF NOT EXISTS source(id TEXT PRIMARY KEY, data TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS claim(id INTEGER PRIMARY KEY, run_id TEXT, data TEXT NOT NULL,
  subject TEXT, property TEXT, fingerprint TEXT UNIQUE);
CREATE TABLE IF NOT EXISTS relation(run_id TEXT, from_entity TEXT, type TEXT, to_entity TEXT,
  claim_id INTEGER, UNIQUE(from_entity, type, to_entity, claim_id));
CREATE INDEX IF NOT EXISTS claim_subject ON claim(subject, property);
"""
SHARED_AGENTS = ("reader", "review_reader", "relation_reader")


def _fingerprint(c: Claim) -> str:
    return json.dumps([c.source_id, c.subject, c.property, c.value, c.snippet,
                       sorted(c.conditions.items())])


class SiteGraph:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(_SCHEMA)
        self.texts = path.parent / "texts"         # source texts, so snippets stay checkable

    def close(self) -> None:
        self.db.close()

    def publish(self, store: EvidenceStore, run_id: str, run_dir: Path | None = None) -> int:
        """Copy a run's verified, shareable evidence. Returns the number of new claims."""
        ids: dict[int, int] = {}
        if run_dir:
            for src in store.sources():
                if src.text_path and (Path(run_dir) / src.text_path).exists():
                    self.texts.mkdir(parents=True, exist_ok=True)
                    target = self.texts / Path(src.text_path).name
                    if not target.exists():
                        shutil.copyfile(Path(run_dir) / src.text_path, target)
        added = 0
        for c in store.claims():
            if not c.verified or c.agent not in SHARED_AGENTS or c.conditions.get("from_run"):
                continue
            self.db.execute("INSERT OR IGNORE INTO source VALUES(?,?)",
                            (c.source_id, store.source(c.source_id).model_dump_json()))
            cur = self.db.execute(
                "INSERT OR IGNORE INTO claim(run_id,data,subject,property,fingerprint) "
                "VALUES(?,?,?,?,?)",
                (run_id, c.model_dump_json(exclude={"id"}), c.subject, c.property,
                 _fingerprint(c)))
            if cur.rowcount:
                added += 1
                ids[c.id] = cur.lastrowid
            else:
                ids[c.id] = self.db.execute("SELECT id FROM claim WHERE fingerprint=?",
                                            (_fingerprint(c),)).fetchone()["id"]
        for r in store.relations():
            if r["claim_id"] in ids:
                self.db.execute("INSERT OR IGNORE INTO relation VALUES(?,?,?,?,?)",
                                (run_id, r["from_entity"], r["type"], r["to_entity"],
                                 ids[r["claim_id"]]))
        self.db.commit()
        return added

    def claims_for(self, subjects: list[str], properties: list[str],
                   skip_run: str = "", keys: list[str] = ()) -> list[dict]:
        """Claims about these candidates, or about a related form of their composition
        (`<key> [form]`), for these properties, found by other runs."""
        if not (subjects or keys) or not properties:
            return []
        q = (f"SELECT c.id, c.run_id, c.subject, c.data, s.data AS source FROM claim c "
             f"JOIN source s ON s.id = json_extract(c.data, '$.source_id') "
             f"WHERE c.property IN ({','.join('?' * len(properties))}) AND c.run_id != ? "
             f"ORDER BY c.id")
        wanted, prefixes = set(subjects), tuple(f"{k} [" for k in keys)
        return [{"site_id": r["id"], "run_id": r["run_id"], "claim": json.loads(r["data"]),
                 "source": json.loads(r["source"])}
                for r in self.db.execute(q, [*properties, skip_run])
                if r["subject"] in wanted or (prefixes and r["subject"].startswith(prefixes))]

    def relation_claims(self, skip_run: str = "") -> list[dict]:
        """Every relation claim other runs verified, in the import format."""
        q = ("SELECT c.id, c.run_id, c.data, s.data AS source FROM claim c JOIN source s "
             "ON s.id = json_extract(c.data, '$.source_id') "
             "WHERE c.property LIKE 'relation:%' AND c.run_id != ? ORDER BY c.id")
        return [{"site_id": r["id"], "run_id": r["run_id"], "claim": json.loads(r["data"]),
                 "source": json.loads(r["source"])} for r in self.db.execute(q, [skip_run])]

    def relations(self) -> list[dict]:
        """Every typed relation, with the claim (snippet, source) behind it."""
        return [{"from_entity": r["from_entity"], "type": r["type"], "to_entity": r["to_entity"],
                 "run_id": r["run_id"], "claim": json.loads(r["data"])}
                for r in self.db.execute(
                    "SELECT r.*, c.data FROM relation r JOIN claim c ON c.id = r.claim_id "
                    "ORDER BY r.rowid")]


def _quotes(path: Path, snippet: str) -> bool:
    """As the verifier checks it: a page number left mid-sentence does not break a quote."""
    if not path.exists():
        return False
    text, quote = path.read_text(), normalize(snippet)
    return quote in normalize(text) or quote in normalize(without_page_numbers(text))


def import_claims(store: EvidenceStore, rows: list[dict], read_dois: set[str],
                  run_dir: Path | None = None, texts: Path | None = None,
                  resolver=None) -> int:
    """Add earlier runs' claims to this run's store, with a copy of each source text. A paper
    this run also read adds only values its own reading missed: readers vary, and a value whose
    quote is in the text still stands unless this run stored or rejected it. With a resolver, a relation's
    ends are resolved again from its names as written. Returns the number imported."""
    def settled(source_id: str) -> set[tuple]:
        """(property, value) pairs this run already stored or rejected from the source."""
        out = {(c.property, c.value) for c in store.claims() if c.source_id == source_id}
        for d in store.dropped():
            if d["source_id"] == source_id:
                data = json.loads(d["data"])
                out.add((data.get("property"), data.get("value")))
        return out

    n = 0
    for row in rows:
        source = Source(**row["source"])
        if source.doi and source.doi in read_dois:
            c = row["claim"]
            if c["property"].startswith("relation:") or (c["property"], c["value"]) in settled(
                    source.id):
                continue
        if run_dir and source.text_path:
            target = Path(run_dir) / source.text_path
            original = (texts / Path(source.text_path).name) if texts else None
            if not target.exists() and original and original.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(original, target)
        store.add_source(source)
        c = Claim(**row["claim"])
        # This run may hold a different text for the same paper (its abstract, where the earlier
        # run read the full text). A value whose quote is not in the text kept here is skipped.
        kept = store.source(source.id)
        if run_dir and kept.kind == "paper" and kept.text_path and not _quotes(
                Path(run_dir) / kept.text_path, c.snippet):
            continue
        c.conditions = {**c.conditions, "from_run": row["run_id"]}
        if resolver is not None:
            from .relations import reresolve
            reresolve(resolver, c)
        store.add_claim(c)
        if c.property.startswith("relation:") and c.conditions.get("to"):
            store.link(c.subject, c.property.split(":", 1)[1], c.conditions["to"], c.id)
        n += 1
    return n
