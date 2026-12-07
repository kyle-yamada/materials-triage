"""Evidence graph in SQLite. Append-only: triggers reject UPDATE and DELETE."""
import json
import sqlite3
from pathlib import Path

from pydantic import BaseModel, Field


class Source(BaseModel):
    id: str                    # doi:..., mp:..., jarvis:..., static:..., derived:...
    kind: str                  # paper | database | static | derived
    title: str = ""
    url: str = ""
    doi: str | None = None
    text_path: str | None = None   # cached text that snippets are verified against
    coverage: str = ""             # full_text | abstract_only | passages
    text_url: str = ""             # where the text was read, e.g. an arXiv or Europe PMC copy
    found_by: list[str] = Field(default_factory=list)


class Claim(BaseModel):
    id: int | None = None
    subject: str               # candidate id
    property: str
    value: float | bool
    unit: str = ""
    tier: str
    method: str = ""
    source_id: str
    snippet: str = ""
    verified: bool = False
    agent: str = "code"
    conditions: dict[str, str] = Field(default_factory=dict)


_SCHEMA = """
CREATE TABLE IF NOT EXISTS entity(id TEXT PRIMARY KEY, kind TEXT, canonical_name TEXT, mp_id TEXT);
CREATE TABLE IF NOT EXISTS source(id TEXT PRIMARY KEY, data TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS claim(id INTEGER PRIMARY KEY, subject TEXT, property TEXT,
  value TEXT, unit TEXT, tier TEXT, method TEXT, source_id TEXT REFERENCES source(id),
  snippet TEXT, verified INTEGER, agent TEXT);
CREATE TABLE IF NOT EXISTS condition(claim_id INTEGER REFERENCES claim(id), key TEXT, value TEXT);
CREATE TABLE IF NOT EXISTS relation(claim_id INTEGER, from_entity TEXT, type TEXT, to_entity TEXT);
CREATE TABLE IF NOT EXISTS search_attempt(subject TEXT, property TEXT, queries INTEGER,
  papers INTEGER, note TEXT);
CREATE TABLE IF NOT EXISTS dropped_claim(subject TEXT, source_id TEXT, reason TEXT, data TEXT);
"""
_TABLES = ("entity", "source", "claim", "condition", "relation", "search_attempt", "dropped_claim")


class EvidenceStore:
    def __init__(self, path: Path | str):
        self.db = sqlite3.connect(path)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(_SCHEMA)
        for t in _TABLES:
            for op in ("UPDATE", "DELETE"):
                self.db.execute(
                    f"CREATE TRIGGER IF NOT EXISTS {t}_no_{op} BEFORE {op} ON {t} "
                    f"BEGIN SELECT RAISE(ABORT, 'evidence store is append-only'); END")
        self.db.commit()

    def close(self) -> None:
        self.db.close()

    def add_entity(self, id: str, kind: str, name: str, mp_id: str | None = None) -> None:
        self.db.execute("INSERT OR IGNORE INTO entity VALUES(?,?,?,?)", (id, kind, name, mp_id))
        self.db.commit()

    def add_source(self, s: Source) -> None:
        self.db.execute("INSERT OR IGNORE INTO source VALUES(?,?)", (s.id, s.model_dump_json()))
        self.db.commit()

    def source(self, source_id: str) -> Source:
        row = self.db.execute("SELECT data FROM source WHERE id=?", (source_id,)).fetchone()
        return Source.model_validate_json(row["data"])

    def sources(self) -> list[Source]:
        return [Source.model_validate_json(r["data"])
                for r in self.db.execute("SELECT data FROM source ORDER BY rowid")]

    def add_claim(self, c: Claim) -> int:
        if self.db.execute("SELECT 1 FROM source WHERE id=?", (c.source_id,)).fetchone() is None:
            raise ValueError(f"claim cites unknown source {c.source_id}")
        cur = self.db.execute(
            "INSERT INTO claim(subject,property,value,unit,tier,method,source_id,snippet,verified,agent)"
            " VALUES(?,?,?,?,?,?,?,?,?,?)",
            (c.subject, c.property, json.dumps(c.value), c.unit, c.tier, c.method, c.source_id,
             c.snippet, int(c.verified), c.agent))
        self.db.executemany("INSERT INTO condition VALUES(?,?,?)",
                            [(cur.lastrowid, k, v) for k, v in c.conditions.items()])
        self.db.commit()
        c.id = cur.lastrowid
        return c.id

    def claims(self, subject: str | None = None, property: str | None = None) -> list[Claim]:
        q, args = "SELECT * FROM claim WHERE 1=1", []
        if subject:
            q, args = q + " AND subject=?", args + [subject]
        if property:
            q, args = q + " AND property=?", args + [property]
        out = []
        for r in self.db.execute(q + " ORDER BY id", args).fetchall():
            conds = self.db.execute("SELECT key,value FROM condition WHERE claim_id=?", (r["id"],))
            out.append(Claim(**{**dict(r), "value": json.loads(r["value"]),
                                "conditions": {x["key"]: x["value"] for x in conds}}))
        return out

    def link(self, from_entity: str, type: str, to_entity: str, claim_id: int | None = None) -> None:
        self.db.execute("INSERT INTO relation VALUES(?,?,?,?)",
                        (claim_id, from_entity, type, to_entity))
        self.db.commit()

    def relations(self, type: str | None = None) -> list[dict]:
        q, args = "SELECT * FROM relation", []
        if type:
            q, args = q + " WHERE type=?", [type]
        return [dict(r) for r in self.db.execute(q + " ORDER BY rowid", args)]

    def add_attempt(self, subject: str, prop: str, queries: int, papers: int, note: str) -> None:
        self.db.execute("INSERT INTO search_attempt VALUES(?,?,?,?,?)",
                        (subject, prop, queries, papers, note))
        self.db.commit()

    def attempts(self) -> list[dict]:
        return [dict(r) for r in self.db.execute("SELECT * FROM search_attempt ORDER BY rowid")]

    def drop(self, subject: str, source_id: str, reason: str, data: dict) -> None:
        self.db.execute("INSERT INTO dropped_claim VALUES(?,?,?,?)",
                        (subject, source_id, reason, json.dumps(data)))
        self.db.commit()

    def dropped(self) -> list[dict]:
        return [dict(r) for r in self.db.execute("SELECT * FROM dropped_claim ORDER BY rowid")]
