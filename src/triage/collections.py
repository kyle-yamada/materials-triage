"""Curated collections: datasets that experts compiled from the literature, downloaded once by an
administrator and queried locally (design note section 3). Each collection is described in
config/collections.yaml with its version, DOI and licence; nothing is fetched at run time.

Values are measured and second-hand: every claim names the collection and the original paper.
"""
import csv
import hashlib
import json
import re
import statistics
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

from .graph.entities import Resolver, reduced_formula
from .graph.store import Claim, EvidenceStore, Source
from .registry import Registry
from .units import Units

ROWS_PER_CANDIDATE = 12       # claims stored per candidate and property; the rest are counted


class CollectionProperty(BaseModel):
    model_config = ConfigDict(extra="forbid")
    property: str
    column: str
    unit: str
    method_column: str | None = None
    conditions: dict[str, str] = Field(default_factory=dict)   # condition key -> column


class CollectionSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    title: str
    version: str
    doi: str
    licence: str
    citation: str
    file: str                      # relative to <site>/collections
    format: Literal["tsv"] = "tsv"
    skip_rows: int = 0             # rows after the header that are not data
    formula: str
    space_group: str | None = None
    reference: dict[str, str] = Field(default_factory=dict)   # title / journal / year -> column
    properties: list[CollectionProperty]


class Row(BaseModel):
    formula: str
    written: str
    spacegroup: int | None = None
    property: str
    value: float
    method: str = ""
    conditions: dict[str, str] = Field(default_factory=dict)
    reference: dict[str, str] = Field(default_factory=dict)
    line: int


def _formula(text: str) -> str | None:
    # A trailing variable (O7-Y, O4+Z) means the oxygen content is not known exactly.
    return reduced_formula(re.sub(r"[+-][A-Za-z]$", "", text.strip()))


class Collection:
    def __init__(self, spec: CollectionSpec, rows: list[Row], note: str = ""):
        self.spec, self.note = spec, note
        self.by_formula: dict[str, list[Row]] = {}
        for r in rows:
            self.by_formula.setdefault(r.formula, []).append(r)

    @property
    def available(self) -> bool:
        return bool(self.by_formula)

    @property
    def label(self) -> str:
        return f"{self.spec.title} Ver.{self.spec.version}"

    @classmethod
    def load(cls, spec: CollectionSpec, base: Path) -> "Collection":
        path = base / spec.file
        if not path.exists():
            return cls(spec, [], f"{spec.title} is not installed (expected {path})")
        digest = hashlib.sha256((spec.model_dump_json() + str(path.stat().st_size)
                                 + str(path.stat().st_mtime_ns)).encode()).hexdigest()[:16]
        index = path.parent / f"index-{digest}.json"
        if index.exists():
            rows = [Row(**r) for r in json.loads(index.read_text())]
            return cls(spec, rows)
        rows, unreadable = cls._parse(spec, path)
        index.write_text(json.dumps([r.model_dump() for r in rows]))
        return cls(spec, rows, f"{unreadable} rows of {spec.title} have no readable formula"
                   if unreadable else "")

    @staticmethod
    def _parse(spec: CollectionSpec, path: Path) -> tuple[list[Row], int]:
        with path.open(encoding="utf-8", newline="") as f:
            reader = csv.reader(f, delimiter="\t")
            head = next(reader)
            for _ in range(spec.skip_rows):
                next(reader)
            col = {h.strip(): i for i, h in reversed(list(enumerate(head)))}
            get = lambda row, name: row[col[name]].strip() if name and col.get(name, 10**9) < len(row) else ""
            rows, unreadable = [], 0
            for n, raw in enumerate(reader, start=2 + spec.skip_rows):
                written = get(raw, spec.formula)
                formula = _formula(written)
                if not formula:
                    unreadable += 1
                    continue
                group = get(raw, spec.space_group)
                ref = {k: get(raw, c) for k, c in spec.reference.items() if get(raw, c)}
                for p in spec.properties:
                    try:
                        value = float(get(raw, p.column))
                    except ValueError:
                        continue
                    rows.append(Row(
                        formula=formula, written=written, value=value, property=p.property,
                        spacegroup=int(group) if group.isdigit() else None,
                        method=get(raw, p.method_column),
                        conditions={k: get(raw, c) for k, c in p.conditions.items() if get(raw, c)},
                        reference=ref, line=n))
        return rows, unreadable


def load_collections(config_dir: Path, site: Path) -> dict[str, Collection]:
    path = Path(config_dir) / "collections.yaml"
    if not path.exists():
        return {}
    specs = [CollectionSpec(**c) for c in (yaml.safe_load(path.read_text()) or {}).get("collections", [])]
    return {s.id: Collection.load(s, site / "collections") for s in specs}


def _applies(row: Row, candidate) -> bool:
    """Database values apply only to their own form; collection rows likewise. A candidate with
    a stated form takes rows of that space group only; one with no stated form takes all."""
    group = candidate.spacegroup_number or candidate.given_spacegroup
    if candidate.is_database_form or candidate.own_form.stated:
        return bool(group) and row.spacegroup == group
    return True


def add_collection_claims(store: EvidenceStore, candidate, props: list[str], registry: Registry,
                          collections: dict[str, Collection], units: Units) -> list[str]:
    notes = []
    if not candidate.formula:
        return notes
    for prop in props:
        entry = registry.get(prop)
        for cid in entry.collections:
            coll = collections.get(cid)
            if not coll or not coll.available:
                continue
            rows = [r for r in coll.by_formula.get(candidate.formula, []) if r.property == prop]
            usable = [r for r in rows if _applies(r, candidate)]
            if rows and not usable:
                notes.append(f"{coll.label}: {len(rows)} {prop} rows for {candidate.formula}, none "
                             "for this crystal form")
            # Rows from distinct references first, then most recent; at most a fixed number.
            seen, chosen = set(), []
            year = lambda r: int(r.reference["year"]) if r.reference.get("year", "").isdigit() else 0
            for r in sorted(usable, key=lambda r: (-year(r), r.line)):
                key = (r.reference.get("title", ""), r.reference.get("journal", ""), r.value)
                if key not in seen:
                    seen.add(key)
                    chosen.append(r)
            if len(chosen) > ROWS_PER_CANDIDATE:
                notes.append(f"{coll.label}: {len(chosen)} {prop} rows for {candidate.formula}; "
                             f"the {ROWS_PER_CANDIDATE} most recent are used")
                chosen = chosen[:ROWS_PER_CANDIDATE]
            for r in chosen:
                spec = coll.spec
                unit_row = next(p.unit for p in spec.properties if p.property == prop)
                value = units.convert(r.value, unit_row, entry.unit)
                if value is None:
                    continue
                sid = f"collection:{spec.id}:{r.line}"
                store.add_source(Source(
                    id=sid, kind="collection", url=f"https://doi.org/{spec.doi}",
                    title=r.reference.get("title") or f"{spec.title}, row {r.line}"))
                ref = "; ".join(r.reference.get(k, "") for k in ("journal", "year") if r.reference.get(k))
                store.add_claim(Claim(
                    subject=candidate.id, property=prop, value=value, unit=entry.unit,
                    tier="measured", method=f"{coll.label}" + (f" ({r.method})" if r.method else ""),
                    source_id=sid, verified=True, agent="collection",
                    snippet=f"{r.written}: {r.value:g} {unit_row}" + (f" [{ref}]" if ref else ""),
                    conditions={**r.conditions,
                                "secondary_source": f"{coll.label}, doi {spec.doi}"
                                                    + (f"; original: {ref}" if ref else "")}))
    return notes


def screen(plan, registry: Registry, collections: dict[str, Collection], resolver: Resolver
           ) -> tuple[list[tuple], list[str]]:
    """Candidates from collections for properties the plan names: (entity, name, label) for each
    formula whose rows pass the plan's hard limits on that property, best documented first.
    The typical value used to filter is the median of rows stated without conditions; it is used
    only to choose candidates, never shown or scored."""
    out, notes = [], []
    hard = {}
    for c in plan.criteria:
        if c.kind == "hard" and c.op and c.value is not None:
            hard.setdefault(c.property, []).append(c)
    for prop in plan.properties():
        entry = registry.get(prop)
        for cid in entry.collections:
            coll = collections.get(cid)
            if not coll:
                continue
            if not coll.available:
                notes.append(coll.note)
                continue
            passing = []
            for formula, rows in coll.by_formula.items():
                plain = [r.value for r in rows if r.property == prop and not r.conditions]
                if not plain:
                    continue
                typical = statistics.median(plain)
                if all(_meets(typical, c.op, c.value) for c in hard.get(prop, [])):
                    refs = {r.reference.get("title", r.line) for r in rows if r.property == prop}
                    passing.append((-len(refs), formula))
            passing.sort()
            for _, formula in passing:
                out.append((resolver.resolve(formula), formula, coll.label))
            notes.append(f"{coll.label}: {len(passing)} compositions pass the plan's limits on "
                         f"{prop}" + (f" ({coll.note})" if coll.note else ""))
    return out, notes


def _meets(value: float, op: str, limit) -> bool:
    return {">=": value >= limit, ">": value > limit, "<=": value <= limit,
            "<": value < limit, "==": value == limit}.get(op, True)
