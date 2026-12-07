"""Computed-materials databases screened from a local, versioned snapshot (config/databases.yaml).

An administrator downloads each snapshot once into <site>/databases/<file>; nothing is fetched at
run time. Only the fields the catalog names for the database are kept, in an index built once
per snapshot and catalog. Rows use the database's OPTIMADE field names (`_jarvis_<name>`), so
one catalog entry describes both the snapshot and the live lookup.
"""
import hashlib
import json
import zipfile
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict
from pymatgen.core import Composition

from ..config import Config
from ..graph.entities import elements_of, reduced_formula
from ..literature.reader_cache import site_dir
from ..registry import Registry

MISSING = -99999                 # JARVIS's own marker for "not computed"


class DatabaseSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    title: str
    version: str
    doi: str
    licence: str
    citation: str
    file: str                    # relative to <site>/databases


def specs(config_dir: Path) -> list[DatabaseSpec]:
    path = Path(config_dir) / "databases.yaml"
    if not path.exists():
        return []
    return [DatabaseSpec(**d) for d in (yaml.safe_load(path.read_text()) or {}).get("databases", [])]


def base(config: Config) -> Path:
    return site_dir(config.site.cache_dir) / "databases"


def installed(config: Config) -> tuple[str, ...]:
    """Ids of the snapshots whose files are present. What the screen can rank on depends on it."""
    return tuple(s.id for s in specs(config.config_dir) if (base(config) / s.file).exists())


def _formula(text: str) -> str | None:
    try:
        return reduced_formula(text) or Composition(text).reduced_formula
    except (ValueError, KeyError):
        return None


def _number(v):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or v == MISSING:
        return None
    return v


class Snapshot:
    """One database snapshot, indexed by formula. Row keys: formula (reduced), name (as the
    database writes it), elements, spg, crys, icsd, dimensionality, and the catalog's fields."""

    def __init__(self, spec: DatabaseSpec, rows: list[dict], note: str = ""):
        self.spec, self.rows, self.note = spec, rows, note
        self.by_formula: dict[str, list[dict]] = {}
        for r in rows:
            self.by_formula.setdefault(r["formula"], []).append(r)

    @property
    def available(self) -> bool:
        return bool(self.rows)

    @property
    def label(self) -> str:
        return f"{self.spec.title}, snapshot {self.spec.version}"

    def match(self, formula: str, spacegroup: int) -> dict | None:
        """The lowest-energy entry of this composition and space group."""
        same = [r for r in self.by_formula.get(formula, []) if r["spg"] == spacegroup]
        return min(same, key=lambda r: (r["hull"] if r["hull"] is not None else 1e9, r["id"]),
                   default=None)

    @classmethod
    def load(cls, spec: DatabaseSpec, folder: Path, registry: Registry) -> "Snapshot":
        path = folder / spec.file
        if not path.exists():
            return cls(spec, [], f"{spec.title} is not installed (expected {path})")
        prefix = f"_{spec.id}_"
        fields = sorted({d.field for e in registry.entries.values() for d in e.db
                         if d.source == spec.id})
        stat = path.stat()
        digest = hashlib.sha256((spec.model_dump_json() + json.dumps(fields) + str(stat.st_size)
                                 + str(stat.st_mtime_ns)).encode()).hexdigest()[:16]
        key = (str(path), digest)
        if key in _LOADED:
            return _LOADED[key]
        index = path.parent / f"index-{digest}.json"
        if index.exists():
            data = json.loads(index.read_text())
        else:
            data = cls._parse(path, prefix, fields)
            index.write_text(json.dumps(data))
        note = (f"{data['unreadable']} entries of {spec.title} have no readable formula"
                if data["unreadable"] else "")
        _LOADED.clear()                   # one snapshot version in memory at a time
        _LOADED[key] = cls(spec, data["rows"], note)
        return _LOADED[key]

    @staticmethod
    def _parse(path: Path, prefix: str, fields: list[str]) -> dict:
        if path.suffix == ".zip":
            with zipfile.ZipFile(path) as z:
                member = next(n for n in z.namelist() if n.endswith(".json"))
                raw = json.loads(z.read(member))
        else:
            raw = json.loads(path.read_text())
        rows, unreadable = [], 0
        for r in raw:
            formula = _formula(str(r.get("formula") or ""))
            if not formula:
                unreadable += 1
                continue
            spg = str(r.get("spg_number") or "")
            row = {"id": str(r.get("jid")), "formula": formula, "name": r.get("formula"),
                   "elements": elements_of(formula), "spg": int(spg) if spg.isdigit() else 0,
                   "crys": str(r.get("crys") or "").lower(),
                   "icsd": str(r.get("icsd") or "").strip() not in ("", "na"),
                   "dimensionality": r.get("dimensionality") or "",
                   "hull": _number(r.get("ehull"))}
            for f in fields:
                row[f] = _number(r.get(f.removeprefix(prefix)))
            rows.append(row)
        return {"rows": rows, "unreadable": unreadable}


_LOADED: dict[tuple, Snapshot] = {}


def load_all(config: Config, registry: Registry) -> dict[str, Snapshot]:
    return {s.id: Snapshot.load(s, base(config), registry) for s in specs(config.config_dir)}
