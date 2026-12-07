"""Entity resolution layers 2 and 3 (design note §4).

Layer 1 (deterministic: formulas, the common-name table, forms) runs everywhere already. For a
name it leaves unmatched, layer 2 shortlists pool candidates by spelling (character overlap, or
an acronym's initials), and layer 3 asks a model to label each pair same / narrower / broader /
related / different. Only "same" with no conflicting composition, dopant or form merges; a
narrower name is linked (part_of), never merged. Every proposed alias is recorded in a site-level
table with status "pending" for an administrator; approved aliases become layer-1 matches.

The design calls for small local models here. None is set up, so the configured provider is
used (role "resolver", or "scope_checker" when no such role is configured).
"""
import json
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from ..llm.base import LLM
from .entities import Resolver, reduced_formula
from .matrix import phases_conflict

Verdict = Literal["same", "narrower", "broader", "related", "different"]


class PairVerdict(BaseModel):
    index: int
    verdict: Verdict
    reason: str


class PairVerdicts(BaseModel):
    verdicts: list[PairVerdict]


SYSTEM = """For each numbered pair, say how the NAME (as written in a paper) relates to the
CANDIDATE material:
- same: two names for the same material (an abbreviation, a trade or common name, a spelling);
- narrower: the name is a specific kind of the candidate (a doped, filled or processed version,
  a particular grade or form);
- broader: the name is a class that includes the candidate;
- related: similar or connected, but not the same material;
- different: unrelated.
Judge only identity; nothing about quality. Give a short reason for each."""


def _grams(text: str) -> set[str]:
    t = re.sub(r"[^a-z0-9]", "", text.lower())
    return {t[i:i + 3] for i in range(max(1, len(t) - 2))}


def similarity(a: str, b: str) -> float:
    x, y = _grams(a), _grams(b)
    return len(x & y) / len(x | y) if x and y else 0.0


def is_acronym(name: str) -> bool:
    return bool(re.fullmatch(r"[A-Z][A-Za-z]{1,5}", name.strip())) and sum(
        ch.isupper() for ch in name) >= 2


def shortlist(name: str, candidates: list, k: int = 3, floor: float = 0.3) -> list:
    """Pool candidates whose names look like this one, best first."""
    scored = []
    for c in candidates:
        labels = [c.name, c.key, *(c.aliases if hasattr(c, "aliases") else [])]
        best = max(similarity(name, label) for label in labels)
        if is_acronym(name) and not c.formula and c.name[:1].lower() == name[:1].lower():
            best = max(best, floor)           # an acronym cannot be matched by spelling
        if best >= floor:
            scored.append((best, c.id, c))
    scored.sort(key=lambda t: (-t[0], t[1]))
    return [c for _, _, c in scored[:k]]


def conflict(resolver: Resolver, name: str, candidate) -> str:
    """A reason the two cannot be the same material, from what code can see; '' if none."""
    e = resolver.resolve(name)
    if e.formula and candidate.formula and e.formula != candidate.formula:
        return f"different compositions ({e.formula} and {candidate.formula})"
    if e.kind == "variant" and not (resolver.resolve(candidate.name).kind == "variant"):
        return "the name is a doped or combined variant"
    form = candidate.given_phase or ""
    if e.phase and form and phases_conflict(e.phase, form):
        return f"different forms ({e.phase} and {form})"
    return ""


def classify(llm: LLM, role: str, pairs: list[tuple[str, object]]) -> dict[int, PairVerdict]:
    items = [f'<pair index="{i}">\nNAME: {n}\nCANDIDATE: {c.name}'
             + (f" ({c.formula})" if c.formula and c.formula != c.name else "") + "\n</pair>"
             for i, (n, c) in enumerate(pairs)]
    out = llm.complete(role, SYSTEM, "\n".join(items), PairVerdicts)
    return {v.index: v for v in out.verdicts if 0 <= v.index < len(pairs)}


class AliasTable:
    """site/aliases.json: proposed aliases, pending until an administrator approves them."""

    def __init__(self, path: Path | None):
        self.path = path
        self.rows: list[dict] = json.loads(path.read_text()) if path and path.exists() else []

    def propose(self, alias: str, canonical: str, verdict: str, reason: str, run_id: str) -> None:
        if any(r["alias"].lower() == alias.lower() and r["canonical"] == canonical
               for r in self.rows):
            return
        self.rows.append({"alias": alias, "canonical": canonical, "verdict": verdict,
                          "reason": reason, "first_run": run_id, "status": "pending"})
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.rows, indent=1))

    def approved(self) -> list[dict]:
        return [r for r in self.rows if r.get("status") == "approved" and r["verdict"] == "same"]


def apply_approved(resolver: Resolver, table: AliasTable) -> int:
    """Approved aliases become deterministic (layer 1) matches."""
    for r in table.approved():
        if reduced_formula(r["canonical"]):
            resolver.formulas[r["alias"].lower()] = r["canonical"]
        else:
            resolver.add_named(r["canonical"], [r["alias"]])
    return len(table.approved())
