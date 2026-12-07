"""Deterministic scoring. Same matrix and plan in, same ranking out.

Values are normalised by rank, so one extreme value cannot squeeze everyone else together.
"""
from bisect import bisect_left, bisect_right
from collections import Counter
from typing import NamedTuple

from pydantic import BaseModel

from ..graph.matrix import Cell, describe_basis
from ..planner.plan import ScreeningPlan

SPARSE_BELOW = 0.5       # "auto": a property known for fewer candidates than this is sparse
NEUTRAL = 0.5
# Tie-break kinds of preference: they order candidates only when the request asks for nothing else.
SECONDARY = ("literature_support", "n_elements")


class Scored(BaseModel):
    id: str
    score: float
    coverage: float
    missing: list[str]
    excluded_by_tier: list[str]
    parts: dict[str, float]              # evidence-backed contributions only
    neutral: dict[str, float] = {}       # placeholder credit for missing sparse values
    incomparable: list[str] = []         # values exist but were not combined
    not_comparable: list[str] = []       # has a value, outside the group ranked on it
    values: dict[str, float] = {}        # the numbers it was ranked on (not true/false values)
    ranked_within: dict[str, str] = {}   # property -> what the values ranked together share
    substituted: dict[str, list[int]] = {}   # ranked on its database value instead: claim ids
    rank: int | None = None              # None: nothing meaningful to compare it on


def rank_norm(value: float, ordered: list[float], direction: str) -> float:
    """Of the candidates that differ from this value, the share it beats. `ordered` is sorted."""
    below = bisect_left(ordered, value)
    above = len(ordered) - bisect_right(ordered, value)
    if below + above == 0:
        return 1.0
    return (below if direction == "max" else above) / (below + above)


class Group(NamedTuple):
    cells: dict[str, Cell]       # candidate -> the cell it is ranked on
    apart: set[str]              # candidates with a counted value outside the group
    basis: str | None            # what the ranked values share; None: nothing needed
    substituted: set[str]        # ranked on the database alternate, not the cell's own value


def rank_group(matrix: dict[str, dict[str, Cell]], prop: str, counted) -> Group:
    """The candidates ranked on a property (design note §5, "Ranking like with like").

    Where values need a shared basis (condition-dependent properties, and properties split by
    sample form), only the largest set of candidates whose values share one is ranked; ties go
    to the basis named first. A candidate whose own value is outside it is ranked on its
    database value when that is inside. Fewer than two in the largest set: no one is ranked."""
    options = {}
    for cid, row in matrix.items():
        own = row[prop]
        opts = [x for x in (own, own.alternate) if x is not None and counted(x)]
        if opts:
            options[cid] = opts
    if len(options) < 2 or all(x.bases is None for o in options.values() for x in o):
        return Group({cid: o[0] for cid, o in options.items()}, set(), None, set())
    count = Counter(b for o in options.values() for b in set().union(*(x.bases or [] for x in o)))
    basis, n = min(count.items(), key=lambda kv: (-kv[1], kv[0]), default=(None, 0))
    if n < 2:
        return Group({}, set(options), None, set())
    cells, substituted = {}, set()
    for cid, opts in options.items():
        hit = next((x for x in opts if basis in (x.bases or [])), None)
        if hit is not None:
            cells[cid] = hit
            if hit is not matrix[cid][prop]:
                substituted.add(cid)
    return Group(cells, set(options) - set(cells), basis, substituted)


def score(matrix: dict[str, dict[str, Cell]], plan: ScreeningPlan, score_tiers: list[str],
          missing_policy: str = "auto") -> list[Scored]:
    """Hard limits filter elsewhere; this ranks on soft preferences."""
    soft = [c for c in plan.soft() if c.weight]
    total = sum(c.weight for c in soft)

    def counted(cell: Cell) -> bool:
        return cell.status == "ok" and cell.tier in score_tiers

    groups = {c.property: rank_group(matrix, c.property, counted) for c in soft}
    # Values that share no basis at all: the property ranks no one (and gives no placeholders).
    differ = {p for p, g in groups.items() if not g.cells and g.apart}
    values, sparse = {}, {}
    for c in soft:
        values[c.property] = sorted(float(x.value) for x in groups[c.property].cells.values())
        sparse[c.property] = len(values[c.property]) < SPARSE_BELOW * len(matrix)

    def placeholder(c) -> bool:
        return c.property not in differ and (missing_policy == "neutral" or (
            missing_policy == "auto" and sparse[c.property]))

    results = []
    for cid, row in matrix.items():
        parts, neutral, covered, missing, excluded, unlike = {}, {}, 0.0, [], [], []
        apart, used, within, substituted = [], {}, {}, {}
        for c in soft:
            cell, g = row[c.property], groups[c.property]
            if cid in g.apart:
                # Its value cannot be compared with the ranked ones, so it counts as unknown.
                apart.append(c.property)
                if placeholder(c):
                    neutral[c.property] = c.weight * NEUTRAL / total
                continue
            if cid not in g.cells:
                has_value = cell.status == "ok"
                (excluded if has_value else
                 missing if cell.status == "missing" else unlike).append(c.property)
                if not has_value and placeholder(c):
                    neutral[c.property] = c.weight * NEUTRAL / total
                continue
            ranked = g.cells[cid]
            if not isinstance(ranked.value, bool):
                used[c.property] = float(ranked.value)
            if g.basis:
                within[c.property] = describe_basis(g.basis)
            if cid in g.substituted:
                substituted[c.property] = ranked.claim_ids
            parts[c.property] = c.weight / total * rank_norm(
                float(ranked.value), values[c.property], c.direction)
            covered += c.weight
        value = sum(parts.values()) + sum(neutral.values())
        if missing_policy == "renormalize" and covered:
            value = value * total / covered
        results.append(Scored(id=cid, score=round(value, 6),
                              coverage=round(covered / total, 6) if total else 0.0,
                              missing=missing, excluded_by_tier=excluded, parts=parts,
                              neutral=neutral, incomparable=unlike, not_comparable=apart,
                              values=used, ranked_within=within, substituted=substituted))
    return assign_ranks(results, values, soft)


def comparison_basis(values: dict[str, list[float]], soft: list) -> set[str]:
    """Criteria that can actually tell candidates apart: at least two different counted values.
    If the request has main criteria, secondary ones alone never make a ranking."""
    main = [c.property for c in soft if c.property not in SECONDARY]
    chosen = main or [c.property for c in soft]
    return {p for p in chosen if len(set(values[p])) > 1}


def assign_ranks(results: list[Scored], values: dict, soft: list) -> list[Scored]:
    """Ranked candidates first, equal results sharing a rank; the rest in name order, unranked."""
    basis = comparison_basis(values, soft)
    ranked = sorted((s for s in results if basis & set(s.parts)),
                    key=lambda s: (-s.score, -s.coverage, s.id))
    for i, s in enumerate(ranked):
        tied = i and (s.score, s.coverage) == (ranked[i - 1].score, ranked[i - 1].coverage)
        s.rank = ranked[i - 1].rank if tied else i + 1
    rest = sorted((s for s in results if not basis & set(s.parts)), key=lambda s: s.id)
    return ranked + rest
