"""The Pareto-optimal set (design note §5), returned instead of a ranking when coverage is too
uneven for one weighted score to mean much.

Only counted values take part. A candidate is dominated when another is at least as good on
every main criterion where both have a counted value, strictly better on at least one, and has a
counted value wherever this one does: a candidate is never beaten on a criterion only because
its value is unknown. Only the values a candidate was ranked on take part, so a value outside
the group ranked on a criterion (measured under conditions that cannot be compared) counts as
unknown.
"""
from ..graph.matrix import Cell
from .score import SECONDARY, Scored


def _better(a: float, b: float, direction: str) -> bool:
    return a > b if direction == "max" else a < b


def dominates(x: dict[str, float], y: dict[str, float], directions: dict[str, str]) -> bool:
    if not set(y) <= set(x):
        return False
    shared = set(x) & set(y)
    if not shared:
        return False
    if any(_better(y[p], x[p], directions[p]) for p in shared):
        return False
    return any(_better(x[p], y[p], directions[p]) for p in shared)


def pareto_set(matrix: dict[str, dict[str, Cell]], ranking: list[Scored], plan,
               score_tiers: list[str]) -> list[dict]:
    """[{id, values, dominated_by}] for every ranked candidate; dominated_by is empty for the
    Pareto-optimal ones."""
    soft = [c for c in plan.soft() if c.weight and c.direction]
    main = [c for c in soft if c.property not in SECONDARY] or soft
    directions = {c.property: c.direction for c in main}
    points = {}
    for s in ranking:
        if not s.rank:
            continue
        row = matrix[s.id]
        points[s.id] = {p: s.values[p] if p in s.values else float(row[p].value)
                        for p in directions
                        if p in s.values or (
                            p not in s.not_comparable and row[p].status == "ok"
                            and row[p].tier in score_tiers and not isinstance(row[p].value, bool))}
    out = []
    for cid, x in points.items():
        beaten = sorted(o for o, y in points.items() if o != cid and dominates(y, x, directions))
        out.append({"id": cid, "values": x, "dominated_by": beaten})
    return sorted(out, key=lambda r: (bool(r["dominated_by"]), r["id"]))


def uneven(ranking: list[Scored], spread: float) -> bool:
    """Coverage among ranked candidates differs by more than `spread` (0..1)."""
    cov = [s.coverage for s in ranking if s.rank]
    return len(cov) > 1 and max(cov) - min(cov) > spread


def choose_output(mode: str, ranking: list[Scored], spread: float) -> str:
    """'ranking' or 'pareto'. mode: ranking | pareto | auto."""
    if mode in ("ranking", "pareto"):
        return mode
    return "pareto" if uneven(ranking, spread) else "ranking"
