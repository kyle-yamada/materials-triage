"""Checks each stated threshold against the evidence, including ones the screen could not apply."""
from ..graph.matrix import Cell
from ..planner.plan import Criterion, ScreeningPlan
from ..registry import PropertyEntry, Registry
from ..screen.db_screen import meets


def targets(plan: ScreeningPlan) -> list[Criterion]:
    return [c for c in plan.criteria if c.op is not None and c.value is not None]


def verdict(cell: Cell, c: Criterion, score_tiers: list[str],
            entry: PropertyEntry | None = None) -> str:
    """meets | fails | unknown. Evidence that may not count toward a score cannot settle a limit."""
    if cell.status != "ok" or cell.tier not in score_tiers:
        return "unknown"       # includes values that disagree or were measured differently
    if cell.unstated:          # "at 150 C" is not shown by a value that states no temperature
        return "unknown"
    value = entry.threshold(c.op, c.value, c.basis, cell.method) if entry else c.value
    if not meets(cell.value, c.op, value):
        return "fails"
    # Passing only the loosened filter does not show that the real value passes.
    return "meets" if value == c.value else "unknown"


def label(c: Criterion) -> str:
    value = str(c.value).lower() if isinstance(c.value, bool) else f"{c.value:g}"
    return f"{c.property} {c.op} {value}"


def table(matrix: dict[str, dict[str, Cell]], plan: ScreeningPlan, score_tiers: list[str],
          registry: Registry) -> dict[str, dict[str, str]]:
    return {cid: {label(c): verdict(row[c.property], c, score_tiers, registry.get(c.property))
                  for c in targets(plan)}
            for cid, row in matrix.items()}


def failed_requirements(row: dict[str, Cell], plan: ScreeningPlan, score_tiers: list[str],
                        registry: Registry) -> list[str]:
    """Required limits that counted evidence shows are not met. Unknown is not failure."""
    # A value for one stated form cannot remove a candidate whose form is not stated.
    return [f"{label(c)} (found {row[c.property].value:.3g}, {row[c.property].method})"
            for c in targets(plan) if (c.kind == "hard" or c.required)
            and not row[c.property].form_specific
            and not isinstance(c.value, bool)
            and verdict(row[c.property], c, score_tiers, registry.get(c.property)) == "fails"]
