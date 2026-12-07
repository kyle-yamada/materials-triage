"""Registered analysis tools (design note §4): versioned functions whose every result goes back
into the evidence graph as a claim with the tool, its version, its inputs and the library
versions attached.

- cross_db_agreement: database values of one property from different methods for the same
  material, compared; a disagreement beyond the property's tolerance is recorded.
- trend_fit: a straight-line fit of one material's values over a numeric condition (such as
  temperature), read at the condition the request states, only inside the measured range.
  The result is inferred-tier: shown, never scored unless the site allows inferred values.
- lattice_mismatch: the smallest strain matching a film's lattice to a substrate's surface
  (pymatgen's substrate analyzer, Zur-McGill lattice matching), from database structures.
"""
import importlib.metadata
import platform
import re
from dataclasses import dataclass
from typing import Callable

from ..graph.store import Claim, EvidenceStore, Source
from ..units import Units

TOOLS: dict[str, "Tool"] = {}


@dataclass
class Tool:
    name: str
    version: str
    description: str
    fn: Callable


def register(name: str, version: str, description: str):
    def wrap(fn):
        TOOLS[name] = Tool(name, version, description, fn)
        return fn
    return wrap


def versions(*packages: str) -> str:
    out = [f"python {platform.python_version()}"]
    for p in packages:
        try:
            out.append(f"{p} {importlib.metadata.version(p)}")
        except importlib.metadata.PackageNotFoundError:
            pass
    return ", ".join(out)


def tool_source(store: EvidenceStore, tool: Tool, packages: tuple[str, ...] = ()) -> str:
    sid = f"derived:tool:{tool.name}@{tool.version}"
    store.add_source(Source(id=sid, kind="derived",
                            title=f"{tool.description} (tool {tool.name} v{tool.version}; "
                                  f"{versions(*packages)})"))
    return sid


# ---------------------------------------------------------------- cross-database agreement
@register("cross_db_agreement", "1", "Database values of one property compared across methods")
def cross_db_agreement(store: EvidenceStore, candidates: list, properties: list[str],
                       registry) -> list[int]:
    tool = TOOLS["cross_db_agreement"]
    out = []
    for c in candidates:
        for p in properties:
            db = [x for x in store.claims(c.id, p) if x.agent == "code" and x.verified
                  and not isinstance(x.value, bool) and x.source_id.split(":")[0] in ("mp", "jarvis")]
            methods = {x.method: x for x in db}
            if len(methods) < 2:
                continue
            values = sorted(methods.values(), key=lambda x: x.method)
            hi, lo = max(float(x.value) for x in values), min(float(x.value) for x in values)
            spread = (hi - lo) / max(abs(hi), 1e-12)
            sid = tool_source(store, tool)
            out.append(store.add_claim(Claim(
                subject=c.id, property=f"analysis:cross_db_agreement:{p}", value=round(spread, 4),
                unit="relative", tier="computed", method=f"tool:{tool.name}@{tool.version}",
                source_id=sid, verified=True, agent="code",
                conditions={"inputs": ", ".join(f"#{x.id}" for x in values),
                            "values": "; ".join(f"{x.method} {float(x.value):g}" for x in values),
                            "disagree": str(spread > registry.get(p).tolerance).lower()})))
    return out


# ---------------------------------------------------------------- trend fit
def condition_number(text: str, units: Units | None, unit_hint: str = "") -> tuple[float, str] | None:
    """A condition value as a number in a common unit (temperatures in K)."""
    # The whole condition must be a number with an optional unit: "SrTiO3" is not a quantity.
    m = re.fullmatch(r"\s*(-?\d+(?:\.\d+)?)\s*(°\s*C|°C|C|K|kHz|MHz|Hz|GHz)?\s*", text or "")
    if not m:
        if (text or "").strip().lower() in ("room temperature", "rt"):
            return 298.15, "K"
        return None
    value, unit = float(m[1]), (m[2] or unit_hint).replace(" ", "").replace("°", "")
    if unit in ("C",):
        return value + 273.15, "K"
    scale = {"Hz": 1, "kHz": 1e3, "MHz": 1e6, "GHz": 1e9}
    if unit in scale:
        return value * scale[unit], "Hz"
    return value, unit


@register("trend_fit", "1", "Straight-line fit of one material's values over a condition")
def trend_fit(store: EvidenceStore, candidate_id: str, prop: str, key: str, target: str,
              allowed_tiers: list[str], min_points: int = 3) -> int | None:
    tool = TOOLS["trend_fit"]
    goal = condition_number(target, None)
    if goal is None:
        return None
    points = []
    for x in store.claims(candidate_id, prop):
        if not x.verified or isinstance(x.value, bool) or x.tier not in allowed_tiers:
            continue
        at = condition_number(x.conditions.get(key, ""), None)
        if at and at[1] == goal[1]:
            points.append((at[0], float(x.value), x.id, x.source_id))
    if len({p[0] for p in points}) < min_points:
        return None
    xs = [p[0] for p in points]
    if not min(xs) <= goal[0] <= max(xs):
        return None                      # never extrapolate
    n = len(points)
    mx, my = sum(xs) / n, sum(p[1] for p in points) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    slope = sum((p[0] - mx) * (p[1] - my) for p in points) / sxx
    icpt = my - slope * mx
    ss_res = sum((p[1] - (icpt + slope * p[0])) ** 2 for p in points)
    ss_tot = sum((p[1] - my) ** 2 for p in points) or 1e-12
    sid = tool_source(store, tool)
    return store.add_claim(Claim(
        subject=candidate_id, property=prop, value=round(icpt + slope * goal[0], 6),
        tier="inferred", method=f"tool:{tool.name}@{tool.version}", source_id=sid,
        verified=True, agent="code",
        conditions={key: target, "inputs": ", ".join(f"#{p[2]}" for p in points),
                    "fit": f"linear, {n} points, R^2 {1 - ss_res / ss_tot:.2f}",
                    "sources": str(len({p[3] for p in points}))}))


# ---------------------------------------------------------------- lattice mismatch
def mismatch(film, substrate) -> tuple[float, str] | None:
    """(smallest von Mises strain in percent, the matched planes) for two structures."""
    from pymatgen.analysis.interfaces.substrate_analyzer import SubstrateAnalyzer
    best = None
    for m in SubstrateAnalyzer(film_max_miller=1, substrate_max_miller=1).calculate(film, substrate):
        if best is None or m.von_mises_strain < best.von_mises_strain:
            best = m
    if best is None:
        return None
    return (100 * float(best.von_mises_strain),
            f"film {tuple(best.film_miller)} on substrate {tuple(best.substrate_miller)}")


@register("lattice_mismatch", "1", "Lattice match of a film to a substrate (Zur-McGill)")
def lattice_mismatch(store: EvidenceStore, candidate_id: str, film, substrate,
                     substrate_name: str, inputs: str) -> int | None:
    tool = TOOLS["lattice_mismatch"]
    found = mismatch(film, substrate)
    if found is None:
        return None
    strain, planes = found
    sid = tool_source(store, tool, ("pymatgen",))
    return store.add_claim(Claim(
        subject=candidate_id, property="lattice_mismatch", value=round(strain, 3), unit="%",
        tier="computed", method=f"tool:{tool.name}@{tool.version}", source_id=sid,
        verified=True, agent="code",
        conditions={"substrate": substrate_name, "match": planes, "inputs": inputs}))
