"""Multi-hop path queries over the evidence graph (design note §5).

The model plans a path query (planner/plan.PathQuery); code executes it here over the typed
relation edges in the run's store, which include relations imported from the site graph. Every
hop must be a verified relation claim with its own snippet. A chain that reaches its end is
stored as an inferred-tier claim about the material it points to, with the hop claims as its
provenance. No property value is invented for that material: the chain says only that the
evidence points to it.

A chain whose hypothesis names no new material ("HfO2 via TDMAHf") is a process route for the
material it started from: it annotates that candidate instead of proposing one, and its
requirement must come from a paper that states one of its hops, so a precursor from one paper is
never paired with a temperature from another.
"""
import re
from collections.abc import Callable
from dataclasses import dataclass, field

import networkx as nx

from ..planner.plan import PathQuery
from ..screen.db_screen import meets
from .relations import UNDIRECTED
from .store import Claim, EvidenceStore, Source

MAX_CHAINS = 50
ROUTE_BOOKKEEPING = {"to", "subject_as_written", "object_as_written", "host_as_written",
                     "from_run", "secondary_source"}


@dataclass
class Chain:
    query: int
    bindings: dict[str, str]
    claim_ids: list[int]                       # one per hop, in order
    requirement: int | None = None             # the property claim that met the requirement
    hypothesis: str = ""
    notes: list[str] = field(default_factory=list)
    annotates: str = ""                        # a process route: the start node it describes
    phase_unstated: bool = False               # the requirement's source names no phase


def form_group(node: str | None) -> tuple[str, int] | None:
    """(composition, space group) of a database form id such as "TiO2 [#136]"."""
    m = re.fullmatch(r"(.+?) \[#(\d+)\]", node or "")
    return (m[1], int(m[2])) if m else None


def named_phase(node: str | None) -> tuple[str, str] | None:
    """(composition, phase) of a node a paper named, such as "TiO2 [rutile]"; not a database
    form and not a form bucket ("HfO2 [form not stated]")."""
    if not _is_phase(node) or form_group(node):
        return None
    key, phase = _phase_of(node)
    return None if phase.startswith("form not stated") else (key, phase)


def graph_of(store: EvidenceStore, tiers: tuple[str, ...] | None = None,
             forms: list[str] = (), same_form: Callable[[str, str, int], bool] | None = None
             ) -> nx.MultiDiGraph:
    """Edges from verified relation claims; with `tiers`, only claims in those tiers (a relation
    the reader marked unclear is tier inferred and carries no chain). With `same_form`, a phase a
    paper names is also a form of each database form in `forms` it identifies ("TiO2 [rutile]"
    and "TiO2 [#136]"); `same_form(composition, phase, space group)` decides."""
    g = nx.MultiDiGraph()
    verified = {c.id for c in store.claims() if c.verified and (tiers is None or c.tier in tiers)}
    for r in store.relations():
        if r["claim_id"] not in verified or r["type"] in ("part_of", "traced_to",
                                                           "figure_of_merit"):
            continue
        g.add_edge(r["from_entity"], r["to_entity"], type=r["type"], claim=r["claim_id"])
        if r["type"] in UNDIRECTED:
            g.add_edge(r["to_entity"], r["from_entity"], type=r["type"], claim=r["claim_id"])
    for n in list(g.nodes):                     # a phase node is a form of its composition
        if " [" in n and n.endswith("]"):
            g.add_edge(n, n.split(" [", 1)[0], type="form_of", claim=None)
    if same_form:
        for n in list(g.nodes):
            if (named := named_phase(n)) is None:
                continue
            for f in forms:
                if (fg := form_group(f)) and fg[0] == named[0] and same_form(*named, fg[1]):
                    g.add_edge(n, f, type="form_of", claim=None)
    return g


def _steps(g: nx.MultiDiGraph, node: str | None, relation: str, forward: bool):
    """(other node, claim id) for edges of this type leaving (forward) or entering `node`."""
    if node is None:
        for a, b, d in g.edges(data=True):
            if d["type"] == relation:
                yield (a, b, d["claim"])
        return
    if node not in g:
        return
    edges = g.out_edges(node, data=True) if forward else g.in_edges(node, data=True)
    for a, b, d in edges:
        if d["type"] == relation:
            yield (a, b, d["claim"])


def _is_phase(node: str | None) -> bool:
    return bool(node) and " [" in node and node.endswith("]")


def _phase_of(node: str) -> tuple[str, str]:
    if " [" in node and node.endswith("]"):
        key, phase = node[:-1].split(" [", 1)
        return key, phase
    return node, ""


def requirement_claim(store: EvidenceStore, node: str, req, allowed: tuple[str, ...],
                      sources: set[str] | None = None,
                      same_form: Callable[[str, str, int], bool] | None = None,
                      unstated_phase: bool = False,
                      held: Callable[[Claim], bool] | None = None) -> Claim | None:
    """A verified, counted claim for the node's property that meets the requirement. For a
    phase node, the claim must be about that composition and state that phase. With `sources`,
    the claim must come from one of them. With `same_form`, a claim about a database form the
    phase identifies counts too (a measured k of "TiO2 [#136]" is one of "TiO2 [rutile]").
    With `unstated_phase`, only claims about the composition itself whose source states no
    phase at all count (never one that states another phase or is about another form).
    `held(claim)` excludes values the matrix holds for checking (they are never scored).
    When the claim's passage gives several values (film thicknesses, say), all of them must meet
    the requirement: the first one quoted is not the material's value."""
    key, phase = _phase_of(node)
    passages = passage_values(store, req.property)
    for c in store.claims(property=req.property):
        if not c.verified or c.tier not in allowed or isinstance(c.value, bool):
            continue
        if held and (held(c) or c.conditions.get("needs_check")):
            continue
        if sources is not None and c.source_id not in sources:
            continue
        if not (c.subject == key or c.subject.startswith(f"{key} [")):
            continue
        stated = (c.conditions.get("phase", "") + " " + c.subject).lower()
        fg = form_group(c.subject)
        if unstated_phase:
            bucket = _phase_of(c.subject)[1]
            if c.conditions.get("phase") or not (c.subject == key
                                                 or bucket.startswith("form not stated")):
                continue
        elif phase and phase not in stated and not (same_form and fg and same_form(key, phase,
                                                                                   fg[1])):
            continue
        if req.op is None or req.value is None or all(
                meets(v, req.op, req.value) for v in passages.get(passage_of(c), [float(c.value)])):
            return c
    return None


def passage_of(c: Claim) -> tuple:
    return (c.source_id, c.subject, c.property, " ".join(c.snippet.split()))


def passage_values(store: EvidenceStore, prop: str) -> dict[tuple, list[float]]:
    """Distinct values of verified claims for `prop`, by passage (source, subject, snippet)."""
    out: dict[tuple, list[float]] = {}
    for c in store.claims(property=prop):
        if c.verified and not isinstance(c.value, bool) and isinstance(c.value, (int, float)):
            vals = out.setdefault(passage_of(c), [])
            if float(c.value) not in vals:
                vals.append(float(c.value))
    return out


def run_query(store: EvidenceStore, q: PathQuery, index: int, starts: list[str],
              allowed: tuple[str, ...] = ("measured", "computed"),
              stats: dict | None = None,
              proposes: Callable[[str, str], bool] | None = None,
              same_form: Callable[[str, str, int], bool] | None = None,
              held: Callable[[Claim], bool] | None = None,
              missing: list | None = None) -> list[Chain]:
    """Chains that satisfy the query. Hops and the requirement must be in `allowed` tiers.
    `proposes(hypothesis, start node)` says whether a hypothesis names a new material; when it
    does not, the chain is a process route annotating the start node. `stats["deepest"]`
    receives how many hops some partial chain satisfied (len(hops) + 1 means the requirement
    failed, not a hop). `missing` receives (bindings, node) for each chain that completes every
    hop but finds no counted value for its requirement: what a targeted search should look for
    (process routes excluded, since their value must come from a hop's own paper)."""
    g = graph_of(store, allowed, starts, same_form)
    source_of = {c.id: c.source_id for c in store.claims()}
    chains: list[Chain] = []
    stats = {} if stats is None else stats
    stats["deepest"] = 0

    def extend(i: int, bound: dict[str, str], claims: list[int]) -> None:
        stats["deepest"] = max(stats["deepest"], i)
        if len(chains) >= MAX_CHAINS:
            return
        if i == len(q.hops):
            try:
                # a phase variable fills in as its phase label ("cubic"), others as their node
                # (a database form such as "TiO2 [#136]" fills in as its composition)
                name = q.hypothesis.format(**{k: (fg[0] if (fg := form_group(v)) else
                                                  _phase_of(v)[1] or v)
                                              for k, v in bound.items()})
            except (KeyError, IndexError, ValueError):
                name = " / ".join(bound.values())
            start = bound.get(q.start, "")
            route = bool(proposes and start and not proposes(name, start))
            req, unstated = None, False
            if q.require:
                node = bound.get(q.require.var)
                same = {source_of[c] for c in claims if c in source_of} if route else None
                found = (requirement_claim(store, node, q.require, allowed, same, same_form,
                                           held=held) if node else None)
                if found is None and node and not route and named_phase(node):
                    # A value for the composition whose source names no phase: kept, and
                    # labelled, since it may be for another phase (like 'conditions not stated').
                    found = requirement_claim(store, node, q.require, allowed, None, same_form,
                                              unstated_phase=True, held=held)
                    unstated = found is not None
                if found is None:
                    if missing is not None and node and not route:
                        missing.append((dict(bound), node))
                    return
                req = found.id
            chains.append(Chain(index, dict(bound), list(claims), req, name,
                                annotates=start if route else "", phase_unstated=unstated))
            return
        hop = q.hops[i]
        src, dst = bound.get(hop.source), bound.get(hop.target)
        written = lambda n: _is_phase(n) and not form_group(n)  # a phase as papers write it
        if hop.relation == "form_of" and (written(dst) or (src is not None
                                                           and not written(src))):
            # form_of runs from a written phase to its composition or database form; accept it
            # written either way
            hop = hop.model_copy(update={"source": hop.target, "target": hop.source})
            src, dst = dst, src
        if src is not None:
            for a, b, claim in _steps(g, src, hop.relation, True):
                if dst is None or b == dst:
                    extend(i + 1, {**bound, hop.target: b}, claims + ([claim] if claim else []))
        elif dst is not None:
            for a, b, claim in _steps(g, dst, hop.relation, False):
                extend(i + 1, {**bound, hop.source: a}, claims + ([claim] if claim else []))
        else:
            for a, b, claim in _steps(g, None, hop.relation, True):
                extend(i + 1, {**bound, hop.source: a, hop.target: b},
                       claims + ([claim] if claim else []))

    for s in (starts or [None]):
        extend(0, {q.start: s} if s else {}, [])
    unique: dict[tuple, Chain] = {}
    for c in chains:
        unique.setdefault((c.hypothesis, tuple(c.claim_ids), c.requirement), c)
    return list(unique.values())


def record(store: EvidenceStore, chain: Chain, q: PathQuery) -> int:
    """Store the chain as an inferred-tier claim about the material it points to (once: a chain
    found again returns the claim already stored)."""
    sid = "derived:path_query"
    store.add_source(Source(id=sid, kind="derived",
                            title="Multi-hop path query over verified relation claims"))
    path = " > ".join(f"#{i}" for i in chain.claim_ids)
    if chain.requirement:
        path += f" > #{chain.requirement}"
    conditions = {"path": path, "query": q.description,
                  "bindings": "; ".join(f"{k}={v}" for k, v in chain.bindings.items())}
    subject = chain.hypothesis
    if chain.annotates:                         # a process route, about the start material
        subject = chain.annotates
        conditions["route"] = chain.hypothesis
        hops = {c.id: c for c in store.claims() if c.id in chain.claim_ids}
        stated = {k: v for i in chain.claim_ids if i in hops
                  for k, v in hops[i].conditions.items() if k not in ROUTE_BOOKKEEPING}
        if stated:      # as the relation itself states them: method, temperature, co-reactant
            conditions["route_conditions"] = "; ".join(f"{k}: {v}" for k, v in stated.items())
    if q.require:
        conditions["requirement"] = (f"{q.require.property} {q.require.op or ''} "
                                     f"{'' if q.require.value is None else q.require.value:}").strip()
    for old in store.claims(subject, f"path:{chain.query}"):
        if old.conditions.get("path") == conditions["path"]:
            return old.id                       # found again (e.g. after a follow-up search)
    caveats = []
    if chain.phase_unstated and chain.requirement:
        caveats.append(f"the source of #{chain.requirement} states no phase; the value may be "
                       "for another phase")
    req = next((c for c in store.claims() if c.id == chain.requirement), None)
    if req is not None:
        vals = passage_values(store, req.property).get(passage_of(req), [])
        if len(vals) > 1:
            caveats.append(f"the passage of #{chain.requirement} gives {len(vals)} values "
                           f"({min(vals):g} to {max(vals):g}), so the value varies")
    if caveats:
        conditions["caveat"] = "; ".join(caveats)
    cid = store.add_claim(Claim(
        subject=subject, property=f"path:{chain.query}", value=True, tier="inferred",
        method="path query", source_id=sid, snippet="", verified=True, agent="code",
        conditions=conditions))
    for i in chain.claim_ids + ([chain.requirement] if chain.requirement else []):
        store.link(subject, "supported_by", f"claim:{i}", cid)
    return cid
