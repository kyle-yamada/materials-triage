"""The multi-hop step (design note §5): read typed relations from papers, then execute the plan's
path queries over the graph.

Relations come from three places: papers this run already downloaded (text beyond the abstract
first), papers found by each path query's search phrase, and relations earlier runs verified
(the site graph). Each paper goes to the relation reader once, in parallel; each relation is
verified (exact quote naming both materials) before it becomes an edge.
"""
import hashlib
import re
from concurrent.futures import ThreadPoolExecutor

from ..graph import paths
from ..graph.matrix import held_database_value, held_for_check
from ..graph.relations import check_relation, not_a_dopant, read_relations, store_relation
from ..graph.store import Source
from ..llm.base import LLMError, LLMRefusal, LLMTimeout
from ..net.client import NetworkError
from .landscape import mention_count
from . import citations
from .search import Paper, fetch_text


def relation_types(queries) -> list[str]:
    return sorted({h.relation for q in queries for h in q.hops if h.relation != "form_of"})


# Targeted reading: per host and relation type, a search for papers that state that relation
# about that host (the papers read for property values rarely do).
TARGETED = {"stabilizes": "{host} doped stabilized phase",
            "dopes": "{host} doping dopant",
            "precursor_for": "{host} precursor deposition",
            "reacts_with": "{host} reaction interface",
            "isostructural_with": "{host} isostructural"}


def host_names(keys) -> list[str]:
    """Composition keys fit to search on: the formula without a form ('HfO2 [#14]' -> HfO2),
    once each; names that are not a formula (descriptions with spaces) are left out."""
    out = []
    for k in keys:
        name = k.split(" [")[0].strip()
        if name and " " not in name and name not in out:
            out.append(name)
    return out


def gather_relations(lit, queries, budget: int, hosts=(), targeted: int = 0,
                     per_search: int = 2) -> tuple[int, int, list[str]]:
    """Read papers for relations: up to `budget` the run holds or the queries' phrases find, and
    up to `targeted` more found by searching each host for each relation type (`per_search`
    papers a search, hosts in the order given). Returns (papers read, relations kept, notes)."""
    types = relation_types(queries)
    if not types or budget <= 0:
        return 0, 0, []
    notes: list[str] = []
    focus = "; ".join(q.description for q in queries)
    # Papers this run already holds, readable text first.
    held = [(sid, shown) for sid, (shown, _) in lit.texts.items()]
    sources = {s.id: s for s in lit.store.sources()}
    held.sort(key=lambda t: sources[t[0]].coverage == "abstract_only" if t[0] in sources else True)
    # The queries' own phrases get at least half the budget; held papers fill the rest.
    phrases = [q.search for q in queries if q.search]
    todo: list[tuple[str, str]] = held[:budget - (budget // 2 if phrases else 0)]

    def search(phrase: str, room: int) -> int:
        """Fetch up to `room` new papers for a phrase; returns how many were added."""
        nonlocal notes
        try:
            found, _, more = lit._search([phrase], phrase, room)
        except NetworkError as e:          # _search already absorbs per-source failures
            notes.append(f"relation search failed: {e}")
            return 0
        notes += more
        added = 0
        for p in found:
            sid = f"doi:{p.doi}"
            if added >= room or sid in lit.texts or any(t[0] == sid for t in todo):
                continue
            notes += add_paper(lit, p)
            todo.append((sid, lit.texts[sid][0]))
            added += 1
        return added

    room = budget - len(todo)
    for phrase in phrases:
        if room <= 0:
            break
        room -= search(phrase, room)
    room, targeted_read = max(0, targeted), 0
    for host in host_names(hosts):
        for rel in types:
            if room <= 0 or rel not in TARGETED:
                continue
            n = search(TARGETED[rel].format(host=host), min(per_search, room))
            room -= n
            targeted_read += n
    if targeted_read:
        notes.append(f"{targeted_read} papers were found by searching each candidate host for "
                     "the relations the path queries use.")
    kept, more = read_relations_from(lit, todo, types, focus)
    return len(todo), kept, notes + more


def add_paper(lit, p: Paper) -> list[str]:
    """Fetch a paper's text, store it as a source and hold it for reading. Returns notes."""
    sid = f"doi:{p.doi}"
    text, coverage, notes, text_url = fetch_text(lit.net, p, lit.config.site.contact_email)
    name = f"texts/{hashlib.sha256(p.doi.encode()).hexdigest()[:20]}.txt"
    lit.ws.write(name, text)
    lit.store.add_source(Source(id=sid, kind="paper", title=p.title, doi=p.doi,
                                url=f"https://doi.org/{p.doi}", text_path=name,
                                coverage=coverage, text_url=text_url, found_by=p.sources))
    lit.texts[sid] = (text[:lit.config.site.budgets.max_chars_per_paper], name)
    lit.read_dois.add(p.doi)
    return list(notes)


def read_relations_from(lit, todo: list[tuple[str, str]], types: list[str],
                        focus: str) -> tuple[int, list[str]]:
    """Read each paper for relations, in parallel; keep those whose quote checks out."""
    workers = max(1, lit.config.site.budgets.parallel_reads)
    notes: list[str] = []

    def read(item):
        sid, shown = item
        try:
            return read_relations(lit.llm, shown, types, focus), None
        except LLMTimeout as e:
            return [], f"paper skipped: every relation reader model timed out on {sid} ({e})"
        except LLMRefusal as e:
            return [], f"paper skipped: the relation reader model declined {sid} ({e})"
        except LLMError as e:
            return [], f"relation reader failed on {sid}: {e}"

    with ThreadPoolExecutor(max_workers=min(workers, max(1, len(todo)))) as pool:
        results = list(pool.map(read, todo))
    kept = 0
    for (sid, _), (relations, error) in zip(todo, results):
        if error:
            notes.append(error)
            continue
        full = lit.ws.path(lit.texts[sid][1]).read_text()
        for r in relations:
            if r.relation not in types:
                continue
            reason = check_relation(r, full) or not_a_dopant(lit.resolver, r)
            if reason:
                lit.store.drop("(relations)", sid, reason, r.model_dump())
                continue
            store_relation(lit.store, lit.resolver, r, sid)
            kept += 1
    return kept, notes


def citation_relations(lit, queries, budget: int, hosts=(), max_seeds: int = 4,
                       expand: int = 3) -> tuple[int, int, list[str]]:
    """Read up to `budget` papers found by following citations from the papers that already
    gave a verified relation (literature/citations.py). Returns (papers read, kept, notes)."""
    types = relation_types(queries)
    if not types or budget <= 0:
        return 0, 0, []
    focus = "; ".join(q.description for q in queries)
    papers, notes = citations.walk(lit.net, lit.store, types, list(hosts), focus,
                                   lit.openalex_key, budget, max_seeds, expand, lit.read_dois)
    todo = []
    for p in papers:
        notes += add_paper(lit, p)
        todo.append((f"doi:{p.doi}", lit.texts[f"doi:{p.doi}"][0]))
    kept, more = read_relations_from(lit, todo, types, focus)
    return len(todo), kept, notes + more


def proposes_material(resolver):
    """Whether a chain's hypothesis names a material other than the one it started from: a
    composition or a variant ("Y-doped HfO2"), not a process description ("HfO2 via TDMAHf")."""
    def proposes(hypothesis: str, start: str) -> bool:
        r = resolver.resolve(hypothesis)
        base = paths._phase_of(start)[0]
        if r.kind in ("formula", "variant"):
            return r.key != base
        return base.lower() not in hypothesis.lower()
    return proposes


def _held(registry, q):
    """A test for values the matrix holds for checking (check_when), which never count."""
    if registry is None or not q.require:
        return None
    try:
        entry = registry.get(q.require.property)
    except KeyError:
        return None
    return lambda c, e=entry: bool(held_for_check(c, e) or held_database_value(c, e))


def requirement_gaps(store, queries, starts: list[str], allowed: tuple[str, ...], resolver=None,
                     registry=None) -> list[tuple[int, str, str]]:
    """(query index, start node, requirement node) for chains that complete every hop but find
    no counted value for the requirement. The relation half was found; the value half was never
    looked for, since the candidates' own searches keep whatever phases papers happen to state.
    A targeted search ("tetragonal ZrO2 dielectric constant") looks for it."""
    out: list[tuple[int, str, str]] = []
    proposes = proposes_material(resolver) if resolver else None
    for i, q in enumerate(queries):
        if not q.require:
            continue
        missing: list = []
        paths.run_query(store, q, i, starts, allowed, None, proposes,
                        resolver.phase_matches if resolver else None, _held(registry, q),
                        missing)
        for bound, node in missing:
            item = (i, bound.get(q.start, ""), node)
            if item not in out:
                out.append(item)
    return out


def mention_names(chain, resolver=None) -> list[str]:
    """Ways papers write a chain's hypothesis: as the template filled it ("Y-doped HfO2"),
    with a space for the hyphen, and with an element dopant spelled out ("yttrium-doped HfO2")."""
    from pymatgen.core import Element
    names = [chain.hypothesis]
    for value in chain.bindings.values():
        sym = paths._phase_of(value)[0]
        try:
            long = Element(sym).long_name.lower()
        except (ValueError, KeyError):
            continue
        if re.search(rf"(?<![A-Za-z]){re.escape(sym)}(?![a-z])", chain.hypothesis):
            names.append(re.sub(rf"(?<![A-Za-z]){re.escape(sym)}(?![a-z])", long,
                                chain.hypothesis, count=1))
    names += [n.replace("-doped", " doped") for n in names if "-doped" in n]
    return list(dict.fromkeys(names))


def hypothesis_mentions(net, chain, api_key: str | None, resolver=None) -> tuple[int | None, list[str]]:
    """The most indexed works (OpenAlex) that mention the hypothesis under any of its names,
    without the context words: a rough check of whether the chain found something new. A name
    papers write some other way ("Y:HfO2") is missed, so a low count is a lead to check, not
    proof of novelty. None when no count could be had."""
    names = mention_names(chain, resolver)
    counts = [mention_count(net, n, "", api_key) for n in names]
    known = [c for c in counts if c is not None]
    return (max(known) if known else None), names


def execute(store, queries, starts: list[str], allowed: tuple[str, ...], resolver=None,
            registry=None) -> tuple[list[paths.Chain], list[str]]:
    """Chains, and for each query that found none, the hop where every partial chain stopped.
    With the registry, a value held for checking (check_when) never completes a chain."""
    chains, notes = [], []
    proposes = proposes_material(resolver) if resolver else None
    for i, q in enumerate(queries):
        stats: dict = {}
        found = paths.run_query(store, q, i, starts, allowed, stats, proposes,
                                resolver.phase_matches if resolver else None,
                                _held(registry, q))
        for chain in found:
            chain.notes.append(q.description)
            chains.append(chain)
            paths.record(store, chain, q)
        if not found:
            k = stats.get("deepest", 0)
            if k < len(q.hops):
                h = q.hops[k]
                where = (f"no verified '{h.relation}' relation from {h.source} to {h.target}"
                         + (" after the earlier hops" if k else ""))
            else:
                where = (f"no counted {q.require.property} value for {q.require.var}"
                         if q.require else "no complete chain")
            notes.append(f"Path query '{q.description}' found no chain: {where} "
                         f"(hop {min(k + 1, len(q.hops))} of {len(q.hops)}).")
    return chains, notes
