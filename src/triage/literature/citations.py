"""Following citations to papers that state the relations a path query needs (design note §5).

Keyword searches for relations ("HfO2 doped stabilized phase") mostly return papers about
something nearby, and a paper read for property values rarely states a relation. A scientist
looking for the chain behind a question reads one paper that states a relation, then the papers
it cites and the papers that cite those. This is that step, kept small:

1. Seeds: papers that already gave a verified relation of a type the queries use.
2. Backward: the works each seed cites, kept when the title or abstract names a relation word
   and one of the run's hosts (a seed's reference list is mostly about other things).
3. Forward: the works citing the best of those, filtered on the server by the relation's words
   and kept by the same test. An older on-topic reference has been cited by the papers that
   followed it; a new seed has hardly been cited yet.
4. A paper reached from more than one seed comes first (PaperQA2 ranks citation neighbours by
   this overlap too), then by its words against the queries.

Only OpenAlex metadata is used; the papers chosen are read like any other.
"""
import re

from pymatgen.core import Composition

from ..net.client import NetworkError
from .search import OPENALEX, Paper, openalex_paper
from .text import normalize, rank

BATCH = 40              # OpenAlex IDs per filter request
CITERS = 25             # citing works fetched per expanded reference
COUNTED = ("measured", "computed")   # a relation the reader marked unclear seeds nothing

# Words that show a title or abstract is about a relation type, and the words a forward search
# filters citing works by.
RELATION_WORDS = {"stabilizes": (r"stabili[sz]|dop(?:ed|ant|ing)", "doped stabilized phase"),
                  "dopes": (r"dop(?:ed|ant|ing)", "doped"),
                  "precursor_for": (r"precursor", "precursor deposition"),
                  "reacts_with": (r"react|interface", "reaction interface"),
                  "isostructural_with": (r"isostructural|isotypic|solid solution", "isostructural")}


def host_pattern(hosts: list[str]) -> re.Pattern | None:
    """A host as papers write it: its formula, an element symbol inside a formula (Hf in
    Hf0.5Zr0.5O2), or the element's name stem (hafn- for hafnia and hafnium)."""
    parts: list[str] = []
    for h in hosts:
        parts.append(re.escape(h.lower()))
        try:
            elements = [e for e in Composition(h).elements if e.symbol != "O"]
        except (ValueError, KeyError):
            continue
        for e in elements:
            parts.append(rf"(?<![a-z]){e.symbol.lower()}(?=[\d.x:\-]|o\d)")
            stem = re.sub(r"(ium|um)$", "", e.long_name.lower())
            if len(stem) >= 4:
                parts.append(re.escape(stem))
    return re.compile("|".join(dict.fromkeys(parts))) if parts else None


def on_topic(paper: Paper, relation: re.Pattern, host: re.Pattern | None) -> bool:
    text = normalize(f"{paper.title} {paper.abstract}").lower()
    return bool(relation.search(text)) and (host is None or bool(host.search(text)))


def _works(net, params: dict, api_key: str | None) -> list[dict]:
    r = net.get(OPENALEX, {**params, "api_key": api_key})
    if r.status != 200:
        raise NetworkError(f"OpenAlex returned HTTP {r.status}")
    return [w for w in r.json().get("results") or [] if w.get("doi")]


def _wid(w: dict) -> str:
    return (w.get("id") or "").rsplit("/", 1)[-1]


def cited_works(net, doi: str, api_key: str | None) -> list[dict]:
    """The works a paper cites (OpenAlex records)."""
    r = net.get(f"{OPENALEX}/doi:{doi}", {"select": "referenced_works", "api_key": api_key})
    if r.status != 200:
        raise NetworkError(f"OpenAlex returned HTTP {r.status}")
    ids = [w.rsplit("/", 1)[-1] for w in r.json().get("referenced_works") or []]
    out: list[dict] = []
    for i in range(0, len(ids), BATCH):
        part = ids[i:i + BATCH]
        out += _works(net, {"filter": f"openalex_id:{'|'.join(part)}", "per_page": len(part)},
                      api_key)
    return out


def citing_works(net, work_id: str, search: str, api_key: str | None) -> list[dict]:
    """Works that cite one work and match the search words, most relevant first."""
    return _works(net, {"filter": f"cites:{work_id}", "search": search, "per_page": CITERS},
                  api_key)


def seeds(store, relation: str, host: re.Pattern | None, limit: int) -> list[str]:
    """DOIs of papers with verified, counted relations of this type about one of the hosts (the node the
    relation points to, or the host as the paper wrote it), most such relations first. A
    relation about another material leads to that material's literature."""
    count: dict[str, int] = {}
    for c in store.claims():
        if (c.property != f"relation:{relation}" or not c.verified
                or c.tier not in COUNTED or not c.source_id.startswith("doi:")):
            continue
        about = " ".join(str(c.conditions.get(k, "")) for k in ("to", "host_as_written",
                                                                 "object_as_written")).lower()
        if host is not None and not host.search(about):
            continue
        count[c.source_id[4:]] = count.get(c.source_id[4:], 0) + 1
    return sorted(count, key=lambda d: (-count[d], d))[:limit]


def walk(net, store, types: list[str], hosts: list[str], focus: str, api_key: str | None,
         limit: int, max_seeds: int, expand: int, read: set[str]) -> tuple[list[Paper], list[str]]:
    """Up to `limit` papers not yet read, found by following citations from the seeds: each
    relation type walked on its own, the budget shared between types in turn."""
    types = [t for t in types if t in RELATION_WORDS]
    host = host_pattern(hosts)
    if limit <= 0 or not types or host is None:
        return [], []
    per_type: list[list[Paper]] = []
    notes: list[str] = []
    for t in types:
        picked, more = _walk_one(net, store, t, host, f"{focus} {' '.join(hosts)}", api_key,
                                 limit, max_seeds, expand, read)
        per_type.append(picked)
        notes += more
    out: list[Paper] = []
    seen: set[str] = set()
    for i in range(limit):
        for picked in per_type:
            if i < len(picked) and picked[i].doi not in seen and len(out) < limit:
                out.append(picked[i])
                seen.add(picked[i].doi)
    return out, notes


def _walk_one(net, store, relation_type: str, host: re.Pattern, focus: str,
              api_key: str | None, limit: int, max_seeds: int, expand: int,
              read: set[str]) -> tuple[list[Paper], list[str]]:
    words, phrase = RELATION_WORDS[relation_type]
    relation = re.compile(words)
    start = seeds(store, relation_type, host, max_seeds)
    if not start:
        return [], [f"No paper gave a verified '{relation_type}' relation about a host, so no "
                    "citations were followed for it."]
    notes: list[str] = []
    found: dict[str, Paper] = {}
    reached: dict[str, set[str]] = {}       # doi -> seeds it was reached from
    cites: dict[str, int] = {}              # doi -> times cited (for picking what to expand)
    wids: dict[str, str] = {}

    def keep(w: dict, how: str, seed: str) -> None:
        p = openalex_paper(w, how)
        if p.doi in read or p.doi in start or not on_topic(p, relation, host):
            return
        if p.doi in found:
            found[p.doi].sources = list(dict.fromkeys(found[p.doi].sources + [how]))
        else:
            found[p.doi] = p
        reached.setdefault(p.doi, set()).add(seed)
        cites[p.doi] = w.get("cited_by_count") or 0
        wids[p.doi] = _wid(w)

    for s in start:
        try:
            for w in cited_works(net, s, api_key):
                keep(w, f"cited by {s}", s)
        except (NetworkError, KeyError, ValueError) as e:
            notes.append(f"source openalex unavailable for the references of doi:{s}: {e}")
    backward = list(found)
    for doi in sorted(backward, key=lambda d: (-len(reached[d]), -cites[d]))[:expand]:
        seed = sorted(reached[doi])[0]
        try:
            for w in citing_works(net, wids[doi], phrase, api_key):
                keep(w, f"cites {doi}", seed)
        except (NetworkError, KeyError, ValueError) as e:
            notes.append(f"source openalex unavailable for the works citing doi:{doi}: {e}")
    pool = list(found.values())
    words_order = rank(focus, [f"{p.title} {p.abstract}" for p in pool])
    position = {i: n for n, i in enumerate(words_order)}
    # Shared neighbours first; then works citing an on-topic reference, which the server's search
    # already filtered (about 4 in 5 on topic in a probe, against 1 in 5 for a reference list).
    forward = lambda p: not any(h.startswith("cites ") for h in p.sources)
    order = sorted(range(len(pool)), key=lambda i: (-len(reached[pool[i].doi]),
                                                    forward(pool[i]), position[i]))
    picked = [pool[i] for i in order[:limit]]
    notes.append(f"'{relation_type}': citations followed from {len(start)} papers that stated "
                 f"one about a host; {len(backward)} cited works and "
                 f"{len(found) - len(backward)} citing works were on topic.")
    return picked, notes


def value_sources(net, store, node: str, terms: list[str], api_key: str | None, limit: int,
                  read: set[str]) -> list[Paper]:
    """For a chain that reached a phase with no counted value: the works cited by the papers
    that stated a relation into that phase, whose title or abstract names the host and the
    property. A paper that says "Y stabilizes orthorhombic HZO" usually cites where the
    orthorhombic phase's permittivity was measured."""
    if limit <= 0:
        return []
    from ..graph.paths import _phase_of
    key, phase = _phase_of(node)
    host = host_pattern([key])
    prop = re.compile("|".join(re.escape(normalize(t).lower()) for t in terms if len(t) > 2))
    if host is None or not prop.pattern:
        return []
    start = sorted({c.source_id[4:] for c in store.claims()
                    if c.property.startswith("relation:") and c.verified and c.tier in COUNTED
                    and c.conditions.get("to") == node and c.source_id.startswith("doi:")})
    found: dict[str, Paper] = {}
    for s in start:
        try:
            works = cited_works(net, s, api_key)
        except (NetworkError, KeyError, ValueError):
            continue
        for w in works:
            p = openalex_paper(w, f"cited by {s}")
            text = normalize(f"{p.title} {p.abstract}").lower()
            if p.doi not in read and p.doi not in found and host.search(text) and prop.search(text):
                found[p.doi] = p
    pool = list(found.values())
    order = rank(f"{key} {phase} {' '.join(terms)}", [f"{p.title} {p.abstract}" for p in pool])
    return [pool[i] for i in order[:limit]]
