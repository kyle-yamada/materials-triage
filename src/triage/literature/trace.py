"""Tracing second-hand values to their primary papers (design note §4).

A value a paper quotes from another study (a review's table, or "as reported in [12]") is kept
as second-hand. Here code looks up the quoting paper's reference list in OpenAlex, picks the
cited works whose title or abstract names both the material and the property, and reads them
with the primary-paper reader. When a cited work states the same value for the same material,
the first-hand claim is stored and linked to the second-hand one (`traced_to`). When no cited
work can be read or none states the value, the second-hand claim stays as it is, labelled.
"""
import re

from ..graph.store import Claim
from ..net.client import NetworkError
from .queries import property_terms
from .search import OPENALEX, Paper, _abstract
from .text import normalize, rank

BATCH = 40          # OpenAlex IDs per filter request


def second_hand(claims: list[Claim]) -> list[Claim]:
    return [c for c in claims if c.agent == "reader" and c.conditions.get("secondary_source")
            and not c.subject.startswith("(")]


def references(net, doi: str, api_key: str | None) -> list[Paper]:
    """The works a paper cites, with abstracts and open-access links."""
    r = net.get(f"{OPENALEX}/doi:{doi}", {"select": "referenced_works", "api_key": api_key})
    if r.status != 200:
        raise NetworkError(f"OpenAlex returned HTTP {r.status}")
    ids = [w.rsplit("/", 1)[-1] for w in r.json().get("referenced_works") or []]
    out = []
    for i in range(0, len(ids), BATCH):
        part = ids[i:i + BATCH]
        r = net.get(OPENALEX, {"filter": f"openalex_id:{'|'.join(part)}", "per_page": len(part),
                               "api_key": api_key})
        if r.status != 200:
            raise NetworkError(f"OpenAlex returned HTTP {r.status}")
        for w in r.json()["results"]:
            if not w.get("doi"):
                continue
            loc = w.get("best_oa_location") or {}
            urls = [loc.get("pdf_url"), (w.get("open_access") or {}).get("oa_url")]
            out.append(Paper(doi=w["doi"].removeprefix("https://doi.org/").lower(),
                             title=w.get("title") or "", year=w.get("publication_year"),
                             abstract=_abstract(w.get("abstract_inverted_index")),
                             oa_urls=[u for u in dict.fromkeys(urls) if u],
                             sources=["openalex"]))
    return out


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", normalize(text).lower()))


def likely_sources(claim: Claim, refs: list[Paper], term: str, limit: int = 1) -> list[Paper]:
    """Cited works whose title or abstract names the material and the property, best first."""
    material = claim.conditions.get("material_as_written") or claim.subject
    need_m = _words(material) - {"doped", "the", "and", "of"}
    need_p = _words(term)
    texts = [f"{p.title} {p.abstract}" for p in refs]
    keep = [i for i, t in enumerate(texts)
            if need_m and need_m <= _words(t) and need_p & _words(t)]
    if not keep:
        return []
    order = rank(f"{material} {term}", [texts[i] for i in keep])
    return [refs[keep[i]] for i in order[:limit]]


def same_value(a: Claim, b: Claim, tolerance: float) -> bool:
    if isinstance(a.value, bool) or isinstance(b.value, bool):
        return a.value == b.value
    scale = max(abs(float(a.value)), abs(float(b.value)), 1e-12)
    return abs(float(a.value) - float(b.value)) / scale <= max(tolerance, 0.02)


def trace(lit, limit: int) -> list[str]:
    """Read up to `limit` cited papers for the run's second-hand values and link what matches."""
    if limit <= 0:
        return []
    store = lit.store
    pending = second_hand(store.claims())
    if not pending:
        return []
    notes: list[str] = []
    by_source: dict[str, list[Claim]] = {}
    for c in pending:
        by_source.setdefault(c.source_id, []).append(c)
    plan: list[tuple[Claim, Paper]] = []
    unreadable = 0
    for source_id, claims in by_source.items():
        if not source_id.startswith("doi:"):
            continue
        try:
            refs = references(lit.net, source_id[4:], lit.openalex_key)
        except (NetworkError, KeyError, ValueError) as e:
            notes.append(f"source openalex unavailable for the references of {source_id}: {e}")
            continue
        for c in claims:
            entry = lit.wanted.get(c.property)
            if entry is None:
                continue
            for p in likely_sources(c, refs, property_terms([entry])[0]):
                if lit._readable(p):
                    plan.append((c, p))
                else:
                    unreadable += 1
    papers: dict[str, Paper] = {}
    for c, p in plan:
        if p.doi not in lit.read_dois and len(papers) < limit:
            papers.setdefault(p.doi, p)
    before = {c.id for c in store.claims()}
    if papers:
        notes += lit._read_many("(tracing)", list(papers.values()), "", None)
    fresh = [c for c in store.claims() if c.id not in before and c.agent == "reader"
             and not c.conditions.get("secondary_source")]
    traced = 0
    for c, p in plan:
        tol = lit.wanted[c.property].tolerance if c.property in lit.wanted else 0.05
        match = next((f for f in fresh if f.source_id == f"doi:{p.doi}" and f.subject == c.subject
                      and f.property == c.property and same_value(c, f, tol or 0.05)), None)
        if match:
            store.link(f"claim:{c.id}", "traced_to", f"claim:{match.id}", match.id)
            traced += 1
    notes.append(f"Second-hand values: {len(pending)}; cited papers read to trace them: "
                 f"{len(papers)}; traced to a first-hand value: {traced}; likely sources not "
                 f"open access: {unreadable}.")
    return notes
