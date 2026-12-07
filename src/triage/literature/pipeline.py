"""Literature seeding and per-candidate confirmation. Candidates are worked one at a time; the
papers found for one are downloaded and read in parallel, then verified in order."""
import hashlib
import shutil
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import re
from typing import Callable
from urllib.parse import urlsplit

from ..config import Config
from ..graph.entities import PHASES, Resolved, Resolver, cation_count, search_formula
from ..graph.forms import Form, bucket_id, matches
from ..graph.store import Claim, EvidenceStore, Source
from ..llm.base import LLM, LLMError, LLMRefusal, LLMTimeout
from ..net.client import NetClient, NetworkError
from ..orchestrator.workspace import Workspace, safe_name
from ..registry import PropertyEntry
from ..screen.db_screen import Candidate
from ..units import Units, canon
from .queries import condition_text, property_term, property_terms
from .reader import ExtractedClaim, read_paper
from .search import (Paper, doi_resolves, fetch_text, merge, search_arxiv, search_crossref,
                     search_europepmc, search_openalex, SEMANTIC)
from .text import fuse, normalize, passages, rank
from .verifier import Verified, check

_TIERS = {"experimental": "measured", "computed": "computed", "unclear": "inferred"}
# (verified entity, name as written) -> candidate, or None with a reason it cannot join the pool
Admit = Callable[[Resolved, str], "tuple[Candidate | None, str]"]


def _to_claim(x: ExtractedClaim, v: Verified, subject: str, entry: PropertyEntry,
              source_id: str) -> Claim:
    """The claim keeps the name as written, so the form it states can be audited."""
    conditions = {c.key: c.value for c in x.conditions if c.value}
    phase = (x.phase or v.entity.phase or "").lower().strip()
    if phase:
        conditions["phase"] = next((p for p in PHASES if p in phase), phase)
    if not x.from_this_work:
        conditions["secondary_source"] = "true"
    conditions["material_as_written"] = " ".join(x.material_name.split())
    if v.needs_check:
        conditions["needs_check"] = v.needs_check
    if canon(x.unit) != canon(entry.unit):
        conditions["reported_as"] = f"{x.value:g} {x.unit}"
    return Claim(subject=subject, property=x.property, value=v.value, unit=entry.unit,
                 tier=_TIERS[x.evidence_type], method="literature", source_id=source_id,
                 snippet=x.snippet, verified=True, agent="reader", conditions=conditions)


class LiteratureStep:
    def __init__(self, ws: Workspace, store: EvidenceStore, net: NetClient, llm: LLM,
                 config: Config, wanted: list[PropertyEntry], resolver: Resolver, units: Units,
                 context: str, openalex_key: str | None = None, cache=None):
        self.ws, self.store, self.net, self.llm, self.config = ws, store, net, llm, config
        self.wanted = {p.name: p for p in wanted}
        self.resolver, self.units = resolver, units
        self.context, self.openalex_key = context, openalex_key
        self.cache = cache                                    # ReaderCache, or None
        self.read_dois: set[str] = set()                      # each paper is read once per run
        self.supporting: dict[str, set[str]] = {}
        self.candidates: dict[str, Candidate] = {}            # claims may attach to these
        self.stated: dict[str, dict[str, str]] = {}           # property -> conditions requested
        # Set for literature-led plans: a material a paper gives a verified value may join.
        self.admit_found: Admit | None = None
        self.resolve_names = False       # defer unmatched names to layers 2-3
        self.unresolved: list[tuple] = []
        self.by_key: dict[str, list[Candidate]] = {}
        self.texts: dict[str, tuple[str, str]] = {}   # source id -> (text shown, saved path)

    def register(self, candidates: list[Candidate]) -> None:
        for c in candidates:
            if c.id not in self.candidates:
                self.candidates[c.id] = c
                self.by_key.setdefault(c.key, []).append(c)

    def claim_form(self, entity: Resolved, claim: ExtractedClaim) -> Form:
        stated = (claim.phase or "").lower().strip()
        label = entity.phase or next((p for p in PHASES if p in stated), stated)
        group = entity.spacegroup or self.resolver.form_of(entity.formula, label)
        return Form(spacegroup=group, label=label)

    def _match(self, entity: Resolved, claim: ExtractedClaim
               ) -> tuple[Candidate | None, str | None, Form]:
        """(candidate, related bucket, form). A bucket holds evidence about a composition in
        the pool that applies to no candidate's form: kept and linked, never applied."""
        same = self.by_key.get(entity.key, [])
        form = self.claim_form(entity, claim)
        if not same:
            return None, None, form
        # the most specific candidate that accepts the claim
        for wanted in (lambda c: c.is_database_form, lambda c: c.own_form.stated,
                       lambda c: True):
            for c in same:
                if wanted(c) and matches(form, c.spacegroup_number or None, c.own_form,
                                         c.is_database_form):
                    return c, None, form
        return None, bucket_id(entity.key, form), form

    def _ratio(self, entity: Resolved, claim: ExtractedClaim, text: str
               ) -> tuple[Resolved, str]:
        """Merge a ratio name with a composition only when the source says what it counts."""
        if not entity.possible:
            return entity, ""
        basis = (claim.ratio_basis or "").lower()
        said = normalize(text).lower()
        evidence = {"molar": r"mol(?:ar|e)?\b|mol\s*%", "atomic": r"atomic|at\.?\s*%|cation"}
        if basis in evidence and re.search(evidence[basis], said):
            parts = re.findall(r"[A-Z][A-Za-z0-9]*", claim.material_name)[-2:]
            if basis == "molar" or len({cation_count(p) for p in parts}) == 1:
                return self.resolver.resolve(entity.possible), ""
        return entity, (f"ratio basis not established; possibly {entity.possible}, but a ratio "
                        "can also count cycles, weight or volume")

    def _terms(self) -> list[str]:
        return property_terms(list(self.wanted.values()))

    def _at_conditions(self, start: str, names: list[str]) -> list[str]:
        """One more query per property the request wants at a stated condition ("polyimide
        thermal conductivity 150 °C"). Added to the plain queries, never in place of them:
        search engines match every word, so a condition alone would lose papers."""
        return [f"{start} {property_term(self.wanted[n])} {at}".strip() for n in sorted(names)
                if (at := condition_text(self.stated.get(n, {})))]

    def _source(self, name: str, query: str) -> list[Paper]:
        limit = self.config.site.budgets.max_search_results
        if name in ("openalex", SEMANTIC):
            return search_openalex(self.net, query, limit, self.openalex_key, name == SEMANTIC)
        return {"crossref": search_crossref, "europepmc": search_europepmc,
                "arxiv": search_arxiv}[name](self.net, query, limit)

    def _search(self, queries: list[str], rank_query: str, limit: int, semantic: bool = False
                ) -> tuple[list[Paper], int, list[str]]:
        """`semantic`: also search OpenAlex by meaning. Only for queries on the context, not
        ones naming a material: embeddings match formulas poorly."""
        found: dict[str, list[Paper]] = {}
        best_position: dict[str, tuple[int, int, int]] = {}
        errors, notes = 0, []
        sources = list(self.config.site.literature_sources)
        if semantic and self.config.site.semantic_search and "openalex" in sources:
            sources.insert(sources.index("openalex") + 1, SEMANTIC)
        for number, q in enumerate(queries):
            failed = []
            for rank_of_source, name in enumerate(sources):
                try:
                    for position, p in enumerate(self._source(name, q)):
                        found.setdefault(p.doi, []).append(p)
                        key = (position, number, rank_of_source)
                        best_position[p.doi] = min(best_position.get(p.doi, key), key)
                except (NetworkError, KeyError, ValueError, TypeError) as e:
                    failed.append(name)
                    notes.append(f"source {name} unavailable for one query: {e}")
            if failed and len(failed) == len(sources):
                errors += 1
                notes.append(f"search failed: every source failed for '{q}'")
        papers = sorted((merge(group) for group in found.values()),
                        key=lambda p: best_position[p.doi])
        engine = list(range(len(papers)))
        order = fuse(engine, rank(rank_query, [f"{p.title} {p.abstract}" for p in papers]))
        # The budget buys new papers: one already read in this run does not use a place.
        fresh = [papers[i] for i in order if papers[i].doi not in self.read_dois]
        # Among papers of similar relevance (the top few times the budget), those with an open
        # link on an allowed site come first: abstracts seldom give numbers.
        window = 3 * limit
        top = sorted(fresh[:window], key=lambda p: not self._readable(p))
        return (top + fresh[window:])[:limit], errors, notes

    def _readable(self, paper: Paper) -> bool:
        allowed = self.config.site.allowed_domains
        hosts = [urlsplit(u).hostname or "" for u in paper.oa_urls]
        return any(h == d or h.endswith("." + d) for h in hosts for d in allowed)

    def seed(self, admit: Admit) -> tuple[int, list[str]]:
        """Find candidates in papers about the request's context and properties."""
        terms = self._terms()
        queries = [f"{self.context} {t}".strip() for t in terms] or [self.context]
        queries = [q for q in queries if q]
        if self.context:
            queries += self._at_conditions(self.context, list(self.wanted))
        query = f"{self.context} {' '.join(terms)}".strip()
        papers, _, notes = self._search(queries, query, self.config.site.budgets.seed_papers,
                                        semantic=True)
        notes += self._read_many("(seeding)", papers, query, admit)
        return len(papers), notes

    def seed_variants(self, seeds: list[str], admit: Admit) -> tuple[int, list[str]]:
        """Papers on doped, substituted and alloyed versions of the seed materials, read for the
        requested properties; a variant with a verified value may join, kept separate from its
        host (design note §3, seed anchor)."""
        terms = self._terms()
        queries = [f"{s} {kind} {t}".strip() for s in seeds[:2] for kind in ("doped", "substituted")
                   for t in terms[:2]]
        if not queries:
            return 0, []
        papers, _, notes = self._search(queries, " ".join([*seeds[:2], "doped substituted", *terms]),
                                        self.config.site.budgets.seed_papers)
        notes += self._read_many("(seed variants)", papers, queries[0], admit)
        return len(papers), notes

    @staticmethod
    def label(candidate: Candidate) -> str:
        if candidate.formula is None:
            return candidate.name.lower()
        formula = search_formula(candidate.formula, candidate.name)
        return f"{candidate.given_phase} {formula}" if candidate.given_phase else formula

    def run(self, candidate: Candidate, skip: dict[str, str] | None = None) -> dict:
        """Search and read papers for the candidate's properties, except those in `skip`
        (property -> why it needs no paper search)."""
        skip = skip or {}
        label = self.label(candidate)
        terms = property_terms([p for p in self.wanted.values() if p.name not in skip])
        if not terms:
            return {"queries": 0, "search_errors": 0, "papers": 0, "notes": [], "skipped": skip}
        queries = [f"{label} {t} {self.context}".strip() for t in terms]
        queries += self._at_conditions(label, [n for n in self.wanted if n not in skip])
        query = f"{label} {' '.join(terms)} {self.context}".strip()
        papers, errors, notes = self._search(
            queries, query, self.config.site.budgets.max_papers_per_candidate)
        notes += self._read_many(candidate.id, papers, query, self.admit_found)
        return {"queries": len(queries), "search_errors": errors, "papers": len(papers),
                "notes": notes, "skipped": skip}

    def search_more(self, candidate: Candidate, prop: str, words: list[str], limit: int) -> dict:
        """The gap check's extra search: the property's catalog term plus the suggested words."""
        term = property_terms([self.wanted[prop]])[0]
        query = " ".join([self.label(candidate), term, *words]).strip()
        papers, errors, notes = self._search([query], query, limit)
        notes += self._read_many(candidate.id, papers, query, self.admit_found)
        return {"query": query, "search_errors": errors, "papers": len(papers), "notes": notes}

    def read_reviews(self, reviews: list[dict], admit: Admit | None) -> tuple[int, list[str]]:
        """Property values in the reviews the landscape step already downloaded, where their text
        can be read (reviews collect values in tables). The values are second-hand."""
        papers, fetched = [], []
        for r in reviews:
            if r.get("kind") != "review" or r.get("coverage") == "abstract_only" \
                    or not r.get("text_path") or r["doi"] in self.read_dois \
                    or r["doi"] in {p.doi for p in papers}:
                continue
            papers.append(Paper(doi=r["doi"], title=r.get("title", ""), year=r.get("year")))
            fetched.append((self.ws.path(r["text_path"]).read_text(), r["coverage"],
                            r["text_path"]))
        notes = self._read_many("(review)", papers, "", admit, "review", fetched)
        return len(papers), notes

    def _shown(self, text: str, coverage: str) -> tuple[str, str]:
        """What the reader is shown of a paper, and the coverage that implies."""
        budget = self.config.site.budgets
        if len(text) <= budget.max_chars_per_paper:
            return text, coverage
        # Chosen by the properties alone, so the same paper shows the same excerpt in any run
        # and its reading can be reused.
        focus = " ".join(sorted(p.name.replace("_", " ") for p in self.wanted.values()))
        return passages(text, focus, budget.max_chars_per_paper), "passages"

    def recheck_cached(self, rows: list[dict], texts) -> list[str]:
        """Papers whose values an earlier run stored, checked again from their cached reading
        with today's verifier. A verifier fix (a page number splitting a quote) then reaches
        papers read before it, with no model call. A paper whose reading is not cached for
        every wanted property is left to the imported values. A rechecked paper counts as read
        by this run, so its earlier values are not imported on top."""
        if not self.cache:
            return []
        papers, fetched = [], []
        for row in rows:
            src = row["source"]
            doi, path = src.get("doi"), src.get("text_path")
            if (src.get("kind") != "paper" or not doi or not path or doi in self.read_dois
                    or doi in {p.doi for p in papers}):
                continue
            local, original = self.ws.path(path), (texts / Path(path).name) if texts else None
            if not local.exists():
                if not (original and original.exists()):
                    continue
                local.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(original, local)
            text = local.read_text()
            shown, _ = self._shown(text, src.get("coverage", ""))
            if not self.cache.covers(doi, shown, list(self.wanted.values())):
                continue
            self.store.add_source(Source(**src))       # keeps where its text came from
            papers.append(Paper(doi=doi, title=src.get("title", ""),
                                sources=src.get("found_by") or []))
            fetched.append((text, src.get("coverage", ""), path))
        if not papers:
            return []
        notes = self._read_many("(earlier reading)", papers, "", None, "", fetched)
        return notes + [f"{len(papers)} papers read by earlier runs were checked again from "
                        "their cached readings with the current verifier."]

    def _fetch_and_read(self, paper: Paper, fetched: tuple[str, str, str] | None = None) -> dict:
        """The slow, independent part of reading one paper: download, then the reader call.
        Safe to run in parallel: it touches no shared state except caches keyed by paper."""
        budget = self.config.site.budgets
        if fetched:                       # text already downloaded and saved (path given)
            text, coverage, name = fetched
            notes, text_url = [], ""
        else:
            text, coverage, notes, text_url = fetch_text(self.net, paper,
                                                         self.config.site.contact_email)
            name = f"texts/{hashlib.sha256(paper.doi.encode()).hexdigest()[:20]}.txt"
            self.ws.write(name, text)
        shown, coverage = self._shown(text, coverage)
        out = dict(text=text, shown=shown, coverage=coverage, name=name, notes=notes,
                   text_url=text_url, extracted=[], error=None)
        wanted = list(self.wanted.values())
        extracted, to_read = (self.cache.lookup(paper.doi, shown, wanted) if self.cache
                              else ([], wanted))
        if to_read:
            try:
                fresh = read_paper(self.llm, shown, to_read)
            except LLMTimeout as e:
                out["error"] = f"paper skipped: every reader model timed out on {paper.doi} ({e})"
                return out
            except LLMRefusal as e:
                out["error"] = f"paper skipped: the reader model declined {paper.doi} ({e})"
                return out
            except LLMError as e:
                out["error"] = f"reader failed on {paper.doi}: {e}"
                return out
            # A reading made by a fallback model is not stored for later runs, which would
            # take it for the configured reader's.
            if self.cache and not getattr(self.llm, "last_fallback", False):
                self.cache.store(paper.doi, shown, to_read, fresh)
            extracted += fresh
        out["extracted"] = extracted
        return out

    def _read_many(self, searching_for: str, papers: list[Paper], query: str,
                   admit: Admit | None, secondary: str = "",
                   fetched: list | None = None) -> list[str]:
        """Read papers in parallel (budgets.parallel_reads), then verify and store their claims
        one paper at a time in the order given, so the store's order never depends on timing."""
        for p in papers:
            self.read_dois.add(p.doi)
        fetched = fetched or [None] * len(papers)
        workers = max(1, self.config.site.budgets.parallel_reads)
        if workers == 1 or len(papers) < 2:
            reads = [self._fetch_and_read(p, f) for p, f in zip(papers, fetched)]
        else:
            with ThreadPoolExecutor(max_workers=min(workers, len(papers))) as pool:
                reads = list(pool.map(self._fetch_and_read, papers, fetched))
        notes = []
        for paper, r in zip(papers, reads):
            notes += self._apply(searching_for, paper, r, admit, secondary)
        return notes

    def _read(self, searching_for: str, paper: Paper, query: str, admit: Admit | None,
              fetched: tuple[str, str, str] | None = None, secondary: str = "") -> list[str]:
        return self._read_many(searching_for, [paper], query, admit, secondary,
                               [fetched] if fetched else None)

    def _apply(self, searching_for: str, paper: Paper, r: dict, admit: Admit | None,
               secondary: str = "") -> list[str]:
        text, notes = r["text"], list(r["notes"])
        source_id = f"doi:{paper.doi}"
        self.store.add_source(Source(id=source_id, kind="paper", title=paper.title,
                                     doi=paper.doi, url=f"https://doi.org/{paper.doi}",
                                     text_path=r["name"], coverage=r["coverage"],
                                     text_url=r["text_url"], found_by=paper.sources))
        self.texts[source_id] = (r["shown"], r["name"])
        if r["error"]:
            return notes + [r["error"]]
        extracted = r["extracted"]
        resolves = None
        for x in extracted:
            verified, reason = check(x, text, self.wanted, self.resolver, self.units)
            if verified and resolves is None:
                resolves = doi_resolves(self.net, paper.doi)
            if verified and not resolves:
                verified, reason = None, "DOI does not resolve"
            subject, bucket, doubt = None, None, ""
            if verified:
                entity, doubt = self._ratio(verified.entity, x, text)
                verified = verified.model_copy(update={"entity": entity})
                subject, bucket, form = self._match(entity, x)
                if subject is None and bucket is None and admit:
                    subject, reason = admit(entity, x.material_name)
                    if subject:
                        self.register([subject])
                        subject, bucket, form = self._match(entity, x)
                elif subject is None and bucket is None:
                    reason = f"'{x.material_name}' is not in the candidate pool"
                    if doubt:
                        reason += f" ({doubt})"
            if subject is None and bucket is None:
                if verified and verified.entity.kind != "formula" and self.resolve_names:
                    # Layer 1 found no match; layers 2-3 may (resolve_deferred).
                    self.unresolved.append((searching_for, source_id, x, verified, secondary,
                                            paper.doi, reason))
                else:
                    self.store.drop(searching_for, source_id, reason, x.model_dump())
                continue
            self._attach(subject, bucket, entity, x, verified, source_id, secondary, paper.doi)
        return notes

    def _attach(self, subject, bucket, entity, x, verified, source_id, secondary, doi,
                extra: dict | None = None) -> None:
        target = subject.id if subject else bucket
        if bucket:
            self.store.add_entity(bucket, "related_form", bucket)
            self.store.link(bucket, "part_of", entity.key)
        claim = _to_claim(x, verified, target, self.wanted[x.property], source_id)
        if secondary:
            claim.conditions["secondary_source"] = secondary
        claim.conditions.update(extra or {})
        self.store.add_claim(claim)
        self.supporting.setdefault(target, set()).add(doi)

    def resolve_deferred(self, role: str, limit: int, aliases, run_id: str) -> list[str]:
        """Entity resolution layers 2-3 for names layer 1 could not match (graph/resolution)."""
        from ..graph import resolution
        pending, self.unresolved = self.unresolved, []
        if not pending:
            return []
        pool = list(self.candidates.values())
        names = list(dict.fromkeys(" ".join(p[2].material_name.split()) for p in pending))
        pairs = [(n, c) for n in names for c in resolution.shortlist(n, pool)][:limit]
        notes, verdicts = [], {}
        if pairs:
            try:
                verdicts = resolution.classify(self.llm, role, pairs)
            except LLMError as e:
                notes.append(f"name matching failed: {e}")
        best: dict[str, tuple] = {}
        for i, (name, cand) in enumerate(pairs):
            v = verdicts.get(i)
            if v is None or v.verdict in ("related", "different"):
                continue
            why = resolution.conflict(self.resolver, name, cand)
            aliases.propose(name, cand.key, v.verdict, v.reason + (f"; code: {why}" if why else ""),
                            run_id)
            if v.verdict == "same" and not why and name not in best:
                best[name] = ("same", cand, v.reason)
            elif v.verdict == "narrower" and name not in best:
                best[name] = ("narrower", cand, v.reason)
        merged = 0
        for searching_for, source_id, x, verified, secondary, doi, reason in pending:
            name = " ".join(x.material_name.split())
            kind, cand, why = best.get(name, (None, None, ""))
            if kind == "same":
                entity = self.resolver.resolve(cand.formula or cand.name)
                subject, bucket, _ = self._match(entity, x)
                if subject or bucket:
                    self._attach(subject, bucket, entity, x, verified, source_id, secondary, doi,
                                 {"matched_by_model": f"same as {cand.name} ({why})"})
                    merged += 1
                    continue
            if kind == "narrower":
                self.store.add_entity(verified.entity.key, "material", name)
                self.store.link(verified.entity.key, "part_of", cand.key)
                reason = f"{reason}; a narrower kind of {cand.name}, kept apart (part_of)"
            self.store.drop(searching_for, source_id, reason, x.model_dump())
        if merged:
            notes.append(f"{merged} paper values were matched to candidates by name matching "
                         "(model verdict 'same', no conflict code could see); the aliases await "
                         "review.")
        return notes

    def support(self, candidate_id: str) -> int:
        return len(self.supporting.get(candidate_id, ()))

    def finish(self, results: dict[str, dict], record_support: bool) -> None:
        """Run after every candidate: papers read for one can support another."""
        self.store.add_source(Source(id="derived:literature_support", kind="derived",
                                     title="Count of open-access papers with a verified claim"))
        for cid, r in results.items():
            failed = bool(r["queries"]) and r["search_errors"] == r["queries"]
            if record_support and not failed:
                self.store.add_claim(Claim(
                    subject=cid, property="literature_support", value=self.support(cid),
                    unit="papers", tier="computed", method="verified source count",
                    source_id="derived:literature_support", verified=True))
            for prop in self.wanted:
                if not any(c.agent == "reader" for c in self.store.claims(cid, prop)):
                    gap = r.get("gap", {}).get(prop)
                    note = ("search failed; not searched" if failed else
                            "not searched for itself: found with a value while reading papers "
                            "for other candidates" if r.get("found") else
                            f"not searched in papers: {r['skipped'][prop]}"
                            if prop in r.get("skipped", {}) else
                            f"{r['queries']} queries, {r['papers']} papers screened, "
                            "no verified literature value")
                    if gap:
                        note += f"; gap check: {gap}"
                    self.store.add_attempt(cid, prop, r["queries"], r["papers"], note)
            self.ws.write(f"candidates/{safe_name(cid)}/notes.md",
                          "\n".join(f"- {n}" for n in r["notes"]) or "No problems.")
