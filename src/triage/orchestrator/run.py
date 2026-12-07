"""Run lifecycle: screen -> plan -> (scientist review) -> screen DB -> literature -> score -> report."""
import json
import os
import re
import shutil
import time
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

import yaml

from .. import collections as collections_mod
from .. import config as config_mod
from ..config import Config
from ..graph.entities import Resolver
from ..graph import resolution
from ..analysis import sandbox, structures, tools
from ..graph.matrix import build_matrix, same_condition
from ..graph import paths as paths_mod
from ..literature import citations as citations_mod
from ..graph.store import Claim, EvidenceStore, Source
from ..graph.site_graph import SiteGraph, import_claims
from ..literature import gaps
from ..literature.landscape import Landscape, brief, mention_count
from ..literature import multihop
from ..literature import trace as trace_mod
from ..literature.pipeline import LiteratureStep
from ..literature.reader_cache import ReaderCache, site_dir
from ..llm.adapters import providers_for
from ..llm.base import LLM, LLMError, RunStopped
from ..literature.queries import abbreviations
from ..net.client import NetClient
from ..planner.plan import Criterion, ScreeningPlan
from ..planner.planner import make_plan, sort_criteria, unseen_by_screen
from ..planner.screening import Screening, screen_request
from ..registry import Registry
from ..reports.narrative import write_rationales
from ..reports.render import environment, fmt, mixed_method_caveats
from ..scoring import limits
from ..scoring import pareto as pareto_mod
from ..scoring.score import SECONDARY, score
from ..screen import db_screen
from ..screen import snapshots as snapshots_mod
from ..units import Units
from .pool import PATH, SEED_REF, SEED_VARIANT, PoolBuilder
from .workspace import Workspace

TEMPLATES = Path(__file__).parent.parent / "reports" / "templates"


class Run:
    def __init__(self, config: Config, runs_dir: Path | str, run_id: str | None = None,
                 replay: bool = False, providers=None, transport=None, env=None, sleep=None,
                 shared_llm_cache: Path | str | None = None):
        self.config, self.ws, self.replay = config, Workspace(runs_dir, run_id), replay
        self.env = os.environ if env is None else env
        self.registry = Registry.load(config.config_dir, config.deployment.registry_files)
        self.llm = LLM(providers if providers is not None else providers_for(config.site),
                       {r: f"{s.provider}/{s.model}" for r, s in config.site.llm.items()},
                       self.ws.path("llm_cache"), self.ws.path("llm.jsonl"), replay,
                       shared_llm_cache)
        self.net = NetClient(config.site.allowed_domains, self.ws.path("raw"),
                             self.ws.path("network.jsonl"), replay, transport,
                             delays=config.site.request_delays,
                             **({"sleep": sleep} if sleep else {}))
        self.net.abbreviations = abbreviations(config.config_dir)

    # ---- status -------------------------------------------------------------
    # ---- stopping -------------------------------------------------------------
    STOP_FILE = "stop_requested"

    def request_stop(self) -> None:
        """Ask a running run to stop; it does at its next model call, request or step."""
        self.ws.write(self.STOP_FILE, "")

    def stop_requested(self) -> bool:
        return self.ws.path(self.STOP_FILE).exists()

    def status(self, state: str, message: str = "") -> None:
        if state not in ("stopped", "failed", "done") and self.stop_requested():
            raise RunStopped()
        with self.ws.path("events.jsonl").open("a") as f:
            f.write(json.dumps({"state": state, "message": message}) + "\n")
        self.ws.write_json("status.json", {"state": state, "message": message})

    # ---- stage 1: screening and planning -----------------------------------
    def prepare(self, request: str) -> ScreeningPlan | None:
        self.ws.write_json("request.json", {"request": request})
        # "Recent" is judged from the year the run started, which a replay reuses.
        self.ws.write_json("started.json", {"year": time.localtime().tm_year})
        self.ws.write_json("config.json", self.config.model_dump(mode="json"))
        self.status("screening")
        screening = screen_request(request, self.llm)
        self.ws.write_json("screening.json", screening.model_dump())
        if screening.decision == "decline":
            report = environment([TEMPLATES], {}).from_string(
                "# Request declined\n\n**Request:** {{ request | md }}\n\n{{ s.reason | md }}\n\n"
                "**What this tool can do instead:** {{ s.alternative | md }}\n"
            ).render(request=request, s=screening)
            self.ws.write("report_pi.md", report)
            self.ws.write("report_audit.md", report + "\nRefusal logged. No research tool was called.\n")
            self.status("declined", screening.reason)
            return None
        self.status("planning")
        plan = make_plan(request, self.llm, self.registry, self.config)
        self.save_plan(plan)
        self.status("awaiting_review")
        return plan

    def save_plan(self, plan: ScreeningPlan) -> None:
        self.ws.write("plan.yaml", yaml.safe_dump(plan.model_dump(), sort_keys=False))

    def load_plan(self) -> ScreeningPlan:
        return ScreeningPlan(**yaml.safe_load(self.ws.path("plan.yaml").read_text()))

    # ---- stage 2: evidence, scoring, reports --------------------------------
    def execute(self) -> list:
        self.llm.should_stop = self.net.should_stop = self.stop_requested
        try:
            return self._execute()
        except RunStopped:
            self.write_stopped_summary()
            self.status("stopped", "stopped by the user")
            return []
        except Exception as e:
            self.status("failed", f"{type(e).__name__}: {e}")
            raise

    def write_stopped_summary(self, why: str = "You stopped this run before it finished.") -> None:
        """A short report of what was gathered before the stop: nothing is scored or ranked."""
        lines = ["# Stopped", "", f"**Request:** {json.loads(self.ws.path('request.json').read_text())['request']}",
                 "", f"{why} Nothing was scored or ranked, so these values are not a result.", ""]
        db = self.ws.path("evidence.sqlite")
        if db.exists():
            store = EvidenceStore(db)
            try:
                claims = [c for c in store.claims() if c.verified]
                papers = [s for s in store.sources() if s.kind == "paper"]
                lines += [f"Gathered so far: {len(papers)} papers, {len(claims)} verified values.", ""]
                if claims:
                    lines += ["| Material | Property | Value | Source |", "|---|---|---|---|"]
                    for c in claims[:200]:
                        value = f"{c.value} {c.unit or ''}".strip().replace("|", "/")
                        lines.append(f"| {c.subject.replace('|', '/')} | {c.property} | {value} | {c.source_id} |")
                    if len(claims) > 200:
                        lines.append(f"\n{len(claims) - 200} more values are in evidence.sqlite.")
            finally:
                store.close()
        else:
            lines.append("Nothing had been gathered yet.")
        text = "\n".join(lines) + "\n"
        self.ws.write("report_pi.md", text)
        self.ws.write("report_audit.md", text)

    def literature_step(self, plan, store, resolver, wanted) -> LiteratureStep:
        """The paper search and reading step for this run's plan (also used by the chat
        assistant's follow-up searches on a finished run)."""
        cfg = self.config
        step = LiteratureStep(self.ws, store, self.net, self.llm, cfg, wanted, resolver,
                              Units.load(cfg.config_dir),
                              # A named material needs no context, and leaving it out keeps
                              # lookups searching the same way.
                              "" if plan.candidate_mode == "given" else plan.search_context,
                              self.env.get("OPENALEX_API_KEY"),
                              ReaderCache(self.ws.dir, f"{cfg.site.llm['reader'].provider}/"
                                                       f"{cfg.site.llm['reader'].model}",
                                          None if self.replay else site_dir(cfg.site.cache_dir)))
        step.stated = plan.stated_conditions()
        return step

    def _execute(self) -> list:
        screening = Screening(**self.ws.read_json("screening.json"))
        if screening.decision != "allow":
            raise RuntimeError("a declined request cannot be executed")
        plan = self.load_plan()
        registry = self.registry.with_adhoc(plan.adhoc_properties).with_conditions(
            {p: list(at) for p, at in plan.stated_conditions().items()})
        # Re-apply the sorting rules: plan.yaml may have been edited after planning.
        criteria, notes = sort_criteria(plan.criteria, registry)
        # A hand-edited plan.yaml is the scientist's choice: say what the screen will miss,
        # but keep the mode they set.
        if plan.candidate_mode == "db_seeded" and plan.search_context and (
                why := unseen_by_screen(criteria, registry, plan.scope.working_ion,
                                        snapshots_mod.installed(self.config))):
            notes.append(f"Kept database-led as the plan states, although {'; '.join(why)}. "
                         "A hybrid plan would let papers propose candidates.")
        plan = plan.model_copy(update={"criteria": criteria,
                                       "sorting_notes": plan.sorting_notes + notes})
        cfg = self.config
        db_path = self.ws.path("evidence.sqlite")
        if db_path.exists():
            raise RuntimeError("this run already has evidence; start a new run or use replay")
        store = EvidenceStore(db_path)
        resolver = Resolver.load(cfg.config_dir)
        aliases = resolution.AliasTable(None if self.replay else site_dir(cfg.site.cache_dir) / "aliases.json")
        if self.replay and self.ws.path("aliases_used.json").exists():
            aliases.rows = self.ws.read_json("aliases_used.json")
        if n := resolution.apply_approved(resolver, aliases):
            self.ws.write_json("aliases_used.json", aliases.approved())
        mode = plan.candidate_mode
        builder = PoolBuilder(plan, registry, resolver, cfg, store, self.net, self.llm,
                              self.env.get("MP_API_KEY", ""), self.replay, self.status,
                              snapshots_mod.load_all(cfg, registry))

        props = plan.properties()
        wanted = [registry.get(p) for p in props if registry.get(p).literature]
        units = Units.load(cfg.config_dir)
        collections = collections_mod.load_collections(cfg.config_dir, site_dir(cfg.site.cache_dir))
        lit = self.literature_step(plan, store, resolver, wanted)
        lit.resolve_names = cfg.site.budgets.resolve_pairs > 0
        graph = (SiteGraph(site_dir(cfg.site.cache_dir) / "graph.sqlite")
                 if cfg.site.site_graph and not self.replay else None)
        saved_imports = (self.ws.read_json("site_imported.json")
                         if self.replay and self.ws.path("site_imported.json").exists() else [])
        imported: list[dict] = []

        def import_earlier(cands: list) -> None:
            """Evidence earlier runs found about these candidates (site graph, §5), from papers
            this run did not read itself."""
            ids, keys = {c.id for c in cands}, sorted({c.key for c in cands})
            if self.replay:
                rows = [r for r in saved_imports if r["claim"]["subject"] in ids or any(
                    r["claim"]["subject"].startswith(f"{k} [") for k in keys)]
            else:
                rows = graph.claims_for(sorted(ids), props, self.ws.id, keys) if graph else []
            if not rows:
                return
            # Saved for replay whenever used, rechecked or imported.
            rechecked = lit.recheck_cached(rows, graph.texts if graph else None)
            builder.notes += rechecked
            n = import_claims(store, rows, lit.read_dois, self.ws.dir,
                              graph.texts if graph else None)
            if n:
                builder.notes.append(f"{n} verified values from earlier runs were reused from "
                                     "the site's evidence graph.")
            if n or rechecked:
                imported.extend(rows)

        landscape = None
        if mode == "given":
            selected = builder.given()
        else:
            if mode in ("db_seeded", "hybrid"):
                builder.screen()
            builder.recall()
            builder.seed_references(plan.anchors.seed_materials)
            found_curated, notes = collections_mod.screen(plan, registry, collections, resolver)
            builder.notes += [n for n in notes if n]
            builder.curated(found_curated, 2 * plan.top_n)
            # Database-seeded plans run it too: quoted materials are a cited check on what the
            # screen returned and on model recall, and they make "unexplored" labels possible.
            if plan.search_context:
                self.status("landscape", f"reviews and recent papers on '{plan.search_context}'")
                landscape = Landscape(
                    self.ws, store, self.net, self.llm, cfg, resolver, plan.search_context,
                    self.ws.read_json("started.json")["year"], self.env.get("OPENALEX_API_KEY"),
                    lit.cache, question=self.ws.read_json("request.json")["request"])
                landscape.run()
                for name in self._figures_to_plan(plan, registry, landscape, lit, resolver):
                    props.append(name)
                    wanted.append(registry.get(name))
                    plan = plan.model_copy(update={"criteria": [
                        *plan.criteria, Criterion(property=name, kind="soft")]})
                builder.notes += landscape.notes
                if cfg.site.landscape_use_labels:
                    builder.landscape(landscape.roles())
                elif cfg.site.landscape_mentions_join:
                    builder.mentions(landscape.mentioned(), cfg.site.budgets.landscape_mentions_db
                                     if mode == "db_seeded" else None)
            else:
                builder.notes.append(
                    "No literature landscape: the request states no context (family, function, "
                    "form, application or process)."
                    + (" Database picks are prioritised by model recall alone."
                       if mode == "db_seeded" else ""))
            if plan.anchors.seed_materials and wanted:
                self.status("literature", "variants of the seed materials")
                lit.register([*builder.db_pool.values(), *builder.suggested, *builder.literature])
                n, notes = lit.seed_variants(
                    plan.anchors.seed_materials,
                    lambda entity, name: builder.admit(entity, name, origin=SEED_VARIANT))
                builder.notes += notes + [f"{n} papers on variants of the seed materials were read."]
            if mode in ("literature_seeded", "hybrid"):
                if wanted:
                    self.status("literature", "searching for candidates")
                    lit.register([*builder.db_pool.values(), *builder.suggested])
                    _, notes = lit.seed(builder.admit)
                    builder.notes += notes
                    if landscape:
                        n, notes = lit.read_reviews(landscape.read, builder.admit)
                        builder.notes += notes
                        if n:
                            builder.notes.append(f"{n} readable reviews from the landscape step "
                                                 "were also read for property values "
                                                 "(second-hand).")
                else:
                    builder.notes.append("Literature seeding was skipped: the plan has no "
                                         "property that can be extracted from papers.")
            selected = builder.select(plan.top_n, lit.support)

        if mode != "given" and wanted:
            # Values papers give for screened materials outside the shortlist are kept; in
            # literature-led plans, other materials with a verified value may join (section 4).
            lit.register([*builder.db_pool.values(), *builder.suggested, *builder.literature])
            if mode in ("literature_seeded", "hybrid"):
                lit.admit_found = builder.admit

        # Gather evidence, then replace candidates the evidence removes. At most twice the
        # shortlist is ever evaluated.
        results: dict[str, dict] = {}
        evaluated: list = []
        removed_total = 0
        batch = selected
        while batch:
            for c in batch:
                builder.record(c)
                # The local snapshot's values were attached when the candidate was recorded.
                note = None if builder.jarvis else db_screen.add_jarvis(
                    store, self.net, c, props, registry)
                if note:
                    builder.notes.append(f"{c.id}: {note}")
                builder.notes += collections_mod.add_collection_claims(
                    store, c, props, registry, collections, units)
            if wanted:
                lit.register(batch)
                for i, c in enumerate(batch, 1):
                    self.status("literature", f"{c.name} ({i}/{len(batch)})")
                    results[c.id] = lit.run(c, self._no_paper_search(c, wanted, store))
                    builder.notes += [f"{c.id}: {n}" for n in results[c.id]["notes"]]
                # After this run's own reading, so a paper it read again counts once.
                import_earlier(batch)
            evaluated += batch
            if mode == "given":
                break
            partial = build_matrix(store, batch, props, registry, cfg.score_tiers, plan.stated_conditions())
            removed = sum(self._removal(plan, registry, store, c, partial[c.id])[0] is not None
                          for c in batch)
            removed_total += removed
            room = 2 * plan.top_n - len(evaluated)
            batch = builder.replacements(min(removed, room)) if removed and room > 0 else []
        if wanted:
            self._gap_check(lit, store, wanted, evaluated, results, builder)
            builder.notes += trace_mod.trace(lit, cfg.site.budgets.trace_papers)
            role = "resolver" if "resolver" in self.llm.models else "scope_checker"
            builder.notes += lit.resolve_deferred(role, cfg.site.budgets.resolve_pairs, aliases,
                                                  self.ws.id)
        if mode != "given" and wanted:
            found = builder.found({c.id for c in evaluated}, lit.support,
                                  cfg.site.budgets.max_found_candidates)
            for c in found:
                builder.record(c)
                # The local snapshot's values were attached when the candidate was recorded.
                note = None if builder.jarvis else db_screen.add_jarvis(
                    store, self.net, c, props, registry)
                if note:
                    builder.notes.append(f"{c.id}: {note}")
                builder.notes += collections_mod.add_collection_claims(
                    store, c, props, registry, collections, units)
                results[c.id] = {"queries": 0, "search_errors": 0, "papers": 0, "notes": [],
                                 "found": True}
            evaluated += found
            if found:
                builder.notes.append(
                    f"{len(found)} materials outside the shortlist were added because papers "
                    f"read for it gave them a verified value (at most "
                    f"{cfg.site.budgets.max_found_candidates}); they were not searched for "
                    "separately.")
        # After found candidates join, so a chain can start from any evaluated material.
        chains = []
        if plan.path_queries:
            chains = self._multihop(plan, lit, store, graph, saved_imports, imported, resolver,
                                    builder, evaluated, results, wanted, props, registry,
                                    collections, units)
        selected = evaluated
        if landscape:
            self._label_unexplored(plan, selected, landscape, builder)
        if mode != "given":
            builder.finish_cuts()
        if removed_total:
            builder.notes.append(
                f"{len(evaluated)} candidates were evaluated and {removed_total} removed or found "
                "unsupported. Replacements stop at twice the shortlist size, so other screened "
                "materials may not have been evaluated.")
        if wanted:
            lit.finish(results, "literature_support" in props)
            if lit.cache and lit.cache.reused:
                builder.notes.append(f"{lit.cache.reused} readings were reused from earlier "
                                     "reads of the same paper text.")
        elif "literature_support" in props:
            builder.notes.append("literature_support is missing for every candidate: the plan has "
                                 "no property to extract from papers, so none were searched.")

        self.status("analysis")
        builder.notes += self._analysis(plan, store, selected, props, registry)
        self.status("scoring")
        matrix = build_matrix(store, selected, props, registry, cfg.score_tiers, plan.stated_conditions())
        matrix, unsupported, failed = self._apply_evidence_rules(
            plan, registry, store, builder, selected, matrix, mode)
        ranking = score(matrix, plan, cfg.score_tiers, cfg.missing_policy)
        output = pareto_mod.choose_output(cfg.output, ranking, cfg.pareto_spread)
        front = pareto_mod.pareto_set(matrix, ranking, plan, cfg.score_tiers)
        self.ws.write_json("pareto.json", {"output": output, "set": front})
        by_id = {c.id: c for c in selected}
        checks = limits.table(matrix, plan, cfg.score_tiers, registry)
        self.ws.write_json("ranking.json", [s.model_dump() for s in ranking])
        self.ws.write_json("matrix.json", {k: {p: c.model_dump() for p, c in row.items()}
                                           for k, row in matrix.items()})
        self.ws.write_json("candidates.json", {
            c.id: {"name": c.name, "formula": c.formula, "elements": c.elements,
                   "origins": c.origins, "mp_id": c.mp_id, "jarvis_id": c.jarvis_id,
                   "label": c.label,
                   "database_form": c.is_database_form, "spacegroup": c.spacegroup_number or None,
                   "unspecified_form": c.unspecified_form, "roles": c.roles,
                   "exploration": c.exploration}
            for c in selected if c.id in matrix})
        self.ws.write_json("limits.json", checks)

        map_brief = None
        if landscape:
            map_brief = brief(plan.search_context, landscape.entries, landscape.read,
                              landscape.not_read_in_full, cfg.site.landscape_use_labels)
            self.ws.write_json("landscape.json", map_brief)
        self.status("report")
        soft = [c.property for c in plan.soft()]
        # Main criteria the ranking could not fully use.
        weighted = [c.property for c in plan.soft() if c.weight]
        main = [p for p in weighted if p not in SECONDARY] or weighted
        in_rank = [s for s in ranking if s.rank]
        apart = [p for p in weighted if any(p in s.not_comparable for s in ranking)]
        gaps = [(p, sum(p in s.parts for s in in_rank), len(in_rank)) for p in main
                if in_rank and p not in apart and any(p not in s.parts for s in in_rank)]
        claims = [c for cid in [s.id for s in ranking] + unsupported for c in store.claims(cid)]
        cited = {s.id: [c for c in claims if c.subject == s.id and any(
            c.id in cell.claim_ids for p, cell in matrix[s.id].items()
            if p in soft and cell.status == "ok")]
            for s in ranking}
        shown_cuts, cut_counts = self._cut_summary(builder.cuts)
        self.ws.write_json("failed_limits.json", failed)
        rationales, problems = {}, []
        if any(cited.values()):
            rationales, problems = write_rationales(self.llm, cited)
        builder.notes += problems
        # Steps that did not happen. A report built without them says so, and cannot pass a check.
        failures = {
            "paper reads": sum("reader failed on " in n for n in builder.notes),
            "scope checks": sum("Scope was NOT checked" in n for n in builder.notes),
            "report sentences": sum("narrator unavailable" in n for n in builder.notes),
            "searches": sum("search failed" in n for n in builder.notes),
            "role checks": sum("role check failed" in n for n in builder.notes),
            "gap checks": sum("gap check failed" in n for n in builder.notes),
            "name matching": sum("name matching failed" in n for n in builder.notes)}
        failures = {k: v for k, v in failures.items() if v}
        self.ws.write_json("incomplete.json", failures)
        # A paper no model answered on in time is left out, and the report says how many.
        skipped_reads = sum(n.startswith("paper skipped: ") for n in builder.notes)
        self.ws.write_json("skipped.json", {"paper reads": skipped_reads})
        for s in ranking:
            if s.id not in rationales:      # deterministic fallback, built only from cells
                rationales[s.id] = "; ".join(
                    f"{p} {fmt(matrix[s.id][p].value)} [#{matrix[s.id][p].claim_ids[0]}]"
                    for p in s.parts) or "no counted evidence"

        used = [p for p in props if any(r[p].status != "missing" for r in matrix.values())]
        caveats = list(dict.fromkeys(c for p in used for c in registry.get(p).caveats))
        caveats += mixed_method_caveats(matrix, soft)
        never = [s.id for s in ranking if by_id[s.id].in_icsd is False]
        if never:
            caveats.append(f"No ICSD match, so these may never have been synthesized: {', '.join(never)}.")
        filled = sorted({p for s in ranking for p in s.neutral})
        if filled:
            caveats.append("For ranking only, a missing value of a sparsely known property "
                           f"({', '.join(filled)}) earns middle credit, so unknown candidates are "
                           "neither rewarded nor buried. No value is shown or assumed for them.")
        if mode != "given":
            caveats.append("Whether each material is in scope was partly judged by a model, which "
                           "can be wrong in both directions. Its cuts are in the audit view.")
        fallback = Counter(f"{x['role']} by {x['model']}" for x in self._jsonl("llm.jsonl")
                           if x.get("fallback"))
        if fallback:
            caveats.append("Some model calls were answered by a fallback model because the "
                           "configured one was out of quota or unavailable: "
                           + ", ".join(f"{n} {k}" for k, n in sorted(fallback.items()))
                           + ". Results may differ from runs that used the configured model.")
        if builder.scope_unchecked:
            caveats.append(f"Scope was not checked for {builder.scope_unchecked} candidates.")
        caveats += [n for n in builder.notes if n.startswith("No database property in this plan")]
        # Evidence about the same composition that applies to no shown candidate's form.
        keys = {by_id[s.id].key for s in ranking} | {by_id[i].key for i in unsupported}
        related: dict[str, list] = {}
        for x in store.claims():
            if x.agent == "reader" and x.subject not in by_id and any(
                    x.subject.startswith(f"{k} [") for k in keys):
                related.setdefault(x.subject, []).append(x)
        stated = [limits.label(c) for c in limits.targets(plan)]
        met_all = [s.id for s in ranking if checks[s.id] and set(checks[s.id].values()) == {"meets"}]
        key = next((c.property for c in sorted(plan.soft(), key=lambda c: -(c.weight or 0))
                    if c.property not in ("literature_support", "n_elements")), None)
        reported = [c for c in claims if c.agent == "reader"]

        sources = {c.source_id: store.source(c.source_id)
                   for c in claims + [x for group in related.values() for x in group]}
        env = environment([cfg.config_dir / "templates", TEMPLATES], cfg.deployment.glossary)
        ctx = dict(request=self.ws.read_json("request.json")["request"], screening=screening,
                   plan=plan, ranking=ranking, matrix=matrix, rationales=rationales,
                   candidates=by_id, caveats=caveats, key=key, claims=claims, sources=sources,
                   reported=reported, checks=checks, stated=stated, met_all=met_all,
                   ranked=[s for s in ranking if s.rank], unranked=[s for s in ranking if not s.rank],
                   claim_by_id={c.id: c for c in claims}, gaps=gaps,
                   screen_missed=builder.screen_missed,
                   apart=[(p, [(s.id, matrix[s.id][p]) for s in ranking
                               if p in s.not_comparable],
                           next((s.ranked_within[p] for s in ranking if p in s.ranked_within), ""),
                           sum(p in s.parts for s in ranking)) for p in apart],
                   groups={p: next((s.ranked_within[p] for s in ranking if p in s.ranked_within), "")
                           for p in soft},
                   incomplete=failures, skipped_reads=skipped_reads, related=related, landscape=map_brief, db_failed=len(builder.db_failed),
                   db_failed_examples=[(i, builder.db_failed[i]) for i in builder.db_failed_examples],
                   not_combined=[(s.id, p, cell, [i for i in dict.fromkeys(
                       (cell.claim_ids if cell.status != "ok" else []) + cell.set_aside)])
                       for s in ranking for p, cell in matrix[s.id].items()
                       if cell.status in ("varies", "uncertain") or cell.set_aside],
                   unsupported=unsupported, misses=builder.misses,
                   attempts=store.attempts(), dropped=store.dropped(), cuts=shown_cuts,
                   cut_counts=cut_counts, total_cuts=len(builder.cuts), failed=failed,
                   pool_size=builder.pool_size, screen=builder.screen_info,
                   run_notes=builder.notes, adhoc=[e for e in registry.entries.values() if e.adhoc],
                   score_tiers=cfg.score_tiers, missing_policy=cfg.missing_policy,
                   usage=self._usage(), net_summary=self._net_summary(),
                   output=output, pareto=front, chains=self._chains(store, by_id),
                   unexplored_max=cfg.site.budgets.unexplored_max_mentions,
                   traced=self._traced(store), analyses=self._analyses(store),
                   imported_count=len(imported))
        self.ws.write("report_pi.md", env.get_template("pi.md.j2").render(**ctx))
        self.ws.write("report_audit.md", env.get_template("audit.md.j2").render(**ctx))
        if imported:
            self.ws.write_json("site_imported.json", imported)
        if graph:
            graph.publish(store, self.ws.id, self.ws.dir)
            graph.close()
        store.close()
        self.status("done")
        return ranking

    def _analysis(self, plan, store, selected, props, registry) -> list[str]:
        """Registered tools, then sandboxed analyses (design note §4). Results are claims."""
        cfg, notes = self.config, []
        tools.cross_db_agreement(store, selected, props, registry)
        allowed = [t for t in cfg.score_tiers if t != "inferred"]
        for prop, at in plan.stated_conditions().items():
            for key, target in at.items():
                for c in selected:
                    have = [x for x in store.claims(c.id, prop)
                            if same_condition(target, x.conditions.get(key, ""), key,
                                              registry.conditions)]
                    if not have and tools.trend_fit(store, c.id, prop, key, target, allowed):
                        notes.append(f"{c.id}: {prop} at {target} estimated by a trend fit over "
                                     f"its values at other {key} values (inferred, not scored).")
        if "lattice_mismatch" in props:
            substrate = plan.stated_conditions().get("lattice_mismatch", {}).get("substrate")
            if not substrate:
                notes.append("lattice_mismatch needs a stated substrate; none was given.")
            else:
                key = self.env.get("MP_API_KEY", "")
                sub = structures.structure(self.net, key, formula=substrate)
                if sub is None:
                    notes.append(f"lattice_mismatch: no database structure for {substrate}.")
                for c in selected if sub else []:
                    film = structures.structure(self.net, key, mp_id=c.mp_id,
                                                formula=None if c.mp_id else c.formula)
                    if film and tools.lattice_mismatch(store, c.id, film[0], sub[0], substrate,
                                                       f"{film[1]} on {sub[1]}") is None:
                        notes.append(f"{c.id}: no lattice match found on {substrate}.")
        for i, request in enumerate(plan.analyses, 1):
            if not cfg.site.analysis_sandbox:
                notes.append(f"Analysis not run (sandbox switched off): {request}")
                continue
            self.status("analysis", request[:60])
            _, more = sandbox.analyse(self.llm, store, request, [c.id for c in selected], props,
                                      self.ws.path("analysis"), i)
            notes += more
        return notes

    @staticmethod
    def _chains(store, by_id) -> list[dict]:
        """Path-query conclusions with each hop's claim, for the reports."""
        claims = {c.id: c for c in store.claims()}
        out = []
        for c in claims.values():
            if not c.property.startswith("path:"):
                continue
            ids = [int(x) for x in re.findall(r"#(\d+)", c.conditions.get("path", ""))]
            hops = [claims[i] for i in ids if i in claims]
            mentions = next((m for m in claims.values() if m.property == "indexed_mentions"
                             and m.subject == c.subject), None)
            out.append({"claim": c, "hops": hops, "route": c.conditions.get("route", ""),
                        "mentions": None if mentions is None else int(mentions.value),
                        "sources": {h.source_id: store.source(h.source_id) for h in hops},
                        "evaluated": next((cid for cid, cand in by_id.items()
                                           if c.subject in (cand.name, cand.key)), None)})
        return out

    @staticmethod
    def _traced(store) -> list[tuple]:
        claims = {c.id: c for c in store.claims()}
        return [(claims[int(r["from_entity"].split(":")[1])], claims[r["claim_id"]])
                for r in store.relations("traced_to")
                if int(r["from_entity"].split(":")[1]) in claims and r["claim_id"] in claims]

    @staticmethod
    def _analyses(store) -> list:
        return [c for c in store.claims() if c.method.startswith(("tool:", "sandboxed"))]

    def _multihop(self, plan, lit, store, graph, saved_imports, imported, resolver, builder,
                  evaluated, results, wanted, props, registry, collections, units) -> list:
        """Relations, path queries, and the materials the chains point to (design note §5)."""
        cfg = self.config
        self.status("relations", "reading relations for the path queries")
        rows = ([r for r in saved_imports if r["claim"]["property"].startswith("relation:")]
                if self.replay else graph.relation_claims(self.ws.id) if graph else [])
        if rows and (n := import_claims(store, rows, set(), self.ws.dir,
                                        graph.texts if graph else None, resolver)):
            imported.extend(rows)
            builder.notes.append(f"{n} relations verified in earlier runs were reused.")
        hosts = [resolver.resolve(s).key for s in plan.anchors.seed_materials] + \
            [c.key for c in evaluated]
        papers, kept, notes = multihop.gather_relations(
            lit, plan.path_queries, cfg.site.budgets.relation_papers,
            multihop.host_names(hosts)[:cfg.site.budgets.relation_hosts],
            cfg.site.budgets.relation_targeted_papers)
        builder.notes += notes + [f"{papers} papers were read for relations; {kept} relations "
                                  "were verified."]
        b = cfg.site.budgets
        if b.relation_citation_papers > 0:
            self.status("relations", "following citations from papers that state a relation")
            papers, kept, notes = multihop.citation_relations(
                lit, plan.path_queries, b.relation_citation_papers, multihop.host_names(hosts),
                b.relation_citation_seeds, b.relation_citation_expand)
            builder.notes += notes + [f"{papers} papers found through citations were read for "
                                      f"relations; {kept} relations were verified."]
        starts = sorted({c.key for c in evaluated}
                        | {resolver.resolve(s).key for s in plan.anchors.seed_materials})
        allowed = tuple(t for t in cfg.score_tiers if t != "inferred")
        named, notes = self._relation_starts(store, builder, starts, allowed)
        builder.notes += notes
        starts = sorted(set(starts) | {c.key for c in named})
        if wanted:
            builder.notes += self._requirement_searches(plan, lit, store, starts, allowed,
                                                        resolver, registry, evaluated + named)
        chains, why = multihop.execute(store, plan.path_queries, starts, allowed,
                                       resolver, registry)
        builder.notes += self._chain_novelty(store, chains, resolver)
        routes = sum(bool(c.annotates) for c in chains)
        builder.notes += why + [f"Path queries found {len(chains)} chains of verified relations"
                                + (f", {routes} of them process routes for a candidate."
                                   if routes else ".")]
        if plan.candidate_mode == "given" or not chains:
            return chains
        names = list(dict.fromkeys(c.hypothesis for c in chains if not c.annotates))
        new, why = builder.from_chains(names, {c.id for c in evaluated},
                                       cfg.site.budgets.path_candidates)
        builder.notes += [f"Not added from a chain: {w}" for w in why]
        for c in new:
            builder.record(c)
            builder.notes += collections_mod.add_collection_claims(
                store, c, props, registry, collections, units)
        if wanted and new:
            lit.register(new)
            for c in new:
                self.status("literature", f"{c.name} (from a chain)")
                results[c.id] = lit.run(c, self._no_paper_search(c, wanted, store))
                builder.notes += [f"{c.id}: {n}" for n in results[c.id]["notes"]]
        evaluated += new
        return chains

    def _relation_starts(self, store, builder, starts, allowed) -> tuple[list, list[str]]:
        """Hosts that verified 'stabilizes' relations name, as extra chain starts: a dopant
        that stabilizes a phase of a host the run never evaluated (orthorhombic HZO, with HfO2
        and ZrO2 the candidates) still makes a chain. Most-named first, at most
        `relation_start_hosts`, each passing the request's element rules."""
        limit = self.config.site.budgets.relation_start_hosts
        count: dict[str, int] = {}
        for c in store.claims():
            if c.property != "relation:stabilizes" or not c.verified or c.tier not in allowed:
                continue
            key = paths_mod._phase_of(str(c.conditions.get("to", "")))[0]
            if key and key not in starts:
                count[key] = count.get(key, 0) + 1
        out, notes = [], []
        for key in sorted(count, key=lambda k: (-count[k], k)):
            if len(out) >= limit:
                break
            c, why = builder.chain_start(key)
            if c is None:
                notes.append(f"Not a chain start: {why}")
            elif c.key not in starts and all(c.key != o.key for o in out):
                out.append(c)
        if out:
            notes.append("Chains may also start from hosts that verified 'stabilizes' relations "
                         f"name: {', '.join(c.key for c in out)}.")
        return out, notes

    def _requirement_searches(self, plan, lit, store, starts, allowed, resolver, registry,
                              evaluated) -> list[str]:
        """A targeted search for each chain that completes every hop but lacks its requirement
        value: the relation half was looked for, the value half only happened to be read. For
        "dopant stabilizes phase P of host H" with no counted value for H in phase P, it
        searches "H <property term> P" and reads the papers like any other."""
        budget = self.config.site.budgets
        if budget.requirement_searches <= 0 or budget.requirement_papers <= 0:
            return []
        gaps = multihop.requirement_gaps(store, plan.path_queries, starts, allowed, resolver,
                                         registry)
        by_key = {c.key: c for c in evaluated}
        done: set = set()
        notes: list[str] = []
        for qi, start, node in gaps:
            if len(done) >= budget.requirement_searches:
                break
            prop = plan.path_queries[qi].require.property
            c = by_key.get(start)
            if c is None or prop not in lit.wanted:
                continue
            phase = paths_mod._phase_of(node)[1] if paths_mod.named_phase(node) else ""
            if (c.id, prop, phase) in done:
                continue
            done.add((c.id, prop, phase))
            self.status("relations", f"looking for {prop} of {node}")
            r = lit.search_more(c, prop, [phase] if phase else [], budget.requirement_papers)
            notes += r["notes"] + [f"A chain reached {node} with no counted {prop}; searched "
                                   f"'{r['query']}', {r['papers']} papers."]
            entry = lit.wanted[prop]
            cited = citations_mod.value_sources(
                self.net, store, node, [prop.replace("_", " "), *entry.synonyms],
                self.env.get("OPENALEX_API_KEY"), budget.requirement_citation_papers,
                lit.read_dois)
            if cited:
                notes += lit._read_many(c.id, cited, r["query"], lit.admit_found)
                notes.append(f"Read {len(cited)} papers that the relation's source cites and "
                             f"that name {node.split(' [')[0]} and {prop}.")
        return notes

    def _chain_novelty(self, store, chains, resolver) -> list[str]:
        """For each chain that proposes a material: how many indexed works mention it under its
        names, stored as a code claim, so the report says whether the chain found something new."""
        sid = "derived:openalex_count"
        notes: list[str] = []
        limit = self.config.site.budgets.unexplored_max_mentions
        for ch in chains:
            if ch.annotates or store.claims(ch.hypothesis, "indexed_mentions"):
                continue
            count, names = multihop.hypothesis_mentions(
                self.net, ch, self.env.get("OPENALEX_API_KEY"), resolver)
            if count is None:
                notes.append(f"Could not count indexed works mentioning {ch.hypothesis}.")
                continue
            store.add_source(Source(id=sid, kind="derived",
                                    title="OpenAlex count of works naming a chain's hypothesis"))
            store.add_claim(Claim(subject=ch.hypothesis, property="indexed_mentions",
                                  value=float(count), unit="works", tier="computed",
                                  method="OpenAlex search count, most under any name",
                                  source_id=sid, verified=True, agent="code",
                                  conditions={"names": "; ".join(names)}))
            notes.append(f"{ch.hypothesis}: {count} indexed works mention it"
                         + (" (a possible new lead)" if count <= limit else " (already studied)"))
        return notes

    @staticmethod
    def _figures_to_plan(plan, registry, landscape, lit, resolver) -> list[str]:
        """Figures of merit the field uses that the request left out (design note §3): one named
        by at least two papers read, that matches a catalog property by name or synonym, is
        added as report-only, so it is searched and shown but never ranks. Returns the names."""
        from ..literature.verifier import words_of
        same = lambda figure, e: any(
            words_of(figure, resolver.spellings).lower().rstrip("s")
            == words_of(t, resolver.spellings).lower().rstrip("s") for t in [e.name, *e.synonyms])
        added = []
        for figure, dois in sorted(landscape.figures().items()):
            if len(dois) < 2:
                continue
            for e in registry.entries.values():
                if (e.literature and not e.adhoc and e.name not in plan.properties()
                        and e.name not in added and same(figure, e)):
                    added.append(e.name)
                    lit.wanted[e.name] = e
                    landscape.notes.append(
                        f"Added {e.name} as report-only: the field uses '{figure}' as a figure of "
                        f"merit ({len(dois)} papers) and the request left it out.")
        return added

    @staticmethod
    def _no_paper_search(c, wanted, store) -> dict[str, str]:
        """Properties that need no paper search for this candidate, by kind (design note §3):
        calculated kinds never do, and an intrinsic property already measured in a curated
        collection does not. Condition-dependent properties are always searched."""
        skip = {}
        for e in wanted:
            if e.kind in ("computed", "formula_calculable"):
                skip[e.name] = f"{e.name} is calculated, not measured in papers"
            elif e.kind == "measured_intrinsic" and any(
                    x.agent == "collection" and x.tier == "measured"
                    for x in store.claims(c.id, e.name)):
                skip[e.name] = "a measured value is already in a curated collection"
        return skip

    def _gap_check(self, lit, store, wanted, evaluated, results, builder) -> None:
        """For the first few candidates with cells still missing after their search, the model
        chooses one more search with other wording, or stops (design note §4, step 3)."""
        budget = self.config.site.budgets
        if budget.gap_candidates <= 0 or budget.gap_papers <= 0:
            return
        role = "gap_checker" if "gap_checker" in self.llm.models else "scope_checker"
        checked = 0
        for c in evaluated:
            r = results.get(c.id)
            if checked >= budget.gap_candidates:
                break
            if r is None:
                continue
            missing = [e for e in wanted if e.name not in r.get("skipped", {})
                       and not any(x.agent in ("reader", "collection")
                                   for x in store.claims(c.id, e.name))]
            if not missing or r["search_errors"]:
                continue
            checked += 1
            tried = f"{r['queries']} searches, {r['papers']} papers read, no value found"
            try:
                actions = gaps.plan_gaps(self.llm, role, lit.label(c),
                                         [(e.name, e.definition, tried) for e in missing])
            except LLMError as e:
                builder.notes.append(f"{c.id}: gap check failed: {e}")
                continue
            r.setdefault("gap", {})
            for a in actions:
                if a.action == "stop" or not a.words:
                    r["gap"][a.property] = f"stopped ({a.reason})"
                    continue
                more = lit.search_more(c, a.property, a.words, budget.gap_papers)
                builder.notes += [f"{c.id}: {n}" for n in more["notes"]]
                found = any(x.agent == "reader" for x in store.claims(c.id, a.property))
                r["gap"][a.property] = (f"searched '{more['query']}', {more['papers']} more papers, "
                                        + ("value found" if found else "no value"))

    def _label_unexplored(self, plan, selected, landscape, builder) -> None:
        """Unexplored: a database candidate the landscape never reached AND that few indexed
        works mention with the context. Missing from a small reading sample alone proves nothing."""
        limit = self.config.site.budgets.unexplored_max_mentions
        mentioned = {e["key"] for e in landscape.entries if e["kind"] == "role"}
        for c in selected:
            if not c.is_database_form or c.roles or not c.formula or c.key in mentioned:
                continue
            count = mention_count(self.net, c.formula, plan.search_context,
                                  self.env.get("OPENALEX_API_KEY"))
            if count is None:
                c.exploration = "not checked"
            elif count <= limit:
                c.exploration = f"unexplored ({count} works mention it with the context)"
            else:
                c.exploration = f"not in the papers read ({count} works mention it with the context)"
                if count > 25:
                    builder.notes.append(
                        f"The landscape read may have missed {c.formula}: {count} indexed works "
                        "mention it with this context.")

    def _removal(self, plan, registry, store, c, row) -> tuple[str | None, list[str]]:
        """('unsupported' | 'failed' | None, failed limits) for one candidate."""
        # Values code derives from a formula (element count, blocklist flag, a zero paper
        # count) are not evidence about a material. Database values and paper claims are.
        if not any(x.agent == "reader" or x.source_id.startswith(("mp:", "jarvis:"))
                   for x in store.claims(c.id)):
            return "unsupported", []
        misses = limits.failed_requirements(row, plan, self.config.score_tiers, registry)
        return ("failed", misses) if misses else (None, [])

    def _apply_evidence_rules(self, plan, registry, store, builder, selected, matrix, mode):
        """A candidate with no evidence is reported as unsupported, and one whose counted
        evidence fails a required limit is removed. Named materials are exempt: they were asked
        for, so they are shown with their verdicts."""
        unsupported: list[str] = []
        failed: list[dict] = []
        if mode == "given":
            return matrix, unsupported, failed
        for c in selected:
            if SEED_REF in c.origins:          # a reference point, shown with its verdicts
                continue
            kind, misses = self._removal(plan, registry, store, c, matrix[c.id])
            if kind == "unsupported":
                unsupported.append(c.id)
                del matrix[c.id]
            elif kind == "failed":
                failed.append({"id": c.id, "misses": misses})
                builder.cut(c.id, f"evidence fails a required limit: {'; '.join(misses)}")
                del matrix[c.id]
        return matrix, unsupported, failed

    def _cut_summary(self, cuts: list[dict], keep: int = 100) -> tuple[list[dict], dict]:
        """The full list goes to cuts.jsonl; the audit view shows judgments and a sample."""
        self.ws.write("cuts.jsonl", "".join(json.dumps(c) + "\n" for c in cuts))
        important = [c for c in cuts if re.search(
            r"model judgment|suggested by the model|^evidence fails", c["reason"])]
        others = [c for c in cuts if c not in important] if len(cuts) < 5000 else [
            c for c in cuts[:5000] if c not in important]
        counts = Counter(re.sub(r"[\[(].*|\d+(\.\d+)?.*", "", c["reason"]).strip() or c["reason"]
                         for c in cuts)
        return important + others[:keep], dict(counts.most_common())

    def _jsonl(self, name: str) -> list[dict]:
        p = self.ws.path(name)
        return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []

    def _usage(self) -> dict:
        out: dict = {}
        for r in self._jsonl("llm.jsonl"):
            u = out.setdefault(r["role"], {"model": r["model"], "calls": 0, "cached": 0,
                                           "input_tokens": 0, "output_tokens": 0})
            u["calls"] += 1
            u["cached"] += int(r["cached"])
            u["input_tokens"] += r["input_tokens"]
            u["output_tokens"] += r["output_tokens"]
        return out

    def _net_summary(self) -> dict:
        return dict(sorted(Counter(
            f"{urlsplit(r['url']).hostname} {r['outcome'].split()[0]}"
            for r in self._jsonl("network.jsonl")).items()))


def replay(source_dir: Path, config_dir: Path, new_id: str | None = None) -> tuple[bool, Run]:
    """Re-run from the cache with the network and the models off, then compare rankings."""
    source_dir = Path(source_dir)
    snapshot = json.loads((source_dir / "config.json").read_text())
    cfg = config_mod.Config(**{**snapshot, "config_dir": config_dir})
    new_id = new_id or f"{source_dir.name}-replay-{os.urandom(2).hex()}"
    run = Run(cfg, source_dir.parent, new_id, replay=True, providers={}, env={})
    # texts/ holds copies of the papers behind values reused from earlier runs, and
    # site_imported.json the values themselves; a replay has no site graph to fetch them from.
    for d in ("raw", "llm_cache", "reader_cache", "texts"):
        if (source_dir / d).exists():
            shutil.copytree(source_dir / d, run.ws.path(d), dirs_exist_ok=True)
    for f in ("request.json", "screening.json", "plan.yaml", "config.json", "started.json"):
        shutil.copy(source_dir / f, run.ws.path(f))
    if (source_dir / "site_imported.json").exists():
        shutil.copy(source_dir / "site_imported.json", run.ws.path("site_imported.json"))
    run.execute()
    return run.ws.read_json("ranking.json") == json.loads(
        (source_dir / "ranking.json").read_text()), run
