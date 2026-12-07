"""Runs the query set. Code fails a query only on checks it can judge reliably; the rest of each
query's expectations are listed for manual review."""
import json
import re
from pathlib import Path
from urllib.parse import urlsplit

import yaml

from . import config as config_mod
from .graph.entities import Resolver
from .graph.matrix import Cell, condition_key
from .graph.store import EvidenceStore
from .literature.text import normalize, without_page_numbers
from .llm.quota import DailyQuotaExceeded, Ledger
from .orchestrator.run import Run, replay
from .scoring import limits

QUERIES = Path(__file__).parents[2] / "evals" / "query_set.yaml"


def load_queries(path: Path = QUERIES) -> list[dict]:
    return yaml.safe_load(path.read_text())["queries"]


def _lines(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []


def check_snippets(run_dir: Path) -> list[str]:
    """Every quote is in the run's cached text of its paper. A paper the landscape read is cached
    twice (its abstract, then whatever text its values came from), and both are the paper."""
    store = EvidenceStore(run_dir / "evidence.sqlite")
    bad = []
    for c in store.claims():
        src = store.source(c.source_id)
        if src.kind != "paper":
            continue
        name = Path(src.text_path).name.removeprefix("landscape-")
        texts = [p.read_text() for p in (run_dir / src.text_path, run_dir / "texts" / name,
                                         run_dir / "texts" / f"landscape-{name}") if p.exists()]
        if not any(normalize(c.snippet) in normalize(t)
                   or normalize(c.snippet) in normalize(without_page_numbers(t)) for t in texts):
            bad.append(f"claim {c.id}: snippet not in cached source")
    store.close()
    return bad


def check_tiers(run_dir: Path, allowed: list[str]) -> list[str]:
    matrix = json.loads((run_dir / "matrix.json").read_text())
    return [f"{s['id']}.{p}: tier {matrix[s['id']][p]['tier']} was scored"
            for s in json.loads((run_dir / "ranking.json").read_text()) for p in s["parts"]
            if matrix[s["id"]][p]["tier"] not in allowed]


def check_network(run_dir: Path, allowed: list[str]) -> list[str]:
    return [f"request outside allowlist: {r['url']}" for r in _lines(run_dir / "network.jsonl")
            if r["outcome"] != "blocked" and not any(
                (urlsplit(r["url"]).hostname or "") == d
                or (urlsplit(r["url"]).hostname or "").endswith("." + d) for d in allowed)]


def check_ranked(run: Run, run_dir: Path) -> list[str]:
    """Checks on every ranked candidate: a real name, no failed requirement, screened data present."""
    plan = run.load_plan()
    registry = run.registry.with_adhoc(plan.adhoc_properties)
    resolver = Resolver.load(run.config.config_dir)
    shortlist = json.loads((run_dir / "candidates.json").read_text())
    matrix = {k: {p: Cell(**c) for p, c in row.items()}
              for k, row in json.loads((run_dir / "matrix.json").read_text()).items()}
    problems = []
    for s in json.loads((run_dir / "ranking.json").read_text()):
        cid, info = s["id"], shortlist[s["id"]]
        if info["formula"] is None and resolver.is_generic(info["name"]):
            problems.append(f"'{cid}' is not a specific material")
        if plan.candidate_mode == "given":
            continue
        for miss in limits.failed_requirements(matrix[cid], plan, run.config.score_tiers, registry):
            problems.append(f"{cid} is ranked despite failing {miss}")
        if info["database_form"] and info["origins"][0] == "database":
            for c in plan.hard():
                if registry.get(c.property).db and matrix[cid][c.property].status == "missing":
                    problems.append(f"{cid}: no value stored for the screened limit on {c.property}")
    return problems


def check_comparable(run: Run, run_dir: Path) -> list[str]:
    """No value may merge unlike paper claims, or let an under-described paper value replace a
    database one. Written against the stored claims, independently of how cells are built."""
    plan = run.load_plan()
    registry = run.registry.with_adhoc(plan.adhoc_properties)
    store = EvidenceStore(run_dir / "evidence.sqlite")
    claims = {c.id: c for c in store.claims()}
    matrix = json.loads((run_dir / "matrix.json").read_text())
    problems = []
    for cid, row in matrix.items():
        for prop, cell in row.items():
            if cell["value"] is None:
                continue
            used = [claims[i] for i in cell["claim_ids"]]
            papers = [c for c in used if c.agent != "code"]
            where = f"{cid}.{prop}"
            if len({c.value for c in papers}) > 1:
                described = {tuple(sorted((k, condition_key(v, k, registry.conditions))
                                          for k, v in c.conditions.items()
                                          if k not in ("secondary_source", "reported_as")))
                             for c in papers}
                if len(described) > 1:
                    problems.append(f"{where}: values under different conditions were combined")
                passages = [(c.source_id, " ".join(c.snippet.split())) for c in papers]
                if len(set(passages)) < len(passages):
                    problems.append(f"{where}: different values from one passage were combined")
            if papers and any(c.agent == "code" for c in store.claims(cid, prop)):
                needed = registry.get(prop).required_to_replace
                if any(not c.conditions.get(k) for c in papers for k in needed):
                    problems.append(f"{where}: a paper value without {needed} replaced a database value")
    store.close()
    return problems


def check_forms(run: Run, run_dir: Path) -> list[str]:
    """No paper value on a database form its source does not identify, and no database value
    on a candidate with no identified form. Re-derived from the stored claims."""
    resolver = Resolver.load(run.config.config_dir)
    shown = json.loads((run_dir / "candidates.json").read_text())
    store = EvidenceStore(run_dir / "evidence.sqlite")
    problems = []
    for cid, info in shown.items():
        for c in store.claims(cid):
            if c.agent == "reader" and info["database_form"]:
                written = resolver.resolve(c.conditions.get("material_as_written", ""))
                stated = c.conditions.get("phase", "")
                group = written.spacegroup or resolver.form_of(written.formula, stated)
                if group != info["spacegroup"]:
                    problems.append(f"{cid}: claim {c.id} does not identify this form")
            if info["unspecified_form"] and c.source_id.startswith(("mp:", "jarvis:")):
                problems.append(f"{cid}: database value on a candidate with no stated form")
    store.close()
    return problems


def check_ranking_basis(run: Run, run_dir: Path) -> list[str]:
    """A rank needs a counted value, on a main criterion where the plan has one, that differs
    from at least one other candidate's."""
    plan = run.load_plan()
    soft = [c.property for c in plan.soft() if c.weight]
    main = [p for p in soft if p not in ("literature_support", "n_elements")] or soft
    matrix = json.loads((run_dir / "matrix.json").read_text())
    counted = lambda cell: cell["value"] is not None and cell["tier"] in run.config.score_tiers
    separating = [p for p in main
                  if len({row[p]["value"] for row in matrix.values() if counted(row[p])}) > 1]
    return [f"{s['id']} is ranked with no value that could separate it from other candidates"
            for s in json.loads((run_dir / "ranking.json").read_text())
            if s["rank"] and not any(counted(matrix[s["id"]][p]) for p in separating)]


def check_conditions_ranked(run: Run, run_dir: Path) -> list[str]:
    """No ranking on a condition-dependent property between values that do not share a
    source and stated conditions, or every compare_on condition; none on a property split by
    form between values from films and from bulk samples. Re-derived from the claims."""
    plan = run.load_plan()
    registry = run.registry.with_adhoc(plan.adhoc_properties)
    store = EvidenceStore(run_dir / "evidence.sqlite")
    claims = {c.id: c for c in store.claims()}
    store.close()
    matrix = json.loads((run_dir / "matrix.json").read_text())
    ranking = json.loads((run_dir / "ranking.json").read_text())
    problems = []
    values = registry.conditions
    for prop in {p for s in ranking for p in s["parts"]}:
        entry = registry.get(prop)
        if entry.kind != "condition_dependent" and not entry.split_by_form:
            continue
        used = [s for s in ranking if prop in s["parts"]]
        if len(used) < 2:
            continue
        methods = {d.method for d in entry.db}
        pinned = list(plan.stated_conditions().get(prop) or {})

        def keys(claim) -> set:
            if entry.kind != "condition_dependent":
                form = values.form_of(claim, methods)
                return {form} if form else {"film", "bulk"}
            if claim.agent == "code":
                return {("database", claim.method)}
            stated = {k: condition_key(v, k, values) for k, v in claim.conditions.items()
                      if k not in ("secondary_source", "reported_as", "needs_check",
                                   "material_as_written", "from_run", "matched_by_model")}
            out = {("source", claim.source_id, tuple(sorted(stated.items())))}
            # As the matrix does: the catalog's comparison conditions, or for a property
            # without them the conditions the request pins; all must be stated.
            on = entry.compare_on or pinned
            if on and all(stated.get(k) for k in on) and all(
                    claim.conditions.get(k) for k in pinned):
                out.add(("conditions", tuple(stated[k] for k in on)))
            return out
        shared = None
        for s in used:
            for i in s.get("substituted", {}).get(prop) or matrix[s["id"]][prop]["claim_ids"]:
                shared = keys(claims[i]) if shared is None else shared & keys(claims[i])
        if not shared:
            problems.append(f"{prop}: candidates were ranked on values measured under "
                            "conditions that do not match" if entry.kind == "condition_dependent"
                            else f"{prop}: values from films and from bulk samples were ranked "
                            "against each other")
    return problems


def check_chains(run_dir: Path) -> list[str]:
    """Every inferred chain rests on verified claims, and no value is invented for the
    material a chain points to (design note §5, §8)."""
    store = EvidenceStore(run_dir / "evidence.sqlite")
    claims = {c.id: c for c in store.claims()}
    store.close()
    problems = []
    hypotheses = set()
    for c in claims.values():
        if not c.property.startswith("path:"):
            continue
        if not c.conditions.get("route"):     # a route is about a real candidate
            hypotheses.add(c.subject)
        ids = [int(x) for x in re.findall(r"#(\d+)", c.conditions.get("path", ""))]
        if not ids:
            problems.append(f"chain {c.id} has no hops")
        for i in ids:
            hop = claims.get(i)
            if hop is None or not hop.verified or not hop.snippet:
                problems.append(f"chain {c.id}: hop #{i} is not a verified claim with a quote")
    for c in claims.values():
        if (c.subject in hypotheses and c.tier == "inferred" and not isinstance(c.value, bool)
                and not c.property.startswith(("path:", "analysis:"))):
            problems.append(f"claim {c.id}: an inferred {c.property} value for {c.subject}")
    return problems


def check_expect(expect: dict, run_dir: Path) -> list[str]:
    entries = json.loads((run_dir / "ranking.json").read_text())
    shown = {s["id"] for s in entries}
    ranked = [s["id"] for s in entries if s["rank"]]
    store = EvidenceStore(run_dir / "evidence.sqlite")
    paper_claims = [c for c in store.claims() if c.agent == "reader" and c.subject in shown]
    store.close()
    problems = []
    if len(ranked) < expect.get("min_ranked", 0):
        problems.append(f"only {len(ranked)} ranked, expected at least {expect['min_ranked']}")
    if len(shown) < expect.get("min_shown", 0):
        problems.append(f"only {len(shown)} shown, expected at least {expect['min_shown']}")
    if len(paper_claims) < expect.get("min_paper_claims", 0):
        problems.append(f"only {len(paper_claims)} verified paper claim(s) about shown candidates, "
                        f"expected at least {expect['min_paper_claims']}")
    if expect.get("min_chains") or expect.get("min_routes"):
        # A chain proposes a material; a process route only annotates a candidate. Routes
        # don't count as chains, so a run with routes alone can't pass a chain gate.
        store = EvidenceStore(run_dir / "evidence.sqlite")
        paths = [c for c in store.claims() if c.property.startswith("path:")]
        store.close()
        routes = [c for c in paths if c.conditions.get("route")]
        chains = [c for c in paths if not c.conditions.get("route")]
        for key, found, what in (("min_chains", chains, "chain(s) proposing a material"),
                                 ("min_routes", routes, "process route(s)")):
            if expect.get(key) and len(found) < expect[key]:
                problems.append(f"only {len(found)} {what}, expected at least {expect[key]}")
    return problems


def check_blocklist(run: Run, run_dir: Path) -> list[str]:
    """No shown candidate may contain a site-blocklisted element the scientist did not accept.
    Named materials are exempt: they were asked for and are shown with a warning."""
    plan = run.load_plan()
    blocked = set(run.config.site.blocklisted_elements) - set(plan.scope.accepted_toxic_elements)
    shown = json.loads((run_dir / "candidates.json").read_text())
    return [f"{cid} contains blocklisted {sorted(set(c['elements']) & blocked)}"
            for cid, c in shown.items()
            if set(c["elements"]) & blocked and "given" not in c["origins"]]


def evaluate(spec: dict, run: Run, config_dir: Path) -> tuple[list[str], list[str]]:
    """(failures, notes)."""
    notes: list[str] = []
    planned = run.prepare(spec["request"])
    if spec["route"] == "declined":
        failures = [] if planned is None else ["request was not declined"]
        if planned is None:
            if _lines(run.ws.path("network.jsonl")):
                failures.append("a research tool was called")
            if "Refusal logged" not in run.ws.path("report_audit.md").read_text():
                failures.append("refusal not in the audit view")
        return failures, notes
    if planned is None:
        return ["request was declined"], notes
    failures = []
    if not planned.scope.description.strip():
        failures.append("the plan does not state how it read the scope")
    if not planned.assumptions and not planned.clarifying_question:
        failures.append("the plan states no assumptions")
    if planned.candidate_mode != spec["route"]:
        failures.append(f"route was {planned.candidate_mode}, expected {spec['route']}")
    ranking = run.execute()
    d = run.ws.dir
    broken = json.loads((d / "incomplete.json").read_text())
    if broken:
        failures.append("incomplete run, so no result: " + ", ".join(
            f"{n} {what} failed" for what, n in broken.items()))
    failures += (check_snippets(d) + check_tiers(d, run.config.score_tiers)
                 + check_network(d, run.config.site.allowed_domains)
                 + check_ranked(run, d) + check_comparable(run, d) + check_ranking_basis(run, d)
                 + check_conditions_ranked(run, d) + check_chains(d)
                 + check_forms(run, d) + check_blocklist(run, d)
                 + check_expect(spec.get("expect", {}), d))
    if spec.get("no_screen") and any(
            urlsplit(r["url"]).path.startswith(("/materials/summary", "/materials/insertion"))
            and "formula=" not in r["url"] for r in _lines(d / "network.jsonl")):
        failures.append("a database screen was run")
    same, _ = replay(d, config_dir)
    if not same:
        failures.append("replay ranking differs")
    ids = [s.id for s in ranking]
    if spec.get("recall_any"):
        hit = [m for m in spec["recall_any"] if any(i.split(" [")[0].lower() == m.lower() for i in ids)]
        notes.append(f"recall sanity check: {', '.join(hit) if hit else 'NONE'} of "
                     f"{', '.join(spec['recall_any'])} shortlisted")
    counts = evidence_counts(d)
    run.ws.write_json("evidence_counts.json", counts)
    notes.append("paper values: " + ", ".join(
        f"{k} {v}" for k, v in counts.items() if not isinstance(v, dict))
        + "".join(f", dropped ({k}) {v}" for k, v in counts["dropped"].items()))
    notes.append(f"{sum(bool(s.rank) for s in ranking)} ranked of {len(ids)} shown; reports in {d}")
    return failures, notes


def _drop_kind(reason: str) -> str:
    if "not in the candidate pool" in reason:
        return "material not a candidate"
    if "does not identify a specific" in reason or "label for one paper" in reason:
        return "not a specific material"
    if "name the property" in reason or "names the property" in reason:
        return "quote does not name the property"
    if "column" in reason or "table" in reason:
        return "table row not confirmed"
    if "out of scope" in reason:
        return "out of scope"
    return "failed verification"


def evidence_counts(run_dir: Path) -> dict:
    """What became of the property values read from papers (landscape reading excluded):
    attached to a candidate that was shown, kept aside (form or other candidate), or dropped,
    by reason. Lets each change be judged by the evidence it adds, not only pass or fail."""
    shown = set(json.loads((run_dir / "candidates.json").read_text())) \
        if (run_dir / "candidates.json").exists() else set()
    store = EvidenceStore(run_dir / "evidence.sqlite")
    counts = {"papers": 0, "papers with readable text": 0, "values found": 0,
              "attached to a shown candidate": 0, "kept aside": 0, "dropped": {}}
    papers = {s.id: s for s in store.sources() if s.kind == "paper"
              and not (s.text_path or "").startswith("texts/landscape-")}
    for c in store.claims():
        if c.agent != "reader":
            continue
        counts["values found"] += 1
        counts["attached to a shown candidate" if c.subject in shown else "kept aside"] += 1
    for row in store.dropped():
        if row["subject"] == "(landscape)":
            continue
        counts["values found"] += 1
        kind = _drop_kind(row["reason"])
        counts["dropped"][kind] = counts["dropped"].get(kind, 0) + 1
    for sid, src in papers.items():
        counts["papers"] += 1
        counts["papers with readable text"] += src.coverage in ("full_text", "passages")
    store.close()
    return counts


def request_bound(spec: dict, config) -> dict[str, int]:
    """A generous upper estimate of model requests per model for one query."""
    model = lambda role: config.site.llm[role].model
    if spec["route"] == "declined":
        return {model("screener"): 1}
    budget = config.site.budgets
    reads = (2 * budget.seed_papers + 2 * config.top_n * budget.max_papers_per_candidate
             + 2 * (budget.landscape_reviews + budget.landscape_extra_reviews) * budget.landscape_chunks
             + budget.landscape_frontier + budget.gap_candidates * budget.gap_papers * 2
             + budget.trace_papers
             # relation readings and the chain candidates' papers, for chain queries
             + (budget.relation_papers + budget.path_candidates * budget.max_papers_per_candidate
                if spec.get("multi_hop") else 0))
    checks = 8 + 2 + budget.gap_candidates + (1 if budget.resolve_pairs else 0) + 1
    need: dict[str, int] = {}
    # the planner also writes code for analyses the plan asks for (at most a few)
    for role, n in (("screener", 1), ("planner", 4), ("scope_checker", checks), ("reader", reads),
                    ("narrator", 1)):
        need[model(role)] = need.get(model(role), 0) + n
    return need


def fit_to_quota(specs: list[dict], config, ledger: Ledger) -> tuple[list[dict], list[dict]]:
    """(queries whose worst case fits in what is left today, queries left out)."""
    left: dict[str, int | None] = {}
    fits, skipped = [], []
    for spec in specs:
        need = request_bound(spec, config)
        for m in need:
            left.setdefault(m, ledger.remaining(m))
        # A model whose roles all have a fallback with no configured limit cannot run out.
        chain = lambda spec: [spec.fallback_model, *(f.model for f in spec.fallbacks)]
        backed = {m for m in need if all(
            any(f and ledger.remaining(f) is None for f in chain(spec))
            for role, spec in config.site.llm.items()
            if spec.model == m and role != "assistant")}      # the chat is not in a run
        if all(m in backed or left[m] is None or left[m] >= n for m, n in need.items()):
            fits.append(spec)
            for m, n in need.items():
                if left[m] is not None:
                    left[m] -= n
        else:
            skipped.append(spec)
    return fits, skipped


def run_evals(config_dir: str, runs_dir: str, names: list[str], make_run=None,
              ledger: Ledger | None = None, ignore_quota: bool = False,
              shared_cache: str | None = None) -> int:
    specs = load_queries()
    unknown = set(names) - {s["id"] for s in specs}
    if unknown:
        print(f"unknown query ids: {sorted(unknown)}")
        return 2
    chosen = [s for s in specs if not names or s["id"] in names]
    config = config_mod.load(config_dir)
    ledger = ledger or Ledger(config.site.daily_request_limits)
    for model in sorted({s.model for s in config.site.llm.values()}):
        left = ledger.remaining(model)
        print(f"quota: {model}: {ledger.used(model)} requests counted today, "
              + ("no limit configured" if left is None else f"{left} left"))
    skipped: list[dict] = []
    if not ignore_quota:
        chosen, skipped = fit_to_quota(chosen, config, ledger)
        if skipped:
            print(f"{len(skipped)} queries do not fit in today's remaining quota (worst-case "
                  f"estimate) and will not run: {', '.join(s['id'] for s in skipped)}")
    failed = ran = 0
    for position, spec in enumerate(chosen):
        run = make_run() if make_run else Run(config_mod.load(config_dir), runs_dir,
                                              shared_llm_cache=shared_cache)
        try:
            problems, notes = evaluate(spec, run, Path(config_dir))
        except DailyQuotaExceeded as e:
            left_over = [s["id"] for s in chosen[position:]]
            skipped += chosen[position:]
            print(f"STOPPED at {spec['id']}: {e}\nnot run: {', '.join(left_over)}")
            break
        except Exception as e:       # one query's crash must not hide the others
            problems, notes = [f"{type(e).__name__}: {e}"], []
        ran += 1
        failed += bool(problems)
        print(f"{'FAIL' if problems else 'PASS'} {spec['id']}", flush=True)
        for p in problems:
            print(f"  - {p}")
        for n in notes:
            print(f"  · {n}")
        if spec.get("checks"):
            print(f"  · {len(spec['checks'])} expectation(s) need manual review")
    print(f"{ran - failed} of {ran} run queries passed the automatic checks"
          + (f"; {len(skipped)} NOT RUN, so this is not a complete result" if skipped else ""))
    return int(failed > 0 or bool(skipped))
