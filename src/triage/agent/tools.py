"""The chat assistant's tools (design note: "the agent chooses tools; tools own the evidence").

Each tool is a plain function over one finished run. Tools read the run's files and evidence
store, or call the pipeline's own steps: a follow-up paper search goes through the same reader
and quote check as the run did, and a plan change is a rescore from saved evidence. No tool lets
the model write a value, a claim or a ranking itself. Tools that cost money (paper searches, new
runs) have budgets, and changing the plan needs the scientist's go-ahead in a later message.
"""
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import yaml

from ..graph.store import EvidenceStore
from ..planner.plan import ScreeningPlan
from ..web.evidence import claims_for

MAX_CLAIMS = 25            # claims returned by one lookup
MAX_SNIPPET = 240


@dataclass
class Session:
    """What the tools need about the run and the conversation so far."""
    run_dir: Path
    config_dir: Path
    make_run: Callable[[str | None], object]     # run id (None: a new run) -> Run
    search_budget: int = 3                        # follow-up paper searches per conversation
    searches_used: int = 0
    user_turn: int = 0                            # number of the scientist's current message
    proposals: dict[str, dict] = field(default_factory=dict)
    rescore: str | None = None                    # the latest rescore this chat made, if any
    tool_text: list[str] = field(default_factory=list)   # every tool result, for the answer check

    @property
    def run_id(self) -> str:
        return self.run_dir.name

    def plan(self) -> ScreeningPlan:
        """The plan in force: the latest rescore's, else the run's."""
        path = (self.run_dir / "rescores" / self.rescore / "plan.yaml" if self.rescore
                else self.run_dir / "plan.yaml")
        return ScreeningPlan(**yaml.safe_load(path.read_text()))

    def results_dir(self) -> Path:
        return self.run_dir / "rescores" / self.rescore if self.rescore else self.run_dir

    def read(self, name: str):
        return json.loads((self.results_dir() / name).read_text())


class ToolError(Exception):
    """A request the tool cannot carry out; the message goes back to the model as an error."""


def _cell(c: dict) -> dict:
    out = {"status": c["status"]}
    if c["status"] == "ok":
        out.update(value=c["value"], tier=c["tier"], method=c["method"], claims=c["claim_ids"])
    if c.get("set_aside"):
        out["set_aside_claims"] = c["set_aside"]
    return out


def _candidate_ids(s: Session) -> dict:
    return json.loads((s.run_dir / "candidates.json").read_text())


def _check_candidate(s: Session, candidate_id: str) -> dict:
    shown = _candidate_ids(s)
    if candidate_id not in shown:
        raise ToolError(f"no candidate '{candidate_id}' in this run; ids are: "
                        + ", ".join(shown))
    return shown[candidate_id]


# ---- reading ----------------------------------------------------------------------------
def get_shortlist(s: Session) -> dict:
    plan = s.plan()
    ranking, matrix = s.read("ranking.json"), s.read("matrix.json")
    limits_path = s.results_dir() / "limits.json"
    verdicts = json.loads(limits_path.read_text()) if limits_path.exists() else {}
    return {
        "request": json.loads((s.run_dir / "request.json").read_text())["request"],
        "results_from": f"rescore {s.rescore}" if s.rescore else "the original run",
        "criteria": [{"property": c.property, "kind": c.kind, "weight": c.weight,
                      "limit": f"{c.op} {c.value}" if c.op else None} for c in plan.criteria],
        "shortlist": [{"id": r["id"], "rank": r["rank"], "score": r.get("score"),
                       "coverage": r.get("coverage"),
                       "values": {p: _cell(c) for p, c in matrix.get(r["id"], {}).items()},
                       "limits": verdicts.get(r["id"], {})} for r in ranking],
        "note": "Cite values by their claim ids, e.g. [#12]. Use get_claims for quotes and sources.",
    }


def get_candidate(s: Session, candidate_id: str) -> dict:
    info = _check_candidate(s, candidate_id)
    matrix = s.read("matrix.json").get(candidate_id, {})
    store = EvidenceStore(s.run_dir / "evidence.sqlite")
    try:
        attempts = [a for a in store.attempts() if a["subject"] == candidate_id]
        by_prop: dict[str, int] = {}
        for c in store.claims(candidate_id):
            by_prop[c.property] = by_prop.get(c.property, 0) + 1
    finally:
        store.close()
    return {"id": candidate_id, "name": info.get("name"), "formula": info.get("formula"),
            "origins": info.get("origins"), "materials_project": info.get("mp_id"),
            "values": {p: {**_cell(c), "notes": c.get("notes", [])[:6]} for p, c in matrix.items()},
            "claims_stored_by_property": by_prop,
            "searches_without_a_value": [{"property": a["property"], "note": a["note"]}
                                          for a in attempts]}


def get_claims(s: Session, claim_ids: list[int]) -> dict:
    if not claim_ids:
        raise ToolError("give at least one claim id")
    found = claims_for(s.run_dir, set(int(i) for i in claim_ids[:MAX_CLAIMS]))
    for c in found.values():
        c["snippet"] = (c["snippet"] or "")[:600]
    missing = sorted(set(int(i) for i in claim_ids) - set(found))
    return {"claims": list(found.values()), "unknown_ids": missing}


def find_claims(s: Session, text: str = "", candidate_id: str = "", property: str = "") -> dict:
    """Claims in the store matching a candidate, a property and/or words in the quote."""
    if not (text or candidate_id or property):
        raise ToolError("give text, a candidate id or a property")
    if candidate_id:
        _check_candidate(s, candidate_id)
    words = text.lower().split()
    store = EvidenceStore(s.run_dir / "evidence.sqlite")
    try:
        sources = {x.id: x for x in store.sources()}
        hits = []
        for c in store.claims():
            if candidate_id and c.subject != candidate_id:
                continue
            if property and c.property != property:
                continue
            hay = f"{c.subject} {c.property} {c.snippet or ''}".lower()
            if words and not all(w in hay for w in words):
                continue
            src = sources.get(c.source_id)
            hits.append({"id": c.id, "subject": c.subject, "property": c.property,
                         "value": c.value, "unit": c.unit, "tier": c.tier,
                         "verified": c.verified, "source": (src.title or src.id) if src else c.source_id,
                         "quote": (c.snippet or "")[:MAX_SNIPPET]})
    finally:
        store.close()
    return {"matches": len(hits), "claims": hits[:MAX_CLAIMS],
            "truncated": len(hits) > MAX_CLAIMS}


# ---- changing the plan ---------------------------------------------------------------------
def propose_plan_change(s: Session, instruction: str) -> dict:
    """Draft a plan change (weights, limits, criteria, number of candidates). Nothing is applied."""
    from ..orchestrator.rescore import edit_run
    run = s.make_run(s.run_id)
    if s.rescore:              # edit the plan in force, not the original one
        run.save_plan = lambda plan: None
        run.load_plan = s.plan
    result, _ = edit_run(run, instruction, apply=False)
    pid = f"p{len(s.proposals) + 1}"
    s.proposals[pid] = {"turn": s.user_turn, "plan": result.plan, "diff": result.diff,
                        "notes": result.notes, "rescorable": result.rescorable,
                        "reasons": result.reasons}
    return {"proposal_id": pid, "diff": result.diff, "notes": result.notes,
            "can_rescore_from_saved_evidence": result.rescorable,
            "needs_a_new_run_because": result.reasons,
            "next": "Show the scientist the diff and ask them to confirm. apply_plan_change "
                    "works only after they reply."}


def apply_plan_change(s: Session, proposal_id: str) -> dict:
    p = s.proposals.get(proposal_id)
    if p is None:
        raise ToolError(f"no proposal '{proposal_id}'")
    if s.user_turn <= p["turn"]:
        raise ToolError("the scientist has not replied since this change was proposed: show "
                        "them the diff and wait for their go-ahead")
    if not p["rescorable"]:
        raise ToolError("this change needs a new run: " + "; ".join(p["reasons"])
                        + ". Offer start_new_run instead.")
    from ..orchestrator.rescore import rescore
    out = rescore(s.run_dir, p["plan"], s.config_dir, p["diff"], p["notes"])
    s.rescore = out.name
    p["applied"] = out.name
    result = get_shortlist(s)
    result["rescore"] = out.name
    result["link"] = f"/runs/{s.run_id}/rescores/{out.name}"
    return result


# ---- spending: paper searches and new runs ------------------------------------------------
def search_more(s: Session, candidate_id: str, property: str, words: list[str]) -> dict:
    """One more paper search for one candidate and property, read and checked like the run's own
    searches; then the plan in force is rescored with whatever was found."""
    if s.searches_used >= s.search_budget:
        raise ToolError(f"the follow-up search budget for this conversation "
                        f"({s.search_budget}) is used up")
    info = _check_candidate(s, candidate_id)
    plan = s.plan()
    run = s.make_run(s.run_id)
    registry = run.registry.with_adhoc(plan.adhoc_properties)
    if property not in plan.properties():
        raise ToolError(f"'{property}' is not in the plan; properties: "
                        + ", ".join(plan.properties()))
    entry = registry.get(property)
    if not entry.literature:
        raise ToolError(f"'{property}' is not searched in papers (it comes from databases or tools)")
    from ..graph.entities import Resolver
    from ..screen.db_screen import Candidate
    store = EvidenceStore(s.run_dir / "evidence.sqlite")
    try:
        before = {c.id for c in store.claims(candidate_id, property)}
        resolver = Resolver.load(run.config.config_dir)
        lit = run.literature_step(plan, store, resolver, [entry])
        candidate = Candidate(id=candidate_id, name=info.get("name") or candidate_id,
                              key=info.get("formula") or candidate_id,
                              formula=info.get("formula"), elements=info.get("elements", []),
                              origins=info.get("origins", []), mp_id=info.get("mp_id"))
        lit.register([candidate])
        s.searches_used += 1
        limit = max(1, run.config.site.budgets.chat_search_papers)
        more = lit.search_more(candidate, property, [w for w in words if w][:3], limit)
        new = [c for c in store.claims(candidate_id, property) if c.id not in before]
        chains = _rerun_paths(s, run, plan, store, resolver) if new else []
    finally:
        store.close()
    from ..orchestrator.rescore import rescore
    out = rescore(s.run_dir, plan, s.config_dir,
                  f"follow-up search for {candidate_id} {property}: '{more['query']}'",
                  [f"{candidate_id}: {n}" for n in more["notes"]][:20]
                  + [f"A path query now finds a chain about {c['about']} ({c['path']}) [#{c['id']}]"
                     + (f"; caveat: {c['caveat']}" if c["caveat"] else "") for c in chains])
    s.rescore = out.name
    return {"query": more["query"], "papers_read": more["papers"],
            "new_claims": [{"id": c.id, "value": c.value, "unit": c.unit, "tier": c.tier,
                            "verified": c.verified, "quote": (c.snippet or "")[:MAX_SNIPPET]}
                           for c in new],
            "chains_found": chains,
            "rescore": out.name, "link": f"/runs/{s.run_id}/rescores/{out.name}",
            "shortlist_now": [{"id": r["id"], "rank": r["rank"]} for r in s.read("ranking.json")],
            "searches_left": s.search_budget - s.searches_used}


def _rerun_paths(s: Session, run, plan, store, resolver) -> list[dict]:
    """The plan's path queries again, over the evidence now held: a value found by a follow-up
    search may complete a chain. New chains are stored and shown in the rescore's reports;
    they are hypotheses, not new candidates (adding one is a new run)."""
    if not plan.path_queries:
        return []
    from ..literature.multihop import execute
    before = {c.id for c in store.claims() if c.property.startswith("path:")}
    keys = {v.get("key") or k for k, v in s.read("candidates.json").items()}
    starts = sorted(keys | {resolver.resolve(m).key for m in plan.anchors.seed_materials})
    chains, _ = execute(store, plan.path_queries, starts,
                        tuple(t for t in run.config.score_tiers if t != "inferred"), resolver,
                        run.registry.with_adhoc(plan.adhoc_properties))
    added = {c.id: c for c in store.claims() if c.property.startswith("path:")
             and c.id not in before}
    return [{"id": c.id, "about": c.subject, "path": c.conditions.get("path", ""),
             "route": c.conditions.get("route", ""), "caveat": c.conditions.get("caveat", "")}
            for c in added.values()]


def start_new_run(s: Session, request: str) -> dict:
    """Plan a new run. It goes through the same request screen and planner as any request,
    and waits for the scientist to confirm the plan in the app."""
    run = s.make_run(None)
    plan = run.prepare(request)
    status = json.loads((run.ws.dir / "status.json").read_text())
    if plan is None:
        return {"run_id": run.ws.id, "state": status["state"],
                "message": status.get("message", ""), "link": f"/runs/{run.ws.id}"}
    return {"run_id": run.ws.id, "state": status["state"], "link": f"/runs/{run.ws.id}",
            "mode": plan.candidate_mode, "top_n": plan.top_n,
            "criteria": [c.property for c in plan.criteria],
            "next": "The scientist reviews and confirms the plan at the link; nothing runs "
                    "until they do."}


# ---- definitions sent to the model ---------------------------------------------------------
def _schema(props: dict, required: list[str]) -> dict:
    return {"type": "object", "properties": props, "required": required,
            "additionalProperties": False}


TOOLS = [
    {"name": "get_shortlist",
     "description": "The run's ranked shortlist: each candidate's rank, score, coverage, the value "
                    "used for each criterion with its claim ids, and stated-limit verdicts; also "
                    "the plan's criteria and weights. Reflects the latest rescore made in this chat.",
     "input_schema": _schema({}, [])},
    {"name": "get_candidate",
     "description": "One candidate in detail: every property cell with its notes (why values were "
                    "set aside or missing), claims stored per property, and searches that found "
                    "no value.",
     "input_schema": _schema({"candidate_id": {"type": "string"}}, ["candidate_id"])},
    {"name": "get_claims",
     "description": "Claims by id: value, unit, tier, method, conditions, the exact quote and the "
                    "source (title, DOI, whether only the abstract was read).",
     "input_schema": _schema({"claim_ids": {"type": "array", "items": {"type": "integer"}}},
                             ["claim_ids"])},
    {"name": "find_claims",
     "description": "Search the run's evidence store by candidate id, property name and/or words "
                    "in the quote. Includes claims that were not used for the ranking.",
     "input_schema": _schema({"text": {"type": "string"}, "candidate_id": {"type": "string"},
                              "property": {"type": "string"}}, ["text", "candidate_id", "property"])},
    {"name": "propose_plan_change",
     "description": "Draft a change to the plan from a plain-language instruction (weights, limits, "
                    "criteria, number of candidates). Returns a diff and whether saved evidence is "
                    "enough to rescore. Applies nothing.",
     "input_schema": _schema({"instruction": {"type": "string"}}, ["instruction"])},
    {"name": "apply_plan_change",
     "description": "Apply a proposed change by rescoring from saved evidence. Only after the "
                    "scientist has replied to confirm the diff.",
     "input_schema": _schema({"proposal_id": {"type": "string"}}, ["proposal_id"])},
    {"name": "search_more",
     "description": "One more open-access paper search for one candidate and one property, with up "
                    "to 3 extra search words. Papers are read and every value's quote is checked "
                    "like in the run; then the plan's path queries are run again (a new value can "
                    "complete a chain of relations; chains_found lists new ones, as claims to "
                    "cite) and the plan in force is rescored. Costs model calls; limited per "
                    "conversation.",
     "input_schema": _schema({"candidate_id": {"type": "string"}, "property": {"type": "string"},
                              "words": {"type": "array", "items": {"type": "string"}}},
                             ["candidate_id", "property", "words"])},
    {"name": "start_new_run",
     "description": "Plan a new run from a request in plain language (for changes saved evidence "
                    "cannot answer, such as a new material class or new properties). The request "
                    "is screened like any other; the scientist confirms the plan in the app.",
     "input_schema": _schema({"request": {"type": "string"}}, ["request"])},
]
for t in TOOLS:
    t["strict"] = True

HANDLERS = {"get_shortlist": get_shortlist, "get_candidate": get_candidate,
            "get_claims": get_claims, "find_claims": find_claims,
            "propose_plan_change": propose_plan_change, "apply_plan_change": apply_plan_change,
            "search_more": search_more, "start_new_run": start_new_run}


def call(s: Session, name: str, args: dict) -> tuple[str, bool]:
    """(result text, is_error). Every result is also kept for the answer check."""
    handler = HANDLERS.get(name)
    if handler is None:
        return f"unknown tool '{name}'", True
    try:
        # strict schemas require every field; empty strings mean "not given"
        result = handler(s, **{k: v for k, v in args.items()})
        text, error = json.dumps(result, default=str), False
    except ToolError as e:
        text, error = str(e), True
    s.tool_text.append(text)
    return text, error
