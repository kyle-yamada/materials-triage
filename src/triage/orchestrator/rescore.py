"""Rescoring a finished run after a plan edit, from its saved evidence only (design note §7):
no network, no model. The shortlist and the evidence are the original run's; candidates the
original run removed are not reconsidered."""
import json
from pathlib import Path
from types import SimpleNamespace

import yaml

from .. import config as config_mod
from ..graph.matrix import build_matrix
from ..graph.store import EvidenceStore
from ..planner.plan import ScreeningPlan
from ..registry import Registry
from ..reports.render import environment
from ..scoring import limits
from ..scoring import pareto as pareto_mod
from ..scoring.score import score
from .pool import SEED_REF

TEMPLATES = Path(__file__).parents[1] / "reports" / "templates"


def rescore(run_dir: Path, plan: ScreeningPlan, config_dir: Path, diff: str,
            notes: list[str]) -> Path:
    run_dir = Path(run_dir)
    snapshot = json.loads((run_dir / "config.json").read_text())
    cfg = config_mod.Config(**{**snapshot, "config_dir": config_dir})
    registry = Registry.load(cfg.config_dir, cfg.deployment.registry_files).with_adhoc(
        plan.adhoc_properties).with_conditions({p: list(a) for p, a in plan.stated_conditions().items()})
    shown = json.loads((run_dir / "candidates.json").read_text())
    candidates = [SimpleNamespace(id=cid, unspecified_form=c.get("unspecified_form", False))
                  for cid, c in shown.items()]
    store = EvidenceStore(run_dir / "evidence.sqlite")
    props = plan.properties()
    matrix = build_matrix(store, candidates, props, registry, cfg.score_tiers,
                          plan.stated_conditions())
    removed = []
    if plan.candidate_mode != "given":
        for c in candidates:
            if SEED_REF in shown[c.id].get("origins", []):
                continue
            if misses := limits.failed_requirements(matrix[c.id], plan, cfg.score_tiers, registry):
                removed.append({"id": c.id, "misses": misses})
                del matrix[c.id]
    ranking = score(matrix, plan, cfg.score_tiers, cfg.missing_policy)
    output = pareto_mod.choose_output(cfg.output, ranking, cfg.pareto_spread)
    front = pareto_mod.pareto_set(matrix, ranking, plan, cfg.score_tiers)
    checks = limits.table(matrix, plan, cfg.score_tiers, registry)
    claims = {c.id: c for c in store.claims()}
    store.close()

    base = run_dir / "rescores"
    base.mkdir(exist_ok=True)
    out = base / f"{len(list(base.iterdir())) + 1:02d}"
    out.mkdir()
    (out / "plan.yaml").write_text(yaml.safe_dump(plan.model_dump(mode="json"), sort_keys=False))
    (out / "diff.txt").write_text(diff + "\n")
    (out / "ranking.json").write_text(json.dumps([s.model_dump() for s in ranking], indent=1))
    (out / "matrix.json").write_text(json.dumps(
        {k: {p: c.model_dump() for p, c in row.items()} for k, row in matrix.items()}, indent=1))
    env = environment([cfg.config_dir / "templates", TEMPLATES], cfg.deployment.glossary)
    (out / "report_pi.md").write_text(env.get_template("rescore.md.j2").render(
        request=json.loads((run_dir / "request.json").read_text())["request"],
        run_id=run_dir.name, plan=plan, ranking=ranking, matrix=matrix, checks=checks,
        removed=removed, diff=diff, notes=notes, candidates=shown, claims=claims,
        output=output, pareto=front,
        ranked=[s for s in ranking if s.rank], unranked=[s for s in ranking if not s.rank]))
    return out


def edit_run(run, instruction: str, apply: bool) -> tuple[object, str]:
    """Edit a run's plan in plain language. Before the run: the edited plan replaces the
    reviewed one. After it: a rescore from saved evidence when that is enough; otherwise the
    edit is shown with the reasons a new run is needed. Returns (EditResult, message)."""
    from ..planner.edit import edit_plan
    from ..screen.snapshots import installed
    plan = run.load_plan()
    registry = run.registry.with_adhoc(plan.adhoc_properties)
    request = run.ws.read_json("request.json")["request"]
    result = edit_plan(run.llm, plan, registry, instruction, request,
                       run.config.site.budgets.max_candidates, installed(run.config))
    state = run.ws.read_json("status.json")["state"]
    if not apply:
        return result, "not applied"
    if state == "awaiting_review":
        run.save_plan(result.plan)
        return result, "the reviewed plan was replaced; confirm it to run"
    if state != "done":
        return result, f"not applied: the run is {state}"
    if not result.rescorable:
        return result, "not applied: a new run is needed (" + "; ".join(result.reasons) + ")"
    out = rescore(run.ws.dir, result.plan, run.config.config_dir, result.diff, result.notes)
    return result, f"rescored: {out / 'report_pi.md'}"
