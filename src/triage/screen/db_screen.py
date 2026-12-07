"""Database screen. Code turns the plan's scope and limits into a query; no model browses.

Nothing here names a material class or property: fields come from the registry, limits from the plan.
"""
from typing import Any

from pydantic import BaseModel, Field
from pymatgen.core import Composition

from ..config import Config
from ..graph.entities import Resolved, elements_of, reduced_formula
from ..graph.forms import UNSPECIFIED, Form
from ..graph.store import Claim, EvidenceStore, Source
from ..net.client import NetClient, NetworkError
from ..planner.plan import Criterion, ScreeningPlan
from ..registry import Registry

MP_URLS = {"mp_summary": "https://api.materialsproject.org/materials/summary/",
           "mp_electrodes": "https://api.materialsproject.org/materials/insertion_electrodes/"}
BASE_FIELDS = {"mp_summary": ["material_id", "formula_pretty", "elements", "energy_above_hull",
                              "theoretical", "symmetry", "database_IDs"],
               "mp_electrodes": ["id_discharge", "formula_discharge", "working_ion",
                                 "stability_discharge", "stability_charge"]}
JARVIS_URL = "https://jarvis.nist.gov/optimade/jarvisdft/v1/structures/"
JARVIS_MISSING = -99999
PAGE = 1000
MAX_ENTRIES = 250_000            # a safety stop, above the size of the whole database
ELEMENTS_MAX_CHARS = 60          # MP API limit on the elements and exclude_elements parameters


class ScreenError(RuntimeError):
    pass


class Candidate(BaseModel):
    id: str                       # canonical key, plus the phase when the scientist named one
    name: str
    key: str
    formula: str | None = None
    elements: list[str] = Field(default_factory=list)
    origins: list[str] = Field(default_factory=list)   # database | suggested | found with values in papers | given | ...
    given_phase: str | None = None
    given_spacegroup: int | None = None
    roles: list[str] = Field(default_factory=list)   # from the literature landscape
    exploration: str = ""        # "unexplored", or why it is not labelled so
    mp_id: str | None = None
    jarvis_id: str | None = None
    db_source: str | None = None      # mp_summary | mp_electrodes | jarvis: where `doc` is from
    doc: dict[str, Any] = Field(default_factory=dict)
    jarvis: dict[str, Any] | None = None   # the matching JARVIS entry, when doc is from MP
    spacegroup_number: int = 0
    crystal_system: str = ""
    hull: float | None = None
    in_icsd: bool | None = None
    structure_type: str | None = None   # Materials Project's structure label, when fetched

    @property
    def is_database_form(self) -> bool:
        return self.db_source is not None

    @property
    def db_id(self) -> str | None:
        return self.mp_id or self.jarvis_id

    def entries(self) -> list[tuple[str, dict, str]]:
        """(source, entry, id) for every database entry of this form."""
        out = [(self.db_source, self.doc, str(self.db_id))] if self.db_source else []
        if self.jarvis and self.db_source != "jarvis":
            out.append(("jarvis", self.jarvis, self.jarvis["id"]))
        return out

    @property
    def own_form(self) -> Form:
        return Form(spacegroup=self.given_spacegroup, label=self.given_phase or "")

    @property
    def unspecified_form(self) -> bool:
        """A crystalline composition with no form from the database or the request."""
        return bool(self.formula) and not self.is_database_form and not self.own_form.stated

    @property
    def label(self) -> str:
        if self.is_database_form:
            group = (f"space group {self.spacegroup_number}" if self.spacegroup_number
                     else f"entry {self.db_id}")
            system = f"{self.crystal_system}, " if self.crystal_system else ""
            return f"{self.name} ({system}{group})"
        if self.unspecified_form:
            return f"{self.name} ({UNSPECIFIED})"
        return f"{self.given_phase} {self.formula}" if self.given_phase and self.formula else self.name


def make_candidate(resolved: Resolved, name: str, origin: str,
                   phase: str | None = None) -> Candidate:
    cid = f"{resolved.key} [{phase}]" if phase else resolved.key
    return Candidate(id=cid, name=name, key=resolved.key, formula=resolved.formula,
                     elements=resolved.elements, origins=[origin], given_phase=phase,
                     given_spacegroup=resolved.spacegroup)


def established_form(forms: list[Candidate]) -> Candidate:
    """For a formula named without a form: a synthesis record first, then the lowest energy.
    No property score takes part, and nothing here says a paper means this form."""
    return min(forms, key=lambda c: (c.in_icsd is False,
                                     c.hull if c.hull is not None else 1e9, c.id))


def screen_source(plan: ScreeningPlan, registry: Registry) -> str:
    return source_for(plan.properties(), plan.scope.working_ion, registry)


def source_for(properties: list[str], working_ion: str | None, registry: Registry) -> str:
    wants_electrodes = any(registry.get(p).source("mp_electrodes") for p in properties)
    return "mp_electrodes" if wants_electrodes and working_ion else "mp_summary"


def screened_sources(properties: list[str], working_ion: str | None, registry: Registry,
                     snapshots: tuple[str, ...] = ()) -> list[str]:
    """Every database the screen searches: the Materials Project endpoint, plus each installed
    snapshot. An electrode screen is Materials Project's alone: no snapshot has electrode data."""
    main = source_for(properties, working_ion, registry)
    return [main] + (list(snapshots) if main == "mp_summary" else [])


def screen_ranks(registry: Registry, prop: str, sources: list[str]) -> bool:
    """Whether the preliminary ranking of screened materials can use this property: a field of
    a screened database, or a value code derives from the formula (see db_values). Fields of
    other endpoints and databases are fetched only for shortlisted candidates."""
    e = registry.get(prop)
    return any(e.source(s) for s in sources) or e.derived in ("n_elements", "toxicity_flag")


def toxic_blocklist(plan: ScreeningPlan, config: Config) -> list[str]:
    """The site blocklist always applies. Only elements the scientist explicitly accepted are
    exempt; the plan cannot switch the list off by leaving out a toxicity criterion."""
    return [e for e in config.site.blocklisted_elements
            if e not in plan.scope.accepted_toxic_elements]


def element_violation(elements: list[str], plan: ScreeningPlan, config: Config,
                      complete: bool = True) -> str | None:
    """The scope's element rules, applied to every candidate whatever its source. When the
    elements are only those a name happens to mention (a polymer or composite name, an
    abbreviation), `complete` is False: a mentioned element can break an exclusion, but an
    element not mentioned is not missing, and the count is unknown."""
    if not elements:
        return None
    s, have = plan.scope, set(elements)
    if hit := have & set(s.exclude_elements):
        return f"excluded element {sorted(hit)}"
    if hit := have & set(toxic_blocklist(plan, config)):
        return f"blocklisted element {sorted(hit)}"
    if not complete:
        return None
    if missing := set(s.require_elements) - have:
        return f"lacks required element {sorted(missing)}"
    if s.require_any_elements and not have & set(s.require_any_elements):
        return f"has none of {s.require_any_elements}"
    if s.min_elements and len(have) < s.min_elements:
        return f"fewer than {s.min_elements} elements"
    if s.max_elements and len(have) > s.max_elements:
        return f"more than {s.max_elements} elements"
    return None


def _joined(elements: list[str]) -> str:
    out = ""
    for el in elements:
        nxt = f"{out},{el}" if out else el
        if len(nxt) > ELEMENTS_MAX_CHARS:
            break
        out = nxt
    return out


def _fields(source: str, registry: Registry, props: list[str]) -> str:
    wanted = [registry.get(p).source(source) for p in props]
    extra = [d.field.split(".")[0] for d in wanted if d]
    return ",".join(dict.fromkeys(BASE_FIELDS[source] + extra))


def build_query(plan: ScreeningPlan, registry: Registry, config: Config) -> tuple[str, list[dict]]:
    """(source, parameter sets). Several sets mean their results are combined."""
    source, s = screen_source(plan, registry), plan.scope
    params: dict = {"_fields": _fields(source, registry, plan.properties())}
    if source == "mp_summary":
        params["deprecated"] = "false"
    else:
        params["working_ion"] = s.working_ion
    excluded = list(dict.fromkeys(s.exclude_elements + toxic_blocklist(plan, config)))
    if excluded:
        params["exclude_elements"] = _joined(excluded)    # the rest is filtered in code
    if s.require_elements:
        params["elements"] = _joined(s.require_elements)
    if s.min_elements:
        params["nelements_min"] = s.min_elements
    if s.max_elements:
        params["nelements_max"] = s.max_elements

    def limit(key: str, value: float):
        stricter = min if key.endswith("_max") else max
        params[key] = stricter(params[key], value) if key in params else value

    for c in plan.hard():
        entry = registry.get(c.property)
        if entry.derived == "n_elements":
            limit("nelements_max", int(c.value))
        if isinstance(c.value, bool):
            continue
        d = entry.source(source)
        if d and d.query_min and c.op in (">=", "=="):
            limit(d.query_min, entry.threshold(c.op, c.value, c.basis, d.method))
        if d and d.query_max and c.op in ("<=", "=="):
            limit(d.query_max, c.value)
    if s.require_any_elements and source == "mp_summary":
        return source, [{**params, "elements": _joined(
            list(dict.fromkeys(s.require_elements + [el])))} for el in s.require_any_elements]
    return source, [params]


def _fetch_one(net: NetClient, source: str, params: dict, api_key: str) -> list[dict]:
    """Every matching entry. A screen never keeps part of a result."""
    docs: list[dict] = []
    for page in range(MAX_ENTRIES // PAGE):
        r = net.get(MP_URLS[source], {**params, "_limit": PAGE, "_skip": page * PAGE},
                    headers={"X-API-KEY": api_key})
        if r.status != 200:
            raise ScreenError(f"Materials Project returned HTTP {r.status}: {r.text[:300]}")
        body = r.json()
        docs += body["data"]
        total = (body.get("meta") or {}).get("total_doc")
        if len(body["data"]) < PAGE:
            if total and len(docs) < total:
                raise ScreenError(f"Materials Project returned {len(docs)} of {total} entries")
            return docs
    raise ScreenError(f"the query matched more than {MAX_ENTRIES} entries")


def fetch(net: NetClient, source: str, queries: list[dict], api_key: str) -> list[dict]:
    docs: dict[str, dict] = {}
    for params in queries:
        for d in _fetch_one(net, source, params, api_key):
            docs[str(d.get("material_id") or f"{d.get('id_discharge')}|{d.get('formula_discharge')}")] = d
    return list(docs.values())


def value_of(doc: dict, field: str):
    for part in field.split("."):
        doc = doc.get(part) if isinstance(doc, dict) else None
    return doc


def meets(value, op: str, limit) -> bool:
    if op == "==":
        return value == limit if isinstance(limit, bool) else abs(value - limit) < 1e-9
    return value >= limit if op == ">=" else value <= limit


SOURCE_NAMES = {"mp_summary": "Materials Project", "mp_electrodes": "Materials Project",
                "jarvis": "JARVIS"}


def source_value(doc: dict, prop: str, source: str, registry: Registry):
    """(value, field description): the first of the source's fields for this property that has
    a value, in the catalog's order of preference; (None, first field) when none has."""
    fields = [d for d in registry.get(prop).db if d.source == source]
    for d in fields:
        v = value_of(doc, d.field)
        if v is not None:
            return v, d
    return None, (fields[0] if fields else None)


def db_limit_violation(doc: dict, source: str, plan: ScreeningPlan, registry: Registry
                       ) -> str | None:
    """Hard limits checked in code against the database's own values: each database is held
    to the limit on its own numbers, never on another's."""
    for c in plan.hard():
        v, d = source_value(doc, c.property, source, registry)
        if d is None:
            if source in SNAPSHOT_SOURCES and not registry.get(c.property).derived:
                return f"{SOURCE_NAMES[source]} has no field for {c.property}, so the limit cannot be checked"
            continue
        if v is None:
            return f"no {SOURCE_NAMES[source]} value for {c.property}"
        used = registry.get(c.property).threshold(c.op, c.value, c.basis, d.method)
        if not meets(v, c.op, used):
            return f"{c.property} {v:g} fails {c.op} {used:g}" if not isinstance(v, bool) \
                else f"{c.property} is {v}"
    return None


def _database_formula(formula: str | None) -> str | None:
    """Database formulas are trusted, so nested brackets are parsed rather than rejected."""
    try:
        return Composition(formula).reduced_formula if formula else None
    except (ValueError, KeyError):
        return None


def parse_doc(doc: dict, source: str) -> Candidate | None:
    if source == "jarvis":           # a snapshot row (snapshots.py): already parsed
        return Candidate(
            id=doc["formula"], name=doc["name"], key=doc["formula"], formula=doc["formula"],
            elements=doc["elements"], origins=["database"], db_source=source, doc=doc,
            jarvis_id=doc["id"], hull=doc["hull"], spacegroup_number=doc["spg"],
            crystal_system=doc["crys"], in_icsd=doc["icsd"])
    formula = doc.get("formula_pretty") or doc.get("formula_discharge")
    key = reduced_formula(formula or "") or _database_formula(formula)
    if key is None:
        return None
    sym = doc.get("symmetry") or {}
    hull = doc.get("energy_above_hull", doc.get("stability_discharge"))
    icsd = (doc.get("database_IDs") or {}).get("icsd") if source == "mp_summary" else None
    return Candidate(
        id=key, name=formula, key=key, formula=key, elements=elements_of(key),
        origins=["database"], db_source=source, doc=doc,
        mp_id=str(doc.get("material_id") or doc.get("id_discharge")), hull=hull,
        spacegroup_number=sym.get("number") or 0,
        crystal_system=str(sym.get("crystal_system") or "").lower(),
        in_icsd=bool(icsd) if source == "mp_summary" else None)


def to_candidates(docs: list[dict], source: str, plan: ScreeningPlan, registry: Registry,
                  config: Config) -> tuple[list[Candidate], list[dict]]:
    """Apply element and limit rules in full. Entries are duplicates only when composition AND
    space group both match; the lowest-energy one is kept. Unknown space groups stay distinct."""
    cuts: list[dict] = []
    best: dict[str, Candidate] = {}
    parsed = []
    for d in docs:
        c = parse_doc(d, source)
        if c:
            parsed.append(c)
        else:
            cuts.append({"id": str(d.get("formula_pretty") or d.get("formula_discharge")),
                         "mp_id": str(d.get("material_id") or d.get("id_discharge")),
                         "reason": "formula could not be parsed"})
    for c in sorted(parsed, key=lambda c: (c.hull if c.hull is not None else 1e9, c.db_id)):
        reason = (element_violation(c.elements, plan, config) or count_violation(c.elements, plan)
                  or db_limit_violation(c.doc, source, plan, registry))
        form = (c.key, c.spacegroup_number or c.db_id)
        if reason is None and form in best:
            reason = "higher-energy duplicate of the same composition and space group"
        if reason:
            cuts.append({"id": c.id, "mp_id": c.db_id, "reason": reason})
        else:
            best[form] = c
    return name_forms(list(best.values())), cuts


def count_violation(elements: list[str], plan: ScreeningPlan) -> str | None:
    """A hard limit on the element count, which the Materials Project query applies itself."""
    for c in plan.hard():
        if c.property == "n_elements" and not isinstance(c.value, bool) and elements \
                and not meets(len(elements), c.op, c.value):
            return f"n_elements {len(elements)} fails {c.op} {c.value:g}"
    return None


SNAPSHOT_SOURCES = ("jarvis",)


def snapshot_screen(snapshot, plan: ScreeningPlan, registry: Registry, config: Config
                    ) -> tuple[list[Candidate], list[dict], int]:
    """The same screen on a local snapshot: (candidates, cuts, entries matched). Entries that
    fail the element rules or a limit are left out unlisted, as the Materials Project query
    leaves them out on its server; only duplicates are cut in the open."""
    source = snapshot.spec.id
    matched = [r for r in snapshot.rows
               if not element_violation(r["elements"], plan, config)
               and not count_violation(r["elements"], plan)
               and not db_limit_violation(r, source, plan, registry)]
    found, cuts = to_candidates(matched, source, plan, registry, config)
    return found, cuts, len(matched)


def merge_screens(mp: list[Candidate], other: list[Candidate], snapshot) -> list[Candidate]:
    """One candidate per form (composition and space group) across databases. A form both
    databases hold keeps the Materials Project entry and carries the snapshot's values too; a
    form only the snapshot holds joins on its own. Materials Project forms that no passing
    snapshot entry matched still carry the snapshot's values for that form, if it has any."""
    by_form = {(c.key, c.spacegroup_number): c for c in mp if c.spacegroup_number}
    out = list(mp)
    for c in other:
        if (twin := by_form.get((c.key, c.spacegroup_number))) is not None:
            twin.jarvis = c.doc
        else:
            out.append(c)
    for c in mp:
        if c.jarvis is None and c.spacegroup_number:
            c.jarvis = snapshot.match(c.key, c.spacegroup_number)
    for c in out:
        c.id = c.key
    return name_forms(out)


def name_forms(candidates: list[Candidate]) -> list[Candidate]:
    """One id per form: the formula alone when only one form of it is in the pool."""
    count: dict[str, int] = {}
    for c in candidates:
        count[c.key] = count.get(c.key, 0) + 1
    for c in candidates:
        if count[c.key] > 1:
            c.id = f"{c.key} [{'#' + str(c.spacegroup_number) if c.spacegroup_number else c.db_id}]"
    return candidates


def lookup(net: NetClient, formula: str, plan: ScreeningPlan, registry: Registry,
           api_key: str) -> list[Candidate]:
    """Database entries for one named material: not a screen, no limits applied."""
    docs = fetch(net, "mp_summary", [{
        "formula": formula, "deprecated": "false",
        "_fields": _fields("mp_summary", registry, plan.properties())}], api_key)
    found = [c for c in (parse_doc(d, "mp_summary") for d in docs) if c]
    return sorted(found, key=lambda c: (c.hull if c.hull is not None else 1e9, c.mp_id))


class DbValue(BaseModel):
    property: str
    value: float | bool
    unit: str
    method: str
    source_id: str
    conditions: dict[str, str] = Field(default_factory=dict)


def db_values(c: Candidate, props: list[str], registry: Registry, config: Config) -> list[DbValue]:
    """What code and the database entry say about a candidate. Used both to rank the whole pool
    in memory and to record claims for the candidates that go further."""
    out: list[DbValue] = []
    phase = {"phase": c.crystal_system} if c.crystal_system else {}
    for prop in props:
        entry = registry.get(prop)
        if entry.derived == "n_elements" and c.elements:
            out.append(DbValue(property=prop, value=len(c.elements), unit="", method="composition",
                               source_id="derived:composition"))
        if entry.derived == "toxicity_flag" and c.elements:
            out.append(DbValue(
                property=prop, value=bool(set(c.elements) & set(config.site.blocklisted_elements)),
                unit="", method="element list", source_id="static:element_blocklist"))
        for source, doc, eid in c.entries():
            # Every method a database gives, each its own value: the cell prefers by method.
            for d in (x for x in entry.db if x.source == source):
                v = value_of(doc, d.field)
                if isinstance(v, (int, float, bool)):
                    out.append(DbValue(
                        property=prop, value=abs(v) if d.magnitude and not isinstance(v, bool)
                        else v, unit=entry.unit, method=d.method, conditions=phase,
                        source_id=f"{'jarvis' if source == 'jarvis' else 'mp'}:{eid}"))
    return out


def record_claims(store: EvidenceStore, c: Candidate, props: list[str], registry: Registry,
                  config: Config) -> None:
    store.add_entity(c.id, "material", c.name, c.mp_id)
    for v in db_values(c, props, registry, config):
        if v.source_id.startswith("mp:"):
            source = Source(id=v.source_id, kind="database", title=f"Materials Project {c.mp_id}",
                            url=f"https://next-gen.materialsproject.org/materials/{c.mp_id}")
        elif v.source_id.startswith("jarvis:"):
            jid = v.source_id.removeprefix("jarvis:")
            source = Source(id=v.source_id, kind="database", title=f"JARVIS-DFT {jid}",
                            url="https://jarvis.nist.gov/jarvisdft")
        elif v.source_id == "derived:composition":
            source = Source(id=v.source_id, kind="derived", title="Composition")
        else:
            source = Source(id=v.source_id, kind="static", title="Site element blocklist: "
                            + "; ".join(config.site.toxicity_sources))
        store.add_source(source)
        store.add_claim(Claim(subject=c.id, tier="computed", verified=True, **v.model_dump()))


def add_jarvis(store: EvidenceStore, net: NetClient, c: Candidate, props: list[str],
               registry: Registry) -> str | None:
    """JARVIS values for the same formula (and space group when known). Returns a note."""
    wanted = [(p, registry.get(p).source("jarvis")) for p in props]
    wanted = [(p, d) for p, d in wanted if d]
    group = c.spacegroup_number or c.given_spacegroup
    if not wanted or not c.formula:
        return None
    if not group:                       # values are never taken from an unidentified form
        return "no JARVIS values applied: the crystal form is not identified by a space group"
    try:
        r = net.get(JARVIS_URL, {"filter": f'chemical_formula_reduced="{c.formula}"',
                                 "page_limit": 50})
        if r.status != 200:
            return f"JARVIS HTTP {r.status}"
        rows = r.json()["data"]
    except (NetworkError, KeyError, ValueError) as e:
        return f"JARVIS lookup failed: {e}"
    missing = []
    for prop, d in wanted:
        matches = []
        for row in rows:
            a = row["attributes"]
            v = a.get(d.field)
            same = str(a.get("_jarvis_spg_number")) == str(group)
            if same and isinstance(v, (int, float)) and v != JARVIS_MISSING:
                hull = a.get("_jarvis_ehull")
                matches.append((hull if isinstance(hull, (int, float)) else 1e9, row["id"], v))
        if not matches:
            missing.append(prop)
            continue
        _, jid, v = min(matches)
        store.add_source(Source(id=f"jarvis:{jid}", kind="database", title=f"JARVIS-DFT {jid}",
                                url="https://jarvis.nist.gov/jarvisdft"))
        store.add_claim(Claim(
            subject=c.id, property=prop, value=abs(v) if d.magnitude else v,
            unit=registry.get(prop).unit, tier="computed", method=d.method,
            source_id=f"jarvis:{jid}", verified=True,
            conditions={"phase": c.crystal_system} if c.crystal_system else {}))
    return f"no JARVIS value for {', '.join(missing)}" if missing else None


def nearest_misses(net: NetClient, source: str, queries: list[dict], plan: ScreeningPlan,
                   registry: Registry, config: Config, api_key: str, keep: int = 5) -> list[str]:
    """When nothing passes: drop one limit at a time and show what comes closest."""
    lines = []
    for c in plan.hard():
        d = registry.get(c.property).source(source)
        if not d or isinstance(c.value, bool):
            continue
        loose = plan.model_copy(update={"criteria": [x for x in plan.criteria if x is not c]})
        relaxed = [{k: v for k, v in q.items() if k not in (d.query_min, d.query_max)}
                   for q in queries]
        docs = fetch(net, source, relaxed, api_key)
        found, _ = to_candidates(docs, source, loose, registry, config)
        near = sorted((abs(value_of(x.doc, d.field) - c.value), x.id, value_of(x.doc, d.field))
                      for x in found if value_of(x.doc, d.field) is not None)[:keep]
        shown = "; ".join(f"{i} ({v:.3g})" for _, i, v in near) or "nothing"
        lines.append(f"Without '{c.property} {c.op} {c.value:g}': {len(found)} materials pass the "
                     f"other limits. Closest on this limit: {shown}.")
    return lines
