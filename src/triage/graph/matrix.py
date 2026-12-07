"""The evidence matrix: a view of the claim graph, one cell per candidate and property."""
import re
from statistics import median

from pydantic import BaseModel, Field

from ..registry import PropertyEntry, Registry
from .conditions import FORMS, ConditionValues, outside, squash
from .entities import GREEK, PHASES
from .store import Claim, EvidenceStore

_TIER_ORDER = {"measured": 0, "computed": 1, "ml_predicted": 2, "inferred": 3}


class Cell(BaseModel):
    status: str                  # ok | uncertain | varies | missing
    value: float | bool | None = None     # set only when status is ok
    tier: str | None = None
    method: str = ""
    claim_ids: list[int] = Field(default_factory=list)
    set_aside: list[int] = Field(default_factory=list)   # paper claims not used for the value
    notes: list[str] = Field(default_factory=list)
    form_specific: bool = False  # on a form-unspecified candidate: rests only on stated forms
    # Condition-dependent properties only: what this value can be ranked against. Two cells
    # are comparable when they share a basis. None: comparable with any other value.
    bases: list[str] | None = None
    # When the value comes from papers and the candidate also has database values: the cell
    # those alone would give. Ranking may use it to compare like with like (scoring/score.py).
    alternate: "Cell | None" = None
    # Requested conditions the value's sources do not state (they state no other value either):
    # the value is used, labelled "conditions not stated".
    unstated: list[str] = Field(default_factory=list)


NOT_A_CONDITION = ("secondary_source", "reported_as", "needs_check", "material_as_written",
                   "from_run", "matched_by_model")


_NO_VALUES = ConditionValues()


def signature(c: Claim, values: ConditionValues | None = None) -> tuple:
    """The stated conditions of a claim, in a form that can be compared."""
    return tuple(sorted((k, condition_key(v, k, values)) for k, v in c.conditions.items()
                        if k not in NOT_A_CONDITION))


def forms(claims: list[Claim], entry: PropertyEntry,
          values: ConditionValues | None) -> list[str | None]:
    """Each claim's sample form, for a property split by form; [] otherwise."""
    if not entry.split_by_form:
        return []
    methods = {d.method for d in entry.db}
    return [(values or _NO_VALUES).form_of(c, methods) for c in claims]


def comparability(claims: list[Claim], tolerance: float, values: ConditionValues | None = None,
                  sample_forms: list[str | None] = ()) -> tuple[str, str]:
    """(status, why). Values are combined only when nothing suggests they measure different
    things: identical stated conditions, the same sample form, separate passages and agreement
    within tolerance. An unstated condition is not evidence that two values share it."""
    nums = [c.value for c in claims]
    if len(set(nums)) <= 1:
        return "ok", ""
    if len({signature(c, values) for c in claims}) > 1:
        return "varies", "the stated conditions differ"
    if len({f for f in sample_forms if f}) > 1:
        return "varies", "the values come from different sample forms (" + " and ".join(
            sorted({f for f in sample_forms if f})) + ")"
    passages: dict[tuple, set] = {}
    for c in claims:
        if c.agent != "code":
            passages.setdefault((c.source_id, " ".join(c.snippet.split())), set()).add(c.value)
    if any(len(v) > 1 for v in passages.values()):
        return "varies", ("one passage gives several values, so something distinguishes them "
                          "even if it was not extracted")
    if not isinstance(nums[0], bool):
        lo, hi = min(nums), max(nums)
        scale = max(abs(lo), abs(hi))
        if scale > 0 and (hi - lo) / scale > tolerance:
            return "uncertain", "sources disagree and the reason is unknown"
    return "ok", ""


def bases(claims: list[Claim], entry: PropertyEntry, pinned: list[str] | None = None,
          values: ConditionValues | None = None) -> list[str] | None:
    """The ways a value resting on these claims can be compared with another candidate's;
    shared by all the claims, or the value has no basis at all. None: comparable with any.

    Condition-dependent property: same database method, same paper under the same stated
    conditions, or the same values of every `compare_on` condition. Unstated conditions never
    match. Property split by form: the same sample form, film or bulk; a value whose form
    nothing states may be compared with either."""
    if entry.split_by_form and entry.kind != "condition_dependent":
        sets = [{f"form:{f}"} if f else {f"form:{x}" for x in FORMS}
                for f in forms(claims, entry, values)]
        return sorted(set.intersection(*sets)) if sets else []
    if entry.kind != "condition_dependent":
        return None
    # The catalog's comparison conditions; for a property without them (one drafted for this
    # run), the conditions the request pins, such as a temperature.
    keys = entry.compare_on or pinned or []
    # A requested condition outside compare_on must also be stated (any value used here meets
    # it). Unstated conditions never match, so a value that leaves one unstated is compared
    # only within its own source.
    extra = [k for k in pinned or [] if k not in keys]

    def of(c: Claim) -> set[str]:
        if c.agent == "code":
            return {f"database:{c.method}"}
        out = {f"source:{c.source_id}|{signature(c, values)}"}
        stated = {k: condition_key(c.conditions.get(k, ""), k, values) for k in keys}
        stated |= {k: "as requested" if c.conditions.get(k) else "" for k in extra}
        if keys and all(stated.values()):
            out.add("conditions:" + "|".join(f"{k}={v}" for k, v in sorted(stated.items())))
        return out
    common = set.intersection(*(of(c) for c in claims)) if claims else set()
    return sorted(common)


def phases_conflict(stated: str, wanted: str) -> bool:
    """Only labels from the same vocabulary can be compared ('beta' may well be 'monoclinic')."""
    for vocabulary in (set(PHASES), set(GREEK.values())):
        if stated in vocabulary and wanted in vocabulary:
            return stated != wanted
    return False


def _show(c: Claim) -> str:
    value = str(c.value) if isinstance(c.value, bool) else f"{c.value:g}"
    extra = "; ".join(f"{k}={v}" for k, v in c.conditions.items())
    return (f"{value} ({c.tier}, {c.method or 'unstated method'}, claim {c.id}"
            + (f"; {extra}" if extra else "") + ")")


_QUANTITY = re.compile(r"(-?\d+(?:\.\d+)?)\s*(\S*)")
_RANGE = re.compile(r"(-?\d+(?:\.\d+)?)\s*(?:\S*?)\s*(?:-|\u2013|\u2212|to)\s*(-?\d+(?:\.\d+)?)\s*(\S*)")


def condition_key(value, key: str = "", values: ConditionValues | None = None) -> str:
    """A stated condition in a form that compares: temperatures in whole degrees C, so
    '773 K' and '500 °C' are the same; a listed spelling as its kept one ('atomic layer
    deposition' as 'ALD'); anything else without case, spaces or dash variants."""
    text = str(value or "")
    m = _QUANTITY.fullmatch(text.strip())
    if m and (t := _temperature(float(m[1]), m[2], key)) is not None:
        return f"{round(t)}c"
    return values.spelling(key, text) if values else squash(text)


def describe_basis(basis: str) -> str:
    """What the values ranked together share, in words."""
    kind, _, rest = basis.partition(":")
    if kind == "form":
        return {"film": "values from films",
                "bulk": "values from bulk samples or databases"}.get(rest, f"values from {rest} samples")
    if kind == "database":
        return f"database values ({rest})"
    if kind == "source":
        return f"values from one source ({rest.split('|')[0]}) under the same stated conditions"
    if kind == "conditions":
        return "values stating " + ", ".join(p.replace("=", " ") for p in rest.split("|"))
    return basis


def _temperature(number: float, unit: str, key: str = "") -> float | None:
    """Degrees C, when the unit is a temperature. A bare 'C' is Celsius only for a temperature
    condition (or an unnamed one): under 'rate', '0.1C' is a C-rate."""
    if unit.strip().upper() == "C" and key and "temp" not in key.lower():
        return None
    u = unit.replace("\u00b0", "").strip().upper()
    return {"C": number, "K": number - 273.15}.get(u)


def same_condition(want: str, have: str, key: str = "",
                   values: ConditionValues | None = None) -> bool:
    """Whether a stated condition matches the requested one: the same words, a listed spelling
    of them or a listed narrower kind ("thermal ALD" for "ALD"), or the same quantity within 2%
    (temperatures in C or K within 2 degrees)."""
    norm = lambda x: " ".join(str(x).lower().replace("\u00b0", "").split())
    if norm(want) == norm(have):
        return True
    if values and key and (values.spelling(key, want) == values.spelling(key, have)
                           or values.includes(key, want, have)):
        return True
    if r := _RANGE.fullmatch(str(want).replace("\u00b0", "").strip()):
        # a requested range ('500-700 C', '500 to 700 K'): the stated value must fall in it
        b = _QUANTITY.search(str(have))
        if not b:
            return False
        lo, hi, unit = float(r[1]), float(r[2]), r[3]
        t_lo, t_hi, t = (_temperature(lo, unit, key), _temperature(hi, unit, key),
                         _temperature(float(b[1]), b[2], key))
        if None not in (t_lo, t_hi, t):
            return min(t_lo, t_hi) - 2 <= t <= max(t_lo, t_hi) + 2
        if canon_unit(unit) != canon_unit(b[2]):
            return False
        x, span = float(b[1]), 0.02 * max(abs(lo), abs(hi), 1e-12)
        return min(lo, hi) - span <= x <= max(lo, hi) + span
    a, b = _QUANTITY.search(str(want)), _QUANTITY.search(str(have))
    if not a or not b:
        return False
    ta, tb = _temperature(float(a[1]), a[2], key), _temperature(float(b[1]), b[2], key)
    if ta is not None and tb is not None:
        return abs(ta - tb) <= 2
    if canon_unit(a[2]) != canon_unit(b[2]):
        return False
    x, y = float(a[1]), float(b[1])
    return abs(x - y) <= 0.02 * max(abs(x), abs(y), 1e-12)


def canon_unit(u: str) -> str:
    return u.replace("\u00b0", "").strip().lower()


def unmet_conditions(c: Claim, required: dict[str, str],
                     values: ConditionValues | None = None) -> list[str]:
    """Requested conditions this claim states differently."""
    return [f"{key} {want} (claim: {c.conditions[key]})" for key, want in required.items()
            if c.conditions.get(key) and not same_condition(want, c.conditions[key], key, values)]


def unstated_conditions(c: Claim, required: dict[str, str] | None) -> list[str]:
    """Requested conditions this claim does not state at all."""
    return [key for key in required or {} if not c.conditions.get(key)]


def missing_context(c: Claim, entry: PropertyEntry) -> list[str]:
    return [k for k in entry.required_to_replace if not c.conditions.get(k)]


def _unstated_and_large(c: Claim, rule) -> bool:
    """A paper value above the rule's bound whose source does not state the condition at all."""
    return (rule.unstated_above is not None and c.agent != "code" and rule.key not in c.conditions
            and isinstance(c.value, (int, float)) and not isinstance(c.value, bool)
            and float(c.value) > rule.unstated_above)


def held_for_check(c: Claim, entry: PropertyEntry, required: dict | None = None) -> list:
    """The entry's check_when rules a value falls under: shown, not scored, until a person has
    looked (a stated distorting condition, or a huge value with the condition unstated)."""
    return [r for r in entry.check_when if r.key not in (required or {})
            and (outside(c.conditions.get(r.key), r.below, r.above, r.key)
                 or _unstated_and_large(c, r))]


def held_database_value(c: Claim, entry: PropertyEntry) -> str:
    """Why a database value is held for a person, or "" (the catalog's hold_above)."""
    if c.agent != "code" or not isinstance(c.value, (int, float)) or isinstance(c.value, bool):
        return ""
    for d in entry.db:
        if d.method == c.method and d.hold_above is not None and float(c.value) > d.hold_above:
            return f"{c.value:g} from {d.method} is above {d.hold_above:g} ({d.hold_why})"
    return ""


def build_cell(claims: list[Claim], entry: PropertyEntry, phase: str,
               allowed_tiers: list[str], required: dict[str, str] | None = None,
               values: ConditionValues | None = None) -> Cell:
    notes, usable, doubtful = [], [], []
    for c in claims:
        if not c.verified:
            continue
        if required and (unmet := unmet_conditions(c, required, values)):
            doubtful.append(c.id)            # shown, but not measured as the request asks
            notes.append(f"claim {c.id} is not under the requested conditions: "
                         + "; ".join(unmet))
            continue
        if suspect := held_for_check(c, entry, required):
            doubtful.append(c.id)            # shown, not scored: the condition distorts it
            notes.append(f"claim {c.id} needs checking: " + "; ".join(
                f"{r.key} {c.conditions[r.key]} ({r.why})" if r.key in c.conditions else
                f"{c.value:g} with no {r.key} stated ({r.why})" for r in suspect))
            continue
        if why := held_database_value(c, entry):
            doubtful.append(c.id)            # shown, not scored: the method is unreliable here
            notes.append(f"claim {c.id} needs checking: {why}")
            continue
        if c.conditions.get("needs_check"):       # never scored until a person has looked
            doubtful.append(c.id)
            notes.append(f"claim {c.id} needs checking: {c.conditions['needs_check']}")
            continue
        stated = c.conditions.get("phase", "").lower()
        if c.agent != "code" and stated and phase and phases_conflict(stated, phase):
            notes.append(f"claim {c.id} is for the {stated} phase; candidate is {phase}")
            continue
        usable.append(c)
    if not usable:
        return Cell(status="missing", set_aside=doubtful, notes=notes)
    methods = [d.method for d in entry.db]
    database = [c for c in usable if c.agent == "code"]
    # A tier that may count toward the score always outranks one that may not. A paper value
    # missing the context needed to compare it never outranks a database value. Within a tier,
    # a first-hand value outranks a second-hand one, then database methods follow the
    # catalog's order of preference.
    # A value measured as the request asks outranks one whose source does not say how it was
    # measured. A database value states no conditions but is computed, so it is not marked.
    unstated = lambda c: [] if c.agent == "code" else unstated_conditions(c, required)
    rank = lambda c: (c.tier not in allowed_tiers,
                      bool(unstated(c)),
                      bool(database and c.agent != "code" and missing_context(c, entry)),
                      _TIER_ORDER[c.tier],
                      bool(c.conditions.get("secondary_source")),   # first-hand first
                      methods.index(c.method) if c.method in methods else len(methods))
    set_aside: list[Claim] = []
    aside = lambda: doubtful + [c.id for c in set_aside]
    for c in usable:
        if database and c.agent != "code" and (lack := missing_context(c, entry)):
            set_aside.append(c)
            notes.append(f"claim {c.id} does not replace the database value: it does not state "
                         f"{', '.join(lack)}")

    def best(pool: list[Claim]) -> list[Claim]:
        top = min(rank(c) for c in pool)
        return [c for c in pool if rank(c) == top]

    group = best(usable)
    status, why = comparability(group, entry.tolerance, values, forms(group, entry, values))
    if status != "ok" and database and group[0].agent != "code":
        set_aside += [c for c in group if c not in set_aside]
        notes.append(f"paper values are not combined ({why}), so the database value is used")
        group = best(database)
        status, why = comparability(group, entry.tolerance, values, forms(group, entry, values))
    first = group[0]
    notes += [f"also {_show(c)}" for c in usable if c not in group]
    if status != "ok":
        notes += [_show(c) for c in group]
        notes.append(f"not combined: {why}")
        return Cell(status=status, tier=first.tier, method=first.method,
                    claim_ids=[c.id for c in group], set_aside=aside(),
                    notes=notes)
    value = first.value if isinstance(first.value, bool) else median(float(c.value) for c in group)
    if first.tier == "measured" and any("phase" not in c.conditions for c in group):
        notes.append("phase not stated in at least one source")
    missing_keys = sorted({k for c in group for k in unstated(c)})
    if missing_keys:
        notes.append(f"conditions not stated: {', '.join(missing_keys)} (requested "
                     + "; ".join(f"{k} {required[k]}" for k in missing_keys) + ")")
    cell = Cell(status="ok", value=value, tier=first.tier, method=first.method,
                claim_ids=[c.id for c in group], set_aside=aside(), notes=notes,
                bases=bases(group, entry, list(required or {}), values),
                unstated=missing_keys)
    if cell.bases is not None and database and first.agent != "code":
        alternate = build_cell(database, entry, phase, allowed_tiers, required, values)
        cell.alternate = alternate if alternate.status == "ok" else None
    return cell


def build_matrix(store: EvidenceStore, candidates: list, properties: list[str],
                 registry: Registry, allowed_tiers: list[str],
                 required: dict[str, dict[str, str]] | None = None) -> dict[str, dict[str, Cell]]:
    """Claims were attached by form when stored, so a candidate's claims are all its own."""
    out = {}
    for cand in candidates:
        row = {}
        for p in properties:
            claims = store.claims(cand.id, p)
            cell = build_cell(claims, registry.get(p), "", allowed_tiers, (required or {}).get(p),
                              registry.conditions)
            used = [c for c in claims if c.id in cell.claim_ids]
            if cand.unspecified_form and used:
                cell.form_specific = all(c.conditions.get("phase") for c in used)
            row[p] = cell
        out[cand.id] = row
    return out


def database_row(values: list, properties: list[str], registry: Registry,
                 allowed_tiers: list[str]) -> dict[str, Cell]:
    """The same cells for database values that are not yet stored as claims."""
    by_prop: dict[str, list[Claim]] = {}
    for i, v in enumerate(values):
        by_prop.setdefault(v.property, []).append(Claim(
            id=i, subject="", tier="computed", verified=True, **v.model_dump()))
    return {p: build_cell(by_prop.get(p, []), registry.get(p), "", allowed_tiers,
                          values=registry.conditions)
            for p in properties}
