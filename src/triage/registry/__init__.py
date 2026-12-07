"""Property registry: catalog entries loaded from data, plus ad hoc entries drafted per run."""
import re
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

from ..graph.conditions import ConditionValues


class DbSource(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source: Literal["mp_summary", "mp_electrodes", "jarvis"]
    field: str
    method: str
    query_min: str | None = None
    query_max: str | None = None
    magnitude: bool = False        # store the absolute value (signed quantities)
    # For a method that runs low: a measured minimum X is filtered as X * this factor.
    measured_min_factor: float | None = None
    # A value above this is shown but not scored until a person has looked: the method is known
    # to blow up there (DFPT's ionic term near a soft phonon mode).
    hold_above: float | None = None
    hold_why: str = ""


# What kind of quantity a property is. It decides where values are usually found and whether
# values from different sources can be ranked against each other.
#   computed            from a structure by calculation (databases)
#   formula_calculable  from the composition alone (physics tables)
#   measured_intrinsic  a property of the material itself, measured
#   engineering_grade   a property of a commercial or processed grade (datasheets)
#   condition_dependent depends on the device, film, process or test protocol; values from
#                       different sources are not comparable unless their conditions match
Kind = Literal["computed", "formula_calculable", "measured_intrinsic", "engineering_grade",
               "condition_dependent"]


class CheckWhen(BaseModel):
    """A stated condition under which a paper value is shown but not scored until a person has
    looked, because it is known to distort the property (graph/matrix.py, build_cell)."""
    model_config = ConfigDict(extra="forbid")
    key: str
    below: str | None = None      # a quantity, such as "1 kHz"
    above: str | None = None      # such as "100 C"
    # A value above this, from a source that does not state the condition at all: the rule
    # cannot be checked, and a value this large usually means the condition distorted it.
    unstated_above: float | None = None
    why: str


class PropertyEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    synonyms: list[str] = Field(default_factory=list)
    unit: str = ""
    definition: str = ""
    coverage: Literal["near_universal", "sparse", "literature_only"]
    db: list[DbSource] = Field(default_factory=list)
    derived: Literal["n_elements", "toxicity_flag", "literature_support"] | None = None
    tool: Literal["lattice_mismatch"] | None = None    # computed by a registered analysis tool
    literature: bool = False                       # readers may extract it
    conditions: list[str] = Field(default_factory=list)
    separate_by: list[str] = Field(default_factory=lambda: ["direction"])
    valid_range: tuple[float, float] | None = None
    tolerance: float = 0.25                        # relative spread before "uncertain"
    caveats: list[str] = Field(default_factory=list)
    # A paper value may take the place of a database value only if it states all of these.
    required_to_replace: list[str] = Field(default_factory=list)
    planner_hint: str = ""                          # shown to the planner only
    adhoc: bool = False
    kind: Kind | None = None
    # condition_dependent only: paper values from different sources rank against each other
    # only when both state all of these conditions and they match. Empty: same source only.
    compare_on: list[str] = Field(default_factory=list)
    # measured_intrinsic only: values from films and from bulk samples (database values are
    # bulk crystals) are never ranked against each other; see graph/conditions.py.
    split_by_form: bool = False
    check_when: list[CheckWhen] = Field(default_factory=list)
    # Most candidates share the best value (hull distance 0), so as a ranked criterion it ties
    # them and leaves the choice to tie-breaks: kept as a limit, ranked lightly (planner.py).
    ties_at_best: bool = False
    collections: list[str] = Field(default_factory=list)   # curated collection ids (collections.yaml)

    def source(self, name: str) -> DbSource | None:
        return next((d for d in self.db if d.source == name), None)

    def threshold(self, op: str, value, basis: str, method: str):
        """The number to compare a value from `method` with."""
        d = next((x for x in self.db if x.method == method), None)
        if (d and d.measured_min_factor and basis == "measured" and op == ">="
                and not isinstance(value, bool)):
            return value * d.measured_min_factor
        return value


class AdHocProperty(BaseModel):
    """What the planner drafts for a property the catalog does not know."""
    name: str
    definition: str
    unit: str
    synonyms: list[str]
    valid_min: float | None = None
    valid_max: float | None = None
    condition_keys: list[str] = Field(default_factory=list)
    kind: Kind = "condition_dependent"


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")[:60]


class Registry:
    def __init__(self, entries: list[PropertyEntry], conditions: ConditionValues | None = None):
        self.entries = {e.name: e for e in entries}
        self.conditions = conditions or ConditionValues()     # how condition values are written

    @classmethod
    def load(cls, config_dir: Path, files: list[str]) -> "Registry":
        entries = []
        for f in files:
            data = yaml.safe_load((Path(config_dir) / f).read_text())
            entries += [PropertyEntry(**p) for p in data["properties"]]
        return cls(entries, ConditionValues.load(config_dir))

    def with_adhoc(self, drafts: list[AdHocProperty]) -> "Registry":
        """A copy with this run's ad hoc entries. They never override catalog entries."""
        extra = {}
        for d in drafts:
            name = slug(d.name)
            if not name or name in self.entries:
                continue
            rng = ((d.valid_min if d.valid_min is not None else float("-inf"),
                    d.valid_max if d.valid_max is not None else float("inf"))
                   if (d.valid_min is not None or d.valid_max is not None) else None)
            extra[name] = PropertyEntry(
                name=name, definition=d.definition, unit=d.unit, synonyms=d.synonyms,
                coverage="literature_only", literature=True, adhoc=True, valid_range=rng,
                conditions=[slug(k) for k in d.condition_keys], kind=d.kind)
        return Registry([*self.entries.values(), *extra.values()], self.conditions)

    def with_conditions(self, extra: dict[str, list[str]]) -> "Registry":
        """A copy in which each property also lists the given condition keys, so readers
        extract the conditions a request states for it."""
        entries = []
        for e in self.entries.values():
            add = [k for k in extra.get(e.name, []) if k not in e.conditions]
            entries.append(e.model_copy(update={"conditions": [*e.conditions, *add]}) if add else e)
        return Registry(entries, self.conditions)

    def get(self, name: str) -> PropertyEntry:
        return self.entries[name]

    def __contains__(self, name: str) -> bool:
        return name in self.entries
