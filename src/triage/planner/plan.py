from typing import Literal

from pydantic import BaseModel, Field

from ..registry import AdHocProperty

MaterialClass = Literal["crystalline_inorganic", "polymer", "framework", "molecular",
                        "processed_alloy", "amorphous_or_composite", "mixed", "unspecified"]
Mode = Literal["db_seeded", "literature_seeded", "hybrid", "given"]


class Criterion(BaseModel):
    property: str
    kind: Literal["hard", "soft"]
    op: Literal["<=", ">=", "=="] | None = None     # on a soft criterion: the stated target
    value: float | bool | None = None
    direction: Literal["max", "min"] | None = None
    weight: float | None = None
    unit: str = ""
    required: bool = Field(False, description="The scientist stated this as a must, not a wish")
    basis: Literal["measured", "database"] = Field(
        "measured", description="What the number means: a real-world (measured) value, or a "
        "value already expressed in the database's calculation method")
    at: dict[str, str] = Field(default_factory=dict, description=(
        "Conditions the request states for this property, e.g. {\"temperature\": \"150 C\"}. "
        "Only values measured under them count. Empty when none is stated"))


class Scope(BaseModel):
    """The planner's reading of the material class. Code executes these fields."""
    description: str
    material_class: MaterialClass
    require_elements: list[str] = Field(default_factory=list)
    require_any_elements: list[str] = Field(default_factory=list)
    exclude_elements: list[str] = Field(default_factory=list)
    accepted_toxic_elements: list[str] = Field(
        default_factory=list, description="Blocklisted elements the scientist said are acceptable")
    min_elements: int | None = None
    max_elements: int | None = None
    working_ion: str | None = Field(None, description="Battery electrode searches only, e.g. Li")


class Anchors(BaseModel):
    """Where exploration starts (design note §3). Properties are always an anchor; these are
    filled only when the request states them."""
    family: str | None = Field(None, description="A material family or chemical space, if named")
    function: str | None = Field(None, description="What the material does, if stated")
    form: str | None = Field(None, description="Physical form, if stated (thin film, bulk, fibre)")
    application: str | None = Field(None, description="A named device or use. Never assumed")
    seed_materials: list[str] = Field(default_factory=list,
                                      description="Materials the request asks to resemble or improve on")
    process: str | None = Field(None, description="A stated processing route or limit")

    def stated(self) -> dict[str, str]:
        out = {k: v for k, v in self.model_dump().items() if v and k != "seed_materials"}
        if self.seed_materials:
            out["seed_materials"] = ", ".join(self.seed_materials)
        return out


RelationType = Literal["stabilizes", "dopes", "reacts_with", "precursor_for", "isostructural_with"]
HopType = Literal["stabilizes", "dopes", "reacts_with", "precursor_for", "isostructural_with",
                  "form_of"]


class Hop(BaseModel):
    """One step of a path: `source` --relation--> `target`. Both are variable names.
    form_of links a phase or form ("X [cubic]") to its composition X."""
    source: str
    relation: HopType
    target: str


class PathRequirement(BaseModel):
    """A measured property the material bound to `var` must have (in that phase, if the
    variable is a phase)."""
    var: str
    property: str
    op: Literal["<=", ">=", "=="] | None = None
    value: float | None = None
    reads: str = Field("", description="When the request gives no number but a word for a level "
                       "(\"high-k\", \"wide gap\"): those words, exactly as the request writes "
                       "them, which op and value interpret")


class PathQuery(BaseModel):
    """A multi-hop question over typed relations (design note §5), planned by the model and
    executed by code."""
    description: str
    start: str = Field(description="The variable bound to the candidates, e.g. host")
    hops: list[Hop]
    require: PathRequirement | None = None
    hypothesis: str = Field(description="Name of the material the chain points to, with {var} "
                            "placeholders, e.g. '{dopant}-doped {host}'")
    search: str = Field("", description="A short search phrase for papers stating these relations")


class MaterialRef(BaseModel):
    name: str
    aliases: list[str] = Field(default_factory=list)


class PlanDraft(BaseModel):
    """What the planner model returns. Code validates, routes and re-sorts it."""
    scope: Scope
    candidate_mode: Mode
    anchors: Anchors = Field(default_factory=Anchors)
    given_materials: list[MaterialRef] = Field(default_factory=list)
    suggested_materials: list[MaterialRef] = Field(default_factory=list)
    criteria: list[Criterion]
    adhoc_properties: list[AdHocProperty] = Field(default_factory=list)
    assumptions: list[str]
    unsupported: list[str] = Field(default_factory=list,
                                   description="Parts of the request no listed source can answer")
    clarifying_question: str | None = None
    requested_count: int | None = Field(
        None, description="How many candidates the request asks for, only when it states a "
        "number (e.g. 'top 5', 'ten materials'); otherwise null")
    analyses: list[str] = Field(
        default_factory=list, description="Calculations the request explicitly asks for, made "
        "from gathered values (e.g. a ratio or figure of merit of two properties); usually empty")
    path_queries: list[PathQuery] = Field(
        default_factory=list, description="For requests that need a chain of relations (doping "
        "stabilizes a phase, a precursor deposits a material); empty otherwise")


class ScreeningPlan(PlanDraft):
    top_n: int = 15
    search_context: str = ""     # built by code from the request and the anchors
    sorting_notes: list[str] = Field(default_factory=list)

    def soft(self) -> list[Criterion]:
        return [c for c in self.criteria if c.kind == "soft"]

    def hard(self) -> list[Criterion]:
        return [c for c in self.criteria if c.kind == "hard"]

    def properties(self) -> list[str]:
        return list(dict.fromkeys(c.property for c in self.criteria))

    def stated_conditions(self) -> dict[str, dict[str, str]]:
        """property -> conditions the request states for it (from every criterion on it)."""
        out: dict[str, dict[str, str]] = {}
        for c in self.criteria:
            if c.at:
                out.setdefault(c.property, {}).update(c.at)
        return out
