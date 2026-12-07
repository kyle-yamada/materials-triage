"""The gap check (design note section 4, per-candidate workers, step 3).

After a candidate's structured lookups and first literature search, the model looks at the
cells still missing and decides, per cell, whether one more search with other wording is
worth it or whether to stop. Code builds the query from the material's label, the property's
catalog term and at most three words the model suggests, and reads at most a fixed number of
new papers. The model never sees or proposes values.
"""
import re
from typing import Literal

from pydantic import BaseModel, Field

from ..llm.base import LLM

MAX_WORDS = 3


class GapAction(BaseModel):
    property: str
    action: Literal["search", "stop"]
    words: list[str] = Field(default_factory=list)
    reason: str = ""


class GapPlan(BaseModel):
    actions: list[GapAction]


SYSTEM = """You decide whether one more literature search could find missing property values
for ONE material. For each missing property you get what was already searched.
- action "search": give up to 3 extra search words that papers use for this property or how
  it is measured (another name, an abbreviation, a technique, a sample form). Never material
  names, never numbers or values.
- action "stop": when another search is unlikely to help (for example the property is rarely
  measured for this kind of material, or the searches already covered the usual wording).
Give a one-line reason for each. Answer for every property listed, and only those."""


def clean_words(words: list[str]) -> list[str]:
    """Plain search words only: letters, digits and hyphens, short, no numbers on their own."""
    out = []
    for w in words:
        for token in re.findall(r"[A-Za-z][A-Za-z0-9\-]{1,24}", w):
            if token.lower() not in (x.lower() for x in out):
                out.append(token)
    return out[:MAX_WORDS]


def plan_gaps(llm: LLM, role: str, material: str, cells: list[tuple[str, str, str]]
              ) -> list[GapAction]:
    """cells: (property, definition, what was tried)."""
    lines = [f"- {p}: {d or 'no definition'}; tried: {t}" for p, d, t in cells]
    plan = llm.complete(role, SYSTEM, f"Material: {material}\nMissing properties:\n"
                        + "\n".join(lines), GapPlan)
    wanted = {p for p, _, _ in cells}
    actions = []
    for a in plan.actions:
        if a.property in wanted:
            actions.append(a.model_copy(update={"words": clean_words(a.words)}))
    return actions
