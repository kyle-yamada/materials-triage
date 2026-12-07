"""Entity resolution: formulas, polymorph labels and named materials.

Polymorphs stay separate. Doped, alloyed and composite names never merge with a host.
A name with no formula and no synonym stays a named entity; no formula is ever guessed.
"""
import re
import unicodedata
from pathlib import Path

import yaml
from pydantic import BaseModel
from pymatgen.core import Composition, Element

CRYSTAL_SYSTEMS = ("monoclinic", "tetragonal", "cubic", "orthorhombic", "rhombohedral",
                   "hexagonal", "trigonal", "triclinic")
PHASES = CRYSTAL_SYSTEMS + ("amorphous",)
_PREFIX = {"m": "monoclinic", "t": "tetragonal", "c": "cubic", "o": "orthorhombic",
           "a": "amorphous", "h": "hexagonal"}
GREEK = {"α": "alpha", "β": "beta", "γ": "gamma", "δ": "delta", "ε": "epsilon", "κ": "kappa"}
# Words and symbols that mark something other than the plain compound.
_VARIANT = re.compile(r"dop(?:ed|ant)|alloy|composite|laminate|nanolaminate|bilayer|superlattice|"
                      r"substitut|modified|coated|@|/|:|\+")
_ELEMENT_NAMES = {e.long_name.lower(): e.symbol for e in Element}
_ELEMENT_NAMES.update({"aluminium": "Al", "caesium": "Cs", "sulphur": "S"})
_FORMULA = re.compile(r"(?:[A-Z][a-z]?(?:\d+(?:\.\d+)?)?|\((?:[A-Z][a-z]?(?:\d+(?:\.\d+)?)?)+\)(?:\d+(?:\.\d+)?)?)+")


class Resolved(BaseModel):
    key: str                      # canonical id: reduced formula, or a normalised name
    kind: str                     # formula | variant | named
    formula: str | None = None
    elements: list[str] = []
    phase: str | None = None
    spacegroup: int | None = None  # only when a name or label identifies the form
    possible: str | None = None    # for a ratio name: the composition IF the ratio is molar


# "5:5 HfO2-ZrO2" (or with "/"): what the ratio counts is not part of the name.
_RATIO = re.compile(r"^(\d+(?:\.\d+)?)\s*:\s*(\d+(?:\.\d+)?)\s+([A-Z][A-Za-z0-9]*)\s*[-/\u2013:]\s*([A-Z][A-Za-z0-9]*)$")


def mixed_composition(a: float, b: float, x: str, y: str) -> str | None:
    """The composition of a:b parts of two compounds, taken as a molar ratio."""
    fx, fy = reduced_formula(x), reduced_formula(y)
    if not fx or not fy or a + b <= 0:
        return None
    mix = Composition(fx) * (a / (a + b)) + Composition(fy) * (b / (a + b))
    return mix.reduced_formula


def cation_count(formula: str) -> float:
    comp = Composition(formula)
    return sum(n for el, n in comp.items() if el.symbol not in ("O", "N", "S", "F", "Cl"))


def reduced_formula(text: str) -> str | None:
    if not _FORMULA.fullmatch(text):
        return None
    # Capitals only, no counts: 'PPS', 'PEEK', 'CNT', 'PP' are abbreviations, not formulas.
    # Two different capitals ('BN', 'CO') and a few common compounds are formulas.
    if re.fullmatch(r"[A-Z]+", text) and (len(set(text)) < len(text) or len(text) >= 3) \
            and text not in ("KOH", "KCN", "HCN"):
        return None
    # No counts, but a noble gas or a hydrogen isotope (D, T): 'ArPTU' is aromatic polythiourea.
    if text.isalpha() and len(parts := re.findall(r"[A-Z][a-z]?", text)) > 1 \
            and set(parts) & {"He", "Ne", "Ar", "Kr", "Xe", "Rn", "D", "T"}:
        return None
    try:
        formula = Composition(text, strict=True).reduced_formula
    except (ValueError, KeyError):
        return None
    # pymatgen writes a count of 1 when other counts are fractional ('Li1Mn1.5Ni0.5O4');
    # papers never do, and searches for that spelling find nothing.
    return re.sub(r"([A-Z][a-z]?)1(?![\d.])", r"\1", formula)


def search_formula(formula: str, written: str | None = None) -> str:
    """How papers write a formula: the spelling given (by the scientist, a paper or the
    database) when it is the same composition, else the formula without grouped ions
    ('Li10GeP2S12', not 'Li10Ge(PS6)2')."""
    if written and reduced_formula(" ".join(_clean(written).split())) == formula \
            and re.fullmatch(r"[A-Za-z0-9.()]+", written.strip()):
        return written.strip()
    if "(" not in formula:
        return formula
    comp = Composition(formula).reduced_composition
    return re.sub(r"([A-Z][a-z]?)1(?![\d.])", r"\1", comp.formula.replace(" ", ""))


def _formula_spellings(s: str) -> list[str]:
    """The name as written, then without what papers add to a formula: a trailing
    abbreviation ('La0.9Sr0.1Ga0.8Mg0.2O3 (LSGM)') and an oxygen-deficiency term
    ('Ce0.9Gd0.1O2−δ', 'O3-x'). The nominal formula is kept."""
    out = [s]
    t = re.sub(r"\s*\([A-Za-z0-9\- ]{2,15}\)\s*$", "", s)
    t = re.sub(r"(?<=[\d\s])\s*[-\u2212\u2013+\u00b1]\s*[\u03b4\u0394dxyz]\s*$", "", t)
    # 'P(VDF-TrFE)' is a polymer written poly(...), not phosphorus.
    poly = re.match(r"P\s*\(\s*[A-Z]", s)
    if t and t != s and not poly:
        out.append(t)
    return out


def elements_of(formula: str) -> list[str]:
    return sorted(e.symbol for e in Composition(formula).elements)


def valid_elements(symbols: list[str]) -> list[str]:
    return [s for s in dict.fromkeys(symbols) if Element.is_valid_symbol(s)]


def _clean(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).split())


# Space-group ranges of the seven crystal systems (International Tables numbering).
CRYSTAL_SYSTEMS = {"triclinic": (1, 2), "monoclinic": (3, 15), "orthorhombic": (16, 74),
                   "tetragonal": (75, 142), "trigonal": (143, 167), "rhombohedral": (143, 167),
                   "hexagonal": (168, 194), "cubic": (195, 230)}


class Resolver:
    def __init__(self, formulas: dict[str, str] | None = None,
                 named: dict[str, list[str]] | None = None, generic: list[str] | None = None,
                 forms: list[dict] | None = None):
        self.form_names: dict[str, tuple[str, str, int]] = {}    # name -> formula, label, group
        self.form_labels: dict[tuple[str, str], int] = {}
        for entry in forms or []:
            formula = reduced_formula(entry["formula"])
            self.form_labels[(formula, entry["label"])] = entry["spacegroup"]
            for name in entry.get("names", []):
                self.form_names[name.lower()] = (formula, entry["label"], entry["spacegroup"])
        self.spellings: dict[str, str] = {}     # word spelling -> one chosen spelling
        self.generic = {w.lower() for w in generic or []}
        self.formulas = {k.lower(): v for k, v in (formulas or {}).items()}
        self.named: dict[str, str] = {}
        self.cased: dict[str, str] = {}             # short abbreviations are case-sensitive
        for canonical, aliases in (named or {}).items():
            self.add_named(canonical, aliases)

    @classmethod
    def load(cls, config_dir: Path) -> "Resolver":
        data = yaml.safe_load((Path(config_dir) / "synonyms.yaml").read_text())
        generic = yaml.safe_load((Path(config_dir) / "generic_words.yaml").read_text())
        r = cls(data.get("formulas"), data.get("named"), generic["words"], data.get("forms"))
        r.spellings = {w: group[0] for group in data.get("spellings") or [] for w in group}
        return r

    def is_generic(self, name: str) -> bool:
        """True when every word describes a kind of thing, so no material is identified."""
        words = re.findall(r"[A-Za-z0-9]+", _clean(name))
        return not words or all(w.lower() in self.generic or w.lower().rstrip("s") in self.generic
                                for w in words)

    def add_named(self, canonical: str, aliases: list[str]) -> None:
        key = _clean(canonical).lower()
        self.named.setdefault(key, key)
        for a in aliases:
            a = _clean(a)
            (self.cased if len(a) <= 4 else self.named).setdefault(a if len(a) <= 4 else a.lower(), key)

    def form_of(self, formula: str | None, label: str | None) -> int | None:
        return self.form_labels.get((formula, label)) if formula and label else None

    def phase_matches(self, formula: str | None, label: str, spacegroup: int) -> bool:
        """Whether a phase a paper names ("rutile", "tetragonal") is the database form with this
        space group. A label listed in the forms table must match its space group exactly; an
        unlisted crystal-system name matches any space group of that system; anything else
        (a prototype name the table doesn't list) matches nothing."""
        label = label.strip().lower()
        if formula and (formula, label) in self.form_labels:
            return self.form_labels[(formula, label)] == spacegroup
        if label in self.form_names:
            f, _, group = self.form_names[label]
            return f == formula and group == spacegroup
        lo, hi = CRYSTAL_SYSTEMS.get(label, (0, -1))
        return lo <= spacegroup <= hi

    def resolve(self, name: str) -> Resolved:
        s = _clean(name)
        # "long name (abbreviation)": the long name is what identifies it.
        if (m := re.fullmatch(r"(.{6,}?)\s+\(([A-Za-z0-9-]{2,12})\)", s)) and " " in m[1]:
            inner = self.resolve(m[1])
            if inner.kind != "named" or m[1].lower() in self.named:
                return inner
        if s.lower() in self.form_names:
            formula, label, group = self.form_names[s.lower()]
            return Resolved(key=formula, kind="formula", formula=formula,
                            elements=elements_of(formula), phase=label, spacegroup=group)
        if m := _RATIO.match(s):
            possible = mixed_composition(float(m[1]), float(m[2]), m[3], m[4])
            return Resolved(key=s.lower(), kind="variant", possible=possible,
                            elements=self.variant_elements(s))
        # a form name used with the formula, as in "rutile TiO2" or "TiO2 (anatase)"
        for form_word, (formula, label, group) in self.form_names.items():
            rest = re.sub(rf"(?i)^{re.escape(form_word)}\s+|\s*\(\s*{re.escape(form_word)}\s*\)$", "", s)
            if rest != s and reduced_formula(rest) == formula:
                return Resolved(key=formula, kind="formula", formula=formula,
                                elements=elements_of(formula), phase=label, spacegroup=group)
        words = {label for _, label in self.form_labels}
        for word in words:
            if s.lower().startswith(word + " "):
                inner = self.resolve(s[len(word):].strip())
                if inner.formula and self.form_of(inner.formula, word):
                    return inner.model_copy(update={
                        "phase": word, "spacegroup": self.form_of(inner.formula, word)})
        if (m := re.fullmatch(r"(.+?)\s*\(\s*([A-Za-z\-]+)\s*\)", s)) and m[2].lower() in words:
            inner = self.resolve(m[1].strip())            # "GaN (wurtzite)"
            if inner.formula and self.form_of(inner.formula, m[2].lower()):
                return inner.model_copy(update={
                    "phase": m[2].lower(), "spacegroup": self.form_of(inner.formula, m[2].lower())})
        if s in self.cased:
            return Resolved(key=self.cased[s], kind="named")
        if s.lower() in self.named:
            return Resolved(key=self.named[s.lower()], kind="named")
        phase = None
        m = re.match(rf"^({'|'.join(GREEK)}|{'|'.join(GREEK.values())})\s?-\s?(?=[A-Z])", s)
        if m:
            phase, s = GREEK.get(m.group(1), m.group(1)), s[m.end():]
        else:
            m = re.match(r"^([mtcoah])-(?=[A-Z])", s)
            if m:
                phase, s = _PREFIX[m.group(1)], s[2:]
        for p in PHASES:
            if re.match(rf"^{p}\s+", s.lower()):
                phase, s = p, s[len(p):].strip()
        formula = None
        for t in _formula_spellings(s):
            compact = t.replace(" ", "") if re.fullmatch(r"[A-Za-z0-9.() ]+", t) and any(
                c.isdigit() for c in t) else t
            if formula := reduced_formula(self.formulas.get(t.lower(), compact)):
                break
        if formula:
            return Resolved(key=formula, kind="formula", formula=formula,
                            elements=elements_of(formula), phase=phase,
                            spacegroup=self.form_of(formula, phase))
        if s.lower() in self.named:
            return Resolved(key=self.named[s.lower()], kind="named", phase=phase)
        if _VARIANT.search(s.lower()):
            return Resolved(key=s.lower(), kind="variant", phase=phase,
                            elements=self.variant_elements(s))
        return Resolved(key=s.lower(), kind="named", phase=phase)

    def variant_elements(self, name: str) -> list[str]:
        """Every element a variant name mentions: formulas ('HfO2'), element symbols and names
        ('Y', 'yttrium') and common names ('hafnia'), so element rules see the dopants too."""
        found: set[str] = set()
        for token in re.findall(r"[A-Za-z][A-Za-z0-9.()]*", name):
            low = token.lower()
            if low in _ELEMENT_NAMES:
                found.add(_ELEMENT_NAMES[low])
            elif low in self.formulas:
                found.update(elements_of(self.formulas[low]))
            elif re.fullmatch(r"[A-Z]{2,}", token):
                continue              # an acronym (PVDF, PMMA, PU, PI), not a formula
            elif formula := reduced_formula(token):
                found.update(elements_of(formula))
        return sorted(found)
