"""Condition values: the spellings papers use for one condition value, and sample forms
(design note §5, "Ranking like with like").

`same` lists, per condition key, spellings that name one thing ("ALD", "atomic layer
deposition"); the first spelling is kept. Only true equivalents belong there: "thermal ALD" is
a kind of ALD, not another name for it, and stays apart.

`sample_forms` lists the words that say a value comes from a film or from a bulk sample. For
properties with `split_by_form`, values from films and from bulk samples (database values are
bulk crystals) are never ranked against each other.
"""
import re
import unicodedata
from pathlib import Path

import yaml
from pydantic import BaseModel, Field, PrivateAttr

FILM, BULK = "film", "bulk"
FORMS = (FILM, BULK)
_DASHES = dict.fromkeys(map(ord, "‐‑‒–—−"), "-")
_LENGTH = re.compile(r"(\d+(?:\.\d+)?)\s*(nm|µm|μm|um|micron|microns|mm|cm|å|angstrom)\b",
                     re.IGNORECASE)
_TO_METRES = {"nm": 1e-9, "µm": 1e-6, "μm": 1e-6, "um": 1e-6, "micron": 1e-6, "microns": 1e-6,
              "mm": 1e-3, "cm": 1e-2, "å": 1e-10, "angstrom": 1e-10}
FILM_BELOW_M = 1e-4          # a stated thickness under 100 µm is a film


def squash(text) -> str:
    """A condition value as compared: no case, no spaces, one kind of dash."""
    return "".join(unicodedata.normalize("NFKC", str(text or "")).translate(_DASHES)
                   .lower().split())


def _lookup(text) -> str:
    return squash(text).replace("-", "")


_QUANTITY = re.compile(r"\s*[~\u2248]?\s*(-?\d+(?:\.\d+)?)\s*(\u00b0\s*[CF]|[A-Za-z]+)\s*")
_HERTZ = {"Hz": 1.0, "kHz": 1e3, "KHz": 1e3, "khz": 1e3, "MHz": 1e6, "GHz": 1e9, "mHz": 1e-3,
          "hz": 1.0}


def quantity(text, key: str = "") -> tuple[float, str] | None:
    """A condition stated as one quantity, in a common unit: frequencies in Hz, temperatures in
    degrees C. None for anything else (a range, words, a unit not listed). A bare 'C' is Celsius
    only for a temperature condition (or an unnamed one)."""
    m = _QUANTITY.fullmatch(unicodedata.normalize("NFKC", str(text or "")).replace("\u00ba", "\u00b0"))
    if not m:
        return None
    n, unit = float(m[1]), m[2].replace(" ", "")
    if unit in _HERTZ:
        return n * _HERTZ[unit], "Hz"
    if unit == "C" and key and "temp" not in key.lower():
        return None
    if (u := unit.lstrip("\u00b0").upper()) in ("C", "K"):
        return (n if u == "C" else n - 273.15), "C"
    return None


def outside(stated, below: str | None, above: str | None, key: str = "") -> bool:
    """Whether a stated condition lies below or above a limit. Unparsed values never do."""
    have = quantity(stated, key)
    for limit, under in ((below, True), (above, False)):
        lim = quantity(limit, key) if limit else None
        if have and lim and have[1] == lim[1] and (have[0] < lim[0] if under else have[0] > lim[0]):
            return True
    return False


def thickness_m(text) -> float | None:
    m = _LENGTH.search(unicodedata.normalize("NFKC", str(text or "")))
    return float(m[1]) * _TO_METRES[m[2].lower()] if m else None


# Papers and plans often write a plain "method"; it may name a deposition or a measurement.
_ALSO = {"method": ("method", "deposition_method", "measurement_method")}


class ConditionValues(BaseModel):
    same: dict[str, list[list[str]]] = Field(default_factory=dict)
    narrower: dict[str, dict[str, list[str]]] = Field(default_factory=dict)
    sample_forms: dict[str, list[str]] = Field(default_factory=dict)
    _map: dict[tuple[str, str], str] = PrivateAttr(default_factory=dict)

    def model_post_init(self, _) -> None:
        for key, groups in self.same.items():
            for group in groups:
                for spelling in group:
                    self._map[(key, _lookup(spelling))] = squash(group[0])

    @classmethod
    def load(cls, config_dir: Path) -> "ConditionValues":
        path = Path(config_dir) / "registry" / "condition_values.yaml"
        return cls(**(yaml.safe_load(path.read_text()) or {})) if path.exists() else cls()

    def includes(self, key: str, general, specific) -> bool:
        """Whether `specific` is a listed narrower kind of `general` ("thermal ALD" of "ALD")."""
        for k in _ALSO.get(key, (key,)):
            want = self.spelling(k, general)
            for g, kinds in self.narrower.get(k, {}).items():
                if self.spelling(k, g) == want:
                    return self.spelling(k, specific) in {self.spelling(k, x) for x in kinds}
        return False

    def spelling(self, key: str, value) -> str:
        """The kept spelling of a condition value, squashed; the value itself if none is listed.
        A plain "method" is looked up as a deposition method, then a measurement method."""
        for k in _ALSO.get(key, (key,)):
            if (k, _lookup(value)) in self._map:
                return self._map[(k, _lookup(value))]
        return squash(value)

    def form_words(self, text) -> str | None:
        """The sample form named in a text: film words first ('polycrystalline thin film' is
        a film), then bulk words. None when no listed word appears."""
        t = " " + re.sub(r"[^a-z0-9µμ]+", " ",
                         unicodedata.normalize("NFKC", str(text or "")).lower()) + " "
        for form in FORMS:
            for w in self.sample_forms.get(form, []):
                if f" {re.sub(r'[^a-z0-9µμ]+', ' ', w.lower()).strip()} " in t:
                    return form
        return None

    def form_of(self, claim, database_methods: set[str]) -> str | None:
        """film, bulk, another stated form, or None when nothing says.

        In order: a database value is a bulk crystal; a stated sample form; a deposition method
        or substrate means a film unless its words say bulk ('solid-state reaction'); a stated
        thickness under 100 µm; words in the material's name as written ('HfO2 thin film')."""
        if claim.agent == "code":
            return BULK if claim.method in database_methods else None
        cond = claim.conditions
        if stated := cond.get("sample_form"):
            return self.form_words(stated) or self.spelling("sample_form", stated)
        if made := cond.get("deposition_method"):
            return self.form_words(made) or FILM
        if cond.get("substrate"):
            return FILM
        if (t := thickness_m(cond.get("thickness"))) is not None and t < FILM_BELOW_M:
            return FILM
        return self.form_words(cond.get("material_as_written"))
