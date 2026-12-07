import re
import unicodedata
from pathlib import Path

import yaml


def canon(unit: str) -> str:
    u = unicodedata.normalize("NFKC", unit or "").strip()
    u = u.replace("µ", "u").replace("μ", "u").replace("−", "-").replace("^", "")
    u = u.replace("⁻¹", "-1").replace("⁻", "-").replace("¹", "1")
    u = re.sub(r"\s*-\s*1(?!\d)", "-1", u)               # "cm −1" -> "cm-1"
    # Reciprocal powers written out: "S cm-1" -> "S/cm", "W m-1 K-1" -> "W/mK".
    parts = [p for p in re.split(r"[\s·*]+", u) if p]
    if len(parts) > 1 and parts[0] and not parts[0].endswith("-1") \
            and all(re.fullmatch(r"[A-Za-z]+-1", p) for p in parts[1:] if p.endswith("-1")) \
            and any(p.endswith("-1") for p in parts[1:]):
        top = [p for p in parts if not p.endswith("-1")]
        bottom = [p[:-2] for p in parts if p.endswith("-1")]
        u = "".join(top) + "/" + "".join(bottom)
    u = re.sub(r"(?<=[A-Za-z])-(?=[A-Za-z])", "", u)   # "m-K" is a product; "K-1" is a power
    return re.sub(r"[\s·.*]", "", u)


# Spellings of "no unit". A property with one of these takes a percentage as a fraction.
DIMENSIONLESS = {"", "-", "1", "dimensionless", "unitless", "fraction"}


class Units:
    def __init__(self, groups: list[dict], magnitudes: list[str] | None = None):
        self.magnitudes = magnitudes or []       # units whose values span orders of magnitude
        self.groups = [{canon(k): float(v) for k, v in g.items()} for g in groups]

    @classmethod
    def load(cls, config_dir: Path) -> "Units":
        data = yaml.safe_load((Path(config_dir) / "units.yaml").read_text())
        return cls(data["groups"], data.get("spans_orders_of_magnitude"))

    def convert(self, value: float, source: str, target: str) -> float | None:
        """value in `source` units expressed in `target`, or None if not convertible."""
        s, t = canon(source), canon(target)
        if t.lower() in DIMENSIONLESS and s == "%":
            return value / 100          # one way only: a bare number is never read as a percentage
        if t.lower() in DIMENSIONLESS and s.lower() in DIMENSIONLESS:
            return value
        if not t or s == t:
            return value
        for g in self.groups:
            if s in g and t in g:
                return value * g[s] / g[t]
        return None      # never match on case alone: mV and MV differ by a factor of 1e9
