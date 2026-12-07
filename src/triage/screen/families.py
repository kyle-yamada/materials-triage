"""Structure families in the database screen.

When the plan's family anchor names a structure family (perovskite, spinel, ...), Materials
Project's structure labels (its robocrystallographer "mineral" type) say which screened forms are
members. Members are queued ahead of the rest. A missing label never rules a form out, since
distorted members are often unlabelled; those stay in the queue for the scope check, as before.
"""
import re
from pathlib import Path

import yaml
from pydantic import BaseModel

from ..net.client import NetClient

ROBOCRYS_URL = "https://api.materialsproject.org/materials/robocrys/"
CHUNK = 250                 # ids per request, which keeps the URL short


class Family(BaseModel):
    name: str
    words: list[str]
    labels: list[str]

    def has(self, label: str | None) -> bool:
        return bool(label) and any(x.lower() in label.lower() for x in self.labels)


class LabelError(Exception):
    pass


def load(config_dir: Path) -> list[Family]:
    path = Path(config_dir) / "structure_families.yaml"
    if not path.exists():
        return []
    return [Family(**f) for f in (yaml.safe_load(path.read_text()) or {}).get("families", [])]


def named(text: str | None, families: list[Family]) -> Family | None:
    """The structure family a plan's family anchor names, if any."""
    if not text:
        return None
    for f in families:
        if any(re.search(rf"(?<![a-z]){re.escape(w.lower())}(?![a-z])", text.lower())
               for w in f.words):
            return f
    return None


def labels(net: NetClient, mp_ids: list[str], api_key: str) -> dict[str, str | None]:
    """Materials Project's structure label for each id (None when it has none)."""
    out: dict[str, str | None] = {}
    ids = sorted(set(mp_ids))
    for i in range(0, len(ids), CHUNK):
        chunk = ids[i:i + CHUNK]
        r = net.get(ROBOCRYS_URL, {"material_ids": ",".join(chunk),
                                   "_fields": "material_id,condensed_structure",
                                   "_limit": len(chunk)}, headers={"X-API-KEY": api_key})
        if r.status != 200:
            raise LabelError(f"Materials Project returned HTTP {r.status}: {r.text[:200]}")
        for d in r.json().get("data", []):
            mineral = (d.get("condensed_structure") or {}).get("mineral") or {}
            out[str(d.get("material_id"))] = mineral.get("type") or mineral.get("name")
    return out
