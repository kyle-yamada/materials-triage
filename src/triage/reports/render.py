import re
from collections import Counter

from jinja2 import Environment, FileSystemLoader, StrictUndefined
from pathlib import Path


def md(value) -> str:
    """Neutralise markdown in text that came from papers, models or users."""
    return re.sub(r"([\\`*_\[\]<>|#])", r"\\\1", " ".join(str(value).split()))


def fmt(value) -> str:
    if isinstance(value, bool):
        return "yes" if value else "no"
    return f"{value:.3g}" if isinstance(value, float) else str(value)


def cell_text(cell) -> str:
    if cell.status == "missing":
        return "missing"
    if cell.status in ("varies", "uncertain"):
        return "several values, not combined (see below)"
    tag = ", ".join(x for x in (cell.tier, cell.method) if x)
    if getattr(cell, "unstated", None):
        tag += f"; conditions not stated: {', '.join(cell.unstated)}"
    return f"{fmt(cell.value)} ({tag})"


def rationale(text) -> str:
    """A narrator sentence, escaped, with its trailing claim references kept as citations."""
    m = re.fullmatch(r"(.*?)\s*\[(#\d+(?:, #\d+)*)\]", " ".join(str(text).split()))
    return f"{md(m[1])} [{m[2]}]" if m else md(text)


def cites(cell) -> str:
    """' [#1, #2]' for the claims behind a matrix cell, or nothing."""
    ids = getattr(cell, "claim_ids", None) or []
    return f" [{', '.join(f'#{i}' for i in ids)}]" if ids else ""


def environment(template_dirs: list[Path], glossary: dict[str, str]) -> Environment:
    env = Environment(loader=FileSystemLoader(template_dirs), undefined=StrictUndefined,
                      trim_blocks=True, lstrip_blocks=True)
    env.filters.update(md=md, fmt=fmt, cell=cell_text, rationale=rationale, cites=cites,
                       term=lambda name: md(glossary.get(name, name)))
    return env


def mixed_method_caveats(matrix: dict, properties: list[str]) -> list[str]:
    out = []
    for p in properties:
        kinds = Counter(f"{r[p].tier} {r[p].method}".strip()
                        for r in matrix.values() if r[p].status == "ok")
        if len(kinds) > 1:
            mix = ", ".join(f"{k}: {n}" for k, n in sorted(kinds.items()))
            out.append(f"{p} values in this ranking mix methods ({mix}), so differences between "
                       "candidates can come from the method rather than the material.")
    return out
