"""Search wording built by code, so that asking the same question again searches the same way.

The planner words things a little differently on every run. None of its free wording goes into a
query: property terms come from the catalog or the property's name, and context terms are words
the scientist actually wrote.
"""
import re
from pathlib import Path

import yaml

from ..registry import PropertyEntry
from ..words import content_words, same_word, singular

MAX_CONTEXT_WORDS = 8


def property_term(entry: PropertyEntry) -> str:
    if entry.synonyms and not entry.adhoc:        # catalog synonyms are stable data
        return entry.synonyms[0]
    return entry.name.replace("_", " ")


def property_terms(entries: list[PropertyEntry]) -> list[str]:
    return [property_term(e) for e in sorted(entries, key=lambda e: e.name)]


def condition_text(conditions: dict[str, str]) -> str:
    """Measured conditions the request states, as papers write them: {'temperature': '150 C'} ->
    '150 °C'. Only conditions given as a number; a substrate or method is already in the context."""
    values = [str(v).strip() for _, v in sorted(conditions.items())]
    return " ".join(re.sub(r"(?<=\d)\s*C$", " °C", v) for v in values if re.match(r"-?\d", v))


def abbreviations(config_dir: Path | str | None) -> dict[str, str]:
    """Abbreviations spelled out in searches ('ald' -> 'atomic layer deposition')."""
    path = Path(config_dir or "") / "synonyms.yaml"
    if not config_dir or not path.exists():
        return {}
    return {str(k).lower(): str(v) for k, v in
            (yaml.safe_load(path.read_text()).get("abbreviations") or {}).items()}


def spell_out(query: str, table: dict[str, str] | None) -> str:
    """Abbreviations in a search query in full ('alpha Fe2O3 ald growth' -> 'alpha Fe2O3 atomic
    layer deposition growth'). A word already followed by its full form is dropped."""
    if not table:
        return query
    out: list[str] = []
    for token in query.split(" "):
        full = table.get(token.lower().strip(",;:()"))
        if full and full.lower() in query.lower():
            continue                      # 'atomic layer deposition (ALD)': already spelled out
        out.append(full or token)
    return " ".join(out)


def search_context(anchor_values: list[str], request: str,
                   expand: dict[str, str] | None = None) -> str:
    """Words of the request that match any stated anchor, in the request's order. Which anchor
    field the planner filed a word under makes no difference. Abbreviations in `expand` are
    spelled out, since search engines match words and papers spell them out; an abbreviation
    also matches an anchor that spells it out ("ALD" and "atomic layer deposition"). A
    hyphenated term whose parts would be lost one by one ("high-k") is kept whole when an
    anchor states it."""
    expand = expand or {}
    anchor_text = " ".join(v for v in anchor_values if v).lower()
    anchored = content_words(anchor_text)
    if not request:
        words = dict.fromkeys(singular(w) for w in anchored[:MAX_CONTEXT_WORDS])
        return " ".join(dict.fromkeys(expand.get(w, w) for w in words))

    def matches(w: str) -> bool:
        if any(same_word(w, a) for a in anchored):
            return True
        long = content_words(expand.get(w, ""))
        return bool(long) and all(any(same_word(x, a) for a in anchored) for x in long)

    picked: list[str] = []
    for tok in re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", request.lower()):
        parts = tok.split("-")
        if len(parts) > 1 and content_words(tok) != parts and \
                re.search(rf"(?<![a-z0-9-]){re.escape(tok)}(?![a-z0-9-])", anchor_text):
            picked.append(tok)
            continue
        picked += [w for w in content_words(tok) if matches(w)]
    words = dict.fromkeys(singular(w) for w in dict.fromkeys(picked))
    words = list(words)[:MAX_CONTEXT_WORDS]
    return " ".join(dict.fromkeys(expand.get(w, w) for w in words))
