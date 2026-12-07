"""Word matching shared by the planner's anchor check and the literature search."""
import re

_STOP = {"with", "that", "from", "into", "than", "have", "this", "used", "uses", "based",
         "high", "low", "good", "better", "material", "materials", "and", "for", "the"}


def content_words(text: str) -> list[str]:
    """Lower-case content words in order of first appearance."""
    found = (w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) >= 3 and w not in _STOP)
    return list(dict.fromkeys(found))


def same_word(a: str, b: str) -> bool:
    """Same word up to a 4-letter stem, or one (singular, 4+ letters) inside the other."""
    a1, b1 = a.rstrip("s"), b.rstrip("s")
    return a[:4] == b[:4] or (len(b1) >= 4 and b1 in a) or (len(a1) >= 4 and a1 in b)


def singular(word: str) -> str:
    """'batteries' -> 'battery', 'processes' -> 'process', 'oxides' -> 'oxide'."""
    if len(word) <= 4 or not word.endswith("s") or word.endswith(("ss", "us", "is")) \
            or word.lower() in ("species", "series"):
        return word
    if word.endswith("ies"):
        return word[:-3] + "y"
    if word.endswith(("sses", "xes", "zes", "ches", "shes")):
        return word[:-2]
    return word[:-1]
