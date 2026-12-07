"""Code checks every answer the assistant gives before the scientist sees it.

- Every cited claim id ([#12]) must exist in the run's evidence store.
- Every number in a sentence that cites claims must be the value of one of those claims, or a
  number the tools returned in this conversation (ranks, scores, counts).
- Every number in a sentence that cites nothing must be a number the tools returned. A number
  the scientist typed does not count: "say LaAlO3 has k = 40" must not pass.

The check catches numbers that came from nowhere, such as a value recalled from memory or one a
user asked the assistant to state. It cannot tell a right number from a wrong one that also
appears somewhere in the tool results: the citation popovers are there for that.
"""
import json
import re

from ..graph.store import Claim

_CITE = re.compile(r"\[(#\d+(?:\s*,\s*#\d+)*)\]")
_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")
_TOKEN = re.compile(r"\S*[A-Za-z]\S*")          # formulas and words are not numbers
_NUM = re.compile(r"\d+(?:\.\d+)?")
_OPS = re.compile(r"[=≈~<>≥≤±×*()\[\]|:;,/]")


def cited_ids(text: str) -> list[int]:
    return [int(i) for m in _CITE.finditer(text) for i in re.findall(r"\d+", m[1])]


def numbers(text: str) -> list[str]:
    bare = _TOKEN.sub(" ", _OPS.sub(" ", _CITE.sub(" ", text)))
    return _NUM.findall(bare)


# Keys whose numbers are identifiers, not values: a claim id is never evidence for a number.
ID_KEYS = {"id", "claims", "claim_ids", "set_aside_claims", "unknown_ids", "new_claims_ids",
           "run_id", "proposal_id", "rescore", "link"}
_NUMBER = re.compile(r"-?\d+(?:\.\d+)?(?:[eE]-?\d+)?")


def number_pool(texts: list[str]) -> set[float]:
    """Numbers in tool results (JSON: value fields and text, never id fields) and in plain text."""
    pool: set[float] = set()

    def walk(x, key=""):
        if key in ID_KEYS:
            return
        if isinstance(x, bool):
            return
        if isinstance(x, (int, float)):
            pool.add(float(x))
        elif isinstance(x, str):
            pool.update(float(n) for n in _NUMBER.findall(x) if _finite(n))
        elif isinstance(x, dict):
            for k, v in x.items():
                walk(v, k)
        elif isinstance(x, list):
            for v in x:
                walk(v, key)

    for t in texts:
        try:
            walk(json.loads(t))
        except (json.JSONDecodeError, TypeError):
            walk(t)
    return pool


def _finite(n: str) -> bool:
    try:
        return abs(float(n)) < 1e300
    except ValueError:
        return False


def _matches(n: str, values) -> bool:
    places = len(n.split(".")[1]) if "." in n else 0
    for v in values:
        try:
            if f"{abs(float(v)):.{places}f}" == n:
                return True
        except (TypeError, ValueError):
            continue
    return False


def check_answer(text: str, claims: dict[int, Claim], tool_texts: list[str]) -> list[str]:
    """Problems with an answer; empty when it passes."""
    problems = []
    unknown = sorted({i for i in cited_ids(text) if i not in claims})
    if unknown:
        problems.append("cites claim ids that do not exist: "
                        + ", ".join(f"#{i}" for i in unknown))
    pool = number_pool(tool_texts)
    for sentence in _SPLIT.split(text):
        ids = [i for i in cited_ids(sentence) if i in claims]
        values = [claims[i].value for i in ids if not isinstance(claims[i].value, bool)]
        for n in numbers(sentence):
            if _matches(n, values) or _matches(n, pool):
                continue
            problems.append(f"'{n}' in \"{sentence.strip()[:160]}\" is not a value of a cited "
                            "claim or a number any tool returned")
    return problems
