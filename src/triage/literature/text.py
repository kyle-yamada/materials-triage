import html
import io
import re
import unicodedata

from rank_bm25 import BM25Plus

_DASHES = dict.fromkeys(map(ord, "‐‑‒–—−"), "-")
_QUOTES = {ord("‘"): "'", ord("’"): "'", ord("“"): '"', ord("”"): '"',
           ord("­"): None}


_SUPER = str.maketrans("\u2070\u00b9\u00b2\u00b3\u2074\u2075\u2076\u2077\u2078\u2079\u207a\u207b", "0123456789+-")
# A superscript directly after a digit is an exponent. After a letter (cm\u207b\u00b9) it is left to NFKC.
_EXPONENT = re.compile(r"(?<=\d)([\u207a\u207b]?[\u2070\u00b9\u00b2\u00b3\u2074-\u2079]+)")
_SUP_TAG = re.compile(r"(?is)(?<=\d)\s*<sup>\s*([+\-\u2212]?\d+)\s*</sup>")


def keep_exponents(text: str) -> str:
    """Write powers as 10^10, so flattening never turns them into another number."""
    return _EXPONENT.sub(lambda m: "^" + m.group(1).translate(_SUPER), _SUP_TAG.sub(r"^\1", text))


def normalize(text: str) -> str:
    """Whitespace and unicode normalisation only. Words and digit values are never changed."""
    t = unicodedata.normalize("NFKC", keep_exponents(text))
    t = t.translate(_DASHES).translate(_QUOTES)
    t = re.sub(r"(?<=[a-z])-\s*\n\s*(?=[a-z])", "", t)   # words hyphenated across lines
    return re.sub(r"\s+", " ", t).strip()


def without_page_numbers(text: str) -> str:
    """The text with page numbers that PDF extraction left mid-sentence removed: a line of one
    to three digits between two lines of prose ("as high as that obtained\n11\nfor the cubic").
    A table cell on its own line sits next to other numbers, so it stays."""
    return re.sub(r"(?<=[A-Za-z,;])[ \t]*\n[ \t]*\d{1,3}[ \t]*\n(?=[ \t]*[A-Za-z(])", "\n", text)


def tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", normalize(text).lower())


def rank(query: str, docs: list[str]) -> list[int]:
    """Document indices, best first. Ties keep the input order."""
    if not docs:
        return []
    scores = BM25Plus([tokens(d) or ["_"] for d in docs]).get_scores(tokens(query))
    return sorted(range(len(docs)), key=lambda i: (-scores[i], i))


def fuse(*orders: list[int], k: int = 10) -> list[int]:
    """Reciprocal rank fusion. BM25 over a handful of search hits gives little weight to the
    words they all share (the topic itself), so it must not replace the search engine's order."""
    score: dict[int, float] = {}
    for order in orders:
        for position, i in enumerate(order):
            score[i] = score.get(i, 0.0) + 1 / (k + position)
    # Ties keep the first order; an index it lacks (orders may be partial) goes after it, in
    # the order the other lists give it.
    tie = {i: n for n, i in enumerate(orders[0])}
    for i in (j for o in orders[1:] for j in o):
        tie.setdefault(i, len(tie))
    return sorted(score, key=lambda i: (-score[i], tie[i]))


def passages(text: str, query: str, max_chars: int, size: int = 2000) -> str:
    chunks = [text[i:i + size] for i in range(0, len(text), size - 200)]
    keep, used = {0}, len(chunks[0])          # always keep the opening (title, abstract)
    for i in rank(query, chunks):
        if i not in keep and used + len(chunks[i]) <= max_chars:
            keep.add(i)
            used += len(chunks[i])
    return "\n[...]\n".join(chunks[i] for i in sorted(keep))


_SURROGATE = re.compile("[\ud800-\udfff]")


def extract(body: bytes, content_type: str) -> str | None:
    """Text of a downloaded document, without unpaired surrogates (from some PDF fonts), which
    cannot be written as UTF-8."""
    text = _extract(body, content_type)
    return _SURROGATE.sub("", text) if text else text


def _extract(body: bytes, content_type: str) -> str | None:
    if body[:5] == b"%PDF-":
        from pypdf import PdfReader
        try:
            return "\n".join(p.extract_text() or "" for p in PdfReader(io.BytesIO(body)).pages)
        except Exception:          # pypdf raises many types on malformed files
            return None
    if "xml" in content_type and "html" not in content_type:
        s = body.decode("utf-8", errors="replace")
        s = re.sub(r"(?is)<(ref-list|front|table-wrap-foot)\b.*?</\1>", " ", s)   # citations, metadata
        s = keep_exponents(s)
        s = re.sub(r"(?i)</(p|title|td|th|caption|sec)>", "\n", s)
        return html.unescape(re.sub(r"<[^>]+>", " ", s))
    if "html" in content_type:
        s = body.decode("utf-8", errors="replace")
        s = re.sub(r"(?is)<(script|style|nav|header|footer)\b.*?</\1>", " ", s)
        s = keep_exponents(s)                              # before the tags are removed
        return html.unescape(re.sub(r"<[^>]+>", " ", s))
    return None
