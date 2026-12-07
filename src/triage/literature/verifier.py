"""Code checks on reader output. A claim that fails any check is dropped and logged.

This checks that a claim is faithful to the source text, not that the science is right.
"""
import math
import re

from pydantic import BaseModel

from ..graph.entities import Resolved, Resolver
from ..registry import PropertyEntry
from ..units import DIMENSIONLESS, Units, canon
from .reader import ExtractedClaim
from .text import normalize, without_page_numbers

MIN_SNIPPET = 25
# Digits that belong to a word or formula (HfO2, Al2O3) are not values.
_NUMBER = re.compile(r"(?<![A-Za-z\d.)])\d+(?:\.\d+)?")


class Verified(BaseModel):
    entity: Resolved
    value: float                  # in the property's own unit
    needs_check: str = ""         # why the number cannot be trusted without a person


_POWER = re.compile(r"(?<![A-Za-z\d.])(?:(\d+(?:\.\d+)?)\s*[x\u00d7*\u00b7]\s*)?10\^\(?([+-]?\d{1,3})\)?")
# "1012" where 10^12 was probably meant: an exponent that lost its formatting.
_FLATTENED = re.compile(r"10(?:[3-9]|[12]\d)")


def numbers_in(text: str) -> list[float]:
    """Values written in the text. A power is one number, not its base and exponent."""
    t = normalize(text)
    powers = [float(m.group(1) or 1) * 10.0 ** int(m.group(2)) for m in _POWER.finditer(t)]
    rest = _POWER.sub(" ", t)
    # "46,680" is also 46680 (a thousands separator); both readings are kept.
    grouped = [float(m.replace(",", "")) for m in
               re.findall(r"(?<![\d.,])\d{1,3}(?:,\d{3})+(?:\.\d+)?(?![\d,])", rest)]
    return powers + grouped + [float(n) for n in _NUMBER.findall(rest)]


_SI = {"p": 1e-12, "n": 1e-9, "\u00b5": 1e-6, "\u03bc": 1e-6, "u": 1e-6, "m": 1e-3, "k": 1e3,
       "M": 1e6, "G": 1e9}
_PREFIXED = re.compile(r"(?<![A-Za-z\d.])(\d+(?:\.\d+)?)\s*([pn\u00b5\u03bcumkMG])([A-Za-z\u03a9]+)")


def _symbol(unit: str) -> str:
    """A unit's leading symbol: 'A/cm2' -> 'A', 'mS/cm' -> 'mS'."""
    m = re.match(r"[A-Za-z\u00b5\u03bc\u03a9]+", (unit or "").strip())
    return m[0] if m else ""


def read_with_prefix(snippet: str, value: float, unit: str) -> str:
    """The reader gave the value in another SI prefix of the written unit ('6 nA/cm2' as 6e-09
    A/cm2). Returns the written quantity, or ''. Only the prefix may differ, and the unit's
    symbol must follow the number in the quote."""
    symbol = _symbol(unit)
    if not symbol or not value:
        return ""
    for m in _PREFIXED.finditer(normalize(snippet)):
        n, prefix, written = float(m[1]), m[2], m[3]
        if written == symbol:
            factor = _SI[prefix]
        elif symbol[:1] in _SI and symbol[1:] == written and len(symbol) > 1:
            factor = _SI[prefix] / _SI[symbol[0]]          # claim unit is prefixed too
        else:
            continue
        if math.isclose(n * factor, abs(value), rel_tol=1e-9):
            return m.group(0)
    return ""


def read_as_flattened(snippet: str, value: float) -> str:
    """The reader read "4 x 1010" as 4e10. Returns the written form that supports that reading.
    Such a claim is kept for a person to check; the text alone cannot confirm it."""
    text = normalize(snippet)
    for m in re.finditer(r"(?<![A-Za-z\d.])(?:(\d+(?:\.\d+)?)\s*[x\u00d7*\u00b7]\s*)?10(\d{1,2})(?!\d|\.\d)", text):
        if math.isclose(float(m.group(1) or 1) * 10.0 ** int(m.group(2)), abs(value), rel_tol=1e-9):
            return m.group(0)
    # "10-2 S cm-1": a negative exponent just before a unit, which could also be a range.
    for m in re.finditer(r"(?<![A-Za-z\d.\-\u2013])10-(\d{1,2})(?=\s*[A-Za-z\u00b5\u03a9])", text):
        if math.isclose(10.0 ** -int(m.group(1)), abs(value), rel_tol=1e-9):
            return m.group(0)
    return ""


def read_as_spaced_power(snippet: str, value: float) -> str:
    """"2.5 × 10 -7" or "6.2x10 12": a multiplication sign, 10 and an exponent set apart by a
    space, as PDF text often writes a superscript. Nothing else reads that way, so the value is
    taken as written. Returns the written form, or ''."""
    for m in re.finditer(r"(?<![A-Za-z\d.])(\d+(?:\.\d+)?)\s*[x\u00d7*\u00b7]\s*10\s(-?\d{1,2})(?!\d|\.\d)",
                         normalize(snippet)):
        if math.isclose(float(m.group(1)) * 10.0 ** int(m.group(2)), abs(value), rel_tol=1e-9):
            return m.group(0)
    return ""


def ambiguous_power(snippet: str, value: float, unit: str, spans_magnitudes: list[str]) -> bool:
    """True when the quoted number looks like a power of ten that lost its superscript:
    it follows a multiplication sign, or measures something that spans orders of magnitude."""
    if value != int(value) or not _FLATTENED.fullmatch(str(int(abs(value)))):
        return False
    token = str(int(abs(value)))
    text = normalize(snippet)
    if re.search(rf"[x\u00d7*]\s*{token}(?!\d)", text):
        return True
    return canon(unit).lower() in {canon(u).lower() for u in spans_magnitudes} and bool(
        re.search(rf"(?<![\d.]){token}(?![\d.])", text))


def written_as_percent(snippet: str, value: float, unit: str) -> bool:
    """The quote writes the number only as a percentage ("a loss of 0.5%") but the reader left
    the unit out, which would store a value 100 times too large."""
    if canon(unit).lower() not in DIMENSIONLESS:
        return False
    after = [m.group(2) for m in re.finditer(r"(?<![A-Za-z\d.])(\d+(?:\.\d+)?)(\s*%)?",
                                             normalize(snippet))
             if math.isclose(float(m.group(1)), abs(value), rel_tol=1e-9)]
    return bool(after) and all(after)


CONTEXT_BEFORE = 300     # a property named just before the quote still identifies it
TABLE_WINDOW = 3000      # how far before a row its header and caption may be, in characters


def words_of(text: str, spellings: dict[str, str] | None = None) -> str:
    """Words separated by single spaces; with `spellings`, each word in one chosen spelling."""
    t = re.sub(r"[\s_\-]+", " ", normalize(text)).strip()
    if spellings is None:
        return t

    def one(m: re.Match) -> str:
        w = m.group(0)
        low = re.sub(r"is(ation|ations|e|es|ed|ing)$", r"iz\1", w.lower()) if len(w) > 5 else w.lower()
        low = spellings.get(low, low)
        return low if (low != w.lower() or len(w) > 3) else w
    return re.sub(r"[A-Za-z]+", one, t)


def names_property(text: str, entry: PropertyEntry, spellings: dict[str, str] | None = None) -> bool:
    """The text names the property: its name or a synonym, as whole words (a plural allowed),
    in any listed spelling. Short symbols such as 'Pr' must match in case, so they are not read
    into other words."""
    spellings = spellings or {}
    t = words_of(text, spellings)
    for term in [entry.name, *entry.synonyms]:
        term = words_of(term, spellings)
        # An abbreviation in capitals ('GPC') may also be written in lower case ('gpc').
        loose = len(term) > 3 or (len(term) == 3 and term.isalpha() and term.isupper())
        if term and re.search(rf"(?<![A-Za-z]){re.escape(term)}(?:e?s)?(?![A-Za-z])", t,
                              re.I if loose else 0):
            return True
        # A name of several words also counts with its words in any order ("temperature of
        # growth"), each as a whole word, singular or plural.
        # Two words of three letters or more are needed: "high-k" is not named by "high" alone.
        parts = term.lower().split()
        if sum(len(w) > 2 for w in parts) > 1 and all(
                re.search(rf"(?<![A-Za-z]){re.escape(w)}(?:e?s)?(?![A-Za-z])", t, re.I)
                for w in parts if len(w) > 2):
            return True
    return False


def names_material(text: str, name: str) -> bool:
    """Whether the text names the material. Text taken from PDFs and HTML often sets subscripts
    apart ('HfO 2', 'Ce 0.9 Gd 0.1 O 2'), so a formula also matches with a space before each
    number, and a name written that way matches the plain formula."""
    name = re.sub(r"(?<=[A-Za-z)\]])\s+(?=\d)|(?<=\d)\s+(?=[A-Z])", "", normalize(name))
    if not name:
        return False

    def gap(i: int) -> bool:        # a number starts after a letter, or a symbol after a number
        a, b = name[i - 1], name[i]
        return (b.isdigit() and (a.isalpha() or a in ")]")) or (a.isdigit() and b.isupper())
    pattern = "".join((r"\s?" if i and gap(i) else "") + re.escape(ch)
                      for i, ch in enumerate(name))
    return re.search(rf"(?<![A-Za-z0-9]){pattern}(?![A-Za-z0-9])", normalize(text),
                     re.I) is not None


def _header_at(source: str, columns: list[str], start: int, end: int) -> int:
    """Where the table header starts: every column name, in order, between `start` and the
    row. Group headings between them ('Mechanical Properties') are allowed. -1 if absent."""
    exact = source.rfind(" ".join(columns), start, end)
    if exact >= 0:
        return exact
    # the last place the columns appear in order before the row
    first = -1
    for pos in _all(source, columns[0], start, end):
        cursor, ok = pos + len(columns[0]), True
        for col in columns[1:]:
            cursor = source.find(col, cursor, end)
            if cursor < 0:
                ok = False
                break
            cursor += len(col)
        if ok:
            first = pos
    return first


def _all(text: str, part: str, start: int, end: int):
    i = text.find(part, start, end)
    while i >= 0:
        yield i
        i = text.find(part, i + 1, end)


def check_table_row(claim: ExtractedClaim, source: str, entry: PropertyEntry,
                    spellings: dict[str, str] | None = None) -> str | None:
    """A bare table row says nothing on its own. It is accepted only when its header and caption
    are in the text just before it, it has one number per column, the claimed value sits in a
    column named for the property, and the caption, header or row names the material."""
    row = normalize(claim.snippet)
    at = source.find(row)
    start = max(0, at - TABLE_WINDOW)
    columns = [normalize(c) for c in claim.table_columns or [] if normalize(c)]
    header = " ".join(columns)
    if header and row.startswith(header):      # the quote may include the header line
        row = row[len(header):].strip()
    head_at = _header_at(source, columns, start, at + len(header)) if header else -1
    if head_at < 0:
        return "table header not found just before the row"
    caption = normalize(claim.table_caption or "")
    if caption and source.rfind(caption, start, head_at + 1) < 0:
        return "table caption not found just before the header"
    values = numbers_in(row)
    # Leading text cells (a material or sample name) take the first columns; the numbers then
    # fill the remaining columns in order.
    first_number = re.search(r"\d", row)
    offset = len(columns) - len(values)
    if offset < 0 or (offset > 0 and not (first_number and re.search(r"[A-Za-z]",
                                                                       row[:first_number.start()]))):
        return "the row's values do not line up with the table's columns"
    if not any(math.isclose(v, abs(claim.value), rel_tol=1e-9, abs_tol=1e-9)
               and names_property(columns[offset + i], entry, spellings)
               for i, v in enumerate(values)):
        return "the value is not in a column named for the property"
    if not names_material(" ".join([caption, header, row]), claim.material_name):
        return "the table does not name the material"
    return None


def check(claim: ExtractedClaim, source_text: str, wanted: dict[str, PropertyEntry],
          resolver: Resolver, units: Units) -> tuple[Verified | None, str | None]:
    entry = wanted.get(claim.property)
    if entry is None:
        return None, "property was not requested"
    snippet, source = normalize(claim.snippet), normalize(source_text)
    table = bool(claim.table_columns)
    if len(snippet) < (8 if table else MIN_SNIPPET):
        return None, "snippet too short to verify"
    if snippet not in source and snippet not in normalize(without_page_numbers(source_text)):
        return None, "snippet not found in the cached source text"
    # The minus sign is not part of the match, so negative values compare by magnitude.
    flattened = ""
    if not any(math.isclose(n, abs(claim.value), rel_tol=1e-9, abs_tol=1e-9)
               for n in numbers_in(claim.snippet)):
        written = (read_as_spaced_power(claim.snippet, claim.value)
                   or read_with_prefix(claim.snippet, claim.value, claim.unit))
        flattened = "" if written else read_as_flattened(claim.snippet, claim.value)
        if not written and not flattened:
            return None, "claimed value does not appear in the snippet"
    if table:
        if problem := check_table_row(claim, source, entry, resolver.spellings):
            return None, problem
    elif not names_property(claim.snippet, entry, resolver.spellings) and not names_property(
            source[max(0, source.find(snippet) - CONTEXT_BEFORE):source.find(snippet)],
            entry, resolver.spellings):
        return None, "neither the quote nor the text just before it names the property"
    if written_as_percent(claim.snippet, claim.value, claim.unit):
        claim.unit = "%"                 # kept on the claim, so the report shows "1 %"
    value = units.convert(claim.value, claim.unit, entry.unit)
    if value is None:
        return None, f"unit '{claim.unit}' cannot be converted to '{entry.unit}'"
    if entry.valid_range and not entry.valid_range[0] <= value <= entry.valid_range[1]:
        return None, "value outside the property's valid range"
    if not claim.material_name.strip():
        return None, "no material name"
    if claim.is_paper_label or "_" in claim.material_name:
        return None, f"'{claim.material_name}' is a label for one paper's sample, not a material"
    doubt = ""
    if flattened:
        doubt = (f"the text reads '{flattened}'; {claim.value:g} assumes it is a power of ten that "
                 "lost its formatting")
    elif ambiguous_power(claim.snippet, claim.value, claim.unit or entry.unit, units.magnitudes):
        doubt = (f"'{claim.value:g}' may be a power of ten that lost its formatting "
                 f"(10^{str(int(abs(claim.value)))[2:]})")
    return Verified(entity=resolver.resolve(claim.material_name), value=value,
                    needs_check=doubt), None
