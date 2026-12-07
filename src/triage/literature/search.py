import html
import re
import xml.etree.ElementTree as ET
from urllib.parse import quote

from pydantic import BaseModel

from ..net.client import NetClient, NetworkError
from .queries import spell_out
from .text import extract

OPENALEX = "https://api.openalex.org/works"
CROSSREF = "https://api.crossref.org/works"
EUROPEPMC = "https://www.ebi.ac.uk/europepmc/webservices/rest"
ARXIV = "https://export.arxiv.org/api/query"   # arXiv's documented API host; paced per its terms
_ATOM = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
MIN_FULL_TEXT = 3000        # shorter documents are usually cover or paywall pages
MIN_HTML_FULL_TEXT = 15000  # record pages with menus and an abstract easily pass 5000 characters
SEMANTIC = "openalex semantic"   # OpenAlex's embedding search (search.semantic)
SEMANTIC_MAX_RESULTS = 50        # its per-query cap
SEMANTIC_MAX_CHARS = 2000        # longer input is truncated by OpenAlex


def is_full_text(text: str | None, body: bytes) -> bool:
    """A length heuristic, deliberately strict for web pages: calling a record page full text
    would overstate what was read."""
    structured = body[:5] == b"%PDF-" or body.lstrip()[:5] == b"<?xml"
    minimum = MIN_FULL_TEXT if structured else MIN_HTML_FULL_TEXT
    return bool(text) and len(text) >= minimum


class Paper(BaseModel):
    doi: str
    title: str
    abstract: str = ""
    year: int | None = None
    oa_urls: list[str] = []
    sources: list[str] = []      # which search services returned it
    # OpenAlex's citation percentile among works of the same field, year and type (0-1).
    cited_percentile: float | None = None


def _abstract(index: dict | None) -> str:
    if not index:
        return ""
    words = sorted((pos, w) for w, positions in index.items() for pos in positions)
    return " ".join(w for _, w in words)


def openalex_paper(w: dict, source: str = "openalex") -> Paper:
    loc = w.get("best_oa_location") or {}
    urls = [loc.get("pdf_url"), (w.get("open_access") or {}).get("oa_url")]
    pct = (w.get("citation_normalized_percentile") or {}).get("value")
    return Paper(doi=w["doi"].removeprefix("https://doi.org/").lower(),
                 title=w.get("title") or "", year=w.get("publication_year"),
                 abstract=_abstract(w.get("abstract_inverted_index")),
                 oa_urls=[u for u in dict.fromkeys(urls) if u], sources=[source],
                 cited_percentile=pct if isinstance(pct, (int, float)) else None)


def openalex_works(net: NetClient, query: str, limit: int, api_key: str | None,
                   semantic: bool = False, filters: str = "") -> list[dict]:
    """Works with a DOI, in OpenAlex's order. Semantic search matches by meaning (title,
    abstract and venue embedded); it takes no `cites` or date-range filter, only
    `publication_year`, `type`, `is_oa` and a few others."""
    query = spell_out(query, getattr(net, "abbreviations", None))
    params = {"search.semantic": query[:SEMANTIC_MAX_CHARS],
              "per_page": min(limit, SEMANTIC_MAX_RESULTS)} if semantic else {
              "search": query, "per_page": limit}
    params["api_key"] = api_key
    if filters:
        params["filter"] = filters
    r = net.get(OPENALEX, params)
    if r.status != 200:
        kind = "semantic search" if semantic else "search"
        raise NetworkError(f"OpenAlex {kind} returned HTTP {r.status}")
    return [w for w in r.json()["results"] if w.get("doi")]


def search_openalex(net: NetClient, query: str, limit: int, api_key: str | None,
                    semantic: bool = False) -> list[Paper]:
    return [openalex_paper(w, SEMANTIC if semantic else "openalex")
            for w in openalex_works(net, query, limit, api_key, semantic)]


def _markup_text(s: str | None) -> str:
    """Abstracts from Crossref and Europe PMC carry JATS or HTML tags."""
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", s or "")).split())


def search_crossref(net: NetClient, query: str, limit: int) -> list[Paper]:
    """DOIs, titles and (sometimes) abstracts. Crossref's full-text links point to publisher
    text-mining services that need a licence, so none are used."""
    query = spell_out(query, getattr(net, "abbreviations", None))
    r = net.get(CROSSREF, {"query": query, "rows": limit,
                           "filter": "type:journal-article,type:proceedings-article",
                           "select": "DOI,title,abstract,published"})
    if r.status != 200:
        raise NetworkError(f"Crossref returned HTTP {r.status}")
    out = []
    for w in r.json()["message"]["items"]:
        if not w.get("DOI"):
            continue
        parts = ((w.get("published") or {}).get("date-parts") or [[None]])[0]
        out.append(Paper(doi=w["DOI"].lower(), title=_markup_text((w.get("title") or [""])[0]),
                         abstract=_markup_text(w.get("abstract")), year=parts[0] if parts else None,
                         sources=["crossref"]))
    return out


def search_europepmc(net: NetClient, query: str, limit: int) -> list[Paper]:
    """Europe PMC: abstracts, and open-access full text for papers in its open-access subset."""
    query = spell_out(query, getattr(net, "abbreviations", None))
    r = net.get(f"{EUROPEPMC}/search", {"query": query, "format": "json",
                                        "resultType": "core", "pageSize": limit})
    if r.status != 200:
        raise NetworkError(f"Europe PMC returned HTTP {r.status}")
    out = []
    for w in r.json()["resultList"]["result"]:
        if not w.get("doi"):
            continue
        urls = ([f"{EUROPEPMC}/{w['pmcid']}/fullTextXML"]
                if w.get("isOpenAccess") == "Y" and w.get("pmcid") else [])
        year = w.get("pubYear")
        out.append(Paper(doi=w["doi"].lower(), title=_markup_text(w.get("title")),
                         abstract=_markup_text(w.get("abstractText")),
                         year=int(year) if str(year).isdigit() else None,
                         oa_urls=urls, sources=["europepmc"]))
    return out


def arxiv_query(query: str, max_terms: int = 8) -> str:
    words = [w for w in re.findall(r"[A-Za-z0-9.+-]+", query) if len(w) > 2][:max_terms]
    return " AND ".join(f"all:{w}" for w in words) or "all:" + query


def search_arxiv(net: NetClient, query: str, limit: int) -> list[Paper]:
    """arXiv preprints. A preprint of a published paper is filed under the journal DOI, so it
    merges with other hits for that paper; its PDF is an open copy of the text."""
    query = spell_out(query, getattr(net, "abbreviations", None))
    r = net.get(ARXIV, {"search_query": arxiv_query(query), "max_results": limit})
    if r.status != 200:
        raise NetworkError(f"arXiv returned HTTP {r.status}")
    try:
        root = ET.fromstring(r.body)
    except ET.ParseError as e:
        raise NetworkError(f"arXiv returned unreadable XML: {e}") from e
    out = []
    for entry in root.findall("a:entry", _ATOM):
        ident = (entry.findtext("a:id", "", _ATOM) or "").rsplit("/abs/", 1)[-1]
        if not ident:
            continue
        bare = re.sub(r"v\d+$", "", ident)
        doi = entry.findtext("arxiv:doi", None, _ATOM) or f"10.48550/arxiv.{bare}"
        pdf = [link.get("href") for link in entry.findall("a:link", _ATOM)
               if link.get("title") == "pdf"]
        published = entry.findtext("a:published", "", _ATOM)
        out.append(Paper(doi=doi.strip().lower(),
                         title=" ".join((entry.findtext("a:title", "", _ATOM) or "").split()),
                         abstract=" ".join((entry.findtext("a:summary", "", _ATOM) or "").split()),
                         year=int(published[:4]) if published[:4].isdigit() else None,
                         oa_urls=[u for u in pdf if u], sources=["arxiv"]))
    return out


def merge(papers: list[Paper]) -> Paper:
    """One record per DOI: the longest abstract, every open copy, every source."""
    first = papers[0]
    return first.model_copy(update={
        "title": next((p.title for p in papers if p.title), ""),
        "abstract": max((p.abstract for p in papers), key=len),
        "year": next((p.year for p in papers if p.year), None),
        "cited_percentile": next((p.cited_percentile for p in papers
                                  if p.cited_percentile is not None), None),
        "oa_urls": list(dict.fromkeys(u for p in papers for u in p.oa_urls)),
        "sources": list(dict.fromkeys(s for p in papers for s in p.sources))})


def unpaywall_urls(net: NetClient, doi: str, email: str) -> list[str]:
    if not email:
        return []
    try:
        r = net.get(f"https://api.unpaywall.org/v2/{quote(doi)}", {"email": email})
        loc = (r.json().get("best_oa_location") or {}) if r.status == 200 else {}
    except (NetworkError, ValueError):
        return []
    return [u for u in (loc.get("url_for_pdf"), loc.get("url")) if u]


def fetch_text(net: NetClient, paper: Paper, email: str
               ) -> tuple[str, str, list[str], str]:
    """(text, coverage, problems, url the text came from). Full text only from open-access
    links on the allowlist. Repository and Europe PMC copies are tried before publisher links."""
    problems = []
    urls = list(paper.oa_urls)
    urls += [u for u in unpaywall_urls(net, paper.doi, email) if u not in urls]
    preferred = ("ebi.ac.uk", "arxiv.org")
    urls.sort(key=lambda u: not any(h in u for h in preferred))
    for url in urls:
        try:
            r = net.get(url, robots=True)
        except NetworkError as e:
            problems.append(f"{url}: {e}")
            continue
        text = extract(r.body, r.content_type) if r.status == 200 else None
        if is_full_text(text, r.body):
            return f"{paper.title}\n\n{text}", "full_text", problems, url
        why = (f"HTTP {r.status}" if r.status != 200 else "unreadable format" if text is None
               else f"only {len(text)} characters, likely a landing page")
        problems.append(f"{url}: no full text ({why})")
    return f"{paper.title}\n\n{paper.abstract}", "abstract_only", problems, ""


def doi_resolves(net: NetClient, doi: str) -> bool:
    try:
        r = net.get(f"https://doi.org/api/handles/{quote(doi)}")
        return r.status == 200 and r.json().get("responseCode") == 1
    except (NetworkError, ValueError):
        return False
