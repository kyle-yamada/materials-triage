"""The evidence graph for the web UI: claim details for citation popovers, and the graph view.

Reports cite claims as `[#12]`, `[#12, #13]`, `[claims 4, 5; ...]`, `**#25**` or `claim 48`. The
markdown filter `md` escapes `[`, `]` and `#` in text from papers, models and users, so an
unescaped citation can only come from a report template; escaped ones (space-group labels such
as `LaAlO3 \\[\\#74\\]`) are left alone. Citations are marked in the markdown source, before
rendering, with private-use characters that markdown passes through, and become superscripts
after rendering. Only ids of claims in the run's store become superscripts.
"""
import json
import re
from pathlib import Path

from ..graph.store import EvidenceStore

OPEN, CLOSE = "", ""
_IDS = r"#\d+(?:,\s*#\d+)*"
_BRACKET = re.compile(r"(?<!\\)\[(" + _IDS + r")\]")
_CLAIMS = re.compile(r"(?<!\\)\[claims? (\d+(?:,\s*\d+)*)(?:;\s*([^\]\n]*))?\]")
_BARE = re.compile(r"(?<![\\\w#&])#(\d+)\b")
_WORD = re.compile(r"\bclaims? (\d+(?:,\s*\d+)*)\b")
_TOKEN = re.compile(OPEN + r"([\d,]+)" + CLOSE)


def _token(ids) -> str:
    return OPEN + ",".join(str(int(i)) for i in ids) + CLOSE


def mark_citations(text: str) -> str:
    """Replace citations in report markdown with tokens that survive rendering."""
    text = _BRACKET.sub(lambda m: _token(re.findall(r"\d+", m[1])), text)
    text = _CLAIMS.sub(lambda m: _token(re.findall(r"\d+", m[1]))
                       + (f" ({m[2].strip()})" if m[2] and m[2].strip() else ""), text)
    text = _WORD.sub(lambda m: _token(re.findall(r"\d+", m[1])), text)
    return _BARE.sub(lambda m: _token([m[1]]), text)


def cited_ids(text: str) -> set[int]:
    return {int(i) for m in _TOKEN.finditer(text) for i in m[1].split(",")}


def render_citations(html: str, known: set[int]) -> str:
    """Tokens become superscripts; an id not in the store is shown as plain text."""
    def sup(m):
        parts = []
        for i in m[1].split(","):
            n = int(i)
            parts.append(f'<a class="cite" href="#c{n}" data-c="{n}">{n}</a>' if n in known
                         else f"#{n}")
        return '<sup class="cites">' + "".join(parts) + "</sup>"
    return _TOKEN.sub(sup, html)


def _source_info(s) -> dict:
    return {"id": s.id, "kind": s.kind, "title": s.title, "doi": s.doi or "",
            "url": s.url or (f"https://doi.org/{s.doi}" if s.doi else ""),
            "coverage": s.coverage, "read_at": s.text_url, "found_by": s.found_by}


def _claim_info(c, sources: dict) -> dict:
    s = sources.get(c.source_id)
    return {"id": c.id, "subject": c.subject, "property": c.property,
            "value": c.value if not isinstance(c.value, float) else float(f"{c.value:.6g}"),
            "unit": c.unit, "tier": c.tier, "method": c.method, "agent": c.agent,
            "verified": c.verified, "snippet": c.snippet,
            "conditions": {k: v for k, v in c.conditions.items()},
            "source": _source_info(s) if s else {"id": c.source_id, "kind": "", "title": ""}}


def claims_for(run_dir: Path, ids: set[int] | None = None) -> dict[int, dict]:
    """Claim details by id (all claims when `ids` is None)."""
    path = Path(run_dir) / "evidence.sqlite"
    if not path.exists():
        return {}
    store = EvidenceStore(path)
    try:
        sources = {s.id: s for s in store.sources()}
        return {c.id: _claim_info(c, sources) for c in store.claims()
                if ids is None or c.id in ids}
    finally:
        store.close()


def script_json(data) -> str:
    """JSON safe to place inside a <script type="application/json"> element."""
    return json.dumps(data).replace("</", "<\\/").replace("<!--", "<\\!--")


def _source_label(s) -> str:
    if s.kind == "database":
        return s.id.replace(":", " ")
    if s.kind == "derived":
        return s.title or s.id
    title = s.title or s.doi or s.id
    return title if len(title) <= 60 else title[:57] + "…"


def _entity_kind(name: str) -> str:
    if name.startswith("context:"):
        return "context"
    if name.startswith("figure:"):
        return "figure"
    return "material"


def graph_data(run_dir: Path) -> dict:
    """Nodes and edges of a finished run's evidence graph.

    Nodes: candidates, other materials and forms, contexts and figures of merit, other entities
    named by relations (elements, precursors), and sources (papers, database entries, tools).
    Edges: evidence (a material and a source, carrying every claim between them), typed
    relations between entities (each backed by a claim), the composition a candidate is a form
    of, conclusions of chains (supported by claims), and traced second-hand values (between
    sources)."""
    run_dir = Path(run_dir)
    path = run_dir / "evidence.sqlite"
    if not path.exists():
        return {"nodes": [], "edges": []}
    candidates = json.loads((run_dir / "candidates.json").read_text()) \
        if (run_dir / "candidates.json").exists() else {}
    ranking = {s["id"]: s for s in json.loads((run_dir / "ranking.json").read_text())} \
        if (run_dir / "ranking.json").exists() else {}
    store = EvidenceStore(path)
    try:
        sources = {s.id: s for s in store.sources()}
        claims = {c.id: c for c in store.claims()}
        relations = store.relations()
    finally:
        store.close()
    nodes: dict[str, dict] = {}
    edges: dict[tuple, dict] = {}

    def node(nid: str, kind: str, label: str | None = None, **info) -> str:
        if nid not in nodes:
            nodes[nid] = {"id": nid, "kind": kind, "label": label or nid, **info}
        return nid

    def edge(a: str, b: str, kind: str, claim: int | None = None, label: str = "") -> None:
        e = edges.setdefault((a, b, kind, label), {"source": a, "target": b, "kind": kind,
                                                   "label": label, "claims": []})
        if claim is not None and claim not in e["claims"]:
            e["claims"].append(claim)

    for cid, c in candidates.items():
        r = ranking.get(cid, {})
        node(cid, "candidate", c.get("label") or cid, rank=r.get("rank"),
             score=r.get("score"), coverage=r.get("coverage"), origins=c.get("origins", []),
             roles=c.get("roles", []), exploration=c.get("exploration", ""),
             formula=c.get("formula"), mp_id=c.get("mp_id"), jarvis_id=c.get("jarvis_id"))
    claim_entity = re.compile(r"claim:(\d+)")
    path_claims = set()
    for c in claims.values():
        if c.property.startswith("path:"):
            path_claims.add(c.id)
            kind = "candidate" if c.subject in nodes else (
                "material" if c.conditions.get("route") else "hypothesis")
            node(c.subject, kind)
            continue
        if c.property.startswith(("relation:", "landscape:")) or c.subject.startswith("claim:"):
            continue                        # drawn below as typed edges between entities
        node(c.subject, _entity_kind(c.subject))
        s = sources.get(c.source_id)
        if s is None:
            continue
        node(s.id, s.kind or "source", _source_label(s), title=s.title, doi=s.doi or "",
             url=s.url or (f"https://doi.org/{s.doi}" if s.doi else ""), coverage=s.coverage,
             found_by=s.found_by)
        edge(c.subject, s.id, "evidence", c.id)
    for r in relations:
        a, b, t, cid = r["from_entity"], r["to_entity"], r["type"], r["claim_id"]
        if t == "supported_by":
            m = claim_entity.fullmatch(b)
            hop = claims.get(int(m[1])) if m else None
            if hop is not None:
                node(a, nodes.get(a, {}).get("kind", "hypothesis"))
                target = hop.subject
                node(target, nodes.get(target, {}).get("kind", _entity_kind(target)))
                if target != a:
                    edge(target, a, "supports", hop.id, "supports")
                if cid is not None:
                    nodes[a].setdefault("chains", [])
                    if cid not in nodes[a]["chains"]:
                        nodes[a]["chains"].append(cid)
            continue
        if t == "traced_to":
            ma, mb = claim_entity.fullmatch(a), claim_entity.fullmatch(b)
            second = claims.get(int(ma[1])) if ma else None
            first = claims.get(int(mb[1])) if mb else None
            if second and first and second.source_id in nodes and first.source_id in nodes:
                edge(second.source_id, first.source_id, "traced_to", cid, "traced to")
            continue
        node(a, nodes.get(a, {}).get("kind", _entity_kind(a)))
        node(b, nodes.get(b, {}).get("kind", _entity_kind(b)))
        edge(a, b, "relation", cid, t.replace("_", " "))
    for cid, c in candidates.items():           # a database form and its composition
        key = c.get("formula")
        if key and key != cid and key in nodes:
            edge(cid, key, "form", None, "form of")
    for (a, b, kind, label), e in edges.items():
        if kind == "evidence":
            props = sorted({claims[i].property for i in e["claims"] if i in claims})
            e["label"] = ", ".join(props[:3]) + (" …" if len(props) > 3 else "")
    degree: dict[str, int] = {}
    for e in edges.values():
        degree[e["source"]] = degree.get(e["source"], 0) + 1
        degree[e["target"]] = degree.get(e["target"], 0) + 1
    for n in nodes.values():
        n["degree"] = degree.get(n["id"], 0)
    return {"nodes": list(nodes.values()), "edges": list(edges.values())}
