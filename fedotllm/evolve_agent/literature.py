"""Live arXiv & OpenAlex literature search and paper reader with TabArena firewall."""
from datetime import datetime, timezone
from html.parser import HTMLParser
import json
from pathlib import Path
import re
from typing import Any
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

from .dev_suite import HOLDOUT_DENYLIST, TABARENA_DENYLIST

_ARXIV_API = "https://export.arxiv.org/api/query"
_OPENALEX_API = "https://api.openalex.org/works"
_ATOM_NS = {"atom": "http://www.w3.org/2005/Atom"}
_BLOCKED_BENCHMARK_RE = re.compile(r"\b(tabarena|tab-arena|beyondarena|sealed_mvp_1h)\b", re.IGNORECASE)


class _HTMLTextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._skip = False
        self._chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in ("script", "style", "nav", "header", "footer"):
            self._skip = True
        elif tag in ("p", "h1", "h2", "h3", "h4", "li", "br", "section", "div"):
            self._chunks.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in ("script", "style", "nav", "header", "footer"):
            self._skip = False

    def handle_data(self, data: str) -> None:
        if not self._skip:
            text = data.strip()
            if text:
                self._chunks.append(text + " ")

    def text(self) -> str:
        raw = "".join(self._chunks)
        raw = re.sub(r"[ \t]+", " ", raw)
        raw = re.sub(r"\n{3,}", "\n\n", raw)
        return raw.strip()


def _check_query_firewall(query: str, *, mode: str = "general") -> None:
    if mode != "general":
        return
    q_low = query.lower()
    if _BLOCKED_BENCHMARK_RE.search(q_low):
        raise ValueError(
            "Firewall blocked query referencing held-out benchmark (TabArena/BeyondArena/sealed) in general mode. "
            "Search for AutoML / tabular ML methods instead."
        )
    for name in TABARENA_DENYLIST | HOLDOUT_DENYLIST:
        if len(name) >= 7:
            if name in q_low:
                raise ValueError(
                    f"Firewall blocked query referencing held-out benchmark dataset {name!r} in general mode."
                )
        elif name and re.search(rf"(?<![a-z0-9]){re.escape(name)}(?![a-z0-9])", q_low):
            raise ValueError(
                f"Firewall blocked query referencing held-out benchmark dataset {name!r} in general mode."
            )


def _reconstruct_openalex_abstract(inverted_index: Any) -> str:
    """Reconstruct plain-text abstract from OpenAlex's word->positions inverted index."""
    if not isinstance(inverted_index, dict) or not inverted_index:
        return ""
    pairs: list[tuple[int, str]] = []
    for word, positions in inverted_index.items():
        if not isinstance(positions, list):
            continue
        for pos in positions:
            if isinstance(pos, int):
                pairs.append((pos, str(word)))
    if not pairs:
        return ""
    pairs.sort(key=lambda item: item[0])
    return re.sub(r"\s+", " ", " ".join(w for _, w in pairs)).strip()


def _extract_arxiv_id_from_work(work: dict[str, Any]) -> str | None:
    """Extract arXiv ID if any OpenAlex location/ID points to arXiv."""
    candidates: list[str] = []
    ids_obj = work.get("ids") if isinstance(work.get("ids"), dict) else {}
    for val in ids_obj.values():
        if isinstance(val, str):
            candidates.append(val)
    for loc in work.get("locations") or []:
        if isinstance(loc, dict):
            for key in ("landing_page_url", "pdf_url"):
                val = loc.get(key)
                if isinstance(val, str):
                    candidates.append(val)
    for text in candidates:
        m = re.search(r"arxiv\.org/(?:abs|pdf|html)/([0-9]{4}\.[0-9]{4,5}(?:v[0-9]+)?)", text, re.IGNORECASE)
        if m:
            return m.group(1)
    return None


def search_scientific_web(
    query: str,
    *,
    max_results: int = 5,
    from_year: int | None = 2023,
    sort_by: str = "relevance",
    mode: str = "general",
    timeout: int = 15,
) -> dict[str, Any]:
    """Search OpenAlex scientific literature (NeurIPS, ICML, ICLR, OpenReview, Nature,
    Springer, ACM, IEEE, AutoML Conf, arXiv) with strict TabArena/BeyondArena firewall.
    """
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")
    _check_query_firewall(query, mode=mode)
    max_results = max(1, min(int(max_results), 10))

    today_iso = datetime.now(timezone.utc).date().isoformat()
    filters = [f"to_publication_date:{today_iso}", "type:article|preprint"]
    if from_year is not None:
        filters.insert(0, f"from_publication_date:{int(from_year)}-01-01")
    clean_q = query.strip().replace(",", " ")
    filters.append(f"title_and_abstract.search:{clean_q}")
    params: dict[str, Any] = {
        "filter": ",".join(filters),
        "per-page": min(max_results * 2, 20),
    }
    if sort_by == "recent":
        params["sort"] = "publication_date:desc"
    elif sort_by == "cited":
        params["sort"] = "cited_by_count:desc"

    url = f"{_OPENALEX_API}?{urllib.parse.urlencode(params)}"
    raw = json.loads(_http_get(url, timeout=timeout).decode("utf-8", errors="replace"))

    papers: list[dict[str, Any]] = []
    for work in raw.get("results") or []:
        if not isinstance(work, dict):
            continue
        title = re.sub(r"\s+", " ", str(work.get("display_name") or work.get("title") or "").strip())
        if not title:
            continue
        abstract = _reconstruct_openalex_abstract(work.get("abstract_inverted_index"))
        primary_loc = work.get("primary_location") if isinstance(work.get("primary_location"), dict) else {}
        source_obj = primary_loc.get("source") if isinstance(primary_loc.get("source"), dict) else {}
        venue = str(source_obj.get("display_name") or "").strip()

        if mode == "general" and _BLOCKED_BENCHMARK_RE.search(f"{title} {abstract} {venue}"):
            continue

        authors = []
        for auth in (work.get("authorships") or [])[:5]:
            if isinstance(auth, dict):
                a_obj = auth.get("author") if isinstance(auth.get("author"), dict) else {}
                name = str(a_obj.get("display_name") or "").strip()
                if name:
                    authors.append(name)

        doi = str(work.get("doi") or "").strip() or None
        landing = str(primary_loc.get("landing_page_url") or "").strip() or doi or str(work.get("id") or "")
        arxiv_id = _extract_arxiv_id_from_work(work)
        papers.append(
            {
                "openalex_id": str(work.get("id") or "").rsplit("/", 1)[-1],
                "doi": doi,
                "arxiv_id": arxiv_id,
                "title": title,
                "published": str(work.get("publication_date") or work.get("publication_year") or ""),
                "venue": venue or "unknown",
                "cited_by_count": int(work.get("cited_by_count") or 0),
                "authors": authors,
                "abstract": abstract[:1200],
                "url": landing,
            }
        )
        if len(papers) >= max_results:
            break

    return {"source": "openalex", "query": query, "count": len(papers), "papers": papers}


def _http_get(url: str, *, timeout: int = 15) -> bytes:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "FEDOT-EvolveAgent/1.0 (AutoML research)"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def search_arxiv(
    query: str,
    *,
    max_results: int = 5,
    mode: str = "general",
    sort_by: str = "relevance",
    timeout: int = 15,
) -> dict[str, Any]:
    """Search live arXiv API for modern AutoML / tabular ML papers."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")
    _check_query_firewall(query, mode=mode)
    max_results = max(1, min(int(max_results), 10))
    sort_param = "submittedDate" if sort_by == "recent" else "relevance"
    q_raw = query.strip()
    search_expr = q_raw if any(tok in q_raw for tok in ("cat:", "ti:", "abs:", "all:")) else f"all:{q_raw}"
    params = urllib.parse.urlencode(
        {
            "search_query": search_expr,
            "start": 0,
            "max_results": max_results,
            "sortBy": sort_param,
            "sortOrder": "descending",
        }
    )
    xml_bytes = _http_get(f"{_ARXIV_API}?{params}", timeout=timeout)
    root = ET.fromstring(xml_bytes)

    papers: list[dict[str, Any]] = []
    for entry in root.findall("atom:entry", _ATOM_NS):
        raw_id = (entry.findtext("atom:id", default="", namespaces=_ATOM_NS) or "").strip()
        arxiv_id = raw_id.rsplit("/abs/", 1)[-1] if "/abs/" in raw_id else raw_id
        title = re.sub(
            r"\s+", " ", (entry.findtext("atom:title", default="", namespaces=_ATOM_NS) or "").strip()
        )
        summary = re.sub(
            r"\s+", " ", (entry.findtext("atom:summary", default="", namespaces=_ATOM_NS) or "").strip()
        )
        published = (entry.findtext("atom:published", default="", namespaces=_ATOM_NS) or "")[:10]
        authors = [
            (a.findtext("atom:name", default="", namespaces=_ATOM_NS) or "").strip()
            for a in entry.findall("atom:author", _ATOM_NS)[:5]
        ]
        if mode == "general" and "tabarena" in (title + " " + summary).lower():
            continue
        papers.append(
            {
                "arxiv_id": arxiv_id,
                "title": title,
                "published": published,
                "authors": authors,
                "abstract": summary[:1200],
                "url": f"https://arxiv.org/abs/{arxiv_id}",
            }
        )
    return {"query": query, "count": len(papers), "papers": papers}


def read_arxiv_paper(
    arxiv_id: str,
    *,
    cache_dir: Path | None = None,
    mode: str = "general",
    max_chars: int = 16000,
    timeout: int = 20,
) -> dict[str, Any]:
    """Fetch and extract readable sections of an arXiv paper (HTML preferred, abstract fallback)."""
    clean_id = re.sub(r"^https?://arxiv\.org/(abs|html|pdf)/", "", str(arxiv_id).strip())
    clean_id = clean_id.removesuffix(".pdf").strip("/")
    if not re.fullmatch(r"[0-9]{4}\.[0-9]{4,5}(v[0-9]+)?|[a-z-]+/[0-9]{7}(v[0-9]+)?", clean_id):
        raise ValueError(f"Invalid arXiv identifier: {arxiv_id!r}")

    cache_file = None
    if cache_dir is not None:
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        safe_name = clean_id.replace("/", "_")
        cache_file = cache_dir / f"{safe_name}.json"
        if cache_file.is_file():
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            if mode == "general" and "tabarena" in cached.get("title", "").lower():
                raise ValueError("Blocked reading TabArena benchmark paper in general mode")
            return cached

    meta_xml = _http_get(f"{_ARXIV_API}?id_list={urllib.parse.quote(clean_id)}", timeout=timeout)
    root = ET.fromstring(meta_xml)
    entry = root.find("atom:entry", _ATOM_NS)
    title = ""
    abstract = ""
    published = ""
    if entry is not None:
        title = re.sub(
            r"\s+", " ", (entry.findtext("atom:title", default="", namespaces=_ATOM_NS) or "").strip()
        )
        abstract = re.sub(
            r"\s+", " ", (entry.findtext("atom:summary", default="", namespaces=_ATOM_NS) or "").strip()
        )
        published = (entry.findtext("atom:published", default="", namespaces=_ATOM_NS) or "")[:10]
    if mode == "general" and "tabarena" in (title + " " + abstract).lower():
        raise ValueError("Blocked reading TabArena benchmark paper in general mode")

    body_text = ""
    source = "abstract_only"
    try:
        html_bytes = _http_get(f"https://arxiv.org/html/{clean_id}", timeout=timeout)
        parser = _HTMLTextExtractor()
        parser.feed(html_bytes.decode("utf-8", errors="replace"))
        extracted = parser.text()
        if len(extracted) > len(abstract) + 200:
            candidate_body = extracted[:max_chars]
            if mode == "general" and re.search(r"\b(tabarena|beyondarena)\b", candidate_body, re.IGNORECASE):
                raise ValueError("Blocked reading paper body referencing held-out benchmark in general mode")
            body_text = candidate_body
            source = "arxiv_html"
    except ValueError:
        raise
    except Exception:
        pass

    result = {
        "arxiv_id": clean_id,
        "title": title,
        "published": published,
        "source": source,
        "abstract": abstract,
        "content": body_text or abstract,
        "truncated": bool(body_text and len(body_text) >= max_chars),
    }
    if cache_file is not None:
        cache_file.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result
