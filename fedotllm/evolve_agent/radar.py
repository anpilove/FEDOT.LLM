"""Continuous AutoML Research & Ecosystem Radar for EvolveAgent.

Tracks fresh papers (arXiv + OpenAlex) and ecosystem library releases
(CatBoost, LightGBM, XGBoost, Optuna, AutoGluon, FLAML, scikit-learn) with:
- strict TabArena / BeyondArena / sealed_mvp_1h anti-leakage firewall
- deduplicated persistent state (`radar_state.json`) tracking what is NEW
- bounded prompt digest (`max_items`) to prevent prompt bloat
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re
from typing import Any

from .literature import _BLOCKED_BENCHMARK_RE, _http_get, search_arxiv, search_scientific_web
from .provider import scan_messages_for_leakage

DEFAULT_RADAR_QUERIES: tuple[str, ...] = (
    '"AutoML" AND (tabular OR pipeline OR evolutionary)',
    '"hyperparameter optimization" AND (tabular OR ensemble)',
    '"tabular" AND ("gradient boosting" OR "ensemble selection" OR "AutoML")',
    '"self-evolving" AND ("coding agent" OR "AutoML" OR "harness")',
)

_RELEVANCE_TERMS = (
    "automl",
    "tabular",
    "hyperparameter",
    "ensemble",
    "gradient boost",
    "catboost",
    "lightgbm",
    "xgboost",
    "evolutionary",
    "pipeline",
    "time series",
    "harness",
    "coding agent",
    "self-evolving",
    "bayesian optimization",
)

DEFAULT_ECOSYSTEM_REPOS: tuple[str, ...] = (
    "catboost/catboost",
    "microsoft/LightGBM",
    "dmlc/xgboost",
    "optuna/optuna",
    "autogluon/autogluon",
    "microsoft/FLAML",
    "scikit-learn/scikit-learn",
)

MAX_DIGEST_ITEMS = 10


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _utc_iso(dt: datetime | None = None) -> str:
    return (dt or _utc_now()).strftime("%Y-%m-%dT%H:%M:%SZ")


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _is_safe_text(text: str) -> bool:
    if _BLOCKED_BENCHMARK_RE.search(text or ""):
        return False
    try:
        scan_messages_for_leakage([{"role": "user", "content": text or ""}])
        return True
    except ValueError:
        return False


def _is_relevant_paper(title: str, abstract: str) -> bool:
    blob = f"{title} {abstract}".lower()
    return any(term in blob for term in _RELEVANCE_TERMS)


def fetch_github_latest_release(repo: str, *, timeout: int = 12) -> dict[str, Any] | None:
    """Fetch latest public GitHub release metadata for an ecosystem ML library."""
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo):
        raise ValueError(f"Invalid GitHub repo slug: {repo!r}")
    url = f"https://api.github.com/repos/{repo}/releases/latest"
    raw = json.loads(_http_get(url, timeout=timeout).decode("utf-8", errors="replace"))
    if not isinstance(raw, dict) or not raw.get("tag_name"):
        return None
    tag = str(raw.get("tag_name") or "").strip()
    name = str(raw.get("name") or tag).strip()
    published = str(raw.get("published_at") or "")[:10]
    body_raw = re.sub(r"\s+", " ", str(raw.get("body") or "")).strip()
    summary = body_raw[:320]
    if not _is_safe_text(f"{repo} {name} {summary}"):
        return None
    return {
        "id": f"gh:{repo}@{tag}",
        "kind": "release",
        "source": "github",
        "repo": repo,
        "tag": tag,
        "title": f"{repo} {name}",
        "published": published,
        "summary": summary,
        "url": str(raw.get("html_url") or f"https://github.com/{repo}/releases/tag/{tag}"),
    }


class AutoMLRadar:
    """Persistent, deduplicated, leak-free research & ecosystem radar."""

    def __init__(self, state_dir: Path, *, seed_state_path: Path | None = None):
        self.state_dir = Path(state_dir).resolve()
        self.state_path = self.state_dir / "radar_state.json"
        self.digest_path = self.state_dir / "radar_digest.md"
        self.state = self._load_or_init(seed_state_path)

    def _default_state(self) -> dict[str, Any]:
        return {
            "last_scan_utc": None,
            "seen_ids": [],
            "items": [],
            "scan_history": [],
        }

    def _load_or_init(self, seed_state_path: Path | None) -> dict[str, Any]:
        if self.state_path.is_file():
            loaded = json.loads(self.state_path.read_text(encoding="utf-8"))
            scan_messages_for_leakage([{"role": "system", "content": json.dumps(loaded, ensure_ascii=False)}])
            return loaded
        if seed_state_path is not None and Path(seed_state_path).is_file():
            loaded = json.loads(Path(seed_state_path).read_text(encoding="utf-8"))
            scan_messages_for_leakage([{"role": "system", "content": json.dumps(loaded, ensure_ascii=False)}])
            return loaded
        return self._default_state()

    def scan(
        self,
        *,
        queries: tuple[str, ...] = DEFAULT_RADAR_QUERIES,
        repos: tuple[str, ...] = DEFAULT_ECOSYSTEM_REPOS,
        days_back: int = 90,
        per_query: int = 3,
        include_releases: bool = True,
    ) -> dict[str, Any]:
        """Poll arXiv, OpenAlex, and ecosystem GitHub releases for fresh items."""
        now = _utc_now()
        cutoff = (now - timedelta(days=max(1, int(days_back)))).date().isoformat()
        from_year = max(2023, (now - timedelta(days=max(30, int(days_back)))).year)

        seen: set[str] = set(self.state.get("seen_ids") or [])
        existing_by_id: dict[str, dict[str, Any]] = {
            str(it["id"]): it for it in (self.state.get("items") or []) if isinstance(it, dict) and it.get("id")
        }
        new_items: list[dict[str, Any]] = []
        errors: list[str] = []

        # 1. Fresh arXiv papers (ML/AI categories + relevance filter)
        for q in queries:
            try:
                arxiv_q = f"({q}) AND (cat:cs.LG OR cat:stat.ML OR cat:cs.AI)"
                res = search_arxiv(arxiv_q, max_results=per_query * 2, mode="general", sort_by="recent", timeout=15)
                for p in res.get("papers") or []:
                    aid = str(p.get("arxiv_id") or "").strip()
                    pub = str(p.get("published") or "")[:10]
                    if not aid or (pub and pub < cutoff):
                        continue
                    item_id = f"arxiv:{aid}"
                    title = str(p.get("title") or "").strip()
                    abstract = str(p.get("abstract") or "")[:360]
                    if not _is_safe_text(f"{title} {abstract}") or not _is_relevant_paper(title, abstract):
                        continue
                    item = {
                        "id": item_id,
                        "kind": "paper",
                        "source": "arxiv",
                        "arxiv_id": aid,
                        "title": title,
                        "published": pub,
                        "query": q,
                        "summary": abstract,
                        "url": str(p.get("url") or f"https://arxiv.org/abs/{aid}"),
                    }
                    if item_id not in seen:
                        new_items.append(item)
                        seen.add(item_id)
                    existing_by_id[item_id] = item
            except Exception as exc:
                errors.append(f"arxiv({q[:30]}): {type(exc).__name__}: {str(exc)[:120]}")

        # 2. Fresh peer-reviewed / OpenReview / venue papers via OpenAlex
        for q in queries:
            try:
                oa_q = re.sub(r'\b(AND|OR|NOT)\b|[()"]', " ", q)
                oa_q = re.sub(r"\s+", " ", oa_q).strip()
                res = search_scientific_web(
                    oa_q,
                    max_results=per_query,
                    from_year=from_year,
                    sort_by="relevance",
                    mode="general",
                    timeout=15,
                )
                for p in res.get("papers") or []:
                    oid = str(p.get("arxiv_id") or p.get("openalex_id") or "").strip()
                    pub = str(p.get("published") or "")[:10]
                    if not oid or (pub and len(pub) == 10 and pub < cutoff):
                        continue
                    item_id = f"arxiv:{p['arxiv_id']}" if p.get("arxiv_id") else f"openalex:{oid}"
                    title = str(p.get("title") or "").strip()
                    abstract = str(p.get("abstract") or "")[:360]
                    venue = str(p.get("venue") or "unknown")
                    if not _is_safe_text(f"{title} {abstract} {venue}") or not _is_relevant_paper(title, abstract):
                        continue
                    item = {
                        "id": item_id,
                        "kind": "paper",
                        "source": "openalex",
                        "arxiv_id": p.get("arxiv_id"),
                        "venue": venue,
                        "title": title,
                        "published": pub,
                        "query": q,
                        "summary": abstract,
                        "url": str(p.get("url") or ""),
                    }
                    if item_id not in seen:
                        new_items.append(item)
                        seen.add(item_id)
                    existing_by_id.setdefault(item_id, item)
            except Exception as exc:
                errors.append(f"openalex({q[:30]}): {type(exc).__name__}: {str(exc)[:120]}")

        # 3. Ecosystem library releases (CatBoost, LightGBM, XGBoost, Optuna, AutoGluon, FLAML, sklearn)
        if include_releases:
            for repo in repos:
                try:
                    rel = fetch_github_latest_release(repo, timeout=12)
                    if not rel:
                        continue
                    item_id = rel["id"]
                    if item_id not in seen:
                        new_items.append(rel)
                        seen.add(item_id)
                    existing_by_id[item_id] = rel
                except Exception as exc:
                    errors.append(f"github({repo}): {type(exc).__name__}: {str(exc)[:120]}")

        merged = list(existing_by_id.values())
        merged.sort(key=lambda it: (str(it.get("published") or ""), str(it.get("id") or "")), reverse=True)
        merged = merged[:80]

        self.state["last_scan_utc"] = _utc_iso(now)
        self.state["seen_ids"] = sorted(seen)[-500:]
        self.state["items"] = merged
        history = list(self.state.get("scan_history") or [])
        history.append(
            {
                "utc": self.state["last_scan_utc"],
                "days_back": int(days_back),
                "new_items": len(new_items),
                "total_items": len(merged),
                "errors_count": len(errors),
            }
        )
        self.state["scan_history"] = history[-30:]

        digest_md = self.render_prompt_block(max_items=MAX_DIGEST_ITEMS)
        scan_messages_for_leakage([{"role": "system", "content": json.dumps(self.state, ensure_ascii=False)}])
        _atomic_write_json(self.state_path, self.state)
        self.digest_path.parent.mkdir(parents=True, exist_ok=True)
        self.digest_path.write_text(digest_md + "\n", encoding="utf-8")

        return {
            "last_scan_utc": self.state["last_scan_utc"],
            "new_items_count": len(new_items),
            "total_items": len(merged),
            "errors": errors,
            "state_path": str(self.state_path),
            "digest_path": str(self.digest_path),
        }

    def render_prompt_block(self, *, max_items: int = MAX_DIGEST_ITEMS) -> str:
        """Render a concise, bounded digest of recent papers & ecosystem releases for LLM prompts."""
        items = list(self.state.get("items") or [])
        if not items:
            return ""
        papers = [it for it in items if it.get("kind") == "paper"]
        releases = [it for it in items if it.get("kind") == "release"]

        max_rel = min(3, len(releases))
        max_pap = max(1, max_items - max_rel)
        selected_papers = papers[:max_pap]
        selected_releases = releases[:max_rel]

        lines = [
            f"## Live AutoML Radar (Last Scan: {self.state.get('last_scan_utc') or 'n/a'})",
            "Recent verified papers & ecosystem updates (filtered by benchmark firewall; use `read_arxiv_paper` for full arXiv text):",
        ]
        if selected_papers:
            lines.append("### Recent Papers")
            for p in selected_papers:
                tag = f"arXiv:{p['arxiv_id']}" if p.get("arxiv_id") else str(p.get("venue") or p.get("source"))
                summary = str(p.get("summary") or "").strip()
                snippet = f" — {summary[:180]}..." if summary else ""
                lines.append(f"- [{p.get('published') or '?'}] **{p['title']}** (`{tag}`){snippet}")
        if selected_releases:
            lines.append("### Recent Ecosystem Releases")
            for r in selected_releases:
                summary = str(r.get("summary") or "").strip()
                snippet = f" — {summary[:140]}..." if summary else ""
                lines.append(f"- [{r.get('published') or '?'}] **{r['title']}**{snippet}")

        block = "\n".join(lines)
        scan_messages_for_leakage([{"role": "system", "content": block}])
        return block
