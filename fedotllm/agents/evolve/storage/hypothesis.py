from __future__ import annotations

import ast
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from fedotllm.agents.evolve.types import PatchCandidate


@dataclass(frozen=True)
class Hypothesis:
    id: str
    parent_id: str | None
    lead: dict
    claim: str
    expected_effect: str


@dataclass
class ExperimentRecord:
    hypothesis_id: str
    experiment_hash: str
    patch: dict
    tests: dict
    dev_scores: dict
    feedback: str
    revision: int = 1
    schema_version: int = 1


def normalized_patch_hash(
    candidate: PatchCandidate,
    source_hash: str,
    *,
    checkout: Path | None = None,
) -> str:
    """Identify an edit, or its normalized applied source state.

    LLMs often express the same replacement with a wider SEARCH block or an
    equivalent JSON number such as ``1e-4`` instead of ``0.0001``.  Once a
    candidate has been applied, hashing the resulting touched files catches
    those exact semantic duplicates.  The edit-based fallback preserves
    compatibility for callers that deduplicate before creating a checkout.
    """

    if checkout is not None:
        resulting_files: list[tuple[str, str]] = []
        edits_by_file: dict[str, list[str]] = {}
        for edit in candidate.edits:
            edits_by_file.setdefault(edit.file_path.strip(), []).append(edit.new_code)
        for file_path in sorted(edits_by_file):
            target = checkout / file_path
            if not target.is_file():
                break
            text = target.read_text(encoding="utf-8")
            # Some unit/integration callers stub ``fix_lead`` and return an
            # unapplied candidate.  In that case the stock file state says
            # nothing about this edit, so retain the edit-based identity.
            if any(replacement not in text for replacement in edits_by_file[file_path]):
                break
            if target.suffix == ".json":
                try:
                    value = json.loads(text)
                except json.JSONDecodeError:
                    pass
                else:
                    text = json.dumps(
                        value,
                        ensure_ascii=False,
                        sort_keys=True,
                        separators=(",", ":"),
                    )
            resulting_files.append((file_path, text))
        else:
            payload = json.dumps(
                {"source_hash": source_hash, "resulting_files": resulting_files},
                ensure_ascii=False,
                sort_keys=True,
            )
            return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    edits = sorted(
        (
            edit.file_path.strip(),
            "\n".join(line.rstrip() for line in edit.old_code.strip().splitlines()),
            "\n".join(line.rstrip() for line in edit.new_code.strip().splitlines()),
        )
        for edit in candidate.edits
    )
    payload = json.dumps(
        {"source_hash": source_hash, "edits": edits},
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def as_row(value) -> dict:
    return asdict(value)


def behavior_probe_fingerprint(code: str) -> str:
    """Identify the diagnostic independently of source edits and formatting."""

    code = (code or "").strip()
    try:
        payload = ast.dump(ast.parse(code), include_attributes=False)
    except SyntaxError:
        payload = code
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class HypothesisMemory:
    """Cross-run unmeasured hypotheses on the common durable journal.

    This is model-facing discovery memory, not a store for FINAL decisions.
    Exact normalized intent deduplication is deterministic; semantic novelty
    still requires a separate model/reviewer check.
    """

    def __init__(self, root):
        import os

        self.root = Path(root).expanduser().absolute()
        if any(p.is_symlink() for p in (self.root, *self.root.parents)):
            raise ValueError("memory path must not contain symlinks")
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        if self.root.stat().st_uid != os.geteuid() or self.root.stat().st_mode & 0o022:
            raise ValueError("memory must be owned and not publicly writable")
        self.path = self.root / "hypotheses.jsonl"
        self.lock = self.root / ".memory.lock"

    @staticmethod
    def _digest(value):
        return hashlib.sha256(
            json.dumps(
                value, sort_keys=True, separators=(",", ":"), allow_nan=False
            ).encode()
        ).hexdigest()

    @classmethod
    def _identity(cls, record):
        import re

        if record.get("status") != "not_measured":
            raise ValueError(
                "memory accepts unmeasured hypotheses only; FINAL is excluded"
            )
        data = record["hypothesis"]
        intent = {}
        for name in ("mechanism", "intervention"):
            value = data[name]
            if not isinstance(value, str) or not value.strip():
                raise ValueError("nonempty hypothesis intent required")
            intent[name] = re.sub(r"\s+", " ", value.strip().casefold())
        return cls._digest(intent)

    def _transaction(self):
        from contextlib import contextmanager
        import os
        import fcntl

        @contextmanager
        def locked():
            if self.path.is_symlink() or any(
                p.is_symlink() for p in (self.root, *self.root.parents)
            ):
                raise ValueError("redirected memory journal")
            fd = os.open(self.lock, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX)
                yield
            finally:
                os.close(fd)

        return locked()

    @staticmethod
    def _review(review):
        if not isinstance(review, dict) or review.get("scope") not in {
            "mechanism",
            "dev",
        }:
            raise ValueError("FINAL feedback is excluded from model-facing memory")
        if set(review) != {"scope", "status", "reason"} or any(
            not isinstance(v, str) or not v.strip() for v in review.values()
        ):
            raise ValueError("bounded DEV review fields required")
        if review["status"] not in {
            "not_evaluated",
            "reproduced",
            "refuted",
            "deprioritized",
            "supported",
            "uncertain",
            "needs_validation",
        }:
            raise ValueError("unknown DEV review status")
        return {key: value[:1500] for key, value in review.items()}

    def _rows(self):
        from .journal import read_jsonl

        rows = read_jsonl(self.path, strict=True)
        seen = set()
        for row in rows:
            if row.get("event") == "hypothesis_remembered":
                if (
                    row.get("record_hash") != self._digest(row["record"])
                    or row.get("id") != self._identity(row["record"])
                    or row["id"] in seen
                ):
                    raise ValueError("corrupt hypothesis memory record")
                seen.add(row["id"])
            elif row.get("event") == "dev_review":
                if row.get("id") not in seen or row.get("review_hash") != self._digest(
                    row["review"]
                ):
                    raise ValueError("corrupt memory review")
                self._review(row["review"])
            else:
                raise ValueError("unknown memory event; no implicit archive imports")
        return rows

    def record_dev_review(self, identity, review):
        from .journal import append_journal

        review = self._review(review)
        with self._transaction():
            if not any(row["id"] == identity for row in self._rows()):
                raise ValueError("unknown memory hypothesis")
            append_journal(
                self.path,
                {
                    "event": "dev_review",
                    "id": identity,
                    "review": review,
                    "review_hash": self._digest(review),
                },
            )

    @staticmethod
    def _scope_review(review):
        if (
            not isinstance(review, dict)
            or set(review)
            not in (
                {"decision", "causal_reason", "code_targets"},
                {
                    "decision",
                    "causal_reason",
                    "code_targets",
                    "is_only_contract_repair",
                },
            )
            or review["decision"] not in {"mechanism_level", "local", "uncertain"}
            or not isinstance(review["causal_reason"], str)
            or not review["causal_reason"].strip()
            or not isinstance(review["code_targets"], list)
        ):
            raise ValueError("invalid broad scope review in hypothesis memory")
        if (
            "is_only_contract_repair" in review
            and review["is_only_contract_repair"] is not None
            and type(review["is_only_contract_repair"]) is not bool
        ):
            raise ValueError("invalid contract-repair review flag")
        for target in review["code_targets"]:
            if (
                not isinstance(target, dict)
                or set(target) != {"file_path", "line"}
                or not isinstance(target["file_path"], str)
                or type(target["line"]) is not int
                or target["line"] < 1
            ):
                raise ValueError("invalid broad scope code target")
        return review

    def remember(self, record):
        from .journal import append_journal

        # Copy before hashing and publication; callers may reuse their dictionaries.
        record = json.loads(json.dumps(record, allow_nan=False))
        if record.get("scope_review") is not None:
            self._scope_review(record["scope_review"])
        identity = self._identity(record)
        with self._transaction():
            if any(row["id"] == identity for row in self._rows()):
                return identity, False
            append_journal(
                self.path,
                {
                    "event": "hypothesis_remembered",
                    "id": identity,
                    "record": record,
                    "record_hash": self._digest(record),
                },
            )
        return identity, True

    def origin(self, identity):
        """Identify an idempotent publication from this exact discovery attempt."""
        with self._transaction():
            for row in self._rows():
                if row["event"] == "hypothesis_remembered" and row["id"] == identity:
                    return {
                        key: row["record"].get(key)
                        for key in ("run_ref", "discovery_attempt")
                    }
        return None

    def _cards(self):
        with self._transaction():
            rows = self._rows()
        reviews = {
            row["id"]: row["review"] for row in rows if row["event"] == "dev_review"
        }
        result = []
        for row in rows:
            if row["event"] != "hypothesis_remembered":
                continue
            record = row["record"]
            data = record["hypothesis"]
            site = record["source_context"]["opened_site"]
            result.append(
                {
                    "id": row["id"],
                    "source_hash": record["source_hash"],
                    "file_path": site["file_path"],
                    "line": site["line"],
                    "hypothesis": data["hypothesis"][:1500],
                    "mechanism": data["mechanism"][:1500],
                    "intervention": data["intervention"][:1500],
                    "status": "not_measured",
                    "run_ref": record.get("run_ref"),
                }
            )
            if record.get("scope_review") is not None:
                scope_review = self._scope_review(record["scope_review"])
                result[-1]["scope_review"] = {
                    "decision": scope_review["decision"],
                    "causal_reason": scope_review["causal_reason"][:1500],
                    "code_targets": scope_review["code_targets"],
                }
                if "is_only_contract_repair" in scope_review:
                    result[-1]["scope_review"]["is_only_contract_repair"] = (
                        scope_review["is_only_contract_repair"]
                    )
            review = reviews.get(row["id"], record.get("dev_review"))
            if isinstance(review, dict) and review.get("scope") in {"mechanism", "dev"}:
                result[-1]["dev_review"] = {
                    key: str(review.get(key, ""))[:1500]
                    for key in ("scope", "status", "reason")
                }
        return result

    def context(self, limit=20):
        if type(limit) is not int or not 0 <= limit <= 200:
            raise ValueError("bounded integer memory limit required")
        return self._cards()[-limit:] if limit else []

    def context_pages(self, page_size=50):
        """Cover all cards, oldest first, with bounded model-context pages."""
        if type(page_size) is not int or not 1 <= page_size <= 200:
            raise ValueError("bounded positive memory page size required")
        cards = self._cards()
        return [
            cards[start : start + page_size]
            for start in range(0, len(cards), page_size)
        ]
