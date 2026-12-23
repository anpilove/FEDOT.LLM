"""Isolated FEDOT workspace for editing, searching, diffing, and exporting candidates."""
import ast
import difflib
import json
from pathlib import Path
import re
import shutil
from typing import Any


def _validate_relpath(relpath: str, *, allow_prefix: str | None = None) -> str:
    if not isinstance(relpath, str) or not relpath.strip():
        raise ValueError("Path must be a non-empty string")
    clean = relpath.strip().lstrip("./")
    parts = Path(clean).parts
    if not parts or Path(clean).is_absolute() or any(p in ("..", "") for p in parts):
        raise ValueError(f"Invalid relative path: {relpath!r}")
    if allow_prefix and not clean.startswith(allow_prefix):
        raise ValueError(f"Path {clean!r} must stay under {allow_prefix!r}")
    return clean


def _snapshot_tree(root: Path, subdir: str = "fedot") -> dict[str, bytes]:
    base = root / subdir
    if not base.is_dir():
        raise FileNotFoundError(f"Missing {subdir}/ directory under {root}")
    files: dict[str, bytes] = {}
    for path in sorted(base.rglob("*")):
        if not path.is_file() or path.is_symlink():
            continue
        rel = path.relative_to(root).as_posix()
        if "__pycache__" in path.parts or rel.endswith((".pyc", ".pyo")):
            continue
        files[rel] = path.read_bytes()
    return files


class FedotWorkspace:
    """Manages an editable candidate copy of FEDOT alongside read-only stock & golem."""

    def __init__(
        self,
        stock_root: Path,
        work_dir: Path,
        *,
        golem_root: Path | None = None,
    ):
        self.stock_root = Path(stock_root).resolve(strict=True)
        self.work_dir = Path(work_dir).resolve()
        self.candidate_root = self.work_dir / "fedot_source"
        self.golem_root = Path(golem_root).resolve() if golem_root is not None else None

        self._stock_files = _snapshot_tree(self.stock_root, "fedot")
        self._golem_files: dict[str, bytes] = {}
        if self.golem_root is not None and self.golem_root.is_dir():
            for path in sorted(self.golem_root.rglob("*.py")):
                if not path.is_file() or "__pycache__" in path.parts:
                    continue
                rel = "golem/" + path.relative_to(self.golem_root).as_posix()
                self._golem_files[rel] = path.read_bytes()

        self._materialize_stock()

    def _materialize_stock(self) -> None:
        if self.candidate_root.exists():
            shutil.rmtree(self.candidate_root)
        self.candidate_root.mkdir(parents=True, exist_ok=True)
        for rel, raw in self._stock_files.items():
            target = self.candidate_root / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(raw)
        for meta in ("setup.py", "pyproject.toml", "requirements.txt"):
            src = self.stock_root / meta
            if src.is_file():
                shutil.copy2(src, self.candidate_root / meta)

    def _current_files(self) -> dict[str, bytes]:
        return _snapshot_tree(self.candidate_root, "fedot")

    def list_files(self, prefix: str = "fedot/", scope: str = "fedot", limit: int = 300) -> dict[str, Any]:
        if scope == "golem":
            if not self._golem_files:
                return {"error": "golem source root is not configured or unavailable", "files": []}
            raw_prefix = "" if prefix in ("fedot/", "fedot") else prefix
            norm = raw_prefix if raw_prefix.startswith("golem/") else "golem/" + raw_prefix.lstrip("/")
            matches = sorted(p for p in self._golem_files if p.startswith(norm))
        elif scope == "fedot":
            norm = prefix if prefix.startswith("fedot/") else "fedot/" + prefix.lstrip("/")
            matches = sorted(p for p in self._current_files() if p.startswith(norm))
        else:
            raise ValueError(f"Unknown scope {scope!r}; expected 'fedot' or 'golem'")
        truncated = len(matches) > limit
        return {
            "scope": scope,
            "prefix": norm,
            "total": len(matches),
            "truncated": truncated,
            "files": matches[:limit],
        }

    def search_code(
        self,
        pattern: str,
        *,
        prefix: str = "fedot/",
        scope: str = "fedot",
        max_matches: int = 50,
    ) -> dict[str, Any]:
        if not pattern:
            raise ValueError("Search pattern must be non-empty")
        try:
            regex = re.compile(pattern)
        except re.error as exc:
            raise ValueError(f"Invalid regex {pattern!r}: {exc}") from exc

        if scope == "golem":
            if not self._golem_files:
                return {"error": "golem source root is not configured or unavailable", "matches": []}
            raw_prefix = "" if prefix in ("fedot/", "fedot") else prefix
            norm = raw_prefix if raw_prefix.startswith("golem/") else "golem/" + raw_prefix.lstrip("/")
            files = {p: b for p, b in self._golem_files.items() if p.startswith(norm)}
        elif scope == "fedot":
            norm = prefix if prefix.startswith("fedot/") else "fedot/" + prefix.lstrip("/")
            files = {p: b for p, b in self._current_files().items() if p.startswith(norm)}
        else:
            raise ValueError(f"Unknown scope {scope!r}; expected 'fedot' or 'golem'")

        matches: list[dict[str, Any]] = []
        for rel in sorted(files):
            if not rel.endswith((".py", ".txt", ".yaml", ".yml", ".json")):
                continue
            text = files[rel].decode("utf-8", errors="replace")
            for lineno, line in enumerate(text.splitlines(), start=1):
                if regex.search(line):
                    matches.append({"path": rel, "line": lineno, "text": line[:240]})
                    if len(matches) >= max_matches:
                        return {"matches": matches, "truncated": True}
        return {"matches": matches, "truncated": False}

    def read_file(
        self,
        path: str,
        *,
        start_line: int = 1,
        end_line: int = 200,
        scope: str = "fedot",
    ) -> dict[str, Any]:
        clean = _validate_relpath(path)
        if scope == "golem" or clean.startswith("golem/"):
            rel = clean if clean.startswith("golem/") else "golem/" + clean
            if rel not in self._golem_files:
                raise FileNotFoundError(f"File not found in golem: {rel}")
            text = self._golem_files[rel].decode("utf-8", errors="replace")
        else:
            rel = clean if clean.startswith("fedot/") else "fedot/" + clean
            target = self.candidate_root / rel
            if not target.is_file():
                raise FileNotFoundError(f"File not found in workspace: {rel}")
            text = target.read_text(encoding="utf-8", errors="replace")

        lines = text.splitlines()
        total = len(lines)
        start = max(1, int(start_line))
        end = min(total, max(start, int(end_line)))
        if end - start + 1 > 300:
            end = start + 299
        snippet = "\n".join(f"{idx}: {lines[idx - 1]}" for idx in range(start, end + 1))
        return {
            "path": rel,
            "start_line": start,
            "end_line": end,
            "total_lines": total,
            "content": snippet,
        }

    def edit_file(self, path: str, old_text: str, new_text: str) -> dict[str, Any]:
        rel = _validate_relpath(path, allow_prefix="fedot/")
        target = self.candidate_root / rel
        if not target.is_file():
            raise FileNotFoundError(f"Cannot edit missing file: {rel}")
        if not old_text:
            raise ValueError("old_text must be non-empty for edit_file")
        raw_bytes = target.read_bytes()
        uses_crlf = b"\r\n" in raw_bytes
        original = raw_bytes.decode("utf-8").replace("\r\n", "\n")
        norm_old = old_text.replace("\r\n", "\n")
        norm_new = new_text.replace("\r\n", "\n")
        count = original.count(norm_old)
        if count == 0:
            raise ValueError(f"old_text not found in {rel}")
        if count > 1:
            raise ValueError(
                f"old_text matched {count} times in {rel}; provide more surrounding context"
            )
        updated = original.replace(norm_old, norm_new, 1)
        if rel.endswith(".py"):
            try:
                ast.parse(updated, filename=rel)
            except SyntaxError as exc:
                raise ValueError(f"SyntaxError in {rel} at line {exc.lineno}: {exc.msg}") from exc
        out_text = updated.replace("\n", "\r\n") if uses_crlf else updated
        target.write_bytes(out_text.encode("utf-8"))
        return {"status": "edited", "path": rel, "lines": len(updated.splitlines())}

    def create_file(self, path: str, content: str) -> dict[str, Any]:
        rel = _validate_relpath(path, allow_prefix="fedot/")
        target = self.candidate_root / rel
        if target.exists():
            raise FileExistsError(f"File already exists: {rel}; use edit_file instead")
        if rel.endswith(".py"):
            try:
                ast.parse(content, filename=rel)
            except SyntaxError as exc:
                raise ValueError(f"SyntaxError in {rel} at line {exc.lineno}: {exc.msg}") from exc
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return {"status": "created", "path": rel, "lines": len(content.splitlines())}

    def revert_file(self, path: str) -> dict[str, Any]:
        rel = _validate_relpath(path, allow_prefix="fedot/")
        target = self.candidate_root / rel
        if rel in self._stock_files:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(self._stock_files[rel])
            return {"status": "reverted", "path": rel}
        if target.is_file():
            target.unlink()
            return {"status": "deleted_new_file", "path": rel}
        raise FileNotFoundError(f"File not in stock or workspace: {rel}")

    def reset_to_overlay(self, overlay_files: dict[str, str | None] | None = None) -> dict[str, Any]:
        self._materialize_stock()
        applied: list[str] = []
        for rel, content in (overlay_files or {}).items():
            clean = _validate_relpath(rel, allow_prefix="fedot/")
            target = self.candidate_root / clean
            if content is None:
                if target.is_file():
                    target.unlink()
            else:
                if clean.endswith(".py"):
                    ast.parse(content.replace("\r\n", "\n"), filename=clean)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(content.encode("utf-8"))
            applied.append(clean)
        return {"status": "reset", "applied_files": sorted(applied)}

    def changed_files(self) -> dict[str, str | None]:
        current = self._current_files()
        changes: dict[str, str | None] = {}
        for rel in sorted(set(self._stock_files) | set(current)):
            stock_raw = self._stock_files.get(rel)
            curr_raw = current.get(rel)
            if stock_raw != curr_raw:
                changes[rel] = None if curr_raw is None else curr_raw.decode("utf-8", errors="replace")
        return changes

    def diff(self) -> str:
        return self.diff_for_overlay(self.changed_files())

    def diff_for_overlay(self, overlay: dict[str, str | None]) -> str:
        chunks: list[str] = []
        for rel, new_text in sorted(overlay.items()):
            old_raw = self._stock_files.get(rel)
            old_lines = (
                []
                if old_raw is None
                else old_raw.decode("utf-8", errors="replace").replace("\r\n", "\n").splitlines(keepends=True)
            )
            new_lines = (
                []
                if new_text is None
                else new_text.replace("\r\n", "\n").splitlines(keepends=True)
            )
            diff_lines = list(
                difflib.unified_diff(
                    old_lines,
                    new_lines,
                    fromfile=f"a/{rel}" if old_raw is not None else "/dev/null",
                    tofile=f"b/{rel}" if new_text is not None else "/dev/null",
                )
            )
            chunks.extend(diff_lines)
        return "".join(chunks)

    def export_overlay(self, dest_dir: Path, overlay: dict[str, str | None], metadata: dict[str, Any]) -> Path:
        dest_dir = Path(dest_dir)
        if dest_dir.exists():
            shutil.rmtree(dest_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)
        fedot_dest = dest_dir / "fedot_source"
        fedot_dest.mkdir(parents=True, exist_ok=True)

        merged = dict(self._stock_files)
        for rel, content in overlay.items():
            clean = _validate_relpath(rel, allow_prefix="fedot/")
            if content is None:
                merged.pop(clean, None)
            else:
                merged[clean] = content.encode("utf-8")

        for rel, raw in merged.items():
            target = fedot_dest / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(raw)
        for meta in ("setup.py", "pyproject.toml", "requirements.txt"):
            src = self.stock_root / meta
            if src.is_file():
                shutil.copy2(src, fedot_dest / meta)

        (dest_dir / "patch.diff").write_text(self.diff_for_overlay(overlay), encoding="utf-8")
        (dest_dir / "changed_files.json").write_text(
            json.dumps(overlay, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        (dest_dir / "metadata.json").write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return dest_dir
