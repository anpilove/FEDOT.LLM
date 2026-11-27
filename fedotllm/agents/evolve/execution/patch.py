from __future__ import annotations

import ast
import json
import os
import re
import textwrap
from pathlib import Path
from typing import Callable

from fedotllm.agents.evolve.execution.checkout import (
    create_experiment_checkout,
    discard_experiment_checkout,
    source_fingerprint,
)

from fedotllm.agents.evolve.execution.guard import deny_write, repo_root
from fedotllm.agents.evolve.execution.process import (
    clean_subprocess_env,
    fedot_python,
    run_worker,
)
from fedotllm.agents.evolve.types import PatchCandidate, PatchEdit

_GUTTER = re.compile(r"^\s*\d+\|")


def strip_gutter(text: str) -> str:
    """Drop `  123|` prefixes if the model copied numbered context."""

    lines = (text or "").splitlines()
    nonempty = [line for line in lines if line.strip()]
    if nonempty and all(_GUTTER.match(line) for line in nonempty):
        return "\n".join(_GUTTER.sub("", line) for line in lines)
    return text or ""


def same_runtime(old: str, new: str) -> bool:
    """True when SEARCH/REPLACE would not change runtime behavior."""

    return _norm_code(old) == _norm_code(new)


def _norm_code(text: str) -> str:
    lines: list[str] = []
    for line in strip_gutter(text).splitlines():
        code = line.split("#", 1)[0].rstrip()
        if code.strip():
            lines.append(" ".join(code.split()))
    return "\n".join(lines)


def hunk_list(candidate: PatchCandidate) -> list[tuple[str, str]]:
    if candidate.hunks:
        return [(strip_gutter(old), strip_gutter(new)) for old, new in candidate.hunks]
    if candidate.old_code:
        return [(strip_gutter(candidate.old_code), strip_gutter(candidate.new_code))]
    return []


def edit_list(candidate: PatchCandidate) -> list[PatchEdit]:
    if candidate.edits:
        return [
            PatchEdit(
                edit.file_path, strip_gutter(edit.old_code), strip_gutter(edit.new_code)
            )
            for edit in candidate.edits
        ]
    return [
        PatchEdit(candidate.file_path, old, new) for old, new in hunk_list(candidate)
    ]


def apply_patch(
    checkout: Path,
    candidate: PatchCandidate,
    *,
    diagnostics: list[str] | None = None,
    dry_run: bool = False,
    expected_fingerprint: str | None = None,
) -> bool:
    """Validate every edit in memory, then write all touched files atomically."""

    checkout = checkout.resolve()

    def reject(reason: str) -> bool:
        if diagnostics is not None:
            diagnostics.append(reason)
        return False

    edits = edit_list(candidate)
    if not edits:
        return reject("candidate has no edits")
    grouped: dict[Path, list[PatchEdit]] = {}
    seen_searches: dict[tuple[Path, str], int] = {}
    for index, edit in enumerate(edits, start=1):
        target = (checkout / edit.file_path).resolve()
        reason = deny_write(target, checkout=checkout)
        if reason:
            raise PermissionError(reason)
        try:
            relative = target.relative_to(checkout).as_posix()
        except ValueError as exc:
            raise PermissionError(f"patch target escaped checkout: {target}") from exc
        if not relative.startswith("fedot/"):
            raise PermissionError(
                f"source edits are restricted to fedot/**; proposed test changes "
                f"must remain review-only artifacts: {relative}"
            )
        if not target.is_file():
            return reject(f"edit {index}: target is not a file: {edit.file_path}")
        if not edit.old_code.strip() or edit.old_code == edit.new_code:
            return reject(f"edit {index}: SEARCH is empty or replacement is a no-op")
        if any(line.strip() == "..." for line in edit.new_code.splitlines()):
            return reject(f"edit {index}: replacement contains an ellipsis placeholder")
        duplicate = seen_searches.get((target, edit.old_code))
        if duplicate is not None:
            return reject(
                f"edits {duplicate} and {index}: duplicate SEARCH for {edit.file_path}; remove or combine it"
            )
        seen_searches[(target, edit.old_code)] = index
        grouped.setdefault(target, []).append(edit)

    prepared: dict[Path, str] = {}
    for target, file_edits in grouped.items():
        patched = target.read_text(encoding="utf-8")
        for index, edit in enumerate(file_edits, start=1):
            before = patched
            old, new = edit.old_code, edit.new_code
            if len(old.strip()) < 4:
                if len(file_edits) != 1:
                    return reject(
                        f"{target.relative_to(checkout)} edit {index}: SEARCH is too short for a multi-edit file"
                    )
                replaced = _replace_symbol_text(patched, old, new)
                if replaced is None:
                    return reject(
                        f"{target.relative_to(checkout)} edit {index}: symbol replacement is missing or ambiguous"
                    )
                patched = replaced
            elif not (hits := patched.count(old)):
                located = _match_ignoring_indent(patched, old)
                if located is None:
                    return reject(
                        f"{target.relative_to(checkout)} edit {index}: SEARCH was not found uniquely"
                    )
                start, end, file_indent = located
                model_indent = old.strip("\n").splitlines()[0]
                model_indent = model_indent[
                    : len(model_indent) - len(model_indent.lstrip())
                ]
                body = _reindent(new.strip("\n"), model_indent, file_indent)
                lines = patched.splitlines()
                patched = "\n".join(lines[:start] + body.splitlines() + lines[end:])
                if patched and not patched.endswith("\n"):
                    patched += "\n"
            elif hits != 1:
                return reject(
                    f"{target.relative_to(checkout)} edit {index}: SEARCH occurs {hits} times; include neighboring lines"
                )
            else:
                patched = patched.replace(old, new, 1)
            if patched == before:
                return reject(f"edit {index}: replacement is a no-op")
            if same_runtime(old, new):
                # A fragment can start inside a string or an indented block.
                # Only the complete module establishes semantic equivalence.
                try:
                    if target.suffix == ".py":
                        unchanged = ast.dump(ast.parse(before)) == ast.dump(
                            ast.parse(patched)
                        )
                    else:
                        unchanged = json.dumps(json.loads(before)) == json.dumps(
                            json.loads(patched)
                        )
                except (SyntaxError, json.JSONDecodeError):
                    # Subsequent coordinated edits may complete the syntax.
                    unchanged = False
                if unchanged:
                    return reject(f"edit {index}: replacement is a no-op")
        if target.suffix == ".py":
            try:
                ast.parse(patched)
            except SyntaxError as exc:
                return reject(
                    f"{target.relative_to(checkout)}: replacement is invalid Python at line {exc.lineno}: {exc.msg}"
                )
        elif target.suffix == ".json":
            try:
                json.loads(patched)
            except json.JSONDecodeError as exc:
                return reject(
                    f"{target.relative_to(checkout)}: replacement is invalid JSON at line {exc.lineno}: {exc.msg}"
                )
        else:
            return reject(
                f"{target.relative_to(checkout)}: only FEDOT .py and .json files are patchable"
            )
        prepared[target] = patched
    if expected_fingerprint is not None:
        # write_text uses native newlines. Hash exactly the bytes a real apply writes.
        overrides = {
            target: text.replace("\n", os.linesep).encode("utf-8")
            for target, text in prepared.items()
        }
        return (
            source_fingerprint(checkout, file_overrides=overrides)
            == expected_fingerprint
        )
    if dry_run:
        return True
    originals = {target: target.read_text(encoding="utf-8") for target in prepared}
    written: list[Path] = []
    try:
        for target, patched in prepared.items():
            target.write_text(patched, encoding="utf-8")
            written.append(target)
    except OSError:
        for target in written:
            target.write_text(originals[target], encoding="utf-8")
        raise
    return True


def _replace_symbol_text(text: str, old_code: str, new_code: str) -> str | None:
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return None
    name = _def_name(new_code) or _def_name(old_code)
    if not name:
        return None
    targets = [
        node
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        and node.name == name
        and getattr(node, "end_lineno", None)
    ]
    if len(targets) != 1:
        return None
    node = targets[0]
    lines = text.splitlines(keepends=True)
    start = node.lineno - 1
    indent = lines[start][: len(lines[start]) - len(lines[start].lstrip())]
    body = (
        textwrap.indent(textwrap.dedent(new_code.strip("\n")), indent).rstrip("\n")
        + "\n"
    )
    patched = "".join(lines[:start]) + body + "".join(lines[node.end_lineno :])
    try:
        ast.parse(patched)
    except SyntaxError:
        return None
    return patched


def _def_name(code: str) -> str | None:
    match = re.search(
        r"^\s*(?:async\s+)?(?:def|class)\s+([A-Za-z_]\w*)", code, re.MULTILINE
    )
    return match.group(1) if match else None


def _match_ignoring_indent(text: str, old: str) -> tuple[int, int, str] | None:
    wanted = [ln.strip() for ln in old.strip("\n").splitlines() if ln.strip()]
    if not wanted:
        return None
    lines = text.splitlines()
    hits: list[tuple[int, int, str]] = []
    for i, line in enumerate(lines):
        if line.strip() != wanted[0]:
            continue
        k, j = 1, i + 1
        while k < len(wanted) and j < len(lines):
            if not lines[j].strip():
                j += 1
                continue
            if lines[j].strip() != wanted[k]:
                break
            k += 1
            j += 1
        if k != len(wanted):
            continue
        indent = line[: len(line) - len(line.lstrip())]
        hits.append((i, j, indent))
    return hits[0] if len(hits) == 1 else None


def _reindent(block: str, old_indent: str, new_indent: str) -> str:
    if old_indent == new_indent:
        return block
    out = []
    for ln in block.splitlines():
        if ln.startswith(old_indent):
            out.append(new_indent + ln[len(old_indent) :])
        else:
            out.append(ln)
    return "\n".join(out)


SnapshotDiff = Callable[..., str]


def candidate_diff(
    experiment: Path,
    source: Path,
    candidate: PatchCandidate,
    *,
    snapshot_diff_fn: SnapshotDiff,
) -> str:
    return "\n\n".join(
        snapshot_diff_fn(experiment, rel, source=source)
        for rel in dict.fromkeys(edit.file_path for edit in candidate.edits)
    )


def render_candidate_patch(
    source: Path,
    workspace: Path,
    run_id: str,
    candidate: PatchCandidate,
    *,
    snapshot_diff_fn: SnapshotDiff,
) -> str:
    tree = create_experiment_checkout(
        source,
        workspace,
        run_id=run_id,
        candidate_id=f"winner-{candidate.candidate_id}",
    )
    try:
        if not apply_patch(tree, candidate):
            return ""
        return candidate_diff(
            tree,
            source,
            candidate,
            snapshot_diff_fn=snapshot_diff_fn,
        )
    finally:
        discard_experiment_checkout(tree, workspace=workspace, source=source)


def import_error(checkout: Path, rel: str, *, timeout_s: float = 20) -> str | None:
    """None if the patched module imports. Error text if it does not.

    Skips when the file is missing (unit tests that mock apply).
    """

    target = checkout / rel
    if not target.is_file():
        return None
    if target.suffix == ".json":
        try:
            json.loads(target.read_text(encoding="utf-8", errors="replace"))
        except json.JSONDecodeError as exc:
            return f"JSONDecodeError: {exc.msg} at line {exc.lineno}"
        return None
    if target.suffix != ".py":
        return f"unsupported patched file type: {target.suffix or '<none>'}"
    try:
        ast.parse(target.read_text(encoding="utf-8", errors="replace"))
    except SyntaxError as exc:
        return f"SyntaxError: {exc.msg}"
    mod = rel.replace("/", ".").removesuffix(".py")
    if mod.endswith(".__init__"):
        mod = mod[: -len(".__init__")]
    if not mod.startswith("fedot."):
        return None
    env = clean_subprocess_env(checkout, repo_root=repo_root())
    proc = run_worker(
        [fedot_python(checkout), "-c", f"import {mod}"],
        cwd=checkout,
        env=env,
        timeout=timeout_s,
    )
    if proc.timed_out:
        return "import timeout"
    if proc.returncode == 0:
        return None
    lines = (proc.stderr or proc.stdout or "import failed").strip().splitlines()
    return (lines[-1] if lines else "import failed")[:300]
