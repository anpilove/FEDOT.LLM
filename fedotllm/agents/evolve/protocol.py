"""Stable identities for numeric scoring and candidate acceptance semantics.

Cross-run memory must be strict enough to reject stale measurements, but it
must not invalidate every experiment when a comment, prompt or controller-only
configuration field changes.  The two fingerprints below intentionally cover
different contracts:

* score: data, splits, workload construction and numeric metric execution;
* acceptance: score plus patch, probe, pytest and KEEP/DROP semantics.
"""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

from fedotllm.agents.evolve.execution.checkout import source_commit

SCORE_PROTOCOL_SCHEMA = "score-v1"
ACCEPTANCE_PROTOCOL_SCHEMA = "acceptance-v3:research-controlled-portfolio"


class _StripDocstrings(ast.NodeTransformer):
    def _visit_body(self, node):
        self.generic_visit(node)
        body = getattr(node, "body", None)
        if (
            isinstance(body, list)
            and body
            and isinstance(body[0], ast.Expr)
            and isinstance(body[0].value, ast.Constant)
            and isinstance(body[0].value.value, str)
        ):
            node.body = body[1:]
        return node

    visit_Module = _visit_body
    visit_FunctionDef = _visit_body
    visit_AsyncFunctionDef = _visit_body
    visit_ClassDef = _visit_body


def semantic_python_fingerprint(
    path: Path,
    *,
    names: tuple[str, ...] = (),
) -> str:
    """Hash executable AST while ignoring comments, formatting and docstrings."""

    try:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except (OSError, SyntaxError, UnicodeError) as exc:
        return hashlib.sha256(
            f"missing-or-invalid:{path.name}:{exc}".encode()
        ).hexdigest()
    if names:
        selected = [
            node
            for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            and node.name in names
        ]
        missing = sorted(set(names) - {node.name for node in selected})
        tree = ast.Module(body=selected, type_ignores=[])
        if missing:
            tree.body.append(
                ast.Expr(value=ast.Constant(value=f"missing:{','.join(missing)}"))
            )
    tree = _StripDocstrings().visit(tree)
    ast.fix_missing_locations(tree)
    payload = ast.dump(tree, annotate_fields=True, include_attributes=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def _digest_parts(schema: str, parts: list[tuple[str, str]]) -> str:
    digest = hashlib.sha256(schema.encode())
    for name, value in parts:
        digest.update(name.encode())
        digest.update(value.encode())
    return digest.hexdigest()[:16]


def score_protocol_fingerprint() -> str:
    """Identity of rows, splits, models and numeric scores."""

    root = Path(__file__).resolve().parent
    parts = [
        (name, semantic_python_fingerprint(root / name))
        for name in (
            "evaluation/scorer.py",
            "evaluation/independent_data.py",
            "evaluation/tasks.py",
            "evaluation/_worker.py",
            "evaluation/_fedot_quality_worker.py",
            "evaluation/quality_registry.py",
            "evaluation/quality_scope.py",
            "evaluation/fedot_quality.py",
            "evaluation/openml_fold.py",
            "execution/process.py",
        )
    ]
    parts.append(
        (
            "evaluation/eval.py",
            semantic_python_fingerprint(
                root / "evaluation/eval.py",
                names=("run_stock", "run_patched", "_run", "_env_hash"),
            ),
        )
    )
    manifest = root / "benchmark_manifest.json"
    manifest_hash = hashlib.sha256(
        manifest.read_bytes() if manifest.is_file() else b"<missing>"
    ).hexdigest()
    parts.append(("benchmark_manifest.json", manifest_hash))
    quality_registry = root / "evaluation" / "quality_registry.json"
    quality_hash = hashlib.sha256(
        quality_registry.read_bytes() if quality_registry.is_file() else b"<missing>"
    ).hexdigest()
    parts.append(("evaluation/quality_registry.json", quality_hash))
    return _digest_parts(SCORE_PROTOCOL_SCHEMA, parts)


def acceptance_protocol_fingerprint() -> str:
    """Identity of the code that admits evidence and decides the research outcome."""

    root = Path(__file__).resolve().parent
    parts = [
        (name, semantic_python_fingerprint(root / name))
        for name in (
            "research/protocol.py",
            "research/budget.py",
            "research/evidence.py",
            "research/runner.py",
            "research/development_run.py",
            "research/confirmation_run.py",
            "research/analysis.py",
            "research/data.py",
            "research/agents.py",
            "execution/patch.py",
            "execution/snippet_policy.py",
            "evaluation/judge.py",
            "controller/probes.py",
        )
    ]
    return _digest_parts(
        ACCEPTANCE_PROTOCOL_SCHEMA, [("score", score_protocol_fingerprint()), *parts]
    )


MANIFEST_PATH = Path(__file__).resolve().parent / "benchmark_manifest.json"


def load_manifest(path: Path | None = None) -> dict:
    target = path or MANIFEST_PATH
    return json.loads(target.read_text(encoding="utf-8"))


def verify_manifest(source: Path, path: Path | None = None) -> list[str]:
    """Return reproducibility violations without changing the source."""

    source = source.resolve()
    manifest = load_manifest(path)
    errors: list[str] = []
    expected_commit = str(manifest.get("fedot_commit") or "")
    actual_commit = source_commit(source)
    if actual_commit != expected_commit:
        errors.append(
            f"FEDOT commit mismatch: expected {expected_commit}, got {actual_commit or '<non-git>'}"
        )
    root = source / str(manifest.get("data_root") or "")
    for rel, expected in sorted((manifest.get("files") or {}).items()):
        target = (root / rel).resolve()
        if root.resolve() not in target.parents or not target.is_file():
            errors.append(f"dataset missing: {rel}")
            continue
        actual = hashlib.sha256(target.read_bytes()).hexdigest()
        if actual != expected:
            errors.append(f"dataset hash mismatch: {rel}")
    return errors
