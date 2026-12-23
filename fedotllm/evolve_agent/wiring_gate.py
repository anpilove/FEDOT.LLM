"""Stage 0 Wiring & Dead-Code Activation Gate.

Catches patches that define new classes, functions, or parameters without ever
wiring them into FEDOT's active ``fit()`` / ``compose`` / ``tune`` / ``predict()``
execution path (a recurring failure mode observed in Rounds 9-10).
"""
from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
from typing import Any


_HUNK_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")


def _executable_lines_in_source(source: str) -> set[int]:
    """Return 1-based line numbers of executable body statements (excluding imports, docstrings, defs)."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return set()

    docstring_lines: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = getattr(node, "body", None) or []
            if (
                body
                and isinstance(body[0], ast.Expr)
                and isinstance(getattr(body[0], "value", None), ast.Constant)
                and isinstance(body[0].value.value, str)
            ):
                start = getattr(body[0], "lineno", 0)
                end = getattr(body[0], "end_lineno", start)
                docstring_lines.update(range(start, end + 1))

    # Only count statements inside function/method bodies (not module-level imports/defs/constants)
    exec_lines: set[int] = set()

    def _visit_body(stmts: list[ast.stmt], *, inside_fn: bool) -> None:
        for stmt in stmts:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                _visit_body(stmt.body, inside_fn=True)
                continue
            if isinstance(stmt, ast.ClassDef):
                _visit_body(stmt.body, inside_fn=False)
                continue
            if isinstance(stmt, (ast.Import, ast.ImportFrom)):
                continue
            if inside_fn:
                ln = getattr(stmt, "lineno", None)
                if ln is not None and ln not in docstring_lines:
                    exec_lines.add(ln)
            for child_attr in ("body", "orelse", "finalbody"):
                child = getattr(stmt, child_attr, None)
                if isinstance(child, list):
                    _visit_body(child, inside_fn=inside_fn)
            if isinstance(stmt, ast.Try):
                for handler in stmt.handlers:
                    _visit_body(handler.body, inside_fn=inside_fn)

    _visit_body(tree.body, inside_fn=False)
    return exec_lines


def parse_added_python_lines(
    patch_diff: str,
    candidate_root: Path | None = None,
) -> dict[str, Any]:
    """Parse a unified diff and return added executable line numbers per ``fedot/*.py`` file.

    Also tracks newly created ``fedot/*.py`` files (``--- /dev/null``) so we can detect
    unimported standalone modules.
    """
    added_raw: dict[str, set[int]] = {}
    new_files: set[str] = set()
    cur_file: str | None = None
    cur_line = 0
    saw_dev_null = False

    for line in (patch_diff or "").splitlines():
        if line.startswith("--- "):
            saw_dev_null = line.strip() == "--- /dev/null"
            continue
        if line.startswith("+++ "):
            raw_path = line[4:].split("\t", 1)[0].strip()
            if raw_path.startswith("b/"):
                raw_path = raw_path[2:]
            if raw_path.endswith(".py") and (
                raw_path.startswith("fedot/") or "/fedot/" in raw_path
            ):
                if "/fedot/" in raw_path and not raw_path.startswith("fedot/"):
                    raw_path = "fedot/" + raw_path.split("/fedot/", 1)[1]
                cur_file = raw_path
                added_raw.setdefault(cur_file, set())
                if saw_dev_null:
                    new_files.add(cur_file)
            else:
                cur_file = None
            continue
        if cur_file is None:
            continue
        m = _HUNK_RE.match(line)
        if m:
            cur_line = int(m.group(1))
            continue
        if line.startswith("+") and not line.startswith("+++"):
            added_raw[cur_file].add(cur_line)
            cur_line += 1
        elif line.startswith("-") and not line.startswith("---"):
            continue
        else:
            cur_line += 1

    exec_by_file: dict[str, set[int]] = {}
    for rel_path, lines in added_raw.items():
        if not lines:
            continue
        if candidate_root is not None:
            fpath = Path(candidate_root) / rel_path
            if fpath.is_file():
                exec_lines = _executable_lines_in_source(fpath.read_text(encoding="utf-8", errors="ignore"))
                kept = lines & exec_lines
                if kept:
                    exec_by_file[rel_path] = kept
                continue
        exec_by_file[rel_path] = set(lines)

    return {
        "added_executable_lines": {k: sorted(v) for k, v in exec_by_file.items()},
        "new_files": sorted(new_files),
        "total_added_executable_lines": sum(len(v) for v in exec_by_file.values()),
    }


_WIRING_PROBE_SNIPPET = r'''
import json
import os
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification

spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
fedot_root = Path(spec["fedot_root"]).resolve()
targets = {
    str((fedot_root / rel).resolve()): (rel, set(lines))
    for rel, lines in spec["added_executable_lines"].items()
}
new_files = {str((fedot_root / rel).resolve()): rel for rel in spec.get("new_files", [])}
hits = {rel: set() for rel in spec["added_executable_lines"]}
imported_new_files = set()

def _tracer(frame, event, arg):
    if event == "line":
        fn = frame.f_code.co_filename
        entry = targets.get(fn)
        if entry is not None:
            rel, wanted = entry
            ln = frame.f_lineno
            if ln in wanted:
                hits[rel].add(ln)
    return _tracer

sys.settrace(_tracer)
err = None
try:
    from fedot.api.main import Fedot

    X, y = make_classification(
        n_samples=140, n_features=8, n_informative=5, n_classes=3, random_state=42
    )
    df_tr = pd.DataFrame(X[:100], columns=[f"f{i}" for i in range(8)])
    df_te = pd.DataFrame(X[100:], columns=[f"f{i}" for i in range(8)])
    df_tr["cat"] = ["a", "b", "c", "d"] * 25
    df_te["cat"] = ["a", "unseen_x", None, "d"] * 10
    df_te.iloc[0, 0] = np.nan

    model = Fedot(
        problem="classification",
        timeout=float(spec.get("timeout_s", 10)) / 60.0,
        n_jobs=1,
        seed=42,
        preset="fast_train",
        with_tuning=True,
        use_operations_cache=False,
        use_predictions_cache=False,
    )
    model.fit(features=df_tr, target=y[:100])
    model.predict_proba(features=df_te)
    if getattr(model, "current_pipeline", None) is not None:
        model.current_pipeline.unfit()
except Exception as exc:
    err = f"{type(exc).__name__}: {exc}"
finally:
    sys.settrace(None)

for mod in list(sys.modules.values()):
    mfile = getattr(mod, "__file__", None)
    if not mfile:
        continue
    try:
        resolved = str(Path(mfile).resolve())
    except Exception:
        continue
    if resolved in new_files:
        imported_new_files.add(new_files[resolved])

payload = {
    "executed_by_file": {k: sorted(v) for k, v in hits.items()},
    "executed_added_lines": sum(len(v) for v in hits.values()),
    "imported_new_files": sorted(imported_new_files),
    "error": err,
}
print("__WIRING_GATE_JSON__" + json.dumps(payload))
'''


def run_wiring_activation_probe(
    candidate_fedot_source: Path,
    patch_diff: str,
    python_executable: Path,
    *,
    timeout_s: int = 10,
    watchdog_s: int = 45,
) -> dict[str, Any]:
    """Run a fast traced ``Fedot.fit()/predict()`` probe to verify new code is actually wired."""
    parsed = parse_added_python_lines(patch_diff, candidate_root=candidate_fedot_source)
    added_map: dict[str, list[int]] = parsed["added_executable_lines"]
    new_files: list[str] = parsed["new_files"]
    total_exec = int(parsed["total_added_executable_lines"])

    if total_exec == 0 and not new_files:
        return {
            "passed": True,
            "skipped": True,
            "reason": "No executable Python lines added under fedot/.",
            "total_added_executable_lines": 0,
            "executed_added_lines": 0,
            "unimported_new_files": [],
            "error": None,
        }

    with tempfile.TemporaryDirectory(prefix="evolve_wiring_") as td:
        spec_path = Path(td) / "spec.json"
        spec_path.write_text(
            json.dumps(
                {
                    "fedot_root": str(Path(candidate_fedot_source).resolve()),
                    "added_executable_lines": added_map,
                    "new_files": new_files,
                    "timeout_s": timeout_s,
                }
            ),
            encoding="utf-8",
        )
        env = dict(
            PATH="/usr/bin:/bin:/usr/local/bin",
            PYTHONPATH=str(Path(candidate_fedot_source).resolve()),
            PYTHONNOUSERSITE="1",
            PYTHONDONTWRITEBYTECODE="1",
            OMP_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
        )
        try:
            proc = subprocess.run(
                [str(python_executable), "-B", "-c", _WIRING_PROBE_SNIPPET, str(spec_path)],
                env=env,
                capture_output=True,
                text=True,
                timeout=watchdog_s,
            )
        except subprocess.TimeoutExpired:
            return {
                "passed": False,
                "skipped": False,
                "total_added_executable_lines": total_exec,
                "executed_added_lines": 0,
                "unimported_new_files": list(new_files),
                "error": f"Wiring probe timed out after {watchdog_s}s",
            }

    payload: dict[str, Any] | None = None
    for line in (proc.stdout or "").splitlines():
        if line.startswith("__WIRING_GATE_JSON__"):
            payload = json.loads(line[len("__WIRING_GATE_JSON__") :])
            break

    if payload is None:
        return {
            "passed": False,
            "skipped": False,
            "total_added_executable_lines": total_exec,
            "executed_added_lines": 0,
            "unimported_new_files": list(new_files),
            "error": f"Wiring probe produced no JSON (rc={proc.returncode}): {(proc.stderr or '')[-500:]}",
        }

    executed = int(payload.get("executed_added_lines") or 0)
    imported_new = set(payload.get("imported_new_files") or [])
    unimported_new = sorted(set(new_files) - imported_new)
    probe_err = payload.get("error")

    err: str | None = None
    if probe_err:
        err = f"Wiring probe fit/predict failed: {probe_err}"
    elif unimported_new:
        err = (
            f"Unwired new module(s) never imported during Fedot.fit()/predict(): {unimported_new}. "
            f"Wire the new module into FEDOT's active execution path."
        )
    elif total_exec > 0 and executed == 0:
        err = (
            f"Unwired dead code: 0 / {total_exec} added executable lines ran during "
            f"Fedot.fit()/predict() across {sorted(added_map.keys())}. "
            f"Ensure your patch is actually invoked during fit/compose/tuning/predict."
        )

    return {
        "passed": err is None,
        "skipped": False,
        "total_added_executable_lines": total_exec,
        "executed_added_lines": executed,
        "executed_by_file": payload.get("executed_by_file") or {},
        "unimported_new_files": unimported_new,
        "error": err,
    }
