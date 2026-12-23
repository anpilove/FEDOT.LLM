"""Repository-aware patch-scope impact analysis and targeted experiment routing.

Inspects both the touched FEDOT file paths and the live repository import graph
(AST reverse-dependency closure under ``fedot_root/fedot``) so EvolveAgent can:
1. Run heavy quality benchmarks ONLY on the task types and dataset traits
   (e.g., categorical features) actually exercised by a patch.
2. Automatically trigger cross-domain non-regression smoke tests (e.g.,
   ``ts_forecasting``) whenever a patch modifies or reaches shared core FEDOT code.
"""
from __future__ import annotations

import ast
from pathlib import Path
from typing import Any, Mapping, Sequence

TABULAR_TASK_TYPES = ("binary", "multiclass", "regression")
ALL_DOMAINS = ("binary", "multiclass", "regression", "ts_forecasting")

_TS_ONLY_TOKENS = (
    "evaluation/time_series.py",
    "models/ts_implementations/",
    "data_operations/ts_transformations.py",
    "pipelines/ts_wrappers.py",
    "prediction_intervals/ts_mutation.py",
    "utilities/ts_gapfilling.py",
    "ts_operations_repository.json",
    "time_series_models_repository.json",
)

_CLASSIFICATION_ONLY_TOKENS = (
    "evaluation/classification.py",
    "data_operations/sklearn_imbalanced_class.py",
    "models/discriminant_analysis.py",
    "models/tabpfn.py",
    "classification_models_repository.json",
)

_REGRESSION_ONLY_TOKENS = (
    "evaluation/regression.py",
    "regression_models_repository.json",
)

_CATEGORICAL_ONLY_TOKENS = (
    "preprocessing/categorical.py",
    "data_operations/categorical_encoders.py",
)

_CORE_SHARED_PREFIXES = (
    "fedot/api/",
    "fedot/core/pipelines/tuning/",
    "fedot/core/composer/",
    "fedot/core/optimisers/",
    "fedot/core/pipelines/pipeline",
    "fedot/core/data/",
    "fedot/preprocessing/",
    "fedot/core/operations/evaluation/operation_implementations/models/boostings_implementations.py",
    "fedot/core/operations/evaluation/operation_implementations/data_operations/sklearn_transformations.py",
    "fedot/core/operations/evaluation/operation_implementations/data_operations/sklearn_selectors.py",
    "fedot/core/operations/evaluation/operation_implementations/data_operations/sklearn_filters.py",
    "fedot/core/repository/",
)


def _normalize_path(path: str) -> str:
    norm = str(path).replace("\\", "/").strip()
    while norm.startswith("./"):
        norm = norm[2:]
    return norm


def _path_to_module(rel_path: str) -> str | None:
    norm = _normalize_path(rel_path)
    if not norm.endswith(".py"):
        return None
    mod = norm[:-3].replace("/", ".")
    if mod.endswith(".__init__"):
        mod = mod[: -len(".__init__")]
    return mod


def _classify_single_file(path: str) -> str:
    norm = _normalize_path(path)
    low = norm.lower()

    if any(tok in low for tok in _TS_ONLY_TOKENS):
        return "ts_only"
    if any(tok in low for tok in _CLASSIFICATION_ONLY_TOKENS):
        return "classification_only"
    if any(tok in low for tok in _REGRESSION_ONLY_TOKENS):
        return "regression_only"
    if any(tok in low for tok in _CATEGORICAL_ONLY_TOKENS):
        return "categorical_only"
    if any(low.startswith(pref) for pref in _CORE_SHARED_PREFIXES):
        return "core_shared"
    return "core_shared"


def _extract_fedot_imports(py_file: Path, current_module: str) -> set[str]:
    """Extract normalized ``fedot.*`` module names imported by ``py_file``."""
    try:
        tree = ast.parse(py_file.read_text(encoding="utf-8", errors="ignore"))
    except SyntaxError:
        return set()
    imported: set[str] = set()
    pkg_parts = current_module.split(".")[:-1]
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("fedot"):
                    imported.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level and pkg_parts:
                base_parts = pkg_parts[: max(0, len(pkg_parts) - (node.level - 1))]
                if node.module:
                    base_parts = base_parts + node.module.split(".")
                base = ".".join(base_parts)
            else:
                base = node.module or ""
            if base.startswith("fedot"):
                imported.add(base)
                for alias in node.names:
                    if alias.name != "*":
                        imported.add(f"{base}.{alias.name}")
    return imported


def scan_fedot_reverse_imports(
    fedot_root: Path,
    changed_paths: Sequence[str],
    *,
    max_depth: int = 2,
) -> list[str]:
    """Inspect ``fedot_root/fedot`` via AST to find modules importing ``changed_paths``."""
    root = Path(fedot_root).resolve()
    fedot_dir = root / "fedot"
    if not fedot_dir.is_dir():
        return []

    target_mods = {
        m for p in changed_paths if (m := _path_to_module(p)) is not None
    }
    if not target_mods:
        return []

    # Build direct import map: module -> set(imported fedot modules) and module -> rel_path
    mod_to_rel: dict[str, str] = {}
    mod_imports: dict[str, set[str]] = {}
    for py_file in fedot_dir.rglob("*.py"):
        if "__pycache__" in py_file.parts:
            continue
        rel = py_file.relative_to(root).as_posix()
        mod = _path_to_module(rel)
        if not mod:
            continue
        mod_to_rel[mod] = rel
        mod_imports[mod] = _extract_fedot_imports(py_file, mod)

    def _matches_targets(imp_set: set[str], frontier: set[str]) -> bool:
        for t in frontier:
            if t in imp_set:
                return True
            t_pref = t + "."
            if any(imp.startswith(t_pref) for imp in imp_set):
                return True
        return False

    seen: set[str] = set(target_mods)
    dependents: set[str] = set()
    frontier: set[str] = set(target_mods)
    for _ in range(max_depth):
        next_frontier: set[str] = set()
        for mod, imps in mod_imports.items():
            if mod in seen:
                continue
            if _matches_targets(imps, frontier):
                seen.add(mod)
                next_frontier.add(mod)
                dependents.add(mod_to_rel[mod])
        if not next_frontier:
            break
        frontier = next_frontier

    return sorted(dependents)


def classify_patch_scope(
    changed_paths: Sequence[str] | None,
    patch_diff: str = "",
    *,
    fedot_root: Path | None = None,
) -> dict[str, Any]:
    """Classify touched FEDOT paths + live repo reverse-imports into a concrete test plan.

    Parameters
    ----------
    changed_paths:
        Relative paths inside the FEDOT repository modified by a candidate patch.
    patch_diff:
        Optional unified diff text (used for diagnostics / future narrowing).
    fedot_root:
        Optional path to the FEDOT repo root; when provided, performs a live AST
        reverse-import scan so newly created or helper files are traced to the
        domains/entrypoints that actually execute them.
    """
    _ = patch_diff
    paths = sorted({_normalize_path(p) for p in (changed_paths or []) if str(p).strip()})
    file_scopes = {p: _classify_single_file(p) for p in paths}
    reverse_dependents: list[str] = []

    if fedot_root is not None and paths:
        reverse_dependents = scan_fedot_reverse_imports(Path(fedot_root), paths)

    unique_scopes = set(file_scopes.values())

    # If a newly added/unknown file is ONLY imported by a narrow domain (e.g. only ts_only
    # or only classification_only modules) and not by core_shared modules, refine its scope.
    if reverse_dependents and "core_shared" in unique_scopes:
        dep_scopes = {_classify_single_file(d) for d in reverse_dependents}
        refined_file_scopes = dict(file_scopes)
        for p, sc in file_scopes.items():
            low = p.lower()
            is_known_core = any(low.startswith(pref) for pref in _CORE_SHARED_PREFIXES)
            if sc == "core_shared" and not is_known_core and "core_shared" not in dep_scopes:
                if dep_scopes == {"ts_only"}:
                    refined_file_scopes[p] = "ts_only"
                elif dep_scopes == {"classification_only"}:
                    refined_file_scopes[p] = "classification_only"
                elif dep_scopes == {"regression_only"}:
                    refined_file_scopes[p] = "regression_only"
                elif dep_scopes == {"categorical_only"}:
                    refined_file_scopes[p] = "categorical_only"
        file_scopes = refined_file_scopes
        unique_scopes = set(file_scopes.values())

    if not unique_scopes:
        scope = "core_shared"
    elif "core_shared" in unique_scopes:
        scope = "core_shared"
    elif unique_scopes == {"ts_only"}:
        scope = "ts_only"
    elif "ts_only" in unique_scopes:
        scope = "core_shared"
    elif unique_scopes == {"categorical_only"}:
        scope = "categorical_only"
    elif unique_scopes == {"classification_only"}:
        scope = "classification_only"
    elif unique_scopes == {"regression_only"}:
        scope = "regression_only"
    else:
        scope = "tabular_only"

    required_dataset_traits: dict[str, Any] = {}
    if scope == "ts_only":
        affected_domains = ["ts_forecasting"]
        smoke_domains = ["ts_forecasting"]
        eval_task_types = ["ts_forecasting"]
        run_tabular_eval = False
        run_ts_smoke = True
        reason = "Patch touches only time-series modules -> run TS smoke/eval only; skip tabular benchmarks."
    elif scope == "categorical_only":
        affected_domains = list(TABULAR_TASK_TYPES)
        smoke_domains = ["tabular"]
        eval_task_types = list(TABULAR_TASK_TYPES)
        required_dataset_traits = {"has_categorical": True}
        run_tabular_eval = True
        run_ts_smoke = False
        reason = (
            "Patch touches only categorical preprocessing/encoders -> evaluate only on "
            "datasets with categorical features (skip pure-numeric datasets & TS)."
        )
    elif scope == "classification_only":
        affected_domains = ["binary", "multiclass"]
        smoke_domains = ["tabular"]
        eval_task_types = ["binary", "multiclass"]
        run_tabular_eval = True
        run_ts_smoke = False
        reason = "Patch touches only classification modules -> run binary/multiclass datasets only; skip regression & TS."
    elif scope == "regression_only":
        affected_domains = ["regression"]
        smoke_domains = ["tabular"]
        eval_task_types = ["regression"]
        run_tabular_eval = True
        run_ts_smoke = False
        reason = "Patch touches only regression modules -> run regression datasets only; skip classification & TS."
    elif scope == "tabular_only":
        affected_domains = list(TABULAR_TASK_TYPES)
        smoke_domains = ["tabular"]
        eval_task_types = list(TABULAR_TASK_TYPES)
        run_tabular_eval = True
        run_ts_smoke = False
        reason = "Patch touches only tabular modules -> run full tabular suite; skip TS smoke."
    else:  # core_shared
        affected_domains = list(ALL_DOMAINS)
        smoke_domains = ["tabular", "ts_forecasting"]
        eval_task_types = list(TABULAR_TASK_TYPES)
        run_tabular_eval = True
        run_ts_smoke = True
        reason = (
            "Patch modifies shared core FEDOT modules (API/composer/tuning/core) -> "
            "run full tabular benchmarks plus Stage 0 ts_forecasting non-regression smoke."
        )

    return {
        "scope": scope,
        "affected_domains": affected_domains,
        "smoke_domains": smoke_domains,
        "eval_task_types": eval_task_types,
        "required_dataset_traits": required_dataset_traits,
        "run_tabular_eval": run_tabular_eval,
        "run_ts_smoke": run_ts_smoke,
        "file_scopes": file_scopes,
        "reverse_dependents_count": len(reverse_dependents),
        "reverse_dependents_sample": reverse_dependents[:15],
        "impact_reason": reason,
    }


def select_tasks_for_scope(
    task_specs: Mapping[str, Mapping[str, Any]],
    scope_info: Mapping[str, Any] | None,
) -> list[str]:
    """Filter ordered task names by BOTH task type and required dataset traits."""
    all_names = list(task_specs.keys())
    if not scope_info:
        return all_names
    allowed = set(scope_info.get("eval_task_types") or [])
    if not allowed:
        return all_names
    req_traits = dict(scope_info.get("required_dataset_traits") or {})

    def _matches(spec: Mapping[str, Any]) -> bool:
        if str(spec.get("task", "")) not in allowed:
            return False
        for trait_key, req_val in req_traits.items():
            if trait_key in spec and bool(spec[trait_key]) != bool(req_val):
                return False
            # If required trait is explicitly True and missing from spec, be conservative only
            # when no dataset in the suite declares the trait at all (handled below).
            if trait_key not in spec and req_val:
                return False
        return True

    if not scope_info.get("run_tabular_eval", True):
        return [name for name, spec in task_specs.items() if _matches(spec)]

    # Check if any task in suite actually declares the required trait keys; if none do,
    # fall back to task-type filtering so unknown synthetic specs aren't dropped blindly.
    if req_traits:
        any_declared = any(
            all(k in spec for k in req_traits) for spec in task_specs.values()
        )
        if not any_declared:
            req_traits = {}

    filtered = [name for name, spec in task_specs.items() if _matches(spec)]
    return filtered if filtered else all_names
