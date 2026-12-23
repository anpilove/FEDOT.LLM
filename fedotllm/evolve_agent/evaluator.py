"""Local DEV quality gate, separated smoke/regression suites, holdout check, and calibration."""
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import tempfile
import time
from typing import Any

from fedotllm.evolve_bench.metrics import score as score_predictions
from fedotllm.evolve_bench.runner import run_process
from .dev_suite import (
    OPENML_SPECS,
    OPENML_V2_SPECS,
    dev_suite_fingerprint,
    generate_contract_cases,
    generate_holdout_task,
    generate_optimizer_smoke_case,
    generate_stress_cases,
    generate_task,
    list_holdout_tasks,
    list_tasks,
    relative_gain_pct,
    resolve_holdout_suite,
    resolve_suite,
    validate_dataset_registry,
)
from .scope import classify_patch_scope, select_tasks_for_scope
from .wiring_gate import run_wiring_activation_probe

# Bump whenever baseline/profile schema or telemetry requirements change so stale caches are ignored.
CACHE_SCHEMA_VERSION = 4

_REGRESSION_NONE_SNIPPET = r'''
import math
import numpy as np
import pandas as pd
from golem.core.log import default_log
from fedot.preprocessing.data_types import (
    TYPE_TO_ID,
    _process_predict_column_values_one_by_one,
    apply_type_transformation,
)

# 1. Direct elementwise conversion check for None -> float
val = _process_predict_column_values_one_by_one(None, float)
assert isinstance(val, float) and math.isnan(val), f"Expected NaN for None->float, got {val!r}"

# 2. End-to-end predict-time column type transformation with unparseable string + None
arr = np.array([["1.25"], [">20"], [None], ["3.5"]], dtype=object)
out = apply_type_transformation(arr, [TYPE_TO_ID[float]], default_log(prefix="reg"))
assert out.shape == (4, 1), f"Unexpected shape: {out.shape}"
assert np.isnan(float(out[1, 0])) and np.isnan(float(out[2, 0]))
assert abs(float(out[0, 0]) - 1.25) < 1e-9
print("REGRESSION_NONE_OK")
'''

_TS_SMOKE_SNIPPET = r'''
import json
import math
import os
import time
import numpy as np
from fedot.api.main import Fedot
from fedot.core.repository.tasks import TsForecastingParams

horizon = 12
n_total = 172
t = np.arange(n_total, dtype=float)
series = 10.0 + 0.05 * t + 3.0 * np.sin(2.0 * np.pi * t / 12.0) + 0.5 * np.cos(2.0 * np.pi * t / 6.0)
train_ts = series[:-horizon]
test_ts = series[-horizon:]

timeout_min = float(os.environ.get("EVOLVE_TS_SMOKE_TIMEOUT_S", "20")) / 60.0

model = Fedot(
    problem="ts_forecasting",
    task_params=TsForecastingParams(forecast_length=horizon),
    timeout=timeout_min,
    n_jobs=1,
    seed=42,
    preset="fast_train",
    use_operations_cache=False,
    use_predictions_cache=False,
)
t0 = time.monotonic()
model.fit(features=train_ts, target=train_ts)
fit_s = time.monotonic() - t0
preds = np.asarray(model.forecast(pre_history=train_ts), dtype=float).reshape(-1)
assert preds.shape == (horizon,), f"Unexpected TS forecast shape {preds.shape}, expected ({horizon},)"
assert np.isfinite(preds).all(), "TS forecast contains NaN/Inf values"

rmse = float(np.sqrt(np.mean((preds - test_ts) ** 2)))
y_std = float(np.std(test_ts))
max_rmse = max(2.5 * y_std, 1e-3)
assert rmse < max_rmse, f"TS forecast sanity RMSE too high: {rmse:.4f} >= {max_rmse:.4f}"

# Lifecycle non-regression: unfit() must work cleanly and allow a fresh fit+forecast
assert getattr(model, "current_pipeline", None) is not None, "current_pipeline is None after TS fit"
model.current_pipeline.unfit()

hook_telemetry = {}
for obj in (getattr(model, "api_composer", None), model):
    ht = getattr(obj, "hook_telemetry", None)
    if isinstance(ht, dict):
        hook_telemetry.update(ht)

payload = {
    "status": "ok",
    "rmse": round(rmse, 6),
    "y_std": round(y_std, 6),
    "fit_seconds": round(fit_s, 3),
    "pipeline": str(getattr(model, "current_pipeline", None)),
    "hook_telemetry": hook_telemetry,
}
print("__TS_SMOKE_JSON__" + json.dumps(payload, allow_nan=False))
'''


def stock_tree_fingerprint(stock_root: Path) -> str:
    """Content fingerprint of stock FEDOT code & config files (*.py, *.json, *.yaml, *.yml)."""
    root = Path(stock_root).resolve()
    fedot_dir = root / "fedot"
    h = hashlib.sha256()
    if fedot_dir.is_dir():
        tracked_suffixes = {".py", ".json", ".yaml", ".yml"}
        paths = [
            p
            for p in fedot_dir.rglob("*")
            if p.is_file()
            and p.suffix.lower() in tracked_suffixes
            and "__pycache__" not in p.parts
        ]
        for path in sorted(paths, key=lambda p: p.relative_to(root).as_posix()):
            rel = path.relative_to(root).as_posix()
            h.update(rel.encode("utf-8"))
            h.update(b"\x00")
            h.update(path.read_bytes())
            h.update(b"\x00")
    else:
        h.update(str(root).encode("utf-8"))
    return h.hexdigest()[:16]


def is_valid_baseline_cache(
    payload: Any,
    *,
    expected_suite: str,
    expected_mode: str,
    expected_cpus: int,
    expected_time_limit: int,
    expected_seed: int,
    expected_stock_fp: str,
    expected_suite_fp: str,
    expected_tasks: list[str],
) -> bool:
    """Return True only when cached stock baseline matches current schema, fingerprints, and telemetry."""
    if not isinstance(payload, dict):
        return False
    if payload.get("cache_schema_version") != CACHE_SCHEMA_VERSION:
        return False
    if payload.get("stock_fingerprint") != expected_stock_fp:
        return False
    if payload.get("suite_fingerprint") != expected_suite_fp:
        return False
    if (
        payload.get("suite") != expected_suite
        or payload.get("mode") != expected_mode
        or int(payload.get("cpus", -1)) != int(expected_cpus)
        or int(payload.get("time_limit", -1)) != int(expected_time_limit)
        or int(payload.get("seed", -1)) != int(expected_seed)
    ):
        return False
    tasks = payload.get("tasks")
    if not isinstance(tasks, dict) or set(tasks.keys()) != set(expected_tasks):
        return False
    for row in tasks.values():
        if not isinstance(row, dict):
            return False
        if "evolution" not in row or "hpo" not in row:
            return False
    return True


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, ensure_ascii=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def compute_robust_stats(gains: list[float]) -> dict[str, Any]:
    """Compute mean, median, 25%-trimmed IQM, q10 tail, and leave-one-out min mean."""
    if not gains:
        return {
            "mean_relative_gain_pct": None,
            "median_relative_gain_pct": None,
            "iqm_relative_gain_pct": None,
            "q10_task_gain_pct": None,
            "l1o_min_mean_gain_pct": None,
            "l1o_all_positive": False,
        }
    vals = [float(x) for x in gains]
    s = sorted(vals)
    n = len(s)
    mean_v = sum(s) / n
    median_v = float(statistics.median(s))
    if n >= 4:
        k = n // 4
        trimmed = s[k : n - k]
        iqm_v = sum(trimmed) / len(trimmed) if trimmed else median_v
    else:
        iqm_v = median_v
    pos = 0.10 * (n - 1)
    lo = int(math.floor(pos))
    hi = min(n - 1, lo + 1)
    frac = pos - lo
    q10_v = s[lo] + frac * (s[hi] - s[lo])
    if n >= 2:
        total = sum(s)
        l1o_min = min((total - x) / (n - 1) for x in s)
        l1o_pos = l1o_min > 0.0
    else:
        l1o_min = None
        l1o_pos = False
    return {
        "mean_relative_gain_pct": round(mean_v, 4),
        "median_relative_gain_pct": round(median_v, 4),
        "iqm_relative_gain_pct": round(iqm_v, 4),
        "q10_task_gain_pct": round(q10_v, 4),
        "l1o_min_mean_gain_pct": round(l1o_min, 4) if l1o_min is not None else None,
        "l1o_all_positive": bool(l1o_pos),
    }


def anonymize_eval_report(report: dict[str, Any]) -> dict[str, Any]:
    """Strip dataset names from an evaluation report before showing it to the agent."""
    anon_tasks: dict[str, Any] = {}
    name_map: dict[str, str] = {}
    type_counts: dict[str, int] = {}
    for orig_name, row in (report.get("tasks") or {}).items():
        task_type = str(row.get("task", "unknown"))
        type_counts[task_type] = type_counts.get(task_type, 0) + 1
        anon_name = f"task_{task_type}_{type_counts[task_type]}"
        name_map[str(orig_name)] = anon_name
        anon_row = dict(row)
        if "name" in anon_row:
            anon_row["name"] = anon_name
        anon_tasks[anon_name] = anon_row
    out = {**report, "tasks": anon_tasks, "anonymized": True}
    if "search_skipped_tasks" in out and isinstance(out["search_skipped_tasks"], list):
        out["search_skipped_tasks"] = [
            name_map.get(str(n), f"task_unknown_{idx + 1}")
            for idx, n in enumerate(out["search_skipped_tasks"])
        ]
    return out


def _extract_hook_error_count(hook_telemetry: dict[str, Any] | None) -> int:
    """Recursively sum numeric hook_error_count fields in telemetry dicts."""
    if not isinstance(hook_telemetry, dict):
        return 0
    total = 0
    for key, val in hook_telemetry.items():
        if key == "hook_error_count" and isinstance(val, (int, float)) and not isinstance(val, bool):
            total += int(val)
        elif isinstance(val, dict):
            total += _extract_hook_error_count(val)
    return total


_TRACEBACK_ERR_RE = re.compile(
    r"\b(NameError|AttributeError|UnboundLocalError|ImportError|SyntaxError|TypeError)\b"
)


def _check_stderr_for_modified_tracebacks(
    stderr_text: str,
    changed_paths: list[str] | None,
) -> str | None:
    """Detect runtime/swallowed traceback errors referencing modified .py files."""
    if not stderr_text or not changed_paths:
        return None
    py_tokens: set[str] = set()
    for p in changed_paths:
        norm = str(p).replace("\\", "/").strip()
        if not norm.endswith(".py"):
            continue
        py_tokens.add(norm)
        base = Path(norm).name
        if base and base != "__init__.py":
            py_tokens.add(base)
    if not py_tokens:
        return None
    lines = stderr_text.splitlines()
    for idx, line in enumerate(lines):
        if not _TRACEBACK_ERR_RE.search(line):
            continue
        window = "\n".join(lines[max(0, idx - 6) : min(len(lines), idx + 2)])
        for tok in sorted(py_tokens):
            if tok in window:
                return f"Traceback referencing modified file {tok}: {line.strip()[:260]}"
    return None


def _generate_alignment_sanity_cases() -> list[dict[str, Any]]:
    """Tiny deterministic linearly-separable tasks catching scrambled OOF/CV row alignment."""
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(707)
    n_total, n_train = 220, 160
    X = rng.normal(0.0, 1.0, size=(n_total, 4))
    y_bin = ((X[:, 0] + 0.5 * X[:, 1]) > 0.0).astype(int).tolist()
    df_b = pd.DataFrame({f"f{i}": X[:, i] for i in range(4)})

    X_r = rng.normal(0.0, 1.0, size=(n_total, 4))
    y_reg = (2.0 * X_r[:, 0] - 1.0 * X_r[:, 1] + rng.normal(0.0, 0.25, n_total)).astype(float).tolist()
    df_r = pd.DataFrame({f"r{i}": X_r[:, i] for i in range(4)})

    def _pack(df: pd.DataFrame) -> dict[str, Any]:
        return {
            "columns": list(df.columns),
            "dtypes": {c: "float" for c in df.columns},
            "data": {c: df[c].astype(float).tolist() for c in df.columns},
        }

    return [
        {
            "name": "sanity_align_binary",
            "task": "binary",
            "input_format": "dataframe",
            "metric_name": "roc_auc",
            "higher_is_better": True,
            "train_x": _pack(df_b.iloc[:n_train]),
            "test_x": _pack(df_b.iloc[n_train:]),
            "train_y": y_bin[:n_train],
            "test_y": y_bin[n_train:],
            "row_ids": [f"b_{i}" for i in range(n_total - n_train)],
            "classes": [0, 1],
            "n_train": n_train,
            "n_test": n_total - n_train,
            "n_features": 4,
            "min_auc": 0.85,
        },
        {
            "name": "sanity_align_regression",
            "task": "regression",
            "input_format": "dataframe",
            "metric_name": "rmse",
            "higher_is_better": False,
            "train_x": _pack(df_r.iloc[:n_train]),
            "test_x": _pack(df_r.iloc[n_train:]),
            "train_y": y_reg[:n_train],
            "test_y": y_reg[n_train:],
            "row_ids": [f"r_{i}" for i in range(n_total - n_train)],
            "classes": None,
            "n_train": n_train,
            "n_test": n_total - n_train,
            "n_features": 4,
            "min_r2": 0.60,
        },
    ]


class DevEvaluator:
    """Runs isolated profiling snippets, Stage 0 contract smoke tests, and Cascade DEV."""

    def __init__(
        self,
        run_dir: Path,
        stock_root: Path,
        python_executable: Path,
        *,
        cpus: int = 8,
        fast_seconds: int = 25,
        full_seconds: int = 60,
        seed: int = 42,
        suite: str = "auto",
        dataset_dir: Path | None = None,
        max_rows_override: int | None = None,
        use_cache: bool = True,
    ):
        self.run_dir = Path(run_dir).resolve()
        default_reg = Path(__file__).resolve().parents[2] / "dataset_registry.json"
        if default_reg.is_file():
            validate_dataset_registry(default_reg)
        self.stock_root = Path(stock_root).resolve(strict=True)
        py_path = Path(python_executable).absolute()
        if not py_path.exists():
            raise FileNotFoundError(f"Worker python not found: {py_path}")
        self.python = str(py_path)
        self.cpus = int(cpus)
        self.fast_seconds = int(fast_seconds)
        self.full_seconds = int(full_seconds)
        self.seed = int(seed)
        self.dataset_dir = Path(dataset_dir).resolve() if dataset_dir is not None else None
        self.suite = "domain" if self.dataset_dir is not None else resolve_suite(suite)
        self.max_rows_override = int(max_rows_override) if max_rows_override is not None else None
        self.use_cache = bool(use_cache)
        self.stock_fingerprint = stock_tree_fingerprint(self.stock_root)
        self.worker_path = Path(__file__).with_name("dev_worker.py").resolve(strict=True)
        self.evals_dir = self.run_dir / "evals"
        self.evals_dir.mkdir(parents=True, exist_ok=True)
        self._eval_counter = len(list(self.evals_dir.glob("eval-*.json")))

    def _base_env(self, fedot_source: Path, work_dir: Path, *, cpus: int | None = None) -> dict[str, str]:
        mpl_dir = work_dir / "mpl_cache"
        mpl_dir.mkdir(parents=True, exist_ok=True)
        threads = str(cpus if cpus is not None else self.cpus)
        return {
            "PATH": "/usr/bin:/bin:/usr/local/bin",
            "HOME": str(work_dir),
            "TMPDIR": str(work_dir),
            "MPLCONFIGDIR": str(mpl_dir),
            "PYTHONPATH": str(Path(fedot_source).resolve()),
            "PYTHONNOUSERSITE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "CUDA_VISIBLE_DEVICES": "",
            "OPENBLAS_NUM_THREADS": threads,
            "OMP_NUM_THREADS": threads,
            "MKL_NUM_THREADS": threads,
            "NUMEXPR_NUM_THREADS": threads,
            "PYTHONHASHSEED": str(self.seed),
        }

    def run_python(
        self,
        code: str,
        fedot_source: Path,
        *,
        timeout: int = 60,
    ) -> dict[str, Any]:
        """Run a profiling/diagnostic Python snippet against stock or candidate FEDOT."""
        timeout = max(5, min(int(timeout), 300))
        fedot_source = Path(fedot_source).resolve(strict=True)
        with tempfile.TemporaryDirectory(prefix="evolve_py_") as tmp:
            work_dir = Path(tmp)
            script = work_dir / "snippet.py"
            preamble = (
                "import pathlib, sys\n"
                f"sys.path.insert(0, {str(fedot_source)!r})\n"
                "try:\n"
                "    import golem.core.paths as _gp, fedot.core.utils as _fu\n"
                f"    _gc = pathlib.Path({str(work_dir / 'GOLEM_CACHE')!r}); _gc.mkdir(exist_ok=True)\n"
                f"    _fc = pathlib.Path({str(work_dir / 'FEDOT_CACHE')!r}); _fc.mkdir(exist_ok=True)\n"
                "    _gp.default_data_dir = lambda: str(_gc)\n"
                "    _fu.default_fedot_data_dir = lambda: str(_fc)\n"
                "except Exception:\n"
                "    pass\n"
            )
            script.write_text(preamble + "\n" + code, encoding="utf-8")
            env = self._base_env(fedot_source, work_dir)
            started = time.monotonic()
            proc = run_process(
                [self.python, str(script)],
                cwd=work_dir,
                env=env,
                timeout=timeout,
            )
            elapsed = time.monotonic() - started
        return {
            "status": proc.status,
            "returncode": proc.returncode,
            "seconds": round(elapsed, 3),
            "stdout": proc.stdout[-8000:],
            "stderr": proc.stderr[-4000:],
        }

    def _eval_single_task(
        self,
        task_data: dict[str, Any],
        fedot_source: Path,
        time_limit: int,
        *,
        cpus_override: int | None = None,
        seed_override: int | None = None,
        watchdog_override: int | None = None,
        fedot_overrides: dict[str, Any] | None = None,
        verify_lifecycle: bool = False,
    ) -> dict[str, Any]:
        fedot_source = Path(fedot_source).resolve(strict=True)
        use_cpus = int(cpus_override if cpus_override is not None else self.cpus)
        use_seed = int(seed_override if seed_override is not None else self.seed)
        with tempfile.TemporaryDirectory(prefix="evolve_dev_task_") as tmp:
            work_dir = Path(tmp)
            req_file = work_dir / "request.json"
            req_payload: dict[str, Any] = {
                "fedot_source": str(fedot_source),
                "task": task_data["task"],
                "input_format": task_data.get("input_format", "dataframe"),
                "train_x": task_data["train_x"],
                "train_y": task_data["train_y"],
                "test_x": task_data["test_x"],
                "row_ids": task_data["row_ids"],
                "classes": task_data["classes"],
                "time_limit": time_limit,
                "cpus": use_cpus,
                "seed": use_seed,
            }
            if fedot_overrides:
                req_payload["fedot_overrides"] = dict(fedot_overrides)
            if verify_lifecycle:
                req_payload["verify_lifecycle"] = True
            req_file.write_text(json.dumps(req_payload), encoding="utf-8")
            env = self._base_env(fedot_source, work_dir, cpus=use_cpus)
            env["PYTHONHASHSEED"] = str(use_seed)
            watchdog_timeout = (
                int(watchdog_override)
                if watchdog_override is not None
                else max(time_limit + 90, int(time_limit * 2.5) + 45)
            )
            started = time.monotonic()
            proc = run_process(
                [self.python, str(self.worker_path), str(req_file)],
                cwd=work_dir,
                env=env,
                timeout=watchdog_timeout,
            )
            wall_seconds = time.monotonic() - started

        entry: dict[str, Any] = {
            "name": task_data["name"],
            "task": task_data["task"],
            "metric_name": task_data["metric_name"],
            "higher_is_better": task_data["higher_is_better"],
            "n_train": task_data.get("n_train"),
            "n_test": task_data.get("n_test"),
            "n_features": task_data.get("n_features"),
            "time_limit": time_limit,
            "wall_seconds": round(wall_seconds, 3),
            "process_status": proc.status,
            "returncode": proc.returncode,
            "metric": None,
            "fit_seconds": None,
            "predict_seconds": None,
            "was_optimised": None,
            "pipeline": None,
            "stage_times": {},
            "evolution": {},
            "hpo": {},
            "hook_telemetry": {},
            "stderr_tail": (proc.stderr or "")[-3000:],
            "error": None,
        }
        if proc.status != "ok" or proc.returncode != 0:
            entry["error"] = (proc.stderr or proc.stdout or f"worker {proc.status}")[-2500:]
            return entry
        try:
            output = json.loads(proc.stdout)
            if output.get("row_ids") != task_data["row_ids"]:
                raise ValueError("Worker returned mismatched row_ids")
            metric_val = score_predictions(
                task_data["task"],
                task_data["test_y"],
                output["predictions"],
                classes=task_data["classes"],
                prediction_classes=output.get("prediction_classes"),
            )
            if metric_val is None or not math.isfinite(metric_val):
                raise ValueError("Non-finite metric")
            entry["metric"] = float(metric_val)
            entry["fit_seconds"] = round(float(output.get("fit_seconds", 0.0)), 3)
            entry["predict_seconds"] = round(float(output.get("predict_seconds", 0.0)), 3)
            entry["was_optimised"] = bool(output.get("was_optimised", False))
            entry["pipeline"] = str(output.get("pipeline", ""))[:1200]
            entry["stage_times"] = output.get("stage_times") or {}
            entry["evolution"] = output.get("evolution") or {}
            entry["hpo"] = output.get("hpo") or {}
            entry["hook_telemetry"] = output.get("hook_telemetry") or {}
        except Exception as exc:
            entry["error"] = f"{type(exc).__name__}: {exc}\n{proc.stderr[-1500:]}"
        return entry

    def run_optimizer_smoke(
        self,
        fedot_source: Path,
        *,
        time_limit: int = 30,
        watchdog: int = 75,
    ) -> dict[str, Any]:
        """Direct smoke test verifying evolutionary selection & valid offspring (NOT a quality metric)."""
        case = generate_optimizer_smoke_case()
        row = self._eval_single_task(
            case,
            fedot_source,
            time_limit,
            cpus_override=min(self.cpus, 4),
            watchdog_override=watchdog,
            fedot_overrides={
                "available_operations": ["logit", "dt", "knn", "scaling"],
                "with_tuning": False,
                "cv_folds": 2,
                "pop_size": 6,
                "num_of_generations": 3,
            },
        )
        evo = row.get("evolution") or {}
        hpo = row.get("hpo") or {}
        gens_after = int(evo.get("generations_after_initial", 0) or 0)
        valid_offspring = int(evo.get("valid_offspring_count", 0) or 0)
        novel_offspring = int(evo.get("novel_valid_offspring_count", 0) or 0)
        evo_ran = bool(evo.get("evolution_actually_ran", False))
        passed = (
            row["metric"] is not None
            and row["error"] is None
            and evo_ran
            and gens_after >= 1
            and valid_offspring >= 1
        )
        err = row["error"]
        if err is None and not passed:
            err = (
                f"Optimizer smoke did not complete post-initial evolution: "
                f"generations_after_initial={gens_after}, valid_offspring={valid_offspring}, "
                f"was_optimised={row.get('was_optimised')}"
            )
        return {
            "kind": "smoke",
            "is_quality_metric": False,
            "passed": passed,
            "wall_seconds": row["wall_seconds"],
            "was_optimised": row.get("was_optimised"),
            "generations_total": int(evo.get("generations_total", 0) or 0),
            "generations_after_initial": gens_after,
            "initial_population_size": int(evo.get("initial_population_size", 0) or 0),
            "valid_offspring_count": valid_offspring,
            "novel_valid_offspring_count": novel_offspring,
            "offspring_by_operator": evo.get("offspring_by_operator") or {},
            "evolution_actually_ran": evo_ran,
            "hpo_ran": bool(hpo.get("hpo_ran", False)),
            "stage_times": row.get("stage_times") or {},
            "pipeline": row.get("pipeline"),
            "error": err,
        }

    def run_regression_suite(
        self,
        fedot_source: Path,
        *,
        time_limit: int = 10,
        watchdog_per_case: int = 45,
    ) -> dict[str, Any]:
        """Separated targeted regression & stress suite (never mixed into quality gain %)."""
        results: dict[str, Any] = {}
        passed_count = 0

        # 1. Fast deterministic component regression for predict-time None -> float conversion
        comp = self.run_python(_REGRESSION_NONE_SNIPPET, fedot_source, timeout=25)
        comp_passed = (
            comp["status"] == "ok"
            and comp["returncode"] == 0
            and "REGRESSION_NONE_OK" in comp["stdout"]
        )
        if comp_passed:
            passed_count += 1
        results["reg_predict_none_type_conversion"] = {
            "passed": comp_passed,
            "task": "preprocessing_unit",
            "wall_seconds": comp["seconds"],
            "max_wall_seconds": 25.0,
            "budget_ok": comp["seconds"] <= 25.0,
            "error": None if comp_passed else (comp["stderr"] or comp["stdout"])[-1200:],
        }

        # 2. End-to-end synthetic stress regressions
        stress = self.run_stress_diagnostics(
            fedot_source,
            time_limit=time_limit,
            watchdog_per_case=watchdog_per_case,
        )
        for name, info in stress["cases"].items():
            results[name] = info
            if info.get("passed"):
                passed_count += 1

        return {
            "kind": "regression",
            "is_quality_metric": False,
            "passed_count": passed_count,
            "total": len(results),
            "cases": results,
        }

    @staticmethod
    def compare_regressions(
        stock_reg: dict[str, Any], candidate_reg: dict[str, Any]
    ) -> dict[str, Any]:
        """Compare stock vs candidate regression outcomes without mixing into quality gain."""
        s_cases = stock_reg.get("cases") or {}
        c_cases = candidate_reg.get("cases") or {}
        all_names = sorted(set(s_cases) | set(c_cases))
        fixed, broken, still_fail, still_pass = [], [], [], []
        for name in all_names:
            sp = bool((s_cases.get(name) or {}).get("passed", False))
            cp = bool((c_cases.get(name) or {}).get("passed", False))
            if not sp and cp:
                fixed.append(name)
            elif sp and not cp:
                broken.append(name)
            elif not sp and not cp:
                still_fail.append(name)
            else:
                still_pass.append(name)
        return {
            "fixed_from_stock": fixed,
            "newly_broken": broken,
            "still_failing": still_fail,
            "still_passing": still_pass,
        }

    def run_stress_diagnostics(
        self,
        fedot_source: Path,
        *,
        time_limit: int = 10,
        watchdog_per_case: int = 45,
    ) -> dict[str, Any]:
        """Non-blocking synthetic reliability & timeout-budget stress diagnostics."""
        cases = generate_stress_cases()
        results: dict[str, Any] = {}
        passed_count = 0
        smoke_cpus = min(self.cpus, 4)

        for case in cases:
            row = self._eval_single_task(
                case,
                fedot_source,
                time_limit,
                cpus_override=smoke_cpus,
                watchdog_override=watchdog_per_case,
            )
            max_wall = float(case.get("max_wall_seconds", float("inf")))
            budget_ok = row["wall_seconds"] <= max_wall
            passed = row["metric"] is not None and row["error"] is None and budget_ok
            if passed:
                passed_count += 1
            results[case["name"]] = {
                "passed": passed,
                "task": case["task"],
                "metric": round(row["metric"], 5) if row["metric"] is not None else None,
                "wall_seconds": row["wall_seconds"],
                "max_wall_seconds": max_wall if math.isfinite(max_wall) else None,
                "budget_ok": budget_ok,
                "error": row["error"],
            }

        return {
            "passed_count": passed_count,
            "total": len(cases),
            "cases": results,
        }

    def _run_prediction_sanity_check(
        self,
        fedot_source: Path,
        *,
        time_limit: int = 8,
        watchdog_per_case: int = 45,
        changed_paths: list[str] | None = None,
    ) -> dict[str, Any]:
        """Fast sanity check catching scrambled shuffled-CV OOF/stacking alignment bugs."""
        cases = _generate_alignment_sanity_cases()
        smoke_cpus = min(self.cpus, 2)
        details: dict[str, Any] = {}
        all_ok = True
        first_err: str | None = None
        for case in cases:
            row = self._eval_single_task(
                case,
                fedot_source,
                time_limit,
                cpus_override=smoke_cpus,
                watchdog_override=watchdog_per_case,
                verify_lifecycle=True,
            )
            metric = row.get("metric")
            hook_err_cnt = _extract_hook_error_count(row.get("hook_telemetry"))
            tb_err = _check_stderr_for_modified_tracebacks(
                str(row.get("stderr_tail") or ""), changed_paths
            )
            err = row.get("error")
            score_ok = metric is not None
            r2_val: float | None = None
            if score_ok and case["task"] == "binary":
                score_ok = float(metric) >= float(case["min_auc"])
                if not score_ok:
                    err = err or f"Sanity AUC too low: {metric:.4f} < {case['min_auc']:.2f} (possible OOF/CV misalignment)"
            elif score_ok and case["task"] == "regression":
                y_test = case["test_y"]
                y_mean = sum(y_test) / len(y_test)
                y_var = sum((v - y_mean) ** 2 for v in y_test) / len(y_test)
                r2_val = 1.0 - (float(metric) ** 2) / max(y_var, 1e-12)
                score_ok = r2_val >= float(case["min_r2"])
                if not score_ok:
                    err = err or f"Sanity R2 too low: {r2_val:.4f} < {case['min_r2']:.2f} (rmse={metric:.4f}, possible OOF/CV misalignment)"
            if hook_err_cnt > 0:
                err = err or f"hook_error_count={hook_err_cnt} > 0"
            if tb_err is not None:
                err = err or tb_err
            passed = bool(score_ok and row.get("error") is None and hook_err_cnt == 0 and tb_err is None)
            details[case["name"]] = {
                "passed": passed,
                "task": case["task"],
                "metric": round(float(metric), 5) if metric is not None else None,
                "r2": round(r2_val, 4) if r2_val is not None else None,
                "hook_error_count": hook_err_cnt,
                "wall_seconds": row.get("wall_seconds"),
                "error": err,
            }
            if not passed:
                all_ok = False
                if first_err is None:
                    first_err = f"[{case['name']}] {err}"
                break
        return {"passed": all_ok, "cases": details, "error": first_err}

    def run_ts_forecasting_smoke(
        self,
        candidate_fedot_source: Path,
        *,
        time_limit: int = 20,
        watchdog: int = 90,
        changed_paths: list[str] | None = None,
    ) -> dict[str, Any]:
        """Fast isolated ts_forecasting non-regression contract check (fit -> forecast -> unfit)."""
        prev_t = os.environ.get("EVOLVE_TS_SMOKE_TIMEOUT_S")
        os.environ["EVOLVE_TS_SMOKE_TIMEOUT_S"] = str(int(time_limit))
        try:
            res = self.run_python(_TS_SMOKE_SNIPPET, candidate_fedot_source, timeout=watchdog)
        finally:
            if prev_t is None:
                os.environ.pop("EVOLVE_TS_SMOKE_TIMEOUT_S", None)
            else:
                os.environ["EVOLVE_TS_SMOKE_TIMEOUT_S"] = prev_t

        payload: dict[str, Any] = {}
        marker = "__TS_SMOKE_JSON__"
        for line in (res.get("stdout") or "").splitlines():
            if marker in line:
                try:
                    payload = json.loads(line.split(marker, 1)[1].strip())
                except Exception:
                    payload = {}
                break

        hook_err_cnt = _extract_hook_error_count(payload.get("hook_telemetry"))
        tb_err = _check_stderr_for_modified_tracebacks(
            str(res.get("stderr") or ""), changed_paths
        )
        err: str | None = None
        if res.get("status") != "ok" or int(res.get("returncode", 1)) != 0 or payload.get("status") != "ok":
            err = (res.get("stderr") or res.get("stdout") or f"ts_smoke status={res.get('status')}")[-1200:]
        elif hook_err_cnt > 0:
            err = f"Non-zero hook_error_count={hook_err_cnt} inside ts_forecasting smoke"
        elif tb_err is not None:
            err = tb_err

        passed = err is None
        return {
            "passed": passed,
            "task": "ts_forecasting",
            "rmse": payload.get("rmse"),
            "y_std": payload.get("y_std"),
            "wall_seconds": res.get("seconds"),
            "pipeline": payload.get("pipeline"),
            "hook_error_count": hook_err_cnt,
            "error": err,
        }

    def run_contract_smoke(
        self,
        candidate_fedot_source: Path,
        *,
        time_limit: int = 8,
        watchdog_per_case: int = 45,
        include_stress: bool = False,
        changed_paths: list[str] | None = None,
        patch_diff: str | None = None,
        verify_alignment: bool = True,
        check_ts_regression: bool = True,
        include_ts: bool = False,
    ) -> dict[str, Any]:
        """Stage 0: scope-aware edge-case, lifecycle, hook-error, traceback, alignment, and TS contract suite."""
        patch_scope = (
            classify_patch_scope(changed_paths, fedot_root=candidate_fedot_source)
            if changed_paths is not None
            else {
                "scope": "core_shared" if include_ts else "tabular_only",
                "affected_domains": ["binary", "multiclass", "regression", "ts_forecasting"]
                if include_ts
                else ["binary", "multiclass", "regression"],
                "smoke_domains": ["tabular", "ts_forecasting"] if include_ts else ["tabular"],
                "eval_task_types": ["binary", "multiclass", "regression"],
                "required_dataset_traits": {},
                "run_tabular_eval": True,
                "run_ts_smoke": bool(include_ts),
                "file_scopes": {},
                "reverse_dependents_count": 0,
                "reverse_dependents_sample": [],
                "impact_reason": "Default scope (changed_paths not specified).",
            }
        )
        run_tabular_smoke = "tabular" in (patch_scope.get("smoke_domains") or [])
        run_ts_smoke = bool(
            include_ts or (check_ts_regression and patch_scope.get("run_ts_smoke"))
        )

        results: dict[str, Any] = {}
        first_error: str | None = None
        all_passed = True
        total_hook_errors = 0
        smoke_cpus = min(self.cpus, 4)

        if run_tabular_smoke:
            cases = generate_contract_cases()
            for case in cases:
                row = self._eval_single_task(
                    case,
                    candidate_fedot_source,
                    time_limit,
                    cpus_override=smoke_cpus,
                    watchdog_override=watchdog_per_case,
                    verify_lifecycle=True,
                )
                hook_err_cnt = _extract_hook_error_count(row.get("hook_telemetry"))
                total_hook_errors += hook_err_cnt
                tb_err = _check_stderr_for_modified_tracebacks(
                    str(row.get("stderr_tail") or ""), changed_paths
                )
                case_err = row.get("error")
                if case_err is None and hook_err_cnt > 0:
                    case_err = f"Non-zero hook_error_count={hook_err_cnt} inside contract smoke"
                elif case_err is None and tb_err is not None:
                    case_err = tb_err
                passed = (
                    row["metric"] is not None
                    and row["error"] is None
                    and hook_err_cnt == 0
                    and tb_err is None
                )
                results[case["name"]] = {
                    "passed": passed,
                    "task": case["task"],
                    "metric": round(row["metric"], 5) if row["metric"] is not None else None,
                    "wall_seconds": row["wall_seconds"],
                    "hook_error_count": hook_err_cnt,
                    "error": case_err,
                }
                if not passed:
                    all_passed = False
                    if first_error is None:
                        first_error = f"[{case['name']}] {case_err}"
                    break

        alignment_sanity = None
        if all_passed and run_tabular_smoke and verify_alignment:
            alignment_sanity = self._run_prediction_sanity_check(
                candidate_fedot_source,
                time_limit=time_limit,
                watchdog_per_case=watchdog_per_case,
                changed_paths=changed_paths,
            )
            for c_info in (alignment_sanity.get("cases") or {}).values():
                total_hook_errors += int(c_info.get("hook_error_count") or 0)
            if not alignment_sanity["passed"]:
                all_passed = False
                if first_error is None:
                    first_error = alignment_sanity.get("error")

        ts_smoke = None
        if all_passed and run_ts_smoke:
            ts_smoke = self.run_ts_forecasting_smoke(
                candidate_fedot_source,
                time_limit=max(time_limit, 20),
                watchdog=max(watchdog_per_case, 90),
                changed_paths=changed_paths,
            )
            total_hook_errors += int(ts_smoke.get("hook_error_count") or 0)
            if not ts_smoke["passed"]:
                all_passed = False
                if first_error is None:
                    first_error = f"[ts_forecasting_smoke] {ts_smoke.get('error')}"

        wiring_gate = None
        if all_passed and patch_diff:
            wiring_gate = run_wiring_activation_probe(
                candidate_fedot_source,
                patch_diff,
                Path(self.python),
                timeout_s=max(time_limit, 10),
                watchdog_s=max(watchdog_per_case, 45),
            )
            if not wiring_gate["passed"]:
                all_passed = False
                if first_error is None:
                    first_error = f"[wiring_gate] {wiring_gate.get('error')}"

        out: dict[str, Any] = {
            "kind": "smoke",
            "is_quality_metric": False,
            "passed": all_passed,
            "patch_scope": patch_scope,
            "hook_error_count": total_hook_errors,
            "cases": results,
            "alignment_sanity": alignment_sanity,
            "ts_smoke": ts_smoke,
            "wiring_gate": wiring_gate,
            "error": first_error,
        }
        if include_stress:
            out["stress_diagnostics"] = self.run_stress_diagnostics(candidate_fedot_source)
        return out

    def _run_suite(
        self,
        fedot_source: Path,
        mode: str,
        *,
        suite_override: str | None = None,
        task_names: list[str] | None = None,
        time_limit_override: int | None = None,
        max_rows_override: int | None = None,
        seed_override: int | None = None,
    ) -> dict[str, Any]:
        suite_name = suite_override or self.suite
        is_holdout = suite_name in ("openml_holdout", "synthetic_holdout")
        time_limit = (
            int(time_limit_override)
            if time_limit_override is not None
            else (self.fast_seconds if mode == "fast" else self.full_seconds)
        )
        eff_max_rows = max_rows_override if max_rows_override is not None else self.max_rows_override
        use_seed = int(seed_override if seed_override is not None else self.seed)
        if task_names is not None:
            names = list(task_names)
        elif is_holdout:
            names = list_holdout_tasks(suite_name)
        else:
            names = list_tasks(mode, suite=suite_name, dataset_dir=self.dataset_dir)

        tasks = []
        for name in names:
            if is_holdout:
                task_data = generate_holdout_task(name, max_rows_override=eff_max_rows)
            else:
                task_data = generate_task(
                    name, dataset_dir=self.dataset_dir, max_rows_override=eff_max_rows
                )
            tasks.append(
                self._eval_single_task(
                    task_data,
                    fedot_source,
                    time_limit,
                    seed_override=use_seed,
                )
            )

        return {
            "cache_schema_version": CACHE_SCHEMA_VERSION,
            "stock_fingerprint": self.stock_fingerprint,
            "suite_fingerprint": dev_suite_fingerprint(
                suite_name,
                mode,
                max_rows_override=eff_max_rows,
                dataset_dir=self.dataset_dir,
            ),
            "suite": suite_name,
            "mode": mode,
            "cpus": self.cpus,
            "time_limit": time_limit,
            "seed": use_seed,
            "max_rows_override": eff_max_rows,
            "tasks": {t["name"]: t for t in tasks},
        }

    def get_or_run_stock_baseline(
        self,
        mode: str = "fast",
        *,
        force_refresh: bool = False,
    ) -> dict[str, Any]:
        time_limit = self.fast_seconds if mode == "fast" else self.full_seconds
        suite_fp = dev_suite_fingerprint(
            self.suite,
            mode,
            max_rows_override=self.max_rows_override,
            dataset_dir=self.dataset_dir,
        )
        expected_tasks = list_tasks(mode, suite=self.suite, dataset_dir=self.dataset_dir)
        cache_path = (
            self.run_dir
            / f"stock_baseline_v{CACHE_SCHEMA_VERSION}_{self.suite}_{mode}_cpu{self.cpus}_{time_limit}s_{suite_fp[:8]}.json"
        )
        if self.use_cache and not force_refresh and cache_path.is_file():
            try:
                cached = json.loads(cache_path.read_text(encoding="utf-8"))
                if is_valid_baseline_cache(
                    cached,
                    expected_suite=self.suite,
                    expected_mode=mode,
                    expected_cpus=self.cpus,
                    expected_time_limit=time_limit,
                    expected_seed=self.seed,
                    expected_stock_fp=self.stock_fingerprint,
                    expected_suite_fp=suite_fp,
                    expected_tasks=expected_tasks,
                ):
                    return cached
            except Exception:
                pass
        baseline = self._run_suite(self.stock_root, mode)
        _atomic_write_json(cache_path, baseline)
        return baseline

    def _compare_suite_results(
        self,
        stock: dict[str, Any],
        cand: dict[str, Any],
        names: list[str],
        *,
        suite_name: str,
        mode: str,
        kind: str = "quality",
        save_eval_file: bool = True,
    ) -> dict[str, Any]:
        comparisons: dict[str, Any] = {}
        gains: list[float] = []
        evolved_gains: list[float] = []
        gains_by_type: dict[str, list[float]] = {}
        runtime_ratios: list[float] = []
        wins = ties = losses = failures = 0
        stock_evo_ran = cand_evo_ran = 0
        stock_hpo_ran = cand_hpo_ran = 0
        stock_hpo_valid_total = stock_hpo_invalid_total = 0
        cand_hpo_valid_total = cand_hpo_invalid_total = 0
        search_skipped_tasks: list[str] = []
        first_error: str | None = None

        for name in names:
            s = stock["tasks"][name]
            c = cand["tasks"][name]
            s_evo = s.get("evolution") or {}
            c_evo = c.get("evolution") or {}
            s_hpo = s.get("hpo") or {}
            c_hpo = c.get("hpo") or {}
            s_st = s.get("stage_times") or {}
            c_st = c.get("stage_times") or {}

            s_evo_ok = bool(s_evo.get("evolution_actually_ran", False))
            c_evo_ok = bool(c_evo.get("evolution_actually_ran", False))
            if s_evo_ok:
                stock_evo_ran += 1
            if c_evo_ok:
                cand_evo_ran += 1
            if bool(s_hpo.get("hpo_ran", False)):
                stock_hpo_ran += 1
            if bool(c_hpo.get("hpo_ran", False)):
                cand_hpo_ran += 1
            if s_hpo.get("hpo_valid_evals") is not None:
                stock_hpo_valid_total += int(s_hpo.get("hpo_valid_evals") or 0)
            if s_hpo.get("hpo_invalid_evals") is not None:
                stock_hpo_invalid_total += int(s_hpo.get("hpo_invalid_evals") or 0)
            if c_hpo.get("hpo_valid_evals") is not None:
                cand_hpo_valid_total += int(c_hpo.get("hpo_valid_evals") or 0)
            if c_hpo.get("hpo_invalid_evals") is not None:
                cand_hpo_invalid_total += int(c_hpo.get("hpo_invalid_evals") or 0)
            if not s_evo_ok or not c_evo_ok:
                search_skipped_tasks.append(name)

            telemetry_fields = {
                "stock_preset": s_evo.get("selected_preset"),
                "candidate_preset": c_evo.get("selected_preset"),
                "stock_optimised": s.get("was_optimised"),
                "candidate_optimised": c.get("was_optimised"),
                "stock_generations_after_initial": s_evo.get("generations_after_initial"),
                "candidate_generations_after_initial": c_evo.get("generations_after_initial"),
                "stock_valid_offspring": s_evo.get("valid_offspring_count"),
                "candidate_valid_offspring": c_evo.get("valid_offspring_count"),
                "stock_novel_valid_offspring": s_evo.get("novel_valid_offspring_count"),
                "candidate_novel_valid_offspring": c_evo.get("novel_valid_offspring_count"),
                "stock_evolution_actually_ran": s_evo_ok,
                "candidate_evolution_actually_ran": c_evo_ok,
                "stock_hpo_ran": bool(s_hpo.get("hpo_ran", False)),
                "candidate_hpo_ran": bool(c_hpo.get("hpo_ran", False)),
                "stock_tuning_s": s_hpo.get("tuning_s"),
                "candidate_tuning_s": c_hpo.get("tuning_s"),
                "stock_hpo_evals": s_hpo.get("hpo_evals"),
                "candidate_hpo_evals": c_hpo.get("hpo_evals"),
                "stock_hpo_valid_evals": s_hpo.get("hpo_valid_evals"),
                "candidate_hpo_valid_evals": c_hpo.get("hpo_valid_evals"),
                "stock_hpo_invalid_evals": s_hpo.get("hpo_invalid_evals"),
                "candidate_hpo_invalid_evals": c_hpo.get("hpo_invalid_evals"),
                "stock_composing_s": s_st.get("composing_s"),
                "candidate_composing_s": c_st.get("composing_s"),
            }

            s_m, c_m = s.get("metric"), c.get("metric")
            if s_m is None or c_m is None:
                failures += 1
                err = c.get("error") or s.get("error")
                if first_error is None and err:
                    first_error = f"[{s['task']}] {err}"
                comparisons[name] = {
                    "task": s["task"],
                    "metric_name": s["metric_name"],
                    "higher_is_better": s["higher_is_better"],
                    "stock_metric": s_m,
                    "candidate_metric": c_m,
                    "relative_gain_pct": None,
                    "verdict": "fail",
                    "stock_wall_s": s["wall_seconds"],
                    "candidate_wall_s": c["wall_seconds"],
                    "was_optimised": c.get("was_optimised"),
                    "pipeline": c.get("pipeline"),
                    "error": err,
                    **telemetry_fields,
                }
                continue

            gain = relative_gain_pct(s_m, c_m, s["higher_is_better"])
            gains.append(gain)
            if s_evo_ok and c_evo_ok:
                evolved_gains.append(gain)
            gains_by_type.setdefault(s["task"], []).append(gain)
            ratio = c["wall_seconds"] / max(s["wall_seconds"], 0.1)
            runtime_ratios.append(ratio)

            if gain > 0.25:
                verdict = "win"
                wins += 1
            elif gain < -0.25:
                verdict = "loss"
                losses += 1
            else:
                verdict = "tie"
                ties += 1

            comparisons[name] = {
                "task": s["task"],
                "metric_name": s["metric_name"],
                "higher_is_better": s["higher_is_better"],
                "stock_metric": round(s_m, 6),
                "candidate_metric": round(c_m, 6),
                "relative_gain_pct": round(gain, 4),
                "verdict": verdict,
                "stock_wall_s": s["wall_seconds"],
                "candidate_wall_s": c["wall_seconds"],
                "runtime_ratio": round(ratio, 3),
                "stock_pipeline": s.get("pipeline"),
                "candidate_pipeline": c.get("pipeline"),
                **telemetry_fields,
            }

        all_valid = failures == 0 and len(gains) == len(names)
        robust = compute_robust_stats(gains)
        mean_gain = robust["mean_relative_gain_pct"]
        median_gain = robust["median_relative_gain_pct"]
        mean_evolved_gain = (
            round(sum(evolved_gains) / len(evolved_gains), 4) if evolved_gains else None
        )
        min_gain = round(min(gains), 4) if gains else None
        mean_rt = round(sum(runtime_ratios) / len(runtime_ratios), 3) if runtime_ratios else None
        by_type = {
            t: round(sum(vals) / len(vals), 4) for t, vals in sorted(gains_by_type.items())
        }

        self._eval_counter += 1
        report = {
            "eval_id": f"eval-{self._eval_counter:04d}",
            "kind": kind,
            "is_quality_metric": True,
            "suite": suite_name,
            "mode": mode,
            "cpus": self.cpus,
            "seed": cand.get("seed", self.seed),
            "time_limit": cand["time_limit"],
            "all_valid": all_valid,
            "mean_relative_gain_pct": mean_gain,
            "median_relative_gain_pct": median_gain,
            "iqm_relative_gain_pct": robust["iqm_relative_gain_pct"],
            "q10_task_gain_pct": robust["q10_task_gain_pct"],
            "l1o_min_mean_gain_pct": robust["l1o_min_mean_gain_pct"],
            "l1o_all_positive": robust["l1o_all_positive"],
            "mean_gain_on_evolved_tasks_pct": mean_evolved_gain,
            "min_task_gain_pct": min_gain,
            "by_task_type": by_type,
            "mean_runtime_ratio": mean_rt,
            "wins": wins,
            "ties": ties,
            "losses": losses,
            "failures": failures,
            "stock_evolution_ran_count": stock_evo_ran,
            "candidate_evolution_ran_count": cand_evo_ran,
            "stock_hpo_ran_count": stock_hpo_ran,
            "candidate_hpo_ran_count": cand_hpo_ran,
            "stock_hpo_valid_evals": stock_hpo_valid_total,
            "stock_hpo_total_evals": stock_hpo_valid_total + stock_hpo_invalid_total,
            "candidate_hpo_valid_evals": cand_hpo_valid_total,
            "candidate_hpo_total_evals": cand_hpo_valid_total + cand_hpo_invalid_total,
            "search_skipped_tasks": search_skipped_tasks,
            "first_error": first_error,
            "tasks": comparisons,
        }
        if save_eval_file:
            _atomic_write_json(self.evals_dir / f"{report['eval_id']}.json", report)
        return report

    def run_aa_noise_check(
        self,
        *,
        seeds: tuple[int, int] = (42, 43),
        mode: str = "full",
    ) -> dict[str, Any]:
        """Measure paired stock(seed_a) vs stock(seed_b) noise floor on DEV."""
        seed_a, seed_b = int(seeds[0]), int(seeds[1])
        names = list_tasks(mode, suite=self.suite, dataset_dir=self.dataset_dir)
        if seed_a == self.seed:
            run_a = self.get_or_run_stock_baseline(mode)
        else:
            run_a = self._run_suite(self.stock_root, mode, seed_override=seed_a)
        run_b = self._run_suite(self.stock_root, mode, seed_override=seed_b)
        comparison = self._compare_suite_results(
            run_a,
            run_b,
            names,
            suite_name=self.suite,
            mode=mode,
            kind="aa_noise_check",
            save_eval_file=False,
        )
        abs_mean = abs(comparison["mean_relative_gain_pct"] or 0.0)
        abs_median = abs(comparison["median_relative_gain_pct"] or 0.0)
        noise_floor = round(max(abs_mean, abs_median), 4)
        payload = {
            "kind": "aa_noise_check",
            "suite": self.suite,
            "mode": mode,
            "cpus": self.cpus,
            "time_limit": run_a["time_limit"],
            "max_rows_override": self.max_rows_override,
            "seed_a": seed_a,
            "seed_b": seed_b,
            "noise_floor_pct": noise_floor,
            "recommended_min_margin_pct": round(max(0.5, 2.0 * noise_floor), 2),
            "comparison": comparison,
        }
        _atomic_write_json(self.run_dir / "aa_noise_check.json", payload)
        return payload

    def evaluate_candidate_multiseed(
        self,
        candidate_fedot_source: Path,
        *,
        seeds: list[int],
        mode: str = "full",
        time_limit_override: int | None = None,
        max_rows_override: int | None = None,
    ) -> dict[str, Any]:
        """Paired stock vs candidate confirmation across multiple seeds (post-freeze audit)."""
        names = list_tasks(mode, suite=self.suite, dataset_dir=self.dataset_dir)
        per_seed: list[dict[str, Any]] = []
        means: list[float] = []
        medians: list[float] = []
        for s in seeds:
            stock = self._run_suite(
                self.stock_root,
                mode,
                time_limit_override=time_limit_override,
                max_rows_override=max_rows_override,
                seed_override=int(s),
            )
            cand = self._run_suite(
                candidate_fedot_source,
                mode,
                time_limit_override=time_limit_override,
                max_rows_override=max_rows_override,
                seed_override=int(s),
            )
            rep = self._compare_suite_results(
                stock,
                cand,
                names,
                suite_name=self.suite,
                mode=mode,
                kind="multiseed_confirmation",
                save_eval_file=False,
            )
            per_seed.append(rep)
            if rep["mean_relative_gain_pct"] is not None:
                means.append(rep["mean_relative_gain_pct"])
            if rep["median_relative_gain_pct"] is not None:
                medians.append(rep["median_relative_gain_pct"])
        out = {
            "kind": "multiseed_confirmation",
            "suite": self.suite,
            "mode": mode,
            "seeds": [int(s) for s in seeds],
            "time_limit": time_limit_override or (self.fast_seconds if mode == "fast" else self.full_seconds),
            "max_rows_override": max_rows_override,
            "mean_of_means_pct": round(sum(means) / len(means), 4) if means else None,
            "mean_of_medians_pct": round(sum(medians) / len(medians), 4) if medians else None,
            "all_seeds_positive_mean": bool(means) and all(m > 0.0 for m in means),
            "all_seeds_positive_median": bool(medians) and all(m > 0.0 for m in medians),
            "per_seed": per_seed,
        }
        _atomic_write_json(self.run_dir / "multiseed_dev_confirm.json", out)
        return out

    def _resolve_scope_task_names(
        self,
        mode: str,
        scope_info: dict[str, Any] | None,
    ) -> list[str]:
        names = list_tasks(mode, suite=self.suite, dataset_dir=self.dataset_dir)
        if not scope_info or scope_info.get("scope") in ("core_shared", "tabular_only"):
            return names
        all_specs = {**OPENML_SPECS, **OPENML_V2_SPECS}
        ordered_specs: dict[str, dict[str, Any]] = {}
        for n in names:
            if n in all_specs:
                ordered_specs[n] = all_specs[n]
            elif n.startswith("binary"):
                ordered_specs[n] = {"task": "binary"}
            elif n.startswith("multiclass"):
                ordered_specs[n] = {"task": "multiclass"}
            elif n.startswith("regression"):
                ordered_specs[n] = {"task": "regression"}
            else:
                return names
        return select_tasks_for_scope(ordered_specs, scope_info)

    def evaluate_candidate(
        self,
        candidate_fedot_source: Path,
        *,
        mode: str = "fast",
        task_names: list[str] | None = None,
    ) -> dict[str, Any]:
        stock = self.get_or_run_stock_baseline(mode)
        names = (
            list(task_names)
            if task_names is not None
            else list_tasks(mode, suite=self.suite, dataset_dir=self.dataset_dir)
        )
        cand = self._run_suite(candidate_fedot_source, mode, task_names=names)
        return self._compare_suite_results(
            stock, cand, names, suite_name=self.suite, mode=mode, kind="quality"
        )

    def evaluate_holdout(
        self,
        candidate_fedot_source: Path,
        *,
        holdout_suite: str = "auto",
        time_limit: int | None = None,
        task_names: list[str] | None = None,
        force_refresh_stock: bool = False,
    ) -> dict[str, Any]:
        """Independent paired check on strictly held-out tasks (never exposed to the agent)."""
        resolved = resolve_holdout_suite(holdout_suite)
        names = list(task_names) if task_names is not None else list_holdout_tasks(resolved)
        t_lim = int(time_limit if time_limit is not None else self.full_seconds)
        suite_fp = dev_suite_fingerprint(
            resolved, "holdout", max_rows_override=self.max_rows_override
        )
        cache_path = (
            self.run_dir
            / f"stock_holdout_v{CACHE_SCHEMA_VERSION}_{resolved}_cpu{self.cpus}_{t_lim}s_{suite_fp[:8]}.json"
        )
        stock = None
        if self.use_cache and not force_refresh_stock and task_names is None and cache_path.is_file():
            try:
                cached = json.loads(cache_path.read_text(encoding="utf-8"))
                if is_valid_baseline_cache(
                    cached,
                    expected_suite=resolved,
                    expected_mode="holdout",
                    expected_cpus=self.cpus,
                    expected_time_limit=t_lim,
                    expected_seed=self.seed,
                    expected_stock_fp=self.stock_fingerprint,
                    expected_suite_fp=suite_fp,
                    expected_tasks=names,
                ):
                    stock = cached
            except Exception:
                stock = None
        if stock is None:
            stock = self._run_suite(
                self.stock_root,
                "holdout",
                suite_override=resolved,
                task_names=names,
                time_limit_override=t_lim,
            )
            if task_names is None:
                _atomic_write_json(cache_path, stock)

        cand = self._run_suite(
            candidate_fedot_source,
            "holdout",
            suite_override=resolved,
            task_names=names,
            time_limit_override=t_lim,
        )
        report = self._compare_suite_results(
            stock,
            cand,
            names,
            suite_name=resolved,
            mode="holdout",
            kind="independent_holdout",
        )
        report["unverified"] = [
            "TabArena-Lite 51-task 3600s benchmark (not run locally)",
            "TabArena-Full multi-fold benchmark",
            "Multi-seed variance beyond single seed=" + str(self.seed),
        ]
        _atomic_write_json(self.run_dir / "holdout_eval.json", report)
        return report

    def calibrate_dev(
        self,
        *,
        task_names: list[str] | None = None,
        time_limits: list[int] | None = None,
        max_rows_options: list[int | None] | None = None,
    ) -> dict[str, Any]:
        """Sequential empirical calibration of stock FEDOT (untouched defaults) to verify real evolution."""
        tasks = list(task_names) if task_names is not None else list_tasks("fast", suite=self.suite, dataset_dir=self.dataset_dir)
        budgets = [int(t) for t in (time_limits or [self.full_seconds])]
        row_caps = list(max_rows_options) if max_rows_options is not None else [self.max_rows_override]

        measurements: list[dict[str, Any]] = []
        for cap in row_caps:
            for t_lim in budgets:
                for name in tasks:
                    task_data = generate_task(
                        name, dataset_dir=self.dataset_dir, max_rows_override=cap
                    )
                    row = self._eval_single_task(task_data, self.stock_root, t_lim)
                    evo = row.get("evolution") or {}
                    hpo = row.get("hpo") or {}
                    st = row.get("stage_times") or {}
                    measurements.append(
                        {
                            "task": name,
                            "problem_type": row["task"],
                            "max_rows": cap,
                            "n_train": row.get("n_train"),
                            "n_test": row.get("n_test"),
                            "n_features": row.get("n_features"),
                            "time_limit": t_lim,
                            "wall_seconds": row["wall_seconds"],
                            "initial_assumption_s": st.get("initial_assumption_s"),
                            "composing_s": st.get("composing_s"),
                            "tuning_s": hpo.get("tuning_s"),
                            "selected_preset": evo.get("selected_preset"),
                            "was_optimised": row.get("was_optimised"),
                            "generations_total": evo.get("generations_total", 0),
                            "generations_after_initial": evo.get("generations_after_initial", 0),
                            "initial_population_size": evo.get("initial_population_size", 0),
                            "valid_offspring_count": evo.get("valid_offspring_count", 0),
                            "novel_valid_offspring_count": evo.get("novel_valid_offspring_count", 0),
                            "offspring_by_operator": evo.get("offspring_by_operator") or {},
                            "evolution_actually_ran": bool(evo.get("evolution_actually_ran", False)),
                            "hpo_ran": bool(hpo.get("hpo_ran", False)),
                            "hpo_evals": hpo.get("hpo_evals", 0),
                            "metric": round(row["metric"], 6) if row["metric"] is not None else None,
                            "pipeline": row.get("pipeline"),
                            "error": row.get("error"),
                        }
                    )

        # Group summary by (max_rows, time_limit)
        grid_summary: list[dict[str, Any]] = []
        for cap in row_caps:
            for t_lim in budgets:
                subset = [m for m in measurements if m["max_rows"] == cap and m["time_limit"] == t_lim]
                evolved = sum(1 for m in subset if m["evolution_actually_ran"])
                hpo_ok = sum(1 for m in subset if m["hpo_ran"])
                bq = sum(1 for m in subset if m["selected_preset"] == "best_quality")
                grid_summary.append(
                    {
                        "max_rows": cap,
                        "time_limit": t_lim,
                        "tasks_measured": len(subset),
                        "evolution_actually_ran_count": evolved,
                        "best_quality_count": bq,
                        "hpo_ran_count": hpo_ok,
                        "all_evolved": len(subset) > 0 and evolved == len(subset),
                    }
                )

        payload = {
            "cache_schema_version": CACHE_SCHEMA_VERSION,
            "stock_fingerprint": self.stock_fingerprint,
            "suite": self.suite,
            "cpus": self.cpus,
            "seed": self.seed,
            "grid_summary": grid_summary,
            "measurements": measurements,
        }
        _atomic_write_json(self.run_dir / "dev_calibration.json", payload)
        return payload

    def evaluate_cascade(
        self,
        candidate_fedot_source: Path,
        *,
        fast_prune_threshold: float = -10.0,
        stage0_override: dict[str, Any] | None = None,
        skip_full: bool = False,
        changed_paths: list[str] | None = None,
        scope_targeted: bool = True,
    ) -> dict[str, Any]:
        """3-stage Cascade Sanity Gate: Stage 0 -> Fast DEV -> Full DEV (scope-aware)."""
        stage0 = (
            stage0_override
            if stage0_override is not None
            else self.run_contract_smoke(candidate_fedot_source, changed_paths=changed_paths)
        )
        patch_scope = stage0.get("patch_scope") or (
            classify_patch_scope(changed_paths, fedot_root=candidate_fedot_source)
            if changed_paths is not None
            else None
        )
        if not stage0["passed"]:
            return {
                "stage_reached": "stage0_failed",
                "patch_scope": patch_scope,
                "stage0": stage0,
                "fast_eval": None,
                "full_eval": None,
                "traceback": stage0.get("error"),
            }

        if scope_targeted and patch_scope and not patch_scope.get("run_tabular_eval", True):
            return {
                "stage_reached": "ts_only_smoke_passed",
                "patch_scope": patch_scope,
                "stage0": stage0,
                "fast_eval": None,
                "full_eval": None,
                "traceback": None,
            }

        fast_tasks = (
            self._resolve_scope_task_names("fast", patch_scope)
            if (scope_targeted and patch_scope)
            else None
        )
        fast_eval = self.evaluate_candidate(
            candidate_fedot_source, mode="fast", task_names=fast_tasks
        )
        if not fast_eval["all_valid"]:
            return {
                "stage_reached": "fast_failed",
                "patch_scope": patch_scope,
                "stage0": stage0,
                "fast_eval": fast_eval,
                "full_eval": None,
                "traceback": fast_eval.get("first_error"),
            }
        fast_gain = fast_eval.get("mean_relative_gain_pct")
        if fast_gain is not None and fast_gain < fast_prune_threshold:
            return {
                "stage_reached": "fast_pruned",
                "patch_scope": patch_scope,
                "stage0": stage0,
                "fast_eval": fast_eval,
                "full_eval": None,
                "traceback": None,
            }
        if skip_full:
            return {
                "stage_reached": "fast_evaluated",
                "patch_scope": patch_scope,
                "stage0": stage0,
                "fast_eval": fast_eval,
                "full_eval": None,
                "traceback": None,
            }

        full_tasks = (
            self._resolve_scope_task_names("full", patch_scope)
            if (scope_targeted and patch_scope)
            else None
        )
        full_eval = self.evaluate_candidate(
            candidate_fedot_source, mode="full", task_names=full_tasks
        )
        stage = "full_evaluated" if full_eval["all_valid"] else "full_failed"
        return {
            "stage_reached": stage,
            "patch_scope": patch_scope,
            "stage0": stage0,
            "fast_eval": fast_eval,
            "full_eval": full_eval,
            "traceback": full_eval.get("first_error") if not full_eval["all_valid"] else None,
        }
