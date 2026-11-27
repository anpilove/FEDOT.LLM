from __future__ import annotations

import json
import sys
import uuid
from pathlib import Path
from tempfile import TemporaryDirectory

from fedotllm.agents.evolve.execution.checkout import (
    create_experiment_checkout,
    discard_experiment_checkout,
    source_fingerprint,
)
from fedotllm.agents.evolve.evaluation.eval import run_stock
from fedotllm.agents.evolve.evaluation.fedot_quality import WORKER_MODULE
from fedotllm.agents.evolve.protocol import verify_manifest
from fedotllm.agents.evolve.evaluation.quality_registry import (
    job_spec,
    load_quality_registry,
)
from fedotllm.agents.evolve.execution.guard import repo_root
from fedotllm.agents.evolve.execution.process import (
    clean_subprocess_env,
    fedot_python,
    run_worker,
)
from fedotllm.agents.evolve.execution.run_code import run_fedot_snippet


def _quality_preflight(source: Path, workspace: Path) -> dict:
    registry = load_quality_registry()
    python = fedot_python(source)
    root = repo_root()
    env = clean_subprocess_env(source, repo_root=root)
    representatives = {}
    for dataset in registry.datasets:
        representatives.setdefault(dataset.problem, dataset)

    checks: dict[str, dict] = {}
    with TemporaryDirectory(prefix="quality-doctor-", dir=workspace) as directory:
        for problem, dataset in representatives.items():
            spec_path = Path(directory) / f"{problem}-spec.json"
            out_path = Path(directory) / f"{problem}-result.json"
            spec_path.write_text(
                json.dumps(job_spec(dataset, registry=registry)), encoding="utf-8"
            )
            outcome = run_worker(
                [
                    python,
                    "-m",
                    WORKER_MODULE,
                    "--preflight",
                    "--spec-json",
                    str(spec_path),
                    "--out",
                    str(out_path),
                ],
                cwd=root,
                env=env,
                timeout=30,
                watchdog_timeout=45,
            )
            try:
                payload = json.loads(out_path.read_text(encoding="utf-8"))
                if (
                    not isinstance(payload, dict)
                    or payload.get("task_id") != dataset.task_id
                ):
                    raise ValueError(
                        "preflight result does not match the requested task"
                    )
                if payload.get("ok") is True:
                    raw_path = payload.get("fedot_api_path")
                    api_path = Path(raw_path) if isinstance(raw_path, str) else None
                    if (
                        api_path is None
                        or not api_path.is_absolute()
                        or not api_path.resolve().is_relative_to(source)
                    ):
                        payload.update(ok=False, failure_kind="fedot_import_mismatch")
                if outcome.timed_out:
                    payload.update(ok=False, failure_kind="preflight_timeout")
                elif outcome.returncode != 0:
                    payload["ok"] = False
                    payload.setdefault("failure_kind", "preflight_worker_error")
                checks[problem] = payload
            except (OSError, RuntimeError, TypeError, ValueError) as exc:
                checks[problem] = {
                    "ok": False,
                    "failure_kind": "preflight_timeout"
                    if outcome.timed_out
                    else "preflight_worker_error",
                    "detail": f"{type(exc).__name__}: {exc}",
                    "output": (outcome.stdout + outcome.stderr)[-1500:],
                }
    return {
        "ok": bool(checks)
        and all(check.get("ok") is True for check in checks.values()),
        "source": str(source),
        "interpreter": python,
        "registry_identity": registry.identity,
        "problems": checks,
    }


def _doctor_result(source: Path, before: str, checks: dict[str, dict]) -> dict:
    after = source_fingerprint(source)
    checks["immutable_source"] = {
        "ok": before == after,
        "before": before,
        "after": after,
    }
    return {
        "ok": all(bool(item.get("ok")) for item in checks.values()),
        "checks": checks,
    }


def run_doctor(
    source: Path,
    workspace: Path,
    *,
    evaluator_task: str = "catboost",
    evaluator: bool = True,
    quality: bool = False,
) -> dict:
    source = source.resolve()
    workspace = workspace.resolve()
    before = source_fingerprint(source)
    checks: dict[str, dict] = {}
    if quality:
        try:
            workspace.mkdir(parents=True, exist_ok=True)
            checks["quality_profile"] = _quality_preflight(source, workspace)
        except (OSError, ValueError) as exc:
            checks["quality_profile"] = {
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
            }
        return _doctor_result(source, before, checks)

    try:
        manifest_errors = verify_manifest(source)
    except (OSError, ValueError) as exc:
        manifest_errors = [f"{type(exc).__name__}: {exc}"]
    checks["manifest"] = {"ok": not manifest_errors, "errors": manifest_errors}

    experiment = None
    try:
        experiment = create_experiment_checkout(
            source,
            workspace,
            run_id=f"doctor-{uuid.uuid4().hex[:8]}",
            candidate_id="smoke",
        )
        disjoint = (
            experiment != source
            and source not in experiment.parents
            and experiment not in source.parents
        )
        checks["checkout"] = {
            "ok": disjoint,
            "source": str(source),
            "experiment": str(experiment),
        }
        try:
            interpreter = fedot_python(experiment)
            checks["interpreter"] = {
                "ok": True,
                "path": interpreter,
                "controller_python": sys.executable,
            }
        except OSError as exc:
            checks["interpreter"] = {
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
            }

        snippet = run_fedot_snippet(
            experiment,
            "import fedot\nprint(fedot.__file__)",
            trace_path=workspace / "trace.jsonl",
            timeout_s=30,
        )
        checks["fedot_import"] = {
            "ok": snippet.status == "ok" and str(experiment) in snippet.stdout,
            "status": snippet.status,
            "output": snippet.output[-1000:],
        }
        if evaluator:
            score = run_stock(
                evaluator_task,
                checkout=experiment,
                split="dev",
                seed=42,
            )
            checks["evaluator"] = {
                "ok": score.status == "ok",
                "task": evaluator_task,
                "status": score.status,
                "score": score.score,
                "detail": score.detail,
                "env_hash": score.env_hash,
            }
        else:
            checks["evaluator"] = {"ok": True, "skipped": True}
    except Exception as exc:
        # Attribute the failure to the first check that has not reported yet
        # instead of overwriting an already successful checkout check.
        failed = next(
            (
                name
                for name in ("checkout", "interpreter", "fedot_import", "evaluator")
                if name not in checks
            ),
            "doctor",
        )
        checks[failed] = {
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
        }
    finally:
        if experiment is not None and experiment.exists():
            try:
                discard_experiment_checkout(
                    experiment, workspace=workspace, source=source
                )
            except Exception as exc:
                checks["cleanup"] = {
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                }

    return _doctor_result(source, before, checks)
