#!/usr/bin/env python3
"""10-hour 32-CPU (4 x 8-CPU pinned slots) scientific runner for research-cluster.

Strictly non-destructive:
- Never modifies stock FEDOT (~/evolvebench/native-cpu4-20261217/FEDOT).
- Never modifies official 47/51 baseline (~/evolvebench/runs/20261217-tabarena-lite-stock-cpu8).
- Writes all new outputs under --run-root (default ~/evolvebench/runs/20261221-cluster-night).
- Respects STOP file (<run-root>/STOP) and --max-hours hard deadline.
- Keeps 4 pinned 8-CPU slots busy across prioritized waves + preemptive candidate_queue/.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import queue
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any


BASELINE_ROOT_DEFAULT = Path("/home/anpilov.kirill2/evolvebench/runs/20261217-tabarena-lite-stock-cpu8")
FEDOT_CLEAN_DEFAULT = Path("/home/anpilov.kirill2/evolvebench/candidates/FEDOT_stock_v1_clean")
RUN_ROOT_DEFAULT = Path("/home/anpilov.kirill2/evolvebench/runs/20261221-cluster-night")

MISSING4_DATASETS = [
    "HR_Analytics_Job_Change_of_Data_Scientists",
    "anneal",
    "hiva_agnostic",
    "QSAR-TID-11",
]

# 8 diverse already-passing TabArena-Lite tasks for Track R zero-regression parity check
# (3 binary, 2 multiclass, 3 regression) — strictly read-only comparison against stock8990.
PARITY_CHUNKS = [
    [
        "blood-transfusion-service-center",
        "credit-g",
        "maternal_health_risk",
        "airfoil_self_noise",
    ],
    [
        "diabetes",
        "splice",
        "concrete_compressive_strength",
        "wine_quality",
    ],
    [
        "qsar-biodeg",
        "seismic-bumps",
        "website_phishing",
        "QSAR_fish_toxicity",
    ],
]

DEV_TASKS = ("spambase", "kr-vs-kp", "pendigits", "cmc", "abalone", "Moneyball")
DEV_V2_TASKS = (
    "adult",
    "jasmine",
    "MagicTelescope",
    "steel-plates-fault",
    "fabert",
    "volkert",
    "socmob",
    "Ailerons",
)
HPO_AUDIT_TASKS = ("spambase", "cmc", "abalone")
HPO_AUDIT_MODELS = ("catboost", "lgbm", "xgboost", "rf")

_PRINT_LOCK = threading.Lock()
_STATUS_LOCK = threading.Lock()
_ACTIVE_PIDS: set[int] = set()
_ACTIVE_LOCK = threading.Lock()


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(msg: str) -> None:
    with _PRINT_LOCK:
        print(f"[{utc_now()}] {msg}", flush=True)


def atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=False)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def ensure_slot_exec(run_root: Path) -> Path:
    """Create tiny async-signal-safe affinity wrapper that execs target command on pinned CPUs."""
    script = run_root / "_bin" / "slot_exec.py"
    script.parent.mkdir(parents=True, exist_ok=True)
    code = (
        "import os, sys\n"
        "mask = {int(c) for c in sys.argv[1].split(',') if c}\n"
        "os.sched_setaffinity(0, mask)\n"
        "os.execv(sys.argv[2], sys.argv[2:])\n"
    )
    script.write_text(code, encoding="utf-8")
    return script


def kill_all_active() -> None:
    with _ACTIVE_LOCK:
        pids = list(_ACTIVE_PIDS)
    for pid in pids:
        try:
            os.killpg(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except Exception:
            pass


class ClusterRunner:
    def __init__(
        self,
        *,
        baseline_root: Path,
        fedot_clean: Path,
        run_root: Path,
        slots: int,
        cpus_per_slot: int,
        max_hours: float,
    ) -> None:
        self.baseline_root = baseline_root.resolve()
        self.fedot_clean = fedot_clean.resolve()
        self.run_root = run_root.resolve()
        self.code_root = self.run_root / "code"
        self.sklearn_cache = self.run_root / "sklearn_cache"
        self.reports_dir = self.run_root / "reports"
        self.queue_dir = self.run_root / "candidate_queue"
        self.queue_running = self.queue_dir / "running"
        self.queue_done = self.queue_dir / "done"
        self.queue_failed = self.queue_dir / "failed"
        self.queue_skipped = self.queue_dir / "skipped"
        self.candidate_results = self.run_root / "candidate_results"
        for d in (
            self.run_root,
            self.sklearn_cache,
            self.reports_dir,
            self.queue_dir,
            self.queue_running,
            self.queue_done,
            self.queue_failed,
            self.queue_skipped,
            self.candidate_results,
        ):
            d.mkdir(parents=True, exist_ok=True)

        self.slots = slots
        self.cpus_per_slot = cpus_per_slot
        self.started_mono = time.monotonic()
        self.deadline_mono = self.started_mono + max_hours * 3600.0
        self.max_hours = max_hours
        self.slot_exec = ensure_slot_exec(self.run_root)
        self.slot_pool: queue.Queue[int] = queue.Queue()
        for s in range(slots):
            self.slot_pool.put(s)

        self.status: dict[str, Any] = {
            "started_utc": utc_now(),
            "pid": os.getpid(),
            "max_hours": max_hours,
            "slots": slots,
            "cpus_per_slot": cpus_per_slot,
            "fedot_clean": str(self.fedot_clean),
            "current_phase": "init",
            "active_slots": {},
            "completed_waves": [],
            "events": [],
        }
        self._flush_status()

        # Make local synced evolve_agent / evolve_bench importable inside orchestrator
        if str(self.code_root) not in sys.path:
            sys.path.insert(0, str(self.code_root))
        os.environ["SCIKIT_LEARN_DATA"] = str(self.sklearn_cache)

    def remaining_seconds(self) -> float:
        return self.deadline_mono - time.monotonic()

    def should_stop(self) -> bool:
        if (self.run_root / "STOP").exists():
            return True
        return self.remaining_seconds() <= 120.0

    def _flush_status(self) -> None:
        with _STATUS_LOCK:
            self.status["updated_utc"] = utc_now()
            self.status["elapsed_hours"] = round((time.monotonic() - self.started_mono) / 3600.0, 3)
            self.status["remaining_hours"] = round(max(0.0, self.remaining_seconds()) / 3600.0, 3)
            atomic_write_json(self.run_root / "status.json", self.status)

    def set_phase(self, phase: str) -> None:
        with _STATUS_LOCK:
            self.status["current_phase"] = phase
            self.status["events"].append({"utc": utc_now(), "event": f"phase:{phase}"})
            self.status["events"] = self.status["events"][-80:]
        self._flush_status()
        log(f"=== PHASE: {phase} (remaining {self.remaining_seconds()/3600.0:.2f}h) ===")

    def mark_wave_done(self, wave: str) -> None:
        with _STATUS_LOCK:
            if wave not in self.status["completed_waves"]:
                self.status["completed_waves"].append(wave)
            self.status["events"].append({"utc": utc_now(), "event": f"done:{wave}"})
        self._flush_status()

    def _slot_mask(self, slot: int, cpus: int | None = None) -> list[int]:
        use_cpus = min(self.cpus_per_slot, int(cpus or self.cpus_per_slot))
        start = slot * self.cpus_per_slot
        return list(range(start, start + use_cpus))

    def _run_guarded_cmd(
        self,
        *,
        slot: int,
        label: str,
        cmd: list[str],
        cwd: Path,
        env: dict[str, str],
        log_path: Path,
        wall_seconds: float,
        cpus: int | None = None,
    ) -> dict[str, Any]:
        mask = self._slot_mask(slot, cpus=cpus)
        mask_str = ",".join(str(c) for c in mask)
        wrapped = [sys.executable, str(self.slot_exec), mask_str, *cmd]
        watchdog_py = self.code_root / "fedotllm/evolve_bench/watchdog.py"
        if not watchdog_py.is_file():
            watchdog_py = self.baseline_root / "work/code/fedotllm/evolve_bench/watchdog.py"

        with _STATUS_LOCK:
            self.status["active_slots"][str(slot)] = {
                "label": label,
                "cpus": mask,
                "started_utc": utc_now(),
                "wall_seconds": wall_seconds,
            }
        self._flush_status()

        log_path.parent.mkdir(parents=True, exist_ok=True)
        read_fd, write_fd = os.pipe()
        worker: subprocess.Popen | None = None
        started = time.monotonic()
        returncode: int | None = None
        timed_out = False
        try:
            with log_path.open("w", encoding="utf-8") as log_fh:
                worker = subprocess.Popen(
                    [
                        sys.executable,
                        str(watchdog_py),
                        str(read_fd),
                        str(time.monotonic() + wall_seconds),
                        *wrapped,
                    ],
                    pass_fds=(read_fd,),
                    start_new_session=True,
                    cwd=str(cwd),
                    env=env,
                    stdout=log_fh,
                    stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL,
                )
                with _ACTIVE_LOCK:
                    _ACTIVE_PIDS.add(worker.pid)
                os.close(read_fd)
                read_fd = None
                try:
                    returncode = worker.wait(timeout=wall_seconds + 15)
                except subprocess.TimeoutExpired:
                    timed_out = True
                    try:
                        os.killpg(worker.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    returncode = worker.wait()
        finally:
            if worker is not None:
                with _ACTIVE_LOCK:
                    _ACTIVE_PIDS.discard(worker.pid)
                try:
                    os.killpg(worker.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                try:
                    worker.wait(timeout=5)
                except Exception:
                    pass
            if read_fd is not None:
                os.close(read_fd)
            if write_fd is not None:
                try:
                    os.close(write_fd)
                except OSError:
                    pass
            with _STATUS_LOCK:
                self.status["active_slots"].pop(str(slot), None)
            self._flush_status()

        wall = round(time.monotonic() - started, 2)
        return {
            "label": label,
            "slot": slot,
            "cpus": mask,
            "returncode": returncode,
            "timed_out": timed_out,
            "wall_seconds": wall,
            "log_path": str(log_path),
        }

    # ------------------------------------------------------------------
    # TabArena-Lite Runner (identical native_entry.py protocol!)
    # ------------------------------------------------------------------
    def _run_tabarena_dataset(
        self,
        *,
        dataset: str,
        fedot_source: Path,
        version: str,
        profile: str,
        results_dir: Path,
        scratch_root: Path,
        logs_dir: Path,
        fit_seconds: int = 3600,
        wall_seconds: int = 5400,
    ) -> dict[str, Any]:
        # Skip if already completed in results_dir
        existing = list(results_dir.rglob("results.pkl"))
        # Check exact dataset marker file to support safe resume
        done_marker = scratch_root / f"{dataset}.done.json"
        if done_marker.is_file():
            prev = json.loads(done_marker.read_text(encoding="utf-8"))
            if prev.get("returncode") == 0:
                log(f"[SKIP] TabArena {version}/{dataset} already done (wall={prev.get('wall_seconds')}s)")
                return prev

        slot = self.slot_pool.get()
        scratch = scratch_root / f"{dataset}_slot{slot}"
        if scratch.exists():
            shutil.rmtree(scratch, ignore_errors=True)
        scratch.mkdir(parents=True, exist_ok=True)
        for sub in ("home", "tmp", "fedot_data", "golem_data", "joblib", "mpl"):
            (scratch / sub).mkdir(exist_ok=True)
        try:
            env = dict(
                os.environ,
                EVOLVE_BASELINE_ROOT=str(self.baseline_root),
                HOME=str(scratch / "home"),
                TMPDIR=str(scratch / "tmp"),
                FEDOT_DATA_DIR=str(scratch / "fedot_data"),
                GOLEM_DATA_DIR=str(scratch / "golem_data"),
                JOBLIB_TEMP_FOLDER=str(scratch / "joblib"),
                MPLCONFIGDIR=str(scratch / "mpl"),
                PYTHONPATH=str(self.baseline_root / "work/code"),
                CUDA_VISIBLE_DEVICES="",
                OPENBLAS_NUM_THREADS=str(self.cpus_per_slot),
                OMP_NUM_THREADS=str(self.cpus_per_slot),
                MKL_NUM_THREADS=str(self.cpus_per_slot),
                NUMEXPR_NUM_THREADS=str(self.cpus_per_slot),
                PYTHONHASHSEED="42",
            )
            env.pop("EVOLVE_BENCH_CPU", None)
            cmd = [
                sys.executable,
                str(self.baseline_root / "work/native_entry.py"),
                "--_inside",
                "--fedot-source",
                str(fedot_source),
                "--version",
                version,
                "--profile",
                profile,
                "--seconds",
                str(fit_seconds),
                "--cpus",
                str(self.cpus_per_slot),
                "--wall-seconds",
                str(wall_seconds),
                "--results",
                str(results_dir),
                "--dataset",
                dataset,
            ]
            log(f"[SLOT {slot} CPU {self._slot_mask(slot)}] START TabArena {version}/{dataset} ({fit_seconds}s)")
            outcome = self._run_guarded_cmd(
                slot=slot,
                label=f"tabarena:{version}:{dataset}",
                cmd=cmd,
                cwd=scratch,
                env=env,
                log_path=logs_dir / f"{dataset}.log",
                wall_seconds=wall_seconds,
            )
            outcome["dataset"] = dataset
            outcome["version"] = version
            outcome["profile"] = profile
            outcome["finished_utc"] = utc_now()
            atomic_write_json(done_marker, outcome)
            log(
                f"[SLOT {slot}] DONE TabArena {version}/{dataset} rc={outcome['returncode']} "
                f"wall={outcome['wall_seconds']}s"
            )
            return outcome
        finally:
            shutil.rmtree(scratch, ignore_errors=True)
            self.slot_pool.put(slot)

    def run_tabarena_batch(
        self,
        *,
        datasets: list[str],
        fedot_source: Path,
        version: str,
        profile: str,
        results_dir: Path,
        scratch_root: Path,
        logs_dir: Path,
        fit_seconds: int = 3600,
        wall_seconds: int = 5400,
    ) -> list[dict[str, Any]]:
        results_dir.mkdir(parents=True, exist_ok=True)
        scratch_root.mkdir(parents=True, exist_ok=True)
        logs_dir.mkdir(parents=True, exist_ok=True)
        out: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=self.slots) as ex:
            futs = [
                ex.submit(
                    self._run_tabarena_dataset,
                    dataset=ds,
                    fedot_source=fedot_source,
                    version=version,
                    profile=profile,
                    results_dir=results_dir,
                    scratch_root=scratch_root,
                    logs_dir=logs_dir,
                    fit_seconds=fit_seconds,
                    wall_seconds=wall_seconds,
                )
                for ds in datasets
            ]
            for fut in as_completed(futs):
                out.append(fut.result())
        return out

    def summarize_tabarena_results(
        self,
        *,
        results_dir: Path,
        report_json: Path,
        report_md: Path,
        title: str,
        compare_with_stock8990: bool = False,
    ) -> dict[str, Any]:
        import gzip
        import pickle

        stock_map: dict[str, dict[str, Any]] = {}
        per_task_csv = self.baseline_root / "baseline-merged/per_task.csv"
        if per_task_csv.is_file():
            with per_task_csv.open("r", encoding="utf-8") as fh:
                for row in csv.DictReader(fh):
                    stock_map[row["dataset"]] = row

        rows: list[dict[str, Any]] = []
        for pkl in sorted(results_dir.rglob("results.pkl")):
            try:
                raw = pkl.read_bytes()
                if raw[:2] == b"\x1f\x8b":
                    raw = gzip.decompress(raw)
                data = pickle.loads(raw)
                if isinstance(data, list):
                    items = data
                else:
                    items = [data]
                for item in items:
                    if not isinstance(item, dict):
                        continue
                    tm = item.get("task_metadata") or {}
                    ds = tm.get("name") or item.get("dataset") or pkl.parent.parent.name
                    metric_error = item.get("metric_error")
                    metric_name = item.get("metric")
                    problem_type = item.get("problem_type")
                    score_val = None
                    if metric_error is not None:
                        me = float(metric_error)
                        score_val = (1.0 - me) if metric_name == "roc_auc" else me
                    meta = item.get("method_metadata") or {}
                    rec: dict[str, Any] = {
                        "dataset": ds,
                        "framework": item.get("framework"),
                        "problem_type": problem_type,
                        "metric": metric_name,
                        "metric_error": float(metric_error) if metric_error is not None else None,
                        "score": score_val,
                        "time_train_s": item.get("time_train_s"),
                        "time_infer_s": item.get("time_infer_s"),
                        "search_completed": meta.get("search_completed"),
                        "pipeline": meta.get("pipeline"),
                        "metadata": bool(meta) or item.get("simulation_artifacts") is not None,
                        "pkl": str(pkl),
                    }
                    if compare_with_stock8990 and ds in stock_map and stock_map[ds].get("status") == "ok":
                        s_me = float(stock_map[ds]["metric_error"])
                        rec["stock8990_metric_error"] = s_me
                        if rec["metric_error"] is not None:
                            # Positive delta_pct means LOWER metric_error (BETTER)
                            denom = max(abs(s_me), 1e-12)
                            rec["rel_delta_vs_stock8990_pct"] = round(((s_me - rec["metric_error"]) / denom) * 100.0, 4)
                    rows.append(rec)
            except Exception as exc:
                rows.append({"pkl": str(pkl), "parse_error": str(exc)})

        payload = {
            "title": title,
            "generated_utc": utc_now(),
            "results_dir": str(results_dir),
            "completed_count": sum(1 for r in rows if r.get("metric_error") is not None),
            "rows": rows,
        }
        atomic_write_json(report_json, payload)

        lines = [f"# {title}", "", f"Generated: `{payload['generated_utc']}`", ""]
        if compare_with_stock8990:
            lines.append("| Dataset | Type | Metric | stockv1clean err | stock8990 err | Rel Δ (%) | Train (s) |")
            lines.append("|---|---|---|---:|---:|---:|---:|")
            for r in rows:
                if "parse_error" in r:
                    lines.append(f"| parse_error | - | - | - | - | - | {r['parse_error']} |")
                    continue
                lines.append(
                    f"| {r['dataset']} | {r.get('problem_type')} | {r.get('metric')} | "
                    f"{r.get('metric_error')} | {r.get('stock8990_metric_error')} | "
                    f"{r.get('rel_delta_vs_stock8990_pct')} | {round(float(r.get('time_train_s') or 0), 1)} |"
                )
        else:
            lines.append("| Dataset | Type | Metric | Metric Error | Score | Train (s) | Infer (s) |")
            lines.append("|---|---|---|---:|---:|---:|---:|")
            for r in rows:
                if "parse_error" in r:
                    lines.append(f"| parse_error | - | - | - | - | - | {r['parse_error']} |")
                    continue
                lines.append(
                    f"| {r['dataset']} | {r.get('problem_type')} | {r.get('metric')} | "
                    f"{r.get('metric_error')} | {r.get('score')} | "
                    f"{round(float(r.get('time_train_s') or 0), 1)} | {round(float(r.get('time_infer_s') or 0), 3)} |"
                )
        report_md.parent.mkdir(parents=True, exist_ok=True)
        report_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
        log(f"Wrote summary {report_json} ({payload['completed_count']} valid results)")
        return payload

    # ------------------------------------------------------------------
    # DEV OpenML Pre-warming & Parallel Calibration Runner
    # ------------------------------------------------------------------
    def prewarm_dev_openml(self, task_names: tuple[str, ...] | list[str] = DEV_TASKS) -> dict[str, dict[str, Any]]:
        from fedotllm.evolve_agent.dev_suite import OPENML_SPECS, OPENML_V2_SPECS, generate_task

        all_specs = {**OPENML_SPECS, **OPENML_V2_SPECS}
        log(f"Pre-warming {len(task_names)} clean OpenML DEV datasets into sklearn_cache...")
        tasks: dict[str, dict[str, Any]] = {}
        for name in task_names:
            spec = all_specs[name]
            t0 = time.monotonic()
            data = generate_task(name, data_home=self.sklearn_cache)
            tasks[name] = data
            log(
                f"  Cached DEV {name} (did={spec['data_id']}, task={data['task']}, "
                f"n_train={data['n_train']}, n_test={data['n_test']}, n_feat={data['n_features']}) "
                f"in {time.monotonic()-t0:.1f}s"
            )
        return tasks

    def _run_dev_job(
        self,
        *,
        task_data: dict[str, Any],
        fedot_source: Path,
        tag: str,
        budget_s: int,
        seed: int,
        cpus: int,
        out_file: Path,
        fedot_overrides: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        from fedotllm.evolve_bench.metrics import score as score_predictions

        if out_file.is_file():
            try:
                cached = json.loads(out_file.read_text(encoding="utf-8"))
                if cached.get("metric") is not None and cached.get("error") is None:
                    return cached
            except Exception:
                pass

        slot = self.slot_pool.get()
        scratch = self.run_root / "scratch_dev" / f"{tag}_{task_data['name']}_b{budget_s}_s{seed}_c{cpus}_slot{slot}"
        if scratch.exists():
            shutil.rmtree(scratch, ignore_errors=True)
        scratch.mkdir(parents=True, exist_ok=True)
        for sub in ("home", "tmp", "fedot_data", "golem_data", "joblib", "mpl"):
            (scratch / sub).mkdir(exist_ok=True)

        worker_py = self.code_root / "fedotllm/evolve_agent/dev_worker.py"
        req_file = scratch / "request.json"
        req_payload: dict[str, Any] = {
            "fedot_source": str(fedot_source),
            "task": task_data["task"],
            "input_format": task_data.get("input_format", "dataframe"),
            "train_x": task_data["train_x"],
            "train_y": task_data["train_y"],
            "test_x": task_data["test_x"],
            "row_ids": task_data["row_ids"],
            "classes": task_data["classes"],
            "time_limit": budget_s,
            "cpus": cpus,
            "seed": seed,
        }
        if fedot_overrides:
            req_payload["fedot_overrides"] = dict(fedot_overrides)
        req_file.write_text(json.dumps(req_payload), encoding="utf-8")

        wall_limit = max(budget_s + 240, int(budget_s * 1.65) + 120)
        if budget_s >= 3600:
            wall_limit = 5400

        env = dict(
            os.environ,
            HOME=str(scratch / "home"),
            TMPDIR=str(scratch / "tmp"),
            FEDOT_DATA_DIR=str(scratch / "fedot_data"),
            GOLEM_DATA_DIR=str(scratch / "golem_data"),
            JOBLIB_TEMP_FOLDER=str(scratch / "joblib"),
            MPLCONFIGDIR=str(scratch / "mpl"),
            PYTHONPATH=str(fedot_source),
            PYTHONNOUSERSITE="1",
            PYTHONDONTWRITEBYTECODE="1",
            CUDA_VISIBLE_DEVICES="",
            OPENBLAS_NUM_THREADS=str(cpus),
            OMP_NUM_THREADS=str(cpus),
            MKL_NUM_THREADS=str(cpus),
            NUMEXPR_NUM_THREADS=str(cpus),
            PYTHONHASHSEED=str(seed),
        )
        stdout_path = scratch / "stdout.json"
        stderr_path = scratch / "stderr.log"

        mask = self._slot_mask(slot, cpus=cpus)
        mask_str = ",".join(str(c) for c in mask)
        wrapped = [sys.executable, str(self.slot_exec), mask_str, sys.executable, str(worker_py), str(req_file)]
        watchdog_py = self.code_root / "fedotllm/evolve_bench/watchdog.py"
        if not watchdog_py.is_file():
            watchdog_py = self.baseline_root / "work/code/fedotllm/evolve_bench/watchdog.py"

        with _STATUS_LOCK:
            self.status["active_slots"][str(slot)] = {
                "label": f"dev:{tag}:{task_data['name']}:{budget_s}s:s{seed}:c{cpus}",
                "cpus": mask,
                "started_utc": utc_now(),
                "wall_seconds": wall_limit,
            }
        self._flush_status()

        read_fd: int | None = None
        write_fd: int | None = None
        worker: subprocess.Popen | None = None
        started = time.monotonic()
        returncode: int | None = None
        timed_out = False
        raw_out = ""
        raw_err = ""
        try:
            for attempt in (1, 2):
                if attempt == 2:
                    for sub in ("home", "tmp", "fedot_data", "golem_data", "joblib", "mpl"):
                        sub_dir = scratch / sub
                        if sub_dir.exists():
                            shutil.rmtree(sub_dir, ignore_errors=True)
                        sub_dir.mkdir(parents=True, exist_ok=True)
                    log(f"[SLOT {slot}] RETRY transient BrokenProcessPool for {tag}/{task_data['name']} b={budget_s}s s={seed}")

                read_fd, write_fd = os.pipe()
                worker = None
                started = time.monotonic()
                returncode = None
                timed_out = False
                with stdout_path.open("w", encoding="utf-8") as out_fh, stderr_path.open("w", encoding="utf-8") as err_fh:
                    worker = subprocess.Popen(
                        [
                            sys.executable,
                            str(watchdog_py),
                            str(read_fd),
                            str(time.monotonic() + wall_limit),
                            *wrapped,
                        ],
                        pass_fds=(read_fd,),
                        start_new_session=True,
                        cwd=str(scratch),
                        env=env,
                        stdout=out_fh,
                        stderr=err_fh,
                        stdin=subprocess.DEVNULL,
                    )
                    with _ACTIVE_LOCK:
                        _ACTIVE_PIDS.add(worker.pid)
                    os.close(read_fd)
                    read_fd = None
                    try:
                        returncode = worker.wait(timeout=wall_limit + 15)
                    except subprocess.TimeoutExpired:
                        timed_out = True
                        try:
                            os.killpg(worker.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        returncode = worker.wait()
                wall = round(time.monotonic() - started, 2)
                raw_out = stdout_path.read_text(encoding="utf-8", errors="replace") if stdout_path.exists() else ""
                raw_err = stderr_path.read_text(encoding="utf-8", errors="replace") if stderr_path.exists() else ""

                with _ACTIVE_LOCK:
                    _ACTIVE_PIDS.discard(worker.pid)
                try:
                    os.killpg(worker.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                try:
                    worker.wait(timeout=5)
                except Exception:
                    pass
                worker = None
                if write_fd is not None:
                    try:
                        os.close(write_fd)
                    except OSError:
                        pass
                    write_fd = None

                if attempt == 1 and returncode != 0 and not timed_out and "BrokenProcessPool" in raw_err:
                    continue
                break

            entry: dict[str, Any] = {
                "tag": tag,
                "dataset": task_data["name"],
                "task": task_data["task"],
                "metric_name": task_data["metric_name"],
                "higher_is_better": task_data["higher_is_better"],
                "budget_s": budget_s,
                "seed": seed,
                "cpus": cpus,
                "wall_seconds": wall,
                "returncode": returncode,
                "timed_out": timed_out,
                "metric": None,
                "fit_seconds": None,
                "predict_seconds": None,
                "was_optimised": None,
                "pipeline": None,
                "stage_times": {},
                "evolution": {},
                "hpo": {},
                "hook_telemetry": {},
                "error": None,
                "finished_utc": utc_now(),
            }
            if returncode != 0 or timed_out:
                err_tail = (raw_err or raw_out or f"rc={returncode}, timed_out={timed_out}")[-2500:]
                entry["error"] = err_tail
                if raw_err:
                    try:
                        out_file.parent.mkdir(parents=True, exist_ok=True)
                        out_file.with_suffix(".stderr.log").write_text(raw_err[-20000:], encoding="utf-8")
                    except Exception:
                        pass
            else:
                try:
                    payload = json.loads(raw_out)
                    if payload.get("row_ids") != task_data["row_ids"]:
                        raise ValueError("Mismatched row_ids")
                    metric_val = score_predictions(
                        task_data["task"],
                        task_data["test_y"],
                        payload["predictions"],
                        classes=task_data["classes"],
                        prediction_classes=payload.get("prediction_classes"),
                    )
                    if metric_val is None or not math.isfinite(metric_val):
                        raise ValueError("Non-finite metric")
                    entry["metric"] = float(metric_val)
                    entry["fit_seconds"] = round(float(payload.get("fit_seconds", 0.0)), 3)
                    entry["predict_seconds"] = round(float(payload.get("predict_seconds", 0.0)), 3)
                    entry["was_optimised"] = bool(payload.get("was_optimised", False))
                    entry["pipeline"] = str(payload.get("pipeline", ""))[:1200]
                    entry["stage_times"] = payload.get("stage_times") or {}
                    entry["evolution"] = payload.get("evolution") or {}
                    entry["hpo"] = payload.get("hpo") or {}
                    entry["hook_telemetry"] = payload.get("hook_telemetry") or {}
                except Exception as exc:
                    entry["error"] = f"{type(exc).__name__}: {exc}\n{raw_err[-2000:]}"
                    if raw_err:
                        try:
                            out_file.parent.mkdir(parents=True, exist_ok=True)
                            out_file.with_suffix(".stderr.log").write_text(raw_err[-20000:], encoding="utf-8")
                        except Exception:
                            pass

            atomic_write_json(out_file, entry)
            evo = entry.get("evolution") or {}
            hpo = entry.get("hpo") or {}
            ht = entry.get("hook_telemetry") or {}
            log(
                f"[SLOT {slot}] DEV {tag}/{task_data['name']} b={budget_s}s s={seed} c={cpus} -> "
                f"metric={entry['metric']} wall={wall}s evo={evo.get('evolution_actually_ran')} "
                f"gens={evo.get('generations_after_initial')} hpo={hpo.get('hpo_valid_evals')}/{hpo.get('hpo_evals')} "
                f"hook={ht if ht else '-'} err={'NONE' if not entry['error'] else 'ERR'}"
            )
            return entry
        finally:
            if worker is not None:
                with _ACTIVE_LOCK:
                    _ACTIVE_PIDS.discard(worker.pid)
                try:
                    os.killpg(worker.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                try:
                    worker.wait(timeout=5)
                except Exception:
                    pass
            if read_fd is not None:
                os.close(read_fd)
            if write_fd is not None:
                try:
                    os.close(write_fd)
                except OSError:
                    pass
            with _STATUS_LOCK:
                self.status["active_slots"].pop(str(slot), None)
            self._flush_status()
            shutil.rmtree(scratch, ignore_errors=True)
            self.slot_pool.put(slot)

    def run_dev_jobs(self, jobs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=self.slots) as ex:
            futs = [ex.submit(self._run_dev_job, **job) for job in jobs]
            for fut in as_completed(futs):
                results.append(fut.result())
        return results

    def summarize_dev_calibration(self, cal_dir: Path, report_json: Path, report_md: Path) -> dict[str, Any]:
        from fedotllm.evolve_agent.dev_suite import relative_gain_pct

        entries: list[dict[str, Any]] = []
        for fp in sorted(cal_dir.glob("*.json")):
            try:
                entries.append(json.loads(fp.read_text(encoding="utf-8")))
            except Exception:
                pass

        by_budget: dict[int, list[dict[str, Any]]] = {}
        for e in entries:
            if e.get("cpus") != 8:
                continue
            by_budget.setdefault(int(e["budget_s"]), []).append(e)

        summary_by_budget: dict[str, Any] = {}
        for b in sorted(by_budget):
            rows = by_budget[b]
            ok = [r for r in rows if r.get("metric") is not None and r.get("error") is None]
            evo_ran = [r for r in ok if (r.get("evolution") or {}).get("evolution_actually_ran")]
            hpo_total = sum(int((r.get("hpo") or {}).get("hpo_evals") or 0) for r in ok)
            hpo_valid = sum(int((r.get("hpo") or {}).get("hpo_valid_evals") or 0) for r in ok)
            hpo_invalid = sum(int((r.get("hpo") or {}).get("hpo_invalid_evals") or 0) for r in ok)

            # A/A noise floor between seed 42 and seed 43 (and 44 if present)
            by_ds: dict[str, dict[int, dict[str, Any]]] = {}
            for r in ok:
                by_ds.setdefault(r["dataset"], {})[int(r["seed"])] = r
            aa_abs_deltas: list[float] = []
            per_ds_aa: dict[str, Any] = {}
            for ds, smap in sorted(by_ds.items()):
                if 42 in smap and 43 in smap:
                    m42 = float(smap[42]["metric"])
                    m43 = float(smap[43]["metric"])
                    hib = bool(smap[42]["higher_is_better"])
                    delta = relative_gain_pct(m43, m42, higher_is_better=hib)
                    aa_abs_deltas.append(abs(delta))
                    per_ds_aa[ds] = {
                        "seed42": m42,
                        "seed43": m43,
                        "seed44": float(smap[44]["metric"]) if 44 in smap else None,
                        "abs_rel_diff_42_43_pct": round(abs(delta), 4),
                    }

            summary_by_budget[str(b)] = {
                "budget_s": b,
                "runs_total": len(rows),
                "runs_ok": len(ok),
                "evolution_actually_ran_count": len(evo_ran),
                "evolution_actually_ran_rate": round(len(evo_ran) / max(1, len(ok)), 3),
                "median_gens_after_initial": statistics.median(
                    [int((r.get("evolution") or {}).get("generations_after_initial") or 0) for r in ok]
                )
                if ok
                else 0,
                "median_valid_offspring": statistics.median(
                    [int((r.get("evolution") or {}).get("valid_offspring_count") or 0) for r in ok]
                )
                if ok
                else 0,
                "hpo_evals_total": hpo_total,
                "hpo_valid_evals_total": hpo_valid,
                "hpo_invalid_evals_total": hpo_invalid,
                "hpo_valid_rate": round(hpo_valid / max(1, hpo_valid + hpo_invalid), 4)
                if (hpo_valid + hpo_invalid) > 0
                else None,
                "aa_median_abs_rel_diff_pct": round(statistics.median(aa_abs_deltas), 4)
                if aa_abs_deltas
                else None,
                "aa_max_abs_rel_diff_pct": round(max(aa_abs_deltas), 4) if aa_abs_deltas else None,
                "per_dataset_aa": per_ds_aa,
            }

        payload = {
            "generated_utc": utc_now(),
            "cal_dir": str(cal_dir),
            "total_entries": len(entries),
            "by_budget_8cpu": summary_by_budget,
        }
        atomic_write_json(report_json, payload)

        lines = [
            "# DEV Multi-Budget Proxy Fidelity & A/A Noise Calibration (8 CPU)",
            "",
            f"Generated: `{payload['generated_utc']}`",
            "",
            "| Budget (s) | OK / Total | Evo Ran Rate | Med Gens>0 | Med Offspring | HPO Valid/Total | A/A Med |Δ|% | A/A Max |Δ|% |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for b_key, s in summary_by_budget.items():
            lines.append(
                f"| {b_key} | {s['runs_ok']}/{s['runs_total']} | {s['evolution_actually_ran_rate']} | "
                f"{s['median_gens_after_initial']} | {s['median_valid_offspring']} | "
                f"{s['hpo_valid_evals_total']}/{s['hpo_valid_evals_total']+s['hpo_invalid_evals_total']} | "
                f"{s['aa_median_abs_rel_diff_pct']} | {s['aa_max_abs_rel_diff_pct']} |"
            )
        report_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
        log(f"Wrote DEV calibration summary {report_json}")
        return payload

    # ------------------------------------------------------------------
    # Wave 2B: Fixed-Pipeline HPO & Overtuning Mechanism Audit
    # ------------------------------------------------------------------
    def _run_hpo_audit_one(
        self,
        *,
        task_data: dict[str, Any],
        model_name: str,
        budget_s: int,
        out_file: Path,
    ) -> dict[str, Any]:
        if out_file.is_file():
            try:
                cached = json.loads(out_file.read_text(encoding="utf-8"))
                if cached.get("ok"):
                    return cached
            except Exception:
                pass

        slot = self.slot_pool.get()
        scratch = self.run_root / "scratch_hpo" / f"{task_data['name']}_{model_name}_b{budget_s}_slot{slot}"
        if scratch.exists():
            shutil.rmtree(scratch, ignore_errors=True)
        scratch.mkdir(parents=True, exist_ok=True)
        for sub in ("home", "tmp", "fedot_data", "golem_data", "joblib", "mpl"):
            (scratch / sub).mkdir(exist_ok=True)

        req_file = scratch / "req.json"
        req_file.write_text(
            json.dumps(
                {
                    "fedot_source": str(self.fedot_clean),
                    "code_root": str(self.code_root),
                    "task_data": task_data,
                    "model_name": model_name,
                    "budget_s": budget_s,
                    "cpus": self.cpus_per_slot,
                    "seed": 42,
                }
            ),
            encoding="utf-8",
        )
        audit_script = scratch / "audit_worker.py"
        audit_script.write_text(
            r'''
import collections, json, math, os, sys, time
from pathlib import Path

req = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
sys.path.insert(0, req["code_root"])
sys.path.insert(0, req["fedot_source"])

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
import golem.core.paths as gp
import fedot.core.utils as fu
gp.default_data_dir = lambda: str(Path.cwd() / "golem_data")
fu.default_fedot_data_dir = lambda: str(Path.cwd() / "fedot_data")

from fedot.core.data.data import InputData
from fedot.core.pipelines.node import PipelineNode
from fedot.core.pipelines.pipeline import Pipeline
from fedot.core.pipelines.tuning.tuner_builder import TunerBuilder
from fedot.core.repository.dataset_types import DataTypesEnum
from fedot.core.repository.metrics_repository import ClassificationMetricsEnum, RegressionMetricsEnum
from fedot.core.repository.tasks import Task, TaskTypesEnum
from golem.core.tuning.simultaneous import SimultaneousTuner
from golem.core.tuning.tuner_interface import BaseTuner
from fedot.core.optimisers.objective.data_objective_eval import PipelineObjectiveEvaluate
from fedotllm.evolve_bench.metrics import score as score_predictions

def _to_df(p):
    m = {}
    for col in p["columns"]:
        vals = p["data"][col]
        dt = p["dtypes"][col]
        if dt in ("obj_none", "str"):
            m[col] = pd.Series([np.nan if v is None else str(v) for v in vals], dtype=object)
        else:
            m[col] = pd.Series([np.nan if v is None else float(v) for v in vals], dtype="float64")
    return pd.DataFrame(m)

td = req["task_data"]
task_kind = td["task"]
X_tr = _to_df(td["train_x"])
X_te = _to_df(td["test_x"])
y_tr_raw = np.asarray(td["train_y"])
labels = None
if task_kind != "regression":
    labels = LabelEncoder().fit(y_tr_raw)
    y_tr = labels.transform(y_tr_raw)
    fedot_task = Task(TaskTypesEnum.classification)
    metric_enum = ClassificationMetricsEnum.ROCAUC if task_kind == "binary" else ClassificationMetricsEnum.logloss
else:
    y_tr = y_tr_raw.astype(float)
    fedot_task = Task(TaskTypesEnum.regression)
    metric_enum = RegressionMetricsEnum.RMSE

train_input = InputData.from_dataframe(X_tr, pd.Series(y_tr), task=fedot_task, data_type=DataTypesEnum.table)
test_input = InputData.from_dataframe(X_te, pd.Series(np.zeros(len(X_te))), task=fedot_task, data_type=DataTypesEnum.table)

def eval_outer(pipe):
    if task_kind == "regression":
        preds = np.asarray(pipe.predict(test_input).predict, dtype=float).reshape(-1).tolist()
        return float(score_predictions("regression", td["test_y"], preds))
    proba = np.asarray(pipe.predict(test_input, output_mode="full_probs").predict, dtype=float)
    if task_kind == "binary":
        pos = proba[:, 1] if proba.ndim == 2 and proba.shape[1] == 2 else proba.reshape(-1)
        pos = np.clip(pos, 0.0, 1.0).tolist()
        return float(score_predictions("binary", td["test_y"], pos, classes=td["classes"], prediction_classes=labels.classes_.tolist()))
    proba = np.clip(proba, 0.0, 1.0)
    proba = proba / np.maximum(proba.sum(axis=1, keepdims=True), 1e-12)
    return float(score_predictions("multiclass", td["test_y"], proba.tolist(), classes=td["classes"], prediction_classes=labels.classes_.tolist()))

model_name = req["model_name"]
# 1) Untuned baseline
pipe_untuned = Pipeline(PipelineNode(model_name))
t0 = time.monotonic()
pipe_untuned.fit(train_input)
untuned_fit_s = round(time.monotonic() - t0, 3)
untuned_outer = eval_outer(pipe_untuned)

# 2) Tuned with exact error/validity instrumentation
counts = {"evals": 0, "valid": 0, "invalid": 0}
err_counter = collections.Counter()
_orig_get = BaseTuner.get_metric_value
_orig_ev = PipelineObjectiveEvaluate.evaluate

def _wrapped_ev(self_ev, *a, **kw):
    try:
        r = _orig_ev(self_ev, *a, **kw)
        if r is not None and getattr(r, "valid", True):
            counts["valid"] += 1
        else:
            counts["invalid"] += 1
            err_counter["invalid_fitness"] += 1
        return r
    except Exception as exc:
        counts["invalid"] += 1
        err_counter[f"{type(exc).__name__}: {str(exc)[:100]}"] += 1
        raise

def _wrapped_get(self_t, *a, **kw):
    counts["evals"] += 1
    prev = PipelineObjectiveEvaluate.evaluate
    PipelineObjectiveEvaluate.evaluate = _wrapped_ev
    try:
        return _orig_get(self_t, *a, **kw)
    finally:
        PipelineObjectiveEvaluate.evaluate = prev

BaseTuner.get_metric_value = _wrapped_get

pipe_tuned = Pipeline(PipelineNode(model_name))
t1 = time.monotonic()
from datetime import timedelta
tuner = (
    TunerBuilder(fedot_task)
    .with_tuner(SimultaneousTuner)
    .with_metric(metric_enum)
    .with_iterations(50)
    .with_timeout(timedelta(seconds=req["budget_s"]))
    .with_cv_folds(3)
    .with_n_jobs(req["cpus"])
    .build(train_input)
)
init_inner = None
final_inner = None
def _to_float_safe(val):
    if val is None:
        return None
    if hasattr(val, "value"):
        val = val.value
    try:
        return float(val)
    except Exception:
        return None
try:
    tuned = tuner.tune(pipe_tuned)
    init_inner = _to_float_safe(getattr(tuner, "init_metric", None))
    final_inner = _to_float_safe(getattr(tuner, "obtained_metric", None))
    tuned.fit(train_input)
    tuned_outer = eval_outer(tuned)
    tune_err = None
except Exception as exc:
    tuned_outer = None
    tune_err = f"{type(exc).__name__}: {exc}"
tuned_fit_s = round(time.monotonic() - t1, 3)

out = {
    "ok": tune_err is None,
    "dataset": td["name"],
    "task": task_kind,
    "metric_name": td["metric_name"],
    "higher_is_better": td["higher_is_better"],
    "model": model_name,
    "budget_s": req["budget_s"],
    "untuned_outer": untuned_outer,
    "tuned_outer": tuned_outer,
    "untuned_fit_s": untuned_fit_s,
    "tuned_total_s": tuned_fit_s,
    "init_inner": init_inner,
    "final_inner": final_inner,
    "hpo_evals": counts["evals"],
    "hpo_valid": counts["valid"],
    "hpo_invalid": counts["invalid"],
    "top_errors": err_counter.most_common(5),
    "error": tune_err,
}
print(json.dumps(out))
''',
            encoding="utf-8",
        )
        env = dict(
            os.environ,
            HOME=str(scratch / "home"),
            TMPDIR=str(scratch / "tmp"),
            FEDOT_DATA_DIR=str(scratch / "fedot_data"),
            GOLEM_DATA_DIR=str(scratch / "golem_data"),
            JOBLIB_TEMP_FOLDER=str(scratch / "joblib"),
            MPLCONFIGDIR=str(scratch / "mpl"),
            CUDA_VISIBLE_DEVICES="",
            OPENBLAS_NUM_THREADS=str(self.cpus_per_slot),
            OMP_NUM_THREADS=str(self.cpus_per_slot),
            MKL_NUM_THREADS=str(self.cpus_per_slot),
            NUMEXPR_NUM_THREADS=str(self.cpus_per_slot),
            PYTHONHASHSEED="42",
        )
        log_path = scratch / "audit.log"
        wall_limit = max(budget_s + 180, int(budget_s * 2.0))
        try:
            res = self._run_guarded_cmd(
                slot=slot,
                label=f"hpo_audit:{task_data['name']}:{model_name}:{budget_s}s",
                cmd=[sys.executable, str(audit_script), str(req_file)],
                cwd=scratch,
                env=env,
                log_path=log_path,
                wall_seconds=wall_limit,
            )
            raw = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
            parsed: dict[str, Any] = {
                "ok": False,
                "dataset": task_data["name"],
                "model": model_name,
                "budget_s": budget_s,
                "returncode": res["returncode"],
                "wall_seconds": res["wall_seconds"],
                "error": raw[-1500:],
            }
            for line in reversed(raw.splitlines()):
                line = line.strip()
                if line.startswith("{") and line.endswith("}"):
                    try:
                        parsed = json.loads(line)
                        parsed["wall_seconds"] = res["wall_seconds"]
                        break
                    except Exception:
                        pass
            atomic_write_json(out_file, parsed)
            log(
                f"[SLOT {slot}] HPO_AUDIT {task_data['name']}/{model_name} b={budget_s}s -> "
                f"untuned={parsed.get('untuned_outer')} tuned={parsed.get('tuned_outer')} "
                f"valid={parsed.get('hpo_valid')}/{parsed.get('hpo_evals')}"
            )
            return parsed
        finally:
            shutil.rmtree(scratch, ignore_errors=True)
            self.slot_pool.put(slot)

    # ------------------------------------------------------------------
    # Paired Candidate vs Stock Gating (300s Early Prune + 900s -> ta8)
    # ------------------------------------------------------------------
    def _compare_candidate_budget_vs_stock(self, cand_dir: Path, budget_s: int) -> dict[str, Any]:
        from fedotllm.evolve_agent.dev_suite import relative_gain_pct
        from fedotllm.evolve_agent.evaluator import compute_robust_stats

        stock_dir = self.run_root / "dev_calibration"
        stock_map: dict[tuple[str, int], dict[str, Any]] = {}
        for fp in stock_dir.glob(f"*_b{budget_s}_s*_c8.json"):
            try:
                d = json.loads(fp.read_text(encoding="utf-8"))
            except Exception:
                continue
            if d.get("metric") is not None and not d.get("error"):
                stock_map[(str(d["dataset"]), int(d["seed"]))] = d

        gains: list[float] = []
        n_errors = 0
        cand_hpo_valid = 0
        stock_hpo_valid = 0
        cand_evo_ran = 0
        stock_evo_ran = 0
        for fp in sorted(cand_dir.glob(f"*_b{budget_s}_s*_c8.json")):
            try:
                c = json.loads(fp.read_text(encoding="utf-8"))
            except Exception:
                n_errors += 1
                continue
            if c.get("metric") is None or c.get("error"):
                n_errors += 1
                continue
            key = (str(c["dataset"]), int(c["seed"]))
            s = stock_map.get(key)
            if s is None:
                continue
            g = relative_gain_pct(
                float(s["metric"]),
                float(c["metric"]),
                higher_is_better=bool(c["higher_is_better"]),
            )
            gains.append(float(g))
            cand_hpo_valid += int((c.get("hpo") or {}).get("hpo_valid_evals") or 0)
            stock_hpo_valid += int((s.get("hpo") or {}).get("hpo_valid_evals") or 0)
            if (c.get("evolution") or {}).get("evolution_actually_ran"):
                cand_evo_ran += 1
            if (s.get("evolution") or {}).get("evolution_actually_ran"):
                stock_evo_ran += 1

        stats = compute_robust_stats(gains)
        return {
            "budget_s": int(budget_s),
            "n_paired": len(gains),
            "n_errors": n_errors,
            "mean_gain_pct": stats["mean_relative_gain_pct"],
            "median_gain_pct": stats["median_relative_gain_pct"],
            "iqm_gain_pct": stats["iqm_relative_gain_pct"],
            "l1o_min_mean_gain_pct": stats["l1o_min_mean_gain_pct"],
            "cand_hpo_valid": cand_hpo_valid,
            "stock_hpo_valid": stock_hpo_valid,
            "cand_evo_ran": cand_evo_ran,
            "stock_evo_ran": stock_evo_ran,
        }

    # ------------------------------------------------------------------
    # Preemptive Candidate Queue (Drop-In Jobs from Local EvolveAgent!)
    # ------------------------------------------------------------------
    def drain_candidate_queue(self, dev_tasks: dict[str, dict[str, Any]]) -> None:
        while not self.should_stop():
            specs = sorted(p for p in self.queue_dir.glob("*.json") if p.is_file())
            if not specs:
                return
            spec_path = specs[0]
            running_path = self.queue_running / spec_path.name
            shutil.move(str(spec_path), str(running_path))
            try:
                spec = json.loads(running_path.read_text(encoding="utf-8"))
                job_id = str(spec.get("job_id") or running_path.stem)
                kind = str(spec.get("kind") or "dev_multibudget")
                fedot_src = Path(spec["fedot_source"]).resolve()
                if not (fedot_src / "fedot").is_dir():
                    raise FileNotFoundError(f"Invalid candidate fedot_source: {fedot_src}")

                self.set_phase(f"queue:{job_id} ({kind})")
                out_dir = self.candidate_results / job_id
                out_dir.mkdir(parents=True, exist_ok=True)

                if kind == "dev_multibudget":
                    budgets = [int(b) for b in spec.get("budgets", [300, 900])]
                    if not spec.get("preserve_budget_order"):
                        budgets = sorted(budgets)
                    seeds = [int(s) for s in spec.get("seeds", [42, 43])]
                    suite_name = str(spec.get("suite") or "openml")
                    default_ds = list(DEV_V2_TASKS) if suite_name == "openml_v2" else list(DEV_TASKS)
                    ds_names = [str(d) for d in spec.get("datasets", default_ds)]
                    missing_ds = [d for d in ds_names if d not in dev_tasks]
                    if missing_ds:
                        dev_tasks.update(self.prewarm_dev_openml(missing_ds))
                    for b_idx, b in enumerate(budgets):
                        if self.should_stop():
                            break
                        if b >= 3600 and self.remaining_seconds() < b + 400:
                            log(f"[QUEUE] Insufficient remaining time for {b}s budget of {job_id}, pausing.")
                            break
                        budget_jobs = [
                            {
                                "task_data": dev_tasks[ds],
                                "fedot_source": fedot_src,
                                "tag": job_id,
                                "budget_s": b,
                                "seed": s,
                                "cpus": self.cpus_per_slot,
                                "out_file": out_dir / f"{ds}_b{b}_s{s}_c8.json",
                            }
                            for s in seeds
                            for ds in ds_names
                            if ds in dev_tasks
                        ]
                        if b >= 3600:
                            for idx in range(0, len(budget_jobs), self.slots):
                                if self.should_stop() or self.remaining_seconds() < b + 360:
                                    log(
                                        f"[QUEUE] Stopping {job_id} ({b}s) cleanly before chunk {idx//self.slots + 1} "
                                        f"(remaining={self.remaining_seconds()/3600.0:.2f}h)."
                                    )
                                    break
                                self.run_dev_jobs(budget_jobs[idx : idx + self.slots])
                        else:
                            self.run_dev_jobs(budget_jobs)
                        if b_idx + 1 < len(budgets) and not spec.get("disable_early_prune"):
                            cmp_cur = self._compare_candidate_budget_vs_stock(out_dir, b)
                            if cmp_cur["n_errors"] >= 4:
                                log(
                                    f"[QUEUE] Early-pruned {job_id} after {b}s due to {cmp_cur['n_errors']} errors"
                                )
                                atomic_write_json(out_dir / "early_pruned.json", cmp_cur)
                                break
                            if b == 300:
                                mean300 = cmp_cur["mean_gain_pct"]
                                if (
                                    cmp_cur["n_paired"] >= 6
                                    and mean300 is not None
                                    and mean300 < -0.3
                                    and cmp_cur["cand_hpo_valid"] <= cmp_cur["stock_hpo_valid"] * 1.25
                                    and cmp_cur["cand_evo_ran"] <= cmp_cur["stock_evo_ran"]
                                ):
                                    log(
                                        f"[QUEUE] Early-pruned {job_id} after 300s "
                                        f"(mean={mean300:+.2f}%, hpo={cmp_cur['cand_hpo_valid']}/{cmp_cur['stock_hpo_valid']}, "
                                        f"evo={cmp_cur['cand_evo_ran']}/{cmp_cur['stock_evo_ran']})"
                                    )
                                    atomic_write_json(out_dir / "early_pruned.json", cmp_cur)
                                    break
                    self.summarize_dev_calibration(
                        out_dir,
                        out_dir / "summary.json",
                        out_dir / "summary.md",
                    )
                elif kind == "tabarena_lite":
                    if not spec.get("force"):
                        dev_job_id = spec.get("require_dev_job") or (
                            job_id[:-4] + "-dev" if job_id.endswith("-ta8") else None
                        )
                        if dev_job_id:
                            dev_dir = self.candidate_results / str(dev_job_id)
                            if dev_dir.is_dir():
                                if (dev_dir / "early_pruned.json").is_file():
                                    log(f"[QUEUE] Auto-skipped {job_id} (paired {dev_job_id} was early-pruned at 300s)")
                                    shutil.move(str(running_path), str(self.queue_skipped / running_path.name))
                                    continue
                                cmp900 = self._compare_candidate_budget_vs_stock(dev_dir, 900)
                                iqm900 = cmp900["iqm_gain_pct"]
                                l1o900 = cmp900["l1o_min_mean_gain_pct"]
                                if cmp900["n_paired"] >= 6 and (
                                    (iqm900 is not None and iqm900 <= 0.15)
                                    or (l1o900 is not None and l1o900 <= -0.10)
                                ):
                                    log(
                                        f"[QUEUE] Auto-skipped {job_id} (failed 900s gate: "
                                        f"iqm={iqm900}, l1o={l1o900}, n={cmp900['n_paired']})"
                                    )
                                    shutil.move(str(running_path), str(self.queue_skipped / running_path.name))
                                    continue
                    datasets = list(spec.get("datasets") or [])
                    if not datasets:
                        # Load all 51 TabArena-Lite names from baseline per_task.csv
                        with (self.baseline_root / "baseline-merged/per_task.csv").open("r", encoding="utf-8") as fh:
                            datasets = [r["dataset"] for r in csv.DictReader(fh)]
                    version = str(spec.get("version") or job_id).replace("_", "-")
                    profile = str(spec.get("profile") or "lite-hour1-tuning").replace("_", "-")
                    fit_s = int(spec.get("fit_seconds", 3600))
                    wall_s = int(spec.get("wall_seconds", 5400))
                    # Run in chunks of 4 so deadline / STOP is respected cleanly
                    for idx in range(0, len(datasets), self.slots):
                        if self.should_stop():
                            break
                        if self.remaining_seconds() < fit_s + 600:
                            log(f"[QUEUE] Insufficient remaining time for next 1h chunk of {job_id}, pausing.")
                            break
                        chunk = datasets[idx : idx + self.slots]
                        self.run_tabarena_batch(
                            datasets=chunk,
                            fedot_source=fedot_src,
                            version=version,
                            profile=profile,
                            results_dir=out_dir / "tabarena_results",
                            scratch_root=out_dir / "scratch",
                            logs_dir=out_dir / "logs",
                            fit_seconds=fit_s,
                            wall_seconds=wall_s,
                        )
                    self.summarize_tabarena_results(
                        results_dir=out_dir / "tabarena_results",
                        report_json=out_dir / "summary.json",
                        report_md=out_dir / "summary.md",
                        title=f"Candidate {job_id} TabArena-Lite",
                        compare_with_stock8990=True,
                    )
                else:
                    raise ValueError(f"Unknown queue job kind: {kind!r}")

                shutil.move(str(running_path), str(self.queue_done / running_path.name))
                log(f"[QUEUE] Completed job {job_id}")
            except Exception as exc:
                log(f"[QUEUE] FAILED job {running_path.name}: {exc}")
                (self.queue_failed / f"{running_path.stem}.error.txt").write_text(str(exc), encoding="utf-8")
                shutil.move(str(running_path), str(self.queue_failed / running_path.name))

    # ------------------------------------------------------------------
    # Master 10-Hour Orchestration
    # ------------------------------------------------------------------
    def run_all(self) -> None:
        # Wave 1: 4 missing TabArena-Lite tasks on FEDOT_stock_v1_clean (~1.1-1.4h, 4 x 8 CPU)
        if not self.should_stop():
            self.set_phase("wave1_missing4_stockv1clean")
            self.run_tabarena_batch(
                datasets=MISSING4_DATASETS,
                fedot_source=self.fedot_clean,
                version="stockv1clean",
                profile="lite-hour1-tuning",
                results_dir=self.run_root / "missing4_results",
                scratch_root=self.run_root / "missing4_scratch",
                logs_dir=self.run_root / "missing4_logs",
                fit_seconds=3600,
                wall_seconds=5400,
            )
            self.summarize_tabarena_results(
                results_dir=self.run_root / "missing4_results",
                report_json=self.reports_dir / "wave1_missing4_summary.json",
                report_md=self.reports_dir / "wave1_missing4_summary.md",
                title="Wave 1: Missing-4 TabArena-Lite (FEDOT_stock_v1_clean, 8 CPU, 3600s)",
                compare_with_stock8990=False,
            )
            self.mark_wave_done("wave1_missing4")

        # Pre-warm 6 clean OpenML DEV datasets once (fast ~5s)
        dev_tasks = self.prewarm_dev_openml()
        self.drain_candidate_queue(dev_tasks)

        cal_dir = self.run_root / "dev_calibration"
        cal_dir.mkdir(parents=True, exist_ok=True)

        # Wave 2A-Mid: DEV 45s / 180s / 300s / 900s x seeds 42, 43 (~1.25h wall-clock across 4 slots)
        for budget in (45, 180, 300, 900):
            if self.should_stop():
                break
            self.set_phase(f"wave2a_dev_calibration_{budget}s")
            jobs = [
                {
                    "task_data": dev_tasks[ds],
                    "fedot_source": self.fedot_clean,
                    "tag": "stockv1clean",
                    "budget_s": budget,
                    "seed": seed,
                    "cpus": self.cpus_per_slot,
                    "out_file": cal_dir / f"{ds}_b{budget}_s{seed}_c8.json",
                }
                for seed in (42, 43)
                for ds in DEV_TASKS
            ]
            self.run_dev_jobs(jobs)
            self.summarize_dev_calibration(
                cal_dir,
                self.reports_dir / "wave2a_proxy_calibration.json",
                self.reports_dir / "wave2a_proxy_calibration.md",
            )
            self.drain_candidate_queue(dev_tasks)
        self.mark_wave_done("wave2a_mid")

        # Wave 2B: Fixed-Pipeline HPO & Overtuning Mechanism Audit (~0.35h)
        if not self.should_stop():
            self.set_phase("wave2b_hpo_overtuning_audit")
            hpo_dir = self.run_root / "hpo_audit"
            hpo_dir.mkdir(parents=True, exist_ok=True)
            hpo_rows: list[dict[str, Any]] = []
            with ThreadPoolExecutor(max_workers=self.slots) as ex:
                futs = [
                    ex.submit(
                        self._run_hpo_audit_one,
                        task_data=dev_tasks[ds],
                        model_name=model,
                        budget_s=b,
                        out_file=hpo_dir / f"{ds}_{model}_b{b}.json",
                    )
                    for b in (45, 300)
                    for ds in HPO_AUDIT_TASKS
                    for model in HPO_AUDIT_MODELS
                ]
                for fut in as_completed(futs):
                    hpo_rows.append(fut.result())
            atomic_write_json(
                self.reports_dir / "wave2b_hpo_audit.json",
                {"generated_utc": utc_now(), "rows": hpo_rows},
            )
            self.mark_wave_done("wave2b_hpo_audit")
            self.drain_candidate_queue(dev_tasks)

        # Wave 2A-1h: True 3600s DEV Calibration x seeds 42, 43 (3 chunks x 4 slots = ~3.15h)
        if not self.should_stop():
            one_hour_pairs = [(ds, seed) for seed in (42, 43) for ds in DEV_TASKS]
            for idx in range(0, len(one_hour_pairs), self.slots):
                if self.should_stop() or self.remaining_seconds() < 4200:
                    break
                chunk = one_hour_pairs[idx : idx + self.slots]
                self.set_phase(f"wave2a_dev_1h_chunk_{idx//self.slots + 1}")
                jobs = [
                    {
                        "task_data": dev_tasks[ds],
                        "fedot_source": self.fedot_clean,
                        "tag": "stockv1clean",
                        "budget_s": 3600,
                        "seed": seed,
                        "cpus": self.cpus_per_slot,
                        "out_file": cal_dir / f"{ds}_b3600_s{seed}_c8.json",
                    }
                    for ds, seed in chunk
                ]
                self.run_dev_jobs(jobs)
                self.summarize_dev_calibration(
                    cal_dir,
                    self.reports_dir / "wave2a_proxy_calibration.json",
                    self.reports_dir / "wave2a_proxy_calibration.md",
                )
                self.drain_candidate_queue(dev_tasks)
            self.mark_wave_done("wave2a_1h")

        # Wave 2C: Track R Zero-Regression Parity Check on passing TabArena-Lite tasks
        for c_idx, chunk in enumerate(PARITY_CHUNKS[:2], start=1):
            if self.should_stop() or self.remaining_seconds() < 4200:
                break
            self.set_phase(f"wave2c_track_r_parity_chunk_{c_idx}")
            self.run_tabarena_batch(
                datasets=chunk,
                fedot_source=self.fedot_clean,
                version="stockv1clean",
                profile="parity-hour1-tuning",
                results_dir=self.run_root / "parity_results",
                scratch_root=self.run_root / "parity_scratch",
                logs_dir=self.run_root / "parity_logs",
                fit_seconds=3600,
                wall_seconds=5400,
            )
            self.summarize_tabarena_results(
                results_dir=self.run_root / "parity_results",
                report_json=self.reports_dir / "wave2c_track_r_parity.json",
                report_md=self.reports_dir / "wave2c_track_r_parity.md",
                title="Wave 2C: Track R Zero-Regression Parity (stockv1clean vs stock8990)",
                compare_with_stock8990=True,
            )
            self.drain_candidate_queue(dev_tasks)
        self.mark_wave_done("wave2c_parity")

        # Wave 2D: 3rd Seed (44) DEV A/A Stability + 4-CPU Scaling Audit (~0.85h)
        if not self.should_stop() and self.remaining_seconds() > 1500:
            self.set_phase("wave2d_dev_seed44_and_cpu4")
            jobs_s44 = [
                {
                    "task_data": dev_tasks[ds],
                    "fedot_source": self.fedot_clean,
                    "tag": "stockv1clean",
                    "budget_s": b,
                    "seed": 44,
                    "cpus": self.cpus_per_slot,
                    "out_file": cal_dir / f"{ds}_b{b}_s44_c8.json",
                }
                for b in (180, 300, 900)
                for ds in DEV_TASKS
            ]
            self.run_dev_jobs(jobs_s44)
            jobs_c4 = [
                {
                    "task_data": dev_tasks[ds],
                    "fedot_source": self.fedot_clean,
                    "tag": "stockv1clean",
                    "budget_s": 300,
                    "seed": 42,
                    "cpus": 4,
                    "out_file": cal_dir / f"{ds}_b300_s42_c4.json",
                }
                for ds in DEV_TASKS
            ]
            self.run_dev_jobs(jobs_c4)
            self.summarize_dev_calibration(
                cal_dir,
                self.reports_dir / "wave2a_proxy_calibration.json",
                self.reports_dir / "wave2a_proxy_calibration.md",
            )
            self.mark_wave_done("wave2d_seed44_cpu4")
            self.drain_candidate_queue(dev_tasks)

        # Wave 3: Extra Parity Chunk #3 if >1.2h remains so CPUs stay productive, plus queue drain
        if not self.should_stop() and self.remaining_seconds() > 4400:
            self.set_phase("wave3_extra_parity_chunk_3")
            self.run_tabarena_batch(
                datasets=PARITY_CHUNKS[2],
                fedot_source=self.fedot_clean,
                version="stockv1clean",
                profile="parity-hour1-tuning",
                results_dir=self.run_root / "parity_results",
                scratch_root=self.run_root / "parity_scratch",
                logs_dir=self.run_root / "parity_logs",
                fit_seconds=3600,
                wall_seconds=5400,
            )
            self.summarize_tabarena_results(
                results_dir=self.run_root / "parity_results",
                report_json=self.reports_dir / "wave2c_track_r_parity.json",
                report_md=self.reports_dir / "wave2c_track_r_parity.md",
                title="Wave 2C/3: Track R Zero-Regression Parity (stockv1clean vs stock8990)",
                compare_with_stock8990=True,
            )
            self.drain_candidate_queue(dev_tasks)

        self.set_phase("completed_cleanly")
        log("=== ALL SCHEDULED WAVES FINISHED CLEANLY ===")

    def run_queue_only(self, prewarm_suite: str = "openml_v2") -> None:
        """Dedicated clean queue runner (no legacy TabArena/Wave1 side-effects)."""
        names = DEV_V2_TASKS if prewarm_suite == "openml_v2" else DEV_TASKS
        dev_tasks = self.prewarm_dev_openml(names)
        self.drain_candidate_queue(dev_tasks)
        self.set_phase("completed_cleanly")
        log("=== QUEUE-ONLY CALIBRATION FINISHED CLEANLY ===")


def main() -> None:
    parser = argparse.ArgumentParser(description="10-hour 32-CPU cluster orchestrator")
    parser.add_argument("--baseline-root", type=Path, default=BASELINE_ROOT_DEFAULT)
    parser.add_argument("--fedot-clean", type=Path, default=FEDOT_CLEAN_DEFAULT)
    parser.add_argument("--run-root", type=Path, default=RUN_ROOT_DEFAULT)
    parser.add_argument("--slots", type=int, default=4)
    parser.add_argument("--cpus-per-slot", type=int, default=8)
    parser.add_argument("--max-hours", type=float, default=9.35)
    parser.add_argument(
        "--mode",
        choices=("all", "queue_only"),
        default="all",
        help="'all' runs legacy waves + queue; 'queue_only' prewarms suite and drains candidate_queue only.",
    )
    parser.add_argument(
        "--prewarm-suite",
        choices=("openml", "openml_v2"),
        default="openml_v2",
    )
    args = parser.parse_args()

    def _handle_term(signum, _frame):
        log(f"Received signal {signum}, killing active child process groups...")
        kill_all_active()
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, _handle_term)
    signal.signal(signal.SIGINT, _handle_term)

    runner = ClusterRunner(
        baseline_root=args.baseline_root,
        fedot_clean=args.fedot_clean,
        run_root=args.run_root,
        slots=args.slots,
        cpus_per_slot=args.cpus_per_slot,
        max_hours=args.max_hours,
    )
    try:
        if args.mode == "queue_only":
            runner.run_queue_only(prewarm_suite=args.prewarm_suite)
        else:
            runner.run_all()
    finally:
        kill_all_active()


if __name__ == "__main__":
    main()
