#!/usr/bin/env python3
"""One-shot pre-registered sealed_mvp_1h runner & scorer (strictly same-hardware paired).

Design guarantees:
1. Official BeyondArena Fold-0 Repeat-0 splits (random / temporal / grouped) loaded
   via `tabarena.benchmark.task.data_foundry.beyond_arena.materialize_task` + `UserTask.load()`.
2. `y_test` NEVER enters the worker subprocess; all primary metrics and deterministic
   AMLB dummy baselines are computed strictly outside the worker.
3. Both arms (`stock` and frozen `candidate`) run side-by-side on the SAME server,
   SAME CPU architecture, SAME venv, SAME pinned 8-CPU slots, SAME `seed=42`,
   SAME `3600s` budget, and identical `use_operations_cache=False, use_predictions_cache=False`.
4. Every completed run is atomically written and immediately mirrored to `--backup-dir`.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import pickle
import shutil
import signal
import statistics
import subprocess
import sys
import time
from typing import Any


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _prepare_dataframe_for_fedot(df: Any) -> Any:
    """Normalize pandas exotic dtypes (datetime/nullable/category) identically for both arms."""
    import numpy as np
    import pandas as pd

    out = df.copy()
    for col in out.columns:
        s = out[col]
        if pd.api.types.is_datetime64_any_dtype(s):
            # Convert datetime to numeric seconds since epoch (NaT -> NaN)
            vals = s.astype("int64").astype("float64") / 1e9
            vals[s.isna()] = np.nan
            out[col] = vals
        elif isinstance(s.dtype, pd.CategoricalDtype):
            out[col] = s.astype(object)
        elif pd.api.types.is_bool_dtype(s):
            out[col] = s.astype("float64")
        elif pd.api.types.is_numeric_dtype(s):
            out[col] = pd.to_numeric(s, errors="coerce").astype("float64")
        else:
            out[col] = s.astype(object)
    out = out.reset_index(drop=True)
    return out


def _compute_metrics_and_dummy(
    *,
    problem_type: str,
    y_train_raw: Any,
    y_test_raw: Any,
    predictions: Any,
    prediction_classes: list[Any] | None,
) -> tuple[float | None, float, bool]:
    """Compute (metric, dummy_metric, higher_is_better) strictly outside the worker."""
    import numpy as np
    from sklearn.metrics import log_loss, root_mean_squared_error, roc_auc_score
    from sklearn.preprocessing import LabelEncoder

    if problem_type == "regression":
        y_tr = np.asarray(y_train_raw, dtype=float)
        y_te = np.asarray(y_test_raw, dtype=float)
        dummy_pred = np.full(len(y_te), float(np.nanmean(y_tr)), dtype=float)
        dummy_val = float(root_mean_squared_error(y_te, dummy_pred))
        if predictions is None:
            return None, dummy_val, False
        preds = np.asarray(predictions, dtype=float).reshape(-1)
        if preds.shape != (len(y_te),) or not np.isfinite(preds).all():
            raise ValueError(f"Invalid regression predictions shape={preds.shape}")
        return float(root_mean_squared_error(y_te, preds)), dummy_val, False

    le = LabelEncoder().fit(np.asarray(y_train_raw))
    classes = list(le.classes_)
    y_tr_enc = le.transform(np.asarray(y_train_raw))
    y_te_arr = np.asarray(y_test_raw)
    # Guard against unseen labels in temporal/grouped test folds
    known_mask = np.isin(y_te_arr, classes)
    if not known_mask.all():
        raise ValueError(f"Test split contains {(~known_mask).sum()} unseen target labels")
    y_te_enc = le.transform(y_te_arr)

    counts = np.bincount(y_tr_enc, minlength=len(classes)).astype(float)
    priors = np.clip(counts / max(counts.sum(), 1.0), 1e-15, 1.0)
    priors = priors / priors.sum()

    if problem_type == "binary":
        dummy_val = 0.5
        if predictions is None:
            return None, dummy_val, True
        pos = np.asarray(predictions, dtype=float).reshape(-1)
        if pos.shape != (len(y_te_enc),) or not np.isfinite(pos).all():
            raise ValueError(f"Invalid binary probabilities shape={pos.shape}")
        if len(np.unique(y_te_enc)) < 2:
            raise ValueError("Test split has <2 binary classes")
        return float(roc_auc_score(y_te_enc, pos)), dummy_val, True

    if problem_type == "multiclass":
        dummy_proba = np.tile(priors, (len(y_te_enc), 1))
        dummy_val = float(log_loss(y_te_enc, dummy_proba, labels=list(range(len(classes)))))
        if predictions is None:
            return None, dummy_val, False
        proba = np.asarray(predictions, dtype=float)
        if proba.shape != (len(y_te_enc), len(classes)) or not np.isfinite(proba).all():
            raise ValueError(f"Invalid multiclass probabilities shape={proba.shape}, expected {(len(y_te_enc), len(classes))}")
        proba = np.clip(proba, 1e-15, 1.0)
        proba = proba / proba.sum(axis=1, keepdims=True)
        return float(log_loss(y_te_enc, proba, labels=list(range(len(classes))))), dummy_val, False

    raise ValueError(f"Unsupported problem_type: {problem_type!r}")


def _worker_main(req_path: Path) -> int:
    """Isolated worker subprocess: NO access to y_test."""
    req = json.loads(req_path.read_text(encoding="utf-8"))
    fedot_source = Path(req["fedot_source"]).resolve()
    if str(fedot_source) not in sys.path:
        sys.path.insert(0, str(fedot_source))

    cpu_list = req.get("cpu_affinity") or []
    if cpu_list and hasattr(os, "sched_setaffinity"):
        try:
            os.sched_setaffinity(0, set(int(c) for c in cpu_list))
        except Exception:
            pass

    import numpy as np
    from sklearn.preprocessing import LabelEncoder
    import golem.core.paths as golem_paths
    import fedot.core.utils as fedot_utils

    work_dir = Path(req["work_dir"]).resolve()
    golem_dir = work_dir / "GOLEM_CACHE"
    fedot_dir = work_dir / "FEDOT_CACHE"
    golem_dir.mkdir(parents=True, exist_ok=True)
    fedot_dir.mkdir(parents=True, exist_ok=True)
    os.environ["GOLEM_DATA_DIR"] = str(golem_dir)
    os.environ["FEDOT_DATA_DIR"] = str(fedot_dir)
    golem_paths.default_data_dir = lambda: str(golem_dir)
    fedot_utils.default_fedot_data_dir = lambda: str(fedot_dir)

    from fedot.api import main as fedot_main
    from fedot.api.main import Fedot

    if not Path(fedot_main.__file__).resolve().is_relative_to(fedot_source):
        raise RuntimeError(f"FEDOT imported from {fedot_main.__file__}, expected inside {fedot_source}")

    with open(req["input_pkl"], "rb") as f:
        payload = pickle.load(f)
    X_train = payload["X_train"]
    y_train_raw = payload["y_train"]
    X_test = payload["X_test"]
    problem_type = str(req["problem_type"])

    labels = None
    if problem_type != "regression":
        labels = LabelEncoder().fit(np.asarray(y_train_raw))
        y_train = labels.transform(np.asarray(y_train_raw))
    else:
        y_train = np.asarray(y_train_raw, dtype=float)

    stage_times: dict[str, float] = {}
    hpo_evals = [0]
    hpo_valid = [0]
    hpo_invalid = [0]
    try:
        from fedot.api.api_utils.api_composer import ApiComposer

        _orig_init = ApiComposer.propose_and_fit_initial_assumption
        _orig_comp = ApiComposer.compose_pipeline
        _orig_tune = ApiComposer.tune_final_pipeline

        def _w_init(self, *a, **kw):
            t = time.monotonic()
            out = _orig_init(self, *a, **kw)
            stage_times["initial_assumption_s"] = round(time.monotonic() - t, 3)
            return out

        def _w_comp(self, *a, **kw):
            t = time.monotonic()
            out = _orig_comp(self, *a, **kw)
            stage_times["composing_s"] = round(time.monotonic() - t, 3)
            return out

        def _w_tune(self, *a, **kw):
            t = time.monotonic()
            out = _orig_tune(self, *a, **kw)
            stage_times["tuning_s"] = round(time.monotonic() - t, 3)
            return out

        ApiComposer.propose_and_fit_initial_assumption = _w_init
        ApiComposer.compose_pipeline = _w_comp
        ApiComposer.tune_final_pipeline = _w_tune
    except Exception:
        pass

    try:
        from golem.core.tuning.tuner_interface import BaseTuner
        from fedot.core.optimisers.objective.data_objective_eval import PipelineObjectiveEvaluate

        _orig_gm = BaseTuner.get_metric_value
        _orig_ev = PipelineObjectiveEvaluate.evaluate

        def _tuner_ev(self_ev, *a, **kw):
            try:
                res = _orig_ev(self_ev, *a, **kw)
                if res is not None and getattr(res, "valid", True):
                    hpo_valid[0] += 1
                else:
                    hpo_invalid[0] += 1
                return res
            except Exception:
                hpo_invalid[0] += 1
                raise

        def _w_gm(self, *a, **kw):
            hpo_evals[0] += 1
            prev = PipelineObjectiveEvaluate.evaluate
            PipelineObjectiveEvaluate.evaluate = _tuner_ev
            try:
                return _orig_gm(self, *a, **kw)
            finally:
                PipelineObjectiveEvaluate.evaluate = prev

        BaseTuner.get_metric_value = _w_gm
    except Exception:
        pass

    fedot_kwargs: dict[str, Any] = {
        "problem": "regression" if problem_type == "regression" else "classification",
        "n_jobs": int(req["cpus"]),
        "seed": int(req["seed"]),
        "timeout": float(req["budget_s"]) / 60.0,
        "use_operations_cache": False,
        "use_predictions_cache": False,
    }
    fedot_kwargs.update(req.get("fedot_overrides") or {})

    model = Fedot(**fedot_kwargs)
    t0 = time.monotonic()
    model.fit(features=X_train, target=y_train)
    fit_s = time.monotonic() - t0

    t1 = time.monotonic()
    prediction_classes = None
    if problem_type == "regression":
        preds = np.asarray(model.predict(X_test), dtype=float).reshape(-1)
        predictions = preds.tolist()
    elif problem_type == "binary":
        proba = np.asarray(model.predict_proba(X_test, probs_for_all_classes=True), dtype=float)
        if proba.ndim == 1 or proba.shape == (len(X_test), 1):
            pos = proba.reshape(-1)
        elif proba.shape == (len(X_test), 2):
            pos = proba[:, 1]
        else:
            raise ValueError(f"Unexpected binary proba shape {proba.shape}")
        predictions = np.clip(pos, 0.0, 1.0).tolist()
        prediction_classes = labels.classes_.tolist()
    elif problem_type == "multiclass":
        proba = np.asarray(model.predict_proba(X_test, probs_for_all_classes=True), dtype=float)
        proba = np.clip(proba, 0.0, 1.0)
        row_sums = proba.sum(axis=1, keepdims=True)
        if (row_sums <= 0).any():
            raise ValueError("Zero probability row sum")
        proba = proba / row_sums
        predictions = proba.tolist()
        prediction_classes = labels.classes_.tolist()
    else:
        raise ValueError(f"Unsupported problem_type: {problem_type}")
    predict_s = time.monotonic() - t1

    was_optimised = bool(getattr(getattr(model, "api_composer", None), "was_optimised", False))
    pipeline_str = str(getattr(model, "current_pipeline", None))
    gens = 0
    try:
        hist = getattr(model, "history", None)
        if hist is not None and getattr(hist, "generations", None) is not None:
            gens = max(0, len(hist.generations) - 1)
    except Exception:
        pass

    hook_telemetry: dict[str, Any] = {}
    for obj in (getattr(model, "api_composer", None), model):
        ht = getattr(obj, "hook_telemetry", None)
        if isinstance(ht, dict):
            hook_telemetry.update(ht)

    try:
        if getattr(model, "current_pipeline", None) is not None:
            model.current_pipeline.unfit()
    except Exception:
        pass

    out_payload = {
        "predictions": predictions,
        "prediction_classes": prediction_classes,
        "fit_seconds": round(fit_s, 3),
        "predict_seconds": round(predict_s, 3),
        "was_optimised": was_optimised,
        "generations": gens,
        "pipeline": pipeline_str,
        "stage_times": stage_times,
        "hpo": {
            "hpo_evals": hpo_evals[0],
            "hpo_valid_evals": hpo_valid[0],
            "hpo_invalid_evals": hpo_invalid[0],
        },
        "hook_telemetry": hook_telemetry,
    }
    _atomic_write_json(Path(req["output_json"]), out_payload)
    return 0


def _load_beyondarena_splits(
    *,
    tasks: list[dict[str, Any]],
    cache_dir: Path,
    log_fn: Any,
) -> dict[str, dict[str, Any]]:
    """Materialize and load official BeyondArena Fold-0 Repeat-0 splits."""
    import openml
    import pandas as pd
    import tabarena
    from tabarena.benchmark.task.data_foundry.beyond_arena import (
        get_beyond_arena_collection,
        load_reference_metadata,
        materialize_task,
    )
    from tabarena.benchmark.task.user_task import UserTask

    oml_cache = cache_dir / "openml"
    df_cache = cache_dir / "data_foundry"
    oml_cache.mkdir(parents=True, exist_ok=True)
    df_cache.mkdir(parents=True, exist_ok=True)
    openml.config.set_root_cache_directory(str(oml_cache))
    os.environ["OPENML_CACHE_DIR"] = str(oml_cache)

    collection = get_beyond_arena_collection()
    try:
        df_meta = load_reference_metadata(collection=collection, collection_name="BeyondArena")
    except Exception:
        tb_root = Path(tabarena.__file__).parent
        candidates = [
            tb_root / "benchmark/task/metadata/sources/data/BeyondArena_tasks_metadata.csv",
            tb_root / "legacy/benchmark/task/metadata/sources/data/BeyondArena_tasks_metadata.csv",
        ]
        found = next((p for p in candidates if p.is_file()), None)
        if found is None:
            found = next(tb_root.rglob("BeyondArena_tasks_metadata.csv"), None)
        if found is None:
            raise
        df_meta = pd.read_csv(found)

    splits: dict[str, dict[str, Any]] = {}
    for spec in tasks:
        ds_name = spec["dataset_name"]
        sub = df_meta[(df_meta["dataset_name"] == ds_name) & (df_meta["repeat"] == 0) & (df_meta["fold"] == 0)]
        if sub.empty:
            raise RuntimeError(f"Task {ds_name!r} not found in BeyondArena_tasks_metadata.csv (repeat=0, fold=0)")
        row = sub.iloc[0]
        t0 = time.monotonic()
        local_id = materialize_task(
            collection=collection,
            task_id_str=str(row["task_id_str"]),
            data_foundry_uri=str(row["data_foundry_uri"]),
            cache_dir=str(df_cache),
            verbose=False,
        )
        ut = UserTask.from_task_id_str(local_id)
        tw = ut.load()
        X_train, y_train, X_test, y_test = tw.get_train_test_split(fold=0, repeat=0)
        X_train_clean = _prepare_dataframe_for_fedot(X_train)
        X_test_clean = _prepare_dataframe_for_fedot(X_test)
        splits[ds_name] = {
            "X_train": X_train_clean,
            "y_train": y_train.reset_index(drop=True),
            "X_test": X_test_clean,
            "y_test": y_test.reset_index(drop=True),
            "problem_type": str(spec["problem_type"]),
            "eval_metric": str(spec["eval_metric"]),
            "split_type": str(spec["split_type"]),
            "n_train": int(len(X_train_clean)),
            "n_test": int(len(X_test_clean)),
            "n_features": int(X_train_clean.shape[1]),
        }
        log_fn(
            f"Materialized {ds_name} ({spec['problem_type']}, {spec['split_type']}): "
            f"train={len(X_train_clean)}, test={len(X_test_clean)}, feat={X_train_clean.shape[1]} in {time.monotonic() - t0:.1f}s"
        )
    return splits


def _mirror_file(src: Path, dst_root: Path, rel: Path) -> None:
    if dst_root is None:
        return
    dst = dst_root / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    shutil.copy2(src, tmp)
    tmp.replace(dst)


def cmd_run(args: argparse.Namespace) -> int:
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    host_id: str = args.host_id
    if host_id not in manifest["host_assignments"]:
        raise ValueError(f"Unknown host_id {host_id!r}")
    host_cfg = manifest["host_assignments"][host_id]
    proto = manifest["protocol"]
    tasks: list[dict[str, Any]] = host_cfg["tasks"]

    run_dir: Path = args.run_dir.resolve()
    results_dir = run_dir / "results"
    scratch_dir = run_dir / "scratch"
    cache_dir = run_dir / "cache"
    for d in (run_dir, results_dir, scratch_dir, cache_dir):
        d.mkdir(parents=True, exist_ok=True)
    backup_dir: Path | None = args.backup_dir.resolve() if args.backup_dir else None
    if backup_dir is not None:
        backup_dir.mkdir(parents=True, exist_ok=True)

    log_path = run_dir / "runner.log"

    def log(msg: str) -> None:
        line = f"[{_utc_now()}] {msg}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as lf:
            lf.write(line + "\n")
        if backup_dir is not None:
            try:
                _mirror_file(log_path, backup_dir, Path("runner.log"))
            except Exception:
                pass

    log(f"=== SEALED_MVP_1H START host={host_id} tasks={len(tasks)} slots={args.slots} cpus={args.cpus_per_slot} ===")
    _atomic_write_json(run_dir / "manifest_copy.json", manifest)
    if backup_dir is not None:
        _mirror_file(run_dir / "manifest_copy.json", backup_dir, Path("manifest_copy.json"))

    splits = _load_beyondarena_splits(tasks=tasks, cache_dir=cache_dir, log_fn=log)

    # Interleaved paired queue: (task1, stock), (task1, candidate), (task2, stock), (task2, candidate), ...
    work_items: list[tuple[dict[str, Any], str, Path]] = []
    for spec in tasks:
        work_items.append((spec, "stock", args.stock_root.resolve()))
        work_items.append((spec, "candidate", args.cand_root.resolve()))

    slots_n = int(args.slots)
    cpus_per_slot = int(args.cpus_per_slot)
    avail_cpus = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else list(range(slots_n * cpus_per_slot))
    slot_cpu_sets: list[list[int]] = []
    for s_idx in range(slots_n):
        start = s_idx * cpus_per_slot
        slot_cpu_sets.append(avail_cpus[start : start + cpus_per_slot] if len(avail_cpus) >= start + cpus_per_slot else [])

    import queue
    slot_pool: queue.Queue[int] = queue.Queue()
    for s_idx in range(slots_n):
        slot_pool.put(s_idx)

    def run_one(spec: dict[str, Any], arm: str, fedot_root: Path) -> dict[str, Any]:
        ds_name = spec["dataset_name"]
        res_rel = Path("results") / f"{ds_name}__{arm}__s{proto['seed']}_b{proto['budget_s']}.json"
        res_path = run_dir / res_rel
        if res_path.is_file():
            log(f"[SKIP-DONE] {ds_name}/{arm}")
            return json.loads(res_path.read_text(encoding="utf-8"))

        slot_idx = slot_pool.get()
        try:
            sp = splits[ds_name]
            work_dir = scratch_dir / f"{ds_name}__{arm}__slot{slot_idx}"
            if work_dir.exists():
                shutil.rmtree(work_dir, ignore_errors=True)
            work_dir.mkdir(parents=True, exist_ok=True)

            # Write ONLY X_train, y_train, X_test — NEVER y_test!
            in_pkl = work_dir / "input_no_ytest.pkl"
            with in_pkl.open("wb") as pf:
                pickle.dump({"X_train": sp["X_train"], "y_train": sp["y_train"], "X_test": sp["X_test"]}, pf)

            out_json = work_dir / "worker_out.json"
            req_json = work_dir / "request.json"
            req_payload = {
                "fedot_source": str(fedot_root),
                "input_pkl": str(in_pkl),
                "output_json": str(out_json),
                "work_dir": str(work_dir),
                "problem_type": sp["problem_type"],
                "budget_s": int(proto["budget_s"]),
                "cpus": cpus_per_slot,
                "seed": int(proto["seed"]),
                "cpu_affinity": slot_cpu_sets[slot_idx],
                "fedot_overrides": proto.get("fedot_overrides") or {},
            }
            _atomic_write_json(req_json, req_payload)

            env = dict(os.environ)
            env.update(
                {
                    "OMP_NUM_THREADS": "1",
                    "OPENBLAS_NUM_THREADS": "1",
                    "MKL_NUM_THREADS": "1",
                    "NUMEXPR_NUM_THREADS": "1",
                    "VECLIB_MAXIMUM_THREADS": "1",
                    "PYTHONDONTWRITEBYTECODE": "1",
                    "PYTHONNOUSERSITE": "1",
                }
            )
            stderr_path = work_dir / "worker.stderr.log"
            t0 = time.monotonic()
            timed_out = False
            returncode = -1
            err_msg: str | None = None

            with stderr_path.open("w", encoding="utf-8") as err_f:
                proc = subprocess.Popen(
                    [sys.executable, "-B", str(Path(__file__).resolve()), "--_worker", str(req_json)],
                    stdout=err_f,
                    stderr=subprocess.STDOUT,
                    cwd=str(work_dir),
                    env=env,
                    start_new_session=True,
                )
                try:
                    returncode = proc.wait(timeout=int(proto["hard_wall_s"]))
                except subprocess.TimeoutExpired:
                    timed_out = True
                    try:
                        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                    except Exception:
                        proc.kill()
                    proc.wait(timeout=15)
                    err_msg = f"TimeoutExpired>{proto['hard_wall_s']}s"

            wall_s = round(time.monotonic() - t0, 2)
            worker_data: dict[str, Any] = {}
            metric_val: float | None = None
            dummy_val: float
            higher_is_better: bool

            if not timed_out and returncode == 0 and out_json.is_file():
                try:
                    worker_data = json.loads(out_json.read_text(encoding="utf-8"))
                    metric_val, dummy_val, higher_is_better = _compute_metrics_and_dummy(
                        problem_type=sp["problem_type"],
                        y_train_raw=sp["y_train"],
                        y_test_raw=sp["y_test"],
                        predictions=worker_data.get("predictions"),
                        prediction_classes=worker_data.get("prediction_classes"),
                    )
                except Exception as exc:
                    err_msg = f"ScoringError: {type(exc).__name__}: {exc}"
                    _, dummy_val, higher_is_better = _compute_metrics_and_dummy(
                        problem_type=sp["problem_type"],
                        y_train_raw=sp["y_train"],
                        y_test_raw=sp["y_test"],
                        predictions=None,
                        prediction_classes=None,
                    )
            else:
                if err_msg is None:
                    tail = ""
                    try:
                        tail = stderr_path.read_text(encoding="utf-8", errors="replace")[-1200:]
                    except Exception:
                        pass
                    err_msg = f"WorkerExit({returncode}): {tail}"
                _, dummy_val, higher_is_better = _compute_metrics_and_dummy(
                    problem_type=sp["problem_type"],
                    y_train_raw=sp["y_train"],
                    y_test_raw=sp["y_test"],
                    predictions=None,
                    prediction_classes=None,
                )

            rec = {
                "experiment_id": manifest["experiment_id"],
                "host_id": host_id,
                "hw_label": host_cfg["hw_label"],
                "dataset": ds_name,
                "arm": arm,
                "problem_type": sp["problem_type"],
                "eval_metric": sp["eval_metric"],
                "split_type": sp["split_type"],
                "higher_is_better": higher_is_better,
                "n_train": sp["n_train"],
                "n_test": sp["n_test"],
                "n_features": sp["n_features"],
                "budget_s": int(proto["budget_s"]),
                "seed": int(proto["seed"]),
                "cpus": cpus_per_slot,
                "slot": slot_idx,
                "wall_seconds": wall_s,
                "timed_out": timed_out,
                "returncode": returncode,
                "metric": metric_val,
                "dummy_metric": dummy_val,
                "fit_seconds": worker_data.get("fit_seconds"),
                "predict_seconds": worker_data.get("predict_seconds"),
                "was_optimised": worker_data.get("was_optimised"),
                "generations": worker_data.get("generations"),
                "pipeline": worker_data.get("pipeline"),
                "stage_times": worker_data.get("stage_times"),
                "hpo": worker_data.get("hpo"),
                "hook_telemetry": worker_data.get("hook_telemetry"),
                "error": err_msg,
                "finished_utc": _utc_now(),
            }
            _atomic_write_json(res_path, rec)
            if backup_dir is not None:
                _mirror_file(res_path, backup_dir, res_rel)

            hpo = rec.get("hpo") or {}
            log(
                f"[SLOT {slot_idx}] {ds_name}/{arm} -> metric={metric_val} (dummy={dummy_val:.5f}) "
                f"wall={wall_s}s evo={rec.get('was_optimised')} gens={rec.get('generations')} "
                f"hpo={hpo.get('hpo_valid_evals')}/{(hpo.get('hpo_valid_evals') or 0) + (hpo.get('hpo_invalid_evals') or 0)} "
                f"err={'NONE' if not err_msg else 'ERR'}"
            )
            # Clean heavy work_dir scratch after saving JSON
            shutil.rmtree(work_dir, ignore_errors=True)
            return rec
        finally:
            slot_pool.put(slot_idx)

    with ThreadPoolExecutor(max_workers=slots_n) as pool:
        futs = [pool.submit(run_one, spec, arm, froot) for spec, arm, froot in work_items]
        for fut in as_completed(futs):
            fut.result()

    log(f"=== SEALED_MVP_1H COMPLETED CLEANLY host={host_id} ({len(work_items)} runs) ===")
    return 0


def _rel_gain(stock_v: float, cand_v: float, higher_is_better: bool) -> float:
    denom = max(abs(stock_v), 1e-12)
    return 100.0 * (cand_v - stock_v) / denom if higher_is_better else 100.0 * (stock_v - cand_v) / denom


def _stats(gains: list[float]) -> dict[str, Any]:
    if not gains:
        return {"n": 0, "mean": None, "median": None, "iqm": None, "l1o_min": None}
    sg = sorted(gains)
    n = len(sg)
    k = n // 4
    iqm = sum(sg[k : n - k]) / len(sg[k : n - k]) if n >= 4 else float(statistics.median(sg))
    l1o = min((sum(sg) - x) / (n - 1) for x in sg) if n >= 2 else None
    return {
        "n": n,
        "mean": round(sum(sg) / n, 4),
        "median": round(float(statistics.median(sg)), 4),
        "iqm": round(float(iqm), 4),
        "l1o_min": round(float(l1o), 4) if l1o is not None else None,
    }


def cmd_report(args: argparse.Namespace) -> int:
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    rows: dict[tuple[str, str], dict[str, Any]] = {}
    for rdir in args.results_dirs:
        p = Path(rdir)
        if not p.is_dir():
            continue
        for fp in sorted(p.rglob("*.json")):
            if fp.name in ("manifest_copy.json", "MANIFEST.json"):
                continue
            try:
                d = json.loads(fp.read_text(encoding="utf-8"))
                if "dataset" in d and "arm" in d:
                    rows[(str(d["dataset"]), str(d["arm"]))] = d
            except Exception:
                continue

    lines = [
        f"# Sealed MVP 1h Report (`{manifest['experiment_id']}`)",
        "",
        "Strictly same-hardware paired evaluation (`FEDOT_stock_v1_clean` vs frozen `r2:node-0005`, `3600s`, 8 vCPU, `seed=42`, official BeyondArena Fold 0).",
        "",
    ]
    all_valid_gains: list[float] = []
    all_imputed_gains: list[float] = []
    by_type: dict[str, list[float]] = {"binary": [], "multiclass": [], "regression": []}
    wins = ties = losses = 0
    stock_errs = cand_errs = 0

    for host_id, hcfg in manifest["host_assignments"].items():
        lines.append(f"## {hcfg['hw_label']} (`{host_id}`)")
        lines.append("| Dataset | Type | Split | Stock | r2:node-0005 | Dummy | Δ (valid) | Δ (AMLB imp) |")
        lines.append("|---|---|---|---:|---:|---:|---:|---:|")
        host_valid: list[float] = []
        for spec in hcfg["tasks"]:
            ds = spec["dataset_name"]
            st = rows.get((ds, "stock"))
            ca = rows.get((ds, "candidate"))
            if not st and not ca:
                lines.append(f"| `{ds}` | {spec['problem_type']} | {spec['split_type']} | pending | pending | — | — | — |")
                continue
            sm = st.get("metric") if st else None
            cm = ca.get("metric") if ca else None
            dm = (st or ca or {}).get("dummy_metric")
            hi = bool((st or ca or {}).get("higher_is_better", spec["problem_type"] == "binary"))
            if st and sm is None:
                stock_errs += 1
            if ca and cm is None:
                cand_errs += 1

            s_str = f"{sm:.5f}" if sm is not None else ("ERR" if st else "pending")
            c_str = f"{cm:.5f}" if cm is not None else ("ERR" if ca else "pending")
            d_str = f"{dm:.5f}" if dm is not None else "—"

            dv_str = di_str = "—"
            if sm is not None and cm is not None:
                g = _rel_gain(float(sm), float(cm), hi)
                dv_str = f"{g:+.2f}%"
                host_valid.append(g)
                all_valid_gains.append(g)
                by_type[spec["problem_type"]].append(g)
                if g > 0.05:
                    wins += 1
                elif g < -0.05:
                    losses += 1
                else:
                    ties += 1
            if st and ca and dm is not None:
                sv = float(sm) if sm is not None else float(dm)
                cv = float(cm) if cm is not None else float(dm)
                gi = _rel_gain(sv, cv, hi)
                di_str = f"{gi:+.2f}%"
                all_imputed_gains.append(gi)
            lines.append(f"| `{ds}` | {spec['problem_type']} | {spec['split_type']} | {s_str} | {c_str} | {d_str} | {dv_str} | {di_str} |")
        if host_valid:
            hs = _stats(host_valid)
            lines.append(f"- Host valid pairs: `{hs['n']}/9` · Mean `{hs['mean']:+.2f}%` · Median `{hs['median']:+.2f}%` · IQM `{hs['iqm']:+.2f}%`")
        lines.append("")

    st_v = _stats(all_valid_gains)
    st_i = _stats(all_imputed_gains)
    lines.append("## Pooled Paired Summary (strictly within-host deltas)")
    lines.append(f"- **Completed valid pairs:** `{st_v['n']}/18` (stock errors=`{stock_errs}`, candidate errors=`{cand_errs}`)")
    if st_v["n"]:
        lines.append(f"- **Valid-only:** Mean `{st_v['mean']:+.2f}%` · Median `{st_v['median']:+.2f}%` · IQM `{st_v['iqm']:+.2f}%` · L1O min `{st_v['l1o_min']}` · W/T/L `{wins}/{ties}/{losses}`")
    if st_i["n"]:
        lines.append(f"- **AMLB dummy-imputed:** Mean `{st_i['mean']:+.2f}%` · Median `{st_i['median']:+.2f}%` · IQM `{st_i['iqm']:+.2f}%`")
    for ptype in ("binary", "multiclass", "regression"):
        if by_type[ptype]:
            ts = _stats(by_type[ptype])
            lines.append(f"- **`{ptype}` (`{ts['n']}/6`):** Mean `{ts['mean']:+.2f}%` · Median `{ts['median']:+.2f}%`")

    md = "\n".join(lines) + "\n"
    if args.md_out:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(md, encoding="utf-8")
    print(md)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--_worker", type=Path, default=None, help=argparse.SUPPRESS)
    sub = parser.add_subparsers(dest="cmd")

    p_run = sub.add_parser("run")
    p_run.add_argument("--host-id", required=True)
    p_run.add_argument("--manifest", type=Path, required=True)
    p_run.add_argument("--stock-root", type=Path, required=True)
    p_run.add_argument("--cand-root", type=Path, required=True)
    p_run.add_argument("--run-dir", type=Path, required=True)
    p_run.add_argument("--backup-dir", type=Path, default=None)
    p_run.add_argument("--slots", type=int, default=4)
    p_run.add_argument("--cpus-per-slot", type=int, default=8)
    p_run.set_defaults(func=cmd_run)

    p_rep = sub.add_parser("report")
    p_rep.add_argument("--manifest", type=Path, required=True)
    p_rep.add_argument("--results-dirs", type=Path, nargs="+", required=True)
    p_rep.add_argument("--md-out", type=Path, default=None)
    p_rep.set_defaults(func=cmd_report)

    args = parser.parse_args()
    if args._worker is not None:
        return _worker_main(args._worker)
    if not hasattr(args, "func"):
        parser.print_help()
        return 2
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
