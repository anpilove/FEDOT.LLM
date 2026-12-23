"""Automatic Phase 1 X-ray Stock FEDOT Profiler (runs without spending LLM tokens)."""
import json
from pathlib import Path
import tempfile
from typing import Any

from fedotllm.evolve_bench.metrics import score as score_predictions
from .dev_suite import dev_suite_fingerprint, generate_task
from .evaluator import CACHE_SCHEMA_VERSION, DevEvaluator, _atomic_write_json

_PROFILER_SCRIPT = r'''
import cProfile, json, os, pstats, sys, threading, time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

def _payload_to_df(payload):
    series_map = {}
    for col in payload["columns"]:
        vals = payload["data"][col]
        if payload["dtypes"][col] == "str":
            series_map[col] = pd.Series([np.nan if v is None else str(v) for v in vals], dtype=object)
        else:
            series_map[col] = pd.Series([np.nan if v is None else float(v) for v in vals], dtype="float64")
    return pd.DataFrame(series_map)

req = json.loads(Path(sys.argv[1]).read_text())
from fedot.api.api_utils.api_composer import ApiComposer
from fedot.api.main import Fedot

stage_times = {}
orig_init = ApiComposer.propose_and_fit_initial_assumption
orig_comp = ApiComposer.compose_pipeline
orig_tune = ApiComposer.tune_final_pipeline

def wrap_init(self, *a, **kw):
    t = time.monotonic()
    out = orig_init(self, *a, **kw)
    stage_times["initial_assumption_s"] = round(time.monotonic() - t, 3)
    return out

def wrap_comp(self, *a, **kw):
    t = time.monotonic()
    out = orig_comp(self, *a, **kw)
    stage_times["composing_s"] = round(time.monotonic() - t, 3)
    return out

def wrap_tune(self, *a, **kw):
    t = time.monotonic()
    out = orig_tune(self, *a, **kw)
    stage_times["tuning_s"] = round(time.monotonic() - t, 3)
    return out

ApiComposer.propose_and_fit_initial_assumption = wrap_init
ApiComposer.compose_pipeline = wrap_comp
ApiComposer.tune_final_pipeline = wrap_tune

# Count HPO objective evaluations and capture real tuner exceptions safely.
# IMPORTANT: Do NOT monkey-patch PipelineObjectiveEvaluate globally during GPComposer,
# because loky/cloudpickle serializes PipelineObjectiveEvaluate to child worker processes.
# Wrapping transiently inside main-process BaseTuner.get_metric_value is 100% loky-safe.
hpo_evals = [0]
tuner_stats = {"total": 0, "valid": 0, "invalid": 0, "errors": {}}
composer_stats = {"total": 0, "valid": 0, "invalid": 0, "errors": {}}
swallowed_exceptions = []

try:
    from golem.core.tuning.tuner_interface import BaseTuner
    from fedot.core.optimisers.objective.data_objective_eval import PipelineObjectiveEvaluate

    _orig_tuner_metric = BaseTuner.get_metric_value
    _orig_prepare_graph = PipelineObjectiveEvaluate.prepare_graph
    _orig_eval = PipelineObjectiveEvaluate.evaluate

    def _record_tuner_err(exc):
        first_line = str(exc).splitlines()[0][:140] if str(exc) else ""
        msg = f"{type(exc).__name__}: {first_line}" if first_line else type(exc).__name__
        tuner_stats["errors"][msg] = tuner_stats["errors"].get(msg, 0) + 1
        return msg

    def _tuner_prepare_graph(self_ev, *a, **kw):
        try:
            return _orig_prepare_graph(self_ev, *a, **kw)
        except Exception as exc:
            msg = _record_tuner_err(exc)
            swallowed_exceptions.append("tuner:" + msg)
            raise

    def _tuner_eval(self_ev, *a, **kw):
        tuner_stats["total"] += 1
        try:
            res = _orig_eval(self_ev, *a, **kw)
            if res is not None and getattr(res, "valid", True):
                tuner_stats["valid"] += 1
            else:
                tuner_stats["invalid"] += 1
                swallowed_exceptions.append("tuner:InvalidFitnessReturned")
            return res
        except Exception as exc:
            tuner_stats["invalid"] += 1
            msg = _record_tuner_err(exc)
            swallowed_exceptions.append("tuner:" + msg)
            raise

    def _wrap_tuner_metric(self, *a, **kw):
        hpo_evals[0] += 1
        prev_prep = PipelineObjectiveEvaluate.prepare_graph
        prev_eval = PipelineObjectiveEvaluate.evaluate
        PipelineObjectiveEvaluate.prepare_graph = _tuner_prepare_graph
        PipelineObjectiveEvaluate.evaluate = _tuner_eval
        try:
            return _orig_tuner_metric(self, *a, **kw)
        finally:
            PipelineObjectiveEvaluate.prepare_graph = prev_prep
            PipelineObjectiveEvaluate.evaluate = prev_eval

    BaseTuner.get_metric_value = _wrap_tuner_metric
except Exception:
    pass

# Lightweight OS thread & child-process sampler during fit()
peak_threads = 1
peak_child_procs = 0
stop_sampling = threading.Event()

def _sample_concurrency():
    global peak_threads, peak_child_procs
    try:
        import psutil
        me = psutil.Process(os.getpid())
    except Exception:
        me = None
    while not stop_sampling.is_set():
        try:
            if me is not None:
                children = me.children(recursive=True)
                n_procs = len(children)
                n_threads = me.num_threads() + sum(c.num_threads() for c in children)
            else:
                n_procs = 0
                n_threads = len(os.listdir("/proc/self/task")) if os.path.isdir("/proc/self/task") else threading.active_count()
            if n_procs > peak_child_procs:
                peak_child_procs = n_procs
            if n_threads > peak_threads:
                peak_threads = n_threads
        except Exception:
            pass
        stop_sampling.wait(0.25)

task = req["task"]
X_train = _payload_to_df(req["train_x"])
X_test = _payload_to_df(req["test_x"])
y_train_raw = np.asarray(req["train_y"])
labels = None
if task != "regression":
    labels = LabelEncoder().fit(y_train_raw)
    y_train = labels.transform(y_train_raw)
else:
    y_train = y_train_raw.astype(float)

model = Fedot(
    problem="regression" if task == "regression" else "classification",
    n_jobs=int(req["cpus"]),
    seed=int(req["seed"]),
    timeout=float(req["time_limit"]) / 60.0,
)

sampler = threading.Thread(target=_sample_concurrency, daemon=True)
sampler.start()
prof = cProfile.Profile()
t0 = time.monotonic()
prof.enable()
try:
    model.fit(features=X_train, target=y_train)
finally:
    prof.disable()
    stop_sampling.set()
    sampler.join(timeout=1.0)
total_fit_s = round(time.monotonic() - t0, 3)

t1 = time.monotonic()
prediction_classes = None
if task == "regression":
    predictions = np.asarray(model.predict(X_test), dtype=float).reshape(-1).tolist()
elif task == "binary":
    proba = np.asarray(model.predict_proba(X_test, probs_for_all_classes=True), dtype=float)
    pos = proba[:, 1] if (proba.ndim == 2 and proba.shape[1] == 2) else proba.reshape(-1)
    predictions = np.clip(pos, 0.0, 1.0).tolist()
    prediction_classes = labels.classes_.tolist()
else:
    proba = np.asarray(model.predict_proba(X_test, probs_for_all_classes=True), dtype=float)
    proba = np.clip(proba, 0.0, 1.0)
    proba = proba / np.maximum(proba.sum(axis=1, keepdims=True), 1e-12)
    predictions = proba.tolist()
    prediction_classes = labels.classes_.tolist()
predict_s = round(time.monotonic() - t1, 3)

import importlib.util as _ilu
_t_spec = _ilu.spec_from_file_location("_evolve_prof_telemetry", sys.argv[3])
_t_mod = _ilu.module_from_spec(_t_spec)
_t_spec.loader.exec_module(_t_mod)
_tel = _t_mod.extract_model_telemetry(
    model,
    stage_times=stage_times,
    hpo_evals=hpo_evals[0],
    hpo_valid_evals=tuner_stats["valid"],
    hpo_invalid_evals=tuner_stats["invalid"],
    total_fit_s=total_fit_s,
    predict_s=predict_s,
)
evo = _tel["evolution"]
hpo = _tel["hpo"]

stats = pstats.Stats(prof)
hotspots = []
for (filename, lineno, funcname), (cc, nc, tt, ct, callers) in sorted(
    stats.stats.items(), key=lambda kv: kv[1][3], reverse=True
):
    norm = filename.replace("\\", "/")
    if "/fedot/" in norm or "/golem/" in norm:
        if "/fedot/" in norm:
            short = "fedot/" + norm.split("/fedot/", 1)[-1]
        else:
            short = "golem/" + norm.split("/golem/", 1)[-1]
        hotspots.append({
            "location": f"{short}:{lineno}:{funcname}",
            "cumtime_s": round(ct, 3),
            "tottime_s": round(tt, 3),
            "calls": nc,
        })
        if len(hotspots) >= 12:
            break

unique_exc = []
for e in swallowed_exceptions:
    if e not in unique_exc:
        unique_exc.append(e)
    if len(unique_exc) >= 5:
        break

def _summarize_bucket(b):
    top_errs = [
        f"{msg} (x{cnt})"
        for msg, cnt in sorted(b["errors"].items(), key=lambda kv: kv[1], reverse=True)[:5]
    ]
    return {
        "total": b["total"],
        "valid": b["valid"],
        "invalid": b["invalid"],
        "top_errors": top_errs,
    }

out = {
    "stage_times": _tel["stage_times"],
    "concurrency": {"peak_threads": peak_threads, "peak_child_procs": peak_child_procs},
    "swallowed_exceptions_count": len(swallowed_exceptions),
    "swallowed_exceptions_sample": unique_exc,
    "composer_evals": _summarize_bucket(composer_stats),
    "tuner_evals": _summarize_bucket(tuner_stats),
    "evolution": evo,
    "hpo": hpo,
    "final_pipeline": str(getattr(model, "current_pipeline", None))[:400],
    "hotspots": hotspots,
    "predictions": predictions,
    "prediction_classes": prediction_classes,
}
Path(sys.argv[2]).write_text(json.dumps(out))
print("PROFILE_DONE")
'''


def _profile_single_task(
    evaluator: DevEvaluator,
    task_name: str,
    time_limit: int,
) -> dict[str, Any]:
    task_data = generate_task(
        task_name,
        dataset_dir=evaluator.dataset_dir,
        max_rows_override=evaluator.max_rows_override,
    )
    telemetry_path = Path(__file__).with_name("telemetry.py").resolve(strict=True)
    with tempfile.TemporaryDirectory(prefix="evolve_prof_task_") as tmp:
        work = Path(tmp)
        req_path = work / "req.json"
        out_path = work / "out.json"
        req_path.write_text(
            json.dumps(
                {
                    "task": task_data["task"],
                    "train_x": task_data["train_x"],
                    "train_y": task_data["train_y"],
                    "test_x": task_data["test_x"],
                    "time_limit": time_limit,
                    "cpus": evaluator.cpus,
                    "seed": evaluator.seed,
                }
            ),
            encoding="utf-8",
        )
        wrapper = (
            f"import sys\nsys.argv = ['prof.py', {str(req_path)!r}, {str(out_path)!r}, {str(telemetry_path)!r}]\n"
            + _PROFILER_SCRIPT
        )
        res = evaluator.run_python(
            wrapper,
            evaluator.stock_root,
            timeout=max(time_limit + 90, int(time_limit * 2.5) + 45),
        )
        if res["status"] != "ok" or res["returncode"] != 0 or not out_path.is_file():
            return {
                "name": task_name,
                "task": task_data["task"],
                "error": res.get("stderr") or res.get("stdout") or res.get("status"),
            }
        raw = json.loads(out_path.read_text(encoding="utf-8"))
        metric_val = score_predictions(
            task_data["task"],
            task_data["test_y"],
            raw["predictions"],
            classes=task_data["classes"],
            prediction_classes=raw.get("prediction_classes"),
        )
        return {
            "name": task_name,
            "task": task_data["task"],
            "metric_name": task_data["metric_name"],
            "metric": round(float(metric_val), 6) if metric_val is not None else None,
            "n_train": task_data["n_train"],
            "n_test": task_data["n_test"],
            "n_features": task_data["n_features"],
            "time_limit": time_limit,
            "stage_times": raw["stage_times"],
            "concurrency": raw.get("concurrency", {}),
            "swallowed_exceptions_count": raw.get("swallowed_exceptions_count", 0),
            "swallowed_exceptions_sample": raw.get("swallowed_exceptions_sample", []),
            "composer_evals": raw.get("composer_evals", {}),
            "tuner_evals": raw.get("tuner_evals", {}),
            "evolution": raw["evolution"],
            "hpo": raw.get("hpo", {}),
            "final_pipeline": raw["final_pipeline"],
            "hotspots": raw["hotspots"],
        }


def is_valid_profile_cache(
    payload: Any,
    *,
    expected_suite: str,
    expected_cpus: int,
    expected_seconds: int,
    expected_seed: int,
    expected_stock_fp: str,
    expected_suite_fp: str,
) -> bool:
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
        or int(payload.get("cpus", -1)) != int(expected_cpus)
        or int(payload.get("profile_seconds", -1)) != int(expected_seconds)
        or int(payload.get("seed", -1)) != int(expected_seed)
    ):
        return False
    return isinstance(payload.get("tasks"), list)


def profile_stock(
    evaluator: DevEvaluator,
    *,
    profile_seconds: int | None = None,
    task_names: list[str] | None = None,
    force_refresh: bool = False,
) -> dict[str, Any]:
    """Run (or load validated cached) Phase 1 X-ray empirical profile of stock FEDOT."""
    sec = int(profile_seconds if profile_seconds is not None else evaluator.full_seconds)
    if task_names is None:
        if evaluator.suite == "openml":
            task_names = ["spambase", "cmc", "abalone"]
        elif evaluator.suite == "openml_v2":
            task_names = ["jasmine", "steel-plates-fault", "socmob"]
        elif evaluator.suite == "domain":
            from .dev_suite import list_tasks
            task_names = list_tasks("fast", suite="domain", dataset_dir=evaluator.dataset_dir)[:3]
        else:
            task_names = ["binary_mixed", "multiclass_mixed", "regression_nonlinear"]
    suite_fp = dev_suite_fingerprint(
        evaluator.suite,
        "full",
        max_rows_override=evaluator.max_rows_override,
        dataset_dir=evaluator.dataset_dir,
    )
    cache_path = (
        evaluator.run_dir
        / f"stock_profile_v{CACHE_SCHEMA_VERSION}_{evaluator.suite}_cpu{evaluator.cpus}_{sec}s_{suite_fp[:8]}.json"
    )
    if evaluator.use_cache and not force_refresh and cache_path.is_file():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if is_valid_profile_cache(
                cached,
                expected_suite=evaluator.suite,
                expected_cpus=evaluator.cpus,
                expected_seconds=sec,
                expected_seed=evaluator.seed,
                expected_stock_fp=evaluator.stock_fingerprint,
                expected_suite_fp=suite_fp,
            ):
                return cached
        except Exception:
            pass

    tasks = [_profile_single_task(evaluator, name, sec) for name in task_names]
    profile = {
        "cache_schema_version": CACHE_SCHEMA_VERSION,
        "stock_fingerprint": evaluator.stock_fingerprint,
        "suite_fingerprint": suite_fp,
        "suite": evaluator.suite,
        "cpus": evaluator.cpus,
        "seed": evaluator.seed,
        "profile_seconds": sec,
        "tasks": tasks,
    }
    _atomic_write_json(cache_path, profile)
    return profile


def render_profile_report(profile: dict[str, Any], *, anonymize: bool = True) -> str:
    """Render compact X-ray stock FEDOT profile for LLM prompts."""
    lines = [
        f"## Phase 1 X-Ray Profile of Stock FEDOT (suite={profile['suite']}, cpus={profile['cpus']}, limit={profile['profile_seconds']}s)"
    ]
    type_counts: dict[str, int] = {}
    for t in profile.get("tasks", []):
        task_type = t.get("task", "unknown")
        type_counts[task_type] = type_counts.get(task_type, 0) + 1
        label = f"dev_{task_type}_{type_counts[task_type]}" if anonymize else t["name"]
        if t.get("error"):
            lines.append(f"- **{label}**: profiler error: {str(t['error'])[:300]}")
            continue
        st = t["stage_times"]
        ev = t["evolution"]
        hpo = t.get("hpo") or {}
        conc = t.get("concurrency", {})
        lines.append(
            f"### {label} ({task_type}, ~{t['n_train']}x{t['n_features']} -> holdout {t['metric_name']}={t['metric']})"
        )
        lines.append(
            f"- Stage wall times: init_assumption={st.get('initial_assumption_s')}s, "
            f"composing={st.get('composing_s')}s, tuning={st.get('tuning_s')}s, "
            f"total_fit={st.get('total_fit_s')}s, predict={st.get('predict_s')}s (budget={t['time_limit']}s)"
        )
        lines.append(
            f"- Preset & Evolution: preset={ev.get('selected_preset')}, "
            f"was_optimised={ev.get('was_optimised')}, evolution_actually_ran={ev.get('evolution_actually_ran')}, "
            f"generations_total={ev.get('generations_total', ev.get('generations_count', 0))}, "
            f"generations_after_initial={ev.get('generations_after_initial', 0)}, "
            f"valid_offspring={ev.get('valid_offspring_count', 0)} "
            f"(novel={ev.get('novel_valid_offspring_count', 0)}), "
            f"unique_pipelines={ev.get('unique_pipelines')}, "
            f"internal_cv_fitness={ev.get('internal_cv_fitness')}"
        )
        tuner_ev = t.get("tuner_evals") or {}
        comp_ev = t.get("composer_evals") or {}
        tuner_summary = ""
        if tuner_ev.get("total"):
            tuner_summary = f", tuner_evals={tuner_ev.get('valid', 0)}/{tuner_ev.get('total', 0)} valid"
            if tuner_ev.get("top_errors"):
                tuner_summary += f", top_tuner_errors={tuner_ev['top_errors'][:2]}"
        lines.append(
            f"- HPO: hpo_ran={hpo.get('hpo_ran', ev.get('was_tuned'))}, "
            f"was_tuned={ev.get('was_tuned')}, tuning_s={hpo.get('tuning_s', st.get('tuning_s'))}, "
            f"hpo_evals={hpo.get('hpo_evals', 0)}{tuner_summary}"
        )
        comp_err_str = (
            f", top_composer_errors={comp_ev['top_errors'][:2]}"
            if comp_ev.get("top_errors")
            else ""
        )
        lines.append(
            f"- Concurrency & Exceptions: peak_threads={conc.get('peak_threads')}, "
            f"peak_child_procs={conc.get('peak_child_procs')}, "
            f"swallowed_exceptions={t.get('swallowed_exceptions_count', 0)}{comp_err_str}"
            + (
                f" (sample: {t['swallowed_exceptions_sample'][:2]})"
                if (not comp_err_str and not tuner_ev.get("top_errors") and t.get("swallowed_exceptions_sample"))
                else ""
            )
        )
        lines.append(f"- Final pipeline: `{t['final_pipeline']}`")
        if ev.get("top_pipelines"):
            top_str = "; ".join(
                f"({p['fitness']}: {p['pipeline'][:90]})" for p in ev["top_pipelines"][:3]
            )
            lines.append(f"- Top OptHistory candidates: {top_str}")
        if t.get("hotspots"):
            hot_str = ", ".join(
                f"{h['location']} ({h['cumtime_s']}s)" for h in t["hotspots"][:6]
            )
            lines.append(f"- Top cumtime hotspots: {hot_str}")
    return "\n".join(lines)
