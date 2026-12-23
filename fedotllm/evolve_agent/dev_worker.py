"""Isolated FEDOT DEV worker subprocess.

Reserves stdout fd 1 strictly for the final JSON payload and redirects all
Python/C stdout to stderr so FEDOT/Golem logs never corrupt structured output.
"""
import importlib.util
import json
import os
from pathlib import Path
import sys
import time


def _default_golem_data_dir() -> str:
    return os.environ.get("GOLEM_DATA_DIR") or str(Path.cwd() / "GOLEM_CACHE")


def _default_fedot_data_dir() -> str:
    return os.environ.get("FEDOT_DATA_DIR") or str(Path.cwd() / "FEDOT_CACHE")


def _load_telemetry_module():
    path = Path(__file__).with_name("telemetry.py")
    spec = importlib.util.spec_from_file_location("_evolve_worker_telemetry", str(path))
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _payload_to_df(payload):
    import numpy as np
    import pandas as pd

    series_map = {}
    for col in payload["columns"]:
        vals = payload["data"][col]
        col_type = payload["dtypes"][col]
        if col_type == "obj_none":
            series_map[col] = pd.Series(
                [None if v is None else str(v) for v in vals], dtype=object
            )
        elif col_type == "str":
            series_map[col] = pd.Series(
                [np.nan if v is None else str(v) for v in vals], dtype=object
            )
        else:
            series_map[col] = pd.Series(
                [np.nan if v is None else float(v) for v in vals], dtype="float64"
            )
    return pd.DataFrame(series_map)


def main():
    result_fd = os.dup(1)
    os.set_inheritable(result_fd, False)
    os.dup2(2, 1)
    sys.stdout = sys.stderr

    request = json.loads(Path(sys.argv[1]).read_text())
    fedot_source = Path(request["fedot_source"]).resolve()
    if str(fedot_source) not in sys.path:
        sys.path.insert(0, str(fedot_source))

    import numpy as np
    from sklearn.preprocessing import LabelEncoder

    import golem.core.paths as golem_paths
    golem_dir = Path(os.environ.get("GOLEM_DATA_DIR") or (Path.cwd() / "GOLEM_CACHE"))
    golem_dir.mkdir(parents=True, exist_ok=True)
    os.environ["GOLEM_DATA_DIR"] = str(golem_dir)
    golem_paths.default_data_dir = _default_golem_data_dir

    import fedot.core.utils as fedot_utils
    fedot_dir = Path(os.environ.get("FEDOT_DATA_DIR") or (Path.cwd() / "FEDOT_CACHE"))
    fedot_dir.mkdir(parents=True, exist_ok=True)
    os.environ["FEDOT_DATA_DIR"] = str(fedot_dir)
    fedot_utils.default_fedot_data_dir = _default_fedot_data_dir

    from fedot.api import main as fedot_main
    from fedot.api.main import Fedot

    if not Path(fedot_main.__file__).resolve().is_relative_to(fedot_source):
        raise RuntimeError(
            f"FEDOT imported from {fedot_main.__file__}, expected inside {fedot_source}"
        )

    task = request["task"]
    X_train_df = _payload_to_df(request["train_x"])
    X_test_df = _payload_to_df(request["test_x"])
    if request.get("input_format") == "numpy":
        X_train = X_train_df.to_numpy(dtype=float)
        X_test = X_test_df.to_numpy(dtype=float)
    else:
        X_train = X_train_df
        X_test = X_test_df
    y_train_raw = np.asarray(request["train_y"])

    labels = None
    if task != "regression":
        labels = LabelEncoder().fit(y_train_raw)
        y_train = labels.transform(y_train_raw)
    else:
        y_train = y_train_raw.astype(float)

    problem = "regression" if task == "regression" else "classification"
    time_limit = float(request["time_limit"])
    cpus = int(request["cpus"])
    seed = int(request["seed"])
    fedot_overrides = dict(request.get("fedot_overrides") or {})

    # Non-invasive runtime instrumentation for stage timings and HPO evaluation validity.
    # NOTE: Never leave closures on PipelineObjectiveEvaluate during GPComposer (loky pickles it!).
    # Only wrap PipelineObjectiveEvaluate transiently inside main-process BaseTuner.get_metric_value.
    stage_times: dict = {}
    hpo_evals = [0]
    hpo_valid_evals = [0]
    hpo_invalid_evals = [0]
    hpo_error_counts: dict[str, int] = {}
    try:
        from fedot.api.api_utils.api_composer import ApiComposer

        _orig_init = ApiComposer.propose_and_fit_initial_assumption
        _orig_comp = ApiComposer.compose_pipeline
        _orig_tune = ApiComposer.tune_final_pipeline

        def _wrap_init(self, *a, **kw):
            t_s = time.monotonic()
            out = _orig_init(self, *a, **kw)
            stage_times["initial_assumption_s"] = round(time.monotonic() - t_s, 3)
            return out

        def _wrap_comp(self, *a, **kw):
            t_s = time.monotonic()
            out = _orig_comp(self, *a, **kw)
            stage_times["composing_s"] = round(time.monotonic() - t_s, 3)
            return out

        def _wrap_tune(self, *a, **kw):
            t_s = time.monotonic()
            out = _orig_tune(self, *a, **kw)
            stage_times["tuning_s"] = round(time.monotonic() - t_s, 3)
            return out

        ApiComposer.propose_and_fit_initial_assumption = _wrap_init
        ApiComposer.compose_pipeline = _wrap_comp
        ApiComposer.tune_final_pipeline = _wrap_tune
    except Exception:
        pass

    try:
        from golem.core.tuning.tuner_interface import BaseTuner
        from fedot.core.optimisers.objective.data_objective_eval import PipelineObjectiveEvaluate

        _orig_get_metric = BaseTuner.get_metric_value
        _orig_poe_eval = PipelineObjectiveEvaluate.evaluate

        def _tuner_poe_eval(self_ev, *a, **kw):
            try:
                res = _orig_poe_eval(self_ev, *a, **kw)
                if res is not None and getattr(res, "valid", True):
                    hpo_valid_evals[0] += 1
                else:
                    hpo_invalid_evals[0] += 1
                    hpo_error_counts["invalid_fitness"] = hpo_error_counts.get("invalid_fitness", 0) + 1
                return res
            except Exception as exc:
                hpo_invalid_evals[0] += 1
                key = f"{type(exc).__name__}: {str(exc)[:140]}"
                hpo_error_counts[key] = hpo_error_counts.get(key, 0) + 1
                raise

        def _wrap_get_metric(self, *a, **kw):
            hpo_evals[0] += 1
            prev_eval = PipelineObjectiveEvaluate.evaluate
            PipelineObjectiveEvaluate.evaluate = _tuner_poe_eval
            try:
                return _orig_get_metric(self, *a, **kw)
            finally:
                PipelineObjectiveEvaluate.evaluate = prev_eval

        BaseTuner.get_metric_value = _wrap_get_metric
    except Exception:
        pass

    fedot_kwargs = {
        "problem": problem,
        "n_jobs": cpus,
        "seed": seed,
        "timeout": time_limit / 60.0,
        # Disable SQLite operation/prediction caches by default identically for
        # stock and candidates so parallel 1h runs never exhaust worker SSDs.
        "use_operations_cache": False,
        "use_predictions_cache": False,
    }
    fedot_kwargs.update(fedot_overrides)
    model = Fedot(**fedot_kwargs)

    t0 = time.monotonic()
    model.fit(features=X_train, target=y_train)
    fit_seconds = time.monotonic() - t0

    t1 = time.monotonic()
    prediction_classes = None
    if task == "regression":
        preds = np.asarray(model.predict(X_test), dtype=float).reshape(-1)
        if preds.shape != (len(X_test),) or not np.isfinite(preds).all():
            raise ValueError(f"Invalid regression prediction shape/values: {preds.shape}")
        predictions = preds.tolist()
    elif task == "binary":
        proba = np.asarray(
            model.predict_proba(X_test, probs_for_all_classes=True), dtype=float
        )
        if proba.ndim == 1 or proba.shape == (len(X_test), 1):
            pos = proba.reshape(-1)
        elif proba.shape == (len(X_test), 2):
            pos = proba[:, 1]
        else:
            raise ValueError(f"Unexpected binary probability shape: {proba.shape}")
        if pos.shape != (len(X_test),) or not np.isfinite(pos).all():
            raise ValueError("Invalid binary probability values")
        pos = np.clip(pos, 0.0, 1.0)
        predictions = pos.tolist()
        prediction_classes = labels.classes_.tolist()
    elif task == "multiclass":
        proba = np.asarray(
            model.predict_proba(X_test, probs_for_all_classes=True), dtype=float
        )
        n_classes = len(labels.classes_)
        if proba.shape != (len(X_test), n_classes):
            raise ValueError(
                f"Unexpected multiclass probability shape {proba.shape}, expected ({len(X_test)}, {n_classes})"
            )
        if not np.isfinite(proba).all():
            raise ValueError("Multiclass probabilities contain non-finite values")
        proba = np.clip(proba, 0.0, 1.0)
        row_sums = proba.sum(axis=1, keepdims=True)
        if (row_sums <= 0).any():
            raise ValueError("Multiclass probability row sum is zero")
        proba = proba / row_sums
        predictions = proba.tolist()
        prediction_classes = labels.classes_.tolist()
    else:
        raise ValueError(f"Unsupported task type: {task!r}")
    predict_seconds = time.monotonic() - t1

    was_optimised = bool(getattr(getattr(model, "api_composer", None), "was_optimised", False))
    pipeline_str = str(getattr(model, "current_pipeline", None))
    hook_telemetry: dict = {}
    for obj in (getattr(model, "api_composer", None), model):
        ht = getattr(obj, "hook_telemetry", None)
        if isinstance(ht, dict):
            hook_telemetry.update(ht)
    try:
        from fedot.core.operations.evaluation.operation_implementations.models.boostings_implementations import (
            FedotCatBoostImplementation,
        )
        cb_hook = getattr(FedotCatBoostImplementation, "_hook_telemetry", None)
        if isinstance(cb_hook, dict) and cb_hook:
            hook_telemetry["catboost"] = dict(cb_hook)
    except Exception:
        pass
    hpo_error_samples = [
        {"error": k, "count": v}
        for k, v in sorted(hpo_error_counts.items(), key=lambda kv: kv[1], reverse=True)[:5]
    ]
    telemetry_mod = _load_telemetry_module()
    if telemetry_mod is not None:
        telemetry = telemetry_mod.extract_model_telemetry(
            model,
            stage_times=stage_times,
            hpo_evals=hpo_evals[0],
            hpo_valid_evals=hpo_valid_evals[0],
            hpo_invalid_evals=hpo_invalid_evals[0],
            hpo_error_samples=hpo_error_samples,
            hook_telemetry=hook_telemetry,
            total_fit_s=fit_seconds,
            predict_s=predict_seconds,
        )
    else:
        telemetry = {
            "stage_times": stage_times,
            "evolution": {"was_optimised": was_optimised},
            "hpo": {"hpo_error_samples": hpo_error_samples} if hpo_error_samples else {},
            "hook_telemetry": hook_telemetry,
        }

    if getattr(model, "current_pipeline", None) is not None:
        if request.get("verify_lifecycle"):
            model.current_pipeline.unfit()
        else:
            try:
                model.current_pipeline.unfit()
            except Exception:
                pass

    result = {
        "predictions": predictions,
        "prediction_classes": prediction_classes,
        "row_ids": request["row_ids"],
        "fit_seconds": fit_seconds,
        "predict_seconds": predict_seconds,
        "was_optimised": was_optimised,
        "pipeline": pipeline_str,
        "stage_times": telemetry["stage_times"],
        "evolution": telemetry["evolution"],
        "hpo": telemetry["hpo"],
        "hook_telemetry": telemetry.get("hook_telemetry") or hook_telemetry,
    }
    with os.fdopen(result_fd, "w") as stream:
        json.dump(result, stream, allow_nan=False)


if __name__ == "__main__":
    main()
