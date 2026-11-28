"""Acceptance uses the actual queue and worker protocol, with isolated small data."""

import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest


def test_smoke_data_is_small_repeatable_and_separate_from_quality_registry():
    from fedotllm.agents.evolve.evaluation.smoke_data import (
        load_smoke_fold,
        smoke_registry,
    )
    from fedotllm.agents.evolve.evaluation.quality_registry import (
        get_dataset,
        load_quality_registry,
    )
    from fedotllm.agents.evolve.evaluation.quality_registry import job_spec

    registry = smoke_registry()
    assert registry.timeout_seconds == 180
    assert registry.watchdog_seconds == 600
    assert registry.n_jobs_per_job == 4
    assert not registry.with_tuning
    assert dict(registry.composer_options) == {"pop_size": 4, "num_of_generations": 2}
    assert {row.problem for row in registry.datasets} == {
        "classification",
        "regression",
        "ts_forecasting",
    }
    for dataset in registry.datasets:
        assert job_spec(dataset, registry=registry)["composer_options"] == {
            "pop_size": 4,
            "num_of_generations": 2,
        }
        first = load_smoke_fold(dataset)
        second = load_smoke_fold(dataset)
        assert 0 < first["n_train"] <= 128
        assert 0 < first["n_test"] <= 32
        np.testing.assert_array_equal(first["X_train"], second["X_train"])
        np.testing.assert_array_equal(first["y_test"], second["y_test"])
        with pytest.raises(KeyError):
            get_dataset(dataset.task_id, load_quality_registry())
    full = load_quality_registry()
    assert full.timeout_seconds == 5400
    assert full.fedot_search_budget_seconds == 4500
    assert full.watchdog_seconds == 10800
    assert len(full.datasets) == 40


@pytest.mark.parametrize("value", [True, 2.5, "4"])
def test_quality_registry_rejects_coerced_composer_option_values(monkeypatch, value):
    from fedotllm.agents.evolve.evaluation import quality_registry

    raw = quality_registry._load_raw()
    raw["composer_options"] = {"pop_size": value}
    monkeypatch.setattr(quality_registry, "_load_raw", lambda: raw)

    with pytest.raises(ValueError, match="composer_options"):
        quality_registry.load_quality_registry()


@pytest.mark.parametrize("value", [[], "", 0, None])
def test_quality_registry_rejects_falsey_non_object_composer_options(
    monkeypatch, value
):
    from fedotllm.agents.evolve.evaluation import quality_registry

    raw = quality_registry._load_raw()
    raw["composer_options"] = value
    monkeypatch.setattr(quality_registry, "_load_raw", lambda: raw)

    with pytest.raises(ValueError, match="composer_options"):
        quality_registry.load_quality_registry()


def test_quality_registry_pins_candidate_dispatcher_into_each_worker_spec(monkeypatch):
    from fedotllm.agents.evolve.evaluation import quality_registry

    raw = quality_registry._load_raw()
    raw["identity"] = "isolated-candidate-test-v1"
    raw["candidate_dispatcher"] = "isolated-candidate-process-v1"
    monkeypatch.setattr(quality_registry, "_load_raw", lambda: raw)

    registry = quality_registry.load_quality_registry()
    dataset = registry.datasets[0]
    spec = quality_registry.job_spec(dataset, registry=registry)

    assert registry.candidate_dispatcher == "isolated-candidate-process-v1"
    assert spec["candidate_dispatcher"] == "isolated-candidate-process-v1"
    assert spec["n_jobs"] == 4
    assert spec["fedot_search_budget_seconds"] == 4500
    assert spec["timeout_seconds"] == 5400
    assert spec["watchdog_seconds"] == 10800


def test_quality_registry_rejects_unknown_candidate_dispatcher(monkeypatch):
    from fedotllm.agents.evolve.evaluation import quality_registry

    raw = quality_registry._load_raw()
    raw["candidate_dispatcher"] = "unbounded-retry-v0"
    monkeypatch.setattr(quality_registry, "_load_raw", lambda: raw)

    with pytest.raises(ValueError, match="candidate evaluation dispatcher"):
        quality_registry.load_quality_registry()


PROTOCOL_WORKER = """\
import json
from pathlib import Path
import sys

spec = json.loads(Path(sys.argv[sys.argv.index("--spec-json") + 1]).read_text())
out = Path(sys.argv[sys.argv.index("--out") + 1])
print("fixture worker started", flush=True)
broken = "raise RuntimeError" in (Path(__file__).parent / "fedot/__init__.py").read_text()
unexpected_stock = False
leak_sqlite = False
if leak_sqlite:
    out.with_suffix('.unexpected.sqlite').write_bytes(b'SQLite format 3\\x00')
if unexpected_stock and spec["source_dataset"] == "smoke-classification" and spec["side"] == "stock":
    flag = out.parent / "unexpected-failure-used"
    if not flag.exists():
        flag.touch()
        out.write_text(json.dumps({"status":"crash", "score":None, "detail":"unexpected GOLEM failure"}))
        raise SystemExit(0)
payload = {"task_id":spec["source_dataset"], "side":spec["side"],
           "attempt":spec["attempt"], "attempt_id":spec["attempt_id"],
           "worker_invocation_id":spec["worker_invocation_id"],
           "registry_identity":spec["registry_identity"],
           "evaluation_identity":spec.get("evaluation_identity"),
           "status":"crash" if broken else "ok",
           "score":None if broken else 0.75, "n_train":128, "n_test":32,
           "detail":"intentional controller smoke import failure" if broken else "",
           "failure_kind":"fedot_import_error" if broken else None,
           "failed_stage":"import" if broken else "",
           "last_stage":"import" if broken else "metrics",
           "metric_observations":{"metric_valid":not broken,
              "fedot_cache_policy":"disabled-sqlite-v1",
              "fedot_cache_flags":{"use_preprocessing_cache":False,"use_operations_cache":False,"use_predictions_cache":False}}}
out.write_text(json.dumps(payload))
stage = {"task_id":spec["source_dataset"], "side":spec["side"],
         "attempt":spec["attempt"], "attempt_id":spec["attempt_id"],
           "worker_invocation_id":spec["worker_invocation_id"],
         "proposal_id":spec["proposal_id"], "event":"failed" if broken else "end",
         "last_stage":"import" if broken else "metrics"}
out.with_suffix('.stages.json').write_text(json.dumps(stage))
"""


def test_real_golem_default_output_is_isolated_before_fedot_import(
    tmp_path, monkeypatch
):
    from fedotllm.agents.evolve.evaluation._fedot_quality_worker import (
        configure_worker_runtime,
    )
    import golem.core.paths as paths

    monkeypatch.setattr(paths, "default_data_dir", paths.default_data_dir)
    monkeypatch.setattr(tempfile, "tempdir", tempfile.tempdir)
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    runtime = configure_worker_runtime(tmp_path / "attempt.json")
    assert paths.default_data_dir() == runtime["golem_data_dir"]
    assert runtime["golem_data_dir"] != "/tmp/GOLEM"
    assert os.environ["TMPDIR"] == runtime["temp_dir"]
    assert Path(runtime["golem_data_dir"]).is_dir()


def test_worker_runtime_path_is_unique_when_output_path_is_reused(
    tmp_path, monkeypatch
):
    from fedotllm.agents.evolve.evaluation._fedot_quality_worker import (
        configure_worker_runtime,
    )
    import golem.core.paths as paths

    monkeypatch.setattr(paths, "default_data_dir", paths.default_data_dir)
    monkeypatch.setattr(tempfile, "tempdir", tempfile.tempdir)
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    out_path = tmp_path / "attempt.json"

    first = configure_worker_runtime(out_path)
    second = configure_worker_runtime(out_path)

    assert first["temp_dir"] != second["temp_dir"]
    assert Path(first["temp_dir"]).is_dir()
    assert Path(second["temp_dir"]).is_dir()


def test_controller_smoke_reserves_only_time_within_its_search_budget():
    from fedotllm.agents.evolve.evaluation.smoke_data import (
        SMOKE_IDENTITY,
        smoke_registry,
    )

    registry = smoke_registry()

    assert registry.final_fit_reserve_seconds == 0
    assert (
        0 <= registry.final_fit_reserve_seconds < registry.fedot_search_budget_seconds
    )
    assert SMOKE_IDENTITY == "controller-smoke-v5-fit-reserve-disabled-sqlite"


@pytest.mark.parametrize("problem", ["classification", "regression", "ts_forecasting"])
def test_registered_smoke_profile_reaches_fit_and_measures_holdout(
    tmp_path,
    monkeypatch,
    problem,
):
    from enum import Enum
    from types import ModuleType, SimpleNamespace
    import numpy as np

    from fedotllm.agents.evolve.evaluation import _fedot_quality_worker as worker
    from fedotllm.agents.evolve.evaluation.quality_registry import job_spec
    from fedotllm.agents.evolve.evaluation.smoke_data import smoke_registry

    task_types = Enum(
        "TaskTypesEnum", ["classification", "regression", "ts_forecasting"]
    )

    class ParamsRepository:
        @staticmethod
        def default_params_for_task(task):
            return {"use_operations_cache": True, "use_preprocessing_cache": True}

    class SmokeFedot:
        def __init__(self, **kwargs):
            self.params = kwargs
            self.api_composer = SimpleNamespace(
                operations_cache=None,
                preprocessing_cache=None,
                was_optimised=False,
                was_tuned=False,
            )
            self.history = None
            self.fitted = False

        def fit(self, *, features, target=None):
            assert len(features) == 128
            assert (target is None) == (problem == "ts_forecasting")
            self.fitted = True

        def predict(self, features):
            assert self.fitted
            self.prediction = np.zeros(len(features))

        predict_proba = predict

        def forecast(self):
            assert self.fitted
            self.prediction = np.zeros(12)

        def get_metrics(self, *, target, metric_names):
            assert self.fitted
            assert len(target) == (12 if problem == "ts_forecasting" else 32)
            return {metric_names[0]: 0.75}

    for module_name, attributes in (
        ("fedot.api.main", {"Fedot": SmokeFedot}),
        (
            "fedot.api.api_utils.api_params_repository",
            {"ApiParamsRepository": ParamsRepository},
        ),
        (
            "fedot.core.repository.tasks",
            {
                "TaskTypesEnum": task_types,
                "TsForecastingParams": lambda **kwargs: kwargs,
            },
        ),
    ):
        module = ModuleType(module_name)
        module.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, module_name, module)
    monkeypatch.setattr(
        worker, "configure_worker_runtime", lambda out: {"temp_dir": str(tmp_path)}
    )
    registry = smoke_registry()
    dataset = next(row for row in registry.datasets if row.problem == problem)

    payload, _ = worker._evaluate_worker(
        job_spec(dataset, registry=registry), tmp_path / "result.json"
    )

    assert payload["status"] == "ok", payload.get("detail")
    assert np.isfinite(payload["score"])
    assert (
        payload["metric_observations"]["metric_policy"]
        == "independent-sklearn-full-precision-v1"
    )
    assert payload["stage_timings"]["configure_fit_budget"]["status"] == "end"
    assert payload["stage_timings"]["fit"]["status"] == "end"
    assert payload["metric_observations"]["max_pipeline_fit_time_seconds"] == (
        50 if problem == "ts_forecasting" else 30
    )
    assert payload["metric_observations"]["max_pipeline_evaluation_policy"] == (
        "per-candidate-evaluation-v1"
    )


def test_worker_rejects_changed_smoke_profile():
    from fedotllm.agents.evolve.evaluation.smoke_data import smoke_registry
    from fedotllm.agents.evolve.evaluation.quality_registry import job_spec
    from fedotllm.agents.evolve.evaluation._fedot_quality_worker import load_worker_fold

    registry = smoke_registry()
    spec = job_spec(registry.datasets[0], registry=registry)
    dataset, fold = load_worker_fold(spec)
    assert dataset.task_id == registry.datasets[0].task_id
    assert fold["n_train"] == 128
    for key, value in {
        "seed": 43,
        "timeout_seconds": 3600,
        "source_dataset": "openml-31",
    }.items():
        with pytest.raises((ValueError, KeyError)):
            load_worker_fold({**spec, key: value})
