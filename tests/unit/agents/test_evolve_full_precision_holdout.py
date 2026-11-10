"""Independent holdout scoring preserves small effects and rejects bad predictions."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from fedotllm.agents.evolve.evaluation import _fedot_quality_worker as worker
from fedotllm.agents.evolve.evaluation import fedot_quality as quality
from fedotllm.agents.evolve.evaluation.quality_registry import job_spec, load_quality_registry
from fedotllm.agents.evolve.execution.process import WorkerOutcome


@pytest.mark.parametrize("problem,metric,target,prediction,expected", [
    ("classification", "roc_auc", [0, 0, 0, 1, 1, 1],
     [0.1, 0.2, 0.8, 0.3, 0.4, 0.9], 0.7777777777777778),
    ("regression", "rmse", [0, 2, 4], [0, 1, 5], 0.816496580927726),
    ("ts_forecasting", "mae", [0, 1, 2], [[0, 0, 2]], 0.3333333333333333),
])
def test_holdout_score_ignores_fedot_rounded_metrics(problem, metric, target, prediction, expected):
    class Model:
        def get_metrics(self, **kwargs):
            return {metric: round(expected, 3)}

    model = Model()
    model.prediction = SimpleNamespace(predict=np.array(prediction))
    dataset = SimpleNamespace(problem=problem, metric=metric)
    score, metrics = worker._holdout_metrics(model, dataset, {"y_test": np.array(target)})
    assert score == pytest.approx(expected, rel=1e-14)
    assert metrics[metric] == score
    assert metrics["source"].startswith("sklearn_from_")


@pytest.mark.parametrize("problem,metric,target,prediction", [
    ("classification", "roc_auc", [0, 1], [0.1]),
    ("classification", "roc_auc", [0, 1], [0.1, np.inf]),
    ("regression", "rmse", [0, 1], [0.1]),
    ("regression", "rmse", [0, 1], [0.1, np.nan]),
    ("regression", "rmse", [0, 1, 2, 3], [[0, 1], [2, 3]]),
    ("ts_forecasting", "mae", [0, 1], [0.1]),
    ("ts_forecasting", "mae", [0, 1], [0.1, np.inf]),
    ("ts_forecasting", "mae", [0, 1, 2, 3], [[0, 1], [2, 3]]),
])
def test_holdout_score_rejects_bad_predictions_even_if_fedot_returns_a_score(
        problem, metric, target, prediction):
    model = SimpleNamespace(prediction=np.array(prediction), get_metrics=lambda **kwargs: {metric: 0.1})
    with pytest.raises(ValueError, match="mismatch|non-finite"):
        worker._holdout_metrics(model, SimpleNamespace(problem=problem, metric=metric),
                                {"y_test": np.array(target)})


def test_holdout_score_requires_predictions_even_if_fedot_returns_a_score():
    model = SimpleNamespace(get_metrics=lambda **kwargs: {"rmse": 0.1})
    with pytest.raises(ValueError, match="prediction"):
        worker._holdout_metrics(model, SimpleNamespace(problem="regression", metric="rmse"),
                                {"y_test": np.array([0, 1])})


def test_metric_policy_is_explicit_and_prevents_rounded_cache_reuse(tmp_path):
    registry = load_quality_registry()
    dataset = registry.datasets[0]
    spec = job_spec(dataset, registry=registry)
    identity = quality.stock_cache_identity(dataset, registry, worker_runtime="fixture")
    assert spec.get("metric_policy") == "independent-sklearn-full-precision-v1"
    assert identity.get("metric_policy") == spec["metric_policy"]
    cache_path = quality._stock_cache_path(dataset, registry, registry.n_jobs_per_job,
                                         stock_cache_root=tmp_path)
    legacy_identity = {key: value for key, value in identity.items() if key != "metric_policy"}
    cache_path.write_text(json.dumps({"identity": legacy_identity, "status": "ok", "score": 0.777,
                                     "metric_observations": {"metric_valid": True}}))
    assert quality._load_stock_cache(dataset, registry, registry.n_jobs_per_job, env_hash="fixture",
                                     worker_runtime="fixture", stock_cache_root=tmp_path) is None


def test_uncached_stock_sides_run_twice_without_reading_writing_or_singleflight(tmp_path, monkeypatch):
    registry = load_quality_registry()
    dataset = registry.datasets[0]
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    launches = []

    def forbidden(*args, **kwargs):
        raise AssertionError("independent stock fits must not access stock cache or singleflight")

    monkeypatch.setattr(quality, "_stock_cache_path", forbidden)
    monkeypatch.setattr(quality, "_load_stock_cache", forbidden)
    monkeypatch.setattr(quality, "_store_stock_cache", forbidden)
    monkeypatch.setattr(quality, "_join_stock_flight", forbidden)
    monkeypatch.setattr(quality, "_stock_cache_singleflight", forbidden)

    def run_worker(cmd, **kwargs):
        spec = json.loads(Path(cmd[cmd.index("--spec-json") + 1]).read_text())
        launches.append(spec["worker_invocation_id"])
        payload = {**spec, "task_id": dataset.task_id, "status": "ok", "score": 0.7777777777777778,
                   "metric_observations": {"metric_valid": True,
                                           "metric_policy": "independent-sklearn-full-precision-v1"}}
        Path(cmd[cmd.index("--out") + 1]).write_text(json.dumps(payload))
        return WorkerOutcome(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(quality, "run_worker", run_worker)
    for _ in range(2):
        result = quality.run_quality_side(dataset, checkout=checkout, side="stock", registry=registry,
                                          artifact_root=tmp_path / "artifacts", use_stock_cache=False)
        assert result.status == "ok"
    assert len(launches) == len(set(launches)) == 2
