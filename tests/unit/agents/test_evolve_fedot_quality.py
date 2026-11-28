from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest

from fedotllm.agents.evolve.evaluation import fedot_quality
from fedotllm.agents.evolve.evaluation.quality_registry import (
    get_dataset,
    job_spec,
    list_quality_task_ids,
    load_quality_registry,
    select_task_ids_for_job,
)
from fedotllm.agents.evolve.execution.process import WorkerOutcome
from fedotllm.agents.evolve.types import ScoreResult


def test_evaluation_runtime_identity_records_giotto_ph_version(monkeypatch):
    def package_version(name: str) -> str:
        if name == "giotto-ph":
            return "0.2.4"
        return "test-version"

    monkeypatch.setattr(fedot_quality, "version", package_version)

    assert fedot_quality._runtime_versions()["giotto-ph"] == "0.2.4"


def _task_ids(registry, problem: str) -> tuple[str, ...]:
    return tuple(item.task_id for item in registry.datasets if item.problem == problem)


def test_quality_registry_is_full_openml_and_fixed_before_scores():
    registry = load_quality_registry()
    ids = list_quality_task_ids(registry)
    tabular = _task_ids(registry, "classification")
    regression = _task_ids(registry, "regression")
    ts_ids = _task_ids(registry, "ts_forecasting")
    assert registry.timeout_seconds == 5400
    assert registry.fedot_search_budget_seconds == 4500
    assert registry.fedot_timeout_policy == "return_best"
    assert registry.final_fit_reserve_seconds == 1500
    assert registry.preset == "best_quality"
    assert registry.with_tuning is True
    assert registry.portfolio is False
    assert registry.api == "fedot"
    assert registry.cpu_quota == 28
    assert registry.n_jobs_per_job == 4
    assert (
        job_spec(get_dataset("fedot-ts-beer", registry), registry=registry)[
            "max_pipeline_fit_time_seconds"
        ]
        == 500
    )
    ts_spec = job_spec(get_dataset("fedot-ts-beer", registry), registry=registry)
    assert ts_spec["max_pipeline_evaluation_time_seconds"] == 1500
    assert ts_spec["timeout_seconds"] == 5400
    assert ts_spec["fedot_search_budget_seconds"] == 4500
    assert ts_spec["fedot_timeout_policy"] == "return_best"
    assert ts_spec["final_fit_reserve_seconds"] == 1500
    assert ts_spec["timeout_minutes"] == 75.0
    assert (
        job_spec(get_dataset("openml-31-credit-g", registry), registry=registry)[
            "max_pipeline_fit_time_seconds"
        ]
        == 180
    )
    assert (
        job_spec(get_dataset("openml-31-credit-g", registry), registry=registry)[
            "max_pipeline_evaluation_time_seconds"
        ]
        == 900
    )
    assert tabular == (
        "openml-31-credit-g",
        "openml-10101-blood-transfusion",
        "openml-37-diabetes",
        "openml-3917-kc1",
        "openml-53-vehicle",
        "openml-9952-phoneme",
        "openml-3-kr-vs-kp",
        "openml-146818-australian",
        "openml-6-letter",
        "openml-11-balance-scale",
        "openml-12-mfeat-factors",
        "openml-14-mfeat-fourier",
        "openml-15-breast-w",
        "openml-16-mfeat-karhunen",
        "openml-18-mfeat-morphological",
        "openml-22-mfeat-zernike",
        "openml-23-cmc",
        "openml-28-optdigits",
        "openml-29-credit-approval",
        "openml-32-pendigits",
        "openml-43-spambase",
        "openml-45-splice",
        "openml-49-tic-tac-toe",
        "openml-219-electricity",
    )
    assert regression == (
        "openml-regression-moneyball",
        "openml-regression-abalone",
        "openml-regression-airfoil-self-noise",
        "openml-regression-concrete-strength",
        "openml-regression-energy-efficiency",
        "openml-regression-forest-fires",
        "openml-regression-protein",
        "openml-regression-superconductivity",
    )
    assert ts_ids == (
        "fedot-ts-beer",
        "fedot-ts-australia",
        "fedot-ts-salaries",
        "fedot-ts-temperature",
        "fedot-ts-traffic",
        "fedot-ts-economic",
        "fedot-ts-arctic",
        "fedot-ts-metocean",
    )
    assert ids == tabular + regression + ts_ids
    assert len(tabular) == 24
    assert len(regression) == len(ts_ids) == 8
    assert len(ids) == 40
    registry_json = json.loads(
        Path("fedotllm/agents/evolve/evaluation/quality_registry.json").read_text(
            encoding="utf-8"
        )
    )
    assert registry_json["starter_task_ids"] == list(ids)
    assert registry_json["selection"]["regression_suite"] == "OpenML-CTR23"
    assert registry.selection_study == 99
    registered_tasks = {
        dataset.openml_task
        for dataset in registry.datasets
        if dataset.source == "openml_task"
    }
    assert {
        3,
        6,
        11,
        12,
        14,
        15,
        16,
        18,
        22,
        23,
        28,
        29,
        31,
        32,
        37,
        43,
        45,
        49,
        53,
        219,
    } <= registered_tasks
    assert {10101, 3917, 9952, 146818} <= registered_tasks
    for dataset in registry.datasets:
        assert dataset.fold == 0
        assert dataset.repeat == 0
        spec = job_spec(dataset, registry=registry)
        assert spec["runs"] == ["stock", "patch"]
        assert spec["timeout_minutes"] == 75.0
        assert spec["require_search_ran"] is False
        assert spec["portfolio"] is False
        if dataset.source == "openml_task":
            assert dataset.problem in {"classification", "regression"}
            assert dataset.openml_task > 0
            if dataset.problem == "regression":
                assert dataset.metric == "rmse"
                assert dataset.delta_mode == "relative"
        else:
            assert dataset.source in {"fedot_public_ts", "fedot_local_ts"}
            assert dataset.problem == "ts_forecasting"
            assert dataset.forecast_horizon > 0
            assert len(dataset.data_sha256) == 64
            assert spec["forecast_horizon"] == dataset.forecast_horizon
            if dataset.source == "fedot_local_ts":
                assert dataset.delta_mode == "relative"
                assert dataset.min_delta == 0.01


def test_historical_delta0_and_no_change_stay_hour_queue_eligible(tmp_path):
    from fedotllm.agents.evolve.storage.replay import (
        rejected_probe_hashes_from_findings,
        tried_patch_hashes_from_findings,
    )

    path = tmp_path / "findings.jsonl"
    rows = [
        {
            "record_type": "finding",
            "source_hash": "source",
            "evaluation_protocol_hash": "protocol",
            "patch_hash": "probe-zero",
            "behavior_probe": {"status": "no_change", "code": "print(1)"},
            "dev": {
                "reason": "behavior_probe_no_change",
                "patched": None,
                "target_delta": None,
            },
        },
        {
            "record_type": "finding",
            "source_hash": "source",
            "evaluation_protocol_hash": "protocol",
            "patch_hash": "toy-zero",
            "behavior_probe": {"status": "changed", "code": "print(2)"},
            "dev": {
                "reason": "no_affected_metric_signal",
                "patched": {"lgbm": {"status": "ok", "score": 0.86}},
                "target_delta": 0.0,
                "stage": "dev",
            },
        },
        {
            "record_type": "finding",
            "source_hash": "source",
            "evaluation_protocol_hash": "protocol",
            "patch_hash": "hour-zero",
            "dev": {
                "reason": "no_quality_gain",
                "target_delta": 0.0,
                "stage": "quality",
            },
        },
    ]
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    scope = {"source_hash": "source", "evaluation_protocol_hash": "protocol"}
    assert tried_patch_hashes_from_findings(path, **scope) == {"hour-zero"}
    assert rejected_probe_hashes_from_findings(path, **scope) == {}


def _pair(task_id: str, stock: float, patched: float, *, search=True, status="ok"):
    spec = job_spec(get_dataset(task_id))
    stock_result = ScoreResult(
        task_id,
        status,
        stock,
        metric_observations={"metric_valid": True, "search_ran": search},
    )
    patched_result = ScoreResult(
        task_id,
        status,
        patched,
        metric_observations={"metric_valid": True, "search_ran": search},
    )
    return {
        "spec": spec,
        "stock": {
            "status": status,
            "score": stock,
            "metric_observations": {"metric_valid": True},
        },
        "patched": {
            "status": status,
            "score": patched,
            "metric_observations": {"metric_valid": True},
        },
        "stock_result": stock_result,
        "patched_result": patched_result,
        "search_ran": search,
    }


def test_worker_metric_is_valid_even_when_composition_is_skipped():
    from fedotllm.agents.evolve.evaluation.fedot_quality import _score_from_payload

    result = _score_from_payload(
        "openml-31-credit-g",
        {
            "status": "ok",
            "score": 0.73,
            "metric_observations": {
                "metric_valid": True,
                "search_ran": False,
                "search_detail": "composing_did_not_start",
            },
        },
        env_hash="test-env",
        cmd="worker",
    )

    assert result.status == "ok"
    assert result.score == 0.73
    assert result.metric_observations["search_ran"] is False
    assert result.metric_observations["metric_valid"] is True


def _quality_rows_for_deltas(deltas, *, invalid_index=None):
    from fedotllm.agents.evolve.evaluation.quality_registry import load_quality_registry

    registry = load_quality_registry()
    task_ids = [
        dataset.task_id
        for dataset in registry.datasets
        if dataset.problem == "classification"
    ][: len(deltas)]
    rows = []
    for index, (task_id, delta) in enumerate(zip(task_ids, deltas, strict=True)):
        spec = job_spec(get_dataset(task_id, registry), registry=registry)
        stock = ScoreResult(
            task_id,
            "ok",
            0.70,
            metric_observations={"metric_valid": True, "search_ran": True},
        )
        patched = ScoreResult(
            task_id,
            "invalid" if index == invalid_index else "ok",
            float("nan") if index == invalid_index else 0.70 + delta,
            metric_observations={
                "metric_valid": True,
                "search_ran": True,
                **(
                    {"failure_kind": "fedot_fit_error", "failed_stage": "fit"}
                    if index == invalid_index
                    else {}
                ),
            },
        )
        rows.append(
            {
                "spec": spec,
                "stock": asdict(stock),
                "patched": asdict(patched),
                "stock_result": stock,
                "patched_result": patched,
            }
        )
    return rows


def test_stock_cache_requires_exact_compute_profile_and_complete_identity(
    tmp_path, monkeypatch
):
    from fedotllm.agents.evolve.evaluation import fedot_quality as fq

    cache = tmp_path / "stock_cache"
    fq.bind_stock_cache(cache)
    registry = load_quality_registry()
    dataset = get_dataset("openml-31-credit-g", registry)
    checkout = tmp_path / "FEDOT"
    checkout.mkdir()
    wrong_profile = fq.stock_cache_identity(
        dataset,
        registry,
        n_jobs=10,
        source_sha256=fq._source_sha256(str(checkout.resolve())),
    )
    leftover = (
        cache / f"{registry.identity}__{dataset.task_id}__n10__s{registry.seed}.json"
    )
    leftover.write_text(
        json.dumps({"status": "ok", "score": 0.77, "identity": wrong_profile})
    )
    called = []
    monkeypatch.setattr(
        fq,
        "run_worker",
        lambda *_args, **_kwargs: (
            called.append(True) or WorkerOutcome(returncode=0, stdout="", stderr="")
        ),
    )
    result = fq.run_quality_side(
        dataset,
        checkout=checkout,
        side="stock",
        n_jobs=8,
        registry=registry,
    )
    assert called == [True]
    assert result.metric_observations.get("cache_hit") is not True

    exact_path = fq._stock_cache_path(dataset, registry, 8)
    exact_identity = fq.stock_cache_identity(
        dataset,
        registry,
        n_jobs=8,
        source_sha256=fq._source_sha256(str(checkout.resolve())),
    )
    exact_path.write_text(
        json.dumps(
            {
                "status": "ok",
                "score": 0.77,
                "metric_observations": {"metric_valid": True},
                "identity": exact_identity,
            }
        ),
        encoding="utf-8",
    )

    def boom(*_args, **_kwargs):
        raise AssertionError("exact compatible baseline cache must not launch FEDOT")

    monkeypatch.setattr(fq, "run_worker", boom)
    hit = fq.run_quality_side(
        dataset,
        checkout=checkout,
        side="stock",
        n_jobs=8,
        registry=registry,
    )
    assert hit.score == 0.77
    assert hit.metric_observations["cache_hit"] is True


@pytest.mark.parametrize("metric_observations", [{}, {"metric_valid": False}])
def test_stock_cache_rejects_success_score_without_valid_metric_attestation(
    tmp_path, metric_observations
):
    from fedotllm.agents.evolve.evaluation import fedot_quality as fq

    cache = tmp_path / "stock_cache"
    fq.bind_stock_cache(cache)
    registry = load_quality_registry()
    dataset = get_dataset("openml-31-credit-g", registry)
    checkout = tmp_path / "FEDOT"
    checkout.mkdir()
    source_sha256 = fq._source_sha256(str(checkout.resolve()))
    identity = fq.stock_cache_identity(
        dataset, registry, n_jobs=8, source_sha256=source_sha256
    )
    path = fq._stock_cache_path(dataset, registry, 8)
    path.write_text(
        json.dumps(
            {
                "task_id": dataset.task_id,
                "status": "ok",
                "score": 0.77,
                "metric_observations": metric_observations,
                "identity": identity,
            }
        )
    )

    result = fq._load_stock_cache(
        dataset, registry, 8, env_hash="test", source_sha256=source_sha256
    )

    assert result is None


def test_quality_worker_receives_task_deadline_separate_from_watchdog(
    tmp_path, monkeypatch
):
    """The per-side limit must not be replaced by the longer guardian cap."""
    import sys

    from fedotllm.agents.evolve.evaluation import fedot_quality as fq

    registry = load_quality_registry()
    dataset = get_dataset("fedot-ts-beer", registry)
    checkout = tmp_path / "FEDOT"
    checkout.mkdir()
    worker_tmp = tmp_path / "worker-tmp"
    monkeypatch.setenv("EVOLVE_AGENT_TMP", str(worker_tmp))
    monkeypatch.setattr(fq, "_fedot_commit", lambda _checkout: "fedot-commit")
    monkeypatch.setattr(fq, "_source_sha256", lambda _checkout: "source-sha")
    monkeypatch.setattr(fq, "fedot_python", lambda _checkout: sys.executable)
    monkeypatch.setattr(fq, "interpreter_identity", lambda *_args, **_kwargs: "runtime")
    monkeypatch.setattr(fq, "clean_subprocess_env", lambda *_args, **_kwargs: {})
    received = {}

    def timed_out_worker(_cmd, *, timeout, watchdog_timeout, log_path, **_kwargs):
        received.update(timeout=timeout, watchdog_timeout=watchdog_timeout)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text("worker timed out", encoding="utf-8")
        output_path = Path(_cmd[_cmd.index("--out") + 1])
        output_path.with_suffix(".stages.json").write_text(
            json.dumps(
                {
                    "event": "heartbeat",
                    "updated_at": "2026-10-14T22:10:41Z",
                    "active_stage": "fit",
                    "last_worker_output_line": "TunerInterface final_check",
                    "task_id": "fedot-ts-beer",
                    "side": "patch",
                    "attempt": 1,
                    "attempt_id": "quality:fedot-ts-beer:patch:1",
                }
            ),
            encoding="utf-8",
        )
        return WorkerOutcome(
            returncode=None,
            stdout="worker timed out",
            stderr="",
            timed_out=True,
            timeout_kind="task_timeout",
        )

    monkeypatch.setattr(fq, "run_worker", timed_out_worker)
    result = fq.run_quality_side(
        dataset,
        checkout=checkout,
        side="patch",
        registry=registry,
    )

    assert 0 < received["timeout"] <= 5400.0
    assert received["watchdog_timeout"] == 10800.0
    assert result.status == "timeout"
    assert result.metric_observations["timeout_seconds"] == 5400
    assert result.metric_observations["watchdog_seconds"] == 10800
    timeout_manifest = Path(result.metric_observations["timeout_manifest_path"])
    assert timeout_manifest.is_file()
    manifest = json.loads(timeout_manifest.read_text(encoding="utf-8"))
    assert manifest["event"] == "quality_worker_parent_timeout"
    assert manifest["task_id"] == "fedot-ts-beer"
    assert manifest["side"] == "patch"
    assert manifest["status"] == "timeout"
    assert manifest["active_stage"] == "fit"
    assert manifest["last_worker_output_line"] == "TunerInterface final_check"
    assert manifest["worker_log_path"] == result.metric_observations["worker_log_path"]
    assert Path(manifest["stage_status_path"]).is_file()


@pytest.mark.parametrize(
    ("identity_field", "wrong_value"),
    [
        ("task_id", "openml-37-diabetes"),
        ("side", "stock"),
        ("attempt", 3),
        ("attempt_id", "proposal-1:openml-31-credit-g:patch:3"),
        ("registry_identity", "another-registry"),
        ("evaluation_identity", {"source_sha256": "stale-source", "n_jobs": 4}),
    ],
)
def test_successful_worker_payload_with_mismatched_identity_is_rejected(
    tmp_path, monkeypatch, identity_field, wrong_value
):
    from fedotllm.agents.evolve.evaluation import fedot_quality as quality

    registry = load_quality_registry()
    dataset = get_dataset("openml-31-credit-g", registry)
    checkout = tmp_path / "FEDOT"
    checkout.mkdir()
    monkeypatch.setenv("EVOLVE_AGENT_TMP", str(tmp_path / "worker-artifacts"))
    monkeypatch.setattr(quality, "_fedot_commit", lambda _checkout: "fedot-commit")
    monkeypatch.setattr(quality, "_source_sha256", lambda _checkout: "source-sha")
    monkeypatch.setattr(
        quality, "interpreter_identity", lambda *_args, **_kwargs: "runtime"
    )
    monkeypatch.setattr(quality, "clean_subprocess_env", lambda *_args, **_kwargs: {})
    evaluation_identity = {"source_sha256": "current-source", "n_jobs": 4}

    def worker(command, **_kwargs):
        spec_path = Path(command[command.index("--spec-json") + 1])
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        payload = {
            "task_id": spec["source_dataset"],
            "status": "ok",
            "score": 0.9,
            "duration_s": 1.0,
            "proposal_id": spec["proposal_id"],
            "attempt_id": spec["attempt_id"],
            "worker_invocation_id": spec["worker_invocation_id"],
            "source_dataset": spec["source_dataset"],
            "side": spec["side"],
            "attempt": spec["attempt"],
            "registry_identity": spec["registry_identity"],
            "evaluation_identity": spec["evaluation_identity"],
            "metric_observations": {"metric_valid": True},
        }
        payload[identity_field] = wrong_value
        output_path = Path(command[command.index("--out") + 1])
        output_path.write_text(json.dumps(payload), encoding="utf-8")
        return WorkerOutcome(returncode=0, stdout="worker complete", stderr="")

    monkeypatch.setattr(quality, "run_worker", worker)
    result = quality.run_quality_side(
        dataset,
        checkout=checkout,
        side="patch",
        registry=registry,
        proposal_id="proposal-1",
        attempt=2,
        evaluation_identity=evaluation_identity,
    )

    assert result.status == "invalid"
    assert result.score != result.score  # NaN: the reported metric must not be used.
    assert result.metric_observations["failure_kind"] == "worker_identity_mismatch"
    assert identity_field in result.metric_observations["identity_mismatch_fields"]


@pytest.mark.parametrize("timed_out", [False, True])
def test_concurrent_stock_cache_misses_share_one_baseline_training(
    tmp_path, monkeypatch, timed_out
):
    from concurrent.futures import ThreadPoolExecutor
    import threading
    import time

    from fedotllm.agents.evolve.evaluation import fedot_quality as fq

    cache = tmp_path / "stock-cache"
    fq.bind_stock_cache(cache)
    worker_tmp = tmp_path / "worker-tmp"
    monkeypatch.setenv("EVOLVE_AGENT_TMP", str(worker_tmp))
    registry = load_quality_registry()
    dataset = get_dataset("openml-31-credit-g", registry)
    checkout = tmp_path / "FEDOT"
    checkout.mkdir()
    monkeypatch.setattr(fq, "_fedot_commit", lambda _checkout: "commit-a")
    monkeypatch.setattr(fq, "_source_sha256", lambda _checkout: "source-a")
    monkeypatch.setattr(fq, "fedot_python", lambda _checkout: "/python")
    monkeypatch.setattr(
        fq, "interpreter_identity", lambda *_args, **_kwargs: "runtime-a"
    )
    monkeypatch.setattr(
        fq, "clean_subprocess_env", lambda *_args, **_kwargs: {"PATH": ""}
    )

    calls = 0
    calls_lock = threading.Lock()

    def fake_worker(cmd, **_kwargs):
        nonlocal calls
        with calls_lock:
            calls += 1
        time.sleep(0.05)
        if timed_out:
            return WorkerOutcome(
                returncode=None, stdout="worker timed out", stderr="", timed_out=True
            )
        spec_path = Path(cmd[cmd.index("--spec-json") + 1])
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        out_path = Path(cmd[cmd.index("--out") + 1])
        out_path.write_text(
            json.dumps(
                {
                    "task_id": dataset.task_id,
                    "side": spec["side"],
                    "attempt": spec["attempt"],
                    "attempt_id": spec["attempt_id"],
                    "worker_invocation_id": spec["worker_invocation_id"],
                    "registry_identity": spec["registry_identity"],
                    "evaluation_identity": spec.get("evaluation_identity"),
                    "status": "ok",
                    "score": 0.75,
                    "duration_s": 0.05,
                    "seed": registry.seed,
                    "metric_observations": {"metric_valid": True},
                }
            )
        )
        return WorkerOutcome(returncode=0, stdout="worker complete", stderr="")

    monkeypatch.setattr(fq, "run_worker", fake_worker)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [
            pool.submit(
                fq.run_quality_side,
                dataset,
                checkout=checkout,
                side="stock",
                n_jobs=4,
                registry=registry,
            )
            for _ in range(2)
        ]
        results = [future.result(timeout=5) for future in futures]

    assert calls == 1
    expected_status = "timeout" if timed_out else "ok"
    assert [result.status for result in results] == [expected_status, expected_status]
    if timed_out:
        assert all(
            not result.metric_observations.get("cache_hit") for result in results
        )
    else:
        assert [result.score for result in results] == [0.75, 0.75]
    assert (
        sum(
            bool(result.metric_observations.get("singleflight_shared"))
            for result in results
        )
        == 1
    )


def test_stock_singleflight_reports_waiters_until_shared_fit_finishes(tmp_path):
    from threading import Event, Thread

    from fedotllm.agents.evolve.evaluation import fedot_quality as fq
    from fedotllm.agents.evolve.types import ScoreResult

    cache_path = tmp_path / "stock-cache.json"
    owner_entered = Event()
    release_owner = Event()
    waiter_observed = Event()
    waiting_events = []

    def compute():
        owner_entered.set()
        assert release_owner.wait(timeout=2)
        return ScoreResult(
            task_id="openml-31-credit-g",
            status="ok",
            score=0.75,
            metric_observations={"metric_valid": True},
        )

    owner_result = []
    follower_result = []
    follower_errors = []
    owner = Thread(
        target=lambda: owner_result.append(
            fq._join_stock_flight(
                cache_path,
                identity_key="wait-observability-test",
                cancellation_event=None,
                compute=compute,
            )
        )
    )
    owner.start()
    assert owner_entered.wait(timeout=2)

    def on_waiting(wait_kind, elapsed_seconds):
        waiting_events.append((wait_kind, elapsed_seconds))
        waiter_observed.set()

    def join_follower():
        try:
            follower_result.append(
                fq._join_stock_flight(
                    cache_path,
                    identity_key="wait-observability-test",
                    cancellation_event=None,
                    compute=lambda: pytest.fail(
                        "singleflight follower must not compute"
                    ),
                    on_waiting=on_waiting,
                )
            )
        except BaseException as exc:
            follower_errors.append(exc)

    follower = Thread(target=join_follower)
    follower.start()
    assert waiter_observed.wait(timeout=2)
    release_owner.set()
    owner.join(timeout=2)
    follower.join(timeout=2)

    assert waiter_observed.is_set()
    assert follower_errors == []
    assert waiting_events == [("shared_stock_fit", 0.0)]
    assert owner_result[0].score == follower_result[0].score == 0.75


def test_stock_cache_file_lock_wait_is_bounded_by_side_deadline(tmp_path):
    import fcntl
    import time
    from threading import Event, Thread

    from fedotllm.agents.evolve.evaluation import fedot_quality as fq

    cache_path = tmp_path / "stock-cache.json"
    lock_path = cache_path.with_suffix(cache_path.suffix + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    owner_has_lock = Event()
    release_owner = Event()

    def hold_lock():
        with lock_path.open("a+") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            owner_has_lock.set()
            assert release_owner.wait(timeout=2)
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    owner = Thread(target=hold_lock)
    owner.start()
    assert owner_has_lock.wait(timeout=2)
    started = time.monotonic()
    try:
        with pytest.raises(TimeoutError, match="stock cache file lock"):
            with fq._stock_cache_singleflight(cache_path, deadline=started + 0.05):
                pytest.fail("lock owner must prevent entering the cache section")
        assert time.monotonic() - started < 1.0
    finally:
        release_owner.set()
        owner.join(timeout=2)
    assert not owner.is_alive()


def test_shared_stock_wait_is_bounded_by_side_deadline(tmp_path):
    import time
    from threading import Event, Thread

    from fedotllm.agents.evolve.evaluation import fedot_quality as fq
    from fedotllm.agents.evolve.types import ScoreResult

    cache_path = tmp_path / "stock-cache.json"
    owner_entered = Event()
    release_owner = Event()

    def compute():
        owner_entered.set()
        assert release_owner.wait(timeout=2)
        return ScoreResult(task_id="openml-31-credit-g", status="ok", score=0.75)

    owner = Thread(
        target=lambda: fq._join_stock_flight(
            cache_path,
            identity_key="bounded-shared-wait-test",
            cancellation_event=None,
            compute=compute,
        )
    )
    owner.start()
    assert owner_entered.wait(timeout=2)
    started = time.monotonic()
    try:
        with pytest.raises(TimeoutError, match="shared stock fit"):
            fq._join_stock_flight(
                cache_path,
                identity_key="bounded-shared-wait-test",
                cancellation_event=None,
                compute=lambda: pytest.fail("singleflight follower must not compute"),
                deadline=started + 0.05,
            )
        assert time.monotonic() - started < 1.0
    finally:
        release_owner.set()
        owner.join(timeout=2)
    assert not owner.is_alive()


def test_stock_side_records_timeout_when_cache_lock_outlives_side_budget(
    tmp_path, monkeypatch
):
    import fcntl
    import time
    from threading import Event, Thread

    from fedotllm.agents.evolve.evaluation import fedot_quality as fq

    monkeypatch.setenv("EVOLVE_QUALITY_STOCK_CACHE", str(tmp_path / "stock-cache"))
    registry = load_quality_registry()
    dataset = get_dataset("openml-31-credit-g", registry)
    cache_path = fq._stock_cache_path(dataset, registry, 4)
    lock_path = cache_path.with_suffix(cache_path.suffix + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    owner_has_lock = Event()
    release_owner = Event()

    def hold_lock():
        with lock_path.open("a+") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            owner_has_lock.set()
            assert release_owner.wait(timeout=2)
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    monkeypatch.setattr(fq, "_fedot_commit", lambda _checkout: "fedot-test")
    monkeypatch.setattr(fq, "_source_sha256", lambda _checkout: "source-test")
    monkeypatch.setattr(fq, "fedot_python", lambda _checkout: "/python")
    monkeypatch.setattr(fq, "interpreter_identity", lambda *_args, **_kwargs: {})
    owner = Thread(target=hold_lock)
    owner.start()
    assert owner_has_lock.wait(timeout=2)
    try:
        result = fq.run_quality_side(
            dataset,
            checkout=tmp_path / "checkout",
            side="stock",
            n_jobs=4,
            registry=registry,
            _side_started=time.monotonic() - registry.timeout_seconds + 0.05,
        )
    finally:
        release_owner.set()
        owner.join(timeout=2)

    assert not owner.is_alive()
    assert result.status == "timeout"
    assert result.metric_observations["timeout_kind"] == "stock cache file lock"
    assert result.metric_observations["worker_spawned"] is False
    assert (
        result.metric_observations["timeout_limit_seconds"] == registry.timeout_seconds
    )


def test_stock_warm_does_not_skip_identity_mismatch(tmp_path, monkeypatch):
    from fedotllm.agents.evolve.evaluation import fedot_quality as fq

    cache = tmp_path / "stock_cache"
    fq.bind_stock_cache(cache)
    registry = load_quality_registry()
    dataset = get_dataset("openml-31-credit-g", registry)
    path = fq._stock_cache_path(dataset, registry, 8)
    path.write_text(
        json.dumps(
            {
                "task_id": dataset.task_id,
                "status": "ok",
                "score": 0.11,
                "seed": 42,
                "metric_observations": {
                    "search_ran": True,
                    "preset": "best_quality",
                    "timeout_seconds": 60,
                },
            }
        ),
        encoding="utf-8",
    )
    called = []

    def fake_run(*_args, **_kwargs):
        called.append(True)
        return WorkerOutcome(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(fq, "run_worker", fake_run)
    result = fq.run_quality_side(
        dataset,
        checkout=tmp_path / "FEDOT",
        side="stock",
        n_jobs=8,
        registry=registry,
    )
    assert called == [True]
    assert result.metric_observations.get("cache_hit") is not True


def test_stock_cache_identity_binds_checksum_pinned_ts_data():
    from fedotllm.agents.evolve.evaluation import fedot_quality as fq

    registry = load_quality_registry()
    dataset = get_dataset("fedot-ts-beer", registry)
    expected = fq.stock_cache_identity(dataset, registry)
    assert fq._identity_matches({"identity": expected}, expected)
    stale = {**expected, "data_sha256": "0" * 64}
    assert not fq._identity_matches({"identity": stale}, expected)


def test_quality_job_selects_tabular_or_ts_by_patch_path():
    registry = load_quality_registry()
    tabular = _task_ids(registry, "classification") + _task_ids(registry, "regression")
    regression = _task_ids(registry, "regression")
    classification = _task_ids(registry, "classification")
    ts_ids = _task_ids(registry, "ts_forecasting")
    assert (
        select_task_ids_for_job(
            {
                "file_path": "fedot/core/operations/evaluation/operation_implementations/models/boostings_implementations.py"
            }
        )
        == tabular
    )
    assert (
        select_task_ids_for_job(
            {
                "file_path": (
                    "fedot/core/operations/evaluation/operation_implementations/"
                    "models/ts_implementations/statsmodels.py"
                )
            }
        )
        == ts_ids
    )
    assert (
        select_task_ids_for_job(
            {
                "file_path": (
                    "fedot/core/operations/evaluation/operation_implementations/"
                    "data_operations/ts_transformations.py"
                )
            }
        )
        == ts_ids
    )
    assert (
        select_task_ids_for_job(
            {
                "file_path": "fedot/core/operations/evaluation/operation_implementations/models/regression/ridge.py"
            }
        )
        == regression
    )
    assert (
        select_task_ids_for_job(
            {
                "file_path": "fedot/core/operations/evaluation/operation_implementations/models/classification/logit.py"
            }
        )
        == classification
    )
    both = select_task_ids_for_job({"file_path": "fedot/core/data/data_split.py"})
    assert both == tabular + ts_ids


def test_fedot_public_ts_loader_holdout_dry_run(tmp_path, monkeypatch):
    import hashlib
    from dataclasses import replace

    from fedotllm.agents.evolve.evaluation.openml_fold import load_fedot_public_ts

    checkout = tmp_path / "FEDOT"
    ts_dir = checkout / "examples" / "data" / "ts"
    ts_dir.mkdir(parents=True)
    rows = ["idx,value"] + [f"1956-{index:02d},{100 + index}" for index in range(1, 25)]
    source = ts_dir / "beer.csv"
    source.write_text("\n".join(rows) + "\n", encoding="utf-8")
    monkeypatch.setenv("FEDOTLLM_REPO_PATH", str(checkout))
    dataset = replace(
        get_dataset("fedot-ts-beer"),
        data_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
    )
    fold = load_fedot_public_ts(dataset)
    assert fold["n_train"] == 12
    assert fold["n_test"] == 12
    assert fold["forecast_horizon"] == 12
    assert fold["loader"] == "fedot.examples.data.ts"
    with pytest.raises(RuntimeError, match="checksum mismatch"):
        load_fedot_public_ts(replace(dataset, data_sha256="0" * 64))


def test_official_split_recovers_from_interrupted_shared_cache_write(
    tmp_path, monkeypatch
):
    from fedotllm.agents.evolve.evaluation import openml_fold

    monkeypatch.setenv("EVOLVE_QUALITY_DATA_CACHE", str(tmp_path / "shared-cache"))
    dataset = get_dataset("openml-31-credit-g")
    cached = openml_fold.cache_root() / (
        f"task-{dataset.openml_task}-r{dataset.repeat}-f{dataset.fold}.json"
    )
    cached.parent.mkdir(parents=True)
    # A concurrent worker can observe a directly-written shared cache after
    # its truncate but before its JSON payload has reached disk.
    cached.write_text('{"train": [0,', encoding="utf-8")
    monkeypatch.setattr(
        openml_fold,
        "_download_split_indices",
        lambda _dataset, *, n_rows: ([0, 1], [2]),
    )

    assert openml_fold._official_indices(dataset, n_rows=3) == ([0, 1], [2])


def test_openml_task_loader_rejects_data_id_mismatch(monkeypatch):
    import pandas as pd

    from fedotllm.agents.evolve.evaluation import openml_fold

    dataset = get_dataset("openml-31-credit-g")
    task = SimpleNamespace(
        dataset_id=dataset.openml_data + 1,
        get_X_and_y=lambda **_kwargs: (
            pd.DataFrame({"feature": [1, 2]}),
            pd.Series([0, 1]),
        ),
        get_train_test_split_indices=lambda **_kwargs: ([0], [1]),
    )
    fake_openml = ModuleType("openml")
    fake_openml.tasks = SimpleNamespace(get_task=lambda _task_id: task)
    monkeypatch.setitem(sys.modules, "openml", fake_openml)
    monkeypatch.setattr(
        openml_fold,
        "_load_sklearn_and_splits",
        lambda _dataset: pytest.fail(
            "data mismatch must not fall back to another loader"
        ),
    )

    with pytest.raises(RuntimeError, match="OpenML task/data ID mismatch"):
        openml_fold.load_registered_fold(dataset)


def test_openml_task_loader_does_not_fallback_without_verified_task_metadata(
    monkeypatch,
):
    from fedotllm.agents.evolve.evaluation import openml_fold

    dataset = get_dataset("openml-31-credit-g")
    fake_openml = ModuleType("openml")

    def fail_get_task(_task_id):
        raise TimeoutError("metadata service unavailable")

    fake_openml.tasks = SimpleNamespace(get_task=fail_get_task)
    monkeypatch.setitem(sys.modules, "openml", fake_openml)
    monkeypatch.setattr(
        openml_fold,
        "_load_sklearn_and_splits",
        lambda _dataset: pytest.fail("fallback requires a verified task/data mapping"),
    )

    with pytest.raises(RuntimeError, match="could not verify OpenML task/data mapping"):
        openml_fold.load_registered_fold(dataset)


def test_public_ts_loader_recovers_from_interrupted_shared_cache_write(
    tmp_path, monkeypatch
):
    import hashlib
    from dataclasses import replace
    from io import BytesIO

    from fedotllm.agents.evolve.evaluation import openml_fold

    cache = tmp_path / "shared-cache"
    monkeypatch.setenv("EVOLVE_QUALITY_DATA_CACHE", str(cache))
    monkeypatch.delenv("FEDOTLLM_REPO_PATH", raising=False)
    monkeypatch.delenv("FEDOTLLM_REPO_CACHE", raising=False)
    payload = b"idx,value\n0,10\n1,11\n2,12\n3,13\n"
    dataset = replace(
        get_dataset("fedot-ts-beer"),
        forecast_horizon=1,
        data_sha256=hashlib.sha256(payload).hexdigest(),
    )
    cached = cache / "fedot-ts-beer.csv"
    cached.parent.mkdir(parents=True)
    cached.write_bytes(payload[:10])
    monkeypatch.setattr(
        openml_fold.urllib.request,
        "urlopen",
        lambda _url, timeout: BytesIO(payload),
    )

    fold = openml_fold.load_fedot_public_ts(dataset)

    assert fold["n_train"] == 3
    assert fold["n_test"] == 1
    assert cached.read_bytes() == payload


def test_fedot_local_ts_loader_uses_manifest_asset_and_last_horizon(
    tmp_path, monkeypatch
):
    import hashlib
    from dataclasses import replace

    from fedotllm.agents.evolve.evaluation.openml_fold import load_fedot_local_ts

    checkout = tmp_path / "FEDOT"
    data_dir = checkout / "examples" / "real_cases" / "data" / "time_series"
    data_dir.mkdir(parents=True)
    (data_dir / "temperature.csv").write_text(
        "datetime,value,series_id\n"
        "2020-01-02,11,temp\n2020-01-01,10,temp\n"
        "2020-01-04,13,temp\n2020-01-03,12,temp\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("FEDOTLLM_REPO_PATH", str(checkout))
    source = data_dir / "temperature.csv"
    dataset = replace(
        get_dataset("fedot-ts-temperature"),
        forecast_horizon=2,
        data_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
    )
    fold = load_fedot_local_ts(dataset)
    assert fold["n_train"] == 2
    assert fold["n_test"] == 2
    assert list(fold["X_train"]) == [10.0, 11.0]
    assert list(fold["y_test"]) == [12.0, 13.0]
    assert fold["loader"] == "fedot.examples.real_cases.data"


def test_quality_worker_environment_can_read_fedot_data_from_separate_source(
    tmp_path, monkeypatch
):
    import subprocess
    import sys

    from fedotllm.agents.evolve.evaluation import fedot_quality as fq

    checkout = tmp_path / "FEDOT-runtime"
    checkout.mkdir()
    dataset_source = tmp_path / "FEDOT-data-source"
    data_dir = dataset_source / "examples" / "data" / "ts"
    data_dir.mkdir(parents=True)
    (data_dir / "beer.csv").write_text("value\n1\n2\n", encoding="utf-8")
    monkeypatch.delenv("FEDOTLLM_REPO_PATH", raising=False)
    monkeypatch.setenv("FEDOTLLM_REPO_CACHE", str(dataset_source))
    monkeypatch.setenv("EVOLVE_AGENT_TMP", str(tmp_path / "quality-tmp"))

    code = """
import hashlib, os
from pathlib import Path
from fedotllm.agents.evolve.evaluation.openml_fold import _fedot_checkout_ts_csv
source = _fedot_checkout_ts_csv('beer')
assert source == Path(os.environ['FEDOTLLM_REPO_CACHE']) / 'examples/data/ts/beer.csv'
assert source.read_text() == 'value\\n1\\n2\\n'
"""

    def run_worker(
        _cmd, *, cwd, env, timeout, watchdog_timeout, log_path, resource_check
    ):
        resource_check()
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text("fake worker diagnostics", encoding="utf-8")
        result = subprocess.run(
            [sys.executable, "-c", code],
            cwd=cwd,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        assert result.returncode == 0, result.stderr or result.stdout
        return WorkerOutcome(returncode=0, stdout=result.stdout, stderr=result.stderr)

    monkeypatch.setattr(fq, "fedot_python", lambda _checkout: sys.executable)
    monkeypatch.setattr(fq, "run_worker", run_worker)
    dataset = get_dataset("fedot-ts-temperature")
    result = fq.run_quality_side(
        dataset,
        checkout=checkout,
        side="patch",
        registry=load_quality_registry(),
    )

    assert result.status == "invalid"  # fake worker intentionally writes no score file
    worker_log = Path(result.metric_observations["worker_log_path"])
    assert worker_log.is_file()
    assert worker_log.read_text(encoding="utf-8") == "fake worker diagnostics"


def test_quality_worker_environment_loads_local_ts_from_fedot_cache(
    tmp_path, monkeypatch
):
    import hashlib
    import subprocess
    import sys

    from fedotllm.agents.evolve.evaluation import fedot_quality as fq

    checkout = tmp_path / "FEDOT-runtime"
    checkout.mkdir()
    dataset_source = tmp_path / "FEDOT-data-source"
    data_dir = dataset_source / "examples" / "real_cases" / "data" / "time_series"
    data_dir.mkdir(parents=True)
    source = data_dir / "temperature.csv"
    source.write_text(
        "datetime,value,series_id\n"
        "2020-01-02,11,temp\n2020-01-01,10,temp\n"
        "2020-01-04,13,temp\n2020-01-03,12,temp\n",
        encoding="utf-8",
    )
    dataset_sha = hashlib.sha256(source.read_bytes()).hexdigest()
    monkeypatch.delenv("FEDOTLLM_REPO_PATH", raising=False)
    monkeypatch.setenv("FEDOTLLM_REPO_CACHE", str(dataset_source))
    monkeypatch.setenv("EVOLVE_AGENT_TMP", str(tmp_path / "quality-tmp"))

    code = f"""
from dataclasses import replace
from fedotllm.agents.evolve.evaluation.openml_fold import load_fedot_local_ts
from fedotllm.agents.evolve.evaluation.quality_registry import get_dataset
dataset = replace(get_dataset('fedot-ts-temperature'), forecast_horizon=2,
                  data_sha256='{dataset_sha}')
fold = load_fedot_local_ts(dataset)
assert fold['n_train'] == 2
assert fold['n_test'] == 2
assert list(fold['X_train']) == [10.0, 11.0]
assert list(fold['y_test']) == [12.0, 13.0]
"""

    def run_worker(
        _cmd, *, cwd, env, timeout, watchdog_timeout, log_path, resource_check
    ):
        resource_check()
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text("worker reached local TS loader", encoding="utf-8")
        missing_cache_env = dict(env)
        missing_cache_env.pop("FEDOTLLM_REPO_CACHE", None)
        without_cache = subprocess.run(
            [sys.executable, "-c", code],
            cwd=cwd,
            env=missing_cache_env,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        assert without_cache.returncode != 0
        assert "FEDOT data asset not found" in without_cache.stderr
        result = subprocess.run(
            [sys.executable, "-c", code],
            cwd=cwd,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        assert result.returncode == 0, result.stderr or result.stdout
        return WorkerOutcome(returncode=0, stdout=result.stdout, stderr=result.stderr)

    monkeypatch.setattr(fq, "fedot_python", lambda _checkout: sys.executable)
    monkeypatch.setattr(fq, "run_worker", run_worker)
    result = fq.run_quality_side(
        get_dataset("fedot-ts-temperature"),
        checkout=checkout,
        side="patch",
        registry=load_quality_registry(),
    )

    assert result.status == "invalid"  # fake worker intentionally writes no score file
    assert result.metric_observations["worker_log_path"]


def test_quality_cache_path_reaches_real_worker_popen(tmp_path, monkeypatch):
    import hashlib
    import sys

    from fedotllm.agents.evolve.evaluation import fedot_quality as fq
    from fedotllm.agents.evolve.execution.process import run_worker as real_run_worker

    checkout = tmp_path / "FEDOT-runtime"
    checkout.mkdir()
    dataset_source = tmp_path / "FEDOT-data-source"
    data_dir = dataset_source / "examples" / "real_cases" / "data" / "time_series"
    data_dir.mkdir(parents=True)
    source = data_dir / "temperature.csv"
    source.write_text(
        "datetime,value,series_id\n"
        "2020-01-02,11,temp\n2020-01-01,10,temp\n"
        "2020-01-04,13,temp\n2020-01-03,12,temp\n",
        encoding="utf-8",
    )
    dataset_sha = hashlib.sha256(source.read_bytes()).hexdigest()
    monkeypatch.delenv("FEDOTLLM_REPO_PATH", raising=False)
    monkeypatch.setenv("FEDOTLLM_REPO_CACHE", str(dataset_source))
    monkeypatch.setenv("EVOLVE_AGENT_TMP", str(tmp_path / "quality-tmp"))
    monkeypatch.setattr(fq, "fedot_python", lambda _checkout: sys.executable)

    child_code = f"""
import json
import sys
from dataclasses import replace
from pathlib import Path
from fedotllm.agents.evolve.evaluation.openml_fold import load_fedot_local_ts
from fedotllm.agents.evolve.evaluation.quality_registry import get_dataset

spec = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
dataset = replace(get_dataset('fedot-ts-temperature'), forecast_horizon=2,
                  data_sha256='{dataset_sha}')
fold = load_fedot_local_ts(dataset)
assert fold['n_train'] == 2
assert fold['n_test'] == 2
assert list(fold['X_train']) == [10.0, 11.0]
assert list(fold['y_test']) == [12.0, 13.0]
result = {{key: spec.get(key) for key in (
    'side', 'attempt', 'attempt_id', 'registry_identity',
    'evaluation_identity', 'worker_invocation_id',
)}}
result['task_id'] = spec['source_dataset']
result.update(status='ok', score=1.25, duration_s=0.01,
              metric_observations={{'metric_valid': True}})
Path(sys.argv[2]).write_text(json.dumps(result), encoding='utf-8')
"""

    def invoke_worker(command, *, remove_cache=False, **kwargs):
        spec_path = Path(command[command.index("--spec-json") + 1])
        out_path = Path(command[command.index("--out") + 1])
        env = dict(kwargs.pop("env"))
        if remove_cache:
            env.pop("FEDOTLLM_REPO_CACHE", None)
        child_command = [
            sys.executable,
            "-c",
            child_code,
            str(spec_path),
            str(out_path),
        ]
        return real_run_worker(child_command, env=env, **kwargs)

    monkeypatch.setattr(
        fq,
        "run_worker",
        lambda command, **kwargs: invoke_worker(command, remove_cache=True, **kwargs),
    )
    without_cache = fq.run_quality_side(
        get_dataset("fedot-ts-temperature"),
        checkout=checkout,
        side="patch",
        registry=load_quality_registry(),
        proposal_id="cache-popen-test",
    )
    assert without_cache.status == "invalid"
    assert "FEDOT data asset not found" in without_cache.log_tail

    monkeypatch.setattr(
        fq,
        "run_worker",
        lambda command, **kwargs: invoke_worker(command, **kwargs),
    )
    with_cache = fq.run_quality_side(
        get_dataset("fedot-ts-temperature"),
        checkout=checkout,
        side="patch",
        registry=load_quality_registry(),
        proposal_id="cache-popen-test",
    )
    assert with_cache.status == "ok"
    assert with_cache.score == 1.25
    assert with_cache.metric_observations["metric_valid"] is True


def test_quality_worker_passes_opt_in_line_trace_controls(tmp_path, monkeypatch):
    import sys

    from fedotllm.agents.evolve.evaluation import fedot_quality as fq
    from fedotllm.agents.evolve.execution.process import WorkerOutcome

    monkeypatch.setenv("EVOLVE_AGENT_TMP", str(tmp_path / "quality-tmp"))
    monkeypatch.setenv("EVOLVE_TRACE_PYTHON_LINES", "1")
    monkeypatch.setenv("EVOLVE_TRACE_LINE_INTERVAL_SECONDS", "1")

    captured = {}

    def run_worker(
        _cmd, *, cwd, env, timeout, watchdog_timeout, log_path, resource_check
    ):
        captured.update(env)
        resource_check()
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text("worker reached launch boundary", encoding="utf-8")
        return WorkerOutcome(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(fq, "fedot_python", lambda _checkout: sys.executable)
    monkeypatch.setattr(fq, "run_worker", run_worker)
    result = fq.run_quality_side(
        get_dataset("fedot-ts-temperature"),
        checkout=tmp_path / "FEDOT",
        side="patch",
        registry=load_quality_registry(),
    )

    assert captured["EVOLVE_TRACE_PYTHON_LINES"] == "1"
    assert captured["EVOLVE_TRACE_LINE_INTERVAL_SECONDS"] == "1"
    assert result.status == "invalid"  # stub intentionally writes no metric result


def test_quality_worker_passes_opt_in_operation_fit_trace_controls(
    tmp_path, monkeypatch
):
    import sys

    from fedotllm.agents.evolve.evaluation import fedot_quality as fq
    from fedotllm.agents.evolve.execution.process import WorkerOutcome

    monkeypatch.setenv("EVOLVE_AGENT_TMP", str(tmp_path / "quality-tmp"))
    trace_controls = {
        "FEDOT_TRACE_OPERATIONS": "1",
        "FEDOT_TRACE_OPERATIONS_SLOW_SECONDS": "30",
        "FEDOT_TRACE_OPERATIONS_ALL": "1",
        "FEDOT_TRACE_OPERATIONS_MAX_EVENTS": "123",
        "FEDOT_TRACE_RIPSER": "1",
        "FEDOT_TRACE_RIPSER_SLOW_SECONDS": "7",
        "FEDOT_TRACE_RIPSER_ALL": "1",
        "FEDOT_TRACE_RIPSER_MAX_EVENTS": "456",
    }
    for key, value in trace_controls.items():
        monkeypatch.setenv(key, value)
    monkeypatch.delenv("FEDOT_TRACE_OPERATIONS_UNUSED", raising=False)
    captured = {}

    def run_worker(
        _cmd, *, cwd, env, timeout, watchdog_timeout, log_path, resource_check
    ):
        captured.update(env)
        resource_check()
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text("worker reached launch boundary", encoding="utf-8")
        return WorkerOutcome(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(fq, "fedot_python", lambda _checkout: sys.executable)
    monkeypatch.setattr(fq, "run_worker", run_worker)
    result = fq.run_quality_side(
        get_dataset("fedot-ts-temperature"),
        checkout=tmp_path / "FEDOT",
        side="patch",
        registry=load_quality_registry(),
    )

    for key, value in trace_controls.items():
        assert captured[key] == value
    assert captured["FEDOT_EVOLVE_JOB_ID"] == "quality:fedot-ts-temperature:patch:1"
    assert "FEDOT_TRACE_OPERATIONS_UNUSED" not in captured
    assert result.status == "invalid"  # stub intentionally writes no metric result


def test_fedot_local_ts_loader_orders_metocean_encoded_timestamps(
    tmp_path, monkeypatch
):
    import hashlib
    from dataclasses import replace

    from fedotllm.agents.evolve.evaluation.openml_fold import load_fedot_local_ts

    checkout = tmp_path / "FEDOT"
    data_dir = checkout / "examples" / "real_cases" / "data" / "metocean"
    data_dir.mkdir(parents=True)
    source = data_dir / "metocean_data_train.csv"
    source.write_text(
        "datetime,sea_height\n200906180,30\n200906172,10\n200906179,20\n200906181,40\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("FEDOTLLM_REPO_PATH", str(checkout))
    dataset = replace(
        get_dataset("fedot-ts-metocean"),
        forecast_horizon=2,
        data_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
    )
    fold = load_fedot_local_ts(dataset)
    assert list(fold["X_train"]) == [10.0, 20.0]
    assert list(fold["y_test"]) == [30.0, 40.0]


def test_worker_scores_regression_rmse_from_prediction():
    import numpy as np

    from fedotllm.agents.evolve.evaluation._fedot_quality_worker import (
        _score_regression,
    )

    actual = np.array([0.0, 2.0, 4.0])
    predicted = np.array([0.0, 1.0, 5.0])
    assert _score_regression(actual, predicted, "rmse") == pytest.approx(
        0.816496580927726
    )


def test_worker_scores_regression_independently_when_fedot_metric_fails():
    import numpy as np

    from fedotllm.agents.evolve.evaluation._fedot_quality_worker import _holdout_metrics

    class Model:
        prediction = np.array([0.0, 3.0])

        def get_metrics(self, **_kwargs):
            raise ValueError("metric unavailable")

    class Dataset:
        problem = "regression"
        metric = "rmse"

    score, metrics = _holdout_metrics(
        Model(), Dataset(), {"y_test": np.array([0.0, 1.0])}
    )
    assert score == pytest.approx(2**0.5)
    assert metrics["source"] == "sklearn_from_prediction"


def test_hourly_summary_keeps_per_side_search_details_and_log_links():
    from research.evolve.scripts.sync_hour_verdicts import _dataset_rows

    rows = _dataset_rows(
        [
            {
                "spec": {"source_dataset": "fedot-ts-temperature", "metric": "rmse"},
                "stock_status": "ok",
                "patched_status": "invalid",
                "stock_score": 12.0,
                "patched_score": None,
                "stock_detail": "",
                "patched_detail": "search did not start",
                "stock_observations": {
                    "search_ran": True,
                    "was_optimised": True,
                    "worker_log_path": "/snapshot/tmp/temperature-stock.log",
                },
                "patched_observations": {
                    "search_ran": False,
                    "search_detail": "composing_did_not_start",
                    "was_optimised": False,
                    "worker_log_path": "/snapshot/tmp/temperature-patch.log",
                },
            }
        ]
    )

    assert rows[0]["stock_search_ran"] is True
    assert rows[0]["patched_search_detail"] == "composing_did_not_start"
    assert rows[0]["patched_was_optimised"] is False
    assert rows[0]["stock_worker_log_path"].endswith("temperature-stock.log")
    assert rows[0]["patched_worker_log_path"].endswith("temperature-patch.log")
    assert rows[0]["patched_detail"] == "search did not start"


def test_hourly_candidate_report_shows_task_metrics_and_disposition(tmp_path):
    from research.evolve.scripts.sync_hour_verdicts import (
        _queue_meta,
        render_md,
        summarize,
        write_verdict_files,
    )

    queue = tmp_path / "quality_queue"
    queue.mkdir()
    proposal = {
        "candidate_id": "candidate-report-1",
        "file_path": "fedot/core/operations/evaluation/regression.py",
        "status": "drop",
        "reason": "no_quality_gain",
        "hypothesis": {
            "id": "h-17",
            "claim": "Avoid redundant regression transforms",
            "expected_effect": "Lower RMSE",
        },
        "quality_scope": {
            "problem_families": ["regression"],
            "reasons": ["path:regression.py"],
        },
        "task_ids": ["reg-a", "reg-b"],
        "quality_message": "Не принимаем: прироста нет на двух задачах.",
    }
    (queue / "candidate-report-1.json").write_text(
        json.dumps(proposal), encoding="utf-8"
    )

    journal = [
        {
            "event": "fedot_quality",
            "candidate": "candidate-report-1",
            "decision": {"keep": False, "reason": "no_quality_gain"},
            "jobs": [
                {
                    "spec": {
                        "source_dataset": "reg-a",
                        "metric": "rmse",
                        "higher_is_better": False,
                    },
                    "stock_status": "ok",
                    "patched_status": "ok",
                    "stock_score": 10.0,
                    "patched_score": 9.8,
                },
                {
                    "spec": {
                        "source_dataset": "reg-b",
                        "metric": "rmse",
                        "higher_is_better": False,
                    },
                    "stock_status": "ok",
                    "patched_status": "ok",
                    "stock_score": 5.0,
                    "patched_score": 5.1,
                },
            ],
        }
    ]
    summary = summarize(journal, queue)
    candidate = summary["candidates"]["candidate-report-1"]
    assert candidate["hypothesis"] == proposal["hypothesis"]
    assert candidate["quality_scope"] == proposal["quality_scope"]
    assert candidate["task_ids"] == proposal["task_ids"]
    assert candidate["quality_message"] == proposal["quality_message"]
    assert "Avoid redundant regression transforms" in render_md(summary)
    assert "Не принимаем: прироста нет на двух задачах." in render_md(summary)
    assert "| `reg-a` | rmse | ok | ok | 10 | 9.8 | 0.2 |" in render_md(summary)
    assert "| `reg-b` | rmse | ok | ok | 5 | 5.1 | -0.1 |" in render_md(summary)

    output = tmp_path / "verdicts"
    output.mkdir()
    verdict = write_verdict_files(summary, [], _queue_meta(queue), output)[0]
    payload = json.loads(verdict.read_text(encoding="utf-8"))
    assert payload["hypothesis"] == proposal["hypothesis"]
    assert payload["quality_scope"] == proposal["quality_scope"]
    assert payload["task_ids"] == proposal["task_ids"]
    assert payload["quality_message"] == proposal["quality_message"]


def test_worker_scores_roc_auc_from_predict_proba_without_labels():
    import numpy as np

    from fedotllm.agents.evolve.evaluation._fedot_quality_worker import (
        _score_classification,
    )

    y = np.array([1, 0, 1, 0])
    proba = np.array([[0.1, 0.9], [0.8, 0.2], [0.2, 0.8], [0.7, 0.3]])
    score = _score_classification(y, proba, "roc_auc")
    assert score == 1.0


def test_worker_classification_predict_path_skips_labels():
    from fedotllm.agents.evolve.evaluation._fedot_quality_worker import _predict_holdout

    class Dataset:
        problem = "classification"

    class Model:
        def __init__(self):
            self.calls = []

        def predict(self, features):
            self.calls.append(("predict", features))
            raise AssertionError("labels predict must not run for classification")

        def predict_proba(self, features):
            self.calls.append(("predict_proba", features))
            return features

    model = Model()
    path = _predict_holdout(model, Dataset(), {"X_test": "fold-x"})
    assert path == "predict_proba"
    assert model.calls == [("predict_proba", "fold-x")]


def test_quality_pair_reuses_finished_sides_after_restart(monkeypatch):
    from pathlib import Path

    import fedotllm.agents.evolve.evaluation.fedot_quality as quality
    from fedotllm.agents.evolve.evaluation.quality_registry import get_dataset
    from fedotllm.agents.evolve.types import ScoreResult

    task_id = "fedot-ts-beer"
    stock = ScoreResult(task_id=task_id, status="ok", score=0.81, cmd="cached stock")
    patched = ScoreResult(task_id=task_id, status="ok", score=0.83, cmd="cached patch")

    def should_not_run(*_args, **_kwargs):
        raise AssertionError("completed task sides must be restored from the journal")

    monkeypatch.setattr(quality, "run_quality_side", should_not_run)
    events = []
    result = quality.run_quality_pair(
        get_dataset(task_id),
        stock_checkout=Path("/stock"),
        patch_checkout=Path("/patch"),
        prior_side_results={(task_id, "stock"): stock, (task_id, "patch"): patched},
        prior_attempt_counts={(task_id, "stock"): 1, (task_id, "patch"): 1},
        on_side_event=lambda _spec, side, phase, score, attempt: events.append(
            (side, phase, score.score, attempt)
        ),
    )

    assert result["stock_result"].score == 0.81
    assert result["patched_result"].score == 0.83
    assert events == [
        ("stock", "reused", 0.81, 1),
        ("patch", "reused", 0.83, 1),
    ]


def test_quality_pair_does_not_retry_timeout_or_deterministic_patch_crash(monkeypatch):
    from pathlib import Path

    import fedotllm.agents.evolve.evaluation.fedot_quality as quality
    from fedotllm.agents.evolve.evaluation.quality_registry import get_dataset
    from fedotllm.agents.evolve.types import ScoreResult

    task_id = "fedot-ts-beer"
    calls = []

    def fake_side(_dataset, *, side, **_kwargs):
        calls.append(side)
        if side == "stock":
            return ScoreResult(task_id=task_id, status="timeout", score=float("nan"))
        return ScoreResult(
            task_id=task_id,
            status="crash",
            score=float("nan"),
            detail="patched code raised ValueError on this dataset",
        )

    monkeypatch.setattr(quality, "run_quality_side", fake_side)
    result = quality.run_quality_pair(
        get_dataset(task_id),
        stock_checkout=Path("/stock"),
        patch_checkout=Path("/patch"),
    )

    assert calls == ["stock", "patch"]
    assert result["stock_result"].status == "timeout"
    assert result["patched_result"].status == "crash"


def test_quality_pair_never_retries_timeout_with_transient_marker(monkeypatch):
    from pathlib import Path

    import fedotllm.agents.evolve.evaluation.fedot_quality as quality
    from fedotllm.agents.evolve.evaluation.quality_registry import get_dataset
    from fedotllm.agents.evolve.types import ScoreResult

    task_id = "fedot-ts-beer"
    calls = []

    def fake_side(_dataset, *, side, **_kwargs):
        calls.append(side)
        if side == "stock":
            return ScoreResult(
                task_id=task_id,
                status="timeout",
                score=float("nan"),
                detail="task_timeout after 3600s",
                log_tail="ConnectionError: transient backend reset",
            )
        return ScoreResult(task_id=task_id, status="ok", score=0.75)

    monkeypatch.setattr(quality, "run_quality_side", fake_side)
    result = quality.run_quality_pair(
        get_dataset(task_id),
        stock_checkout=Path("/stock"),
        patch_checkout=Path("/patch"),
    )

    assert calls == ["stock", "patch"]
    assert result["stock_result"].status == "timeout"
    assert result["patched_result"].score == 0.75


def test_quality_jobs_cap_concurrent_datasets_by_cpu_quota(monkeypatch):
    import threading
    import time

    import fedotllm.agents.evolve.evaluation.fedot_quality as quality
    from fedotllm.agents.evolve.evaluation.quality_registry import load_quality_registry

    guard = threading.Lock()
    active = 0
    maximum = 0

    def fake_pair(task_id, **_kwargs):
        nonlocal active, maximum
        with guard:
            active += 1
            maximum = max(maximum, active)
        time.sleep(0.03)
        with guard:
            active -= 1
        return {"spec": {"source_dataset": task_id}}

    monkeypatch.setattr(quality, "run_quality_pair", fake_pair)
    ids = tuple(f"task-{index}" for index in range(8))
    rows = quality.run_quality_jobs(
        stock_checkout=Path("/stock"),
        patch_checkout=Path("/patch"),
        task_ids=ids,
        n_jobs=4,
        cpu_quota=28,
        registry=load_quality_registry(),
    )

    assert maximum == 7
    assert [row["spec"]["source_dataset"] for row in rows] == list(ids)


def test_artifact_only_worker_stages_skip_cpu_sampling(tmp_path, monkeypatch):
    from fedotllm.agents.evolve.evaluation import _fedot_quality_worker as worker

    monkeypatch.setattr(
        worker, "_read_cpu_counters", lambda: pytest.fail("CPU counters were read")
    )
    artifact = tmp_path / "stages.json"
    timings = worker._StageTimings(artifact, cpu_accounting_enabled=False)
    with timings.measure("fit"):
        assert artifact.exists()
    state = json.loads(artifact.read_text())
    assert state["cpu_accounting"]["source"] == "disabled_by_profile"
    assert state["stage_timings"]["fit"]["status"] == "end"


def test_archived_patch_parser_retains_stock_prefix_compatibility(tmp_path):
    from fedotllm.agents.evolve.execution.patch import apply_patch, parse_unified_hunks
    from fedotllm.agents.evolve.types import PatchCandidate

    checkout = tmp_path / "exp"
    target = checkout / "fedot" / "core" / "data" / "merge" / "data_merger.py"
    target.parent.mkdir(parents=True)
    target.write_text(
        "common_predicts = [output.predict[:predict_len] for output in self.outputs]\n",
        encoding="utf-8",
    )
    edits = parse_unified_hunks(
        "--- stock/fedot/core/data/merge/data_merger.py\n"
        "+++ patched/fedot/core/data/merge/data_merger.py\n"
        "@@ -1 +1 @@\n"
        "-common_predicts = [output.predict[:predict_len] for output in self.outputs]\n"
        "+common_predicts = [output.predict[-predict_len:] for output in self.outputs]\n"
    )
    assert apply_patch(
        checkout, PatchCandidate("tail-merge", edits[0].file_path, edits=edits)
    )
    assert "predict[-predict_len:]" in target.read_text(encoding="utf-8")
