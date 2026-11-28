"""Regression checks for unattended queue completion and durable recovery."""

import json
import os
from pathlib import Path
import sys
from dataclasses import replace

import pytest

from fedotllm.agents.evolve.evaluation.quality_registry import load_quality_registry
from fedotllm.agents.evolve.storage import journal as storage


QUALITY_PROTOCOL_FIXTURE = """\
import json
from pathlib import Path
import os
import signal
import sys
import time

spec = json.loads(Path(sys.argv[sys.argv.index("--spec-json") + 1]).read_text())
out = Path(sys.argv[sys.argv.index("--out") + 1])
root = Path(__file__).parent
mode = (root / "fixture-mode").read_text()
print("fixture worker entered", flush=True)
with (root / "calls.jsonl").open("a") as handle:
    handle.write(json.dumps({"dataset": spec["source_dataset"], "side": spec["side"]}) + "\\n")
if mode == "stage_corrupt":
    out.with_suffix(".stages.json").write_text('{"last_stage":')
    time.sleep(30)
elif mode == "signal":
    os.kill(os.getpid(), signal.SIGKILL)
elif mode == "mixed" and spec["source_dataset"] == "fedot-ts-australia":
    print("fixture import failure", flush=True)
    raise SystemExit(7)
elif mode == "mixed" and spec["source_dataset"] == "fedot-ts-beer":
    out.write_text('{"status":')
elif mode == "mixed" and spec["source_dataset"] == "fedot-ts-arctic":
    time.sleep(30)
elif mode == "mixed":
    payload = {"status": "ok", "score": 0.75,
        "metric_observations": {"metric_valid": True}}
    payload.update({key: spec.get(key) for key in (
        "side", "attempt", "attempt_id", "registry_identity", "evaluation_identity", "worker_invocation_id")})
    payload["task_id"] = spec["source_dataset"]
    out.write_text(json.dumps(payload))
else:
    raw = (root / "fixture-payload").read_bytes()
    try:
        payload = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError):
        out.write_bytes(raw)
    else:
        if isinstance(payload, dict):
            payload.update({key: spec.get(key) for key in (
                "side", "attempt", "attempt_id", "registry_identity", "evaluation_identity", "worker_invocation_id")})
            payload["task_id"] = spec["source_dataset"]
        out.write_text(json.dumps(payload))
"""


def _protocol_fixture(
    tmp_path, monkeypatch, *, mode="payload", payload=b"{}", watchdog=5
):
    from fedotllm.agents.evolve.evaluation import fedot_quality as quality

    (tmp_path / "quality_protocol_fixture.py").write_text(QUALITY_PROTOCOL_FIXTURE)
    (tmp_path / "fixture-mode").write_text(mode)
    (tmp_path / "fixture-payload").write_bytes(payload)
    monkeypatch.setenv("FEDOTLLM_REPO_PYTHON", sys.executable)
    monkeypatch.setenv("EVOLVE_AGENT_TMP", str(tmp_path / "artifacts"))
    monkeypatch.setenv("EVOLVE_QUALITY_STOCK_CACHE", str(tmp_path / "stock_cache"))
    monkeypatch.setattr(quality, "WORKER_MODULE", "quality_protocol_fixture")
    return quality, replace(load_quality_registry(), watchdog_seconds=watchdog)


@pytest.mark.parametrize(
    "payload",
    [
        b'{"status":',
        b"[]",
        b"null",
        b"\xff",
        b'{"status":"ok","score":0.9,"duration_s":"bad"}',
        b'{"status":"ok","score":0.9,"metric_observations":{}}',
        b'{"status":"ok","score":0.9,"metric_observations":{"metric_valid":false}}',
        b'{"status":"ok","score":0.9,"metric_observations":7}',
        b'{"status":"ok","score":0.9,"duration_s":-1}',
        b'{"status":"ok","score":0.9,"duration_s":1e999}',
        b'{"status":"unexpected","score":0.9}',
        b'{"status":"ok","score":true}',
        b'{"status":"ok","score":[]}',
        b'{"status":"ok","score":"bad"}',
        b'{"status":"ok","score":1e999}',
        b'{"status":"ok","score":null}',
        b"{}",
    ],
)
def test_malformed_real_worker_result_becomes_invalid_with_saved_log(
    tmp_path, monkeypatch, payload
):
    quality, registry = _protocol_fixture(tmp_path, monkeypatch, payload=payload)
    result = quality.run_quality_side(
        "fedot-ts-beer", checkout=tmp_path, side="patch", registry=registry
    )
    assert result.status == "invalid"
    assert "worker result" in result.detail
    assert "quality-out-" in result.detail
    assert "fixture worker entered" in result.log_tail
    assert Path(result.metric_observations["worker_log_path"]).is_file()
    saved = Path(result.metric_observations["worker_result_path"]).read_bytes()
    try:
        original = json.loads(payload)
    except (UnicodeDecodeError, json.JSONDecodeError):
        assert saved == payload
    else:
        saved_payload = json.loads(saved)
        if isinstance(original, dict):
            assert {key: saved_payload.get(key) for key in original} == original
        else:
            assert saved_payload == original


def test_malformed_stock_cache_is_recomputed_instead_of_stopping_measurement(
    tmp_path, monkeypatch
):
    quality, registry = _protocol_fixture(
        tmp_path,
        monkeypatch,
        payload=b'{"status":"ok","score":0.75,"metric_observations":{"metric_valid":true}}',
    )
    first = quality.run_quality_side(
        "fedot-ts-beer", checkout=tmp_path, side="stock", registry=registry
    )
    assert first.status == "ok"
    cache = next((tmp_path / "stock_cache").glob("*.json"))
    payload = json.loads(cache.read_text())
    payload["duration_s"] = "broken metadata"
    cache.write_text(json.dumps(payload))
    next_result = quality.run_quality_side(
        "fedot-ts-beer", checkout=tmp_path, side="stock", registry=registry
    )
    assert next_result.status == "ok"
    assert not next_result.metric_observations.get("cache_hit")
    assert len((tmp_path / "calls.jsonl").read_text().splitlines()) == 2


@pytest.mark.parametrize("field", ["task_id", "side", "attempt_id"])
def test_stock_cache_with_contradictory_producer_is_recomputed(
    tmp_path, monkeypatch, field
):
    quality, registry = _protocol_fixture(
        tmp_path,
        monkeypatch,
        payload=b'{"status":"ok","score":0.75,"metric_observations":{"metric_valid":true}}',
    )
    options = {"checkout": tmp_path, "side": "stock", "registry": registry}
    first = quality.run_quality_side("fedot-ts-beer", proposal_id="owner", **options)
    assert first.status == "ok"
    cache = next((tmp_path / "stock_cache").glob("*.json"))
    payload = json.loads(cache.read_text())
    payload[field] = {
        "task_id": "fedot-ts-arctic",
        "side": "patch",
        "attempt_id": "owner:fedot-ts-beer:patch:1",
    }[field]
    cache.write_text(json.dumps(payload))

    result = quality.run_quality_side(
        "fedot-ts-beer", proposal_id="consumer", **options
    )

    assert result.status == "ok"
    assert not result.metric_observations.get("cache_hit")
    assert len((tmp_path / "calls.jsonl").read_text().splitlines()) == 2


def test_successful_worker_result_survives_until_the_side_event_is_persisted(
    tmp_path, monkeypatch
):
    quality, registry = _protocol_fixture(
        tmp_path,
        monkeypatch,
        payload=b'{"status":"ok","score":0.75,"duration_s":0.2,"metric_observations":{"metric_valid":true}}',
    )
    result = quality.run_quality_side(
        "fedot-ts-beer",
        checkout=tmp_path,
        side="patch",
        registry=registry,
        proposal_id="candidate-a",
        attempt=1,
    )

    result_path = Path(result.metric_observations["worker_result_path"])
    assert result.status == "ok"
    assert result_path.is_file()


def test_quality_job_retains_final_worker_result_and_spec_for_audit(
    tmp_path, monkeypatch
):
    quality, registry = _protocol_fixture(
        tmp_path,
        monkeypatch,
        payload=b'{"status":"ok","score":0.75,"duration_s":0.2,"metric_observations":{"metric_valid":true}}',
    )
    source = tmp_path
    finished = []
    rows = quality.run_quality_jobs(
        stock_checkout=source,
        patch_checkout=source,
        task_ids=("fedot-ts-beer",),
        n_jobs=1,
        cpu_quota=1,
        registry=registry,
        on_side_event=lambda spec, side, event, result, attempt: finished.append(
            (spec, side, event, result)
        )
        if event == "finished"
        else None,
    )

    assert len(rows) == 1
    assert len(finished) == 2
    for spec, _side, _event, result in finished:
        assert Path(result.metric_observations["worker_result_path"]).is_file()
        paths = result.metric_observations["worker_paths"]
        assert Path(paths["worker_spec_path"]).is_file()


def test_corrupt_stage_snapshot_preserves_real_worker_timeout(tmp_path, monkeypatch):
    quality, registry = _protocol_fixture(
        tmp_path, monkeypatch, mode="stage_corrupt", watchdog=0.3
    )
    result = quality.run_quality_side(
        "fedot-ts-beer", checkout=tmp_path, side="patch", registry=registry
    )
    assert result.status == "timeout"
    assert "stage_status_error" in result.metric_observations
    assert Path(result.metric_observations["stage_status_path"]).is_file()


def test_worker_signal_is_reported_without_assuming_memory_failure(
    tmp_path, monkeypatch
):
    import signal

    quality, registry = _protocol_fixture(tmp_path, monkeypatch, mode="signal")

    result = quality.run_quality_side(
        "fedot-ts-beer", checkout=tmp_path, side="patch", registry=registry
    )

    assert result.status == "invalid"
    assert result.metric_observations["worker_signal"] == signal.SIGKILL
    assert result.metric_observations["failure_kind"] == "worker_signal"


def test_real_worker_failure_and_timeout_do_not_prevent_the_next_dataset_pair(
    tmp_path, monkeypatch
):
    quality, registry = _protocol_fixture(
        tmp_path, monkeypatch, mode="mixed", watchdog=0.3
    )
    events = []
    results = quality.run_quality_jobs(
        stock_checkout=tmp_path,
        patch_checkout=tmp_path,
        task_ids=(
            "fedot-ts-beer",
            "fedot-ts-arctic",
            "fedot-ts-australia",
            "fedot-ts-traffic",
        ),
        n_jobs=4,
        cpu_quota=4,
        registry=registry,
        on_side_event=lambda spec, side, event, result, attempt: events.append(
            (
                spec["source_dataset"],
                side,
                event,
                result.status if result else None,
                attempt,
            )
        ),
    )
    assert [row["stock_result"].status for row in results] == [
        "invalid",
        "timeout",
        "invalid",
        "ok",
    ]
    assert [row["patched_result"].status for row in results] == [
        "invalid",
        "timeout",
        "invalid",
        "ok",
    ]
    assert "worker exit 7" in results[2]["stock_result"].detail
    assert "fixture import failure" in results[2]["stock_result"].log_tail
    finished = [event for event in events if event[2] == "finished"]
    assert len(finished) == 8
    assert max(event[4] for event in finished) == 1
    spawned = [event for event in events if event[2] == "spawned"]
    assert len(spawned) == 8
    assert {(event[0], event[1]) for event in spawned} == {
        (dataset, side)
        for dataset in (
            "fedot-ts-beer",
            "fedot-ts-arctic",
            "fedot-ts-australia",
            "fedot-ts-traffic",
        )
        for side in ("stock", "patch")
    }
    calls = [
        json.loads(line) for line in (tmp_path / "calls.jsonl").read_text().splitlines()
    ]
    assert len(calls) == 8
    assert calls[-1] == {"dataset": "fedot-ts-traffic", "side": "patch"}


def test_failed_append_rolls_back_only_its_partial_bytes(tmp_path, monkeypatch):
    path = tmp_path / "quality_jobs.jsonl"
    storage.append_journal(path, {"event": "previous"})
    original = path.read_bytes()
    real_write = os.write
    calls = []

    def failing_write(fd, data):
        calls.append(True)
        if len(calls) == 1:
            return real_write(fd, data[:7])
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(storage.os, "write", failing_write)
    with pytest.raises(OSError, match="No space"):
        storage.append_journal(path, {"event": "new"})
    assert path.read_bytes() == original


def test_paired_workers_use_the_stock_python_even_when_copy_has_no_venv(
    tmp_path, monkeypatch
):
    from fedotllm.agents.evolve.evaluation import fedot_quality as quality
    from fedotllm.agents.evolve.types import ScoreResult

    source = tmp_path / "source"
    python = source / ".venv/bin/python"
    python.parent.mkdir(parents=True)
    python.touch()
    patch = tmp_path / "experiment"
    patch.mkdir()
    launched = []

    def side(dataset, *, python_executable=None, **_kwargs):
        launched.append(python_executable)
        return ScoreResult(dataset.task_id, "ok", 1.0)

    monkeypatch.delenv("FEDOTLLM_REPO_PYTHON", raising=False)
    monkeypatch.setattr(quality, "run_quality_side", side)
    quality.run_quality_pair(
        "fedot-ts-beer", stock_checkout=source, patch_checkout=patch
    )
    assert launched == [str(python), str(python)]


def test_nonzero_worker_exit_cannot_return_a_successful_metric(tmp_path, monkeypatch):
    from fedotllm.agents.evolve.evaluation import fedot_quality as quality
    from fedotllm.agents.evolve.execution.process import WorkerOutcome

    def failed_worker(command, **_kwargs):
        output = Path(command[command.index("--out") + 1])
        spec = json.loads(Path(command[command.index("--spec-json") + 1]).read_text())
        payload = {
            key: spec.get(key)
            for key in (
                "side",
                "attempt",
                "attempt_id",
                "registry_identity",
                "evaluation_identity",
                "worker_invocation_id",
            )
        }
        payload.update(task_id=spec["source_dataset"], status="ok", score=0.9)
        output.write_text(json.dumps(payload))
        return WorkerOutcome(7, "failed after writing output", "")

    monkeypatch.setenv("EVOLVE_AGENT_TMP", str(tmp_path / "artifacts"))
    monkeypatch.setattr(quality, "run_worker", failed_worker)
    result = quality.run_quality_side("fedot-ts-beer", checkout=tmp_path, side="patch")
    assert result.status != "ok"
    assert "7" in result.detail


def test_diagnose_reports_interrupted_attempt_without_metric(tmp_path):
    from datetime import datetime
    from fedotllm.agents.evolve.controller.diagnose import diagnose_run

    workspace = tmp_path / "run"
    (workspace / "quality_queue").mkdir(parents=True)
    (workspace / "logs").mkdir()
    journal = workspace / "quality_jobs.jsonl"
    storage.append_journal(
        journal,
        {
            "event": "quality_task_side_interrupted",
            "candidate": "a",
            "task_id": "fedot-ts-beer",
            "side": "stock",
            "attempt": 1,
            "attempt_id": "a:fedot-ts-beer:stock:1",
            "registry_identity": "v1",
            "result": {
                "status": "crash",
                "metric_observations": {
                    "failure_kind": "controller_interrupted",
                    "metric_valid": False,
                },
            },
        },
    )
    (workspace / "logs/service_status.json").write_text(
        json.dumps(
            {
                "state": "running",
                "child_running": False,
                "active_child": None,
                "heartbeat_at": "2026-10-05T11:59:00+00:00",
            }
        )
    )
    (workspace / "quality_queue/candidate-a.json").write_text(
        json.dumps(
            {
                "candidate_id": "a",
                "proposal_id": "a",
                "task_ids": ["fedot-ts-beer"],
            }
        )
    )
    (workspace / "quality_jobs.jsonl").write_bytes(journal.read_bytes())
    report = diagnose_run(
        workspace, now=datetime.fromisoformat("2026-10-05T12:00:00+00:00")
    )
    assert report["worker_checks"] == []
    assert report["dataset_checks"][0]["result_status"] == "crash"
    assert report["dataset_checks"][0]["metric_state"] == "missing"


def test_registry_profile_bounds_quality_worker_and_enters_cache_identity():
    from fedotllm.agents.evolve.evaluation.fedot_quality import stock_cache_identity
    from fedotllm.agents.evolve.evaluation.quality_registry import job_spec

    registry = load_quality_registry()
    dataset = next(
        item for item in registry.datasets if item.problem == "ts_forecasting"
    )
    spec = job_spec(dataset, registry=registry)
    assert spec["watchdog_seconds"] == 10800
    assert spec["max_pipeline_fit_policy"] == "per-cv-fold-v1"
    assert spec["cv_folds"] == 3
    assert spec["timeout_seconds"] == 5400
    assert spec["fedot_search_budget_seconds"] == 4500
    assert spec["timeout_minutes"] == 75.0
    assert spec["max_pipeline_fit_time_seconds"] == 500
    assert spec["max_pipeline_evaluation_time_seconds"] == 1500
    assert spec["max_pipeline_evaluation_policy"] == "per-cv-candidate-v1"
    identity = stock_cache_identity(dataset, registry)
    assert identity["watchdog_seconds"] == 10800
    assert identity["max_pipeline_fit_policy"] == "per-cv-fold-v1"
    assert identity["fedot_search_budget_seconds"] == 4500
    assert identity["max_pipeline_fit_time_seconds"] == 500
