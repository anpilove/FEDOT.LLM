"""Physical workers never consume a previous run's files or cache namespace."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from fedotllm.agents.evolve.evaluation import fedot_quality as quality
from fedotllm.agents.evolve.evaluation.quality_registry import load_quality_registry


@pytest.fixture
def protocol(tmp_path, monkeypatch):
    # Exercise a real subprocess and its real spec/result files, without ML.
    script = tmp_path / "isolation_protocol.py"
    script.write_text("""import json, os, sys, time
from pathlib import Path
spec = json.loads(Path(sys.argv[sys.argv.index('--spec-json') + 1]).read_text())
out = Path(sys.argv[sys.argv.index('--out') + 1])
identity = {k: spec.get(k) for k in ('side', 'attempt', 'attempt_id', 'registry_identity', 'evaluation_identity', 'worker_invocation_id')}
identity['task_id'] = spec['source_dataset']
mode_path = Path(__file__).with_name('isolation-mode')
mode = mode_path.read_text() if mode_path.exists() else 'ok'
if mode == 'delay' and spec['side'] == 'stock':
    time.sleep(0.2)
if mode == 'timeout':
    time.sleep(30)
if mode.startswith('stale'):
    identity['worker_invocation_id'] = 'previous-invocation'
payload = dict(identity, status='crash' if mode == 'stale-crash' else 'ok', score=0.75, metric_observations={'metric_valid': True})
if mode == 'stale-crash':
    payload.update(failure_kind='storage_error', detail='No space left on device')
payload['metric_observations']['child_artifact_root'] = os.environ.get('EVOLVE_AGENT_TMP')
payload['metric_observations']['child_stock_cache_root'] = os.environ.get('EVOLVE_QUALITY_STOCK_CACHE')
payload['metric_observations']['dataset_environment'] = {name: os.environ.get(name) for name in ('EVOLVE_OPENML_CACHE', 'EVOLVE_QUALITY_DATA_CACHE', 'SKLEARN_DATA', 'EVOLVE_QUALITY_DATA_OFFLINE')}
out.write_text(json.dumps(payload))
""")
    monkeypatch.setenv("FEDOTLLM_REPO_PYTHON", sys.executable)
    monkeypatch.setenv("EVOLVE_AGENT_TMP", str(tmp_path / "global-artifacts"))
    monkeypatch.setenv("EVOLVE_QUALITY_STOCK_CACHE", str(tmp_path / "global-cache"))
    monkeypatch.setattr(quality, "WORKER_MODULE", "isolation_protocol")
    return tmp_path


def test_repeating_same_logical_attempt_uses_fresh_physical_paths(protocol):
    first = quality.run_quality_side(
        "fedot-ts-beer", checkout=protocol, side="patch", proposal_id="same"
    )
    second = quality.run_quality_side(
        "fedot-ts-beer", checkout=protocol, side="patch", proposal_id="same"
    )
    assert first.status == second.status == "ok"
    paths = [Path(r.metric_observations["worker_result_path"]) for r in (first, second)]
    assert paths[0] != paths[1]
    assert all(p.is_file() for p in paths)
    assert (
        first.metric_observations["worker_invocation_id"]
        != second.metric_observations["worker_invocation_id"]
    )


@pytest.mark.parametrize("mode", ["stale-ok", "stale-crash"])
def test_stale_structured_payload_rejected_before_storage_detection(
    protocol, monkeypatch, mode
):
    # Trusting any status before checking the nonce can attribute an old disk
    # failure to the new physical worker and stop the whole controller.
    (protocol / "isolation-mode").write_text(mode)
    result = quality.run_quality_side("fedot-ts-beer", checkout=protocol, side="patch")
    assert result.status == "invalid"
    assert result.metric_observations["failure_kind"] == "worker_identity_mismatch"
    assert (
        "worker_invocation_id" in result.metric_observations["identity_mismatch_fields"]
    )


def test_concurrent_explicit_roots_isolate_artifacts_and_stock_cache(protocol):
    def evaluate(name):
        return quality.run_quality_side(
            "fedot-ts-beer",
            checkout=protocol,
            side="stock",
            artifact_root=protocol / name / "worker_artifacts",
            stock_cache_root=protocol / name / "stock_cache",
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = pool.map(evaluate, ("one", "two"))
    for name, result in zip(("one", "two"), (first, second)):
        assert result.status == "ok"
        observations = result.metric_observations
        assert Path(observations["worker_result_path"]).is_relative_to(
            protocol / name / "worker_artifacts"
        )
        assert observations["child_stock_cache_root"] == str(
            protocol / name / "stock_cache"
        )
        assert Path(observations["child_artifact_root"]).is_relative_to(
            protocol / name / "worker_artifacts"
        )
        assert list((protocol / name / "stock_cache").glob("*.json"))
    assert not (protocol / "global-cache").exists()


def test_checked_dataset_cache_routes_reach_the_physical_worker(protocol, monkeypatch):
    expected = {
        "EVOLVE_OPENML_CACHE": str(protocol / "openml"),
        "EVOLVE_QUALITY_DATA_CACHE": str(protocol / "splits"),
        "SKLEARN_DATA": str(protocol / "sklearn"),
        "EVOLVE_QUALITY_DATA_OFFLINE": "1",
    }
    for name, value in expected.items():
        monkeypatch.setenv(name, value)
    result = quality.run_quality_side("fedot-ts-beer", checkout=protocol, side="patch")
    assert result.status == "ok"
    assert result.metric_observations["dataset_environment"] == expected


def test_parent_timeout_manifest_and_result_carry_exact_invocation(protocol):
    from dataclasses import replace

    (protocol / "isolation-mode").write_text("timeout")
    result = quality.run_quality_side(
        "fedot-ts-beer",
        checkout=protocol,
        side="patch",
        registry=replace(load_quality_registry(), watchdog_seconds=0.15),
    )
    assert result.status == "timeout"
    observations = result.metric_observations
    manifest = json.loads(Path(observations["timeout_manifest_path"]).read_text())
    assert observations["worker_invocation_id"] == manifest["worker_invocation_id"]
    assert (
        observations["worker_paths"]["worker_invocation_id"]
        == manifest["worker_invocation_id"]
    )
    assert (
        observations["worker_paths"]["worker_result_path"]
        == manifest["worker_result_path"]
    )


@pytest.mark.parametrize("asynchronous", [False, True])
def test_shared_stock_result_retains_original_worker_plan(protocol, asynchronous):
    import threading

    (protocol / "isolation-mode").write_text("delay")
    barrier = threading.Barrier(2)
    events = []
    compute = ThreadPoolExecutor(max_workers=2)

    def evaluate(name):
        def record(spec, side, phase, result, attempt):
            events.append((name, side, phase, dict(spec["worker_paths"])))
            if side == "stock" and phase == "started":
                barrier.wait(timeout=3)

        kwargs = {}
        if asynchronous:
            kwargs["submit_compute"] = lambda work, **_options: compute.submit(work)
        runner = (
            quality._run_quality_pair_async
            if asynchronous
            else quality.run_quality_pair
        )
        result = runner(
            "fedot-ts-beer",
            stock_checkout=protocol,
            patch_checkout=protocol,
            proposal_id=name,
            on_side_event=record,
            artifact_root=protocol / "shared-artifacts",
            stock_cache_root=protocol / "shared-cache",
            **kwargs,
        )
        return result.result(timeout=5) if asynchronous else result

    with ThreadPoolExecutor(max_workers=2) as pool:
        rows = list(pool.map(evaluate, ("owner-or-waiter-a", "owner-or-waiter-b")))
    compute.shutdown()
    stocks = [r["stock_result"].metric_observations for r in rows]
    assert sum(bool(s.get("singleflight_shared")) for s in stocks) == 1
    assert stocks[0]["worker_paths"] == stocks[1]["worker_paths"]
    spawns = [e for e in events if e[1:3] == ("stock", "spawned")]
    assert len(spawns) == 1
    assert spawns[0][3] == stocks[0]["worker_paths"]
    starts = [e[3] for e in events if e[1:3] == ("stock", "started")]
    assert starts[0]["worker_invocation_id"] != starts[1]["worker_invocation_id"]
