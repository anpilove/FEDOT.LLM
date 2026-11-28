"""The supervisor manages one known child without making study decisions."""

from argparse import Namespace
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from fedotllm.agents.evolve.controller import supervisor
from fedotllm.agents.evolve.execution.process import run_worker


@pytest.fixture
def named_controller(tmp_path, monkeypatch):
    source = tmp_path / "FEDOT"
    source.mkdir()
    workspace = tmp_path / "study"
    control_root = tmp_path / "control"
    script = tmp_path / "named_controller.py"
    script.write_text(
        "import os, sys, time\n"
        "print('controller ready', flush=True)\n"
        "time.sleep(float(sys.argv[1]))\n"
    )
    protocol = SimpleNamespace(study_id="fixture-study", hash="fixture-protocol")
    monkeypatch.setattr(
        supervisor, "check_service_options", lambda *args: "fixture-release"
    )
    monkeypatch.setattr(
        supervisor,
        "service_inputs",
        lambda *args: (protocol, source, workspace, control_root),
    )

    def run(args, delay):
        def external(command, **kwargs):
            assert command[1:5] == ["-B", "-m", "fedotllm.agents.evolve", "resume"]
            assert "--apply" in command
            assert kwargs["cwd"].is_relative_to(control_root / "logs")
            return run_worker([sys.executable, str(script), str(delay)], **kwargs)

        monkeypatch.setattr(supervisor, "run_worker", external)
        return supervisor.run_service(args)

    args = Namespace(
        action="resume",
        protocol=tmp_path / "protocol.json",
        workspace=workspace,
        control_root=control_root,
        duration_seconds=1,
        poll_seconds=0.02,
    )
    return args, run


def test_supervisor_deadline_is_a_lifecycle_result_and_keeps_attempt_log(
    named_controller,
):
    args, run = named_controller
    state, code = run(args, delay=30)
    assert code == 124
    assert state["state"] == "timed_out" and state["child_running"] is False
    assert state["pid"] > 0
    assert "controller ready" in Path(state["log"]).read_text()
    assert json.loads((args.control_root / supervisor.STATUS_PATH).read_text()) == state
    assert not args.workspace.exists()
    assert not (args.control_root / "ledger").exists()


def test_supervisor_releases_ownership_after_exit_and_preserves_previous_attempt(
    named_controller,
):
    args, run = named_controller
    first, first_code = run(args, delay=0)
    second, second_code = run(args, delay=0)
    assert first_code == second_code == 0
    assert first["state"] == second["state"] == "exited"
    assert first["attempt"] != second["attempt"]
    assert first["log"] != second["log"]
    assert (
        json.loads(Path(first["log"]).with_name("lifecycle.json").read_text()) == first
    )
    assert second["workspace"] == str(args.workspace)


def test_supervisor_cannot_assert_unreaped_child_stopped(named_controller, monkeypatch):
    from fedotllm.agents.evolve.execution.process import WorkerOutcome

    args, _ = named_controller

    def expired(*args, heartbeat, **kwargs):
        heartbeat("running", child_running=True, pid=123)
        return WorkerOutcome(None, "", "", timed_out=True)

    monkeypatch.setattr(supervisor, "_run_child", expired)
    state, code = supervisor.run_service(args)
    assert code == 124
    assert state["state"] == "timed_out"
    assert state["child_running"] is None
    assert state["reaped_returncode"] is None


def test_controller_can_load_offline_ts_from_explicit_prepared_checkout(
    tmp_path, monkeypatch
):
    from dataclasses import replace
    import hashlib
    from fedotllm.agents.evolve.evaluation.openml_fold import load_registered_fold
    from fedotllm.agents.evolve.evaluation.quality_registry import get_dataset

    prepared = tmp_path / "prepared"
    csv = prepared / "examples/data/ts/salaries.csv"
    csv.parent.mkdir(parents=True)
    payload = b"value\n10\n20\n30\n40\n"
    csv.write_bytes(payload)
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    monkeypatch.setenv("FEDOTLLM_REPO_CACHE", str(prepared))
    monkeypatch.setenv("LITELLM_OPENROUTER_KEY", "forbidden-fixture")
    env = supervisor.controller_env(runtime, tmp_path / "release", sys.executable)
    assert "LITELLM_OPENROUTER_KEY" not in env
    monkeypatch.setattr(supervisor.os, "environ", env)
    dataset = replace(
        get_dataset("fedot-ts-salaries"),
        forecast_horizon=1,
        data_sha256=hashlib.sha256(payload).hexdigest(),
    )
    fold = load_registered_fold(dataset)
    assert fold["y_train"].tolist() == [10.0, 20.0, 30.0]
    assert fold["y_test"].tolist() == [40.0]
