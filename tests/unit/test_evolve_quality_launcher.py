"""The detached launcher pins the physical release and preserves prior artifacts."""

import argparse
import json
import shutil
import sys
from types import SimpleNamespace

import pytest

from fedotllm.agents.evolve.controller import launch
from fedotllm.agents.evolve.controller.release import controller_version
from fedotllm.agents.evolve.execution.guard import repo_root


@pytest.fixture
def launcher(tmp_path, monkeypatch):
    release = tmp_path / "releases" / "one" / "library"
    shutil.copytree(
        repo_root() / "fedotllm",
        release / "fedotllm",
        ignore=shutil.ignore_patterns("__pycache__", "cache"),
    )
    (tmp_path / "current").symlink_to(release, target_is_directory=True)
    (tmp_path / "fedotllm").symlink_to("current/fedotllm", target_is_directory=True)
    source = tmp_path / "FEDOT"
    (source / "fedot").mkdir(parents=True)
    (source / "fedot/version.py").write_text("version = 'fixture'\n")
    from fedotllm.agents.evolve.execution.checkout import source_fingerprint
    from fedotllm.agents.evolve.research import protocol

    profile = SimpleNamespace(
        max_parallel_pairs=7, to_dict=lambda: {"max_parallel_pairs": 7}
    )
    read_protocol = SimpleNamespace(
        hash="approved",
        source_hash=source_fingerprint(source),
        profile=profile,
        plan=lambda **kwargs: kwargs,
        check_scientific_roster=lambda plan: None,
    )
    monkeypatch.setattr(protocol, "load_protocol", lambda path: read_protocol)
    return argparse.Namespace(
        release=release,
        workspace=tmp_path / "run",
        control_root=tmp_path / "control",
        args=[
            "--controller-root",
            str(tmp_path),
            "--fedot-source",
            str(source),
            "--protocol",
            str(tmp_path / "approved.json"),
            "--python",
            sys.executable,
            "--workspace",
            str(tmp_path / "run"),
            "--control-root",
            str(tmp_path / "control"),
            "--expected-controller-sha256",
            controller_version(release),
            "--max-parallel-pairs",
            "1",
        ],
    )


def test_default_launcher_checks_release_profile_and_old_workspace(launcher, capsys):
    assert launch.main(launcher.args) == 0
    audit = json.loads(capsys.readouterr().out)
    assert audit["mode"] == "check"
    assert audit["controller_root"] == str(launcher.release)
    assert audit["command"][1:6] == [
        "-B",
        "-m",
        "fedotllm.agents.evolve.controller",
        "serve",
        "run",
    ]
    assert audit["profile"]["max_parallel_pairs"] == 1
    assert not launcher.workspace.exists()
    assert not launcher.control_root.exists()

    launcher.workspace.mkdir()
    archive = launcher.workspace / "quality_jobs.jsonl"
    archive.write_text("old run\n")
    with pytest.raises(SystemExit):
        launch.main([*launcher.args, "--mode", "launch"])
    assert "already exists" in capsys.readouterr().err
    assert archive.read_text() == "old run\n"
    assert not launcher.control_root.exists()


def test_launch_starts_only_pinned_controller_outside_workspace(
    launcher,
    monkeypatch,
    capsys,
):
    calls = []

    def spawn(command, **opts):
        calls.append((command, opts))
        return SimpleNamespace(pid=123)

    monkeypatch.setattr(launch.subprocess, "Popen", spawn)
    monkeypatch.setenv("FEDOTLLM_LLM_API_KEY", "fixture")
    monkeypatch.setenv("OPENROUTER_API_KEY", "ignored")
    assert launch.main([*launcher.args, "--mode", "launch"]) == 0
    audit = json.loads(capsys.readouterr().out)
    command, opts = calls[0]
    assert audit["command"] == command
    assert "fixture" not in json.dumps(audit)
    assert opts["cwd"].is_relative_to(launcher.control_root / "logs")
    assert opts["env"]["PYTHONPATH"].split(":")[0] == str(launcher.release)
    assert opts["env"]["FEDOTLLM_LLM_API_KEY"] == "fixture"
    assert "OPENROUTER_API_KEY" not in opts["env"]
    assert opts["env"]["EVOLVE_QUALITY_DATA_OFFLINE"] == "1"
    assert json.loads((opts["cwd"] / "launch_audit.json").read_text()) == audit
    assert not launcher.workspace.exists()


def test_launch_rejects_a_changed_release_before_writing(launcher, capsys):
    args = launcher.args[:]
    args[args.index("--expected-controller-sha256") + 1] = "0" * 64
    with pytest.raises(SystemExit):
        launch.main([*args, "--mode", "launch"])
    assert "controller hash mismatch" in capsys.readouterr().err
    assert not launcher.control_root.exists()
    assert not launcher.workspace.exists()


def test_launcher_resolves_paper_method_before_starting_child(
    launcher,
    monkeypatch,
    capsys,
):
    monkeypatch.chdir(launcher.workspace.parent)
    paper = launcher.workspace.parent / "method.json"
    paper.write_text("{}")
    assert launch.main([*launcher.args, "--paper-method", paper.name]) == 0
    command = json.loads(capsys.readouterr().out)["command"]
    assert command[command.index("--paper-method") + 1] == str(paper)
