"""Exercise the public research CLI from a working directory without a checkout."""

import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[4]


def invoke(cwd, *args):
    return subprocess.run(
        [sys.executable, "-m", "fedotllm.agents.evolve", "research", *map(str, args)],
        cwd=cwd,
        env={**os.environ, "PYTHONPATH": str(ROOT), "PYTHONDONTWRITEBYTECODE": "1"},
        text=True,
        capture_output=True,
        timeout=30,
    )


def test_plan_reads_fixed_protocol_and_counts_all_sides(protocol_file, tmp_path):
    result = invoke(tmp_path, "plan", "--protocol", protocol_file)
    assert result.returncode == 0, result.stderr
    plan = json.loads(result.stdout)
    assert plan["mode"] == "engineering"
    assert plan["physical_sides"] == {
        "calibration": 60,
        "dev_profile": 6,
        "dev": 24,
        "selection": 24,
        "final": 60,
    }
    assert plan["side_count"] == 174
    assert plan["side_timeout_hours"] == 261
    assert plan["side_timeout_cpu_hours"] == 1044
    assert plan["native_search_hours"] == 217.5
    assert plan["watchdog_worker_hours"] == 522
    assert "protocol_hash" in plan


def test_confirm_requires_explicit_execution_before_opening_store(
    protocol_file, tmp_path
):
    workspace = tmp_path / "not-created"
    result = invoke(
        tmp_path,
        "confirm",
        "--protocol",
        protocol_file,
        "--workspace",
        workspace,
        "--control-root",
        tmp_path / "control",
    )
    assert result.returncode == 2
    assert "--apply" in result.stderr
    assert not workspace.exists()


def test_archive_reads_original_precision_and_shared_stock(tmp_path):
    rows = []
    for proposal, delta in (("r1", -0.001), ("r2", 0.03)):
        rows.append(
            {
                "proposal": proposal,
                "task_id": "a",
                "problem": "classification",
                "status": "regressed" if delta < 0 else "improved",
                "delta": delta,
                "metric_contract": {"min_delta": 0.01},
                "stock": {
                    "physical_worker_invocation_id": "one-stock",
                    "score": 0.7,
                    "valid": True,
                },
                "patch": {
                    "physical_worker_invocation_id": proposal,
                    "score": 0.7 + delta,
                    "valid": True,
                },
            }
        )
    path = tmp_path / "v19.json"
    data = {
        "schema_version": 1,
        "audit_kind": "composite_terminal_campaign_after_scoped_recovery",
        "counts": {"expected_pairs": 2},
        "pairs": rows,
    }
    path.write_text(json.dumps(data))
    result = invoke(tmp_path, "archive", path)
    assert result.returncode == 0, result.stderr
    audit = json.loads(result.stdout)
    assert audit["physical_stock_invocations"] == 1
    assert audit["physical_patch_invocations"] == 2
    assert audit["historical_outcomes"] == {"regressed": 1, "improved": 1}
    assert audit["symmetric_sensitivity"] == {"improved": 1, "within_margin": 1}
    assert audit["regressions_inside_win_margin"] == 1
    assert audit["regressions_by_proposal_family"] == {
        "r1": {"classification": 1},
        "r2": {},
    }
    assert audit["symmetric_losses_by_proposal"] == {"r1": 0, "r2": 0}
    assert audit["only_not_improved_datasets"] == []
    data["pairs"][1] = rows[0]
    path.write_text(json.dumps(data))
    assert invoke(tmp_path, "archive", path).returncode != 0


def test_runtime_command_records_native_package_versions(tmp_path):
    from fedotllm.agents.evolve.research.protocol import canonical_digest

    result = invoke(tmp_path, "runtime")
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["environment_hash"] == canonical_digest(payload["runtime"])
    assert payload["runtime"]["packages"]["numpy"]


def test_physical_environment_rejects_changed_dependency(monkeypatch):
    import pytest
    from fedotllm.agents.evolve.research import runtime
    from fedotllm.agents.evolve.research.protocol import canonical_digest

    original = runtime.runtime_description()
    pinned = canonical_digest(original)
    runtime.verify_runtime(pinned)
    altered = {
        **original,
        "packages": {**original["packages"], "numpy": "other-version"},
    }
    monkeypatch.setattr(runtime, "runtime_description", lambda: altered)
    with pytest.raises(ValueError, match="environment"):
        runtime.verify_runtime(pinned)


def test_progress_and_machine_result_use_separate_streams(monkeypatch, capsys):
    from fedotllm.agents.evolve.research import cli

    def with_progress(_args):
        print("worker started")
        return {"sides": 1}, 0

    monkeypatch.setattr(cli, "_execute", with_progress)
    assert cli.handle(None, None) == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out) == {"sides": 1}
    assert "worker started" in captured.err


def test_archive_rejects_misaligned_rosters(tmp_path):
    def row(revision, task):
        return {
            "proposal": revision,
            "task_id": task,
            "problem": "classification",
            "status": "not_improved",
            "delta": 0,
            "metric_contract": {"min_delta": 0.01},
            "stock": {
                "physical_worker_invocation_id": task,
                "score": 0.7,
                "valid": True,
            },
            "patch": {
                "physical_worker_invocation_id": revision,
                "score": 0.7,
                "valid": True,
            },
        }

    path = tmp_path / "misaligned.json"
    path.write_text(
        json.dumps(
            {
                "audit_kind": "composite_terminal_campaign_after_scoped_recovery",
                "counts": {"expected_pairs": 2},
                "pairs": [row("r1", "a"), row("r2", "b")],
            }
        )
    )
    result = invoke(tmp_path, "archive", path)
    assert result.returncode == 4
    assert "matrix" in result.stderr


def test_status_counts_authentic_receipts_and_leaves_store_readonly(
    tmp_path, protocol_file
):
    from fedotllm.agents.evolve.research.evidence import EvidenceStore
    from fedotllm.agents.evolve.research.protocol import load_protocol

    workspace = tmp_path / "study"
    control_root = tmp_path / "control"
    EvidenceStore(workspace, load_protocol(protocol_file), control_root=control_root)

    def before():
        return {
            p: (p.stat().st_mtime_ns, p.read_bytes())
            for root in (workspace, control_root)
            for p in root.rglob("*")
            if p.is_file()
        }

    snapshot = before()
    report = invoke(
        tmp_path,
        "status",
        "--protocol",
        protocol_file,
        "--workspace",
        workspace,
        "--control-root",
        control_root,
    )
    assert report.returncode == 0, report.stderr
    data = json.loads(report.stdout)
    assert data["measured_sides"] == {
        "calibration": 0,
        "dev": 0,
        "selection": 0,
        "final": 0,
    }
    assert data["final_exposed"] is False
    assert data["proposal_id"] is None and data["frozen_revision"] is None
    assert before() == snapshot


def test_status_distinguishes_finished_sides_from_valid_measurements(
    protocol_file, tmp_path, monkeypatch
):
    from types import SimpleNamespace
    from fedotllm.agents.evolve.research import cli
    from fedotllm.agents.evolve.research.evidence import EvidenceStore

    success = SimpleNamespace(status="ok", metric_valid=True, metric=0.8)
    failed = SimpleNamespace(status="error", metric_valid=False, metric=None)
    store = SimpleNamespace(
        load_frozen=lambda: None,
        checked_proposal_id=lambda: None,
        load_exposed=lambda: None,
        checked_receipts=lambda role, protocol_hash: [success, failed]
        if role == "dev"
        else [],
    )
    monkeypatch.setattr(EvidenceStore, "open_readonly", lambda *args, **kwargs: store)
    report, code = cli._execute(
        SimpleNamespace(
            research_action="status",
            protocol=protocol_file,
            workspace=tmp_path,
            control_root=tmp_path / "control",
        )
    )
    assert code == 0
    assert report["recorded_sides"]["dev"] == 2
    assert report["measured_sides"]["dev"] == 1
