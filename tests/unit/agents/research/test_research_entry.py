"""Exercise the public research CLI from a working directory without a checkout."""

import json

import pytest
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


def test_resume_requires_explicit_execution_before_opening_store(
    protocol_file, tmp_path
):
    workspace = tmp_path / "not-created"
    result = invoke(
        tmp_path,
        "resume",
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
    from fedotllm.agents.evolve.research.budget import BudgetLedger
    from fedotllm.agents.evolve.research.evidence import EvidenceStore
    from fedotllm.agents.evolve.research.protocol import load_protocol

    workspace = tmp_path / "study"
    control_root = tmp_path / "control"
    protocol = load_protocol(protocol_file)
    EvidenceStore(workspace, protocol, control_root=control_root)
    BudgetLedger(control_root / "ledger", protocol)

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
    assert data["accounting"]["spent"]["sides"] == 0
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
    from fedotllm.agents.evolve.research.protocol import load_protocol

    workspace, control_root = tmp_path / "study", tmp_path / "control"
    EvidenceStore(workspace, load_protocol(protocol_file), control_root=control_root)
    monkeypatch.setattr(
        EvidenceStore,
        "_recorded_receipts",
        lambda self, state: {("dev", "r0"): (success, failed)},
    )
    report, code = cli._execute(
        SimpleNamespace(
            research_action="status",
            protocol=protocol_file,
            workspace=workspace,
            control_root=control_root,
        )
    )
    assert code == 0
    assert report["recorded_sides"]["dev"] == 2
    assert report["measured_sides"]["dev"] == 1


def test_archived_proposal_export_validates_exact_patch_and_preserves_origin(tmp_path):
    import hashlib

    source = tmp_path / "FEDOT"
    (source / "fedot").mkdir(parents=True)
    program = source / "fedot/version.py"
    program.write_text("version = 'fixture'\n")
    archive = tmp_path / "quality_queue"
    archive.mkdir()
    patch = archive / "proposal.patch"
    patch.write_text(
        "--- a/fedot/version.py\n+++ b/fedot/version.py\n@@ -1 +1 @@\n"
        "-version = 'fixture'\n+version = 'changed'\n"
    )
    proposal = archive / "proposal.json"
    proposal.write_text(
        json.dumps(
            {
                "candidate_id": "proposal",
                "hypothesis": {"claim": "Original proposed improvement"},
                "status": "keep",
                "patch": patch.name,
                "patch_sha256": hashlib.sha256(patch.read_bytes()).hexdigest(),
            }
        )
    )
    paths = (program, patch, proposal)
    before = [(path.read_bytes(), path.stat().st_mtime_ns) for path in paths]
    result = invoke(tmp_path, "archive", archive, "--fedot", source)
    assert result.returncode == 0, result.stderr
    data = json.loads(result.stdout)
    assert data["archive"] is True
    (exported,) = data["proposals"]
    assert exported["proposal_id"] == "proposal"
    assert (
        exported["origin"]["proposal_sha256"]
        == hashlib.sha256(before[2][0]).hexdigest()
    )
    assert exported["patch"].encode() == before[1][0]
    assert "status" not in exported
    assert [(path.read_bytes(), path.stat().st_mtime_ns) for path in paths] == before

    patch.write_text(patch.read_text().replace("changed", "tampered"))
    changed = invoke(tmp_path, "archive", archive, "--fedot", source)
    assert changed.returncode == 4
    assert "patch hash mismatch" in changed.stderr


def test_bound_public_report_requires_the_matching_ledger_and_resume_requires_origin(
    tmp_path,
    protocol_file,
    monkeypatch,
    capsys,
):
    from fedotllm.agents.evolve.__main__ import main
    from fedotllm.agents.evolve.research.budget import BudgetLedger, write_json_atomic
    from fedotllm.agents.evolve.research.evidence import EvidenceStore
    from fedotllm.agents.evolve.research.protocol import canonical_digest, load_protocol

    protocol = load_protocol(protocol_file)
    workspace, control = tmp_path / "study", tmp_path / "control"
    inputs = {
        "workspace": str(workspace),
        "control_root": str(control),
        "protocol_path": str(protocol.origin_path),
        "protocol_hash": protocol.hash,
        "source": str(tmp_path / "FEDOT"),
        "max_parallel_pairs": 1,
        "test_allowlist_hash": canonical_digest([]),
    }
    store = EvidenceStore(workspace, protocol, control_root=control)
    store.bind_study(inputs, test_nodes=[])
    args = [
        "--protocol",
        str(protocol.origin_path),
        "--workspace",
        str(workspace),
        "--control-root",
        str(control),
    ]
    assert main(["report", *args]) == 4
    assert "ledger" in capsys.readouterr().err

    ledger = BudgetLedger(control / "ledger", protocol)
    ledger.bind_study(inputs | {"source": str(tmp_path / "different")})
    assert main(["report", *args]) == 4
    assert "bindings conflict" in capsys.readouterr().err

    state_path = control / "ledger/state.json"
    state = json.loads(state_path.read_text())
    state["study_binding"] = inputs
    write_json_atomic(state_path, state)
    baseline = state_path.read_bytes()

    def forbidden(*args, **kwargs):
        pytest.fail("resume opened work under unknown origin")

    monkeypatch.setattr(
        "fedotllm.agents.evolve.research.development_run.resume_study", forbidden
    )
    monkeypatch.setattr("fedotllm.agents.evolve.__main__._stage_inferences", forbidden)
    assert main(["resume", *args, "--apply"]) == 4
    assert "controller release or preset" in capsys.readouterr().err
    assert state_path.read_bytes() == baseline


@pytest.mark.parametrize(
    "invalid_part, message",
    [
        ("@@ -1,0 +2,1 @@\n+appended = True\n", "contextless insertion"),
        (
            "--- a/fedot/version.py\n+++ b/fedot/another.py\n@@ -1 +1 @@\n-version = 'fixture'\n+version = 'changed'\n",
            "file path",
        ),
        pytest.param(
            "--- a/fedot/version.py\n+++ b/stock/fedot/version.py\n@@ -1 +1 @@\n"
            "-version = 'fixture'\n+version = 'changed'\n",
            "file path",
            id="nested-prefix",
        ),
    ],
)
def test_archive_refuses_to_attest_a_partly_parsed_patch(
    tmp_path, invalid_part, message
):
    source = tmp_path / "FEDOT"
    (source / "fedot").mkdir(parents=True)
    (source / "fedot/version.py").write_text("version = 'fixture'\n")
    archive = tmp_path / "quality_queue"
    archive.mkdir()
    supported = (
        "--- a/fedot/version.py\n+++ b/fedot/version.py\n@@ -1 +1 @@\n"
        "-version = 'fixture'\n+version = 'changed'\n"
    )
    patch = invalid_part if invalid_part.startswith("---") else supported + invalid_part
    (archive / "proposal.patch").write_text(patch)
    (archive / "proposal.json").write_text(json.dumps({"patch": "proposal.patch"}))
    result = invoke(tmp_path, "archive", archive, "--fedot", source)
    assert result.returncode == 4
    assert message in result.stderr


def test_discover_requires_apply_before_opening_paid_workspace(tmp_path):
    result = invoke(
        tmp_path,
        "discover",
        "--fedot",
        tmp_path / "source",
        "--workspace",
        tmp_path / "output",
    )
    assert result.returncode == 2
    assert "--apply" in result.stderr
    assert not (tmp_path / "output").exists()


def test_protocol_binds_preliminary_hypothesis_before_any_paid_work(
    protocol_payload, tmp_path
):
    import hashlib
    from fedotllm.agents.evolve.research.protocol import load_protocol

    source = protocol_payload["source_hash"]
    record = {
        "status": "not_measured",
        "source_hash": source,
        "source_context": {
            "opened_site": {
                "file_path": "fedot/module.py",
                "line": 1,
                "source_text": "value=0\n",
                "source_hash": source,
            },
            "related_sites": [],
        },
        "hypothesis": {"mechanism": "preserve selected mechanism"},
    }
    record["hypothesis"] = {
        key: "code-grounded claim"
        for key in (
            "observation",
            "hypothesis",
            "mechanism",
            "intervention",
            "expected_effect",
            "alternative",
            "falsification",
            "implementation_cost",
            "validation_cost",
        )
    }
    record["hypothesis"].update(
        conditions=["condition"],
        scope_recommendation=["classification"],
        revision_intents=["implement", "refine"],
    )
    artifact = tmp_path / "hypotheses.json"
    artifact.write_text(
        json.dumps(
            {"status": "not_measured", "source_hash": source, "hypotheses": [record]}
        )
    )
    protocol_payload["preliminary_hypotheses"] = {
        "name": "scout-discovery",
        "path": str(artifact),
        "sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
    }
    file = tmp_path / "protocol.json"
    file.write_text(json.dumps(protocol_payload))
    protocol = load_protocol(file)
    assert protocol.preliminary_for_slot(1) == record
    artifact.write_text(artifact.read_text() + " ")
    with pytest.raises(ValueError, match="preliminary.*hash"):
        load_protocol(file)


def test_dev_only_protocol_forbids_final_exposure(protocol_payload, tmp_path):
    from fedotllm.agents.evolve.research.protocol import load_protocol
    from fedotllm.agents.evolve.research.confirmation_run import run_confirmation

    protocol_payload.update(mode="research", stop_after_dev=True)
    path = tmp_path / "dev-only.json"
    path.write_text(json.dumps(protocol_payload))
    protocol = load_protocol(path)
    assert protocol.can_confirm is False
    with pytest.raises(ValueError, match="DEV-only"):
        run_confirmation(
            protocol, tmp_path / "no-workspace", tmp_path / "no-control", scheduler=None
        )
    assert not (tmp_path / "no-workspace").exists()


def test_discover_cli_forwards_broad_resume_and_provided_method(
    tmp_path, monkeypatch, capsys
):
    from fedotllm.agents.evolve import __main__ as entry
    from fedotllm.agents.evolve.research import development_run

    source = tmp_path / "source"
    source.mkdir()
    paper = {
        "reference": "test paper",
        "excerpt": "method excerpt",
        "provenance": "supplied test excerpt",
        "applicability": "training",
    }
    paper_path = tmp_path / "paper.json"
    paper_path.write_text(json.dumps(paper))
    observed = {}
    monkeypatch.setattr(
        entry, "_stage_inferences", lambda presets: ("scout", None, None)
    )

    def discover(**kwargs):
        observed.update(kwargs)
        return {"status": "not_measured"}

    monkeypatch.setattr(development_run, "discover_hypotheses", discover)
    assert (
        entry.main(
            [
                "discover",
                "--apply",
                "--fedot",
                str(source),
                "--workspace",
                str(tmp_path / "run"),
                "--scope",
                "broad",
                "--resume",
                "--paper-method",
                str(paper_path),
                "--paper",
                "unread-reference",
            ]
        )
        == 0
    )
    assert observed["scope"] == "broad" and observed["resume"] is True
    assert observed["papers"] == ["unread-reference", paper]
    assert observed["memory_root"] == tmp_path / "hypothesis-memory"
