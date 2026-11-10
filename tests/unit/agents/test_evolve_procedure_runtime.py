from __future__ import annotations

import hashlib
import json

from fedotllm.agents.evolve.agents.fixer import fix_lead
from fedotllm.agents.evolve.storage.journal import read_jsonl
from fedotllm.agents.evolve.types import MatchSite


class ScriptedInference:
    def __init__(self, replies):
        self.replies = iter(replies)
        self.prompts = []

    def create(self, prompt, schema):
        self.prompts.append(prompt)
        return schema.model_validate(next(self.replies))


def fixture_source(tmp_path):
    source = tmp_path / "source"
    path = source / "fedot" / "sample.py"
    path.parent.mkdir(parents=True)
    (path.parent / "__init__.py").write_text("")
    path.write_text("def value():\n    return 1\n")
    return source, MatchSite("repo_map", "fedot/sample.py", 1, "value contract")


def patch(old="return 1", probe=""):
    return {
        "file_path": "fedot/sample.py",
        "old_code": old,
        "new_code": "return 2",
        "behavior_probe": probe,
    }


def validation_context(source, inference, steps):
    from fedotllm.agents.evolve.storage.procedures import (
        CONTRACT_HASH,
        content_hash,
        procedure_model_hash,
        validation_snapshot,
    )
    from fedotllm.agents.evolve.execution.checkout import source_fingerprint

    payload = {
        "schema_version": 1,
        "kind": "patch",
        "steps": steps,
        "conditions": ["always"],
        "source_hash": source_fingerprint(source),
        "contract_hash": CONTRACT_HASH,
        "model_hash": procedure_model_hash(inference),
        "evidence_ids": ["c" * 64],
        "parent_id": "",
    }
    return validation_snapshot(content_hash(payload), payload)


def test_missing_symbol_does_not_prove_procedure_applied(tmp_path):
    source, lead = fixture_source(tmp_path)
    inference = ScriptedInference(
        [
            {
                "status": "symbol",
                "file_path": "fedot/sample.py",
                "query": "absent_function",
            },
            patch(),
        ]
    )
    context = validation_context(source, inference, ["inspect_signature"])
    fix_lead(
        source,
        lead,
        inference=inference,
        workspace=tmp_path / "run",
        validation_procedure=context,
    )
    uses = read_jsonl(tmp_path / "run/procedure_usage.jsonl", strict=True)
    assert uses[-1]["applied"] == "unknown"


def test_successful_print_is_not_evidence_of_target_probe_use(tmp_path):
    source, lead = fixture_source(tmp_path)
    inference = ScriptedInference(
        [
            {
                "status": "run",
                "file_path": "fedot/sample.py",
                "run_code": "print('ok')",
            },
            patch(),
        ]
    )
    context = validation_context(source, inference, ["run_probe"])
    fix_lead(
        source,
        lead,
        inference=inference,
        workspace=tmp_path / "run",
        validation_procedure=context,
    )
    uses = read_jsonl(tmp_path / "run/procedure_usage.jsonl", strict=True)
    assert uses[-1]["applied"] == "unknown"


def test_campaign_procedure_signals_use_only_same_branch_controller_events(tmp_path):
    from fedotllm.agents.evolve.controller.campaign import _procedure_signals
    from fedotllm.agents.evolve.storage.journal import append_journal

    event = {
        "event": "technical_attempt",
        "fixer_call_id": "a" * 32,
        "run_id": "run",
        "revision": 1,
        "hypothesis_id": "branch",
        "proposal_id": "pending",
        "attempt": 1,
        "stage": "patch",
        "action": "apply_patch",
        "origin": "controller",
        "category": "structural",
        "status": "failed",
        "reason_code": "apply_failed",
        "source_hash": "a" * 64,
        "contract_hash": "b" * 64,
        "model_hash": "c" * 64,
    }
    path = tmp_path / "technical_events.jsonl"
    append_journal(path, event)
    append_journal(path, {**event, "run_id": "foreign", "reason_code": "missing_probe"})
    append_journal(
        path, {**event, "origin": "model", "reason_code": "observation_count"}
    )
    append_journal(path, {**event, "reason_code": "FINAL_GAIN=100"})
    assert _procedure_signals(tmp_path, "run", "branch") == ("apply_failed",)
    assert _procedure_signals(tmp_path, "run", "another-branch") == ()


def test_internal_apply_attempts_have_verified_evidence_and_original_manifest(tmp_path):
    source, lead = fixture_source(tmp_path)
    workspace = tmp_path / "run"
    inference = ScriptedInference([patch("not in source"), patch()])
    result = fix_lead(source, lead, inference=inference, workspace=workspace)
    assert result is not None
    events = read_jsonl(workspace / "technical_events.jsonl", strict=True)
    applies = [row for row in events if row["action"] == "apply_patch"]
    assert [(row["attempt"], row["status"]) for row in applies] == [
        (1, "failed"),
        (2, "passed"),
    ]
    assert len({row["fixer_call_id"] for row in events}) == 1
    manifest = json.loads(
        next((workspace / "procedure_cases").glob("*.json")).read_text()
    )
    assert manifest["feedback"] == ""
    assert manifest["source_hash"] == applies[0]["source_hash"]
    for row in events:
        raw = (workspace / row["evidence_path"]).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == row["evidence_hash"]
        assert json.loads(raw)["status"] == row["status"]


def approved_snapshot(tmp_path, source, inference):
    from fedotllm.agents.evolve.storage.procedures import (
        CONTRACT_HASH,
        ControllerValidationReceipt,
        ProcedureLibrary,
        _CONTROLLER_TOKEN,
        content_hash,
        procedure_model_hash,
    )
    from fedotllm.agents.evolve.execution.checkout import source_fingerprint

    library = ProcedureLibrary(tmp_path / "library")
    identity = {
        "source_hash": source_fingerprint(source),
        "contract_hash": CONTRACT_HASH,
        "model_hash": procedure_model_hash(inference),
    }
    proposal_id = library.put_proposal(
        {
            "schema_version": 1,
            "kind": "patch",
            "steps": ["inspect_docs", "exact_search"],
            "conditions": ["always"],
            **identity,
            "evidence_ids": ["c" * 64],
            "parent_id": "",
        }
    )
    report = {
        "schema_version": 1,
        "proposal_id": proposal_id,
        **identity,
        "cases": [
            {
                "role": role,
                "status": "passed",
                "first_pass": True,
                "case_hash": content_hash(role),
            }
            for role in ("trigger", "regression", "transfer")
        ],
    }
    # This test isolates admission/runtime integration. Real replay receipts are
    # exercised by test_evolve_curator; JSON callers cannot construct this token.
    receipt = ControllerValidationReceipt(
        report,
        {
            "schema_version": 1,
            "replay_hash": "8" * 64,
            "artifact_hashes": ["9" * 64],
        },
        _token=_CONTROLLER_TOKEN,
    )
    validation_id = library.record_validation(proposal_id, receipt)
    library.approve(proposal_id, validation_id)
    snapshot = library.snapshot(**identity)
    return snapshot, proposal_id


def test_procedure_instructions_reach_real_fixer_and_snapshot_is_recorded(tmp_path):
    source, lead = fixture_source(tmp_path)
    inference = ScriptedInference([patch()])
    snapshot, proposal_id = approved_snapshot(tmp_path, source, inference)
    result = fix_lead(
        source,
        lead,
        inference=inference,
        workspace=tmp_path / "run",
        procedure_context=snapshot,
    )
    assert result is not None
    assert "Verified procedure" in inference.prompts[0]
    uses = read_jsonl(tmp_path / "run" / "procedure_usage.jsonl", strict=True)
    assert uses[-1]["snapshot_id"] == snapshot["id"]
    assert uses[-1]["offered"] == [proposal_id]
    assert uses[-1]["applied"] == "unknown"


def test_approved_snapshot_cannot_be_used_on_another_source(tmp_path):
    import pytest

    source, lead = fixture_source(tmp_path)
    inference = ScriptedInference([patch()])
    snapshot, _ = approved_snapshot(tmp_path, source, inference)
    (source / "fedot/sample.py").write_text("def value():\n    return 9\n")
    with pytest.raises(ValueError, match="identity"):
        fix_lead(source, lead, inference=inference, procedure_context=snapshot)
    assert inference.prompts == []


def test_fabricated_procedure_context_cannot_bypass_admission(tmp_path):
    import pytest

    source, lead = fixture_source(tmp_path)
    inference = ScriptedInference([patch()])
    with pytest.raises(ValueError):
        fix_lead(
            source,
            lead,
            inference=inference,
            procedure_context={"id": "a" * 64, "proposals": []},
        )
    assert inference.prompts == []


def test_repaired_probe_records_failure_and_recovery_as_distinct_attempts(tmp_path):
    source, lead = fixture_source(tmp_path)
    inference = ScriptedInference(
        [
            patch(probe="print('invalid')"),
            {
                "action": "run",
                "run_code": "from fedot.sample import value\nprint('EVOLVE_OBSERVATION=' + str(value()))",
            },
        ]
    )
    result = fix_lead(
        source,
        lead,
        inference=inference,
        workspace=tmp_path / "run",
        validate_behavior_probe=True,
    )
    assert result is not None
    events = read_jsonl(tmp_path / "run" / "technical_events.jsonl", strict=True)
    probes = [row for row in events if row["action"] == "probe_preflight"]
    assert [(row["attempt"], row["status"]) for row in probes] == [
        (1, "failed"),
        (2, "passed"),
    ]
