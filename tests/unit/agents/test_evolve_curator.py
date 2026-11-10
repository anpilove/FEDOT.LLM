"""Offline experience collection and real Fixer replay, with no provider calls."""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest

from fedotllm.agents.evolve.controller.curator import (
    collect_experience,
    curate_procedures,
)
from fedotllm.agents.evolve.execution.checkout import source_fingerprint
from fedotllm.agents.evolve.types import MatchSite
from fedotllm.llm import AIInference


class ScriptedInference(AIInference):
    """Replace only the paid transport; use the real structured parser and budget."""

    def __init__(self, responses):
        self.config = SimpleNamespace(
            provider="test", model_name="z-ai/glm-5.3-flash", fallback_models=""
        )
        self.completion_params = {"model": "test/z-ai/glm-5.3-flash"}
        self.usage = {"cost_usd": 0.0}
        self.responses = iter(responses)
        self.prompts = []

    def _complete(self, messages):
        self.prompts.append(messages)
        self.usage["cost_usd"] += 0.01
        return json.dumps(next(self.responses))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True), encoding="utf-8")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def complete_experience(tmp_path):
    from fedotllm.agents.evolve.storage.procedures import (
        CONTRACT_HASH,
        procedure_model_hash,
    )

    source = tmp_path / "source"
    (source / "fedot").mkdir(parents=True)
    (source / "fedot" / "__init__.py").write_text("")
    (source / "fedot" / "tiny.py").write_text(
        "def compute(value):\n    return value + 1\n\ndef compute_regression(value):\n    return value * 2\n\ndef compute_transfer(value):\n    return value - 1\n"
    )
    workspace = tmp_path / "completed"
    identity = {
        "source_hash": source_fingerprint(source),
        "contract_hash": CONTRACT_HASH,
        "model_hash": procedure_model_hash(ScriptedInference([])),
    }
    write_json(
        workspace / "campaign_summary.json",
        {
            "run_id": "run",
            "source": str(source),
            "immutable_source": True,
            "source_hash_before": identity["source_hash"],
            "source_hash_after": identity["source_hash"],
            "decision": {"final_keep": True, "target_delta": 999},
        },
    )
    write_json(
        workspace / "checkpoint.json",
        {"run_id": "run", "stage": "campaign_complete", "immutable_source": True},
    )
    call_id = "a" * 32
    lead = MatchSite("runtime", "fedot/tiny.py", 1, why="repair the offset")
    write_json(
        workspace / "procedure_cases" / f"{call_id}.json",
        {
            "schema_version": 1,
            "source_path": str(source),
            **identity,
            "run_id": "run",
            "revision": 1,
            "saved_candidate": False,
            "lead": asdict(lead),
            "feedback": "",
            "verification": "",
            "validate_behavior_probe": True,
            "max_edits": 1,
            "hypothesis_id": "private-hypothesis",
            "fixer_call_id": call_id,
            "lead_file_hash": hashlib.sha256(
                (source / lead.file_path).read_bytes()
            ).hexdigest(),
        },
    )
    rows = []
    for seq, (attempt, action, status, reason) in enumerate(
        [
            (1, "read_source", "passed", "ok"),
            (1, "apply_patch", "failed", "apply_failed"),
            (2, "read_source", "passed", "ok"),
            (2, "apply_patch", "passed", "ok"),
        ]
    ):
        row = {
            "event": "technical_attempt",
            "schema_version": 1,
            **identity,
            "run_id": "run",
            "revision": 1,
            "fixer_call_id": call_id,
            "hypothesis_id": "private-hypothesis",
            "proposal_id": f"candidate-{attempt}",
            "attempt": attempt,
            "stage": "patch",
            "action": action,
            "category": "structural",
            "origin": "model" if action == "read_source" else "controller",
            "status": status,
            "reason_code": reason,
        }
        relative = f"procedure_attempts/{call_id}/{seq}.json"
        row["evidence_hash"] = write_json(workspace / relative, row)
        row["evidence_path"] = relative
        rows.append(row)
    (workspace / "technical_events.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows)
    )
    return workspace, source, identity


def test_collect_exposes_only_proved_internal_recovery_and_ignores_final(tmp_path):
    workspace, _, _ = complete_experience(tmp_path)
    result = collect_experience(workspace)
    assert result["status"] == "collected"
    assert len(result["groups"]) == 1
    group = result["groups"][0]
    assert group["kind"] == "patch"
    assert group["internal_attempts"] == 2
    projection = json.dumps(group["events"])
    assert "private-hypothesis" not in projection
    assert "final_keep" not in projection
    before = group["evidence_id"]
    with (workspace / "technical_events.jsonl").open("a") as stream:
        stream.write(
            json.dumps({"event": "rejudge", "final_keep": False, "metric": -123}) + "\n"
        )
    assert collect_experience(workspace)["groups"][0]["evidence_id"] == before


@pytest.mark.parametrize("damage", ["active", "tail", "evidence", "source"])
def test_collect_does_not_trust_incomplete_or_corrupted_inputs(tmp_path, damage):
    workspace, source, _ = complete_experience(tmp_path)
    if damage == "active":
        write_json(workspace / "checkpoint.json", {"stage": "fixer"})
    elif damage == "tail":
        with (workspace / "technical_events.jsonl").open("a") as stream:
            stream.write('{"event":')
    elif damage == "evidence":
        (workspace / "procedure_attempts" / ("a" * 32) / "1.json").write_text("{}")
    else:
        (source / "fedot" / "tiny.py").write_text("changed")
    result = collect_experience(workspace)
    assert result["status"] == "not_evaluated"
    assert result["groups"] == []


@pytest.mark.parametrize("reason", ["probe_timeout", "no_change", "budget_exhausted"])
def test_collect_never_treats_incomplete_reason_as_contract_pass(tmp_path, reason):
    workspace, _, _ = complete_experience(tmp_path)
    rows = [
        json.loads(line)
        for line in (workspace / "technical_events.jsonl").read_text().splitlines()
    ]
    row = rows[-1]
    row["reason_code"] = reason
    proof = {
        key: value
        for key, value in row.items()
        if key not in {"evidence_path", "evidence_hash"}
    }
    row["evidence_hash"] = write_json(workspace / row["evidence_path"], proof)
    (workspace / "technical_events.jsonl").write_text(
        "".join(json.dumps(value) + "\n" for value in rows)
    )
    result = collect_experience(workspace)
    assert result["status"] == "not_evaluated"
    assert result["groups"] == []


def test_collect_consumes_actual_fixer_evidence_and_keeps_model_navigation(tmp_path):
    from fedotllm.agents.evolve.agents.fixer import fix_lead
    from fedotllm.agents.evolve.execution.checkout import create_experiment_checkout

    original, source, identity = complete_experience(tmp_path)
    workspace = tmp_path / "actual"
    checkout = create_experiment_checkout(
        source, workspace, run_id="run", candidate_id="actual"
    )
    manifest = json.loads(
        (original / "procedure_cases" / (("a" * 32) + ".json")).read_text()
    )
    patch = {
        "status": "patch",
        "file_path": "fedot/tiny.py",
        "old_code": "return value + 1",
        "new_code": "return value + 2",
        "behavior_probe": "from fedot.tiny import compute\nprint('EVOLVE_OBSERVATION=' + str(compute(1)))",
    }
    inference = ScriptedInference(
        [
            {"status": "read", "file_path": "fedot/tiny.py"},
            {**patch, "old_code": "return value + 999"},
            patch,
        ]
    )
    candidate = fix_lead(
        checkout,
        MatchSite(**manifest["lead"]),
        inference=inference,
        workspace=workspace,
        max_edits=1,
        validate_behavior_probe=True,
        hypothesis_id="actual",
        technical_identity={**identity, "source_path": str(source), "run_id": "run"},
    )
    assert candidate is not None
    write_json(
        workspace / "campaign_summary.json",
        json.loads((original / "campaign_summary.json").read_text()),
    )
    write_json(
        workspace / "checkpoint.json",
        json.loads((original / "checkpoint.json").read_text()),
    )
    result = collect_experience(workspace)
    assert result["status"] == "collected"
    assert len(result["groups"]) == 1
    assert result["groups"][0]["kind"] == "patch"
    assert any(
        event["origin"] == "model" and event["action"] == "read_source"
        for event in result["groups"][0]["events"]
    )


def test_curate_sends_allowlist_only_and_creates_immutable_proposal(tmp_path):
    from fedotllm.agents.evolve.storage.procedures import ProcedureLibrary

    workspace, _, _ = complete_experience(tmp_path)
    inference = ScriptedInference(
        [
            {
                "kind": "patch",
                "steps": ["read_source", "exact_search"],
                "conditions": ["apply_failed"],
            }
        ]
    )
    library = ProcedureLibrary(tmp_path / "library")
    ids = curate_procedures(workspace, library, inference=inference)
    assert len(ids) == 1
    assert library.get_proposal(ids[0])["steps"] == ["read_source", "exact_search"]
    model_text = json.dumps(inference.prompts)
    assert "private-hypothesis" not in model_text
    assert "repair the offset" not in model_text
    assert "final_keep" not in model_text
    assert "procedure_cases" not in model_text
    assert curate_procedures(workspace, library, inference=None) == []


def replay_inputs(tmp_path):
    from fedotllm.agents.evolve.storage.procedures import ProcedureLibrary

    workspace, source, identity = complete_experience(tmp_path)
    library = ProcedureLibrary(tmp_path / "library")
    proposal_id = library.put_proposal(
        {
            "schema_version": 1,
            "kind": "patch",
            "steps": ["read_source", "exact_search"],
            "conditions": [],
            "parent_id": "",
            **identity,
            "evidence_ids": [collect_experience(workspace)["groups"][0]["evidence_id"]],
        }
    )
    original = workspace / "procedure_cases" / (("a" * 32) + ".json")
    manifest = json.loads(original.read_text())
    cases, responses = [], []
    fixtures = [
        ("trigger", "compute", 1, 1, "+ 1", "+ 2", "+ 9", "2", "3", "10"),
        ("regression", "compute_regression", 4, 3, "* 2", "* 3", "* 4", "6", "9", "12"),
        ("transfer", "compute_transfer", 7, 7, "- 1", "- 2", "- 3", "6", "5", "4"),
    ]
    for index, (
        role,
        symbol,
        line,
        value,
        old,
        new,
        perturbation,
        stock,
        patched,
        sensitive,
    ) in enumerate(fixtures):
        path = (
            original
            if role == "trigger"
            else workspace / "procedure_cases" / (str(index) * 32 + ".json")
        )
        if role != "trigger":
            write_json(
                path,
                {
                    **manifest,
                    "fixer_call_id": str(index) * 32,
                    "lead": {
                        **manifest["lead"],
                        "line": line,
                        "why": f"independent input {value}",
                    },
                },
            )
        cases.append(
            {
                "role": role,
                "source": str(source),
                "manifest": str(path),
                "experience_workspace": str(workspace),
                "oracle": {
                    "target": {"file_path": "fedot/tiny.py", "symbol": symbol},
                    "stock_observation": stock,
                    "patched_observation": patched,
                    "sensitivity_edit": {
                        "file_path": "fedot/tiny.py",
                        "old_code": f"return value {old}",
                        "new_code": f"return value {perturbation}",
                    },
                    "sensitivity_observation": sensitive,
                },
            }
        )
        responses.append(
            {
                "status": "patch",
                "file_path": "fedot/tiny.py",
                "old_code": f"return value {old}",
                "new_code": f"return value {new}",
                "behavior_probe": f"from fedot.tiny import {symbol}\nprint('EVOLVE_OBSERVATION=' + str({symbol}({value})))",
            }
        )
    return library, proposal_id, cases, responses, source


def test_validation_runs_real_fixer_and_independent_target_oracle(tmp_path):
    from fedotllm.agents.evolve.controller.curator import validate_procedure

    library, proposal_id, cases, responses, source = replay_inputs(tmp_path)
    inference = ScriptedInference(responses)
    result = validate_procedure(
        library,
        proposal_id,
        cases,
        inference=inference,
        max_queries=3,
        max_cost_usd=0.1,
        workspace=tmp_path / "validation",
    )
    assert result["status"] == "validated"
    assert len(result["cases"]) == 3
    assert all(
        case["status"] == "passed" and case["first_pass"] for case in result["cases"]
    )
    assert result["budget"]["queries_started"] == 3
    assert "return value + 1" in (source / "fedot" / "tiny.py").read_text()
    assert "sensitivity_observation" not in json.dumps(inference.prompts)
    assert library.approve(proposal_id, result["validation_id"])


def test_validation_freezes_declared_oracle_before_any_model_call(tmp_path):
    from fedotllm.agents.evolve.controller.curator import validate_procedure

    library, proposal_id, cases, responses, _ = replay_inputs(tmp_path)
    inference = ScriptedInference(responses)
    transport = inference._complete

    def mutate_external_inputs(messages):
        cases[0]["oracle"]["stock_observation"] = "999"
        return transport(messages)

    inference._complete = mutate_external_inputs
    result = validate_procedure(
        library,
        proposal_id,
        cases,
        inference=inference,
        max_queries=3,
        max_cost_usd=0.1,
        workspace=tmp_path / "validation",
    )
    assert result["status"] == "validated"
    assert result["cases"][0]["observations"][0]["expected"] == "2"


def test_validation_rejects_trigger_disguised_as_transfer_by_metadata(tmp_path):
    from fedotllm.agents.evolve.controller.curator import validate_procedure

    library, proposal_id, cases, responses, _ = replay_inputs(tmp_path)
    clone = json.loads(json.dumps(cases[0]))
    manifest = json.loads(Path(clone["manifest"]).read_text())
    path = tmp_path / "renamed.json"
    write_json(
        path, {**manifest, "fixer_call_id": "f" * 32, "hypothesis_id": "renamed"}
    )
    clone.update(role="transfer", manifest=str(path))
    cases[2] = clone
    result = validate_procedure(
        library,
        proposal_id,
        cases,
        inference=ScriptedInference(responses),
        max_queries=3,
        max_cost_usd=0.1,
        workspace=tmp_path / "validation",
    )
    assert result["status"] == "not_evaluated"
    assert result["budget"]["queries_started"] == 0


def test_validation_same_training_target_with_new_expected_values_is_not_transfer(
    tmp_path,
):
    from fedotllm.agents.evolve.controller.curator import validate_procedure

    library, proposal_id, cases, responses, _ = replay_inputs(tmp_path)
    cases[2]["oracle"]["target"] = dict(cases[0]["oracle"]["target"])
    result = validate_procedure(
        library,
        proposal_id,
        cases,
        inference=ScriptedInference(responses),
        max_queries=3,
        max_cost_usd=0.1,
        workspace=tmp_path / "validation",
    )
    assert result["status"] == "not_evaluated"
    assert result["budget"]["queries_started"] == 0


def test_validation_requires_trigger_coverage_for_every_training_evidence(tmp_path):
    from fedotllm.agents.evolve.controller.curator import validate_procedure

    library, proposal_id, cases, responses, _ = replay_inputs(tmp_path)
    proposal = library.get_proposal(proposal_id)
    proposal_id = library.put_proposal(
        {**proposal, "evidence_ids": [*proposal["evidence_ids"], "f" * 64]}
    )
    result = validate_procedure(
        library,
        proposal_id,
        cases,
        inference=ScriptedInference(responses),
        max_queries=3,
        max_cost_usd=0.1,
        workspace=tmp_path / "validation",
    )
    assert result["status"] == "not_evaluated"
    assert result["budget"]["queries_started"] == 0


def test_validation_duplicate_behavior_cannot_hide_behind_different_lead_line(tmp_path):
    from fedotllm.agents.evolve.controller.curator import validate_procedure

    library, proposal_id, cases, responses, _ = replay_inputs(tmp_path)
    clone = json.loads(json.dumps(cases[0]))
    manifest = json.loads(Path(clone["manifest"]).read_text())
    path = tmp_path / "another-line.json"
    write_json(path, {**manifest, "lead": {**manifest["lead"], "line": 2}})
    clone.update(role="regression", manifest=str(path))
    cases[1] = clone
    result = validate_procedure(
        library,
        proposal_id,
        cases,
        inference=ScriptedInference(responses),
        max_queries=3,
        max_cost_usd=0.1,
        workspace=tmp_path / "validation",
    )
    assert result["status"] == "not_evaluated"
    assert result["budget"]["queries_started"] == 0


@pytest.mark.parametrize(
    "field,value",
    [("run_id", "orphan-run"), ("feedback", "repair hint"), ("saved_candidate", True)],
)
def test_collect_rejects_foreign_run_and_post_repair_inputs(tmp_path, field, value):
    workspace, _, _ = complete_experience(tmp_path)
    path = workspace / "procedure_cases" / (("a" * 32) + ".json")
    manifest = json.loads(path.read_text())
    write_json(path, {**manifest, field: value})
    result = collect_experience(workspace)
    assert result["status"] == "not_evaluated"
    assert result["groups"] == []


def test_validation_rejects_constant_observation_even_with_target_call(tmp_path):
    from fedotllm.agents.evolve.controller.curator import validate_procedure

    library, proposal_id, cases, responses, _ = replay_inputs(tmp_path)
    responses[0]["behavior_probe"] = (
        "from fedot.tiny import compute\ncompute(1)\nprint('EVOLVE_OBSERVATION=2')"
    )
    result = validate_procedure(
        library,
        proposal_id,
        cases,
        inference=ScriptedInference(responses),
        max_queries=3,
        max_cost_usd=0.1,
        workspace=tmp_path / "validation",
    )
    assert result["status"] == "rejected"
    assert result["cases"][0]["status"] == "failed"
    with pytest.raises(ValueError):
        library.approve(proposal_id, result["validation_id"])


def test_validation_budget_is_shared_across_cases_and_blocks_promotion(tmp_path):
    from fedotllm.agents.evolve.controller.curator import validate_procedure

    library, proposal_id, cases, responses, _ = replay_inputs(tmp_path)
    result = validate_procedure(
        library,
        proposal_id,
        cases,
        inference=ScriptedInference(responses),
        max_queries=1,
        max_cost_usd=0.1,
        workspace=tmp_path / "validation",
    )
    assert result["status"] == "not_evaluated"
    assert result["budget"]["queries_started"] == 1
    assert [case["status"] for case in result["cases"]] == [
        "passed",
        "not_evaluated",
        "not_evaluated",
    ]
    with pytest.raises(ValueError):
        library.approve(proposal_id, result["validation_id"])


def test_validation_apply_permission_failure_is_incomplete_not_rejection(
    tmp_path, monkeypatch
):
    from fedotllm.agents.evolve.agents import fixer
    from fedotllm.agents.evolve.controller.curator import validate_procedure

    library, proposal_id, cases, responses, _ = replay_inputs(tmp_path)

    def denied(*args, **kwargs):
        raise PermissionError("fixture is read only")

    monkeypatch.setattr(fixer, "apply_patch", denied)
    result = validate_procedure(
        library,
        proposal_id,
        cases,
        inference=ScriptedInference(responses),
        max_queries=3,
        max_cost_usd=0.1,
        workspace=tmp_path / "validation",
    )
    assert result["status"] == "not_evaluated"
    assert all(case["status"] == "not_evaluated" for case in result["cases"])


def test_validation_missing_manifest_stays_incomplete_without_calling_model(tmp_path):
    from fedotllm.agents.evolve.controller.curator import validate_procedure

    library, proposal_id, cases, responses, _ = replay_inputs(tmp_path)
    Path(cases[1]["manifest"]).unlink()
    result = validate_procedure(
        library,
        proposal_id,
        cases,
        inference=ScriptedInference(responses),
        max_queries=3,
        max_cost_usd=0.1,
        workspace=tmp_path / "validation",
    )
    assert result["status"] == "not_evaluated"
    assert result["budget"]["queries_started"] == 0


def test_validation_requires_procedure_to_have_been_offered(tmp_path):
    from fedotllm.agents.evolve.controller.curator import validate_procedure

    library, proposal_id, cases, responses, _ = replay_inputs(tmp_path)
    original = library.get_proposal(proposal_id)
    unavailable_id = library.put_proposal({**original, "conditions": ["apply_failed"]})
    result = validate_procedure(
        library,
        unavailable_id,
        cases,
        inference=ScriptedInference(responses),
        max_queries=3,
        max_cost_usd=0.1,
        workspace=tmp_path / "validation",
    )
    assert result["status"] == "not_evaluated"
    assert all(
        case["reason_code"] == "procedure_not_offered" for case in result["cases"]
    )


def test_validation_replays_conditional_procedure_from_real_fixer_manifest(tmp_path):
    from fedotllm.agents.evolve.agents.fixer import fix_lead
    from fedotllm.agents.evolve.controller.curator import validate_procedure
    from fedotllm.agents.evolve.execution.checkout import create_experiment_checkout

    library, proposal_id, cases, responses, source = replay_inputs(tmp_path)
    original = library.get_proposal(proposal_id)
    experience = tmp_path / "actual-experience"
    template_workspace = Path(cases[0]["experience_workspace"])
    for case, response in zip(cases, responses):
        manifest = json.loads(Path(case["manifest"]).read_text())
        checkout = create_experiment_checkout(
            source, experience, run_id="run", candidate_id=case["role"]
        )
        before = set((experience / "procedure_cases").glob("*.json"))
        attempts = (
            [{**response, "old_code": "return value + 999"}, response]
            if case["role"] == "trigger"
            else [response]
        )
        candidate = fix_lead(
            checkout,
            MatchSite(**manifest["lead"]),
            inference=ScriptedInference(attempts),
            workspace=experience,
            max_edits=manifest["max_edits"],
            validate_behavior_probe=True,
            technical_identity={
                **{key: original[key] for key in (
                    "source_hash", "contract_hash", "model_hash"
                )},
                "source_path": str(source),
                "run_id": "run",
                "signals": ["apply_failed"],
            },
        )
        assert candidate is not None
        generated = set((experience / "procedure_cases").glob("*.json")) - before
        assert len(generated) == 1
        case.update(
            manifest=str(generated.pop()), experience_workspace=str(experience)
        )
    for name in ("campaign_summary.json", "checkpoint.json"):
        write_json(experience / name, json.loads((template_workspace / name).read_text()))
    collected = collect_experience(experience)
    assert collected["status"] == "collected"
    assert len(collected["groups"]) == 1
    conditional_id = library.put_proposal({
        **original,
        "conditions": ["apply_failed"],
        "evidence_ids": [collected["groups"][0]["evidence_id"]],
    })

    result = validate_procedure(
        library,
        conditional_id,
        cases,
        inference=ScriptedInference(responses),
        max_queries=3,
        max_cost_usd=0.1,
        workspace=tmp_path / "validation",
    )

    assert result["status"] == "validated"
    assert all(case["first_pass"] for case in result["cases"])
    assert library.approve(conditional_id, result["validation_id"])


def test_validation_rejects_repair_after_failed_first_patch(tmp_path):
    from fedotllm.agents.evolve.controller.curator import validate_procedure

    library, proposal_id, cases, responses, _ = replay_inputs(tmp_path)
    broken = {**responses[0], "old_code": "return value + 999"}
    result = validate_procedure(
        library,
        proposal_id,
        cases,
        inference=ScriptedInference([broken, *responses]),
        max_queries=4,
        max_cost_usd=0.1,
        workspace=tmp_path / "validation",
    )
    assert result["status"] == "rejected"
    assert result["cases"][0]["first_pass"] is False
    assert result["cases"][0]["reason_code"] == "repair_required"


def test_compare_keeps_both_orders_and_counts_incomplete_cases_and_setup_cost(tmp_path):
    from fedotllm.agents.evolve.controller.curator import compare_procedure

    library, proposal_id, cases, responses, _ = replay_inputs(tmp_path)
    result = compare_procedure(
        library,
        proposal_id,
        cases,
        inference=ScriptedInference(responses * 4),
        max_queries=1,
        max_cost_usd=0.1,
        workspace=tmp_path / "comparison",
    )
    assert result["orders"] == [["disabled", "enabled"], ["enabled", "disabled"]]
    assert len(result["runs"]) == 4
    assert sum(len(run["cases"]) for run in result["runs"]) == 12
    assert (
        sum(
            case["status"] == "passed"
            for run in result["runs"]
            for case in run["cases"]
        )
        == 1
    )
    assert result["budget"]["queries_started"] == 1
    assert result["costs"]["execution_usd"] == 0.01
    assert result["costs"]["total_usd"] is None
    assert result["costs"]["curator_usd"] is None


@pytest.mark.parametrize("command", ["curate", "validate", "compare"])
def test_offline_model_calls_reject_environment_fallback_before_transport(
    tmp_path, monkeypatch, command
):
    from fedotllm.agents.evolve.controller.curator import (
        compare_procedure,
        validate_procedure,
    )

    library, proposal_id, cases, responses, _ = replay_inputs(tmp_path)
    inference = ScriptedInference(responses)
    monkeypatch.setenv("FEDOTLLM_LLM_FALLBACK", "uncontrolled-model")
    with pytest.raises(ValueError, match="model_contract_invalid"):
        if command == "curate":
            curate_procedures(
                Path(cases[0]["experience_workspace"]), library, inference=inference
            )
        else:
            function = (
                validate_procedure if command == "validate" else compare_procedure
            )
            function(
                library,
                proposal_id,
                cases,
                inference=inference,
                max_queries=3,
                max_cost_usd=0.1,
                workspace=tmp_path / "output",
            )
    assert inference.usage["cost_usd"] == 0
