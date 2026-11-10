"""Explicit, local preparation and independent replay of Fixer procedures.

Private replay inputs and controller evidence never enter a Curator prompt.
Neither collection nor preparation activates a procedure in a campaign.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from fedotllm.agents.evolve.execution.checkout import source_fingerprint
from fedotllm.agents.evolve.storage.journal import read_jsonl


class _IncompleteEvidence(ValueError):
    pass


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _plain_path(path: Path) -> Path:
    """Refuse symlinks instead of quietly following a private evidence link."""
    path = path.absolute()
    if any(part.is_symlink() for part in (path, *path.parents)):
        raise _IncompleteEvidence("symlink_evidence")
    return path


def _private_path(workspace: Path, relative: str) -> Path:
    candidate = _plain_path(workspace / relative)
    if Path(relative).is_absolute() or not candidate.is_relative_to(workspace):
        raise _IncompleteEvidence("evidence_outside_workspace")
    if ".." in Path(relative).parts or not candidate.is_file():
        raise _IncompleteEvidence("missing_evidence")
    return candidate


def _object(path: Path) -> dict:
    value = json.loads(_plain_path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise _IncompleteEvidence("invalid_object")
    return value


def _strict_rows(path: Path) -> list[dict]:
    _plain_path(path)
    if not path.is_file():
        raise _IncompleteEvidence("missing_technical_events")
    content = path.read_bytes()
    if content and not content.endswith(b"\n"):
        raise _IncompleteEvidence("incomplete_technical_events")
    return read_jsonl(path, strict=True)


def _identity(row: dict) -> tuple[str, str, str]:
    return tuple(row[key] for key in ("source_hash", "contract_hash", "model_hash"))


def collect_experience(workspace: Path) -> dict:
    """Read a completed workspace and project proved failure-to-pass histories.

    All failures in a logical Fixer call remain in the history. Transport retries
    and a pass in a different call never become an internal recovery.
    """
    from fedotllm.agents.evolve.storage.procedures import (
        content_hash,
        project_technical_events,
    )

    workspace = _plain_path(Path(workspace)).resolve()
    incomplete = {"status": "not_evaluated", "event_count": 0, "groups": []}
    try:
        summary = _object(workspace / "campaign_summary.json")
        checkpoint = _object(workspace / "checkpoint.json")
        if (
            summary.get("immutable_source") is not True
            or checkpoint.get("immutable_source") is not True
            or checkpoint.get("stage") != "campaign_complete"
            or not summary.get("run_id")
            or checkpoint.get("run_id") != summary["run_id"]
        ):
            raise _IncompleteEvidence("campaign_not_complete")
        source = _plain_path(Path(summary["source"]))
        if not source.is_dir():
            raise _IncompleteEvidence("missing_source")
        if any(path.is_symlink() for path in source.rglob("*")):
            raise _IncompleteEvidence("symlink_source")
        before = summary["source_hash_before"]
        if (
            before != summary["source_hash_after"]
            or source_fingerprint(source) != before
        ):
            raise _IncompleteEvidence("source_changed")
        rows = _strict_rows(workspace / "technical_events.jsonl")
        grouped = defaultdict(list)
        timeline = []
        for raw in rows:
            if raw.get("event") != "technical_attempt":
                continue
            projected = project_technical_events([raw])
            if len(projected) != 1 or raw.get("source_hash") != before:
                raise _IncompleteEvidence("invalid_technical_event")
            if raw.get("run_id") != summary["run_id"]:
                raise _IncompleteEvidence("foreign_run_evidence")
            if raw["status"] == "passed" and raw["reason_code"] not in {
                "ok",
                "repaired",
            }:
                raise _IncompleteEvidence("incomplete_reason_is_not_pass")
            if (
                raw["action"] in {"apply_patch", "probe_preflight", "probe_repair"}
                and raw["origin"] != "controller"
            ):
                raise _IncompleteEvidence("invalid_gate_origin")
            evidence = _private_path(workspace, raw["evidence_path"])
            if _sha(evidence) != raw["evidence_hash"]:
                raise _IncompleteEvidence("evidence_hash_mismatch")
            proof = _object(evidence)
            expected = {
                key: value
                for key, value in raw.items()
                if key not in {"evidence_path", "evidence_hash", "ts", "schema_version"}
            }
            normalized_proof = {
                key: value for key, value in proof.items() if key != "schema_version"
            }
            if proof.get("schema_version", 1) != 1 or normalized_proof != expected:
                raise _IncompleteEvidence("evidence_content_mismatch")
            key = (raw["fixer_call_id"], raw["stage"], *_identity(raw))
            # Arbitrary branch identifiers can contain user/model prose. They
            # locate private evidence but have no place in a model projection.
            model_event = {
                name: value
                for name, value in projected[0].items()
                if name
                not in {"fixer_call_id", "hypothesis_id", "proposal_id", "run_id"}
            }
            grouped[key].append((raw, model_event))
            timeline.append((raw, model_event))
        groups = []
        for key, entries in grouped.items():
            call_id, stage, source_hash, contract_hash, model_hash = key
            gate = "apply_patch" if stage == "patch" else "probe_preflight"
            failures = [
                raw["attempt"]
                for raw, _ in entries
                if raw["action"] == gate and raw["status"] == "failed"
            ]
            passes = [
                raw["attempt"]
                for raw, _ in entries
                if raw["action"] == gate and raw["status"] == "passed"
            ]
            if not failures or not passes or max(passes) <= min(failures):
                continue
            # Navigation may be labelled with the enclosing probe task while
            # the failed gate is patch application. Preserve the actual whole
            # call order without claiming that every action caused recovery.
            history = [
                (raw, event)
                for raw, event in timeline
                if raw["fixer_call_id"] == call_id
                and _identity(raw) == (source_hash, contract_hash, model_hash)
            ]
            manifest_path = _private_path(workspace, f"procedure_cases/{call_id}.json")
            manifest = _object(manifest_path)
            if (
                manifest.get("fixer_call_id") != call_id
                or manifest.get("run_id") != summary["run_id"]
                or any(
                    raw.get("revision") != manifest.get("revision")
                    for raw, _ in history
                )
                or _identity(manifest) != (source_hash, contract_hash, model_hash)
            ):
                raise _IncompleteEvidence("manifest_identity_mismatch")
            if (
                manifest.get("feedback", "")
                or manifest.get("saved_candidate") is not False
            ):
                raise _IncompleteEvidence("unsupported_repaired_initial_state")
            projected = [projection for _, projection in history]
            evidence_id = content_hash(
                {
                    "events": projected,
                    "evidence_hashes": [raw["evidence_hash"] for raw, _ in history],
                    "manifest_hash": _sha(manifest_path),
                }
            )
            groups.append(
                {
                    "evidence_id": evidence_id,
                    "kind": stage,
                    "source_hash": source_hash,
                    "contract_hash": contract_hash,
                    "model_hash": model_hash,
                    "fixer_call_id": call_id,
                    "events": projected,
                    "manifest_path": str(manifest_path),
                    "internal_attempts": len({raw["attempt"] for raw, _ in history}),
                }
            )
        return {
            "status": "collected",
            "event_count": sum(len(v) for v in grouped.values()),
            "groups": sorted(
                groups,
                key=lambda group: (-group["internal_attempts"], group["evidence_id"]),
            ),
        }
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return {
            **incomplete,
            "reason_code": str(exc)
            if isinstance(exc, _IncompleteEvidence)
            else "corrupt_evidence",
        }


class _ProcedureDistillation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["patch", "probe"]
    steps: list[
        Literal[
            "read_source",
            "inspect_signature",
            "inspect_docs",
            "run_probe",
            "single_observation",
            "exact_search",
        ]
    ] = Field(min_length=1, max_length=6)
    conditions: list[str] = Field(default_factory=list, max_length=6)


def _library(value):
    from fedotllm.agents.evolve.storage.procedures import ProcedureLibrary

    return (
        value if isinstance(value, ProcedureLibrary) else ProcedureLibrary(Path(value))
    )


def _enforce_model_contract(inference) -> None:
    from fedotllm.agents.evolve.model_contract import build_model_contract

    contract = build_model_contract({"fixer": inference})
    if not contract["ok"]:
        raise ValueError(
            "model_contract_invalid: " + "; ".join(contract["diagnostics"])
        )


def curate_procedures(workspace: Path, library, *, inference=None) -> list[str]:
    """Distill at most two recoveries under one bounded provider budget."""
    from fedotllm.agents.evolve.storage.llm_audit import capture_structured_create
    from fedotllm.agents.evolve.storage.procedures import procedure_model_hash
    from fedotllm.agents.evolve.storage.run_budget import EvolveRunBudget

    collected = collect_experience(workspace)
    if inference is None or collected["status"] != "collected":
        return []
    _enforce_model_contract(inference)
    library = _library(library)
    ids = []
    with EvolveRunBudget((inference,), max_queries=2, max_cost_usd=0.25):
        for group in collected["groups"][:2]:
            if group["model_hash"] != procedure_model_hash(inference):
                continue
            evidence = {
                key: group[key]
                for key in (
                    "kind",
                    "source_hash",
                    "contract_hash",
                    "model_hash",
                    "events",
                )
            }
            prompt = (
                "Generalize this technical Fixer recovery into a reusable procedure. "
                "Return only kind, conditions (controller reason codes), and up to six "
                "distinct permitted steps. Do not return prose, code, paths, symbols, "
                "task locations, or solutions. Controller gates are not model actions.\n"
                + json.dumps(evidence, sort_keys=True)
            )
            try:
                distilled, _ = capture_structured_create(
                    inference, prompt, _ProcedureDistillation, stage="procedure_curator"
                )
                if distilled.kind != group["kind"]:
                    continue
                proposal = {
                    "schema_version": 1,
                    **distilled.model_dump(),
                    "parent_id": "",
                    **{
                        key: group[key]
                        for key in ("source_hash", "contract_hash", "model_hash")
                    },
                    "evidence_ids": [group["evidence_id"]],
                }
            except Exception:
                # No incomplete request or malformed schema creates a candidate.
                continue
            from fedotllm.agents.evolve.storage.procedures import PROCEDURE_CONDITIONS

            if (
                len(set(proposal["steps"])) != len(proposal["steps"])
                or len(set(proposal["conditions"])) != len(proposal["conditions"])
                or not set(proposal["conditions"]) <= PROCEDURE_CONDITIONS
            ):
                continue
            # Storage corruption is an explicit error, not a silently skipped
            # model response. Only transport/schema errors are handled above.
            ids.append(library.put_proposal(proposal))
    return list(dict.fromkeys(ids))


def _prepare_case(spec: dict, proposal: dict, inference) -> dict:
    """Freeze every declared input before the first validation provider call."""
    from fedotllm.agents.evolve.storage.procedures import (
        CONTRACT_HASH,
        content_hash,
        procedure_model_hash,
    )

    if not isinstance(spec, dict) or spec.get("role") not in {
        "trigger",
        "regression",
        "transfer",
    }:
        raise _IncompleteEvidence("invalid_fixture_role")
    source = _plain_path(Path(spec["source"]))
    manifest_path = _plain_path(Path(spec["manifest"]))
    manifest = _object(manifest_path)
    if any(path.is_symlink() for path in source.rglob("*")):
        raise _IncompleteEvidence("symlink_source")
    if (
        not source.is_dir()
        or source_fingerprint(source) != proposal["source_hash"]
        or _identity(manifest) != _identity(proposal)
        or proposal["contract_hash"] != CONTRACT_HASH
        or procedure_model_hash(inference) != proposal["model_hash"]
    ):
        raise _IncompleteEvidence("fixture_identity_mismatch")
    if manifest.get("schema_version") != 1 or not isinstance(
        manifest.get("lead"), dict
    ):
        raise _IncompleteEvidence("missing_replay_manifest")
    required = {
        "feedback",
        "verification",
        "validate_behavior_probe",
        "max_edits",
        "hypothesis_id",
        "fixer_call_id",
    }
    if not required <= manifest.keys():
        raise _IncompleteEvidence("missing_replay_input")
    if manifest.get("feedback", "") or manifest.get("saved_candidate") is not False:
        raise _IncompleteEvidence("unsupported_repaired_initial_state")
    if (
        type(manifest["validate_behavior_probe"]) is not bool
        or type(manifest["max_edits"]) is not int
        or not 1 <= manifest["max_edits"] <= 4
        or not all(
            isinstance(manifest[name], str)
            for name in ("feedback", "verification", "hypothesis_id")
        )
    ):
        raise _IncompleteEvidence("invalid_replay_input")
    from fedotllm.agents.evolve.types import MatchSite

    lead = MatchSite(**manifest["lead"])
    target_file = _private_path(source, lead.file_path)
    if not lead.file_path.startswith("fedot/") or _sha(target_file) != manifest.get(
        "lead_file_hash"
    ):
        raise _IncompleteEvidence("lead_hash_mismatch")
    if proposal["kind"] == "probe" and not manifest["validate_behavior_probe"]:
        raise _IncompleteEvidence("probe_contract_not_enabled")
    oracle = spec["oracle"]
    if not isinstance(oracle, dict) or set(oracle) != {
        "target",
        "stock_observation",
        "patched_observation",
        "sensitivity_edit",
        "sensitivity_observation",
    }:
        raise _IncompleteEvidence("missing_independent_oracle")
    expected = [
        oracle[name]
        for name in (
            "stock_observation",
            "patched_observation",
            "sensitivity_observation",
        )
    ]
    if (
        any(not isinstance(value, str) or "\n" in value for value in expected)
        or len(set(expected)) != 3
    ):
        raise _IncompleteEvidence("insensitive_oracle")
    target = oracle["target"]
    if (
        not isinstance(target, dict)
        or set(target) != {"file_path", "symbol"}
        or not isinstance(target["symbol"], str)
        or not target["symbol"]
        or not target["file_path"].startswith("fedot/")
    ):
        raise _IncompleteEvidence("invalid_trace_target")
    _private_path(source, target["file_path"])
    edit = oracle["sensitivity_edit"]
    if (
        not isinstance(edit, dict)
        or set(edit) != {"file_path", "old_code", "new_code"}
        or edit["file_path"] != target["file_path"]
        or not all(isinstance(value, str) and value for value in edit.values())
        or edit["old_code"] == edit["new_code"]
    ):
        raise _IncompleteEvidence("invalid_sensitivity_edit")
    training_evidence_ids = []
    if spec["role"] == "trigger":
        experience = collect_experience(Path(spec["experience_workspace"]))
        matches = [
            group
            for group in experience["groups"]
            if group["evidence_id"] in proposal["evidence_ids"]
            and Path(group["manifest_path"]) == manifest_path
            and group["kind"] == proposal["kind"]
        ]
        if experience["status"] != "collected" or not matches:
            raise _IncompleteEvidence("trigger_evidence_mismatch")
        training_evidence_ids = [group["evidence_id"] for group in matches]
    # Paths and call IDs locate files; they cannot make an otherwise duplicate
    # task qualify as a distinct transfer case.
    case_hash = content_hash({"source_hash": proposal["source_hash"], "oracle": oracle})
    return {
        "spec": spec,
        "source": source,
        "manifest_path": manifest_path,
        "manifest_hash": _sha(manifest_path),
        "manifest": manifest,
        "lead": lead,
        "oracle": oracle,
        "case_hash": case_hash,
        "training_evidence_ids": training_evidence_ids,
    }


def _observation(result) -> str | None:
    lines = [
        line.removeprefix("EVOLVE_OBSERVATION=")
        for line in result.stdout.splitlines()
        if line.startswith("EVOLVE_OBSERVATION=")
    ]
    return (
        lines[0]
        if result.status == "ok" and result.exit_code == 0 and len(lines) == 1
        else None
    )


def _independent_cases(cases: list[dict], proposal: dict) -> None:
    covered = {
        evidence_id for case in cases for evidence_id in case["training_evidence_ids"]
    }
    if covered != set(proposal["evidence_ids"]):
        raise _IncompleteEvidence("missing_trigger_evidence")
    if len({case["case_hash"] for case in cases}) != len(cases):
        raise _IncompleteEvidence("duplicate_fixture")
    training_targets = {
        (case["oracle"]["target"]["file_path"], case["oracle"]["target"]["symbol"])
        for case in cases
        if case["spec"]["role"] == "trigger"
    }
    training_leads = {
        (case["lead"].file_path, case["lead"].line)
        for case in cases
        if case["spec"]["role"] == "trigger"
    }
    for case in cases:
        if case["spec"]["role"] != "transfer":
            continue
        target = case["oracle"]["target"]
        if (target["file_path"], target["symbol"]) in training_targets or (
            case["lead"].file_path,
            case["lead"].line,
        ) in training_leads:
            raise _IncompleteEvidence("transfer_reuses_training_target")


def _replay_case(
    case: dict,
    proposal_id: str,
    proposal: dict,
    inference,
    workspace: Path,
    run_id: str,
    *,
    use_procedure: bool = True,
    require_first_pass: bool = True,
) -> dict:
    from fedotllm.agents.evolve.agents.fixer import fix_lead
    from fedotllm.agents.evolve.execution.checkout import create_experiment_checkout
    from fedotllm.agents.evolve.execution.patch import apply_patch
    from fedotllm.agents.evolve.execution.run_code import run_fedot_snippet
    from fedotllm.agents.evolve.storage.procedures import (
        project_technical_events,
        validation_snapshot,
    )
    from fedotllm.agents.evolve.types import PatchCandidate, PatchEdit

    source, manifest, oracle = case["source"], case["manifest"], case["oracle"]
    case_id = case["case_hash"]
    case_workspace = workspace / "cases" / case_id
    checkout = create_experiment_checkout(
        source, workspace, run_id=run_id, candidate_id=case_id
    )
    replay_error = None
    try:
        candidate = fix_lead(
            checkout,
            case["lead"],
            inference=inference,
            workspace=case_workspace,
            max_edits=manifest["max_edits"],
            feedback=manifest["feedback"],
            verification=manifest["verification"],
            validate_behavior_probe=manifest["validate_behavior_probe"],
            hypothesis_id=manifest["hypothesis_id"],
            validation_procedure=validation_snapshot(proposal_id, proposal)
            if use_procedure
            else None,
            technical_identity={"signals": manifest.get("signals", [])},
        )
    except Exception as exc:
        candidate, replay_error = None, type(exc).__name__
    event_path = case_workspace / "technical_events.jsonl"
    events = (
        project_technical_events(_strict_rows(event_path))
        if event_path.is_file()
        else []
    )
    gate = "apply_patch" if proposal["kind"] == "patch" else "probe_preflight"
    gates = [
        event
        for event in events
        if event["action"] == gate and event["origin"] == "controller"
    ]
    corrective_attempts = max((event["attempt"] for event in gates), default=1) - 1
    result = {
        "role": case["spec"]["role"],
        "case_hash": case_id,
        "status": "failed",
        "first_pass": False,
        "corrective_attempts": corrective_attempts,
    }
    if replay_error or any(
        event["status"] == "not_evaluated"
        and event["reason_code"] in {"apply_error", "model_error", "budget_exhausted"}
        for event in events
    ):
        return {
            **result,
            "status": "not_evaluated",
            "reason_code": "replay_not_completed",
            "error_type": replay_error,
        }
    if candidate is None:
        return result
    if candidate.proposed_test_edits:
        return {**result, "reason_code": "test_edit_not_accepted"}
    usage_path = case_workspace / "procedure_usage.jsonl"
    offered = read_jsonl(usage_path, strict=True) if usage_path.is_file() else []
    if use_procedure and not any(
        proposal_id in event.get("offered", []) for event in offered
    ):
        return {
            **result,
            "status": "not_evaluated",
            "reason_code": "procedure_not_offered",
        }
    if any(_identity(event) != _identity(proposal) for event in events):
        return {
            **result,
            "status": "not_evaluated",
            "reason_code": "replay_identity_changed",
        }
    first_pass = bool(gates) and all(
        event["status"] == "passed" and event["attempt"] == 1 for event in gates
    )
    if require_first_pass and not first_pass:
        return {**result, "reason_code": "repair_required"}
    # The same model-authored probe must invoke the target and track runtime
    # behavior on stock, the actual patch, and a private controller mutation.
    stock = create_experiment_checkout(
        source, workspace, run_id=run_id, candidate_id=case_id + "-stock"
    )
    sensitivity = create_experiment_checkout(
        source, workspace, run_id=run_id, candidate_id=case_id + "-sensitivity"
    )
    edit = oracle["sensitivity_edit"]
    perturbation = PatchCandidate(candidate_id="oracle", edits=[PatchEdit(**edit)])
    if not apply_patch(sensitivity, perturbation):
        return {
            **result,
            "status": "not_evaluated",
            "reason_code": "invalid_sensitivity_edit",
        }
    observed = []
    for path, expected_key in [
        (stock, "stock_observation"),
        (checkout, "patched_observation"),
        (sensitivity, "sensitivity_observation"),
    ]:
        outcome = run_fedot_snippet(
            path, candidate.behavior_probe, timeout_s=10, trace_target=oracle["target"]
        )
        if outcome.status in {"timeout", "unavailable", "blocked"}:
            return {
                **result,
                "status": "not_evaluated",
                "reason_code": "oracle_not_completed",
            }
        value = _observation(outcome)
        observed.append(
            {
                "target_reached": outcome.target_reached,
                "observation": value,
                "expected": oracle[expected_key],
                "status": outcome.status,
            }
        )
        if outcome.target_reached is not True or value != oracle[expected_key]:
            return {**result, "reason_code": "oracle_failed", "observations": observed}
    return {
        **result,
        "status": "passed",
        "first_pass": first_pass,
        "corrective_attempts": corrective_attempts,
        "observations": observed,
    }


def validate_procedure(
    library,
    proposal_id: str,
    cases: list[dict],
    *,
    inference,
    max_queries: int,
    max_cost_usd: float,
    workspace: Path,
) -> dict:
    """Replay one proposed procedure through real Fixer and frozen local cases.

    The explicit limits cover every case and every internal Fixer/repair call.
    Validation writes evidence only; activation remains a separate human action.
    """
    from fedotllm.agents.evolve.storage.journal import write_json_atomic
    from fedotllm.agents.evolve.storage.procedures import content_hash
    from fedotllm.agents.evolve.storage.run_budget import EvolveRunBudget

    if (
        type(max_queries) is not int
        or max_queries < 0
        or not math.isfinite(max_cost_usd)
        or max_cost_usd < 0
    ):
        raise ValueError(
            "validation requires explicit finite non-negative query and cost limits"
        )
    if not isinstance(cases, list) or not cases:
        raise ValueError("validation requires an explicit nonempty case list")
    _enforce_model_contract(inference)
    cases = json.loads(json.dumps(cases, allow_nan=False))
    library = _library(library)
    proposal = library.get_proposal(proposal_id)
    workspace = _plain_path(Path(workspace)).resolve()
    run_id = "procedure-validation-" + uuid.uuid4().hex
    output = workspace / "validation_runs" / run_id
    output.mkdir(parents=True, exist_ok=False)
    fallback = [
        {
            "role": spec.get("role", "trigger")
            if isinstance(spec, dict)
            else "trigger",
            "case_hash": content_hash({"declared_fixture": spec, "index": index}),
            "status": "not_evaluated",
            "first_pass": False,
        }
        for index, spec in enumerate(cases)
    ]
    details = []
    with EvolveRunBudget(
        (inference,), max_queries=max_queries, max_cost_usd=max_cost_usd
    ) as budget:
        try:
            if {spec.get("role") for spec in cases} != {
                "trigger",
                "regression",
                "transfer",
            }:
                raise _IncompleteEvidence("missing_validation_roles")
            prepared = [_prepare_case(spec, proposal, inference) for spec in cases]
            _independent_cases(prepared, proposal)
            write_json_atomic(output / "declared_cases.json", cases)
            for case in prepared:
                try:
                    detail = _replay_case(
                        case, proposal_id, proposal, inference, output, run_id
                    )
                except Exception as exc:
                    detail = {
                        "role": case["spec"]["role"],
                        "case_hash": case["case_hash"],
                        "status": "not_evaluated",
                        "first_pass": False,
                        "reason_code": "replay_not_completed",
                        "error_type": type(exc).__name__,
                    }
                details.append(detail)
            if any(
                source_fingerprint(case["source"]) != proposal["source_hash"]
                or _sha(case["manifest_path"]) != case["manifest_hash"]
                for case in prepared
            ):
                raise _IncompleteEvidence("validation_input_changed")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            details = [
                {
                    **case,
                    "reason_code": str(exc)
                    if isinstance(exc, _IncompleteEvidence)
                    else "invalid_fixture",
                }
                for case in fallback
            ]
    from fedotllm.agents.evolve.storage.procedures import _controller_validation_receipt

    write_json_atomic(output / "replay_results.json", details)
    receipt = _controller_validation_receipt(
        proposal_id, proposal, details, workspace=output
    )
    validation_id = library.record_validation(proposal_id, receipt)
    statuses = {case["status"] for case in details}
    status = (
        "not_evaluated"
        if "not_evaluated" in statuses
        else "rejected"
        if "failed" in statuses
        else "validated"
    )
    result = {
        "validation_id": validation_id,
        "proposal_id": proposal_id,
        "status": status,
        "cases": details,
        "budget": budget.snapshot().to_dict(),
        "workspace": str(output),
    }
    write_json_atomic(output / "result.json", result)
    return result


def compare_procedure(
    library,
    proposal_id: str,
    cases: list[dict],
    *,
    inference,
    max_queries: int,
    max_cost_usd: float,
    workspace: Path,
    orders=(("disabled", "enabled"), ("enabled", "disabled")),
) -> dict:
    """Measure identical frozen inputs with/without guidance in declared orders.

    Setup costs unavailable to this invocation stay explicitly unknown; this
    report cannot turn an incomplete cost ledger into a total-savings claim.
    Every declared case stays in the denominator after timeout or budget expiry.
    """
    from fedotllm.agents.evolve.storage.journal import write_json_atomic
    from fedotllm.agents.evolve.storage.procedures import content_hash
    from fedotllm.agents.evolve.storage.run_budget import EvolveRunBudget

    if (
        type(max_queries) is not int
        or max_queries < 0
        or not math.isfinite(max_cost_usd)
        or max_cost_usd < 0
        or not isinstance(cases, list)
        or not cases
    ):
        raise ValueError(
            "comparison requires explicit cases and finite non-negative limits"
        )
    _enforce_model_contract(inference)
    cases = json.loads(json.dumps(cases, allow_nan=False))
    declared_orders = [list(order) for order in orders]
    if not declared_orders or any(
        sorted(order) != ["disabled", "enabled"] for order in declared_orders
    ):
        raise ValueError("each declared order must contain enabled and disabled once")
    library = _library(library)
    proposal = library.get_proposal(proposal_id)
    run_id = "procedure-comparison-" + uuid.uuid4().hex
    output = _plain_path(Path(workspace)).resolve() / "comparison_runs" / run_id
    output.mkdir(parents=True, exist_ok=False)
    declared = {"proposal_id": proposal_id, "cases": cases, "orders": declared_orders}
    write_json_atomic(output / "declared_comparison.json", declared)
    runs, prepared, preparation_error = [], [], None
    try:
        if {spec.get("role") for spec in cases} != {
            "trigger",
            "regression",
            "transfer",
        }:
            raise _IncompleteEvidence("missing_validation_roles")
        prepared = [_prepare_case(spec, proposal, inference) for spec in cases]
        _independent_cases(prepared, proposal)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        preparation_error = (
            str(exc) if isinstance(exc, _IncompleteEvidence) else "invalid_fixture"
        )
    with EvolveRunBudget(
        (inference,), max_queries=max_queries, max_cost_usd=max_cost_usd
    ) as budget:
        for order_index, order in enumerate(declared_orders):
            for arm in order:
                started = time.monotonic()
                usage_before = dict(getattr(inference, "usage", {}))
                queries_before = budget.queries_started
                rows = []
                for index, spec in enumerate(cases):
                    case = prepared[index] if prepared else None
                    default = {
                        "role": spec.get("role", "trigger"),
                        "case_hash": case["case_hash"]
                        if case
                        else content_hash({"declared_fixture": spec, "index": index}),
                        "status": "not_evaluated",
                        "first_pass": False,
                    }
                    if preparation_error:
                        rows.append({**default, "reason_code": preparation_error})
                        continue
                    if (
                        budget.snapshot().query_limit_reached
                        or budget.snapshot().cost_limit_reached
                    ):
                        rows.append({**default, "reason_code": "budget_exhausted"})
                        continue
                    try:
                        row = _replay_case(
                            case,
                            proposal_id,
                            proposal,
                            inference,
                            output / f"order-{order_index}-{arm}",
                            run_id,
                            use_procedure=arm == "enabled",
                            require_first_pass=False,
                        )
                    except Exception as exc:
                        row = {
                            **default,
                            "reason_code": "replay_not_completed",
                            "error_type": type(exc).__name__,
                        }
                    rows.append(row)
                usage_after = getattr(inference, "usage", {})
                usage_delta = {
                    key: usage_after.get(key, 0) - usage_before.get(key, 0)
                    for key in set(usage_before) | set(usage_after)
                    if isinstance(usage_after.get(key, 0), (int, float))
                    and isinstance(usage_before.get(key, 0), (int, float))
                }
                runs.append(
                    {
                        "order_index": order_index,
                        "arm": arm,
                        "cases": rows,
                        "queries_started": budget.queries_started - queries_before,
                        "usage": usage_delta,
                        "elapsed_s": time.monotonic() - started,
                        "first_pass_count": sum(
                            row["status"] == "passed" and row["first_pass"]
                            for row in rows
                        ),
                        "completed_count": sum(
                            row["status"] == "passed" for row in rows
                        ),
                        "not_evaluated_count": sum(
                            row["status"] == "not_evaluated" for row in rows
                        ),
                    }
                )
    immutable = bool(prepared) and all(
        source_fingerprint(case["source"]) == proposal["source_hash"]
        and _sha(case["manifest_path"]) == case["manifest_hash"]
        for case in prepared
    )
    if not immutable:
        for run in runs:
            for row in run["cases"]:
                row.update(
                    status="not_evaluated",
                    first_pass=False,
                    reason_code="comparison_input_unverified",
                )
            run.update(
                first_pass_count=0,
                completed_count=0,
                not_evaluated_count=len(run["cases"]),
            )
    result = {
        "schema_version": 1,
        "kind": "candidate_comparison",
        "proposal_id": proposal_id,
        "orders": declared_orders,
        "comparison_hash": content_hash(declared),
        "runs": runs,
        "budget": budget.snapshot().to_dict(),
        "immutable_source": immutable,
        "costs": {
            "execution_usd": budget.snapshot().actual_cost_usd,
            "curator_usd": None,
            "validation_usd": None,
            "total_usd": None,
        },
        "workspace": str(output),
    }
    write_json_atomic(output / "result.json", result)
    return result
