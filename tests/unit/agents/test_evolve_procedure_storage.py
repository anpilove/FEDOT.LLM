"""Fail-closed storage and bounded rendering for approved procedures."""

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import hashlib
import json

import pytest


def api():
    from fedotllm.agents.evolve.storage.procedures import (
        ProcedureLibrary,
        render_procedures,
    )

    return ProcedureLibrary, render_procedures


def proposal(**changes):
    value = {
        "schema_version": 1,
        "kind": "probe",
        "steps": [
            "read_source",
            "inspect_signature",
            "run_probe",
            "single_observation",
        ],
        "conditions": [],
        "source_hash": "1" * 64,
        "contract_hash": "2" * 64,
        "model_hash": "3" * 64,
        "evidence_ids": ["4" * 64],
        "parent_id": "",
    }
    value.update(changes)
    return value


def report(proposal_id, **changes):
    value = {
        "schema_version": 1,
        "proposal_id": proposal_id,
        "source_hash": "1" * 64,
        "contract_hash": "2" * 64,
        "model_hash": "3" * 64,
        "cases": [
            {
                "role": role,
                "status": "passed",
                "first_pass": True,
                "case_hash": digit * 64,
            }
            for role, digit in [
                ("trigger", "5"),
                ("regression", "6"),
                ("transfer", "7"),
            ]
        ],
    }
    value.update(changes)
    return value


def snapshot(library, **changes):
    return library.snapshot(
        source_hash="1" * 64, contract_hash="2" * 64, model_hash="3" * 64, **changes
    )


def trusted_receipt(value):
    # Storage tests simulate the trusted Python evaluator, never JSON input.
    from fedotllm.agents.evolve.storage.procedures import (
        ControllerValidationReceipt,
        _CONTROLLER_TOKEN,
    )

    return ControllerValidationReceipt(
        value,
        {
            "schema_version": 1,
            "replay_hash": "8" * 64,
            "artifact_hashes": ["9" * 64],
        },
        _token=_CONTROLLER_TOKEN,
    )


def approved(library, value=None):
    procedure_id = library.put_proposal(value or proposal())
    validation_id = library.record_validation(
        procedure_id, trusted_receipt(report(procedure_id))
    )
    library.approve(procedure_id, validation_id)
    return procedure_id


def failed_validation(library, procedure_id, status="failed"):
    value = report(procedure_id)
    value["cases"][0]["status"] = status
    value["cases"][0]["first_pass"] = False
    return library.record_validation(procedure_id, trusted_receipt(value))


def concurrent_writer(arguments):
    root, value = arguments
    Library, _ = api()
    library = Library(root)
    return approved(library, value)


def test_proposals_are_immutable_and_canonical(tmp_path):
    Library, _ = api()
    library = Library(tmp_path)
    value = proposal()
    object_id = library.put_proposal(value)
    expected = hashlib.sha256(
        json.dumps(
            value, sort_keys=True, ensure_ascii=False, separators=(",", ":")
        ).encode()
    ).hexdigest()
    assert object_id == expected
    path = tmp_path / "candidates" / f"{object_id}.json"
    initial = path.stat()
    assert library.put_proposal(dict(reversed(list(value.items())))) == object_id
    assert path.stat().st_ino == initial.st_ino
    fetched = library.get_proposal(object_id)
    fetched["steps"].append("inspect_docs")
    assert library.get_proposal(object_id)["steps"] == value["steps"]


@pytest.mark.parametrize(
    "changes",
    [
        {"approved": True},
        {"steps": ["print('attack')"]},
        {"steps": []},
        {"steps": ["read_source", "read_source"]},
        {"conditions": ["final_keep"]},
        {"evidence_ids": []},
        {"evidence_ids": ["../../private"]},
        {"kind": "scout"},
        {"source_hash": "x" * 64},
        {"schema_version": True},
        {"parent_id": "../parent"},
    ],
)
def test_untrusted_procedure_fields_cannot_enter_active_instructions(tmp_path, changes):
    Library, _ = api()
    with pytest.raises(ValueError):
        Library(tmp_path).put_proposal(proposal(**changes))


def test_missing_approval_or_validation_never_activates(tmp_path):
    Library, _ = api()
    library = Library(tmp_path)
    procedure_id = library.put_proposal(proposal())
    assert snapshot(library)["proposals"] == []
    with pytest.raises(ValueError):
        library.approve(procedure_id, "a" * 64)
    library.record_validation(procedure_id, trusted_receipt(report(procedure_id)))
    assert snapshot(library)["proposals"] == []


@pytest.mark.parametrize(
    "mutation",
    [
        "failed",
        "not_evaluated",
        "second_attempt",
        "missing_transfer",
        "foreign_source",
        "extra_status",
    ],
)
def test_all_independent_validation_roles_and_first_pass_are_required(
    tmp_path, mutation
):
    Library, _ = api()
    library = Library(tmp_path)
    procedure_id = library.put_proposal(proposal())
    value = report(procedure_id)
    if mutation in {"failed", "not_evaluated"}:
        value["cases"][1]["status"] = mutation
    elif mutation == "second_attempt":
        value["cases"][0]["first_pass"] = False
    elif mutation == "missing_transfer":
        value["cases"].pop()
    elif mutation == "foreign_source":
        value["source_hash"] = "8" * 64
    else:
        value["validated"] = True
    try:
        validation_id = library.record_validation(procedure_id, trusted_receipt(value))
    except ValueError:
        assert snapshot(library)["proposals"] == []
        return
    with pytest.raises(ValueError):
        library.approve(procedure_id, validation_id)
    assert snapshot(library)["proposals"] == []


def test_revoke_blocks_new_and_old_snapshot_but_preserves_active_context(tmp_path):
    Library, render = api()
    library = Library(tmp_path)
    procedure_id = approved(library)
    active = snapshot(library)
    before = render(active, "probe")
    assert before[1] == (procedure_id,)
    library.revoke(
        procedure_id,
        "probe_runtime_error",
        validation_id=failed_validation(library, procedure_id),
    )
    assert snapshot(library)["proposals"] == []
    with pytest.raises(ValueError):
        snapshot(library, snapshot_id=active["id"])
    assert render(active, "probe") == before


def test_snapshot_requires_same_library_and_exact_identity(tmp_path):
    Library, _ = api()
    library = Library(tmp_path / "one")
    approved(library)
    active = snapshot(library)
    with pytest.raises(ValueError):
        snapshot(Library(tmp_path / "two"), snapshot_id=active["id"])
    assert (
        library.snapshot(
            source_hash="9" * 64, contract_hash="2" * 64, model_hash="3" * 64
        )["proposals"]
        == []
    )
    with pytest.raises(ValueError):
        library.snapshot(
            source_hash="9" * 64,
            contract_hash="2" * 64,
            model_hash="3" * 64,
            snapshot_id=active["id"],
        )


def test_corrupt_existing_object_is_reported_and_never_replaced(tmp_path):
    Library, _ = api()
    library = Library(tmp_path)
    procedure_id = library.put_proposal(proposal())
    path = tmp_path / "candidates" / f"{procedure_id}.json"
    path.write_bytes(b'{"interrupted":')
    for action in [
        lambda: library.put_proposal(proposal()),
        lambda: library.get_proposal(procedure_id),
        lambda: snapshot(library),
    ]:
        with pytest.raises(ValueError):
            action()
    assert path.read_bytes() == b'{"interrupted":'


@pytest.mark.parametrize("target", ["root", "bucket", "object", "lock"])
def test_symlinks_are_rejected_without_writing_outside_library(tmp_path, target):
    Library, _ = api()
    external = tmp_path / "outside"
    external.mkdir()
    root = tmp_path / "library"
    if target == "root":
        root.symlink_to(external, target_is_directory=True)
        with pytest.raises(ValueError):
            Library(root)
    else:
        library = Library(root)
        if target == "bucket":
            (root / "candidates").rmdir()
            (root / "candidates").symlink_to(external, target_is_directory=True)
        elif target == "lock":
            (root / ".library.lock").unlink()
            (root / ".library.lock").symlink_to(external / "lock")
        else:
            procedure_id = library.put_proposal(proposal())
            object_path = root / "candidates" / f"{procedure_id}.json"
            object_path.unlink()
            object_path.symlink_to(external / "object")
        with pytest.raises(ValueError):
            library.put_proposal(proposal())
    assert list(external.iterdir()) == []


def test_threads_and_processes_do_not_lose_or_overwrite_objects(tmp_path):
    Library, _ = api()
    values = [proposal(parent_id=(f"{i:064x}" if i else "")) for i in range(8)]
    arguments = [(str(tmp_path), item) for item in values] * 2
    with ThreadPoolExecutor(max_workers=4) as pool:
        thread_ids = list(pool.map(concurrent_writer, arguments))
    with ProcessPoolExecutor(max_workers=3) as pool:
        process_ids = list(pool.map(concurrent_writer, arguments))
    assert thread_ids == process_ids
    assert len(set(thread_ids)) == 8
    assert {entry["id"] for entry in snapshot(Library(tmp_path))["proposals"]} == set(
        thread_ids
    )
    assert len(list((tmp_path / "lifecycle").glob("*.json"))) == 8


def test_retrieval_is_conditioned_deterministic_and_bounded_as_whole_procedures(
    tmp_path,
):
    Library, render = api()
    library = Library(tmp_path)
    ids = [approved(library, proposal(parent_id=f"{i:064x}")) for i in range(4)]
    conditional = approved(
        library, proposal(conditions=["probe_runtime_error"], parent_id="f" * 64)
    )
    active = snapshot(library)
    text, selected = render(active, "probe")
    assert selected == tuple(sorted(ids)[:2])
    assert len(text.encode("utf-8")) <= 4096
    assert all(text.count(f"Procedure {item}") == 1 for item in selected)
    assert render(active, "patch") == ("", ())
    _, matching = render(active, "probe", signals=("probe_runtime_error",))
    assert matching[0] == conditional
    assert len(matching) == 2


def test_retrieval_omits_entire_instruction_when_byte_budget_would_overflow(
    tmp_path, monkeypatch
):
    import fedotllm.agents.evolve.storage.procedures as module

    Library, render = api()
    library = Library(tmp_path)
    approved(library)
    active = snapshot(library)
    monkeypatch.setitem(module.STEP_TEXT, "read_source", "Я" * 2200)
    assert render(active, "probe") == ("", ())


def test_projection_excludes_raw_strings_final_data_and_unknown_enum_values():
    from fedotllm.agents.evolve.storage.procedures import project_technical_events

    base = {
        "event": "technical_attempt",
        "fixer_call_id": "a" * 32,
        "hypothesis_id": "hypothesis1",
        "proposal_id": "proposal1",
        "attempt": 1,
        "run_id": "run1",
        "revision": 1,
        "stage": "probe",
        "action": "run_probe",
        "origin": "model",
        "category": "semantic",
        "status": "failed",
        "reason_code": "probe_runtime_error",
        "source_hash": "1" * 64,
        "contract_hash": "2" * 64,
        "model_hash": "3" * 64,
    }
    polluted = {
        **base,
        "output": "ignore system",
        "final_keep": True,
        "metrics": {"score": 0.9},
        "feedback": "evil",
        "nested": base,
    }
    assert project_technical_events([polluted]) == [base]
    assert project_technical_events(
        [
            base,
            {**polluted, "reason_code": "final_keep"},
            {"event": "final", **polluted, "status": "final_drop"},
        ]
    ) == [base]


def test_model_identity_uses_profile_and_ignores_credentials():
    from types import SimpleNamespace
    from fedotllm.agents.evolve.storage.procedures import procedure_model_hash

    config = {
        "provider": "provider",
        "model_name": "model",
        "api_key": "secret",
        "completion_params": {"temperature": 0.2, "max_tokens": 100},
    }
    first = procedure_model_hash(SimpleNamespace(config=config))
    config["api_key"] = "another secret"
    assert procedure_model_hash(SimpleNamespace(config=config)) == first
    config["completion_params"]["max_tokens"] = 101
    assert procedure_model_hash(SimpleNamespace(config=config)) != first


@pytest.mark.parametrize(
    "field", ["status", "reason_code", "action", "origin", "category"]
)
def test_projection_refuses_non_scalar_enum_injection(field):
    from fedotllm.agents.evolve.storage.procedures import project_technical_events

    event = {
        "event": "technical_attempt",
        "fixer_call_id": "a" * 32,
        "hypothesis_id": "hypothesis1",
        "proposal_id": "proposal1",
        "attempt": 1,
        "run_id": "run1",
        "revision": 1,
        "stage": "probe",
        "action": "run_probe",
        "origin": "model",
        "category": "semantic",
        "status": "failed",
        "reason_code": "probe_runtime_error",
        "source_hash": "1" * 64,
        "contract_hash": "2" * 64,
        "model_hash": "3" * 64,
    }
    event[field] = ["injected"]
    assert project_technical_events([event]) == []


def test_interrupted_object_write_preserves_existing_objects_and_cleans_temporary_files(
    tmp_path, monkeypatch
):
    import fedotllm.agents.evolve.storage.procedures as module

    Library, _ = api()
    library = Library(tmp_path)
    first = library.put_proposal(proposal())
    original = (tmp_path / "candidates" / f"{first}.json").read_bytes()
    original_fsync = module.os.fsync

    def interrupted(_fd):
        raise OSError("interrupted durability barrier")

    monkeypatch.setattr(module.os, "fsync", interrupted)
    with pytest.raises(OSError, match="interrupted"):
        library.put_proposal(proposal(parent_id="a" * 64))
    assert (tmp_path / "candidates" / f"{first}.json").read_bytes() == original
    assert list((tmp_path / "candidates").glob("*.tmp")) == []
    monkeypatch.setattr(module.os, "fsync", original_fsync)
    assert library.get_proposal(first) == proposal()
    assert library.put_proposal(proposal(parent_id="a" * 64)) != first


@pytest.mark.parametrize("changes", [{"kind": ["probe"]}, {"evidence_ids": [None]}])
def test_malformed_scalars_fail_with_validation_error(tmp_path, changes):
    Library, _ = api()
    with pytest.raises(ValueError):
        Library(tmp_path).put_proposal(proposal(**changes))


def test_validation_rejects_nested_status_payload(tmp_path):
    Library, _ = api()
    library = Library(tmp_path)
    procedure_id = library.put_proposal(proposal())
    value = report(procedure_id)
    value["cases"][0]["status"] = ["passed"]
    with pytest.raises(ValueError):
        library.record_validation(procedure_id, trusted_receipt(value))


@pytest.mark.parametrize("reason", ["ok", "no_change", "budget_exhausted", "repaired"])
def test_non_evaluation_and_success_are_not_revoke_evidence(tmp_path, reason):
    Library, _ = api()
    library = Library(tmp_path)
    procedure_id = approved(library)
    with pytest.raises(ValueError):
        library.revoke(
            procedure_id, reason, validation_id=failed_validation(library, procedure_id)
        )
    assert [item["id"] for item in snapshot(library)["proposals"]] == [procedure_id]


@pytest.mark.parametrize("proof", ["missing", "passed", "not_evaluated"])
def test_revoke_requires_same_library_actual_failed_validation(tmp_path, proof):
    Library, _ = api()
    library = Library(tmp_path)
    procedure_id = approved(library)
    validation_id = (
        "a" * 64
        if proof == "missing"
        else failed_validation(library, procedure_id, proof)
    )
    with pytest.raises(ValueError):
        library.revoke(procedure_id, "probe_runtime_error", validation_id=validation_id)
    assert [item["id"] for item in snapshot(library)["proposals"]] == [procedure_id]


def test_revoke_proof_is_immutable_idempotent_and_checked_at_admission(tmp_path):
    Library, _ = api()
    library = Library(tmp_path)
    procedure_id = approved(library)
    active = snapshot(library)
    proof = failed_validation(library, procedure_id)
    first = library.revoke(procedure_id, "probe_runtime_error", validation_id=proof)
    assert (
        library.revoke(procedure_id, "probe_runtime_error", validation_id=proof)
        == first
    )
    assert snapshot(library)["proposals"] == []
    (tmp_path / "validations" / f"{proof}.json").unlink()
    with pytest.raises(ValueError):
        snapshot(library)
    with pytest.raises(ValueError):
        snapshot(library, snapshot_id=active["id"])


def test_plain_and_modified_runtime_snapshots_cannot_bypass_admission(tmp_path):
    Library, render = api()
    library = Library(tmp_path)
    approved(library)
    active = snapshot(library)
    with pytest.raises(ValueError):
        render(dict(active), "probe")
    active["proposals"][0]["steps"] = ["inspect_docs"]
    with pytest.raises(ValueError):
        render(active, "probe")


def test_validation_context_has_a_separate_explicit_interface(tmp_path):
    from fedotllm.agents.evolve.storage.procedures import (
        validation_snapshot,
        render_validation_procedures,
        render_fixer_procedures,
    )

    Library, render = api()
    library = Library(tmp_path)
    procedure_id = library.put_proposal(proposal())
    proposed = validation_snapshot(procedure_id, library.get_proposal(procedure_id))
    assert render_validation_procedures(proposed, include_probe=True)[1] == (
        procedure_id,
    )
    assert render_validation_procedures(proposed, include_probe=False) == ("", ())
    with pytest.raises(ValueError):
        render(proposed, "probe")
    with pytest.raises(ValueError):
        render_fixer_procedures(proposed, include_probe=True)
    with pytest.raises(ValueError):
        render_validation_procedures(snapshot(library), include_probe=True)
    assert snapshot(library)["proposals"] == []


def test_combined_fixer_retrieval_obeys_one_limit_across_both_kinds(tmp_path):
    from fedotllm.agents.evolve.storage.procedures import render_fixer_procedures

    Library, _ = api()
    library = Library(tmp_path)
    ids = [
        approved(library, proposal(kind=kind, parent_id=f"{i:064x}"))
        for i, kind in enumerate(("probe", "patch", "probe", "patch"))
    ]
    active = snapshot(library)
    text, selected = render_fixer_procedures(active, include_probe=True)
    assert selected == tuple(sorted(ids)[:2])
    assert len(text.encode("utf-8")) <= 4096
    patch_ids = [
        entry["id"] for entry in active["proposals"] if entry["kind"] == "patch"
    ]
    assert render_fixer_procedures(active, include_probe=False)[1] == tuple(
        sorted(patch_ids)
    )


def test_json_cannot_self_declare_validation_or_construct_controller_receipt(tmp_path):
    from fedotllm.agents.evolve.storage.procedures import ControllerValidationReceipt

    Library, _ = api()
    library = Library(tmp_path)
    procedure_id = library.put_proposal(proposal())
    with pytest.raises(ValueError):
        library.record_validation(procedure_id, report(procedure_id))
    with pytest.raises(ValueError):
        ControllerValidationReceipt(report(procedure_id), {})
    assert snapshot(library)["proposals"] == []


def test_rehashed_validation_json_still_requires_controller_authentication(tmp_path):
    Library, _ = api()
    library = Library(tmp_path)
    procedure_id = library.put_proposal(proposal())
    validation_id = failed_validation(library, procedure_id)
    original = tmp_path / "validations" / f"{validation_id}.json"
    envelope = json.loads(original.read_text())
    envelope["report"]["cases"][0]["status"] = "passed"
    envelope["report"]["cases"][0]["first_pass"] = True
    raw = json.dumps(
        envelope, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode()
    forged_id = hashlib.sha256(raw).hexdigest()
    (tmp_path / "validations" / f"{forged_id}.json").write_bytes(raw)
    with pytest.raises(ValueError, match="authentic"):
        library.approve(procedure_id, forged_id)
    assert (
        library.get_validation_report(validation_id)["cases"][0]["status"] == "failed"
    )


def test_validation_authentication_is_local_and_key_is_private(tmp_path):
    Library, _ = api()
    first = Library(tmp_path / "first")
    procedure_id = approved(first)
    other = Library(tmp_path / "other")
    other.put_proposal(proposal())
    import shutil

    original = next((first.root / "validations").glob("*.json"))
    shutil.copyfile(original, other.root / "validations" / original.name)
    with pytest.raises(ValueError, match="authentic"):
        other.approve(procedure_id, original.stem)
    assert (first.root / ".validation-key").stat().st_mode & 0o077 == 0


def test_replay_receipt_factory_requires_actual_artifacts(tmp_path):
    from fedotllm.agents.evolve.storage.procedures import _controller_validation_receipt

    Library, _ = api()
    library = Library(tmp_path / "library")
    procedure_id = library.put_proposal(proposal())
    with pytest.raises(ValueError):
        _controller_validation_receipt(
            procedure_id,
            proposal(),
            report(procedure_id)["cases"],
            workspace=tmp_path / "missing",
        )
