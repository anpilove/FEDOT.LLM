import json
from dataclasses import replace
from pathlib import Path

from fedotllm.agents.evolve.evaluation.fedot_quality import create_worker_artifact_plan
from fedotllm.agents.evolve.evaluation.quality_registry import job_spec
from fedotllm.agents.evolve.research import evidence, runner
from fedotllm.agents.evolve.research.budget import BudgetLedger
from fedotllm.agents.evolve.research.data import (
    prepare_data_contract,
    load_research_fold,
    train_profile,
)
from fedotllm.agents.evolve.research.protocol import BudgetAmount
from tests.unit.agents.research.data_utils import bind_protocol, prepared_fold
from tests.unit.agents.research.test_runner import runner_case

import pytest

from fedotllm.agents.evolve.research.protocol import Receipt


def test_receipt_requires_explicit_metric_valid(identity_factory, tmp_path):
    fields = dict(
        identity=identity_factory(),
        result_path=tmp_path / "result.json",
        result_sha256="a" * 64,
        worker_log_path=tmp_path / "worker.log",
        worker_log_sha256="b" * 64,
        metric=0.7,
        problem="classification",
        metric_name="roc_auc",
        search_ran=True,
        was_tuned=True,
        worker_seconds=5,
        queue_seconds=0,
    )
    with pytest.raises(TypeError):
        Receipt(**fields)


@pytest.mark.parametrize("value", [None, 0, 1, "true"])
def test_receipt_rejects_non_boolean_metric_valid(identity_factory, tmp_path, value):
    with pytest.raises(ValueError, match="metric_valid"):
        Receipt(
            identity=identity_factory(),
            result_path=tmp_path / "result.json",
            result_sha256="a" * 64,
            worker_log_path=tmp_path / "worker.log",
            worker_log_sha256="b" * 64,
            metric=0.7,
            metric_valid=value,
            problem="classification",
            metric_name="roc_auc",
            search_ran=True,
            was_tuned=True,
            worker_seconds=5,
            queue_seconds=0,
        )


def test_receipt_requires_metric_units(identity_factory, tmp_path):
    with pytest.raises(TypeError):
        Receipt(
            identity=identity_factory(),
            result_path=tmp_path / "result",
            result_sha256="a" * 64,
            worker_log_path=tmp_path / "log",
            worker_log_sha256="b" * 64,
            metric=0.7,
            metric_valid=True,
            search_ran=True,
            was_tuned=True,
            worker_seconds=1,
            queue_seconds=0,
        )


def test_model_projection_excludes_artifact_paths_and_includes_metric_units(
    identity_factory, tmp_path
):
    from fedotllm.agents.evolve.research.evidence import project_dev_evidence
    from fedotllm.agents.evolve.research.protocol import DevEvidence, PairedObservation

    def receipt(side, metric):
        return Receipt(
            identity=identity_factory(side=side),
            result_path=tmp_path / "secret-result",
            result_sha256="a" * 64,
            worker_log_path=tmp_path / "secret-log",
            worker_log_sha256="b" * 64,
            metric=metric,
            metric_valid=True,
            problem="classification",
            metric_name="roc_auc",
            search_ran=True,
            was_tuned=True,
            worker_seconds=10,
            queue_seconds=2,
        )

    stock, patch = receipt("stock", 0.7), receipt("patch", 0.8)
    evidence = DevEvidence(
        study_id=stock.identity.study_id,
        proposal_id="p1",
        protocol_hash=stock.identity.protocol_hash,
        train_profile=(),
        baseline_results=(),
        active_revision_id="r1",
        observations=(PairedObservation(stock, patch),),
        memory_digest="c" * 64,
    )
    result = project_dev_evidence(evidence)
    assert str(tmp_path) not in str(result)
    assert result["observations"][0]["metric_name"] == "roc_auc"
    assert result["observations"][0]["stock"]["metric"] == 0.7
    assert result["observations"][0]["patch"]["metric"] == 0.8


def test_pair_rejects_different_metric_units(identity_factory, tmp_path):
    from dataclasses import replace
    from fedotllm.agents.evolve.research.protocol import PairedObservation

    stock = Receipt(
        identity=identity_factory(),
        result_path=tmp_path / "result",
        result_sha256="a" * 64,
        worker_log_path=tmp_path / "log",
        worker_log_sha256="b" * 64,
        metric=0.7,
        metric_valid=True,
        problem="classification",
        metric_name="roc_auc",
        search_ran=True,
        was_tuned=True,
        worker_seconds=1,
        queue_seconds=0,
    )
    patch = replace(stock, identity=identity_factory(side="patch"), metric_name="rmse")
    with pytest.raises(ValueError, match="metric"):
        PairedObservation(stock, patch)


@pytest.fixture
def laboratory(tmp_path, protocol_payload, monkeypatch):
    # Keep a single official-fold fixture per role for fast provenance checks.
    protocol_payload["datasets"] = [
        r for r in protocol_payload["datasets"] if r["dataset_id"].endswith("-0")
    ]
    protocol, source = runner_case(
        bind_protocol(protocol_payload, tmp_path, monkeypatch, prepared_fold()),
        tmp_path,
    )
    return protocol, source


def open_store(tmp_path, protocol, name="workspace"):
    assert hasattr(evidence, "EvidenceStore"), "missing authenticated worker store"
    return evidence.EvidenceStore(
        tmp_path / name, protocol, control_root=tmp_path / "control"
    )


def write_worker_result(
    store, revision, binding, seed, side, *, attempt=1, score=0.7, stage=None
):
    p = store.protocol
    identity = replace(
        runner._identity(p, revision, binding, seed, side, stage or binding.role),
        attempt=attempt,
    )
    paths = create_worker_artifact_plan(
        binding.descriptor.task_id,
        side,
        revision.proposal_id,
        attempt,
        artifact_root=store.workspace / "attempts",
    )
    ledger = BudgetLedger(store.workspace / "test-ledger", p)
    ticket = ledger.reserve(
        identity, BudgetAmount(sides=1, worker_seconds=p.profile.watchdog_seconds)
    )
    store.plan_side(identity, worker_paths=paths, ticket=ticket, queue_seconds=4.5)
    ledger.start(ticket)
    registry = runner.registry_for_case(p, binding, seed)
    common = dict(
        proposal_id=revision.proposal_id,
        attempt=attempt,
        side=side,
        source_dataset=binding.descriptor.task_id,
        attempt_id=paths["attempt_id"],
        registry_identity=registry.identity,
        evaluation_identity=identity.to_dict(),
        worker_invocation_id=paths["worker_invocation_id"],
    )
    spec = (
        job_spec(binding.descriptor, registry=registry)
        | common
        | dict(
            research_data_contract=prepare_data_contract(
                p, binding, validate_fold=False
            ).to_dict(),
            worker_log_path=paths["worker_log_path"],
            stack_trace_path=paths["stack_trace_path"],
        )
    )
    result = common | dict(
        task_id=binding.descriptor.task_id,
        seed=seed,
        duration_s=2.3,
        status="ok",
        score=score,
        metric_observations=dict(metric_valid=True, search_ran=True, was_tuned=True),
    )
    Path(paths["worker_spec_path"]).parent.mkdir(parents=True)
    Path(paths["worker_spec_path"]).write_text(json.dumps(spec))
    Path(paths["worker_result_path"]).write_text(json.dumps(result))
    Path(paths["worker_log_path"]).write_text("private log\n")
    return identity, paths


def profile_attempt(tmp_path, laboratory, **kwargs):
    p, source = laboratory
    store = open_store(tmp_path, p)
    binding = next(b for b in p.datasets if b.role == "dev")
    return store, *write_worker_result(
        store,
        runner.stock_control_revision(p, source),
        binding,
        p.seeds[0],
        "stock",
        stage="profile_development",
        **kwargs,
    )


def test_profile_record_and_checked_export(tmp_path, laboratory):
    store, identity, paths = profile_attempt(tmp_path, laboratory)
    p = store.protocol
    b = next(b for b in p.datasets if b.role == "dev")
    profile = train_profile(b, load_research_fold(prepare_data_contract(p, b))[1])
    store.record_train_profile(profile)
    receipt = store.record_side(identity, paths["worker_result_path"])
    assert (
        receipt.worker_seconds,
        receipt.queue_seconds,
        receipt.metric,
        receipt.metric_valid,
    ) == (3, 4.5, 0.7, True)
    export = evidence.export_dev_evidence(store, p)
    assert (export.baseline_results, export.train_profile, export.observations) == (
        (receipt,),
        (profile,),
        (),
    )
    assert store.record_side(identity, paths["worker_result_path"]) == receipt
    with pytest.raises(ValueError):
        store.record_train_profile(
            replace(profile, dataset_id=p.datasets[0].dataset_id)
        )


@pytest.mark.parametrize(
    "component,mutate",
    [
        ("worker_result_path", lambda d: d.update(worker_invocation_id="0" * 32)),
        ("worker_result_path", lambda d: d["evaluation_identity"].update(role="final")),
        ("worker_result_path", lambda d: d.update(seed=42)),
        (
            "worker_result_path",
            lambda d: d["evaluation_identity"].update(source_hash="0" * 64),
        ),
        ("worker_result_path", lambda d: d["metric_observations"].pop("metric_valid")),
        ("worker_spec_path", lambda d: d.pop("seed")),
        ("worker_spec_path", lambda d: d.update(n_jobs=1)),
        ("worker_spec_path", lambda d: d.update(worker_log_path="/tmp/foreign.log")),
    ],
)
def test_rejects_wrong_artifact_origin(tmp_path, laboratory, component, mutate):
    store, identity, paths = profile_attempt(tmp_path, laboratory)
    path = Path(paths[component])
    payload = json.loads(path.read_text())
    mutate(payload)
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError):
        store.record_side(identity, paths["worker_result_path"])
    assert evidence.export_dev_evidence(store, store.protocol).baseline_results == ()


@pytest.mark.parametrize(
    "component", ["worker_result_path", "worker_spec_path", "worker_log_path"]
)
def test_export_rechecks_physical_bytes(tmp_path, laboratory, component):
    store, identity, paths = profile_attempt(tmp_path, laboratory)
    store.record_side(identity, paths["worker_result_path"])
    with Path(paths[component]).open("a") as f:
        f.write(" ")
    with pytest.raises(ValueError):
        evidence.export_dev_evidence(store, store.protocol)


def test_late_attempt_cannot_replace_active_attempt(tmp_path, laboratory):
    store, old, paths = profile_attempt(tmp_path, laboratory)
    _, active, new_paths = profile_attempt(tmp_path, laboratory, attempt=2)
    with pytest.raises(ValueError, match="attempt"):
        store.record_side(old, paths["worker_result_path"])
    store.record_side(active, new_paths["worker_result_path"])
    assert [
        r.identity.attempt
        for r in evidence.export_dev_evidence(store, store.protocol).baseline_results
    ] == [2]


def test_native_failed_measurement_is_preserved(tmp_path, laboratory):
    store, identity, paths = profile_attempt(tmp_path, laboratory)
    path = Path(paths["worker_result_path"])
    raw = json.loads(path.read_text())
    raw.update(
        status="timeout",
        score=None,
        metric_observations={"metric_valid": False, "search_ran": False},
    )
    path.write_text(json.dumps(raw))
    receipt = store.record_side(identity, path)
    assert (
        receipt.status,
        receipt.metric_valid,
        receipt.search_ran,
        receipt.was_tuned,
        receipt.metric,
    ) == ("timeout", False, False, None, None)


def register_patch(store, source, revision_id="r1"):
    import shutil
    from fedotllm.agents.evolve.types import PatchEdit
    from fedotllm.agents.evolve.execution.checkout import source_fingerprint
    from fedotllm.agents.evolve.storage.hypothesis import normalized_patch_hash
    from fedotllm.agents.evolve.research.protocol import (
        FrozenCandidate,
        Revision,
        ResearchProposal,
    )

    p = store.protocol
    store.record_proposal(
        ResearchProposal(
            p.study_id,
            "p1",
            p.hash,
            p.source_hash,
            "h",
            "m",
            "i",
            "e",
            ("classification",),
            "f",
        )
    )
    checkout = store.workspace / revision_id
    shutil.copytree(source, checkout)
    new = f"value = {int(revision_id[1:])}"
    (checkout / "fedot/module.py").write_text(new + "\n")
    candidate = FrozenCandidate(
        revision_id, edits=(PatchEdit("fedot/module.py", "value = 0", new),)
    )
    revision = Revision(
        p.study_id,
        "p1",
        revision_id,
        p.hash,
        p.source_hash,
        normalized_patch_hash(candidate, p.source_hash, checkout=checkout),
        source_fingerprint(checkout),
        checkout,
        source,
        "patch",
        candidate,
    )
    store.record_revision(revision)
    return revision


def test_journal_admits_partial_dev_outcome_including_unpaired_side(
    tmp_path, laboratory
):
    p, source = laboratory
    store = open_store(tmp_path, p)
    rev = register_patch(store, source)
    b = next(b for b in p.datasets if b.role == "dev")
    identity, paths = write_worker_result(store, rev, b, 11, "patch")
    store.record_side(identity, paths["worker_result_path"])
    assert evidence.export_dev_evidence(store, p, revision_id="r1").observations == ()
    row = store.record_dev_outcome("r1")
    assert row["coverage"] == "incomplete" and len(row["sides"]) == 1
    assert row["sides"][0]["side"] == "patch" and row["sides"][0]["metric"] == 0.7
    assert store.dev_journal() == (row,)
    assert "private log" not in str(row) and str(tmp_path) not in str(row)
    with pytest.raises(ValueError):
        write_worker_result(store, rev, b, 11, "stock")


@pytest.mark.parametrize("field", ["metric_valid", "search_ran", "was_tuned"])
def test_success_requires_each_observed_flag(tmp_path, laboratory, field):
    store, identity, paths = profile_attempt(tmp_path, laboratory)
    path = Path(paths["worker_result_path"])
    raw = json.loads(path.read_text())
    raw["metric_observations"].pop(field)
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError):
        store.record_side(identity, path)


def selected_study(tmp_path, laboratory, name="workspace", selected="r1"):
    p, source = laboratory
    store = open_store(tmp_path, p, name)
    rev = register_patch(store, source, selected)
    dev = next(b for b in p.datasets if b.role == "dev")
    for seed in p.seeds:
        for side in ("stock", "patch"):
            i, paths = write_worker_result(store, rev, dev, seed, side)
            store.record_side(i, paths["worker_result_path"])
    row = store.record_dev_outcome(selected)
    assert row["coverage"] == "complete"
    assert hasattr(store, "seal_dev_memory"), "missing DEV seal"
    store.seal_dev_memory()
    sel = next(b for b in p.datasets if b.role == "selection")
    for seed in p.seeds:
        for side in ("stock", "patch"):
            i, paths = write_worker_result(store, rev, sel, seed, side)
            store.record_side(i, paths["worker_result_path"])
    frozen = store.freeze(rev.revision_id, selection_digest=store.selection_digest())
    return store, rev, frozen


def test_seal_requires_all_registered_outcomes(tmp_path, laboratory):
    p, source = laboratory
    store = open_store(tmp_path, p)
    register_patch(store, source)
    assert hasattr(store, "seal_dev_memory"), "missing DEV seal"
    with pytest.raises(ValueError):
        store.seal_dev_memory()
    store.record_dev_outcome("r1")
    seal = store.seal_dev_memory()
    assert store.seal_dev_memory() == seal
    with pytest.raises(ValueError):
        register_patch(store, source, "r2")


def test_final_requires_paid_exposure_and_real_selection(tmp_path, laboratory):
    store, rev, frozen = selected_study(tmp_path, laboratory)
    final = next(b for b in store.protocol.datasets if b.role == "final")
    with pytest.raises(ValueError, match="expos"):
        write_worker_result(store, rev, final, 11, "stock")
    with pytest.raises(ValueError):
        store.freeze(rev.revision_id, selection_digest="0" * 64)
    assert store.load_frozen() == frozen and store.load_exposed() is None
    assert store.reserve_final(frozen) == frozen
    assert store.load_exposed() == frozen
    assert store.reserve_final(frozen) == frozen
    with pytest.raises(ValueError):
        store.reserve_final(replace(frozen, exposure_token="foreign"))


def test_opposite_closed_results_leave_checked_dev_export_and_memory_identical(
    tmp_path, laboratory
):
    store, rev, frozen = selected_study(tmp_path, laboratory)
    before = evidence.export_dev_evidence(store, store.protocol, revision_id="r1")
    journal = store.dev_journal()
    assert (
        before.memory_digest == frozen.dev_journal_digest
        and len(before.observations) == 3
    )
    store.reserve_final(frozen)
    final = next(b for b in store.protocol.datasets if b.role == "final")
    for score, seed in [(0.01, 11), (0.99, 23)]:
        i, paths = write_worker_result(store, rev, final, seed, "stock", score=score)
        store.record_side(i, paths["worker_result_path"])
        dev_identity = before.observations[0].stock.identity
        with pytest.raises(ValueError, match="origin"):
            store.record_side(dev_identity, paths["worker_result_path"])
        assert (
            evidence.export_dev_evidence(store, store.protocol, revision_id="r1")
            == before
        )
        assert store.dev_journal() == journal


def test_shared_exposure_race_allows_only_one_workspace_even_under_controller_lock(
    tmp_path, laboratory
):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    from fedotllm.agents.evolve.research.budget import controller_lock

    a, _, f1 = selected_study(tmp_path, laboratory, "a")
    b, _, f2 = selected_study(tmp_path, laboratory, "b", "r2")
    barrier = Barrier(2)

    def reserve(store, frozen):
        barrier.wait(timeout=5)
        try:
            store.reserve_final(frozen)
            return True
        except ValueError as exc:
            assert "expos" in str(exc)
            return False

    with controller_lock(a.control_root), ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(reserve, *item) for item in [(a, f1), (b, f2)]]
        assert sorted(f.result(timeout=10) for f in futures) == [False, True]
    winners = [(s, f) for s, f in [(a, f1), (b, f2)] if s.load_exposed()]
    assert len(winners) == 1
    s, f = winners[0]
    reopened = evidence.EvidenceStore.open_readonly(
        s.workspace, s.protocol, control_root=s.control_root
    )
    assert reopened.load_exposed() == f


def test_mutated_patch_cannot_reserve_or_resume_frozen(tmp_path, laboratory):
    store, rev, frozen = selected_study(tmp_path, laboratory)
    (rev.checkout / "fedot/module.py").write_text("other bytes\n")
    with pytest.raises(ValueError, match="checkout"):
        store.reserve_final(frozen)
    with pytest.raises(ValueError, match="checkout"):
        store.load_frozen()


def test_readonly_open_absent_or_existing_creates_no_files(tmp_path, laboratory):
    p, _ = laboratory
    ws, control = tmp_path / "missing", tmp_path / "control"
    assert hasattr(evidence.EvidenceStore, "open_readonly"), "missing read-only opening"
    with pytest.raises(FileNotFoundError):
        evidence.EvidenceStore.open_readonly(ws, p, control_root=control)
    assert not ws.exists() and not control.exists()
    store = open_store(tmp_path, p)
    paths = set(tmp_path.rglob("*"))
    view = evidence.EvidenceStore.open_readonly(
        store.workspace, p, control_root=control
    )
    assert view.load_frozen() is None and view.load_exposed() is None
    assert evidence.export_dev_evidence(view, p).baseline_results == ()
    with pytest.raises(ValueError, match="read-only"):
        view.seal_dev_memory()
    assert set(tmp_path.rglob("*")) == paths


def test_documented_checked_readers_share_dev_export(tmp_path, laboratory):
    store, identity, paths = profile_attempt(tmp_path, laboratory)
    receipt = store.record_side(identity, paths["worker_result_path"])
    assert hasattr(store, "checked_receipts"), "missing checked receipt reader"
    assert store.checked_receipts("dev", store.protocol.hash, revision_id="r0") == (
        receipt,
    )
    assert store.checked_dev_baseline_results() == (receipt,)
    assert store.checked_proposal_id() is None and store.checked_train_profile() == ()
    assert (
        store.dev_memory_digest()
        == evidence.export_dev_evidence(store, store.protocol).memory_digest
    )
    with pytest.raises(ValueError):
        store.checked_receipts("dev", "0" * 64)


def test_previous_admitted_bytes_are_revalidated_by_journal_and_initial_export(
    tmp_path, laboratory
):
    store, _, _ = selected_study(tmp_path, laboratory)
    receipt = store.load_pairs("dev", "r1")[0].stock
    with receipt.worker_log_path.open("a") as f:
        f.write("changed")
    for read in [
        store.dev_memory_digest,
        store.dev_journal,
        lambda: evidence.export_dev_evidence(store, store.protocol),
    ]:
        with pytest.raises(ValueError):
            read()


def test_diagnosis_resumes_exact_pre_admission_checked_evidence(tmp_path, laboratory):
    from fedotllm.agents.evolve.research.protocol import DevDiagnosis

    p, source = laboratory
    store = open_store(tmp_path, p)
    rev = register_patch(store, source)
    before = evidence.export_dev_evidence(store, p, revision_id=rev.revision_id)
    diagnosis = DevDiagnosis(
        p.study_id,
        rev.proposal_id,
        p.hash,
        rev.revision_id,
        before.hash,
        "uncertain",
        ("too few pairs",),
        (),
        "measure",
    )
    with pytest.raises(ValueError):
        store.record_dev_outcome(
            "r1", diagnosis=replace(diagnosis, evidence_digest="0" * 64)
        )
    store.record_dev_outcome("r1", diagnosis=diagnosis)
    register_patch(store, source, "r2")
    store.record_dev_outcome("r2")
    assert hasattr(store, "load_diagnosed_evidence"), (
        "missing immutable diagnosis input"
    )
    assert store.load_diagnosed_evidence("r1") == before
    assert store.load_diagnosis("r1") == diagnosis
    assert (
        store.record_dev_outcome("r1", diagnosis=diagnosis)["diagnosis"]["outcome"]
        == "uncertain"
    )


def test_lost_exposure_registry_blocks_checked_final_reads_and_resume(
    tmp_path, laboratory
):
    store, rev, frozen = selected_study(tmp_path, laboratory)
    store.reserve_final(frozen)
    final = next(b for b in store.protocol.datasets if b.role == "final")
    i, paths = write_worker_result(store, rev, final, 11, "stock")
    store.record_side(i, paths["worker_result_path"])
    (store.control_root / "research-final-exposure.json").unlink()
    for read in [
        lambda: store.checked_receipts("final", store.protocol.hash, "r1"),
        store.load_exposed,
        lambda: store.reserve_final(frozen),
    ]:
        with pytest.raises((ValueError, FileNotFoundError)):
            read()


def test_linked_worker_log_rejected(tmp_path, laboratory):
    import os

    store, identity, paths = profile_attempt(tmp_path, laboratory)
    log = Path(paths["worker_log_path"])
    os.link(log, tmp_path / "aliased")
    with pytest.raises(ValueError):
        store.record_side(identity, paths["worker_result_path"])


def test_incomplete_selection_cannot_be_frozen(tmp_path, laboratory):
    p, source = laboratory
    store = open_store(tmp_path, p)
    register_patch(store, source)
    store.record_dev_outcome("r1")
    store.seal_dev_memory()
    with pytest.raises(ValueError, match="selection"):
        store.freeze("r1", store.selection_digest())


def test_checked_train_profile_rejects_changed_manifest_without_any_worker(
    tmp_path, laboratory
):
    p, _ = laboratory
    store = open_store(tmp_path, p)
    b = next(b for b in p.datasets if b.role == "dev")
    profile = train_profile(b, load_research_fold(prepare_data_contract(p, b))[1])
    store.record_train_profile(profile)
    with b.manifest_path.open("a") as f:
        f.write(" ")
    with pytest.raises(ValueError):
        store.checked_train_profile()
    with pytest.raises(ValueError):
        evidence.export_dev_evidence(store, p)


def test_preproposal_profile_cannot_be_added_after_proposal(tmp_path, laboratory):
    p, source = laboratory
    store = open_store(tmp_path, p)
    register_patch(store, source)
    b = next(b for b in p.datasets if b.role == "dev")
    profile = train_profile(b, load_research_fold(prepare_data_contract(p, b))[1])
    with pytest.raises(ValueError):
        store.record_train_profile(profile)
    with pytest.raises(ValueError):
        write_worker_result(
            store,
            runner.stock_control_revision(p, source),
            b,
            11,
            "stock",
            stage="profile_development",
        )


def test_exposed_group_cannot_be_renamed_as_dev_in_new_protocol(tmp_path, laboratory):
    import hashlib
    from fedotllm.agents.evolve.research.protocol import load_protocol
    from tests.unit.agents.research.data_utils import make_manifest
    from fedotllm.agents.evolve.evaluation.quality_registry import QualityDataset

    store, _, frozen = selected_study(tmp_path, laboratory)
    store.reserve_final(frozen)
    raw = store.protocol.to_dict()
    for b in raw["datasets"]:
        if b["role"] not in {"dev", "final"}:
            continue
        b["role"] = {"dev": "final", "final": "dev"}[b["role"]]
        # Rename all controller IDs, preserving only the underlying OpenML lineage.
        b.update(
            dataset_id=b["dataset_id"] + "-new",
            group_id=b["group_id"] + "-new",
            source_id=b["source_id"] + "-new",
        )
        path = tmp_path / (b["dataset_id"] + ".json")
        b["manifest_path"] = str(path)
        b["split_digest"] = make_manifest(
            path, QualityDataset(**b["descriptor"]), prepared_fold(), b["role"]
        )
        b["manifest_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    protocol_path = tmp_path / "relabelled-study.json"
    protocol_path.write_text(json.dumps(raw))
    p = load_protocol(protocol_path)
    second = open_store(tmp_path, p, "renamed")
    b = next(b for b in p.datasets if b.role == "dev")
    with pytest.raises(ValueError, match="expos"):
        write_worker_result(
            second,
            runner.stock_control_revision(p, laboratory[1]),
            b,
            11,
            "stock",
            stage="profile_development",
        )


def test_native_profile_reserves_starts_records_and_reconciles(
    tmp_path, laboratory, monkeypatch
):
    import sys
    from fedotllm.agents.evolve.evaluation import fedot_quality
    from fedotllm.agents.evolve.evaluation.pair_scheduler import SharedPairScheduler
    from fedotllm.agents.evolve.execution.process import WorkerOutcome

    p, source = laboratory
    store = open_store(tmp_path, p)
    ledger = BudgetLedger(store.control_root / "ledger", p)

    def external_worker(cmd, *, log_path, **kwargs):
        spec = json.loads(Path(cmd[cmd.index("--spec-json") + 1]).read_bytes())
        keys = (
            "proposal_id",
            "attempt_id",
            "source_dataset",
            "side",
            "attempt",
            "registry_identity",
            "evaluation_identity",
            "worker_invocation_id",
        )
        raw = {k: spec[k] for k in keys}
        raw.update(
            task_id=spec["source_dataset"],
            seed=spec["seed"],
            status="ok",
            score=0.85,
            duration_s=1.1,
            metric_observations={
                "metric_valid": True,
                "search_ran": True,
                "was_tuned": True,
            },
        )
        Path(cmd[cmd.index("--out") + 1]).write_text(json.dumps(raw))
        Path(log_path).write_text("physical integration fixture\n")
        return WorkerOutcome(0, "", "")

    monkeypatch.setattr(fedot_quality, "fedot_python", lambda *a: sys.executable)
    monkeypatch.setattr(
        fedot_quality, "interpreter_identity", lambda *a, **k: "local-scripted-boundary"
    )
    monkeypatch.setattr(fedot_quality, "run_worker", external_worker)
    runner.profile_development(
        protocol=p,
        source=source,
        scheduler=SharedPairScheduler(2),
        ledger=ledger,
        store=store,
    )
    rows = store.checked_dev_baseline_results()
    snapshot = ledger.snapshot()
    assert [r.identity.seed for r in rows] == [11, 23, 42]
    assert snapshot["physical_starts"] == 3 and snapshot["spent"]["worker_seconds"] == 6
    assert {r.hash for r in rows} == {
        t["receipt_hash"] for t in snapshot["tickets"].values()
    }


def test_failed_directory_sync_cannot_authorize_journal_on_retry(
    tmp_path, laboratory, monkeypatch
):
    from fedotllm.agents.evolve.research import budget

    p, _ = laboratory
    workspace = tmp_path / "sync-failure"
    original = budget._sync_directory

    def fail(path):
        if path == workspace:
            raise OSError("directory sync failed")
        return original(path)

    with monkeypatch.context() as m:
        m.setattr(budget, "_sync_directory", fail)
        for _ in range(2):
            with pytest.raises(OSError, match="directory sync failed"):
                evidence.EvidenceStore(workspace, p, control_root=tmp_path / "control")
    store = evidence.EvidenceStore(workspace, p, control_root=tmp_path / "control")
    assert store.dev_journal() == ()


def test_human_proof_links_all_three_physical_artifacts(tmp_path, laboratory):
    import hashlib

    store, identity, paths = profile_attempt(tmp_path, laboratory)
    receipt = store.record_side(identity, paths["worker_result_path"])
    assert hasattr(store, "checked_artifacts"), "missing human proof reader"
    proof = store.checked_artifacts(identity)
    assert proof["spec_path"] == paths["worker_spec_path"]
    assert (
        proof["spec_sha256"]
        == hashlib.sha256(Path(paths["worker_spec_path"]).read_bytes()).hexdigest()
    )
    assert proof["receipt"] == receipt.to_dict()
    assert str(tmp_path) not in str(
        evidence.project_dev_evidence(
            evidence.export_dev_evidence(store, store.protocol)
        )
    )


def test_superseded_ticket_cannot_reauthorize_previous_plan(tmp_path, laboratory):
    store, old, paths = profile_attempt(tmp_path, laboratory)
    profile_attempt(tmp_path, laboratory, attempt=2)
    from fedotllm.agents.evolve.research.protocol import Ticket

    ticket = Ticket(
        old.hash,
        old,
        BudgetAmount(sides=1, worker_seconds=store.protocol.profile.watchdog_seconds),
        1,
    )
    with pytest.raises(ValueError, match="attempt"):
        store.plan_side(old, worker_paths=paths, ticket=ticket, queue_seconds=4.5)


def test_crash_between_shared_exposure_and_workspace_ack_requires_exact_replay(
    tmp_path, laboratory, monkeypatch
):
    store, rev, frozen = selected_study(tmp_path, laboratory)
    original = evidence.write_json_atomic

    def interrupt(path, envelope):
        if path.parent == store.workspace and envelope["records"]["exposure"]:
            raise OSError("interrupted before local acknowledgment")
        return original(path, envelope)

    with monkeypatch.context() as m:
        m.setattr(evidence, "write_json_atomic", interrupt)
        with pytest.raises(OSError, match="interrupted"):
            store.reserve_final(frozen)
    assert store.load_exposed() is None
    final = next(b for b in store.protocol.datasets if b.role == "final")
    with pytest.raises(ValueError, match="expos"):
        write_worker_result(store, rev, final, 11, "stock")
    assert store.reserve_final(frozen) == frozen
    assert store.load_exposed() == frozen


def test_dangling_exposure_registry_fails_closed_on_readonly_preflight(
    tmp_path, laboratory
):
    store = open_store(tmp_path, laboratory[0])
    store.control_root.mkdir()
    (store.control_root / "research-final-exposure.json").symlink_to(
        tmp_path / "missing"
    )
    with pytest.raises(ValueError):
        store.check_lineage()
