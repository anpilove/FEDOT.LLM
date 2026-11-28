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


def parent_outcome(identity, paths, *, score=0.7, status="ok", return_code=0):
    from fedotllm.agents.evolve.types import ScoreResult

    raw = json.loads(Path(paths["worker_result_path"]).read_bytes())
    return ScoreResult(
        raw["task_id"],
        status,
        score,
        seed=identity.seed,
        metric_observations={
            "worker_return_code": return_code,
            "worker_elapsed_seconds": 2.3,
            "metric_valid": status == "ok",
            "search_ran": status == "ok",
            "was_tuned": True if status == "ok" else None,
            "worker_paths": paths,
            **{
                k: paths[k]
                for k in (
                    "worker_invocation_id",
                    "worker_log_path",
                    "worker_result_path",
                )
            },
        },
    )


def write_worker_result(
    store,
    revision,
    binding,
    seed,
    side,
    *,
    attempt=1,
    score=0.7,
    stage=None,
    acknowledge=True,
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
    if p.schema_version >= 2:
        spec["observation_policy"] = "artifact-only-v1"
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
    if acknowledge:
        store.acknowledge_side(identity, parent_outcome(identity, paths, score=score))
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
    assert store.checked_train_profile() == {b.dataset_id: profile.to_dict()}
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
    store, identity, paths = profile_attempt(tmp_path, laboratory, acknowledge=False)
    path = Path(paths[component])
    payload = json.loads(path.read_text())
    mutate(payload)
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError):
        store.acknowledge_side(identity, parent_outcome(identity, paths))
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
    store, old, paths = profile_attempt(tmp_path, laboratory, acknowledge=False)
    _, active, new_paths = profile_attempt(tmp_path, laboratory, attempt=2)
    with pytest.raises(ValueError, match="attempt"):
        store.record_side(old, paths["worker_result_path"])
    store.record_side(active, new_paths["worker_result_path"])
    assert [
        r.identity.attempt
        for r in evidence.export_dev_evidence(store, store.protocol).baseline_results
    ] == [2]


def test_native_failed_measurement_is_preserved(tmp_path, laboratory):
    store, identity, paths = profile_attempt(tmp_path, laboratory, acknowledge=False)
    path = Path(paths["worker_result_path"])
    raw = json.loads(path.read_text())
    raw.update(
        status="timeout",
        score=None,
        metric_observations={"metric_valid": False, "search_ran": False},
    )
    path.write_text(json.dumps(raw))
    parent = parent_outcome(identity, paths, status="timeout", score=float("nan"))
    parent.metric_observations.pop("was_tuned")
    store.acknowledge_side(identity, parent)
    receipt = store.record_side(identity, path)
    assert store.checked_artifacts(identity)["completion"]["worker_attestations"] == {
        "metric_valid": False,
        "search_ran": False,
        "was_tuned": None,
    }
    assert (
        receipt.status,
        receipt.metric_valid,
        receipt.search_ran,
        receipt.was_tuned,
        receipt.metric,
    ) == ("timeout", False, False, None, None)


def register_patch(store, source, revision_id="r1", *, claim_scope=None):
    import shutil
    from fedotllm.agents.evolve.types import PatchEdit
    from fedotllm.agents.evolve.execution.checkout import source_fingerprint
    from fedotllm.agents.evolve.storage.hypothesis import normalized_patch_hash
    from fedotllm.agents.evolve.research.protocol import (
        FrozenCandidate,
        FrozenSourceSite,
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
            "obs",
            ("condition",),
            "noise",
            ("one", "two"),
            FrozenSourceSite(
                "fedot/module.py",
                1,
                (source / "fedot/module.py").read_text(),
                p.source_hash,
            ),
            **({"claim_scope": claim_scope} if claim_scope else {}),
        )
    )
    checkout = store.workspace / revision_id
    shutil.copytree(source, checkout)
    new = f"value = {int(revision_id[1:])}"
    target = checkout / "fedot/module.py"
    target.write_text(target.read_text().replace("value = 0", new, 1))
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
    store, identity, paths = profile_attempt(tmp_path, laboratory, acknowledge=False)
    path = Path(paths["worker_result_path"])
    raw = json.loads(path.read_text())
    raw["metric_observations"].pop(field)
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError):
        store.acknowledge_side(identity, parent_outcome(identity, paths))
        store.record_side(identity, path)


def selected_study(
    tmp_path, laboratory, name="workspace", selected="r1", *, with_diagnosis=False
):
    p, source = laboratory
    store = open_store(tmp_path, p, name)
    if with_diagnosis:
        b = next(b for b in p.datasets if b.role == "dev")
        profile = train_profile(b, load_research_fold(prepare_data_contract(p, b))[1])
        store.record_train_profile(profile)
        if with_diagnosis == "baseline":
            i, paths = write_worker_result(
                store,
                runner.stock_control_revision(p, source),
                b,
                p.seeds[0],
                "stock",
                stage="profile_development",
            )
            store.record_side(i, paths["worker_result_path"])
    rev = register_patch(store, source, selected)
    for role in ("dev", "selection"):
        for binding in (b for b in p.datasets if b.role == role):
            if role == "dev" and with_diagnosis:
                continue
            for seed in p.seeds:
                for side in ("stock", "patch"):
                    i, paths = write_worker_result(store, rev, binding, seed, side)
                    store.record_side(i, paths["worker_result_path"])
        if role == "dev":
            diagnosis = None
            if with_diagnosis:
                from fedotllm.agents.evolve.research.protocol import DevDiagnosis

                snapshot = evidence.export_dev_evidence(store, p, revision_id=selected)
                diagnosis = DevDiagnosis(
                    p.study_id,
                    rev.proposal_id,
                    p.hash,
                    selected,
                    snapshot.hash,
                    "uncertain",
                    (),
                    (),
                    "repeat",
                )
            row = store.record_dev_outcome(selected, diagnosis=diagnosis)
            assert row["coverage"] == ("incomplete" if with_diagnosis else "complete")
            store.seal_dev_memory()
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
    assert store.reserve_final(frozen) == frozen.exposure_token
    assert store.load_exposed() == frozen
    assert store.reserve_final(frozen) == frozen.exposure_token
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
    assert store.checked_proposal_id() is None and store.checked_train_profile() == {}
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


@pytest.mark.parametrize(
    "second", ["complete", "tie", "missing", "partial", "unpaired"]
)
def test_freeze_enforces_selection_over_all_registered_revisions(
    tmp_path, laboratory, second
):
    protocol, source = laboratory
    store = open_store(tmp_path, protocol)
    revisions = [register_patch(store, source, key) for key in ("r1", "r2")]
    for revision in revisions:
        store.record_dev_outcome(revision.revision_id)
    store.seal_dev_memory()
    binding = next(row for row in protocol.datasets if row.role == "selection")
    for revision in revisions:
        for seed in protocol.seeds:
            for side in ("stock", "patch"):
                if revision.revision_id == "r2":
                    if second == "missing" or (
                        second == "partial" and seed != protocol.seeds[0]
                    ):
                        continue
                    if second == "unpaired" and side == "patch":
                        continue
                score = (
                    0.8
                    if (revision.revision_id, side, second)
                    == ("r2", "patch", "complete")
                    else 0.7
                )
                identity, paths = write_worker_result(
                    store, revision, binding, seed, side, score=score
                )
                store.record_side(identity, paths["worker_result_path"])

    digest = store.selection_digest()
    rejected = "r2" if second == "tie" else "r1"
    with pytest.raises(ValueError, match="selection"):
        store.freeze(rejected, digest)
    assert store.load_frozen() is None
    if second in {"complete", "tie"}:
        winner = "r2" if second == "complete" else "r1"
        assert store.freeze(winner, digest).revision.revision_id == winner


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


def install_external_worker(
    monkeypatch, *, exit_code=0, deadline=None, worker_timeout=False
):
    import sys
    from fedotllm.agents.evolve.evaluation import fedot_quality
    from fedotllm.agents.evolve.execution.process import WorkerOutcome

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
        if worker_timeout:
            raw.update(
                status="timeout",
                score=None,
                metric_observations={"metric_valid": False, "search_ran": False},
            )
        Path(cmd[cmd.index("--out") + 1]).write_text(json.dumps(raw))
        Path(log_path).write_text("physical integration fixture\n")
        return WorkerOutcome(
            exit_code, "", "", timed_out=deadline is not None, timeout_kind=deadline
        )

    monkeypatch.setattr(fedot_quality, "fedot_python", lambda *a: sys.executable)
    monkeypatch.setattr(
        fedot_quality, "interpreter_identity", lambda *a, **k: "local-scripted-boundary"
    )
    monkeypatch.setattr(fedot_quality, "run_worker", external_worker)


@pytest.mark.parametrize("exit_code", [0, 1])
def test_native_profile_reserves_starts_records_and_reconciles(
    tmp_path, laboratory, monkeypatch, exit_code
):
    from fedotllm.agents.evolve.evaluation.pair_scheduler import SharedPairScheduler

    p, source = laboratory
    store = open_store(tmp_path, p)
    ledger = BudgetLedger(store.control_root / "ledger", p)

    install_external_worker(monkeypatch, exit_code=exit_code)
    runner.profile_development(
        protocol=p,
        source=source,
        scheduler=SharedPairScheduler(2),
        ledger=ledger,
        store=store,
    )
    rows = store.checked_dev_baseline_results()
    snapshot = ledger.snapshot()
    for row in rows:
        if exit_code:
            assert (row.status, row.metric_valid, row.metric) == (
                "invalid",
                False,
                None,
            )
        else:
            assert (row.status, row.metric_valid, row.metric) == ("ok", True, 0.85)
        assert json.loads(row.result_path.read_text())["score"] == 0.85
    assert [r.identity.seed for r in rows] == [11, 23, 42]
    assert snapshot["physical_starts"] == 3
    assert snapshot["spent"]["worker_seconds"] == sum(r.worker_seconds for r in rows)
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
    store, old, paths = profile_attempt(tmp_path, laboratory, acknowledge=False)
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
    assert store.reserve_final(frozen) == frozen.exposure_token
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


def test_recovery_cannot_admit_worker_bytes_without_parent_completion(
    tmp_path, laboratory
):
    store, identity, paths = profile_attempt(tmp_path, laboratory, acknowledge=False)
    reopened = open_store(tmp_path, store.protocol)
    with pytest.raises(ValueError, match="completion"):
        reopened.record_side(identity, paths["worker_result_path"])
    assert reopened.checked_dev_baseline_results() == ()
    ledger = BudgetLedger(store.workspace / "test-ledger", store.protocol)
    assert ledger.snapshot()["tickets"][identity.hash]["state"] == "started"


@pytest.mark.parametrize("already_reserved", [False, True])
@pytest.mark.parametrize("dependency", ["baseline", "profile"])
def test_exposure_reopens_sealed_diagnosis_dependencies(
    tmp_path, laboratory, dependency, already_reserved
):
    store, _, frozen = selected_study(tmp_path, laboratory, with_diagnosis=dependency)
    if already_reserved:
        store.reserve_final(frozen)
    if dependency == "baseline":
        path = store.checked_dev_baseline_results()[0].worker_log_path
    else:
        manifest = next(
            b.manifest_path for b in store.protocol.datasets if b.role == "dev"
        )
        path = Path(json.loads(manifest.read_text())["assets"][0]["path"])
    with path.open("a") as handle:
        handle.write(" ")
    with pytest.raises(ValueError):
        if already_reserved:
            store.load_exposed()
        else:
            store.reserve_final(frozen)
    if not already_reserved:
        assert not (store.control_root / "research-final-exposure.json").exists()


def with_pinned_series(laboratory, directory, suffix, shared_role):
    import hashlib
    from fedotllm.agents.evolve.evaluation.quality_registry import (
        load_quality_registry,
        QualityDataset,
    )
    from fedotllm.agents.evolve.research.protocol import load_protocol
    from tests.unit.agents.research.data_utils import make_manifest
    from dataclasses import asdict

    p, source = laboratory
    directory.mkdir()
    native = next(
        d for d in load_quality_registry().datasets if d.source == "fedot_local_ts"
    )
    raw = p.to_dict()
    raw["policy"]["guards"] = [
        {"problem": native.problem, "metric": native.metric, "max_loss": 1}
    ]
    bindings = []
    for j, b in enumerate(raw["datasets"]):
        role = b["role"]
        primary = QualityDataset(**b["descriptor"])
        primary = replace(
            primary,
            task_id=f"primary-{suffix}-{role}",
            name=f"primary-{suffix}-{role}",
            openml_task=j + 1000 * (suffix + 1),
            openml_data=j + 1000 * (suffix + 1),
        )
        guard = replace(
            native,
            task_id=f"task-{suffix}-{role}",
            ts_dataset=f"series-{suffix}-{role}",
            name=f"guard-{suffix}-{role}",
            data_sha256=native.data_sha256
            if role == shared_role
            else hashlib.sha256(f"other-{suffix}-{role}".encode()).hexdigest(),
        )
        for purpose, desc in [("primary", primary), ("guard", guard)]:
            new_id = desc.task_id
            path = directory / (new_id + ".json")
            split = make_manifest(path, desc, prepared_fold(), role)
            bindings.append(
                dict(
                    b,
                    dataset_id=new_id,
                    group_id=new_id,
                    source_id=new_id,
                    descriptor=asdict(desc),
                    purpose=purpose,
                    split_digest=split,
                    manifest_path=str(path),
                    manifest_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                )
            )
    raw["datasets"] = bindings
    path = directory / "protocol.json"
    path.write_text(json.dumps(raw))
    return load_protocol(path), source


@pytest.mark.parametrize("second_role", ["dev", "final"])
def test_registry_blocks_renamed_checksum_pinned_time_series(
    tmp_path, laboratory, second_role
):
    a = with_pinned_series(laboratory, tmp_path / "assets-a", 1, "final")
    b = with_pinned_series(laboratory, tmp_path / "assets-b", 2, second_role)
    first, _, frozen = selected_study(tmp_path, a, "a")
    first.reserve_final(frozen)
    if second_role == "dev":
        second = open_store(tmp_path, b[0], "b")
        with pytest.raises(ValueError, match="expos"):
            second.check_lineage()
    else:
        second, _, other = selected_study(tmp_path, b, "b")
        with pytest.raises(ValueError, match="expos"):
            second.reserve_final(other)


def test_protocol_rejects_pinned_checksum_alias_before_any_data_load(
    tmp_path, laboratory
):
    from fedotllm.agents.evolve.research.protocol import load_protocol

    protocol, _ = with_pinned_series(laboratory, tmp_path / "pin", 1, "final")
    data = protocol.to_dict()
    dev = next(
        b for b in data["datasets"] if b["purpose"] == "guard" and b["role"] == "dev"
    )
    final = next(
        b for b in data["datasets"] if b["purpose"] == "guard" and b["role"] == "final"
    )
    dev["descriptor"]["data_sha256"] = final["descriptor"]["data_sha256"]
    path = tmp_path / "duplicate-pin.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="checksum"):
        load_protocol(path)


def test_completed_unrecorded_attempt_cannot_be_replaced(tmp_path, laboratory):
    store, identity, paths = profile_attempt(tmp_path, laboratory)
    with pytest.raises(ValueError, match="attempt"):
        profile_attempt(tmp_path, laboratory, attempt=2)
    assert store.record_side(identity, paths["worker_result_path"]).metric == 0.7


@pytest.mark.parametrize(
    "key",
    [
        "worker_return_code",
        "worker_elapsed_seconds",
        "worker_invocation_id",
        "worker_result_path",
    ],
)
def test_native_acknowledgment_requires_parent_origin_and_measured_duration(
    tmp_path, laboratory, key
):
    store, identity, paths = profile_attempt(tmp_path, laboratory, acknowledge=False)
    parent = parent_outcome(identity, paths)
    parent.metric_observations.pop(key)
    with pytest.raises(ValueError):
        store.acknowledge_side(identity, parent)
    with pytest.raises(ValueError, match="completion"):
        store.record_side(identity, paths["worker_result_path"])


def test_acknowledged_bytes_are_pinned_across_recovery_and_charge_parent_duration(
    tmp_path, laboratory
):
    store, identity, paths = profile_attempt(tmp_path, laboratory, acknowledge=False)
    parent = parent_outcome(identity, paths)
    parent.metric_observations["worker_elapsed_seconds"] = 7.1
    store.acknowledge_side(identity, parent)
    reopened = open_store(tmp_path, store.protocol)
    receipt = reopened.record_side(identity, paths["worker_result_path"])
    assert receipt.worker_seconds == 8 and receipt.queue_seconds == 4.5
    proof = reopened.checked_artifacts(identity)["completion"]
    assert (
        proof["worker_elapsed_seconds"] == 7.1
        and proof["worker_invocation_id"] == paths["worker_invocation_id"]
    )
    changed = parent_outcome(identity, paths)
    with pytest.raises(ValueError, match="immutable"):
        reopened.acknowledge_side(identity, changed)


def test_pinned_candidate_refuses_registry_without_historical_checksum_proof(
    tmp_path, laboratory
):
    from fedotllm.agents.evolve.research.protocol import canonical_digest

    a = with_pinned_series(laboratory, tmp_path / "assets-old", 1, "final")
    b = with_pinned_series(laboratory, tmp_path / "assets-new", 2, "final")
    first, _, frozen = selected_study(tmp_path, a, "a")
    first.reserve_final(frozen)
    path = first.control_root / "research-final-exposure.json"
    old = json.loads(path.read_bytes())
    for row in old["records"][frozen.exposure_token]["datasets"]:
        row.pop("data_sha256", None)
        descriptor = next(
            x.descriptor for x in a[0].datasets if x.dataset_id == row["dataset_id"]
        )
        if descriptor.data_sha256:
            digest = canonical_digest(
                {"kind": "data_sha256", "id": descriptor.data_sha256}
            )
            row["lineage"].remove(digest)
    old["digest"] = canonical_digest({"owner": old["owner"], "records": old["records"]})
    path.write_text(json.dumps(old))
    second = open_store(tmp_path, b[0], "b")
    with pytest.raises(ValueError, match="checksum"):
        second.check_lineage()


def test_runner_refuses_known_exposed_alias_before_opening_any_fold(
    tmp_path, laboratory, monkeypatch
):
    from fedotllm.agents.evolve.evaluation.pair_scheduler import SharedPairScheduler

    a = with_pinned_series(laboratory, tmp_path / "old-data", 1, "final")
    b = with_pinned_series(laboratory, tmp_path / "new-data", 2, "dev")
    first, _, frozen = selected_study(tmp_path, a, "a")
    first.reserve_final(frozen)
    second = open_store(tmp_path, b[0], "b")
    monkeypatch.setattr(
        runner,
        "prepare_data_contract",
        lambda *a, **kw: pytest.fail("opened exposed study data before preflight"),
    )
    scheduler = SharedPairScheduler(1)
    ledger = BudgetLedger(tmp_path / "control" / "new-ledger", b[0])
    with pytest.raises(ValueError, match="expos"):
        runner.profile_development(
            protocol=b[0], source=b[1], scheduler=scheduler, ledger=ledger, store=second
        )
    with pytest.raises(ValueError, match="expos"):
        runner.evaluate_pairs(
            protocol=b[0],
            revision=runner.stock_control_revision(b[0], b[1]),
            role="calibration",
            scheduler=scheduler,
            ledger=ledger,
            store=second,
        )
    assert ledger.snapshot()["physical_starts"] == 0


@pytest.mark.parametrize(
    "case",
    [
        "registered",
        "frozen",
        "missing_local_ack",
        "wrong_revision",
        "other_protocol_origin",
        "exact_resume",
    ],
)
def test_final_runner_requires_exact_exposure_before_opening_holdout(
    tmp_path, laboratory, monkeypatch, case
):
    from fedotllm.agents.evolve.evaluation.pair_scheduler import SharedPairScheduler
    from fedotllm.agents.evolve.research import data
    from fedotllm.agents.evolve.research.protocol import load_protocol

    p, source = laboratory
    if case == "registered":
        store = open_store(tmp_path, p)
        revision = register_patch(store, source)
    else:
        store, revision, frozen = selected_study(tmp_path, laboratory)
        if case == "missing_local_ack":
            write = evidence.write_json_atomic
            with monkeypatch.context() as ctx:

                def stop_before_ack(path, envelope):
                    if (
                        path.parent == store.workspace
                        and envelope["records"]["exposure"]
                    ):
                        raise OSError("interrupted local acknowledgment")
                    return write(path, envelope)

                ctx.setattr(evidence, "write_json_atomic", stop_before_ack)
                with pytest.raises(OSError, match="local acknowledgment"):
                    store.reserve_final(frozen)
        elif case != "frozen":
            store.reserve_final(frozen)
        if case == "wrong_revision":
            revision = replace(
                revision,
                candidate=replace(
                    revision.candidate, rationale="another frozen candidate"
                ),
            )
        if case == "other_protocol_origin":
            copy = tmp_path / "another-origin.json"
            copy.write_bytes(p.origin_path.read_bytes())
            p = load_protocol(copy)
        store = open_store(tmp_path, store.protocol)

    opened = []

    def load_closed(descriptor):
        opened.append(descriptor.task_id)
        if case != "exact_resume":
            pytest.fail("FINAL holdout opened before exact exposure")
        return prepared_fold()

    monkeypatch.setattr(data, "_load_official_fold", load_closed)
    install_external_worker(monkeypatch)
    ledger = BudgetLedger(store.control_root / "final-ledger", p)
    scheduler = SharedPairScheduler(1)
    kwargs = dict(
        protocol=p,
        revision=revision,
        role="final",
        ledger=ledger,
        store=store,
        scheduler=scheduler,
    )
    try:
        if case == "exact_resume":
            pairs = runner.evaluate_pairs(**kwargs)
            assert len(pairs) == len(p.seeds)
            assert {r.stock.metric for r in pairs} == {0.85}
            assert opened == [
                next(b.descriptor.task_id for b in p.datasets if b.role == "final")
            ]
            assert ledger.snapshot()["physical_starts"] == 2 * len(p.seeds)
        else:
            with pytest.raises(ValueError, match="exposure"):
                runner.evaluate_pairs(**kwargs)
            assert not opened and ledger.snapshot()["physical_starts"] == 0
    finally:
        scheduler.shutdown()


@pytest.mark.parametrize("flag", ["search_ran", "was_tuned"])
@pytest.mark.parametrize("original", [False, True])
def test_changed_worker_eligibility_before_parent_ack_rejected(
    tmp_path, laboratory, flag, original
):
    from fedotllm.agents.evolve.evaluation.fedot_quality import _score_from_payload

    store, identity, paths = profile_attempt(tmp_path, laboratory, acknowledge=False)
    path = Path(paths["worker_result_path"])
    raw = json.loads(path.read_bytes())
    raw["metric_observations"][flag] = original
    path.write_text(json.dumps(raw))
    # Use the native parent's copy from its first parse, then change only the
    # on-disk flag while keeping the attempt, nonce, score and return code.
    parent = _score_from_payload(
        raw["task_id"], json.loads(path.read_bytes()), env_hash="test", cmd="test"
    )
    parent.metric_observations.update(
        worker_return_code=0,
        worker_elapsed_seconds=2.3,
        worker_paths=paths,
        **{
            k: paths[k]
            for k in ("worker_invocation_id", "worker_log_path", "worker_result_path")
        },
    )
    raw["metric_observations"][flag] = not original
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="attestation"):
        store.acknowledge_side(identity, parent)
    with pytest.raises(ValueError, match="completion"):
        store.record_side(identity, path)
    assert store.checked_dev_baseline_results() == ()


def test_store_binds_final_receipt_to_shared_token_not_worker_payload(
    tmp_path, laboratory
):
    from fedotllm.agents.evolve.research.protocol import canonical_digest

    store, rev, frozen = selected_study(tmp_path, laboratory)
    token = store.reserve_final(frozen)
    final = next(b for b in store.protocol.datasets if b.role == "final")
    identity, paths = write_worker_result(
        store, rev, final, 11, "stock", acknowledge=False
    )
    path = Path(paths["worker_result_path"])
    worker = json.loads(path.read_bytes())
    worker["exposure_token"] = "untrusted-worker-field"
    path.write_text(json.dumps(worker))
    store.acknowledge_side(identity, parent_outcome(identity, paths))
    receipt = store.record_side(identity, path)
    assert receipt.to_dict().get("exposure_token") == token
    assert replace(receipt, exposure_token=None).exposure_token is None
    with pytest.raises(ValueError, match="exposure"):
        replace(receipt, exposure_token="")
    assert replace(receipt, exposure_token="other-claim").hash != receipt.hash
    reopened = open_store(tmp_path, store.protocol)
    assert reopened.checked_receipts("final", store.protocol.hash, "r1") == (receipt,)
    state_path = store.workspace / "research-evidence.json"
    envelope = json.loads(state_path.read_bytes())
    envelope["records"]["witnesses"][identity.hash]["receipt"]["exposure_token"] = (
        "other-claim"
    )
    envelope["digest"] = canonical_digest(
        {"owner": envelope["owner"], "records": envelope["records"]}
    )
    state_path.write_text(json.dumps(envelope))
    with pytest.raises(ValueError):
        reopened.checked_artifacts(identity)


def test_nonfinal_receipt_forbids_exposure_token(tmp_path, laboratory):
    store, identity, paths = profile_attempt(tmp_path, laboratory)
    receipt = store.record_side(identity, paths["worker_result_path"])
    assert "exposure_token" in receipt.to_dict()
    assert receipt.exposure_token is None
    with pytest.raises(ValueError, match="exposure"):
        replace(receipt, exposure_token="foreign")
    assert "exposure_token" not in str(
        evidence.project_dev_evidence(
            evidence.export_dev_evidence(store, store.protocol)
        )
    )


def test_matching_false_worker_flags_survive_recovery_and_legacy_ack_fails_closed(
    tmp_path, laboratory
):
    from fedotllm.agents.evolve.research.protocol import canonical_digest

    store, identity, paths = profile_attempt(tmp_path, laboratory, acknowledge=False)
    path = Path(paths["worker_result_path"])
    raw = json.loads(path.read_bytes())
    raw["metric_observations"].update(search_ran=False, was_tuned=False)
    path.write_text(json.dumps(raw))
    parent = parent_outcome(identity, paths)
    parent.metric_observations.update(search_ran=False, was_tuned=False)
    store.acknowledge_side(identity, parent)
    reopened = open_store(tmp_path, store.protocol)
    receipt = reopened.record_side(identity, path)
    assert (
        receipt.metric,
        receipt.metric_valid,
        receipt.search_ran,
        receipt.was_tuned,
    ) == (0.7, True, False, False)
    assert (
        reopened.checked_artifacts(identity)["completion"]["worker_attestations"]
        == raw["metric_observations"]
    )
    # Model an earlier immutable workspace whose completion did not pin the
    # parent's scientific flags. Raw bytes cannot backfill that attestation.
    state_path = store.workspace / "research-evidence.json"
    state = json.loads(state_path.read_bytes())
    state["records"]["completions"][identity.hash].pop("worker_attestations")
    state["records"]["witnesses"][identity.hash]["completion"].pop(
        "worker_attestations"
    )
    state["digest"] = canonical_digest(
        {"owner": state["owner"], "records": state["records"]}
    )
    state_path.write_text(json.dumps(state))
    with pytest.raises(ValueError, match="attestation"):
        reopened.checked_dev_baseline_results()


@pytest.mark.parametrize("kind", ["task_timeout", "watchdog_timeout"])
def test_native_terminal_timeout_vetoes_valid_worker_and_reconciles_measured_time(
    tmp_path, laboratory, monkeypatch, kind
):
    import hashlib
    import math
    from fedotllm.agents.evolve.evaluation.pair_scheduler import SharedPairScheduler

    protocol, source = laboratory
    store = open_store(tmp_path, protocol)
    ledger = BudgetLedger(store.control_root / "ledger", protocol)
    install_external_worker(monkeypatch, exit_code=-9, deadline=kind)
    scheduler = SharedPairScheduler(2)
    try:
        runner.profile_development(
            protocol=protocol,
            source=source,
            scheduler=scheduler,
            ledger=ledger,
            store=store,
        )
    finally:
        scheduler.shutdown()
    reopened = open_store(tmp_path, protocol)
    rows = reopened.checked_dev_baseline_results()
    assert [r.identity.seed for r in rows] == [11, 23, 42]
    snapshot = ledger.snapshot()
    for r in rows:
        assert (r.status, r.metric, r.metric_valid, r.search_ran, r.was_tuned) == (
            "timeout",
            None,
            False,
            False,
            None,
        )
        assert json.loads(r.result_path.read_bytes())["score"] == 0.85
        proof = reopened.checked_artifacts(r.identity)["completion"]
        terminal = proof["parent_timeout"]
        manifest_path = r.result_path.with_suffix(".timeout.json")
        manifest = json.loads(manifest_path.read_bytes())
        assert (
            terminal["manifest_sha256"]
            == hashlib.sha256(manifest_path.read_bytes()).hexdigest()
        )
        assert terminal["timeout_kind"] == kind
        assert proof["worker_invocation_id"] == manifest["worker_invocation_id"]
        assert proof["return_code"] == manifest["worker_return_code"] == -9
        assert proof["worker_elapsed_seconds"] == manifest["worker_elapsed_seconds"] > 0
        assert r.worker_seconds == math.ceil(manifest["worker_elapsed_seconds"])
        assert snapshot["tickets"][r.identity.hash]["receipt_hash"] == r.hash
    assert snapshot["spent"]["worker_seconds"] == sum(r.worker_seconds for r in rows)
    with rows[0].result_path.with_suffix(".timeout.json").open("a") as handle:
        handle.write(" ")
    with pytest.raises(ValueError):
        reopened.checked_dev_baseline_results()


@pytest.mark.parametrize(
    "damage",
    [
        "absent",
        "nonce",
        "return_code",
        "elapsed",
        "identity",
        "result_path",
        "metric_valid",
        "kind",
        "wrong_budget",
        "absent_spec",
        "absent_worker_result",
        "absent_log",
    ],
)
def test_native_deadline_needs_its_own_manifest_even_if_worker_flags_already_match(
    tmp_path, laboratory, monkeypatch, damage
):
    from fedotllm.agents.evolve.evaluation import fedot_quality
    from fedotllm.agents.evolve.evaluation.pair_scheduler import SharedPairScheduler

    protocol, source = laboratory
    store = open_store(tmp_path, protocol)
    ledger = BudgetLedger(store.control_root / "ledger", protocol)
    install_external_worker(
        monkeypatch, exit_code=-9, deadline="task_timeout", worker_timeout=True
    )
    write = fedot_quality.write_json_atomic

    def damage_manifest(path, raw):
        assert raw["event"] == "quality_worker_parent_timeout"
        if damage == "absent":
            return
        if damage == "nonce":
            raw["worker_invocation_id"] = "0" * 32
        elif damage == "return_code":
            raw["worker_return_code"] = 0
        elif damage == "elapsed":
            raw["worker_elapsed_seconds"] += 7
        elif damage == "identity":
            raw["evaluation_identity"] = dict(raw["evaluation_identity"], seed=999)
        elif damage == "result_path":
            raw["worker_result_path"] = "/foreign/result.json"
        elif damage == "metric_valid":
            raw["metric_valid"] = True
        elif damage == "kind":
            raw["timeout_kind"] = "watchdog_timeout"
        elif damage == "wrong_budget":
            raw["worker_timeout_budget_seconds"] = 1
        elif damage in {"absent_spec", "absent_worker_result", "absent_log"}:
            key = {
                "absent_spec": "worker_spec_path",
                "absent_worker_result": "worker_result_path",
                "absent_log": "worker_log_path",
            }[damage]
            Path(raw[key]).unlink()
        write(path, raw)

    monkeypatch.setattr(fedot_quality, "write_json_atomic", damage_manifest)
    scheduler = SharedPairScheduler(1)
    try:
        with pytest.raises(ValueError):
            runner.profile_development(
                protocol=protocol,
                source=source,
                scheduler=scheduler,
                ledger=ledger,
                store=store,
            )
    finally:
        scheduler.shutdown()
    assert store.checked_dev_baseline_results() == ()
    assert ledger.snapshot()["physical_starts"] > 0
    assert all(t["state"] == "started" for t in ledger.snapshot()["tickets"].values())


def test_legacy_timeout_without_explicit_parent_or_worker_origin_cannot_recover(
    tmp_path, laboratory
):
    from fedotllm.agents.evolve.research.protocol import canonical_digest

    store, identity, paths = profile_attempt(tmp_path, laboratory, acknowledge=False)
    path = Path(paths["worker_result_path"])
    raw = json.loads(path.read_bytes())
    raw.update(
        status="timeout",
        score=None,
        metric_observations={"metric_valid": False, "search_ran": False},
    )
    path.write_text(json.dumps(raw))
    store.acknowledge_side(
        identity, parent_outcome(identity, paths, status="timeout", score=float("nan"))
    )
    # Previous implementations could accept a parent deadline without checking
    # its manifest if worker flags coincidentally matched the parent's veto.
    state_path = store.workspace / "research-evidence.json"
    envelope = json.loads(state_path.read_bytes())
    envelope["records"]["completions"][identity.hash].pop("parent_timeout", None)
    envelope["digest"] = canonical_digest(
        {"owner": envelope["owner"], "records": envelope["records"]}
    )
    state_path.write_text(json.dumps(envelope))
    reopened = open_store(tmp_path, store.protocol)
    with pytest.raises(ValueError, match="timeout"):
        reopened.record_side(identity, path)


def test_proposal_roundtrip_preserves_opened_site_and_causal_fields(
    tmp_path, laboratory
):
    protocol, source = laboratory
    store = open_store(tmp_path, protocol)
    register_patch(store, source)
    proposal = store.load_proposal()
    assert proposal.observation == "obs"
    assert proposal.conditions == ("condition",)
    assert proposal.alternative == "noise"
    assert proposal.revision_intents == ("one", "two")
    assert proposal.opened_site.file_path == "fedot/module.py"
    assert proposal.opened_site.source_text == (source / "fedot/module.py").read_text()
    assert proposal.opened_site.source_hash == protocol.source_hash


@pytest.mark.parametrize("tamper", ["other_file", "line_endings"])
def test_registration_replays_whole_revision_from_source(tmp_path, laboratory, tamper):
    from fedotllm.agents.evolve.execution.checkout import source_fingerprint
    from fedotllm.agents.evolve.storage.hypothesis import normalized_patch_hash

    protocol, source = laboratory
    fixture_store = open_store(tmp_path, protocol)
    revision = register_patch(fixture_store, source)
    proposal = replace(fixture_store.load_proposal(), related_sites=())
    store = open_store(tmp_path / "fresh", protocol)
    store.record_proposal(proposal)
    if tamper == "other_file":
        (revision.checkout / "fedot/api/main.py").write_text("injected = True\n")
    else:
        (revision.checkout / "fedot/module.py").write_bytes(b"value = 1\r\n")
    forged = replace(
        revision,
        opened_files=("fedot/module.py",),
        checkout_hash=source_fingerprint(revision.checkout),
        patch_hash=normalized_patch_hash(
            revision.candidate, protocol.source_hash, checkout=revision.checkout
        ),
    )
    with pytest.raises(ValueError, match="candidate edit is not applied"):
        store.record_revision(forged)
    with pytest.raises(ValueError, match="unregistered revision"):
        store.load_revision("r1")


@pytest.fixture
def compact_store(tmp_path, laboratory):
    from tests.unit.agents.research.test_protocol import compact_profile
    from fedotllm.agents.evolve.execution.checkout import source_fingerprint
    from fedotllm.agents.evolve.research.protocol import load_protocol

    legacy, source = laboratory
    (source / "fedot/module.py").write_text(
        "def compute():\n    value = 0\n    return value\n"
    )
    raw = compact_profile(legacy.to_dict())
    raw["source_hash"] = source_fingerprint(source)
    raw["mode"] = "engineering"
    legacy.origin_path.write_text(json.dumps(raw))
    protocol = load_protocol(legacy.origin_path)
    return open_store(tmp_path, protocol), source


@pytest.mark.parametrize("forged_line", [False, True])
def test_native_trace_only_accepts_diff_targets_in_bound_receipt(
    compact_store, forged_line
):
    store, source = compact_store
    binding = next(b for b in store.protocol.datasets if b.role == "dev")
    revision = register_patch(store, source)
    identity, paths = write_worker_result(
        store, revision, binding, 42, "patch", acknowledge=False
    )
    spec_path = Path(paths["worker_spec_path"])
    spec = json.loads(spec_path.read_text())
    spec["native_trace_targets"] = {"fedot/module.py": [2]}
    spec_path.write_text(json.dumps(spec))
    path = Path(paths["worker_result_path"])
    raw = json.loads(path.read_text())
    raw["metric_observations"]["native_trace_counts"] = {
        "fedot/module.py": {"1" if forged_line else "2": 3}
    }
    path.write_text(json.dumps(raw))
    store.acknowledge_side(identity, parent_outcome(identity, paths))
    if forged_line:
        with pytest.raises(ValueError, match="native trace"):
            store.record_side(identity, path)
    else:
        receipt = store.record_side(identity, path)
        assert [
            (row.file_path, row.line, row.hits) for row in receipt.native_trace
        ] == [("fedot/module.py", 2, 3)]
        assert store.checked_receipts("dev", store.protocol.hash, "r1") == (receipt,)
        raw["metric_observations"]["native_trace_counts"]["fedot/module.py"]["2"] = 4
        path.write_text(json.dumps(raw))
        with pytest.raises(ValueError, match="physical completion proof"):
            store.checked_receipts("dev", store.protocol.hash, "r1")


@pytest.mark.parametrize(
    "failure_kind, expected",
    [
        ("fedot_fit_error", "implementation_failure"),
        ("worker_memory_error", "infrastructure_failure"),
        ("fedot_budget_timeout", "invalid_measurement"),
    ],
)
def test_report_distinguishes_invalid_measurements_and_keeps_final_closed(
    compact_store, failure_kind, expected
):
    store, source = compact_store
    p = store.protocol
    binding = next(b for b in p.datasets if b.role == "dev")
    revision = register_patch(store, source)
    for side in ("stock", "patch"):
        identity, paths = write_worker_result(
            store, revision, binding, 42, side, acknowledge=False
        )
        spec_path = Path(paths["worker_spec_path"])
        spec = json.loads(spec_path.read_text())
        spec["native_trace_targets"] = {"fedot/module.py": [2]}
        spec_path.write_text(json.dumps(spec))
        result_path = Path(paths["worker_result_path"])
        raw = json.loads(result_path.read_text())
        if side == "patch":
            raw.update(status="crash", score=None, failure_kind=failure_kind)
            raw["metric_observations"].update(
                metric_valid=False,
                search_ran=False,
                was_tuned=None,
            )
            parent = parent_outcome(identity, paths, status="crash", return_code=2)
        else:
            raw["metric_observations"]["native_trace_counts"] = {
                "fedot/module.py": {"2": 2}
            }
            parent = parent_outcome(identity, paths)
        result_path.write_text(json.dumps(raw))
        store.acknowledge_side(identity, parent)
        store.record_side(identity, result_path)

    report = store.verification_report()
    assert report["protocol_hash"] == p.hash and report["source_hash"] == p.source_hash
    dev = next(
        row
        for row in report["matrices"]
        if row["stage"] == "dev" and row["revision_id"] == "r1"
    )
    assert dev["revision"]["patch_hash"] == revision.patch_hash
    assert dev["assessment"]["signal"] == "invalid"
    pair = dev["datasets"][0]["seeds"][0]
    assert pair["state"] == "invalid"
    assert pair["stock"]["metric"] == 0.7
    assert pair["patch"]["metric"] is None
    assert pair["patch"]["issue"] == expected
    assert pair["patch"]["failure_kind"] == failure_kind
    assert pair["patch"]["native_execution"] == "unavailable"
    assert dev["families"][0]["invalid"] == 1
    final_binding = next(b for b in p.datasets if b.role == "final")
    assert report["final_exposed"] is False
    assert final_binding.dataset_id not in json.dumps(report)


def test_protocol_v2_worker_launch_observes_artifacts_only(compact_store, monkeypatch):
    from fedotllm.agents.evolve.evaluation import fedot_quality
    from fedotllm.agents.evolve.evaluation.pair_scheduler import SharedPairScheduler
    from fedotllm.agents.evolve.execution import storage_guard

    store, source = compact_store
    p = store.protocol
    install_external_worker(monkeypatch)
    monkeypatch.setattr(
        storage_guard, "require_storage", lambda *_: pytest.fail("storage scanned")
    )
    for flag in (
        "EVOLVE_QUALITY_TRACE_FEDOT",
        "EVOLVE_QUALITY_TRACE_PROCESSES",
        "EVOLVE_TRACE_PYTHON_LINES",
        "FEDOT_TRACE_OPERATIONS",
    ):
        monkeypatch.setenv(flag, "1")
    scripted = fedot_quality.run_worker
    seen = []

    def run_worker(command, **kwargs):
        spec = json.loads(Path(command[command.index("--spec-json") + 1]).read_text())
        assert spec["observation_policy"] == "artifact-only-v1"
        assert "resource_check" not in kwargs
        assert kwargs["watchdog_timeout"] == 420.0
        assert "EVOLVE_TRACE_PYTHON_LINES" not in kwargs["env"]
        assert "FEDOT_TRACE_OPERATIONS" not in kwargs["env"]
        assert "process_trace_dir" not in spec
        assert "fedot_trace_dir" not in spec
        seen.append(spec)
        return scripted(command, **kwargs)

    monkeypatch.setattr(fedot_quality, "run_worker", run_worker)
    ledger = BudgetLedger(store.control_root / "ledger", p)
    scheduler = SharedPairScheduler(1)
    try:
        runner.profile_development(
            protocol=p,
            source=source,
            store=store,
            ledger=ledger,
            scheduler=scheduler,
        )
    finally:
        scheduler.shutdown()
    assert len(seen) == 1
    assert store.checked_dev_baseline_results()[0].metric == 0.85


def test_parent_deadline_without_returncode_or_worker_result_reconciles(
    compact_store, monkeypatch
):
    import sys
    from fedotllm.agents.evolve.evaluation import fedot_quality
    from fedotllm.agents.evolve.evaluation.pair_scheduler import SharedPairScheduler

    store, source = compact_store
    p = store.protocol
    real_worker = fedot_quality.run_worker

    def deadline_worker(*_, **kwargs):
        # Exercise the real parent watchdog and its no-returncode contract.
        return real_worker(
            [sys.executable, "-c", "import time; time.sleep(5)"],
            **(kwargs | {"timeout": 0.3, "watchdog_timeout": 2.0}),
        )

    monkeypatch.setattr(fedot_quality, "run_worker", deadline_worker)
    ledger = BudgetLedger(store.control_root / "ledger", p)
    scheduler = SharedPairScheduler(1)
    try:
        runner.profile_development(
            protocol=p,
            source=source,
            store=store,
            ledger=ledger,
            scheduler=scheduler,
        )
    finally:
        scheduler.shutdown()
    (receipt,) = store.checked_dev_baseline_results()
    assert (
        receipt.status == "timeout"
        and receipt.metric is None
        and not receipt.metric_valid
    )
    assert receipt.result_origin == "native_parent"
    witness = store.checked_artifacts(receipt.identity)
    assert witness["completion"]["return_code"] is None
    assert witness["completion"]["parent_timeout"]["worker_reaped_return_code"] < 0
    assert receipt.result_path == Path(
        witness["completion"]["parent_timeout"]["manifest_path"]
    )
    assert not receipt.result_path.with_suffix("").with_suffix(".json").exists()
    ledger_state = ledger.snapshot()
    assert ledger_state["spent"]["sides"] == 1
    assert ledger_state["spent"]["worker_seconds"] == receipt.worker_seconds
    assert witness["completion"]["worker_elapsed_seconds"] >= 0.3


@pytest.mark.parametrize("returncode", [9, None])
def test_only_a_proven_parent_exit_without_result_can_reconcile(
    compact_store, monkeypatch, returncode
):
    from fedotllm.agents.evolve.evaluation import fedot_quality
    from fedotllm.agents.evolve.evaluation.pair_scheduler import SharedPairScheduler
    from fedotllm.agents.evolve.execution.process import WorkerOutcome

    store, source = compact_store
    p = store.protocol

    def finished(*_, log_path, **kwargs):
        Path(log_path).write_text("worker has no result")
        return WorkerOutcome(returncode, "", "")

    monkeypatch.setattr(fedot_quality, "run_worker", finished)
    ledger = BudgetLedger(store.control_root / "ledger", p)
    scheduler = SharedPairScheduler(1)
    args = dict(
        protocol=p, source=source, store=store, ledger=ledger, scheduler=scheduler
    )
    try:
        if returncode is None:
            with pytest.raises(ValueError, match="unproven native termination"):
                runner.profile_development(**args)
        else:
            runner.profile_development(**args)
    finally:
        scheduler.shutdown()
    amounts = ledger.snapshot()
    if returncode is None:
        assert amounts["reserved"]["sides"] == 1
        assert store.checked_dev_baseline_results() == ()
    else:
        (receipt,) = store.checked_dev_baseline_results()
        assert (receipt.result_origin, receipt.metric, receipt.failure_kind) == (
            "native_parent",
            None,
            "worker_exit",
        )
        assert amounts["spent"]["sides"] == 1


@pytest.mark.parametrize(
    "scope, causal, eligible",
    [
        (None, "whole_revision", False),
        ("component", "whole_revision", False),
        ("whole_revision", "ablation_required", False),
        ("whole_revision", "undetermined", False),
        ("whole_revision", "whole_revision", True),
    ],
)
def test_verifier_causal_gate_uses_prespecified_claim_and_checked_dev_targets(
    compact_store, scope, causal, eligible
):
    from fedotllm.agents.evolve.research.protocol import DevDiagnosis

    store, source = compact_store
    p = store.protocol
    revision = register_patch(store, source, claim_scope=scope)
    binding = next(b for b in p.datasets if b.role == "dev")
    for side in ("stock", "patch"):
        identity, paths = write_worker_result(
            store, revision, binding, 42, side, acknowledge=False
        )
        spec_path = Path(paths["worker_spec_path"])
        spec = json.loads(spec_path.read_text())
        spec["native_trace_targets"] = {"fedot/module.py": [2]}
        spec_path.write_text(json.dumps(spec))
        path = Path(paths["worker_result_path"])
        result = json.loads(path.read_text())
        result["metric_observations"]["native_trace_counts"] = {
            "fedot/module.py": {"2": 3}
        }
        path.write_text(json.dumps(result))
        store.acknowledge_side(identity, parent_outcome(identity, paths))
        store.record_side(identity, path)
    checked = evidence.export_dev_evidence(store, p, revision_id="r1")
    diagnosis = DevDiagnosis(
        p.study_id,
        revision.proposal_id,
        p.hash,
        "r1",
        checked.hash,
        "support",
        (),
        (),
        "Check the frozen implementation on independent datasets",
        causal_check=causal,
        causal_reason="Scoped verifier rationale",
        mechanism_targets=({"file_path": "fedot/module.py", "line": 2},),
    )
    if eligible:
        with pytest.raises(ValueError, match="registered executable"):
            store.record_dev_outcome(
                "r1",
                diagnosis=replace(
                    diagnosis,
                    mechanism_targets=({"file_path": "fedot/module.py", "line": 1},),
                ),
            )
    store.record_dev_outcome("r1", diagnosis=diagnosis)
    store.seal_dev_memory()
    assert bool(store.eligible_dev_mechanisms()) is eligible
    if scope is None:
        with store._change() as state:
            state["proposal"]["proposal"]["claim_scope"] = "whole_revision"
        with pytest.raises(ValueError, match="admitted diagnosis evidence has changed"):
            store.eligible_dev_mechanisms()


def test_timeout_without_a_reaped_child_remains_unknown(compact_store, monkeypatch):
    from fedotllm.agents.evolve.evaluation import fedot_quality
    from fedotllm.agents.evolve.evaluation.pair_scheduler import SharedPairScheduler
    from fedotllm.agents.evolve.execution.process import WorkerOutcome

    store, source = compact_store
    p = store.protocol

    def unverified_termination(*_, log_path, **kwargs):
        Path(log_path).write_text("cleanup was requested without a confirmed exit")
        return WorkerOutcome(None, "", "", timed_out=True, timeout_kind="task_timeout")

    monkeypatch.setattr(fedot_quality, "run_worker", unverified_termination)
    ledger = BudgetLedger(store.control_root / "ledger", p)
    scheduler = SharedPairScheduler(1)
    try:
        with pytest.raises(ValueError, match="unproven native termination"):
            runner.profile_development(
                protocol=p,
                source=source,
                store=store,
                ledger=ledger,
                scheduler=scheduler,
            )
    finally:
        scheduler.shutdown()
    amounts = ledger.snapshot()
    assert amounts["reserved"]["sides"] == 1
    assert amounts["spent"]["sides"] == 0
    assert store.checked_dev_baseline_results() == ()


def test_status_reads_admitted_witness_without_prepared_data_or_native_runtime(
    tmp_path, laboratory, monkeypatch, capsys
):
    from fedotllm.agents.evolve.__main__ import main

    store, identity, paths = profile_attempt(tmp_path, laboratory)
    store.record_side(identity, paths["worker_result_path"])
    protocol = store.protocol

    def forbidden(*args, **kwargs):
        pytest.fail("read-only status must not rebuild physical proof")

    monkeypatch.setattr(evidence.EvidenceStore, "_physical", forbidden)
    for key in ("worker_log_path", "worker_spec_path", "worker_result_path"):
        Path(paths[key]).unlink()
    for binding in protocol.datasets:
        binding.manifest_path.unlink(missing_ok=True)
    args = [
        "--protocol",
        str(protocol.origin_path),
        "--workspace",
        str(store.workspace),
        "--control-root",
        str(store.control_root),
    ]
    assert main(["status", *args]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["recorded_sides"]["dev"] == result["measured_sides"]["dev"] == 1
    assert result["evidence_scope"] == "recorded_witnesses"
    assert main(["report", *args]) == 4
    capsys.readouterr()
    with store._change() as state:
        state["witnesses"][identity.hash]["receipt"]["metric"] += 0.1
    assert main(["status", *args]) == 4
    assert "stored worker witness conflicts" in capsys.readouterr().err
