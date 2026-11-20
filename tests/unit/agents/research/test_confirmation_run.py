"""Closed selection and confirmation, with only the external worker scripted."""

import json
from threading import Lock

import pytest
from fedotllm.agents.evolve.evaluation.pair_scheduler import SharedPairScheduler
from fedotllm.agents.evolve.research import runner
from fedotllm.agents.evolve.research.budget import BudgetLedger
from fedotllm.agents.evolve.research.evidence import EvidenceStore
from fedotllm.agents.evolve.research.protocol import BudgetAmount
from tests.unit.agents.research.data_utils import bind_protocol, prepared_fold
from tests.unit.agents.research.test_evidence import (
    install_external_worker,
    open_store,
    register_patch,
)
from tests.unit.agents.research.test_runner import runner_case


@pytest.fixture
def campaign(tmp_path, protocol_payload, monkeypatch, request):
    max_pairs = 3
    if hasattr(request, "param"):
        dimension, cap = request.param
        protocol_payload["limits"]["total"][dimension] = cap
        protocol_payload["limits"]["reserved_final"][dimension] = 0
        if dimension == "worker_seconds":
            max_pairs = 1
    protocol_payload["datasets"] = [
        row
        for row in protocol_payload["datasets"]
        if row["dataset_id"].endswith("-0")
        or (row["role"] == "calibration" and int(row["dataset_id"].split("-")[-1]) < 7)
    ]
    protocol, source = runner_case(
        bind_protocol(protocol_payload, tmp_path, monkeypatch, prepared_fold()),
        tmp_path,
    )
    store = open_store(tmp_path, protocol)
    ledger = BudgetLedger(store.control_root / "ledger", protocol)
    scheduler = SharedPairScheduler(max_pairs)
    install_external_worker(monkeypatch)
    try:
        yield store, ledger, source, scheduler
    finally:
        scheduler.shutdown()


@pytest.fixture
def sealed(campaign):
    store, ledger, source, scheduler = campaign
    protocol = store.protocol
    args = dict(protocol=protocol, scheduler=scheduler, ledger=ledger, store=store)
    runner.evaluate_pairs(
        **args,
        revision=runner.stock_control_revision(protocol, source),
        role="calibration",
    )
    runner.profile_development(**args, source=source)
    for revision_id in ("r1", "r2"):
        revision = register_patch(store, source, revision_id)
        runner.evaluate_pairs(**args, revision=revision, role="dev")
        store.record_dev_outcome(revision_id)
    store.seal_dev_memory()
    return campaign


def test_confirm_runs_selection_and_final_once_then_revalidates_proof(
    sealed, monkeypatch, capsys
):
    from fedotllm.agents.evolve.__main__ import main
    from fedotllm.agents.evolve.research.confirmation_run import run_confirmation

    store, ledger, _, scheduler = sealed
    protocol = store.protocol

    def confirm():
        return run_confirmation(
            protocol, store.workspace, store.control_root, scheduler=scheduler
        )

    starts = ledger.snapshot()["physical_starts"]
    # Interrupt after the native parent's last FINAL acknowledgement but before
    # it admits the witness or reconciles its budget ticket.
    remaining = 6
    lock = Lock()
    original = EvidenceStore.record_side

    def interrupt_last(self, identity, result_path):
        nonlocal remaining
        if identity.role == "final":
            with lock:
                remaining -= 1
                if remaining == 0:
                    raise RuntimeError("interrupted before admission")
        return original(self, identity, result_path)

    with monkeypatch.context() as scoped:
        scoped.setattr(EvidenceStore, "record_side", interrupt_last)
        with pytest.raises(RuntimeError, match="interrupted"):
            confirm()
    assert store.load_exposed().revision.revision_id == "r1"
    assert ledger.snapshot()["physical_starts"] == starts + 18

    def forbidden(*args, **kwargs):
        pytest.fail("replay started a worker")

    monkeypatch.setattr(runner, "evaluate_pairs", forbidden)
    first = confirm()
    assert (
        first.revision_id == "r1"
        and first.proof_digest
        and first.status == "inconclusive"
    )
    paid = ledger.snapshot()
    assert paid["physical_starts"] == starts + 18
    assert all(t["state"] == "complete" for t in paid["tickets"].values())
    capsys.readouterr()
    assert (
        main(
            [
                "research",
                "confirm",
                "--apply",
                "--protocol",
                str(protocol.origin_path),
                "--workspace",
                str(store.workspace),
                "--control-root",
                str(store.control_root),
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out) == first.to_dict()
    assert ledger.snapshot() == paid
    store.load_pairs("final", "r1")[0].patch.worker_log_path.write_text("changed")
    with pytest.raises(ValueError):
        confirm()


@pytest.mark.parametrize("campaign", [("sides", 69)], indirect=True)
def test_insufficient_final_budget_preserves_unexposed_holdout(sealed):
    from fedotllm.agents.evolve.research.budget import BudgetExceeded
    from fedotllm.agents.evolve.research.confirmation_run import run_confirmation

    store, _, _, scheduler = sealed
    with pytest.raises(BudgetExceeded):
        run_confirmation(
            store.protocol, store.workspace, store.control_root, scheduler=scheduler
        )
    assert store.load_exposed() is None


def test_ambiguous_attempt_prevents_any_launch(campaign, monkeypatch):
    from fedotllm.agents.evolve.research.confirmation_run import run_confirmation

    store, ledger, source, scheduler = campaign
    revision = register_patch(store, source)
    binding = next(b for b in store.protocol.datasets if b.role == "selection")
    identity = runner._identity(
        store.protocol, revision, binding, 11, "stock", "selection"
    )
    ticket = ledger.reserve(
        identity,
        BudgetAmount(sides=1, worker_seconds=store.protocol.profile.watchdog_seconds),
    )
    ledger.start(ticket)
    monkeypatch.setattr(
        runner, "evaluate_pairs", lambda **kw: pytest.fail("unexpected launch")
    )
    with pytest.raises(ValueError, match="attempt"):
        run_confirmation(
            store.protocol, store.workspace, store.control_root, scheduler=scheduler
        )
    assert ledger.snapshot()["physical_starts"] == 1
    assert store.load_exposed() is None


def test_empty_campaign_cannot_expose_holdout(campaign):
    from fedotllm.agents.evolve.research.confirmation_run import run_confirmation

    store, ledger, _, scheduler = campaign
    with pytest.raises(ValueError):
        run_confirmation(
            store.protocol, store.workspace, store.control_root, scheduler=scheduler
        )
    assert ledger.snapshot()["physical_starts"] == 0
    assert store.load_exposed() is None


def test_interruption_joins_native_group_before_releasing_controller(
    campaign, monkeypatch
):
    from threading import Event
    from fedotllm.agents.evolve.research import confirmation_run
    from fedotllm.agents.evolve.research.budget import ControllerBusy, controller_lock

    store, ledger, source, scheduler = campaign
    started, drained = Event(), Event()

    def in_flight(_):
        started.set()
        if scheduler._fatal_cancellation.wait(2):
            with pytest.raises(ControllerBusy), controller_lock(store.control_root):
                pass
            drained.set()

    def interrupted(items, run_one):
        scheduler.submit_group([None], in_flight)
        assert started.wait(2)
        raise KeyboardInterrupt()

    monkeypatch.setattr(scheduler, "run_group", interrupted)
    with pytest.raises(KeyboardInterrupt), controller_lock(store.control_root):
        confirmation_run._evaluate_matrix(
            protocol=store.protocol,
            store=store,
            ledger=ledger,
            scheduler=scheduler,
            revision=runner.stock_control_revision(store.protocol, source),
            role="calibration",
        )
    assert drained.is_set()


@pytest.mark.parametrize("campaign", [("worker_seconds", 22_000)], indirect=True)
def test_final_concurrent_reservations_must_fit_before_exposure(sealed, monkeypatch):
    from fedotllm.agents.evolve.research.budget import BudgetExceeded
    from fedotllm.agents.evolve.research.confirmation_run import run_confirmation

    store, ledger, _, serial = sealed
    protocol = store.protocol
    for revision_id in ("r1", "r2"):
        runner.evaluate_pairs(
            protocol=protocol,
            revision=store.load_revision(revision_id),
            role="selection",
            scheduler=serial,
            ledger=ledger,
            store=store,
        )
    remaining = ledger.snapshot()["remaining"]["worker_seconds"]
    assert (
        10_800 < remaining < 32_400
    )  # Three final (dataset, seed) pairs can run together.
    monkeypatch.setattr(
        runner,
        "evaluate_pairs",
        lambda **_: pytest.fail("FINAL started with insufficient headroom"),
    )
    parallel = SharedPairScheduler(3)
    try:
        with pytest.raises(BudgetExceeded):
            run_confirmation(
                protocol, store.workspace, store.control_root, scheduler=parallel
            )
    finally:
        parallel.shutdown()
    assert store.load_exposed() is None
