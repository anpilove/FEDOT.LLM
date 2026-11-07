"""Durable accounting: races and failed processes must never create free work."""

import json
import multiprocessing
import os
from dataclasses import replace
from pathlib import Path

import pytest

from fedotllm.agents.evolve.research.budget import (
    BudgetExceeded,
    BudgetLedger,
    ControllerBusy,
    LedgerError,
    TicketStateError,
    controller_lock,
)
from fedotllm.agents.evolve.research.protocol import (
    BudgetAmount,
    Receipt,
    load_protocol,
)


@pytest.fixture
def ledger(tmp_path, protocol_file):
    return BudgetLedger(tmp_path / "ledger", load_protocol(protocol_file))


@pytest.fixture
def identity(identity_factory):
    return identity_factory()


def _reserve_process(root, protocol_file, identity, barrier, outcomes, crash=False):
    ledger = BudgetLedger(Path(root), load_protocol(Path(protocol_file)))
    barrier.wait(timeout=20)
    try:
        ticket = ledger.reserve(identity, BudgetAmount(sides=1, worker_seconds=10800))
        if crash:
            os._exit(17)
        ledger.start(ticket)
        outcomes.put("started")
    except (BudgetExceeded, TicketStateError):
        outcomes.put("refused")


def _lock_process(root, outcomes):
    try:
        with controller_lock(Path(root)):
            outcomes.put("acquired")
    except ControllerBusy:
        outcomes.put("refused")


def _set_limits(path, *, sides=1, seconds=10800, final_sides=0, final_seconds=0):
    payload = json.loads(path.read_text())
    payload["limits"] = {
        "total": {"sides": sides, "worker_seconds": seconds},
        "reserved_final": {"sides": final_sides, "worker_seconds": final_seconds},
    }
    path.write_text(json.dumps(payload))


def _for_protocol(factory, path):
    protocol = load_protocol(path)
    return lambda **values: factory(protocol_hash=protocol.hash, **values)


def test_duplicate_completion_is_not_double_charged(ledger, identity):
    ticket = ledger.reserve(identity, BudgetAmount(sides=1, worker_seconds=10800))
    ledger.complete(ticket, BudgetAmount(sides=1, worker_seconds=12))
    ledger.complete(ticket, BudgetAmount(sides=1, worker_seconds=12))
    assert ledger.snapshot()["spent"]["sides"] == 1
    assert ledger.snapshot()["spent"]["worker_seconds"] == 12
    with pytest.raises(TicketStateError):
        ledger.complete(ticket, BudgetAmount(sides=1, worker_seconds=13))


def test_duplicate_reserve_grants_only_one_physical_start(ledger, identity):
    upper = BudgetAmount(sides=1, worker_seconds=10800)
    first = ledger.reserve(identity, upper)
    assert ledger.reserve(identity, upper) == first
    started = ledger.start(first)
    assert started.state == "started"
    assert started.generation == first.generation
    assert ledger.reserve(identity, upper).state == "started"
    with pytest.raises(TicketStateError):
        ledger.start(first)
    assert ledger.snapshot()["physical_starts"] == 1
    with pytest.raises(LedgerError):
        ledger.reserve(identity, BudgetAmount(sides=1, worker_seconds=1))


def test_twenty_spawned_reservation_races(tmp_path, protocol_file, identity_factory):
    _set_limits(protocol_file)
    identity_factory = _for_protocol(identity_factory, protocol_file)
    # Each round has its own durable state; no dependence on winner ordering.
    context = multiprocessing.get_context("spawn")
    identities = [identity_factory(), identity_factory(side="patch")]
    for round_number in range(20):
        root = tmp_path / f"race-{round_number}"
        barrier, outcomes = context.Barrier(2), context.Queue()
        processes = [
            context.Process(
                target=_reserve_process,
                args=(root, protocol_file, identity, barrier, outcomes),
            )
            for identity in identities
        ]
        for process in processes:
            process.start()
        for process in processes:
            process.join(timeout=25)
            assert not process.is_alive()
            assert process.exitcode == 0
        assert sorted(outcomes.get(timeout=3) for _ in processes) == [
            "refused",
            "started",
        ]
        assert (
            BudgetLedger(root, load_protocol(protocol_file)).snapshot()["reserved"][
                "sides"
            ]
            == 1
        )
        outcomes.close()


def test_spawned_crash_after_reservation_does_not_release_budget(
    tmp_path, protocol_file, identity_factory
):
    _set_limits(protocol_file)
    identity_factory = _for_protocol(identity_factory, protocol_file)
    context = multiprocessing.get_context("spawn")
    root = tmp_path / "crash"
    barrier, outcomes = context.Barrier(1), context.Queue()
    process = context.Process(
        target=_reserve_process,
        args=(root, protocol_file, identity_factory(), barrier, outcomes, True),
    )
    process.start()
    process.join(timeout=25)
    assert process.exitcode == 17
    ledger = BudgetLedger(root, load_protocol(protocol_file))
    assert ledger.snapshot()["reserved"]["worker_seconds"] == 10800
    with pytest.raises(BudgetExceeded):
        ledger.reserve(
            identity_factory(side="patch"), BudgetAmount(sides=1, worker_seconds=10800)
        )


def test_unknown_cost_remains_reserved_until_matching_receipt(
    ledger, identity, tmp_path
):
    ticket = ledger.reserve(identity, BudgetAmount(sides=1, worker_seconds=10800))
    ledger.start(ticket)
    ledger.complete(ticket, None)
    state = ledger.snapshot()
    assert state["spent"]["worker_seconds"] == 0
    assert state["reserved"]["worker_seconds"] == 10800
    assert state["unknown"] == [identity.hash]
    receipt = Receipt(
        identity,
        tmp_path / "result",
        "a" * 64,
        tmp_path / "log",
        "b" * 64,
        None,
        False,
        False,
        12,
        0,
        status="failed",
        metric_valid=False,
        problem="classification",
        metric_name="roc_auc",
    )
    ledger.reconcile(ticket, receipt)
    ledger.reconcile(ticket, receipt)
    assert ledger.snapshot()["unknown"] == []
    assert ledger.snapshot()["spent"]["worker_seconds"] == 12
    assert ledger.snapshot()["reserved"]["worker_seconds"] == 0
    with pytest.raises(LedgerError):
        ledger.reconcile(
            ticket, replace(receipt, identity=replace(identity, side="patch"))
        )


def test_overrun_is_recorded_and_closes_new_reservations(
    ledger, identity, identity_factory
):
    ticket = ledger.reserve(identity, BudgetAmount(sides=1, worker_seconds=10))
    ledger.complete(ticket, BudgetAmount(sides=1, worker_seconds=12))
    assert ledger.snapshot()["spent"]["worker_seconds"] == 12
    assert ledger.snapshot()["closed"] is True
    with pytest.raises(BudgetExceeded):
        ledger.reserve(
            identity_factory(side="patch"), BudgetAmount(sides=1, worker_seconds=1)
        )


def test_final_reserve_is_unavailable_to_dev(tmp_path, protocol_file, identity_factory):
    _set_limits(
        protocol_file, sides=2, seconds=21600, final_sides=1, final_seconds=10800
    )
    identity_factory = _for_protocol(identity_factory, protocol_file)
    ledger = BudgetLedger(tmp_path / "ledger", load_protocol(protocol_file))
    ledger.reserve(identity_factory(), BudgetAmount(sides=1, worker_seconds=10800))
    with pytest.raises(BudgetExceeded):
        ledger.reserve(
            identity_factory(side="patch"), BudgetAmount(sides=1, worker_seconds=1)
        )
    final = next(
        binding
        for binding in load_protocol(protocol_file).datasets
        if binding.role == "final"
    )
    ticket = ledger.reserve(
        identity_factory(binding=final, stage="final"),
        BudgetAmount(sides=1, worker_seconds=10800),
    )
    assert ticket.identity.role == "final"
    assert ledger.snapshot()["reserved"]["sides"] == 2


def test_final_reserve_never_uses_dev_allowance_twice(
    tmp_path, protocol_file, identity_factory
):
    _set_limits(
        protocol_file, sides=2, seconds=21600, final_sides=1, final_seconds=10800
    )
    identity_factory = _for_protocol(identity_factory, protocol_file)
    protocol = load_protocol(protocol_file)
    ledger = BudgetLedger(tmp_path / "ledger", protocol)
    final = next(binding for binding in protocol.datasets if binding.role == "final")
    ticket = ledger.reserve(
        identity_factory(binding=final, stage="final"),
        BudgetAmount(sides=1, worker_seconds=10800),
    )
    ledger.complete(ticket, BudgetAmount(sides=1, worker_seconds=12))
    ledger.reserve(identity_factory(), BudgetAmount(sides=1, worker_seconds=10800))
    assert ledger.snapshot()["reserved"]["sides"] == 1


@pytest.mark.parametrize("name", ["ledger.lock", "state.json"])
def test_symlink_lock_and_state_are_rejected(tmp_path, protocol_file, name):
    root = tmp_path / "ledger"
    root.mkdir()
    target = tmp_path / "unrelated"
    target.write_text("do not touch")
    (root / name).symlink_to(target)
    with pytest.raises(LedgerError):
        BudgetLedger(root, load_protocol(protocol_file))
    assert target.read_text() == "do not touch"


@pytest.mark.parametrize("corruption", ["{", '{"schema_version":99}', "[]"])
def test_malformed_state_fails_closed(ledger, corruption):
    (ledger.root / "state.json").write_text(corruption)
    with pytest.raises(LedgerError):
        ledger.snapshot()


def test_missing_state_does_not_reset_existing_budget(ledger, identity):
    ledger.reserve(identity, BudgetAmount(sides=1))
    (ledger.root / "state.json").unlink()
    with pytest.raises(LedgerError):
        BudgetLedger(ledger.root, ledger.protocol)


def test_protocol_conflict_is_rejected(ledger):
    different = replace(ledger.protocol, study_id="different-study")
    with pytest.raises(LedgerError):
        BudgetLedger(ledger.root, different)


def test_tampered_totals_and_identity_are_rejected(ledger, identity):
    ledger.reserve(identity, BudgetAmount(sides=1))
    path = ledger.root / "state.json"
    original = json.loads(path.read_text())
    modified = json.loads(path.read_text())
    modified["reserved"]["sides"] = 0
    path.write_text(json.dumps(modified))
    with pytest.raises(LedgerError):
        ledger.snapshot()
    original["tickets"][identity.hash]["identity"]["attempt"] = 2
    path.write_text(json.dumps(original))
    with pytest.raises(LedgerError):
        ledger.snapshot()


def test_failed_atomic_replace_preserves_original_reservation(
    ledger, identity, monkeypatch
):
    def fail_replace(source, destination):
        raise OSError("injected replace failure")

    monkeypatch.setattr(os, "replace", fail_replace)
    with pytest.raises(OSError, match="injected"):
        ledger.reserve(identity, BudgetAmount(sides=1))
    assert ledger.snapshot()["reserved"]["sides"] == 0
    assert ledger.snapshot()["tickets"] == {}


def test_controller_lock_refuses_other_workspace_and_process(tmp_path, monkeypatch):
    root = tmp_path / "control"
    first, second = tmp_path / "workspace-a", tmp_path / "workspace-b"
    first.mkdir()
    second.mkdir()
    context = multiprocessing.get_context("spawn")
    outcomes = context.Queue()
    monkeypatch.chdir(first)
    with controller_lock(root):
        monkeypatch.chdir(second)
        with pytest.raises(ControllerBusy):
            with controller_lock(root):
                pytest.fail("second workspace acquired ownership")
        process = context.Process(target=_lock_process, args=(root, outcomes))
        process.start()
        process.join(timeout=25)
        assert process.exitcode == 0
        assert outcomes.get(timeout=3) == "refused"
    with controller_lock(root):
        pass
    outcomes.close()


def test_controller_symlink_lock_is_rejected(tmp_path):
    root = tmp_path / "control"
    root.mkdir()
    (root / "controller.lock").symlink_to(tmp_path / "target")
    with pytest.raises(LedgerError):
        with controller_lock(root):
            pytest.fail("symlink lock accepted")


@pytest.mark.parametrize(
    "kind, upper",
    [
        ("fedot", BudgetAmount(worker_seconds=10800)),
        ("llm", BudgetAmount(requests=1)),
        ("llm", BudgetAmount(usd_micros=10)),
    ],
)
def test_physical_work_requires_count_and_fixed_cost_bound(
    ledger, identity, kind, upper
):
    attempted = replace(
        identity, kind=kind, role=None if kind == "llm" else identity.role
    )
    with pytest.raises(LedgerError):
        ledger.reserve(attempted, upper)
    assert ledger.snapshot()["tickets"] == {}


def test_completed_worker_cannot_refund_its_physical_side(ledger, identity):
    ticket = ledger.reserve(identity, BudgetAmount(sides=1, worker_seconds=10800))
    ledger.start(ticket)
    with pytest.raises(LedgerError):
        ledger.complete(ticket, BudgetAmount(worker_seconds=12))
    assert ledger.snapshot()["reserved"]["sides"] == 1


def test_state_boolean_amount_cannot_masquerade_as_integer(ledger):
    path = ledger.root / "state.json"
    state = json.loads(path.read_text())
    state["limits"]["reserved_final"]["requests"] = False
    path.write_text(json.dumps(state))
    with pytest.raises(LedgerError):
        ledger.snapshot()


def test_swapped_root_is_rejected_before_touching_other_directory(ledger, tmp_path):
    moved = tmp_path / "moved-ledger"
    ledger.root.rename(moved)
    unrelated = tmp_path / "unrelated-directory"
    unrelated.mkdir()
    ledger.root.symlink_to(unrelated, target_is_directory=True)
    with pytest.raises(LedgerError):
        ledger.snapshot()
    assert list(unrelated.iterdir()) == []


def test_llm_microdollar_accounting_and_unknown_cost(ledger, identity):
    provider = replace(identity, kind="llm", role=None)
    ticket = ledger.reserve(provider, BudgetAmount(requests=1, usd_micros=123456))
    ledger.start(ticket)
    ledger.complete(ticket, None)
    assert ledger.snapshot()["reserved"]["usd_micros"] == 123456
    ledger.complete(ticket, BudgetAmount(requests=1, usd_micros=120000))
    assert ledger.snapshot()["spent"]["usd_micros"] == 120000
    assert ledger.snapshot()["spent"]["requests"] == 1


def test_conflicting_reconciliation_is_rejected(ledger, identity, tmp_path):
    ticket = ledger.reserve(identity, BudgetAmount(sides=1, worker_seconds=10800))
    ledger.start(ticket)
    receipt = Receipt(
        identity,
        tmp_path / "result",
        "a" * 64,
        tmp_path / "log",
        "b" * 64,
        0.5,
        True,
        True,
        12,
        0,
        metric_valid=True,
        problem="classification",
        metric_name="roc_auc",
    )
    ledger.reconcile(ticket, receipt)
    with pytest.raises(LedgerError):
        ledger.reconcile(ticket, replace(receipt, result_sha256="c" * 64))
    assert ledger.snapshot()["spent"]["worker_seconds"] == 12


def test_spawned_duplicate_reservations_cannot_grant_two_launches(
    tmp_path, protocol_file, identity
):
    context = multiprocessing.get_context("spawn")
    root = tmp_path / "same-identity"
    barrier, outcomes = context.Barrier(2), context.Queue()
    processes = [
        context.Process(
            target=_reserve_process,
            args=(root, protocol_file, identity, barrier, outcomes),
        )
        for _ in range(2)
    ]
    for process in processes:
        process.start()
    for process in processes:
        process.join(timeout=25)
        assert process.exitcode == 0
    assert sorted(outcomes.get(timeout=3) for _ in processes) == ["refused", "started"]
    assert (
        BudgetLedger(root, load_protocol(protocol_file)).snapshot()["physical_starts"]
        == 1
    )
    outcomes.close()


def test_provider_overrun_closes_new_starts_and_keeps_pending_reservation(
    ledger, identity, identity_factory
):
    provider = replace(identity, kind="llm", role=None)
    first = ledger.reserve(provider, BudgetAmount(requests=1, usd_micros=10))
    pending = ledger.reserve(identity_factory(), BudgetAmount(sides=1))
    ledger.start(first)
    ledger.complete(first, BudgetAmount(requests=1, usd_micros=11))
    ledger.complete(first, BudgetAmount(requests=1, usd_micros=11))
    assert ledger.snapshot()["spent"]["usd_micros"] == 11
    assert ledger.snapshot()["physical_starts"] == 1
    with pytest.raises(BudgetExceeded):
        ledger.start(pending)
    assert ledger.snapshot()["reserved"]["sides"] == 1


def test_duplicate_json_fields_are_rejected(ledger):
    path = ledger.root / "state.json"
    path.write_text('{"schema_version":1,' + path.read_text()[1:])
    with pytest.raises(LedgerError):
        ledger.snapshot()


def test_unreadable_dev_accounting_does_not_fallback_to_empty_budget(
    ledger, identity, monkeypatch
):
    ledger.reserve(identity, BudgetAmount(sides=1))
    original_open = os.open

    def denied(path, *args, **kwargs):
        if Path(path) == ledger.root / "state.json":
            raise PermissionError("inaccessible state")
        return original_open(path, *args, **kwargs)

    with monkeypatch.context() as scoped:
        scoped.setattr(os, "open", denied)
        with pytest.raises(LedgerError):
            ledger.snapshot()
    assert ledger.snapshot()["reserved"]["sides"] == 1


def test_stale_generation_and_forged_upper_are_rejected(ledger, identity):
    ticket = ledger.reserve(identity, BudgetAmount(sides=1))
    for forged in (
        replace(ticket, generation=ticket.generation + 1),
        replace(ticket, upper=BudgetAmount(sides=2)),
    ):
        with pytest.raises(LedgerError):
            ledger.start(forged)
    assert ledger.snapshot()["physical_starts"] == 0


def test_lock_inode_stays_stable_across_state_replacements(ledger, identity):
    inode = (ledger.root / "ledger.lock").stat().st_ino
    ticket = ledger.reserve(identity, BudgetAmount(sides=1, worker_seconds=10800))
    ledger.start(ticket)
    ledger.complete(ticket, BudgetAmount(sides=1, worker_seconds=12))
    assert (ledger.root / "ledger.lock").stat().st_ino == inode
    assert ledger.snapshot()["physical_starts"] == 1


@pytest.mark.parametrize("name", ["ledger.lock", "state.json"])
def test_hardlinked_accounting_files_are_rejected(tmp_path, protocol_file, name):
    root = tmp_path / "ledger"
    root.mkdir()
    target = tmp_path / "unrelated"
    target.write_text("unchanged")
    os.link(target, root / name)
    with pytest.raises(LedgerError):
        BudgetLedger(root, load_protocol(protocol_file))
    assert target.read_text() == "unchanged"


def test_failure_after_start_replace_never_grants_a_retry(
    ledger, identity, monkeypatch
):
    ticket = ledger.reserve(identity, BudgetAmount(sides=1))
    original_fsync = os.fsync

    def failed_directory_sync(fd):
        info = os.fstat(fd)
        root_info = ledger.root.stat()
        if (info.st_dev, info.st_ino) == (root_info.st_dev, root_info.st_ino):
            raise OSError("injected directory fsync failure")
        return original_fsync(fd)

    with monkeypatch.context() as scoped:
        scoped.setattr(os, "fsync", failed_directory_sync)
        with pytest.raises(OSError, match="injected"):
            ledger.start(ticket)
    # Atomic replace occurred but caller received no launch permission. Keep it
    # occupied; uncertainty must never authorize a second physical attempt.
    assert ledger.snapshot()["physical_starts"] == 1
    assert ledger.snapshot()["reserved"]["sides"] == 1
    with pytest.raises(TicketStateError):
        ledger.start(ticket)


def test_nested_ledger_parent_entries_are_synced_before_start(
    tmp_path, protocol_file, identity, monkeypatch
):
    parent = tmp_path / "fresh-parent"
    root = parent / "ledger"
    synced = []
    original_fsync = os.fsync

    def observe(fd):
        info = os.fstat(fd)
        synced.append((info.st_dev, info.st_ino))
        return original_fsync(fd)

    monkeypatch.setattr(os, "fsync", observe)
    ledger = BudgetLedger(root, load_protocol(protocol_file))
    ticket = ledger.reserve(identity, BudgetAmount(sides=1))
    ledger.start(ticket)
    for required in (tmp_path, parent, root):
        info = required.stat()
        assert (info.st_dev, info.st_ino) in synced


def test_parent_sync_failure_and_retry_cannot_skip_existing_directory(
    tmp_path, protocol_file, identity, monkeypatch
):
    parent = tmp_path / "fresh-parent"
    root = parent / "ledger"
    original_fsync = os.fsync

    def fail_parent(fd):
        info = os.fstat(fd)
        if parent.exists() and (info.st_dev, info.st_ino) == (
            parent.stat().st_dev,
            parent.stat().st_ino,
        ):
            raise OSError("injected ledger parent fsync failure")
        return original_fsync(fd)

    with monkeypatch.context() as scoped:
        scoped.setattr(os, "fsync", fail_parent)
        for _ in range(2):
            with pytest.raises(OSError, match="injected ledger parent"):
                BudgetLedger(root, load_protocol(protocol_file))
            assert root.is_dir()
            assert not (root / "state.json").exists()
    ledger = BudgetLedger(root, load_protocol(protocol_file))
    ledger.start(ledger.reserve(identity, BudgetAmount(sides=1)))
    assert ledger.snapshot()["physical_starts"] == 1


def test_worker_receipt_requires_start_without_releasing_pending_charge(
    ledger, identity, tmp_path
):
    ticket = ledger.reserve(identity, BudgetAmount(sides=1, worker_seconds=10800))
    receipt = Receipt(
        identity,
        tmp_path / "result",
        "a" * 64,
        tmp_path / "log",
        "b" * 64,
        0.5,
        True,
        True,
        12,
        0,
        metric_valid=True,
        problem="classification",
        metric_name="roc_auc",
    )
    before = ledger.snapshot()
    with pytest.raises(TicketStateError):
        ledger.reconcile(ticket, receipt)
    assert ledger.snapshot() == before
    ledger.start(ticket)
    ledger.complete(ticket, None)
    ledger.reconcile(ticket, receipt)
    ledger.reconcile(ticket, receipt)
    assert ledger.snapshot()["physical_starts"] == 1
    assert ledger.snapshot()["spent"]["worker_seconds"] == 12


@pytest.mark.parametrize("kind", ["fedot", "llm"])
def test_stored_receipt_hash_requires_a_started_fedot_ticket(ledger, identity, kind):
    identity = replace(
        identity, kind=kind, role=None if kind == "llm" else identity.role
    )
    amount = (
        BudgetAmount(sides=1)
        if kind == "fedot"
        else BudgetAmount(requests=1, usd_micros=1)
    )
    ticket = ledger.reserve(identity, amount)
    if kind == "llm":
        ledger.start(ticket)
    ledger.complete(ticket, amount)
    path = ledger.root / "state.json"
    state = json.loads(path.read_text())
    state["tickets"][identity.hash]["receipt_hash"] = "a" * 64
    path.write_text(json.dumps(state))
    with pytest.raises(LedgerError):
        ledger.snapshot()


def test_excess_pending_is_corruption_even_when_closed_true(ledger, identity):
    ledger.reserve(identity, BudgetAmount(sides=1))
    path = ledger.root / "state.json"
    state = json.loads(path.read_text())
    state["tickets"][identity.hash]["upper"]["worker_seconds"] = 2160001
    state["reserved"]["worker_seconds"] = 2160001
    state["closed"] = True
    path.write_text(json.dumps(state))
    with pytest.raises(LedgerError):
        ledger.snapshot()


@pytest.mark.parametrize("existing", [False, True])
def test_search_only_preprovisioned_ancestor_needs_no_read_access(
    tmp_path, protocol_file, identity, monkeypatch, existing
):
    # An admin-provisioned 0711 directory allows traversing to an owned writable
    # control root. Simulate the two relevant permissions independently of UID.
    ancestor = tmp_path / "search-only-admin-directory"
    control = ancestor / "owned-control"
    control.mkdir(parents=True)
    root = control / "ledger"
    if existing:
        BudgetLedger(root, load_protocol(protocol_file))
    original_open, original_access = os.open, os.access

    def permission_check(path, mode, *args, **kwargs):
        if Path(path) == ancestor and mode == os.W_OK:
            return False
        return original_access(path, mode, *args, **kwargs)

    def deny_ancestor_read(path, flags, *args, **kwargs):
        if Path(path) == ancestor and flags & os.O_DIRECTORY:
            raise PermissionError("search-only ancestor cannot be opened for read")
        return original_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "access", permission_check)
    monkeypatch.setattr(os, "open", deny_ancestor_read)
    ledger = BudgetLedger(root, load_protocol(protocol_file))
    ticket = ledger.reserve(identity, BudgetAmount(sides=1))
    ledger.start(ticket)
    assert ledger.snapshot()["physical_starts"] == 1


def test_ledger_persists_provider_attempt_limits_exactly(tmp_path, protocol_file):
    raw = json.loads(protocol_file.read_text())
    raw["limits"]["provider_attempt"] = {
        "max_output_tokens": 512,
        "max_cost_usd_micros": 100,
    }
    protocol_file.write_text(json.dumps(raw))
    protocol = load_protocol(protocol_file)
    root = tmp_path / "ledger"
    BudgetLedger(root, protocol)
    reopened = BudgetLedger(root, protocol)
    assert reopened.protocol.limits.provider_attempt.max_output_tokens == 512
