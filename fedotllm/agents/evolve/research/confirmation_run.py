"""Select and test a revision from a prepared, sealed research campaign."""

from pathlib import Path

from . import runner
from .analysis import calibrate_null, confirm_revision
from .budget import BudgetExceeded, BudgetLedger, controller_lock
from .evidence import EvidenceStore
from .protocol import (
    ResearchDecision,
    STUDY_REVISIONS,
    load_protocol,
)


def _recover_accounting(store, ledger):
    return store.recover_worker_accounting(ledger)


def _matrix_ready(protocol, store, role, revision_id):
    """Check authenticated coverage; the runner resumes only safe missing sides."""
    receipts = store.checked_receipts(role, protocol.hash, revision_id)
    if not receipts:
        return False
    actual = {
        (r.identity.dataset_id, r.identity.seed, r.identity.side) for r in receipts
    }
    expected = {
        (b.dataset_id, seed, side)
        for b in protocol.datasets
        if b.role == role
        for seed in protocol.seeds
        for side in ("stock", "patch")
    }
    if actual - expected or len(actual) != len(receipts):
        raise ValueError(f"foreign or duplicate {role} side for {revision_id}")
    return actual == expected


def _evaluate_matrix(*, scheduler, **kwargs):
    try:
        return runner.evaluate_pairs(scheduler=scheduler, **kwargs)
    except BaseException as error:
        # A caller can interrupt run_group while its worker threads still own
        # tickets. Drain them before another controller acquires the study lock.
        scheduler.fail_closed(error)
        scheduler.shutdown()
        raise


def run_confirmation(
    protocol, workspace, control_root, *, scheduler
) -> ResearchDecision:
    """Complete the sealed selection and FINAL matrices using trusted receipts.

    The caller owns the scheduler. The prepared ledger lives at control_root/ledger.
    This entry point never invokes a model or regenerates a candidate.
    """
    workspace, control_root = Path(workspace), Path(control_root)
    if protocol.origin_path is None or load_protocol(protocol.origin_path) != protocol:
        raise ValueError("confirmation requires the original approved protocol")
    if not 1 <= scheduler.max_pairs <= protocol.profile.max_parallel_pairs:
        raise ValueError("scheduler exceeds the approved pair cap")
    protocol.check_scientific_roster()
    with controller_lock(control_root):
        EvidenceStore.open_readonly(workspace, protocol, control_root=control_root)
        ledger_root = control_root / "ledger"
        if (
            not (ledger_root / "state.json").is_file()
            or not (ledger_root / "ledger.lock").is_file()
        ):
            raise ValueError("prepared budget ledger is missing")
        store = EvidenceStore(workspace, protocol, control_root=control_root)
        ledger = BudgetLedger(ledger_root, protocol)
        store.check_lineage()
        budget = ledger.snapshot()
        bound = store.study_binding()
        if bound is not None and (
            budget.get("study_binding") != bound["inputs"]
            or not budget.get("provider_sealed")
            or scheduler.max_pairs != bound["inputs"]["max_parallel_pairs"]
        ):
            raise ValueError(
                "confirmation differs from the bound study or provider seal"
            )
        if bound is None and (protocol.portfolio or budget.get("study_binding")):
            raise ValueError("confirmation requires its matching prepared workspace")
        recovered = _recover_accounting(store, ledger)
        candidate_ids = store.selection_revision_ids()
        terminal_issue = store.terminal_dev_issue()
        calibration = calibrate_null(protocol, store.load_pairs("calibration", "r0"))
        journal = {row["revision_id"]: row for row in store.dev_journal()}
        if any(journal[key]["coverage"] != "complete" for key in candidate_ids):
            raise ValueError(
                "confirmation requires complete DEV outcomes for sealed candidates"
            )
        if (
            protocol.can_confirm
            and protocol.portfolio is None
            and terminal_issue is None
            and set(candidate_ids) != set(STUDY_REVISIONS)
        ):
            raise ValueError(
                "sealed DEV portfolio differs from planned selection comparisons"
            )
        expected_dev = {b.dataset_id for b in protocol.datasets if b.role == "dev"}
        baseline = store.checked_dev_baseline_results()
        if set(store.checked_train_profile()) != expected_dev or {
            (r.identity.dataset_id, r.identity.seed) for r in baseline
        } != {(name, seed) for name in expected_dev for seed in protocol.seeds}:
            raise ValueError(
                "prepared DEV profiles and baseline receipts are incomplete"
            )

        if not candidate_ids or (
            protocol.can_confirm
            and not (store.eligible_dev_mechanisms().keys() & set(candidate_ids))
        ):
            return ResearchDecision(
                "not_evaluated",
                protocol.mode,
                protocol.study_id,
                protocol.hash,
                reason=terminal_issue
                or "no eligible DEV mechanism under the approved causal scope",
                work_kind=protocol.work_kind,
            )
        revisions = [store.load_revision(revision_id) for revision_id in candidate_ids]
        frozen = store.load_frozen()
        # Inspect every revision before launching work on any of them.
        missing = [
            revision
            for revision in revisions
            if not _matrix_ready(protocol, store, "selection", revision.revision_id)
        ]
        final_ready = frozen is not None and _matrix_ready(
            protocol, store, "final", frozen.revision.revision_id
        )
        if frozen and missing:
            raise ValueError("frozen selection has an incomplete portfolio")
        args = dict(
            protocol=protocol,
            scheduler=scheduler,
            ledger=ledger,
            store=store,
            recovered=recovered,
        )
        for revision in missing:
            _evaluate_matrix(**args, revision=revision, role="selection")
        selection_digest, winner = store.selection_result()
        if frozen is not None and winner != frozen.revision.revision_id:
            raise ValueError(
                "frozen revision differs from the authenticated selection winner"
            )
        if winner is None:
            return ResearchDecision(
                "not_evaluated",
                protocol.mode,
                protocol.study_id,
                protocol.hash,
                reason="selection did not yield an eligible revision",
                work_kind=protocol.work_kind,
            )
        if frozen is None:
            frozen = store.freeze(winner, selection_digest)
        exposed = store.load_exposed()
        if not final_ready and exposed is None:
            budget = ledger.snapshot()
            final_pairs = sum(b.role == "final" for b in protocol.datasets) * len(
                protocol.seeds
            )
            required_seconds = (
                min(scheduler.max_pairs, final_pairs)
                * protocol.profile.watchdog_seconds
            )
            if protocol.can_confirm:
                plan = protocol.plan(max_parallel_pairs=scheduler.max_pairs)
                required_seconds = plan["required_worker_budget_seconds"]["final"]
            if (
                budget["closed"]
                or budget["remaining"]["sides"] < 2 * final_pairs
                or budget["remaining"]["worker_seconds"] < required_seconds
            ):
                raise BudgetExceeded(
                    "insufficient remaining budget for the FINAL matrix"
                )
        if exposed is None:
            store.reserve_final(frozen)
        if not final_ready:
            _evaluate_matrix(**args, revision=frozen.revision, role="final")
        return confirm_revision(
            protocol, frozen, calibration, store.load_pairs("final", winner)
        )
