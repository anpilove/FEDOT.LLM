"""Native side orchestration; persisted artifact authentication belongs to EvidenceStore."""

from __future__ import annotations

import hashlib
import time
from dataclasses import asdict, replace

from fedotllm.agents.evolve.evaluation.fedot_quality import (
    create_worker_artifact_plan,
    run_quality_side,
)
from fedotllm.agents.evolve.evaluation.quality_registry import load_quality_registry
from fedotllm.agents.evolve.evaluation.smoke_data import SMOKE_IDENTITY, smoke_registry
from fedotllm.agents.evolve.execution.checkout import source_fingerprint
from fedotllm.agents.evolve.research.data import (
    _digest,
    load_research_fold,
    prepare_data_contract,
    train_profile,
)
from fedotllm.agents.evolve.research.protocol import (
    BudgetAmount,
    ExperimentIdentity,
    PairedObservation,
    Revision,
)


def registry_for_case(protocol, binding, seed):
    if (
        binding not in protocol.datasets
        or type(seed) is not int
        or seed not in protocol.seeds
    ):
        raise ValueError("case is not in protocol")
    smoke = protocol.profile.fedot_search_budget_seconds == 150
    baseline = smoke_registry() if smoke else load_quality_registry()
    if _digest(asdict(baseline)) != protocol.baseline_registry_hash:
        raise ValueError("baseline registry hash mismatch")
    if smoke:
        if (
            protocol.mode != "engineering"
            or binding.descriptor not in baseline.datasets
        ):
            raise ValueError("engineering requires exact smoke descriptors")
    elif binding.descriptor.source == SMOKE_IDENTITY:
        raise ValueError("research profile rejects smoke source")
    profile = protocol.profile
    return replace(
        baseline,
        identity=f"research-v1:{protocol.hash}:{binding.dataset_id}:{seed}",
        api=profile.api,
        preset=profile.preset,
        with_tuning=profile.with_tuning,
        timeout_seconds=profile.timeout_seconds,
        fedot_search_budget_seconds=profile.fedot_search_budget_seconds,
        watchdog_seconds=profile.watchdog_seconds,
        seed=seed,
        require_search_ran=profile.require_search_ran,
        n_jobs_per_job=profile.n_jobs_per_job,
        cpu_quota=profile.n_jobs_per_job * profile.max_parallel_pairs,
        datasets=(binding.descriptor,),
    )


def stock_control_revision(protocol, source):
    if source_fingerprint(source) != protocol.source_hash:
        raise ValueError("immutable source fingerprint differs from protocol")
    return Revision(
        study_id=protocol.study_id,
        proposal_id=None,
        revision_id="r0",
        protocol_hash=protocol.hash,
        source_hash=protocol.source_hash,
        patch_hash=hashlib.sha256(
            ("stock-control:" + protocol.source_hash).encode()
        ).hexdigest(),
        checkout_hash=protocol.source_hash,
        checkout=source,
        source_checkout=source,
        kind="stock_control",
        candidate=None,
    )


def _validate_revision(protocol, revision):
    if (
        revision.study_id != protocol.study_id
        or revision.protocol_hash != protocol.hash
        or revision.source_hash != protocol.source_hash
    ):
        raise ValueError("revision differs from protocol")
    if source_fingerprint(revision.source_checkout) != protocol.source_hash:
        raise ValueError("stock source fingerprint differs from protocol")
    if source_fingerprint(revision.checkout) != revision.checkout_hash:
        raise ValueError("revision checkout fingerprint mismatch")


def _identity(protocol, revision, binding, seed, side, stage):
    return ExperimentIdentity(
        kind="fedot",
        study_id=protocol.study_id,
        proposal_id=revision.proposal_id,
        revision_id=revision.revision_id,
        protocol_hash=protocol.hash,
        role=binding.role,
        dataset_id=binding.dataset_id,
        group_id=binding.group_id,
        split_digest=binding.split_digest,
        seed=seed,
        source_hash=protocol.source_hash,
        patch_hash=revision.patch_hash,
        checkout_hash=protocol.source_hash
        if side == "stock"
        else revision.checkout_hash,
        environment_hash=protocol.environment_hash,
        profile_hash=protocol.profile.hash,
        fidelity="smoke"
        if protocol.profile.fedot_search_budget_seconds == 150
        else "full",
        side=side,
        stage=stage,
        attempt=1,
    )


def _run_side(
    protocol,
    revision,
    binding,
    seed,
    side,
    stage,
    contract,
    ledger,
    store,
    queue_seconds,
):
    identity = _identity(protocol, revision, binding, seed, side, stage)
    registry = registry_for_case(protocol, binding, seed)
    checkout = revision.source_checkout if side == "stock" else revision.checkout
    if source_fingerprint(checkout) != identity.checkout_hash:
        raise ValueError("executed checkout fingerprint mismatch")
    ticket = ledger.reserve(
        identity,
        BudgetAmount(sides=1, worker_seconds=protocol.profile.watchdog_seconds),
    )
    paths = create_worker_artifact_plan(
        binding.descriptor.task_id,
        side,
        revision.proposal_id,
        identity.attempt,
        artifact_root=store.workspace / "attempts",
    )
    store.plan_side(
        identity, worker_paths=paths, ticket=ticket, queue_seconds=queue_seconds
    )
    ledger.start(ticket)
    # The native timeout starts here, after scheduler slot acquisition.
    outcome = run_quality_side(
        binding.descriptor,
        checkout=checkout,
        side=side,
        registry=registry,
        n_jobs=4,
        use_stock_cache=False,
        research_data_contract=contract,
        evaluation_identity=identity.to_dict(),
        artifact_root=store.workspace / "attempts",
        worker_paths=paths,
        proposal_id=revision.proposal_id,
        attempt=identity.attempt,
    )
    store.acknowledge_side(identity, outcome)
    receipt = store.record_side(identity, paths["worker_result_path"])
    if receipt.identity != identity:
        raise ValueError("store returned a receipt for another side")
    ledger.reconcile(ticket, receipt)
    return receipt


def _cases(protocol, role):
    cases = [
        (binding, seed)
        for binding in protocol.datasets
        if binding.role == role
        for seed in protocol.seeds
    ]
    if not cases:
        raise ValueError(f"no datasets for role: {role}")
    return cases


def evaluate_pairs(*, protocol, revision, role, scheduler, ledger, store):
    store.check_lineage()
    if role == "final":
        exposed = store.load_exposed()
        if (
            exposed is None
            or exposed.revision != revision
            or store.protocol.hash != protocol.hash
            or store.protocol.origin_path != protocol.origin_path
        ):
            raise ValueError("FINAL fold requires exact protocol and revision exposure")
    _validate_revision(protocol, revision)
    if (role == "calibration") != (revision.kind == "stock_control") or role not in {
        "calibration",
        "dev",
        "selection",
        "final",
    }:
        raise ValueError(
            "calibration requires r0; other pairs require a patch revision"
        )
    if scheduler.max_pairs > protocol.profile.max_parallel_pairs:
        raise ValueError("scheduler exceeds protocol pair cap")
    # Hash rank fixes a balanced order across the roster before any outcome.
    roster = _cases(protocol, role)
    ranked = sorted(
        roster, key=lambda case: _digest([protocol.hash, case[0].dataset_id, case[1]])
    )
    orders = {
        (binding.dataset_id, seed): (
            ("stock", "patch") if index % 2 == 0 else ("patch", "stock")
        )
        for index, (binding, seed) in enumerate(ranked)
    }
    contracts = {
        binding.dataset_id: prepare_data_contract(protocol, binding)
        for binding in protocol.datasets
        if binding.role == role
    }
    cases = [
        (
            binding,
            seed,
            contracts[binding.dataset_id],
            orders[binding.dataset_id, seed],
        )
        for binding, seed in roster
    ]
    submitted = time.monotonic()

    def run_one(case):
        binding, seed, contract, order = case
        queue_seconds = time.monotonic() - submitted
        sides = {}
        for side in order:
            sides[side] = _run_side(
                protocol,
                revision,
                binding,
                seed,
                side,
                role,
                contract,
                ledger,
                store,
                queue_seconds,
            )
        return PairedObservation(stock=sides["stock"], patch=sides["patch"])

    return tuple(scheduler.run_group(cases, run_one))


def profile_development(*, protocol, source, scheduler, ledger, store):
    store.check_lineage()
    revision = stock_control_revision(protocol, source)
    if scheduler.max_pairs > protocol.profile.max_parallel_pairs:
        raise ValueError("scheduler exceeds protocol pair cap")
    contracts = {
        binding.dataset_id: prepare_data_contract(protocol, binding)
        for binding in protocol.datasets
        if binding.role == "dev"
    }
    for binding in protocol.datasets:
        if binding.role == "dev":
            store.record_train_profile(
                train_profile(
                    binding, load_research_fold(contracts[binding.dataset_id])[1]
                )
            )

    def run_one(case):
        binding, seed = case
        return _run_side(
            protocol,
            revision,
            binding,
            seed,
            "stock",
            "profile_development",
            contracts[binding.dataset_id],
            ledger,
            store,
            time.monotonic() - submitted,
        )

    submitted = time.monotonic()
    scheduler.run_group(_cases(protocol, "dev"), run_one)
