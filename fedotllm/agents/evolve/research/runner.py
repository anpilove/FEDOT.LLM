"""Native side orchestration; persisted artifact authentication belongs to EvidenceStore."""

from __future__ import annotations

import ast
import hashlib
import time
from dataclasses import asdict, replace
from difflib import SequenceMatcher

from fedotllm.agents.evolve.evaluation.fedot_quality import (
    create_worker_artifact_plan,
    run_quality_side,
)
from fedotllm.agents.evolve.evaluation.python_line_trace import executable_body_lines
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
    Receipt,
    Revision,
)


def registry_for_case(protocol, binding, seed):
    if (
        binding not in protocol.datasets
        or type(seed) is not int
        or seed not in protocol.seeds
    ):
        raise ValueError("case is not in protocol")
    smoke = protocol.profile.is_smoke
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
    # Upstream uses its own scheduler and tuner with the same external deadlines.
    # The default isolated registry requires a separate, compatible FEDOT source.
    native_options = {}
    if profile.native_policy == "upstream":
        native_options = dict(
            candidate_dispatcher="golem-joblib-v1",
            tuning_evaluation_policy="legacy",
            fedot_timeout_policy="legacy",
            max_pipeline_evaluation_policy="per-candidate-evaluation-v1",
        )
    return replace(
        baseline,
        identity=f"research-v{protocol.schema_version}:{protocol.hash}:{binding.dataset_id}:{seed}",
        api=profile.api,
        preset=profile.preset,
        with_tuning=profile.with_tuning,
        timeout_seconds=profile.timeout_seconds,
        fedot_search_budget_seconds=profile.fedot_search_budget_seconds,
        watchdog_seconds=profile.watchdog_seconds,
        final_fit_reserve_seconds=(
            baseline.final_fit_reserve_seconds
            if profile.final_fit_reserve_seconds is None
            else profile.final_fit_reserve_seconds
        ),
        seed=seed,
        require_search_ran=profile.require_search_ran,
        n_jobs_per_job=profile.n_jobs_per_job,
        cpu_quota=profile.n_jobs_per_job * profile.max_parallel_pairs,
        datasets=(binding.descriptor,),
        **native_options,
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
        fidelity="smoke" if protocol.profile.is_smoke else "full",
        side=side,
        stage=stage,
        attempt=1,
    )


def revision_trace_targets(revision, side):
    """Freeze changed statement lines from the registered runtime source bytes."""
    targets = {}
    declarations = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
    for filename in sorted({edit.file_path for edit in revision.candidate.edits}):
        if not filename.endswith(".py"):
            continue
        before = (revision.source_checkout / filename).read_text(encoding="utf-8")
        after = (revision.checkout / filename).read_text(encoding="utf-8")
        text = before if side == "stock" else after
        executable = executable_body_lines(text, filename)
        excluded = set()
        for node in ast.walk(ast.parse(text, filename=filename)):
            if isinstance(node, declarations):
                first = min(
                    [node.lineno, *(item.lineno for item in node.decorator_list)]
                )
                excluded.update(range(first, max(node.lineno + 1, node.body[0].lineno)))
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                excluded.update(range(node.lineno, node.end_lineno + 1))
        change = SequenceMatcher(
            a=before.splitlines(), b=after.splitlines(), autojunk=False
        )
        lines = []
        for (
            tag,
            first_before,
            end_before,
            first_after,
            end_after,
        ) in change.get_opcodes():
            if tag == "equal":
                continue
            start, end = (
                (first_before, end_before)
                if side == "stock"
                else (first_after, end_after)
            )
            lines.extend(
                number + 1
                for number in range(start, end)
                if number + 1 in executable and number + 1 not in excluded
            )
        targets[filename] = lines
    return targets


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
    recovered,
):
    identity = _identity(protocol, revision, binding, seed, side, stage)
    saved = recovered.get(identity.hash)
    if isinstance(saved, Receipt):
        return saved
    registry = registry_for_case(protocol, binding, seed)
    checkout = revision.source_checkout if side == "stock" else revision.checkout
    if source_fingerprint(checkout) != identity.checkout_hash:
        raise ValueError("executed checkout fingerprint mismatch")
    ticket = ledger.reserve(
        identity,
        BudgetAmount(sides=1, worker_seconds=protocol.profile.watchdog_seconds),
    )
    if saved is None:
        paths = create_worker_artifact_plan(
            binding.descriptor.task_id,
            side,
            revision.proposal_id,
            identity.attempt,
            artifact_root=store.workspace / "attempts",
        )
    else:
        paths, queue_seconds = saved["paths"], saved["queue_seconds"]
    trace_targets = store.plan_side(
        identity, worker_paths=paths, ticket=ticket, queue_seconds=queue_seconds
    )
    ledger.start(ticket)
    # The native timeout starts here, after scheduler slot acquisition.
    trace = {} if trace_targets is None else {"native_trace_targets": trace_targets}
    outcome = run_quality_side(
        binding.descriptor,
        checkout=checkout,
        side=side,
        registry=registry,
        n_jobs=protocol.profile.n_jobs_per_job,
        use_stock_cache=False,
        research_data_contract=contract,
        evaluation_identity=identity.to_dict(),
        artifact_root=store.workspace / "attempts",
        worker_paths=paths,
        proposal_id=revision.proposal_id,
        attempt=identity.attempt,
        **trace,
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


def evaluate_pairs(
    *, protocol, revision, role, scheduler, ledger, store, recovered=None
):
    protocol.check_scientific_roster()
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
    if recovered is None:
        recovered = store.recover_worker_accounting(ledger)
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
    complete, pending = {}, []
    for binding, seed in roster:
        sides = [
            recovered.get(_identity(protocol, revision, binding, seed, side, role).hash)
            for side in ("stock", "patch")
        ]
        if all(isinstance(side, Receipt) for side in sides):
            complete[binding.dataset_id, seed] = PairedObservation(*sides)
        else:
            pending.append((binding, seed))
    contracts = {
        binding.dataset_id: prepare_data_contract(protocol, binding)
        for binding in dict.fromkeys(binding for binding, _ in pending)
    }
    cases = [
        (binding, seed, contracts[binding.dataset_id], orders[binding.dataset_id, seed])
        for binding, seed in pending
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
                recovered,
            )
        return PairedObservation(stock=sides["stock"], patch=sides["patch"])

    if cases:
        complete.update(
            ((pair.stock.identity.dataset_id, pair.stock.identity.seed), pair)
            for pair in scheduler.run_group(cases, run_one)
        )
    return tuple(complete[binding.dataset_id, seed] for binding, seed in roster)


def profile_development(*, protocol, source, scheduler, ledger, store, recovered=None):
    protocol.check_scientific_roster()
    store.check_lineage()
    revision = stock_control_revision(protocol, source)
    if scheduler.max_pairs > protocol.profile.max_parallel_pairs:
        raise ValueError("scheduler exceeds protocol pair cap")
    if recovered is None:
        recovered = store.recover_worker_accounting(ledger)
    contracts = {
        binding.dataset_id: prepare_data_contract(protocol, binding)
        for binding in protocol.datasets
        if binding.role == "dev"
    }
    saved_profiles = store.checked_train_profile()
    for binding in protocol.datasets:
        if binding.role == "dev" and binding.dataset_id not in saved_profiles:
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
            recovered,
        )

    pending = [
        (binding, seed)
        for binding, seed in _cases(protocol, "dev")
        if not isinstance(
            recovered.get(
                _identity(
                    protocol, revision, binding, seed, "stock", "profile_development"
                ).hash
            ),
            Receipt,
        )
    ]
    if pending:
        submitted = time.monotonic()
        scheduler.run_group(pending, run_one)
