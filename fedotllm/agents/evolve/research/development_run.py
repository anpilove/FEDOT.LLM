"""Prepare two revisions from calibrated DEV evidence and seal the study for selection."""

import json
from itertools import count

from fedotllm.agents.evolve.evaluation.quality_registry import job_spec
from fedotllm.agents.evolve.model_contract import build_model_contract
from fedotllm.agents.evolve.storage.run_budget import EvolveRunBudget

from . import agents, runner
from .analysis import assess_batch, assess_effects, calibrate_null, measurement_issue
from .budget import BudgetLedger, ProviderBudgetBridge, controller_lock
from .data import prepare_data_contract
from .evidence import EvidenceStore, export_dev_evidence
from .protocol import (
    BudgetAmount,
    ExperimentIdentity,
    STUDY_REVISIONS,
    _absolute_path,
    canonical_digest,
    load_protocol,
)


def normalize_papers(papers):
    """Accept unread references or explicitly supplied method excerpts, without fetching."""
    result = []
    fields = {"reference", "excerpt", "provenance", "applicability"}
    for item in papers:
        if isinstance(item, str) and item.strip():
            result.append({"reference": item, "access": "unread"})
        elif (
            isinstance(item, dict)
            and item.keys() == fields
            and all(
                isinstance(value, str) and value.strip() and len(value) <= 12000
                for value in item.values()
            )
        ):
            result.append(
                item
                | {
                    "access": "provided_excerpt",
                    "verification": "not_independently_fetched",
                    "source_digest": canonical_digest(item),
                }
            )
        else:
            raise ValueError(
                "method source requires reference, excerpt, provenance and applicability"
            )
    return result


def _check_plan(protocol, scheduler, *, autonomous=False):
    if not 1 <= scheduler.max_pairs <= protocol.profile.max_parallel_pairs:
        raise ValueError("scheduler exceeds the approved pair cap")
    limits = protocol.limits
    if limits.provider_attempt is None:
        raise ValueError("approved provider_attempt limits required")
    plan = protocol.plan(max_parallel_pairs=scheduler.max_pairs)
    protocol.check_scientific_roster(plan)
    sides = plan["physical_sides"]
    if not all(sides.values()):
        raise ValueError(
            "the study requires calibration, DEV, selection and FINAL datasets"
        )
    primary_groups = {
        b.group_id
        for b in protocol.datasets
        if b.role == "calibration" and b.purpose == "primary"
    }
    if (
        assess_effects(
            protocol.policy, (0.0,) * len(primary_groups), guards_cleared=True
        ).signal
        != "equivalent"
    ):
        raise ValueError(
            "calibration roster cannot establish equivalence under the approved policy"
        )
    total, final = limits.total, limits.reserved_final
    if (
        sides["final"] > final.sides
        or plan["side_count"] - sides["final"] > total.sides - final.sides
    ):
        raise ValueError(
            "study side budget cannot cover the required checks and FINAL reserve"
        )
    provider = plan["provider_budget"]
    minimum = provider[
        "minimum_autonomous_requests" if autonomous else "minimum_targeted_requests"
    ]
    per_attempt = limits.provider_attempt.max_cost_usd_micros
    required_cost = minimum * per_attempt if protocol.can_confirm else per_attempt
    if (
        provider["allowed_requests"] < minimum
        or provider["allowed_cost_usd_micros"] < required_cost
    ):
        raise ValueError(
            "provider budget cannot support the proposed two-revision study"
        )
    if protocol.can_confirm:
        required = plan["required_worker_budget_seconds"]
        if (
            required["nonfinal"] > total.worker_seconds - final.worker_seconds
            or required["final"] > final.worker_seconds
        ):
            raise ValueError(
                "worker budget cannot cover approved side deadlines and the FINAL reserve"
            )
    # The ledger holds the watchdog upper bound for every live worker.
    slots = plan["simultaneous_sides"]
    nonfinal_slots = max(count for stage, count in slots.items() if stage != "final")
    final_slots = slots["final"]
    watchdog = protocol.profile.watchdog_seconds
    if (
        nonfinal_slots * watchdog > total.worker_seconds - final.worker_seconds
        or final_slots * watchdog > final.worker_seconds
    ):
        raise ValueError("worker budget cannot reserve the scheduled concurrent sides")


def _require_dev_baseline(protocol, evidence):
    dev = {binding.dataset_id for binding in protocol.datasets if binding.role == "dev"}
    actual = {
        (r.identity.dataset_id, r.identity.seed) for r in evidence.baseline_results
    }
    if (
        actual != {(key, seed) for key in dev for seed in protocol.seeds}
        or {p.dataset_id for p in evidence.train_profile} != dev
    ):
        raise ValueError("incomplete DEV baseline or train profiles")
    for receipt in evidence.baseline_results:
        issue = measurement_issue(protocol, receipt)
        if issue is not None:
            raise ValueError(f"unverified DEV baseline measurement: {issue}")


def _build_portfolio(
    protocol, source, workspace, location, papers, run_args, client_factory
):
    store, ledger = run_args["store"], run_args["ledger"]
    allowed_test_nodes = agents.snapshot_test_nodes(source)
    before = export_dev_evidence(store, protocol)
    _require_dev_baseline(protocol, before)
    scout, verifier, fixer = client_factory()
    clients = {"scout": scout, "verifier": verifier, "fixer": fixer}
    model = build_model_contract(clients, required_model_name=protocol.model)
    if not model["ok"] or set(model["checked_stages"]) != set(clients):
        raise ValueError(
            "configured study clients required: " + "; ".join(model["diagnostics"])
        )
    stage, proposal_id, revision_id = "proposal", None, None
    attempts = count(1)

    def identity(_client):
        return ExperimentIdentity(
            kind="llm",
            study_id=protocol.study_id,
            proposal_id=proposal_id,
            revision_id=revision_id,
            protocol_hash=protocol.hash,
            role="dev",
            dataset_id=None,
            group_id=None,
            split_digest=None,
            seed=None,
            source_hash=protocol.source_hash,
            patch_hash=None,
            checkout_hash=None,
            environment_hash=protocol.environment_hash,
            profile_hash=protocol.profile.hash,
            fidelity="smoke" if protocol.profile.is_smoke else "full",
            side=None,
            stage=stage,
            attempt=next(attempts),
        )

    limits = protocol.limits
    cap = limits.provider_attempt
    bridge = ProviderBudgetBridge(
        clients.values(),
        ledger=ledger,
        upper=BudgetAmount(requests=1, usd_micros=cap.max_cost_usd_micros),
        max_output_tokens=cap.max_output_tokens,
        identity_factory=identity,
    )
    with (
        bridge,
        EvolveRunBudget(
            clients,
            max_queries=limits.total.requests - limits.reserved_final.requests,
            max_cost_usd=(limits.total.usd_micros - limits.reserved_final.usd_micros)
            / 1_000_000,
        ),
    ):
        file_path, line, related_files = location
        trace = []
        study_context = dict(
            profile=protocol.profile.to_dict(),
            task_classes=sorted({b.descriptor.problem for b in protocol.datasets}),
            metric_families=sorted({b.descriptor.metric for b in protocol.datasets}),
            total_budget=limits.total.to_dict(),
            final_reserve=limits.reserved_final.to_dict(),
        )
        if file_path is None:
            stage = "discovery"
            file_path, line, trace = agents.discover_site(
                scout,
                source,
                before,
                papers,
                min(4, limits.total.requests - limits.reserved_final.requests - 5),
                work_kind=protocol.work_kind,
                study_context=study_context,
            )
        source_context = agents.collect_source_context(
            source, file_path, line=line, related_files=related_files
        )
        provenance = dict(
            mode="search" if trace else "reproduction",
            work_kind=protocol.work_kind,
            study_context=study_context,
            file_path=file_path,
            line=line,
            navigation=trace,
            papers=papers,
            evidence_digest=before.hash,
        )
        (workspace / "scout.json").write_text(json.dumps(provenance, indent=2))
        stage = "proposal"
        scientific = protocol.can_confirm and protocol.schema_version >= 2
        proposal = agents.propose_research(
            inference=scout,
            source_context=source_context,
            evidence=before,
            discovery=provenance,
            scientific=scientific,
        )
        store.record_proposal(proposal)
        proposal_id = proposal.proposal_id
        evidence = export_dev_evidence(store, protocol)
        diagnosis = None
        for revision_id in STUDY_REVISIONS:
            stage = "build_revision"
            revision = agents.build_revision(
                source=source,
                workspace=workspace,
                proposal=proposal,
                revision_id=revision_id,
                inference=fixer,
                evidence=evidence,
                diagnosis=diagnosis,
                work_kind=protocol.work_kind,
                _allowed_test_nodes=allowed_test_nodes,
            )
            store.record_revision(revision)
            runner.evaluate_pairs(**run_args, revision=revision, role="dev")
            evidence = export_dev_evidence(store, protocol, revision_id=revision_id)
            if assess_batch(protocol, evidence.observations).signal == "invalid":
                expected = sum(
                    binding.role == "dev" for binding in protocol.datasets
                ) * len(protocol.seeds)
                if (
                    protocol.schema_version == 1
                    or len(evidence.observations) != expected
                ):
                    store.record_dev_outcome(revision_id)
                    raise ValueError("invalid or incomplete DEV matrix")
            stage = "analyze_dev"
            diagnosis = agents.analyze_dev(
                inference=verifier if scientific else scout,
                proposal=proposal,
                evidence=evidence,
                revision=revision if scientific else None,
            )
            store.record_dev_outcome(revision_id, diagnosis=diagnosis)
    return store.seal_dev_memory()


def prepare_study(
    protocol,
    source,
    workspace,
    control_root,
    *,
    file_path=None,
    line=None,
    papers=(),
    related_files=(),
    scheduler,
    client_factory,
) -> str:
    """Return the sealed DEV digest; fresh workspace and ledger prevent replay after interruption."""
    if protocol.origin_path is None or load_protocol(protocol.origin_path) != protocol:
        raise ValueError("development requires the original approved protocol")
    source = _absolute_path(source, "source")
    workspace = _absolute_path(workspace, "workspace")
    control_root = _absolute_path(control_root, "control_root")
    if (
        workspace.is_relative_to(source)
        or source.is_relative_to(workspace)
        or (control_root / "ledger").is_relative_to(source)
        or control_root.is_relative_to(workspace)
        or workspace.is_relative_to(control_root / "ledger")
    ):
        raise ValueError(
            "immutable source, workspace and control files must be separate"
        )
    with controller_lock(control_root):
        if workspace.exists() and (not workspace.is_dir() or any(workspace.iterdir())):
            raise ValueError(
                "development requires a new empty workspace; cannot replay partial work"
            )
        _check_plan(protocol, scheduler, autonomous=file_path is None)
        control = runner.stock_control_revision(protocol, source)
        if (file_path is None) != (line is None):
            raise ValueError("--file and --line must be supplied together")
        # Reject invalid reproduction input before any worker or provider spending.
        # The context is opened again after DEV so the proposal binds current bytes.
        if file_path is not None:
            agents.collect_source_context(
                source, file_path, line=line, related_files=related_files
            )
        else:
            for related in related_files:
                agents.collect_source_context(source, related, line=1)
        papers = normalize_papers(papers)
        ledger = BudgetLedger(control_root / "ledger", protocol)
        if ledger.snapshot()["tickets"]:
            raise ValueError("development requires an unused budget ledger")
        store = EvidenceStore(workspace, protocol, control_root=control_root)
        store.check_lineage()
        for binding in protocol.datasets:
            registry = runner.registry_for_case(protocol, binding, protocol.seeds[0])
            job_spec(binding.descriptor, registry=registry)
            if binding.role != "final":
                prepare_data_contract(protocol, binding)
        args = dict(protocol=protocol, scheduler=scheduler, ledger=ledger, store=store)
        try:
            runner.evaluate_pairs(**args, revision=control, role="calibration")
            calibrate_null(protocol, store.load_pairs("calibration", "r0"))
            runner.profile_development(**args, source=source)
            return _build_portfolio(
                protocol,
                source,
                workspace,
                (file_path, line, related_files),
                papers,
                args,
                client_factory,
            )
        except BaseException as error:
            # A failed scheduler group can return while other workers are still
            # inside the ledger. Drain them before releasing the controller lock.
            scheduler.fail_closed(error)
            scheduler.shutdown()
            raise
