"""Prepare or resume a calibrated DEV portfolio and seal it for selection."""

from itertools import count
from pathlib import Path

from fedotllm.agents.evolve.evaluation.quality_registry import job_spec
from fedotllm.agents.evolve.model_contract import build_model_contract
from fedotllm.agents.evolve.agents.failures import AgentModelFailure
from fedotllm.llm import EmptyLLMResponse
from pydantic import ValidationError

from . import agents, runner
from .analysis import assess_batch, assess_effects, calibrate_null, measurement_issue
from .budget import (
    ProviderBudgetExceeded,
    BudgetLedger,
    ProviderBudgetBridge,
    controller_lock,
    write_json_atomic,
)
from .data import prepare_data_contract
from .evidence import EvidenceStore, export_dev_evidence
from .runtime import runtime_description
from .protocol import (
    BudgetAmount,
    ExperimentIdentity,
    InvalidDiagnosis,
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
        raise ValueError("provider budget cannot support the approved portfolio")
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


def _model_bridge(protocol, ledger, client_factory):
    scout, verifier, fixer = client_factory()
    clients = {"scout": scout, "verifier": verifier, "fixer": fixer}
    model = build_model_contract(clients, required_model_name=protocol.model)
    if not model["ok"] or set(model["checked_stages"]) != set(clients):
        raise ValueError(
            "configured study clients required: " + "; ".join(model["diagnostics"])
        )
    scope = None
    attempts = count(1)

    def set_scope(
        stage, slot, *, proposal_id=None, revision_id=None, local_attempt=None
    ):
        nonlocal scope, attempts
        scope = stage, slot, proposal_id, revision_id, local_attempt
        attempts = count(1)

    def identity(_client):
        stage, slot, proposal_id, revision_id, local_attempt = scope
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
            stage=f"{stage}:{slot}:{local_attempt or 0}",
            attempt=next(attempts),
        )

    cap = protocol.limits.provider_attempt
    bridge = ProviderBudgetBridge(
        clients.values(),
        ledger=ledger,
        upper=BudgetAmount(requests=1, usd_micros=cap.max_cost_usd_micros),
        max_output_tokens=cap.max_output_tokens,
        identity_factory=identity,
    )
    configs = {
        stage: bridge.effective_config(client) for stage, client in clients.items()
    }
    return clients, bridge, set_scope, configs


def _scout_proposal(protocol, source, location, papers, store, scout, set_scope, slot):
    before = export_dev_evidence(store, protocol)
    file_path, line, related_files = location
    trace = []
    limits = protocol.limits
    study_context = dict(
        profile=protocol.profile.to_dict(),
        task_classes=sorted({b.descriptor.problem for b in protocol.datasets}),
        metric_families=sorted({b.descriptor.metric for b in protocol.datasets}),
        total_budget=limits.total.to_dict(),
        final_reserve=limits.reserved_final.to_dict(),
    )
    if protocol.portfolio:
        study_context["proposal_slot"] = slot
        study_context["prior_dev"] = store.prior_dev_history()
    if file_path is None:
        stage = "discovery"
        set_scope(stage, slot)
        provider_plan = protocol.plan()["provider_budget"]
        navigation_turns = min(
            4,
            1
            + provider_plan["allowed_requests"]
            - provider_plan["minimum_autonomous_requests"],
        )
        file_path, line, trace = agents.discover_site(
            scout,
            source,
            before,
            papers,
            navigation_turns,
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
    provenance_name = f"scout-{slot}.json" if protocol.portfolio else "scout.json"
    write_json_atomic(store.workspace / provenance_name, provenance)
    set_scope("proposal", slot)
    return agents.propose_research(
        inference=scout,
        source_context=source_context,
        evidence=before,
        discovery=provenance,
        scientific=protocol.can_confirm and protocol.schema_version >= 2,
        revision_limit=protocol.portfolio_limits.revisions_per_proposal,
    )


def _advance_proposal(
    protocol, source, proposal, slot, run_args, clients, set_scope, test_nodes
):
    store = run_args["store"]
    evidence = export_dev_evidence(store, protocol, proposal_id=proposal.proposal_id)
    scientific = protocol.can_confirm and protocol.schema_version >= 2
    parent = diagnosis = None
    for revision_id in protocol.portfolio_limits.revisions(slot):
        revision = store.saved_revision(revision_id)
        known = store.dev_outcome(revision_id)
        if known is not None:
            if known["diagnosis"] is None:
                return known.get("issue", "invalid_dev_measurement")
            evidence, diagnosis = store.load_diagnosed_evidence(revision_id)
            parent = revision
            continue
        if revision is None:

            def model_scope(attempt):
                set_scope(
                    "build_revision",
                    slot,
                    proposal_id=proposal.proposal_id,
                    revision_id=revision_id,
                    local_attempt=attempt,
                )

            revision = agents.build_revision(
                source=source,
                workspace=store.workspace,
                proposal=proposal,
                revision_id=revision_id,
                inference=clients["fixer"],
                evidence=evidence,
                diagnosis=diagnosis,
                work_kind=protocol.work_kind,
                parent_revision=parent,
                _allowed_test_nodes=test_nodes,
                store=store,
                model_scope=model_scope,
            )
            store.record_revision(revision)

        runner.evaluate_pairs(**run_args, revision=revision, role="dev")
        evidence = export_dev_evidence(store, protocol, revision_id=revision_id)
        if assess_batch(protocol, evidence.observations).signal == "invalid":
            expected = sum(b.role == "dev" for b in protocol.datasets) * len(
                protocol.seeds
            )
            if protocol.schema_version == 1 or len(evidence.observations) != expected:
                if protocol.portfolio is None:
                    store.record_dev_outcome(revision_id)
                    raise ValueError("invalid or incomplete DEV matrix")
            if protocol.portfolio:
                issues = {
                    issue
                    for pair in evidence.observations
                    for issue in (
                        measurement_issue(protocol, pair.stock),
                        measurement_issue(
                            protocol, pair.patch, matched_stock=pair.stock
                        ),
                    )
                }
                issue = next(
                    (
                        name
                        for name in ("infrastructure_failure", "implementation_failure")
                        if name in issues
                    ),
                    "invalid_dev_measurement",
                )
                store.record_dev_outcome(revision_id, issue=issue)
                return issue
        set_scope(
            "analyze_dev",
            slot,
            proposal_id=proposal.proposal_id,
            revision_id=revision_id,
        )
        try:
            diagnosis = agents.analyze_dev(
                inference=clients["verifier" if scientific else "scout"],
                proposal=proposal,
                evidence=evidence,
                revision=revision if scientific else None,
            )
            store.record_dev_outcome(revision_id, diagnosis=diagnosis)
        except (EmptyLLMResponse, ValidationError, InvalidDiagnosis):
            store.record_dev_outcome(revision_id, issue="invalid_diagnosis")
            return "invalid_diagnosis"
        except ProviderBudgetExceeded:
            if protocol.portfolio:
                store.record_dev_outcome(revision_id, issue="budget_exhausted")
            raise
        parent = revision
    return "revision_cap_reached"


def _build_portfolio(
    protocol, source, location, papers, run_args, clients, set_scope, test_nodes
):
    store, ledger = run_args["store"], run_args["ledger"]
    _require_dev_baseline(protocol, export_dev_evidence(store, protocol))
    exhausted = False
    for slot in range(1, protocol.portfolio_limits.proposals + 1):
        stopped = store.branch_stop(slot)
        if stopped is not None:
            exhausted |= stopped == "budget_exhausted"
            continue
        if exhausted:
            store.record_branch_stop(slot, "budget_exhausted")
            continue
        try:
            proposal = store.load_proposal(slot=slot)
            if proposal is None:
                proposal = _scout_proposal(
                    protocol,
                    source,
                    location,
                    papers,
                    store,
                    clients["scout"],
                    set_scope,
                    slot,
                )
                store.record_proposal(proposal, slot=slot)
            reason = _advance_proposal(
                protocol,
                source,
                proposal,
                slot,
                run_args,
                clients,
                set_scope,
                test_nodes,
            )
        except (agents.InvalidHypothesis, EmptyLLMResponse, ValidationError):
            if protocol.portfolio is None:
                raise
            reason = "invalid_hypothesis"
        except agents.RejectedRevision:
            if protocol.portfolio is None:
                raise
            reason = "rejected_revision"
        except (AgentModelFailure, ProviderBudgetExceeded) as error:
            if protocol.portfolio is None:
                raise
            if isinstance(error, ProviderBudgetExceeded) or isinstance(
                error.__cause__, ProviderBudgetExceeded
            ):
                exhausted = True
                reason = "budget_exhausted"
            elif isinstance(error, AgentModelFailure) and not error.infrastructure:
                reason = "invalid_hypothesis"
            else:
                raise
        if protocol.portfolio:
            store.record_branch_stop(slot, reason)
    ledger.seal_provider()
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
    """Start or resume the same DEV study under its original immutable inputs."""
    if protocol.origin_path is None or load_protocol(protocol.origin_path) != protocol:
        raise ValueError("development requires the original approved protocol")
    source = _absolute_path(source, "source")
    workspace = _absolute_path(workspace, "workspace")
    control_root = _absolute_path(control_root, "control_root")
    if any(
        a.is_relative_to(b) or b.is_relative_to(a)
        for a, b in (
            (workspace, source),
            (workspace, control_root),
            (source, control_root),
        )
    ):
        raise ValueError(
            "immutable source, workspace and control files must be separate"
        )
    with controller_lock(control_root):
        _check_plan(protocol, scheduler, autonomous=file_path is None)
        control = runner.stock_control_revision(protocol, source)
        if (file_path is None) != (line is None):
            raise ValueError("--file and --line must be supplied together")
        related_files = tuple(str(path) for path in related_files)
        file_path = str(file_path) if file_path is not None else None
        if file_path is not None:
            agents.collect_source_context(
                source, file_path, line=line, related_files=related_files
            )
        else:
            for related in related_files:
                agents.collect_source_context(source, related, line=1)
        papers = normalize_papers(papers)
        runtime_hash = canonical_digest(runtime_description())
        if (
            protocol.schema_version >= 2
            and not protocol.profile.is_smoke
            and (runtime_hash != protocol.environment_hash)
        ):
            raise ValueError("native worker environment mismatch before spending")
        inputs = {
            "workspace": str(workspace),
            "control_root": str(control_root),
            "protocol_path": str(protocol.origin_path),
            "protocol_hash": protocol.hash,
            "source": str(source),
            "source_hash": control.source_hash,
            "runtime_hash": runtime_hash,
            "file_path": file_path,
            "line": line,
            "related_files": list(related_files),
            "papers": papers,
            "max_parallel_pairs": scheduler.max_pairs,
        }
        ledger_root = control_root / "ledger"
        workspace_exists = workspace.exists()
        if workspace_exists and not workspace.is_dir():
            raise ValueError("workspace must be a directory")
        files = (
            {item.name for item in workspace.iterdir()} if workspace_exists else set()
        )
        evidence_files = {"research-evidence.json", "research-evidence.lock"}
        if files and not (files & evidence_files):
            raise ValueError("workspace contains unowned prior state")
        store = (
            EvidenceStore(workspace, protocol, control_root=control_root)
            if files & evidence_files
            else None
        )
        stored = store.study_binding() if store else None
        if stored is not None and not (ledger_root / "state.json").is_file():
            raise ValueError("bound workspace lost its budget ledger")
        if stored is None and files - evidence_files:
            raise ValueError("workspace contains prior state without a study binding")
        ledger = BudgetLedger(ledger_root, protocol)
        budget = ledger.snapshot()
        bound = budget.get("study_binding")
        if bound is None and budget["tickets"]:
            raise ValueError("ledger has paid state without a study binding")
        if stored is None and budget["tickets"]:
            raise ValueError("paid ledger lost its matching workspace binding")
        if stored is not None and stored["inputs"] != bound:
            raise ValueError("workspace and ledger study bindings conflict")
        if bound is not None and bound != inputs | {
            name: bound.get(name) for name in ("models", "test_allowlist_hash")
        }:
            raise ValueError("ledger workspace or study input binding differs")

        ledger.check_provider_recovery()
        if store is not None:
            store.check_lineage()
            seal = store.sealed_dev_digest()
            if seal is not None:
                if not bound or not budget.get("provider_sealed"):
                    raise ValueError("sealed workspace lacks its durable provider seal")
                store.recover_worker_accounting(ledger)
                return seal
            if store.terminal_dev_issue() is not None:
                # A crash may leave the terminal outcome saved before either seal.
                store.check_revision_recovery()
                store.recover_worker_accounting(ledger)
                ledger.seal_provider()
                return store.seal_dev_memory()
        for binding in protocol.datasets:
            registry = runner.registry_for_case(protocol, binding, protocol.seeds[0])
            job_spec(binding.descriptor, registry=registry)
            prepare_data_contract(
                protocol, binding, validate_fold=binding.role != "final"
            )

        clients, bridge, set_scope, configs = _model_bridge(
            protocol, ledger, client_factory
        )
        test_nodes = (
            sorted(agents.snapshot_test_nodes(source))
            if stored is None
            else stored["test_nodes"]
        )
        inputs["models"] = configs
        inputs["test_allowlist_hash"] = canonical_digest(test_nodes)
        ledger.bind_study(inputs)
        if store is None:
            store = EvidenceStore(workspace, protocol, control_root=control_root)
        test_nodes = store.bind_study(
            inputs,
            test_nodes=test_nodes,
        )
        store.check_lineage()
        store.check_revision_recovery()
        recovered = store.recover_worker_accounting(ledger)
        args = dict(
            protocol=protocol,
            scheduler=scheduler,
            ledger=ledger,
            store=store,
            recovered=recovered,
        )
        try:
            with bridge:
                runner.evaluate_pairs(**args, revision=control, role="calibration")
                calibrate_null(protocol, store.load_pairs("calibration", "r0"))
                runner.profile_development(**args, source=source)
                return _build_portfolio(
                    protocol,
                    source,
                    (file_path, line, related_files),
                    papers,
                    args,
                    clients,
                    set_scope,
                    test_nodes,
                )
        except BaseException as error:
            # Threads may still own tickets when a scheduler group fails.
            scheduler.fail_closed(error)
            scheduler.shutdown()
            raise


def resume_study(
    protocol, workspace, control_root, *, scheduler, client_factory
) -> str:
    """Reopen DEV with its persisted reproduction inputs, including any literature."""
    workspace = _absolute_path(workspace, "workspace")
    control_root = _absolute_path(control_root, "control_root")
    ledger_root = control_root / "ledger"
    if not (ledger_root / "state.json").is_file():
        raise ValueError("no bound development ledger to resume")
    with controller_lock(control_root):
        inputs = BudgetLedger(ledger_root, protocol).snapshot().get("study_binding")
        if not inputs or inputs["workspace"] != str(workspace):
            raise ValueError("ledger has no matching workspace binding")
    papers = [
        row["reference"]
        if row["access"] == "unread"
        else {
            key: row[key]
            for key in ("reference", "excerpt", "provenance", "applicability")
        }
        for row in inputs["papers"]
    ]
    return prepare_study(
        protocol,
        Path(inputs["source"]),
        workspace,
        control_root,
        file_path=inputs["file_path"],
        line=inputs["line"],
        related_files=inputs["related_files"],
        papers=papers,
        scheduler=scheduler,
        client_factory=client_factory,
    )
