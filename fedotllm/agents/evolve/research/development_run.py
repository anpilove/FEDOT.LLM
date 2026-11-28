"""Prepare or resume a calibrated DEV portfolio and seal it for selection."""

from itertools import count
from pathlib import Path

from fedotllm.agents.evolve.controller.release import controller_version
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
    require_resume_origin,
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
    preliminary = protocol.preliminary_for_slot(slot)
    if preliminary is not None:
        agents.PreliminaryHypothesisResponse.model_validate(preliminary["hypothesis"])
        opened = preliminary["source_context"]["opened_site"]
        if file_path is not None and (file_path, line) != (
            opened["file_path"],
            opened["line"],
        ):
            raise ValueError(
                "manual location differs from selected preliminary hypothesis"
            )
        file_path, line = opened["file_path"], opened["line"]
        related_files = [
            site["file_path"] for site in preliminary["source_context"]["related_sites"]
        ]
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
        mode="preliminary"
        if preliminary is not None
        else "search"
        if trace
        else "reproduction",
        work_kind=protocol.work_kind,
        study_context=study_context,
        file_path=file_path,
        line=line,
        navigation=trace,
        papers=papers,
        evidence_digest=before.hash,
    )
    if preliminary is not None:
        if json_context := preliminary.get("source_context"):
            import json

            if json.loads(source_context) != json_context:
                raise ValueError("selected preliminary source context changed")
        provenance["preliminary_hypothesis"] = preliminary["hypothesis"]
        provenance["preliminary_asset_sha256"] = protocol.preliminary_hypotheses.sha256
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
    client_preset=None,
    controller_hash=None,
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
    if controller_hash is None:
        controller_hash = controller_version()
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
            "client_preset": client_preset,
            "controller_sha256": controller_hash,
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
    protocol,
    workspace,
    control_root,
    *,
    scheduler,
    client_factory,
    controller_hash=None,
) -> str:
    """Reopen DEV with its persisted reproduction inputs, including any literature."""
    workspace = _absolute_path(workspace, "workspace")
    control_root = _absolute_path(control_root, "control_root")
    ledger_root = control_root / "ledger"
    if not (ledger_root / "state.json").is_file():
        raise ValueError("no bound development ledger to resume")
    inputs = BudgetLedger.read_snapshot(ledger_root, protocol).get("study_binding")
    if not inputs or inputs["workspace"] != str(workspace):
        raise ValueError("ledger has no matching workspace binding")
    if controller_hash is None:
        controller_hash = controller_version()
    require_resume_origin(inputs, controller_hash)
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
        client_preset=inputs["client_preset"],
        controller_hash=controller_hash,
    )


def discover_hypotheses(
    *,
    source,
    workspace,
    inference,
    count=5,
    max_queries=35,
    max_cost_usd=5,
    memory_root=None,
    resume=False,
    scope="quality",
    papers=(),
    max_output_tokens=8000,
    max_attempt_cost_usd=0.25,
):
    """Discover before datasets; resume the same durable provider work and budget."""
    import json
    import math
    import os
    from decimal import Decimal, ROUND_CEILING
    from contextlib import ExitStack
    from ..execution.checkout import source_fingerprint
    from ..storage.hypothesis import HypothesisMemory
    from .protocol import DiscoveryProtocol, BudgetLimits, ProviderAttemptLimits

    if (
        type(count) is not int
        or not 1 <= count <= 20
        or scope not in {"quality", "broad"}
    ):
        raise ValueError("bounded hypothesis count and discovery scope required")
    if scope == "broad" and memory_root is None:
        # Match the public CLI: broad discovery always shares novelty history.
        memory_root = Path(workspace).absolute().parent / "hypothesis-memory"
    calls_per_idea = (4 if scope == "broad" else 2) + (
        1 if memory_root is not None else 0
    )
    minimum_queries = calls_per_idea * count
    if type(max_queries) is not int or max_queries < minimum_queries:
        raise ValueError(
            "budget must fund navigation, proposal and required memory review"
        )
    for value in (max_cost_usd, max_attempt_cost_usd):
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError("positive finite provider cost limits required")
    if type(max_output_tokens) is not int or max_output_tokens <= 0:
        raise ValueError("positive provider output token limit required")
    source = _absolute_path(Path(source).absolute(), "source")
    workspace = _absolute_path(Path(workspace).absolute(), "workspace")
    if (
        not (source / "fedot").is_dir()
        or workspace.is_relative_to(source)
        or source.is_relative_to(workspace)
    ):
        raise ValueError("discovery workspace must be separate from FEDOT source")
    if memory_root is not None:
        memory_root = _absolute_path(Path(memory_root).absolute(), "memory_root")
        if any(
            a.is_relative_to(b) or b.is_relative_to(a)
            for a, b in ((memory_root, source), (memory_root, workspace))
        ):
            raise ValueError(
                "shared hypothesis memory must be separate from source and run workspace"
            )
    papers = normalize_papers(papers)
    client = agents._client(inference, "scout")
    original_params = dict(client.completion_params)
    client.completion_params["max_tokens"] = max_output_tokens
    client.completion_params["num_retries"] = 0
    attempt_number, query_numbers = 1, iter(())
    protocol = None

    def identity(_):
        return ExperimentIdentity(
            kind="llm",
            study_id=protocol.study_id,
            proposal_id=None,
            revision_id=None,
            protocol_hash=protocol.hash,
            role=None,
            dataset_id=None,
            group_id=None,
            split_digest=None,
            seed=None,
            source_hash=protocol.source_hash,
            patch_hash=None,
            checkout_hash=None,
            environment_hash=protocol.environment_hash,
            profile_hash=protocol.model_config_hash,
            fidelity="discovery",
            side=None,
            stage=f"discover:{attempt_number}",
            attempt=next(query_numbers),
        )

    def micros(value):
        return int(
            (Decimal(str(value)) * 1000000).to_integral_value(rounding=ROUND_CEILING)
        )

    bridge = ProviderBudgetBridge(
        [client],
        ledger=None,
        upper=BudgetAmount(requests=1, usd_micros=micros(max_attempt_cost_usd)),
        max_output_tokens=max_output_tokens,
        identity_factory=identity,
    )
    audit_name = "EVOLVE_AGENT_LLM_AUDIT"
    previous_audit = os.environ.get(audit_name)
    try:
        source_hash = source_fingerprint(source)
        binding = dict(
            source=str(source),
            workspace=str(workspace),
            memory_root=str(memory_root) if memory_root else None,
            count=count,
            max_queries=max_queries,
            max_cost_usd_micros=micros(max_cost_usd),
            scope=scope,
            papers=papers,
            max_output_tokens=max_output_tokens,
            max_attempt_cost_usd_micros=micros(max_attempt_cost_usd),
        )
        protocol = DiscoveryProtocol(
            study_id="discovery-" + canonical_digest(str(workspace))[:16],
            source_hash=source_hash,
            environment_hash=canonical_digest(runtime_description()),
            model_config_hash=bridge.effective_config(client),
            controller_hash=controller_version(),
            limits=BudgetLimits(
                total=BudgetAmount(
                    requests=max_queries, usd_micros=micros(max_cost_usd)
                ),
                reserved_final=BudgetAmount(),
                provider_attempt=ProviderAttemptLimits(
                    max_output_tokens, micros(max_attempt_cost_usd)
                ),
            ),
            binding=binding,
        )
        ownership = {
            "schema": "code-first-discovery-v2",
            "status": "not_measured",
            "datasets_selected": False,
            "protocol": protocol.to_dict(),
            "protocol_hash": protocol.hash,
        }
        if resume:
            if not (workspace / "discovery.json").is_file():
                raise ValueError(
                    "resumable discovery binding missing; old pre-ledger runs cannot be replayed"
                )
            if json.loads((workspace / "discovery.json").read_text()) != ownership:
                raise ValueError(
                    "discovery resume binding differs from original inputs/model/source/budget"
                )
        else:
            workspace.mkdir(mode=0o700, exist_ok=False)
            write_json_atomic(workspace / "discovery.json", ownership)
        with controller_lock(workspace), ExitStack() as locks:
            ledger = BudgetLedger(workspace / "ledger", protocol)
            bridge.ledger = ledger
            ledger.check_provider_recovery()
            memory = HypothesisMemory(memory_root) if memory_root is not None else None
            if memory is not None:
                # One Scout may judge and publish novelty against this memory at a time.
                locks.enter_context(
                    controller_lock(memory_root / "discovery-controller")
                )
            state_path = workspace / "discovery-state.json"
            state = (
                json.loads(state_path.read_text())
                if state_path.is_file()
                else {"next_attempt": 1, "proposals": [], "rejections": []}
            )
            os.environ[audit_name] = str(workspace / "model-responses.jsonl")
            try:
                with bridge:
                    while len(state["proposals"]) < count:
                        attempt_number = state["next_attempt"]
                        query_numbers = iter(range(1, max_queries + 1))
                        slot = len(state["proposals"]) + 1
                        inputs_path = (
                            workspace / f"attempt-{attempt_number}-inputs.json"
                        )
                        outcome_path = (
                            workspace / f"attempt-{attempt_number}-outcome.json"
                        )
                        if inputs_path.is_file():
                            envelope = json.loads(inputs_path.read_text())
                            if (
                                envelope["digest"]
                                != canonical_digest(envelope["inputs"])
                                or envelope["protocol_hash"] != protocol.hash
                            ):
                                raise ValueError("discovery attempt inputs corrupted")
                            inputs = envelope["inputs"]
                        else:
                            pages = memory.context_pages() if memory else []
                            inputs = {
                                "slot": slot,
                                "attempt": attempt_number,
                                "memory_pages": pages,
                                "prior": (
                                    [card for page in pages for card in page][-50:]
                                    + state["rejections"][-10:]
                                )
                                if memory
                                else [r["hypothesis"] for r in state["proposals"]],
                            }
                            if scope == "broad":
                                from ..discovery.repo_map import repository_overview

                                inputs["repository_overview"] = repository_overview(
                                    source
                                )
                                inputs["planning_summary"] = (
                                    agents.broad_history_summary(
                                        pages, state["rejections"]
                                    )
                                )
                            write_json_atomic(
                                inputs_path,
                                {
                                    "inputs": inputs,
                                    "digest": canonical_digest(inputs),
                                    "protocol_hash": protocol.hash,
                                },
                            )
                        if (
                            inputs["slot"] != slot
                            or inputs["attempt"] != attempt_number
                        ):
                            raise ValueError("discovery attempt/state conflict")

                        def require_reviewed_memory():
                            if memory is None:
                                return
                            reviewed_ids = {
                                card["id"]
                                for page in inputs["memory_pages"]
                                for card in page
                            }
                            current_ids = {
                                card["id"]
                                for page in memory.context_pages()
                                for card in page
                            }
                            own_origin = {
                                "run_ref": str(workspace),
                                "discovery_attempt": attempt_number,
                            }
                            if reviewed_ids - current_ids or any(
                                memory.origin(identity) != own_origin
                                for identity in current_ids - reviewed_ids
                            ):
                                raise ValueError(
                                    "unreviewed memory changed during interruption; paid results preserved"
                                )

                        # Frozen prompts remain replayable; newly appended ideas require a new review,
                        # so refuse before transport rather than silently changing the paid request.
                        require_reviewed_memory()
                        if outcome_path.is_file():
                            envelope = json.loads(outcome_path.read_text())
                            if (
                                envelope["digest"]
                                != canonical_digest(envelope["outcome"])
                                or envelope["protocol_hash"] != protocol.hash
                            ):
                                raise ValueError("discovery outcome corrupted")
                            outcome = envelope["outcome"]
                        else:
                            initial_plan = None
                            model_prior = inputs["prior"]
                            study_context = {
                                "proposal_slot": slot,
                                "proposal_attempt": attempt_number,
                                "prior_hypotheses": model_prior,
                                "criterion": "predictive quality under equal resources; fixes eligible",
                            }
                            if scope == "broad":
                                initial_plan = agents.plan_broad_direction(
                                    inference=client,
                                    overview=inputs["repository_overview"],
                                    explored=inputs["planning_summary"],
                                    papers=papers,
                                )
                                planned_inputs = inputs | {"initial_plan": initial_plan}
                                plan_envelope = {
                                    "inputs": planned_inputs,
                                    "digest": canonical_digest(planned_inputs),
                                    "protocol_hash": protocol.hash,
                                }
                                plan_path = (
                                    workspace / f"attempt-{attempt_number}-plan.json"
                                )
                                if plan_path.is_file():
                                    if (
                                        json.loads(plan_path.read_text())
                                        != plan_envelope
                                    ):
                                        raise ValueError(
                                            "frozen broad planning inputs differ from durable response"
                                        )
                                else:
                                    write_json_atomic(plan_path, plan_envelope)
                                model_prior = inputs["planning_summary"]
                                study_context = {
                                    "proposal_slot": slot,
                                    "proposal_attempt": attempt_number,
                                    "initial_plan": initial_plan,
                                    "repository_overview": inputs[
                                        "repository_overview"
                                    ],
                                    "explored": model_prior,
                                    "criterion": "mechanism-level predictive quality change",
                                }
                            try:
                                path, line, trace = agents.discover_site(
                                    client,
                                    source,
                                    None,
                                    papers,
                                    min(
                                        12 if scope == "broad" else 4,
                                        max_queries - minimum_queries + 1,
                                    ),
                                    scope=scope,
                                    study_context=study_context,
                                )
                            except (agents.InvalidHypothesis, ValidationError) as error:
                                rejected = {
                                    "status": "navigation_rejected",
                                    "attempt": attempt_number,
                                    "initial_plan": initial_plan,
                                    "navigation_error": str(error),
                                }
                                write_json_atomic(
                                    workspace
                                    / f"navigation-rejected-{attempt_number}.json",
                                    rejected,
                                )
                                state["rejections"].append(rejected)
                                state["next_attempt"] += 1
                                write_json_atomic(state_path, state)
                                continue
                            context = agents.collect_source_context(
                                source,
                                path,
                                line=line,
                                related_files=trace[-1].get("related_files", ()),
                            )
                            if source_fingerprint(source) != source_hash:
                                raise ValueError("source changed during discovery")
                            record = agents.propose_unmeasured(
                                inference=client,
                                source_context=context,
                                prior_hypotheses=model_prior,
                                scope=scope,
                                papers=[
                                    *papers,
                                    *[
                                        {
                                            "reference": step["query"],
                                            "excerpt": step["output"],
                                            "provenance": step["action"],
                                            "applicability": "unverified external literature; check against source",
                                        }
                                        for step in trace
                                        if step.get("action")
                                        in {"paper_search", "paper_read"}
                                        and "output" in step
                                    ],
                                ],
                                initial_plan=initial_plan,
                            )
                            record.update(
                                slot=slot,
                                navigation=trace,
                                run_ref=str(workspace),
                                discovery_attempt=attempt_number,
                                discovery_scope=scope,
                                papers=papers,
                            )
                            if scope == "broad":
                                record["initial_plan"] = initial_plan
                                record["scope_review"] = agents.review_broad_scope(
                                    inference=client,
                                    hypothesis=record["hypothesis"],
                                    source_context=context,
                                )
                            reviews = []
                            for page in inputs["memory_pages"]:
                                review = agents.review_hypothesis_novelty(
                                    inference=client,
                                    hypothesis=record["hypothesis"],
                                    memory=page,
                                )
                                reviews.append(review)
                                if review["decision"] != "novel":
                                    break
                            record["novelty_reviews"] = reviews
                            novel = all(r["decision"] == "novel" for r in reviews)
                            scope_accepted = (
                                scope != "broad"
                                or record["scope_review"]["decision"]
                                == "mechanism_level"
                            )
                            outcome = {
                                "record": record,
                                "novel": novel,
                                "accepted": novel and scope_accepted,
                            }
                            write_json_atomic(
                                outcome_path,
                                {
                                    "outcome": outcome,
                                    "digest": canonical_digest(outcome),
                                    "protocol_hash": protocol.hash,
                                },
                            )
                        record, accepted = outcome["record"], outcome["accepted"]
                        if outcome.get("novel", accepted) and memory:
                            require_reviewed_memory()
                            memory_id, inserted = memory.remember(record)
                            accepted = accepted and (
                                inserted
                                or memory.origin(memory_id)
                                == {
                                    "run_ref": str(workspace),
                                    "discovery_attempt": attempt_number,
                                }
                            )
                            record = record | {"memory_id": memory_id}
                        if accepted:
                            write_json_atomic(
                                workspace / f"hypothesis-{slot}.json", record
                            )
                            state["proposals"].append(record)
                        else:
                            rejected_for_scope = (
                                outcome.get("novel", False)
                                and scope == "broad"
                                and record["scope_review"]["decision"]
                                != "mechanism_level"
                            )
                            prefix = (
                                "rejected-for-broad"
                                if rejected_for_scope
                                else "duplicate"
                            )
                            write_json_atomic(
                                workspace / f"{prefix}-{attempt_number}.json", record
                            )
                            state["rejections"].append(
                                {
                                    "hypothesis": record["hypothesis"],
                                    "novelty_reviews": record.get(
                                        "novelty_reviews", []
                                    ),
                                    "scope_review": record.get("scope_review"),
                                }
                            )
                        state["next_attempt"] += 1
                        write_json_atomic(state_path, state)
                        write_json_atomic(
                            workspace / "progress.json",
                            {
                                "saved": len(state["proposals"]),
                                "status": "not_measured",
                                "budget": ledger.snapshot(),
                            },
                        )
                result = {
                    "saved": len(state["proposals"]),
                    "status": "not_measured",
                    "source_hash": source_hash,
                    "scope": scope,
                    "hypotheses": state["proposals"],
                    "budget": ledger.snapshot(),
                }
                write_json_atomic(workspace / "hypotheses.json", result)
                return result
            finally:
                write_json_atomic(workspace / "budget.json", ledger.snapshot())
    finally:
        client.completion_params.clear()
        client.completion_params.update(original_params)
        if previous_audit is None:
            os.environ.pop(audit_name, None)
        else:
            os.environ[audit_name] = previous_audit
