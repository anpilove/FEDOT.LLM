"""Exercise the prepared study with a scripted transport and external worker."""

import json

import pytest

from fedotllm import llm
from fedotllm.agents.evolve.research import runner
from fedotllm.agents.evolve.research.budget import (
    BudgetLedger,
    ControllerBusy,
    controller_lock,
)
from fedotllm.agents.evolve.research.evidence import EvidenceStore
from fedotllm.agents.evolve.research.protocol import load_protocol
from fedotllm.configs.schema import CachingConfig, LLMConfig


def forbidden(*args, **kwargs):
    pytest.fail("unexpected model or worker launch")


def study_clients():
    return tuple(
        llm.AIInference(
            LLMConfig(
                provider="openrouter",
                model_name="z-ai/glm-5.3-flash",
                api_key="fixture",
                caching=CachingConfig(enabled=False),
                completion_params={"max_tokens": 100},
            )
        )
        for _ in range(3)
    )


def test_provided_method_excerpt_has_truthful_access_and_provenance():
    from fedotllm.agents.evolve.research.development_run import normalize_papers

    method = dict(
        reference="https://example.org/paper",
        excerpt="Normalize using training statistics.",
        provenance="User supplied section 3",
        applicability="Models with numeric features",
    )
    unread, provided = normalize_papers(["doi:10.example/paper", method])
    assert unread == {"reference": "doi:10.example/paper", "access": "unread"}
    assert provided["access"] == "provided_excerpt"
    assert provided["verification"] == "not_independently_fetched"
    assert provided["excerpt"] == method["excerpt"]
    assert (
        provided["source_digest"]
        != normalize_papers([method | {"excerpt": "Different method"}])[0][
            "source_digest"
        ]
    )
    with pytest.raises(ValueError, match="method"):
        normalize_papers([method | {"access": "full_paper_read"}])


@pytest.mark.parametrize(
    "scripted_provider", ["manual", "autonomous", "autonomous-tests"], indirect=True
)
def test_preparation_builds_two_real_revisions_then_seals(
    study, scripted_provider, monkeypatch, request
):
    from fedotllm.agents.evolve.research import data
    from fedotllm.agents.evolve.research.development_run import prepare_study

    load_development = data._load_official_fold
    final_ids = {
        b.descriptor.task_id for b in study["protocol"].datasets if b.role == "final"
    }

    def load_before_seal(descriptor):
        assert descriptor.task_id not in final_ids
        return load_development(descriptor)

    monkeypatch.setattr(data, "_load_official_fold", load_before_seal)

    def clients():
        # Config inspection precedes spending and remains under the controller lock.
        with pytest.raises(ControllerBusy), controller_lock(study["control_root"]):
            pass
        return study_clients()

    scenario = request.node.callspec.params["scripted_provider"]
    autonomous = scenario != "manual"
    if scenario == "autonomous-tests":
        from fedotllm.agents.evolve.research import agents

        measure = agents.measure_fedot_tests
        local_calls = []

        def test_output_with_closed_marker(checkout):
            local_calls.append(checkout.name)
            result = measure(checkout)
            if result.failed_nodes:
                result.output += "\nCLOSED_RESULT_MUST_STAY_LOCAL=canary"
                # Patched runtime can forge pytest IDs and mutate unprotected
                # test files. Neither may expand the pre-execution allowlist.
                tests = study["source"] / "test/unit/test_module.py"
                tests.write_text(
                    tests.read_text()
                    + "\ndef test_CLOSED_RESULT_MUST_STAY_LOCAL():\n    pass\n"
                )
                result.failed_nodes.add(
                    "test/unit/test_module.py::test_CLOSED_RESULT_MUST_STAY_LOCAL"
                )
            return result

        monkeypatch.setattr(
            agents, "measure_fedot_tests", test_output_with_closed_marker
        )
    if not autonomous:
        payload = study["protocol"].to_dict() | {"work_kind": "fix"}
        study["protocol"].origin_path.write_text(json.dumps(payload))
        study["protocol"] = load_protocol(study["protocol"].origin_path)
    if autonomous:
        study.pop("file_path")
        study.pop("line")
    if scenario == "autonomous-tests":
        from fedotllm.agents.evolve.evaluation.pair_scheduler import SharedPairScheduler

        def interrupt_before_register(self, revision):
            raise RuntimeError("interrupted after local experiment")

        with monkeypatch.context() as scoped:
            scoped.setattr(EvidenceStore, "record_revision", interrupt_before_register)
            with pytest.raises(
                RuntimeError, match="interrupted after local experiment"
            ):
                prepare_study(**study, client_factory=clients)
        assert len(scripted_provider) == 5
        before_resume = list(local_calls)
        scheduler = SharedPairScheduler(2)
        try:
            seal = prepare_study(
                **(study | {"scheduler": scheduler}), client_factory=clients
            )
        finally:
            scheduler.shutdown()
        assert not {"r1", "r1-repair"}.intersection(local_calls[len(before_resume) :])
    else:
        seal = prepare_study(**study, client_factory=clients)
    assert all(
        "CLOSED_RESULT_MUST_STAY_LOCAL" not in prompt for prompt in scripted_provider
    )
    store = EvidenceStore.open_readonly(
        study["workspace"], study["protocol"], control_root=study["control_root"]
    )
    ledger = BudgetLedger(study["control_root"] / "ledger", study["protocol"])
    assert seal == store.dev_memory_digest()
    assert [row["coverage"] for row in store.dev_journal()] == ["complete", "complete"]
    assert [store.load_diagnosis(rev).outcome for rev in ("r1", "r2")] == [
        "uncertain",
        "uncertain",
    ]
    assert store.load_revision("r1").patch_hash != store.load_revision("r2").patch_hash
    provenance = json.loads((study["workspace"] / "scout.json").read_text())
    assert provenance["work_kind"] == ("research" if autonomous else "fix")
    assert provenance["mode"] == ("search" if autonomous else "reproduction")
    directory = store.load_revision("r1").checkout.parent
    experiment = json.loads((directory / "r1-experiment-1.json").read_text())
    assert experiment["work_kind"] == provenance["work_kind"]
    assert experiment["baseline_tests"]["status"] == "passed"
    assert experiment["patched_tests"][0]["status"] == (
        "test_failures" if scenario == "autonomous-tests" else "passed"
    )
    assert experiment["elapsed_seconds"] >= experiment["baseline_observed_seconds"] >= 0
    assert (
        len(scripted_provider)
        == ledger.snapshot()["spent"]["requests"]
        == (8 if autonomous else 5)
    )
    assert (
        ledger.snapshot()["spent"]["sides"] == 57
    )  # 42 calibration, 3 profile, 12 DEV
    if autonomous:
        expected_error = (
            "test_value_is_an_integer"
            if scenario == "autonomous-tests"
            else "ValueError: negative runtime value"
        )
        assert expected_error in scripted_provider[4]
        assert "value = 0" in scripted_provider[1]
        directory = store.load_revision("r1").checkout.parent
        failed, repaired = [
            json.loads((directory / f"r1-experiment-{i}.json").read_text())
            for i in (1, 2)
        ]
        assert failed["result"]["status"] == (
            "tests_failed" if scenario == "autonomous-tests" else "patched_error"
        )
        assert repaired["result"]["status"] == "changed"
        assert failed["patch_hash"] != repaired["patch_hash"]
        assert repaired["checkout_hash"] == store.load_revision("r1").checkout_hash
        assert (
            json.loads((study["workspace"] / "scout.json").read_text())["navigation"][
                0
            ]["action"]
            == "search"
        )
    assert store.load_exposed() is None
    from fedotllm.agents.evolve.research.development_run import resume_study

    assert (
        resume_study(
            study["protocol"],
            study["workspace"],
            study["control_root"],
            scheduler=study["scheduler"],
            client_factory=forbidden,
        )
        == seal
    )
    assert ledger.snapshot()["spent"]["requests"] == (8 if autonomous else 5)


@pytest.mark.parametrize("scripted_provider", ["invalid-diagnosis"], indirect=True)
@pytest.mark.parametrize("interrupt_before_seal", [False, True])
def test_single_proposal_invalid_diagnosis_is_terminal(
    study, scripted_provider, monkeypatch, request, interrupt_before_seal
):
    from fedotllm.agents.evolve.evaluation.pair_scheduler import SharedPairScheduler
    from fedotllm.agents.evolve.research.confirmation_run import run_confirmation
    from fedotllm.agents.evolve.research.development_run import (
        prepare_study,
        resume_study,
    )

    protocol, workspace, control_root = (
        study["protocol"],
        study["workspace"],
        study["control_root"],
    )
    assert protocol.portfolio is None
    scheduler = study["scheduler"]
    if interrupt_before_seal:

        def interrupt(self):
            raise RuntimeError("interrupted after terminal DEV outcome")

        with monkeypatch.context() as scoped:
            scoped.setattr(BudgetLedger, "seal_provider", interrupt)
            with pytest.raises(
                RuntimeError, match="interrupted after terminal DEV outcome"
            ):
                prepare_study(**study, client_factory=study_clients)
        scheduler = SharedPairScheduler(2)
        request.addfinalizer(scheduler.shutdown)
    else:
        seal = prepare_study(**study, client_factory=study_clients)

    store = EvidenceStore.open_readonly(workspace, protocol, control_root=control_root)
    ledger = BudgetLedger(control_root / "ledger", protocol)
    assert store.dev_outcome("r1")["issue"] == "invalid_diagnosis"
    assert store.dev_outcome("r1")["diagnosis"] is None
    assert store.saved_revision("r2") is None
    assert len(scripted_provider) == 3
    spent = ledger.snapshot()["spent"]
    assert (spent["requests"], spent["sides"]) == (3, 51)

    monkeypatch.setattr(runner, "evaluate_pairs", forbidden)
    monkeypatch.setattr(runner, "profile_development", forbidden)
    resumed = resume_study(
        protocol, workspace, control_root, scheduler=scheduler, client_factory=forbidden
    )
    assert resumed == store.sealed_dev_digest()
    if not interrupt_before_seal:
        assert resumed == seal
    assert store.selection_revision_ids() == ()
    assert store.load_exposed() is None
    first = run_confirmation(protocol, workspace, control_root, scheduler=scheduler)
    assert (first.status, first.reason) == ("not_evaluated", "invalid_diagnosis")
    assert (
        run_confirmation(protocol, workspace, control_root, scheduler=scheduler)
        == first
    )
    assert ledger.snapshot()["spent"] == spent
    assert len(scripted_provider) == 3


def test_preparation_refuses_partial_workspace_before_spending(study, monkeypatch):
    from fedotllm.agents.evolve.research.development_run import prepare_study

    monkeypatch.setattr(runner, "evaluate_pairs", forbidden)
    study["workspace"].mkdir()
    (study["workspace"] / "old-state").touch()
    with pytest.raises(ValueError, match="workspace"):
        prepare_study(**study, client_factory=forbidden)


def test_bad_preparation_cap_fails_before_spending(study, monkeypatch):
    from fedotllm.agents.evolve.research.development_run import prepare_study

    payload = study["protocol"].to_dict()
    payload["limits"]["total"]["sides"] = (
        payload["limits"]["reserved_final"]["sides"] + 1
    )
    path = study["protocol"].origin_path
    path.write_text(json.dumps(payload))
    study["protocol"] = load_protocol(path)
    monkeypatch.setattr(runner, "evaluate_pairs", forbidden)
    with pytest.raises(ValueError, match="budget|sides"):
        prepare_study(**study, client_factory=forbidden)


@pytest.mark.parametrize(
    "location",
    [
        {"file_path": "fedot/missing.py"},
        {"line": 1000000},
        {"related_files": ["fedot/missing.py"]},
        {"file_path": None, "line": None, "related_files": ["fedot/missing.py"]},
    ],
)
def test_invalid_source_location_fails_before_spending(study, monkeypatch, location):
    from fedotllm.agents.evolve.research.development_run import prepare_study

    monkeypatch.setattr(runner, "evaluate_pairs", forbidden)
    with pytest.raises(ValueError, match="source site"):
        prepare_study(**(study | location), client_factory=forbidden)
    assert not (study["control_root"] / "ledger" / "state.json").exists()


def test_interrupted_study_rejects_other_owner_and_effective_configuration(
    study, monkeypatch
):
    from fedotllm.agents.evolve.evaluation.pair_scheduler import SharedPairScheduler
    from fedotllm.agents.evolve.research.development_run import prepare_study

    original = runner.profile_development

    def interrupted(**kwargs):
        original(**kwargs)
        raise RuntimeError("interrupted after DEV profiling")

    with monkeypatch.context() as scoped:
        scoped.setattr(runner, "profile_development", interrupted)
        with pytest.raises(RuntimeError, match="interrupted"):
            prepare_study(**study, client_factory=study_clients)
    ledger = BudgetLedger(study["control_root"] / "ledger", study["protocol"])
    paid = ledger.snapshot()
    assert paid["spent"]["sides"] == 45
    assert paid["spent"]["requests"] == 0

    def different_clients():
        clients = study_clients()
        clients[0].completion_params["temperature"] = 0.4
        return clients

    monkeypatch.setattr(runner, "evaluate_pairs", forbidden)
    scheduler = SharedPairScheduler(2)
    try:
        resume = study | {"scheduler": scheduler}
        alternate = study["workspace"].with_name("fresh-workspace")
        with pytest.raises(ValueError, match="ledger"):
            prepare_study(
                **(resume | {"workspace": alternate}), client_factory=forbidden
            )
        with pytest.raises(ValueError, match="binding"):
            prepare_study(
                **(resume | {"line": 1, "papers": ["doi:example"]}),
                client_factory=forbidden,
            )
        with pytest.raises(ValueError, match="binding"):
            prepare_study(**resume, client_factory=different_clients)
    finally:
        scheduler.shutdown()
    assert ledger.snapshot() == paid


@pytest.mark.parametrize(
    "study,scripted_provider",
    [
        ("portfolio", case)
        for case in ("portfolio", "portfolio-empty", "portfolio-unchanged")
    ],
    indirect=True,
)
def test_portfolio_shares_stock_and_seals_only_ranked_revisions(
    study, scripted_provider, monkeypatch, request
):
    from dataclasses import replace
    from fedotllm.agents.evolve.evaluation.pair_scheduler import SharedPairScheduler
    from fedotllm.agents.evolve.research import agents
    from fedotllm.agents.evolve.research.confirmation_run import run_confirmation
    from fedotllm.agents.evolve.research.development_run import (
        prepare_study,
        resume_study,
    )

    protocol = study["protocol"]
    assert protocol.plan()["comparison_counts"] == {
        "dev": 4,
        "selection": 1,
        "final": 1,
    }
    with pytest.raises(ValueError, match="planned portfolio comparisons"):
        replace(protocol, M=3, policy=replace(protocol.policy, M=3))

    def open_store():
        return EvidenceStore.open_readonly(
            study["workspace"], protocol, control_root=study["control_root"]
        )

    invalid = request.node.callspec.params["scripted_provider"] != "portfolio"
    scheduler = study["scheduler"]
    if invalid:
        analyze = agents.analyze_dev

        def analyze_causal(**kwargs):
            # Exercise the causal Verifier on r1 with the small engineering roster.
            if kwargs["evidence"].active_revision_id == "r1":
                kwargs["revision"] = open_store().load_revision("r1")
            return analyze(**kwargs)

        monkeypatch.setattr(agents, "analyze_dev", analyze_causal)
        capture = agents.capture_structured_create

        def interrupt(*args, **kwargs):
            result = capture(*args, **kwargs)
            if kwargs["stage"] == "research_diagnosis":
                raise RuntimeError("interrupted after paid diagnosis")
            return result

        with monkeypatch.context() as scoped:
            scoped.setattr(agents, "capture_structured_create", interrupt)
            with pytest.raises(RuntimeError, match="interrupted after paid diagnosis"):
                prepare_study(**study, client_factory=study_clients)
        assert len(scripted_provider) == 3
        assert open_store().dev_outcome("r1") is None
        scheduler = SharedPairScheduler(2)
        request.addfinalizer(scheduler.shutdown)
        seal = resume_study(
            protocol,
            study["workspace"],
            study["control_root"],
            scheduler=scheduler,
            client_factory=study_clients,
        )
    else:
        seal = prepare_study(**study, client_factory=study_clients)

    store = open_store()
    ledger = BudgetLedger(study["control_root"] / "ledger", protocol)
    first, second = (store.load_proposal(slot=i) for i in (1, 2))
    assert first.proposal_id != second.proposal_id
    assert store.load_revision("r1").proposal_id == first.proposal_id
    if invalid:
        assert (
            store.branch_stop(1)
            == store.dev_outcome("r1")["issue"]
            == "invalid_diagnosis"
        )
        assert store.dev_outcome("r1")["diagnosis"] is None
        assert store.saved_revision("r2") is None
    else:
        assert store.load_revision("r2").parent_revision_id == "r1"
    assert store.load_revision("r3").proposal_id == second.proposal_id
    assert store.load_revision("r4").parent_revision_id == "r3"
    assert store.sealed_dev_digest() == seal
    winner, winner_proposal = ("r3", second) if invalid else ("r1", first)
    assert store.selection_revision_ids() == (winner,)
    assert store.branch_stop(2) == "revision_cap_reached"
    provider_count = 8 if invalid else 10
    dev_sides = 75 if invalid else 81
    assert ledger.snapshot()["spent"]["sides"] == dev_sides
    assert (
        ledger.snapshot()["spent"]["requests"]
        == len(scripted_provider)
        == provider_count
    )
    next_proposal_prompt = scripted_provider[3 if invalid else 5]
    assert (
        "prior_dev" in next_proposal_prompt
        and '"revision_id": "r1"' in next_proposal_prompt
    )
    assert str(study["workspace"]) not in next_proposal_prompt
    report = store.verification_report()
    assert report["proposal_id"] is None
    assert report["claim_scope"] is None
    assert len(report["portfolio"]["proposals"]) == 2

    decision = run_confirmation(
        protocol, study["workspace"], study["control_root"], scheduler=scheduler
    )
    assert decision.revision_id == winner
    assert len(store.checked_receipts("selection", protocol.hash, winner)) == 6
    assert store.checked_receipts("selection", protocol.hash, "r2") == ()
    assert ledger.snapshot()["spent"]["sides"] == dev_sides + 12
    assert len(scripted_provider) == provider_count
    report = store.verification_report()
    status = store.study_progress()
    assert status["proposal_id"] == winner_proposal.proposal_id
    assert status["claim_scope"] == winner_proposal.claim_scope
    assert status["portfolio"]["selection_revision_ids"] == (winner,)
    assert report["proposal_id"] == winner_proposal.proposal_id
    assert report["claim_scope"] == winner_proposal.claim_scope


def test_preparation_cannot_write_ledger_into_immutable_source(study, monkeypatch):
    from fedotllm.agents.evolve.research.development_run import prepare_study

    control = study["control_root"]
    control.mkdir()
    source = study["source"].rename(control / "ledger")
    monkeypatch.setattr(runner, "evaluate_pairs", forbidden)
    with pytest.raises(ValueError, match="separate"):
        prepare_study(**(study | {"source": source}), client_factory=forbidden)
    assert not (source / "state.json").exists()


@pytest.mark.parametrize(
    "candidate_count, error",
    [
        (1, "planned selection comparisons"),
        (2, "insufficient independent primary groups"),
    ],
)
def test_science_preflight_requires_prospective_groups_and_m(
    protocol_payload, tmp_path, candidate_count, error
):
    from types import SimpleNamespace
    from fedotllm.agents.evolve.research.development_run import _check_plan
    from fedotllm.agents.evolve.research.protocol import load_protocol
    from tests.unit.agents.research.test_protocol import compact_profile, write_payload

    compact_profile(protocol_payload)
    protocol_payload["M"] = candidate_count
    protocol_payload["limits"]["provider_attempt"] = {
        "max_output_tokens": 100,
        "max_cost_usd_micros": 100,
    }
    protocol = load_protocol(write_payload(protocol_payload, tmp_path))
    with pytest.raises(ValueError, match=error):
        _check_plan(protocol, SimpleNamespace(max_pairs=2))
