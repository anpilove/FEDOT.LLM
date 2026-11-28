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
        # Every stage, including client creation, is under the controller lock.
        with pytest.raises(ControllerBusy), controller_lock(study["control_root"]):
            pass
        store = EvidenceStore.open_readonly(
            study["workspace"], study["protocol"], control_root=study["control_root"]
        )
        assert len(store.checked_dev_baseline_results()) == 3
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

    scenario = request.node.callspec.params["scripted_provider"]
    autonomous = scenario != "manual"
    if scenario == "autonomous-tests":
        from fedotllm.agents.evolve.research import agents

        measure = agents.measure_fedot_tests

        def test_output_with_closed_marker(checkout):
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
    with pytest.raises(ValueError, match="workspace"):
        prepare_study(**study, client_factory=forbidden)
    assert ledger.snapshot()["spent"]["requests"] == (8 if autonomous else 5)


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


def test_interrupted_study_refuses_reuse_of_either_workspace_or_paid_ledger(
    study, monkeypatch
):
    from fedotllm.agents.evolve.research.development_run import prepare_study

    def interrupted():
        raise RuntimeError("interrupted after DEV profiling")

    with pytest.raises(RuntimeError, match="interrupted"):
        prepare_study(**study, client_factory=interrupted)
    ledger = BudgetLedger(study["control_root"] / "ledger", study["protocol"])
    paid = ledger.snapshot()
    assert paid["spent"]["sides"] == 45
    assert paid["spent"]["requests"] == 0
    monkeypatch.setattr(runner, "evaluate_pairs", forbidden)
    with pytest.raises(ValueError, match="workspace"):
        prepare_study(**study, client_factory=forbidden)
    alternate = study["workspace"].with_name("fresh-workspace")
    with pytest.raises(ValueError, match="ledger"):
        prepare_study(**(study | {"workspace": alternate}), client_factory=forbidden)
    assert ledger.snapshot() == paid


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
