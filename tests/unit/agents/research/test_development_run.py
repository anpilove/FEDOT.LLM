"""Exercise the prepared study with a scripted transport and external worker."""

import json
from types import SimpleNamespace

import pytest

from fedotllm import llm
from fedotllm.agents.evolve.evaluation.pair_scheduler import SharedPairScheduler
from fedotllm.agents.evolve.execution.checkout import source_fingerprint
from fedotllm.agents.evolve.research import runner
from fedotllm.agents.evolve.research.budget import (
    BudgetLedger,
    ControllerBusy,
    controller_lock,
)
from fedotllm.agents.evolve.research.evidence import EvidenceStore
from fedotllm.agents.evolve.research.protocol import load_protocol
from fedotllm.configs.schema import CachingConfig, LLMConfig
from tests.unit.agents.research.data_utils import bind_protocol, prepared_fold
from tests.unit.agents.research.test_evidence import install_external_worker
from tests.unit.agents.research.test_runner import runner_case


@pytest.fixture
def study(tmp_path, protocol_payload, monkeypatch):
    protocol_payload["datasets"] = [
        b
        for b in protocol_payload["datasets"]
        if b["dataset_id"].endswith("-0")
        or (b["role"] == "calibration" and int(b["dataset_id"].split("-")[-1]) < 7)
    ]
    protocol_payload["limits"]["provider_attempt"] = {
        "max_output_tokens": 8000,
        "max_cost_usd_micros": 100,
    }
    protocol, source = runner_case(
        bind_protocol(protocol_payload, tmp_path, monkeypatch, prepared_fold()),
        tmp_path,
    )
    (source / "fedot" / "__init__.py").write_text("")
    tests = source / "test" / "unit"
    tests.mkdir(parents=True)
    (tests / "test_module.py").write_text(
        "from fedot.module import value\n\ndef test_value_is_an_integer():\n    assert type(value) is int\n"
    )
    protocol.origin_path.write_text(
        json.dumps(protocol.to_dict() | {"source_hash": source_fingerprint(source)})
    )
    protocol = load_protocol(protocol.origin_path)
    install_external_worker(monkeypatch)
    scheduler = SharedPairScheduler(2)
    try:
        yield dict(
            protocol=protocol,
            source=source,
            workspace=tmp_path / "workspace",
            control_root=tmp_path / "control",
            file_path="fedot/module.py",
            line=1,
            scheduler=scheduler,
        )
    finally:
        scheduler.shutdown()


def forbidden(*args, **kwargs):
    pytest.fail("unexpected model or worker launch")


@pytest.fixture
def scripted_provider(monkeypatch):
    responses = [
        dict(
            observation="Current constant is zero",
            hypothesis="Positive value changes output",
            mechanism="Increase the value",
            conditions=["constant is used"],
            intervention="Change value",
            expected_effect="Improved score",
            alternative="Search randomness",
            falsification="No gain",
            scope_recommendation=["classification"],
            revision_intents=["One", "Two"],
        ),
    ]
    diagnosis = dict(
        outcome="uncertain",
        observations=["Same score"],
        counterevidence=["No gain"],
        next_check="Compare two",
    )
    for n in (1, 2):
        responses += [
            dict(
                file_path="fedot/module.py",
                old_code="value = 0",
                new_code=f"value = {n}",
                edits=[],
                proposed_test_edits=[],
                rationale="Change value",
                contract="Still integer",
                behavior_probe="from fedot.module import value\nprint('EVOLVE_OBSERVATION=' + str(value))",
                status="patch",
                run_code="",
                query="",
                symbol="",
                line=1,
            ),
            diagnosis,
        ]
    prompts = []

    def transport(**kwargs):
        prompts.append(str(kwargs["messages"]))
        assert "fixture-final" not in prompts[-1]
        return SimpleNamespace(
            usage={"cost": 0.000001},
            _hidden_params={},
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=json.dumps(responses[len(prompts) - 1])
                    )
                )
            ],
        )

    monkeypatch.setattr(llm.litellm, "completion", transport)
    return prompts


def test_preparation_builds_two_real_revisions_then_seals(
    study, scripted_provider, monkeypatch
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

    seal = prepare_study(**study, client_factory=clients)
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
    assert len(scripted_provider) == ledger.snapshot()["spent"]["requests"] == 5
    assert (
        ledger.snapshot()["spent"]["sides"] == 57
    )  # 42 calibration, 3 profile, 12 DEV
    assert store.load_exposed() is None
    with pytest.raises(ValueError, match="workspace"):
        prepare_study(**study, client_factory=forbidden)
    assert ledger.snapshot()["spent"]["requests"] == 5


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
