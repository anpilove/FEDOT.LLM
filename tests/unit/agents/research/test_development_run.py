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
