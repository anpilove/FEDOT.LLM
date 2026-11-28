"""Complete engineering fixtures; these IDs never authorize scientific runs."""

import hashlib
import json
from dataclasses import asdict

import pytest

from fedotllm.agents.evolve.evaluation.quality_registry import QualityDataset
from fedotllm.agents.evolve.research.protocol import (
    AnalysisPolicy,
    ExperimentIdentity,
    load_protocol,
)


@pytest.fixture
def protocol_payload(tmp_path):
    datasets = []
    for role, count in (
        ("calibration", 10),
        ("dev", 2),
        ("selection", 2),
        ("final", 10),
    ):
        for index in range(count):
            name = f"fixture-{role}-{index}"
            manifest = tmp_path / f"{name}.json"
            manifest.write_text(json.dumps({"fixture": name}))
            descriptor = QualityDataset(
                task_id=name,
                source="openml_task",
                openml_task=len(datasets) + 100,
                openml_data=len(datasets) + 1000,
                name=name,
                problem="classification",
                metric="roc_auc",
                higher_is_better=True,
                min_delta=0.01,
                fold=0,
                repeat=0,
                why_full="engineering fixture only",
            )
            datasets.append(
                {
                    "dataset_id": name,
                    "group_id": name,
                    "role": role,
                    "purpose": "primary",
                    "descriptor": asdict(descriptor),
                    "manifest_path": str(manifest),
                    "manifest_sha256": hashlib.sha256(
                        manifest.read_bytes()
                    ).hexdigest(),
                    "split_digest": hashlib.sha256(name.encode()).hexdigest(),
                    "source_id": name,
                    "provenance": "engineering fixture, never scientific",
                    "previously_exposed": False,
                }
            )
    return {
        "schema_version": 1,
        "mode": "engineering",
        "study_id": "fixture-study",
        "source_hash": "a" * 64,
        "environment_hash": "b" * 64,
        "baseline_registry_hash": "c" * 64,
        "model": "z-ai/glm-5.3-flash",
        "profile": {
            "api": "fedot",
            "preset": "best_quality",
            "with_tuning": True,
            "fedot_search_budget_seconds": 4500,
            "timeout_seconds": 5400,
            "watchdog_seconds": 10800,
            "n_jobs_per_job": 4,
            "max_parallel_pairs": 7,
            "require_search_ran": True,
        },
        "seeds": [11, 23, 42],
        "datasets": datasets,
        "M": 1,
        "policy": {
            "version": "group-sign-v1",
            "gain_margin": 0.01,
            "equivalence_margin": 0.005,
            "max_pair_loss": 0.005,
            "family_alpha": 0.05,
            "tol": 1e-12,
        },
        "limits": {
            "total": {
                "requests": 100,
                "sides": 200,
                "usd_micros": 10000000,
                "worker_seconds": 2160000,
            },
            "reserved_final": {"sides": 60, "worker_seconds": 648000},
        },
    }


@pytest.fixture
def protocol_file(protocol_payload, tmp_path):
    path = tmp_path / "protocol.json"
    path.write_text(json.dumps(protocol_payload))
    return path


@pytest.fixture
def policy(protocol_payload):
    return AnalysisPolicy(**protocol_payload["policy"], M=1)


@pytest.fixture
def identity_factory(protocol_file):
    protocol = load_protocol(protocol_file)

    def make(*, binding=None, side="stock", attempt=1, **overrides):
        binding = binding or protocol.datasets[10]
        values = dict(
            kind="fedot",
            study_id=protocol.study_id,
            proposal_id="p1",
            revision_id="r1",
            protocol_hash=protocol.hash,
            role=binding.role,
            dataset_id=binding.dataset_id,
            group_id=binding.group_id,
            split_digest=binding.split_digest,
            seed=11,
            source_hash=protocol.source_hash,
            patch_hash="d" * 64,
            checkout_hash="e" * 64,
            environment_hash=protocol.environment_hash,
            profile_hash=protocol.profile.hash,
            fidelity="full",
            side=side,
            stage="dev",
            attempt=attempt,
        )
        return ExperimentIdentity(**(values | overrides))

    return make


@pytest.fixture
def study(tmp_path, protocol_payload, monkeypatch, request):
    from fedotllm.agents.evolve.evaluation.pair_scheduler import SharedPairScheduler
    from fedotllm.agents.evolve.execution.checkout import source_fingerprint
    from tests.unit.agents.research.data_utils import bind_protocol, prepared_fold
    from tests.unit.agents.research.test_evidence import install_external_worker
    from tests.unit.agents.research.test_runner import runner_case

    protocol_payload["work_kind"] = "research"
    portfolio = getattr(request, "param", None) == "portfolio"
    if portfolio:
        protocol_payload["M"] = 4
        protocol_payload["portfolio"] = {
            "proposals": 2,
            "revisions_per_proposal": 2,
            "selection": 1,
        }
    calibration_groups = 9 if portfolio else 7
    protocol_payload["datasets"] = [
        b
        for b in protocol_payload["datasets"]
        if b["dataset_id"].endswith("-0")
        or (
            b["role"] == "calibration"
            and int(b["dataset_id"].split("-")[-1]) < calibration_groups
        )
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
    if portfolio:
        (source / "fedot" / "module.py").write_text(
            "value = 0\n\ndef untouched():\n    return value\n"
        )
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


@pytest.fixture
def scripted_provider(monkeypatch, request):
    from types import SimpleNamespace
    from fedotllm import llm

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
    scenario = getattr(request, "param", None)
    if scenario == "invalid-diagnosis":
        responses[2] = diagnosis | {"next_check": " "}
        responses = responses[:3]
    if scenario in {"portfolio", "portfolio-empty", "portfolio-unchanged"}:
        responses[0]["claim_scope"] = "component"
        responses += [
            responses[0]
            | {
                "hypothesis": "A larger value changes output",
                "claim_scope": "whole_revision",
            },
            responses[1] | {"new_code": "value = 3"},
            diagnosis,
            responses[3] | {"new_code": "value = 4"},
            diagnosis,
        ]
        if scenario != "portfolio":
            responses[2] = diagnosis | {
                "causal_check": "whole_revision",
                "causal_reason": "The modified mechanism explains the change",
                "mechanism_targets": (
                    []
                    if scenario == "portfolio-empty"
                    else [{"file_path": "fedot/module.py", "line": 4}]
                ),
            }
            del responses[3:5]
    if getattr(request, "param", None) in {"autonomous", "autonomous-tests"}:
        responses[1]["behavior_probe"] = (
            "from fedot.module import value\n"
            "if value < 0: raise ValueError('negative runtime value')\n"
            "print('EVOLVE_OBSERVATION=' + str(value))"
        )
        broken = (
            "value = 'broken'" if request.param == "autonomous-tests" else "value = -1"
        )
        responses.insert(1, responses[1] | {"new_code": broken})
        responses[:0] = [
            dict(action="search", query="value ="),
            dict(action="open", file_path="fedot/module.py", line=1),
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
