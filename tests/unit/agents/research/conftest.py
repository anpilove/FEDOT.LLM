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
