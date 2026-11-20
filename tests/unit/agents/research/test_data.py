"""Catch leakage, mutable provenance and incorrect native worker routing."""

import hashlib
import json
from dataclasses import asdict, replace

import numpy as np
import pytest

from fedotllm.agents.evolve.research.protocol import load_protocol
from tests.unit.agents.research.data_utils import (
    make_manifest,
    prepared_fold as make_fold,
)


@pytest.fixture
def prepared_fold():
    return make_fold()


@pytest.fixture
def protocol_binding(protocol_payload, tmp_path, monkeypatch, prepared_fold):
    from tests.unit.agents.research.data_utils import bind_protocol

    return bind_protocol(protocol_payload, tmp_path, monkeypatch, prepared_fold)


def test_dev_uses_only_official_training_rows(protocol_binding):
    from fedotllm.agents.evolve.research.data import (
        prepare_data_contract,
        load_research_fold,
    )

    contract = prepare_data_contract(*protocol_binding)
    _, fold = load_research_fold(contract)
    fit, evaluate = set(fold["train_row_ids"]), set(fold["evaluation_row_ids"])
    assert fit.isdisjoint(evaluate)
    assert fit | evaluate == set(map(str, range(100)))
    assert not set(map(str, range(100, 120))) & evaluate
    assert (len(fit), len(evaluate)) == (80, 20)


def test_dev_ignores_future_targets_after_new_manifest(protocol_binding, prepared_fold):
    from fedotllm.agents.evolve.research.data import (
        prepare_data_contract,
        load_research_fold,
        train_profile,
    )

    protocol, binding = protocol_binding
    before = prepare_data_contract(protocol, binding)
    _, fold = load_research_fold(before)
    profile = train_profile(binding, fold)
    prepared_fold["y_test"][:] = 999
    # DEV authenticates assets but does not consume or fingerprint held-out target content.
    after = prepare_data_contract(protocol, binding)
    assert before == after
    assert train_profile(binding, load_research_fold(after)[1]) == profile


@pytest.mark.parametrize(
    "field,value",
    [
        ("descriptor", {"task_id": "forged"}),
        ("protocol_hash", "f" * 64),
        ("binding_id", "unknown"),
    ],
)
def test_spec_cannot_self_authenticate_forged_dictionary(
    protocol_binding, field, value
):
    from fedotllm.agents.evolve.research.data import (
        prepare_data_contract,
        data_contract_from_spec,
    )

    contract = prepare_data_contract(*protocol_binding)
    raw = contract.to_dict() | {field: value}
    with pytest.raises(ValueError):
        data_contract_from_spec(
            {
                "research_data_contract": raw,
                "evaluation_identity": {
                    "protocol_hash": contract.protocol_hash,
                    "role": "dev",
                    "dataset_id": contract.binding_id,
                },
            }
        )


def test_asset_mutation_rejected_before_loading(protocol_binding, monkeypatch):
    from fedotllm.agents.evolve.research import data

    contract = data.prepare_data_contract(*protocol_binding)
    contract.assets[0].path.write_bytes(b"modified")
    monkeypatch.setattr(
        data,
        "_load_official_fold",
        lambda descriptor: pytest.fail("asset must be checked first"),
    )
    with pytest.raises(ValueError, match="asset"):
        data.load_research_fold(contract)


@pytest.mark.parametrize(
    "problem,n_train,valid",
    [
        ("regression", 100, True),
        ("ts_forecasting", 100, True),
        ("regression", 6, False),
        ("ts_forecasting", 40, False),
    ],
)
def test_nonclassification_split_obeys_problem(
    protocol_binding, prepared_fold, problem, n_train, valid, tmp_path
):
    from fedotllm.agents.evolve.research import data

    protocol, binding = protocol_binding
    payload = protocol.to_dict()
    payload["policy"]["guards"] = [
        {"problem": problem, "metric": "rmse", "max_loss": 0.1}
    ]
    prepared_fold["X_train"] = prepared_fold["X_train"].iloc[:n_train]
    prepared_fold["y_train"] = np.linspace(0.1, 10.1, n_train)
    for index, role in enumerate(("calibration", "dev", "selection", "final")):
        name = f"guard-{role}"
        descriptor = replace(
            binding.descriptor,
            task_id=name,
            openml_task=900 + index,
            openml_data=1900 + index,
            problem=problem,
            metric="rmse",
            forecast_horizon=12 if problem == "ts_forecasting" else 0,
        )
        if problem == "ts_forecasting":
            series_path = tmp_path / f"{name}.csv"
            values = (
                np.concatenate((prepared_fold["y_train"], prepared_fold["y_test"]))
                + index
                - 1
            )
            series_path.write_text(
                "value\n" + "".join(f"{value}\n" for value in values)
            )
            descriptor = replace(
                descriptor,
                source="fedot_local_ts",
                openml_data=0,
                openml_task=0,
                ts_dataset=("temperature", "traffic", "economic", "arctic")[index],
                data_path=series_path.name,
                target="value",
                data_sha256=hashlib.sha256(series_path.read_bytes()).hexdigest(),
            )
        path = tmp_path / f"{name}.json"
        split_digest = make_manifest(path, descriptor, prepared_fold, role)
        guard = replace(
            binding,
            dataset_id=name,
            group_id=name,
            source_id=name,
            role=role,
            descriptor=descriptor,
            purpose="guard",
            manifest_path=path,
            manifest_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            split_digest=split_digest,
        )
        payload["datasets"].append(guard.to_dict())
    path = tmp_path / "guard-protocol.json"
    path.write_text(json.dumps(payload))
    protocol = load_protocol(path)
    binding = next(b for b in protocol.datasets if b.dataset_id == "guard-dev")
    if not valid:
        with pytest.raises(ValueError, match="fit requires"):
            data.prepare_data_contract(protocol, binding)
        return
    contract = data.prepare_data_contract(protocol, binding)
    _, fold = data.load_research_fold(contract)
    if problem == "ts_forecasting":
        assert fold["train_row_ids"] == list(map(str, range(88)))
        assert fold["evaluation_row_ids"] == list(map(str, range(88, 100)))
        assert not set(map(str, range(100, 120))) & set(fold["evaluation_row_ids"])
    else:
        assert len(fold["y_train"]) == 80
        assert len(fold["y_test"]) == 20


@pytest.mark.parametrize("role, history_end", [("dev", 64), ("final", 72)])
def test_native_series_prediction_sees_only_history(
    protocol_file, tmp_path, monkeypatch, role, history_end
):
    from fedotllm.agents.evolve.evaluation.openml_fold import load_registered_fold
    from fedotllm.agents.evolve.evaluation.quality_registry import get_dataset
    from fedotllm.agents.evolve.research import data

    protocol = load_protocol(protocol_file)
    payload = protocol.to_dict()
    payload["policy"]["guards"] = [
        {"problem": "ts_forecasting", "metric": "mae", "max_loss": 0.1}
    ]
    cache = tmp_path / "examples" / "real_cases" / "data"
    cache.mkdir(parents=True)
    monkeypatch.setenv("EVOLVE_QUALITY_DATA_OFFLINE", "1")
    monkeypatch.setenv("FEDOTLLM_REPO_CACHE", str(tmp_path))
    for index, guard_role in enumerate(("calibration", "dev", "selection", "final")):
        name = "series-" + guard_role
        csv = cache / f"{name}.csv"
        csv.write_text("value\n" + "".join(f"{index * 1000 + t}\n" for t in range(80)))
        descriptor = replace(
            get_dataset("fedot-ts-economic"),
            task_id=name,
            ts_dataset=name,
            target="value",
            data_path=csv.name,
            data_sha256=hashlib.sha256(csv.read_bytes()).hexdigest(),
            forecast_horizon=8,
        )
        manifest = tmp_path / f"{name}.json"
        split_digest = make_manifest(
            manifest, descriptor, load_registered_fold(descriptor), guard_role
        )
        payload["datasets"].append(
            replace(
                protocol.datasets[0],
                dataset_id=name,
                group_id=name,
                source_id=name,
                role=guard_role,
                purpose="guard",
                descriptor=descriptor,
                manifest_path=manifest,
                split_digest=split_digest,
                manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
            ).to_dict()
        )
    protocol_file.write_text(json.dumps(payload))
    protocol = load_protocol(protocol_file)
    binding = next(b for b in protocol.datasets if b.dataset_id == "series-" + role)
    _, fold = data.load_research_fold(data.prepare_data_contract(protocol, binding))

    offset = 1000 if role == "dev" else 3000
    np.testing.assert_array_equal(fold["X_train"], offset + np.arange(history_end))
    np.testing.assert_array_equal(fold["X_test"], offset + np.arange(history_end))
    np.testing.assert_array_equal(
        fold["y_test"], offset + np.arange(history_end, history_end + 8)
    )
    assert fold["evaluation_row_ids"] == [
        str(i) for i in range(history_end, history_end + 8)
    ]
    assert (fold["n_train"], fold["n_test"]) == (history_end, 8)


def test_worker_uses_research_descriptor_not_global_registry(
    protocol_binding, tmp_path
):
    from fedotllm.agents.evolve.research import data, runner
    from fedotllm.agents.evolve.evaluation._fedot_quality_worker import load_worker_fold
    from fedotllm.agents.evolve.evaluation.quality_registry import (
        job_spec,
        load_quality_registry,
    )
    from tests.unit.agents.research.data_utils import digest

    protocol, binding = protocol_binding
    path = tmp_path / "positive-worker-protocol.json"
    path.write_text(
        json.dumps(
            protocol.to_dict()
            | {"baseline_registry_hash": digest(asdict(load_quality_registry()))}
        )
    )
    protocol = load_protocol(path)
    binding = next(b for b in protocol.datasets if b.dataset_id == binding.dataset_id)
    contract = data.prepare_data_contract(protocol, binding)
    spec = job_spec(
        binding.descriptor, registry=runner.registry_for_case(protocol, binding, 11)
    )
    spec.update(
        research_data_contract=contract.to_dict(),
        evaluation_identity=_identity_for(protocol, binding),
        side="stock",
    )
    descriptor, fold = load_worker_fold(spec)
    assert asdict(descriptor) == asdict(binding.descriptor)
    assert fold["n_train"] == 80


def test_source_checkout_is_required_and_r0_equal(protocol_binding, tmp_path):
    from fedotllm.agents.evolve.research.protocol import Revision

    protocol, _ = protocol_binding
    with pytest.raises(ValueError, match="source_checkout"):
        Revision(
            study_id=protocol.study_id,
            proposal_id=None,
            revision_id="r0",
            protocol_hash=protocol.hash,
            source_hash=protocol.source_hash,
            patch_hash="d" * 64,
            checkout_hash=protocol.source_hash,
            checkout=tmp_path,
            source_checkout=tmp_path / "other",
            kind="stock_control",
            candidate=None,
        )


def test_manifest_cannot_relabel_overlapping_official_rows(protocol_binding):
    from fedotllm.agents.evolve.research.data import prepare_data_contract

    protocol, binding = protocol_binding
    raw = json.loads(binding.manifest_path.read_text())
    raw["official_test_row_ids"][0] = "0"
    binding.manifest_path.write_text(json.dumps(raw))
    payload = protocol.to_dict()
    for b in payload["datasets"]:
        if b["dataset_id"] == binding.dataset_id:
            b["manifest_sha256"] = hashlib.sha256(
                binding.manifest_path.read_bytes()
            ).hexdigest()
    protocol.origin_path.write_text(json.dumps(payload))
    protocol = load_protocol(protocol.origin_path)
    binding = next(b for b in protocol.datasets if b.dataset_id == binding.dataset_id)
    with pytest.raises(ValueError, match="overlap"):
        prepare_data_contract(protocol, binding)


def test_fit_must_have_enough_rows_per_class(protocol_binding, prepared_fold):
    from fedotllm.agents.evolve.research.data import prepare_data_contract

    protocol, binding = protocol_binding
    prepared_fold["y_train"][:] = 0
    prepared_fold["y_train"].iloc[:5] = 1
    payload = protocol.to_dict()
    for raw in payload["datasets"]:
        if raw["dataset_id"] == binding.dataset_id:
            raw["split_digest"] = make_manifest(
                binding.manifest_path, binding.descriptor, prepared_fold, "dev"
            )
            raw["manifest_sha256"] = hashlib.sha256(
                binding.manifest_path.read_bytes()
            ).hexdigest()
    protocol.origin_path.write_text(json.dumps(payload))
    protocol = load_protocol(protocol.origin_path)
    binding = next(b for b in protocol.datasets if b.dataset_id == binding.dataset_id)
    with pytest.raises(ValueError, match="five fit rows"):
        prepare_data_contract(protocol, binding)


@pytest.mark.parametrize(
    "problem,n_test", [("classification", 32), ("ts_forecasting", 12)]
)
def test_engineering_smoke_uses_native_fold_and_hashes(
    protocol_payload, tmp_path, monkeypatch, problem, n_test
):
    from fedotllm.agents.evolve.research import data, runner
    from fedotllm.agents.evolve.evaluation.smoke_data import (
        smoke_registry,
        load_smoke_fold,
    )
    from tests.unit.agents.research.data_utils import digest

    registry = smoke_registry()
    descriptor = next(d for d in registry.datasets if d.problem == problem)
    protocol_payload["profile"].update(
        with_tuning=False,
        require_search_ran=False,
        fedot_search_budget_seconds=150,
        timeout_seconds=180,
        watchdog_seconds=600,
    )
    protocol_payload["seeds"] = [42]
    protocol_payload["baseline_registry_hash"] = digest(asdict(registry))
    raw = protocol_payload["datasets"][0]
    raw["descriptor"] = asdict(descriptor)
    if problem == "ts_forecasting":
        raw["purpose"] = "guard"
        protocol_payload["policy"]["guards"] = [
            {"problem": problem, "metric": descriptor.metric, "max_loss": 0.1}
        ]
    manifest = tmp_path / "smoke-manifest.json"
    native_fold = load_smoke_fold(descriptor)
    raw["split_digest"] = make_manifest(
        manifest, descriptor, native_fold, "calibration"
    )
    raw["manifest_path"] = str(manifest)
    raw["manifest_sha256"] = hashlib.sha256(manifest.read_bytes()).hexdigest()
    protocol_payload["datasets"] = [raw]
    path = tmp_path / "smoke-protocol.json"
    path.write_text(json.dumps(protocol_payload))
    protocol = load_protocol(path)
    binding = protocol.datasets[0]
    monkeypatch.setattr(
        data,
        "_load_official_fold",
        lambda _: pytest.fail("smoke must use native loader"),
    )
    contract = data.prepare_data_contract(protocol, binding)
    _, fold = data.load_research_fold(contract)
    assert (fold["n_train"], fold["n_test"]) == (128, n_test)
    if problem == "ts_forecasting":
        np.testing.assert_array_equal(fold["X_test"], native_fold["X_train"])
        np.testing.assert_array_equal(fold["y_test"], native_fold["y_test"])
    spec_registry = runner.registry_for_case(protocol, binding, 42)
    assert (
        spec_registry.timeout_seconds,
        spec_registry.fedot_search_budget_seconds,
        spec_registry.watchdog_seconds,
    ) == (180, 150, 600)
    assert protocol.can_confirm is False


@pytest.mark.parametrize("replacement", [None, [], {"name": "only"}])
def test_malformed_asset_rows_raise_validation_error(protocol_binding, replacement):
    from fedotllm.agents.evolve.research.data import prepare_data_contract

    protocol, binding = protocol_binding
    manifest = json.loads(binding.manifest_path.read_text())
    manifest["assets"] = [replacement]
    binding.manifest_path.write_text(json.dumps(manifest))
    payload = protocol.to_dict()
    for raw in payload["datasets"]:
        if raw["dataset_id"] == binding.dataset_id:
            raw["manifest_sha256"] = hashlib.sha256(
                binding.manifest_path.read_bytes()
            ).hexdigest()
    protocol.origin_path.write_text(json.dumps(payload))
    protocol = load_protocol(protocol.origin_path)
    binding = next(b for b in protocol.datasets if b.dataset_id == binding.dataset_id)
    with pytest.raises(ValueError, match="asset"):
        prepare_data_contract(protocol, binding)


def test_worker_profile_integer_cannot_be_replaced_by_float(protocol_binding, tmp_path):
    from fedotllm.agents.evolve.research import runner, data
    from fedotllm.agents.evolve.evaluation.quality_registry import (
        job_spec,
        load_quality_registry,
    )
    from tests.unit.agents.research.data_utils import digest

    protocol, binding = protocol_binding
    payload = protocol.to_dict() | {
        "baseline_registry_hash": digest(asdict(load_quality_registry()))
    }
    path = tmp_path / "strict-worker-protocol.json"
    path.write_text(json.dumps(payload))
    protocol = load_protocol(path)
    binding = next(b for b in protocol.datasets if b.dataset_id == binding.dataset_id)
    contract = data.prepare_data_contract(protocol, binding)
    spec = job_spec(
        binding.descriptor, registry=runner.registry_for_case(protocol, binding, 11)
    )
    spec.update(
        research_data_contract=contract.to_dict(),
        n_jobs=4.0,
        evaluation_identity={
            "study_id": protocol.study_id,
            "protocol_hash": protocol.hash,
            "role": binding.role,
            "dataset_id": binding.dataset_id,
            "group_id": binding.group_id,
            "split_digest": binding.split_digest,
            "source_hash": protocol.source_hash,
            "environment_hash": protocol.environment_hash,
            "profile_hash": protocol.profile.hash,
            "checkout_hash": protocol.source_hash,
            "seed": 11,
        },
    )
    with pytest.raises(ValueError, match="worker profile"):
        spec["side"] = spec["evaluation_identity"]["side"] = "stock"
        data.data_contract_from_spec(spec, physical_worker=True)


def test_worker_rejects_wrong_imported_checkout_before_loading_fold(
    protocol_binding, tmp_path, monkeypatch
):
    import sys
    from types import ModuleType
    from fedotllm.agents.evolve.research import data
    from fedotllm.agents.evolve.evaluation._fedot_quality_worker import load_worker_fold

    protocol, binding = protocol_binding
    contract = data.prepare_data_contract(protocol, binding)
    checkout = tmp_path / "wrong-checkout"
    module_path = checkout / "fedot" / "api" / "main.py"
    module_path.parent.mkdir(parents=True)
    module_path.write_text("# different FEDOT source\n")
    module = ModuleType("fedot.api.main")
    module.__file__ = str(module_path)
    monkeypatch.setitem(sys.modules, "fedot.api.main", module)
    identity = {
        "study_id": protocol.study_id,
        "protocol_hash": protocol.hash,
        "role": binding.role,
        "dataset_id": binding.dataset_id,
        "group_id": binding.group_id,
        "split_digest": binding.split_digest,
        "source_hash": protocol.source_hash,
        "environment_hash": protocol.environment_hash,
        "profile_hash": protocol.profile.hash,
        "seed": 11,
        "checkout_hash": protocol.source_hash,
    }
    monkeypatch.setattr(
        data,
        "_load_official_fold",
        lambda _: pytest.fail(
            "wrong imported source must fail before data loading or fit"
        ),
    )
    with pytest.raises(ValueError, match="imported checkout"):
        load_worker_fold(
            {
                "research_data_contract": contract.to_dict(),
                "evaluation_identity": identity,
            }
        )


def _identity_for(protocol, binding):
    return {
        "study_id": protocol.study_id,
        "protocol_hash": protocol.hash,
        "role": binding.role,
        "dataset_id": binding.dataset_id,
        "group_id": binding.group_id,
        "split_digest": binding.split_digest,
        "source_hash": protocol.source_hash,
        "environment_hash": protocol.environment_hash,
        "profile_hash": protocol.profile.hash,
        "checkout_hash": protocol.source_hash,
        "seed": 11,
        "side": "stock",
    }


def test_parent_concurrent_validation_never_enters_global_offline_scopes(
    protocol_binding, prepared_fold, monkeypatch
):
    import socket
    import urllib.request
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event, Lock
    from fedotllm.agents.evolve.research import data
    from fedotllm.agents.evolve.evaluation.openml_fold import (
        _measurement_network_policy,
    )

    protocol, binding = protocol_binding
    contract = data.prepare_data_contract(protocol, binding)
    spec = {
        "research_data_contract": contract.to_dict(),
        "evaluation_identity": _identity_for(protocol, binding),
    }
    monkeypatch.setenv("EVOLVE_QUALITY_DATA_OFFLINE", "1")
    original = (socket.socket.connect, urllib.request.urlopen)
    entered, first_exited = Event(), Event()
    lock, calls = Lock(), []

    def loader(_):
        with lock:
            index = len(calls)
            calls.append(index)
        with _measurement_network_policy():
            if index == 0:
                assert entered.wait(5)
            else:
                entered.set()
                assert first_exited.wait(5)
                assert socket.socket.connect is not original[0]
        if index == 0:
            first_exited.set()
        return prepared_fold

    monkeypatch.setattr(data, "_load_official_fold", loader)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(data.data_contract_from_spec, spec) for _ in range(2)]
        errors = [f.exception() for f in futures]
    assert calls == [], f"parent entered offline scopes: {calls}, errors={errors}"
    assert errors == [None, None]
    assert (socket.socket.connect, urllib.request.urlopen) == original


def test_manifest_hash_and_parse_use_same_bytes(protocol_binding, monkeypatch):
    from pathlib import Path
    from fedotllm.agents.evolve.research import data

    protocol, binding = protocol_binding
    original = Path.read_text

    def replaced(path, *args, **kwargs):
        if path == binding.manifest_path:
            return '{"replaced": true}'
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", replaced)
    assert (
        data.prepare_data_contract(protocol, binding).binding_id == binding.dataset_id
    )


@pytest.mark.parametrize("mutation", ["missing_source", "seed", "tuning", "side"])
def test_worker_rejects_incomplete_or_altered_native_spec_before_construction(
    protocol_binding, tmp_path, monkeypatch, mutation
):
    import sys
    from types import ModuleType
    from fedotllm.agents.evolve.research import data, runner
    from fedotllm.agents.evolve.evaluation import _fedot_quality_worker as worker
    from fedotllm.agents.evolve.evaluation.quality_registry import (
        job_spec,
        load_quality_registry,
    )
    from tests.unit.agents.research.data_utils import digest

    protocol, binding = protocol_binding
    payload = protocol.to_dict() | {
        "baseline_registry_hash": digest(asdict(load_quality_registry()))
    }
    path = tmp_path / "native-protocol.json"
    path.write_text(json.dumps(payload))
    protocol = load_protocol(path)
    binding = next(b for b in protocol.datasets if b.dataset_id == binding.dataset_id)
    contract = data.prepare_data_contract(protocol, binding)
    spec = job_spec(
        binding.descriptor, registry=runner.registry_for_case(protocol, binding, 11)
    )
    spec.update(
        research_data_contract=contract.to_dict(),
        evaluation_identity=_identity_for(protocol, binding),
        side="stock",
    )
    if mutation == "missing_source":
        del spec["source_dataset"]
    elif mutation == "seed":
        spec["seed"] = 999
    elif mutation == "tuning":
        spec["with_tuning"] = False
    else:
        spec["side"] = "patch"
    monkeypatch.setattr(data, "verify_worker_checkout", lambda _: None)
    module = ModuleType("fedot.api.main")
    module.Fedot = lambda **kwargs: pytest.fail("Fedot must not be constructed")
    monkeypatch.setitem(sys.modules, "fedot.api.main", module)
    monkeypatch.setattr(worker, "configure_worker_runtime", lambda out: {})
    spec_path, out = tmp_path / "spec.json", tmp_path / "result.json"
    spec_path.write_text(json.dumps(spec))
    assert worker.main(["--spec-json", str(spec_path), "--out", str(out)]) != 0
    result = json.loads(out.read_text())
    assert ("worker side" if mutation == "side" else "worker profile") in result[
        "detail"
    ]
