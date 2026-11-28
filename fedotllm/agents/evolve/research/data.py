"""Authenticated prepared folds and deterministic train-only research splits.

Manifest ``prepared-official-fold-v1`` pins descriptor, nonredirected assets,
ordered official row IDs, partition content digests, and the deterministic
``split`` with fit/evaluation row IDs plus their content digests. Digests use
canonical JSON; frames include columns, dtypes, values (missing values as null).
Official evaluation content is read/hashed only for FINAL (or native smoke).
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict
from pathlib import Path

from fedotllm.agents.evolve.evaluation.quality_registry import QualityDataset
from fedotllm.agents.evolve.evaluation.smoke_data import SMOKE_IDENTITY, load_smoke_fold
from fedotllm.agents.evolve.research.protocol import (
    ARTIFACT_ONLY_OBSERVATIONS,
    AssetReference,
    DataContract,
    DatasetBinding,
    StudyProtocol,
    TrainProfile,
    load_protocol,
)

PARTITION_SEED = 20261107


def _digest(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def _regular(path):
    path = Path(path)
    if (
        not path.is_absolute()
        or ".." in path.parts
        or not path.is_file()
        or any(p.is_symlink() for p in (path, *path.parents))
    ):
        raise ValueError(f"prepared regular nonredirected file required: {path}")
    return path


def _content_hash(x, y, ids):
    import pandas as pd

    def frame(value):
        value = pd.DataFrame(value).reset_index(drop=True)
        return {
            "columns": [str(c) for c in value.columns],
            "dtypes": [str(d) for d in value.dtypes],
            "values": value.astype(object).where(pd.notna(value), None).values.tolist(),
        }

    return _digest({"row_ids": list(ids), "X": frame(x), "y": frame(y)})


def _take(value, indices):
    return (
        value.iloc[indices].reset_index(drop=True)
        if hasattr(value, "iloc")
        else value[indices]
    )


def _load_official_fold(descriptor):
    # No fallback that could download, repair or replace prepared assets.
    if os.environ.get("EVOLVE_QUALITY_DATA_OFFLINE") != "1":
        raise ValueError(
            "research requires EVOLVE_QUALITY_DATA_OFFLINE=1 and prepared official assets"
        )
    from fedotllm.agents.evolve.evaluation.openml_fold import load_registered_fold

    return load_registered_fold(descriptor)


def _rows(raw, name):
    values = raw[name]
    if (
        not isinstance(values, list)
        or not values
        or any(not isinstance(v, str) or not v for v in values)
        or len(set(values)) != len(values)
    ):
        raise ValueError(f"{name} requires unique string row IDs")
    return values


def _manifest(protocol, binding):
    if binding not in protocol.datasets:
        raise ValueError("binding is not in protocol")
    path = _regular(binding.manifest_path)
    manifest_bytes = path.read_bytes()
    if hashlib.sha256(manifest_bytes).hexdigest() != binding.manifest_sha256:
        raise ValueError("manifest hash mismatch")
    raw = json.loads(manifest_bytes)
    expected = {
        "schema_version",
        "format",
        "descriptor",
        "assets",
        "official_train_row_ids",
        "official_test_row_ids",
        "official_train_content_hash",
        "official_test_content_hash",
        "split",
        "fit_content_hash",
        "evaluation_content_hash",
    }
    if (
        not isinstance(raw, dict)
        or set(raw) != expected
        or type(raw["schema_version"]) is not int
        or raw["schema_version"] != 1
        or raw["format"] != "prepared-official-fold-v1"
    ):
        raise ValueError("unsupported prepared manifest schema")
    if _digest(raw["descriptor"]) != _digest(asdict(binding.descriptor)):
        raise ValueError("manifest descriptor mismatch")
    if not isinstance(raw["assets"], list) or not raw["assets"]:
        raise ValueError("manifest requires prepared assets")
    if any(
        not isinstance(asset, dict) or set(asset) != {"name", "path", "sha256"}
        for asset in raw["assets"]
    ):
        raise ValueError("asset requires exactly name, path and sha256")
    assets = tuple(AssetReference(**asset) for asset in raw["assets"])
    if len({a.name for a in assets}) != len(assets) or len(
        {a.path for a in assets}
    ) != len(assets):
        raise ValueError("duplicate prepared asset")
    for asset in assets:
        if (
            hashlib.sha256(_regular(asset.path).read_bytes()).hexdigest()
            != asset.sha256
        ):
            raise ValueError(f"asset hash mismatch: {asset.path}")
    train, test = (
        _rows(raw, "official_train_row_ids"),
        _rows(raw, "official_test_row_ids"),
    )
    if set(train) & set(test):
        raise ValueError("official row IDs overlap")
    if (
        not isinstance(raw["split"], dict)
        or set(raw["split"]) != {"fit_row_ids", "evaluation_row_ids"}
        or _digest(raw["split"]) != binding.split_digest
    ):
        raise ValueError("split digest mismatch")
    return raw, assets


def _split(protocol, binding, raw):
    import numpy as np
    from sklearn.model_selection import ShuffleSplit, StratifiedShuffleSplit

    descriptor = binding.descriptor
    smoke = descriptor.source == SMOKE_IDENTITY
    fold = load_smoke_fold(descriptor) if smoke else _load_official_fold(descriptor)
    train_ids, test_ids = raw["official_train_row_ids"], raw["official_test_row_ids"]
    n = len(train_ids)
    if len(fold["X_train"]) != n or len(fold["y_train"]) != n:
        raise ValueError("official train row count mismatch")
    if (
        _content_hash(fold["X_train"], fold["y_train"], train_ids)
        != raw["official_train_content_hash"]
    ):
        raise ValueError("official train content hash mismatch")
    forecasting = descriptor.problem == "ts_forecasting"
    external = binding.role == "final" or smoke
    if external:
        fit = np.arange(n)
        x_eval, y_eval, evaluation_ids = fold["X_test"], fold["y_test"], test_ids
        if forecasting and len(test_ids) != descriptor.forecast_horizon:
            raise ValueError("official forecasting target count differs from horizon")
        if forecasting and not smoke:
            valid_features = np.array_equal(x_eval, fold["X_train"])
        else:
            valid_features = len(x_eval) == len(test_ids)
        if (
            not valid_features
            or len(y_eval) != len(test_ids)
            or _content_hash(x_eval, y_eval, test_ids)
            != raw["official_test_content_hash"]
        ):
            raise ValueError("official evaluation content hash mismatch")
    else:
        if descriptor.problem == "classification":
            splitter = StratifiedShuffleSplit(
                n_splits=1, test_size=0.2, random_state=PARTITION_SEED
            )
            fit, evaluation = next(splitter.split(fold["X_train"], fold["y_train"]))
        elif descriptor.problem == "regression":
            splitter = ShuffleSplit(
                n_splits=1, test_size=0.2, random_state=PARTITION_SEED
            )
            fit, evaluation = next(splitter.split(fold["X_train"]))
        else:
            horizon = descriptor.forecast_horizon
            fit, evaluation = np.arange(n - horizon), np.arange(n - horizon, n)
        x_eval, y_eval = (
            _take(fold["X_train"], evaluation),
            _take(fold["y_train"], evaluation),
        )
        evaluation_ids = [train_ids[i] for i in evaluation]
    x_fit, y_fit = _take(fold["X_train"], fit), _take(fold["y_train"], fit)
    fit_ids = [train_ids[i] for i in fit]
    actual_split = {"fit_row_ids": fit_ids, "evaluation_row_ids": evaluation_ids}
    if actual_split != raw["split"]:
        raise ValueError("actual deterministic split differs from manifest")
    if descriptor.problem == "classification":
        classes, counts = np.unique(np.asarray(y_fit), return_counts=True)
        if (
            len(classes) < 2
            or min(counts) < 5
            or set(classes) != set(np.unique(np.asarray(y_eval)))
        ):
            raise ValueError(
                "classification requires five fit rows per class and all evaluation classes"
            )
    elif descriptor.problem == "regression":
        if len(y_fit) <= 5:
            raise ValueError("regression fit requires more than five rows")
    elif len(y_fit) <= 3 * descriptor.forecast_horizon:
        raise ValueError("forecasting fit requires more than three horizons of history")
    for key, x, y, ids in (
        ("fit_content_hash", x_fit, y_fit, fit_ids),
        ("evaluation_content_hash", x_eval, y_eval, evaluation_ids),
    ):
        if _content_hash(x, y, ids) != raw[key]:
            raise ValueError(f"{key} mismatch")
    return {
        "X_train": x_fit,
        "y_train": y_fit,
        # V1 authenticates the stored partition above. FEDOT forecasting consumes
        # the fit history as prediction input and scores only the held-out targets.
        "X_test": x_fit if forecasting else x_eval,
        "y_test": y_eval,
        "n_train": len(y_fit),
        "n_test": len(y_eval),
        "train_row_ids": fit_ids,
        "evaluation_row_ids": evaluation_ids,
        "forecast_horizon": descriptor.forecast_horizon,
        "loader": "research-prepared-official-fold-v1",
    }


def prepare_data_contract(
    protocol: StudyProtocol, binding: DatasetBinding, *, validate_fold: bool = True
) -> DataContract:
    if protocol.origin_path is None:
        raise ValueError("protocol requires its approved manifest path")
    authenticated = load_protocol(protocol.origin_path)
    if authenticated != protocol:
        raise ValueError("protocol differs from its approved manifest")
    raw, assets = _manifest(protocol, binding)
    if validate_fold:
        _split(protocol, binding, raw)
    return DataContract(
        protocol_path=protocol.origin_path,
        protocol_hash=protocol.hash,
        binding_id=binding.dataset_id,
        role=binding.role,
        manifest_path=binding.manifest_path,
        manifest_sha256=binding.manifest_sha256,
        split_digest=binding.split_digest,
        descriptor=binding.descriptor,
        assets=assets,
        fit_row_ids=tuple(raw["split"]["fit_row_ids"]),
        evaluation_row_ids=tuple(raw["split"]["evaluation_row_ids"]),
        fit_content_hash=raw["fit_content_hash"],
        evaluation_content_hash=raw["evaluation_content_hash"],
    )


def data_contract_from_spec(
    spec: dict, *, physical_worker: bool = False
) -> DataContract:
    try:
        raw = spec["research_data_contract"]
        protocol = load_protocol(_regular(raw["protocol_path"]))
        binding = next(
            b for b in protocol.datasets if b.dataset_id == raw["binding_id"]
        )
        contract = prepare_data_contract(protocol, binding, validate_fold=False)
        if raw != contract.to_dict():
            raise ValueError("serialized data contract differs from approved protocol")
        identity = spec["evaluation_identity"]
        expected = {
            "study_id": protocol.study_id,
            "protocol_hash": protocol.hash,
            "role": binding.role,
            "dataset_id": binding.dataset_id,
            "group_id": binding.group_id,
            "split_digest": binding.split_digest,
            "source_hash": protocol.source_hash,
            "environment_hash": protocol.environment_hash,
            "profile_hash": protocol.profile.hash,
        }
        if (
            any(identity.get(k) != v for k, v in expected.items())
            or type(identity.get("seed")) is not int
            or identity["seed"] not in protocol.seeds
        ):
            raise ValueError("evaluation identity differs from data contract")
        if physical_worker:
            if protocol.mode == "research":
                from .runtime import verify_runtime

                verify_runtime(protocol.environment_hash)
            if spec.get("side") not in ("stock", "patch") or spec.get(
                "side"
            ) != identity.get("side"):
                raise ValueError("worker side differs from evaluation identity")
            from fedotllm.agents.evolve.evaluation.quality_registry import job_spec
            from fedotllm.agents.evolve.research.runner import registry_for_case

            try:
                expected_spec = job_spec(
                    binding.descriptor,
                    registry=registry_for_case(protocol, binding, identity["seed"]),
                )
            except ValueError as exc:
                raise ValueError(
                    "worker profile cannot authenticate baseline registry"
                ) from exc
            if protocol.schema_version >= 2:
                expected_spec["observation_policy"] = ARTIFACT_ONLY_OBSERVATIONS
                if any(
                    key in spec
                    for key in (
                        "fedot_trace_dir",
                        "process_trace_dir",
                        "stack_dump_interval_seconds",
                    )
                ):
                    raise ValueError(
                        "research worker observation policy allows artifacts only"
                    )
            if not set(expected_spec).issubset(spec) or _digest(
                {key: spec[key] for key in expected_spec}
            ) != _digest(expected_spec):
                raise ValueError("worker profile differs from approved protocol")
        return contract
    except (KeyError, StopIteration, TypeError, AttributeError) as exc:
        raise ValueError("invalid research worker contract") from exc


def verify_worker_checkout(spec: dict) -> str:
    """Worker-only check of the source actually supplying the imported FEDOT API."""
    import sys
    from fedotllm.agents.evolve.execution.checkout import source_fingerprint

    module = sys.modules.get("fedot.api.main")
    module_file = getattr(module, "__file__", None)
    if not module_file:
        raise ValueError(
            "research imported checkout requires a physical FEDOT API module"
        )
    module_path = _regular(module_file)
    if module_path.parts[-3:] != ("fedot", "api", "main.py"):
        raise ValueError("research imported checkout has an unexpected FEDOT API path")
    actual_hash = source_fingerprint(module_path.parents[2])
    if actual_hash != spec.get("evaluation_identity", {}).get("checkout_hash"):
        raise ValueError("research imported checkout fingerprint mismatch")
    return actual_hash


def load_research_fold(contract: DataContract) -> tuple[QualityDataset, dict]:
    protocol = load_protocol(_regular(contract.protocol_path))
    binding = next(
        (b for b in protocol.datasets if b.dataset_id == contract.binding_id), None
    )
    if binding is None:
        raise ValueError("unknown research binding")
    # Rebuild from authenticated source rather than trusting caller-created carriers.
    raw, assets = _manifest(protocol, binding)
    expected = DataContract(
        protocol.origin_path,
        protocol.hash,
        binding.dataset_id,
        binding.role,
        binding.manifest_path,
        binding.manifest_sha256,
        binding.split_digest,
        binding.descriptor,
        assets,
        tuple(raw["split"]["fit_row_ids"]),
        tuple(raw["split"]["evaluation_row_ids"]),
        raw["fit_content_hash"],
        raw["evaluation_content_hash"],
    )
    if contract != expected:
        raise ValueError("research contract mismatch")
    return binding.descriptor, _split(protocol, binding, raw)


def train_profile(binding: DatasetBinding, fold: dict) -> TrainProfile:
    """Only the supplied fit partition can contribute profiling statistics."""
    import numpy as np
    import pandas as pd

    x = pd.DataFrame(fold["X_train"])
    y = np.asarray(fold["y_train"])
    return TrainProfile(
        dataset_id=binding.dataset_id,
        n_train=len(y),
        n_features=x.shape[1],
        n_classes=len(np.unique(y))
        if binding.descriptor.problem == "classification"
        else 0,
        missing_fraction=float(x.isna().to_numpy().mean()),
        categorical_features=sum(
            not pd.api.types.is_numeric_dtype(dtype) for dtype in x.dtypes
        ),
        constant_features=int((x.nunique(dropna=False) <= 1).sum()),
        forecast_horizon=binding.descriptor.forecast_horizon,
    )
