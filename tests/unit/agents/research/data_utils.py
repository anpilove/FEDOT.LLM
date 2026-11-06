"""Physical prepared-data fixtures, independent of the production splitter."""

import hashlib
import json
from dataclasses import asdict

import numpy as np
import pandas as pd
from sklearn.model_selection import ShuffleSplit, StratifiedShuffleSplit


def digest(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def content_hash(x, y, ids):
    def frame(value):
        value = pd.DataFrame(value).reset_index(drop=True)
        return {
            "columns": [str(c) for c in value.columns],
            "dtypes": [str(d) for d in value.dtypes],
            "values": value.astype(object).where(pd.notna(value), None).values.tolist(),
        }

    return digest({"row_ids": list(map(str, ids)), "X": frame(x), "y": frame(y)})


def take(values, indices):
    return (
        values.iloc[indices].reset_index(drop=True)
        if hasattr(values, "iloc")
        else values[indices]
    )


def make_manifest(path, descriptor, fold, role):
    n_train, n_test = len(fold["y_train"]), len(fold["y_test"])
    train_ids, test_ids = (
        list(map(str, range(n_train))),
        list(map(str, range(n_train, n_train + n_test))),
    )
    if role == "final" or descriptor.source.startswith("controller-smoke-"):
        fit, evaluate = np.arange(n_train), None
        fit_ids, evaluate_ids = train_ids, test_ids
        x_eval, y_eval = fold["X_test"], fold["y_test"]
    else:
        if descriptor.problem == "ts_forecasting":
            fit = np.arange(n_train - descriptor.forecast_horizon)
            evaluate = np.arange(n_train - descriptor.forecast_horizon, n_train)
        else:
            splitter = (
                StratifiedShuffleSplit
                if descriptor.problem == "classification"
                else ShuffleSplit
            )
            fit, evaluate = next(
                splitter(n_splits=1, test_size=0.2, random_state=20261107).split(
                    fold["X_train"], fold["y_train"]
                )
            )
        fit_ids = [train_ids[i] for i in fit]
        evaluate_ids = [train_ids[i] for i in evaluate]
        x_eval, y_eval = (
            take(fold["X_train"], evaluate),
            take(fold["y_train"], evaluate),
        )
    split = {"fit_row_ids": fit_ids, "evaluation_row_ids": evaluate_ids}
    asset = path.with_suffix(".asset")
    asset.write_text(
        json.dumps(
            {
                "official_train_row_ids": train_ids,
                "official_test_row_ids": test_ids,
                "partitions": {
                    name: {
                        "features": pd.DataFrame(fold[f"X_{name}"]).to_json(
                            orient="split"
                        ),
                        "targets": pd.DataFrame(fold[f"y_{name}"]).to_json(
                            orient="split"
                        ),
                    }
                    for name in ("train", "test")
                },
            },
            sort_keys=True,
        )
    )
    payload = {
        "schema_version": 1,
        "format": "prepared-official-fold-v1",
        "descriptor": asdict(descriptor),
        "assets": [
            {
                "name": "prepared",
                "path": str(asset),
                "sha256": hashlib.sha256(asset.read_bytes()).hexdigest(),
            }
        ],
        "official_train_row_ids": train_ids,
        "official_test_row_ids": test_ids,
        "official_train_content_hash": content_hash(
            fold["X_train"], fold["y_train"], train_ids
        ),
        "official_test_content_hash": content_hash(
            fold["X_test"], fold["y_test"], test_ids
        ),
        "split": split,
        "fit_content_hash": content_hash(
            take(fold["X_train"], fit), take(fold["y_train"], fit), fit_ids
        ),
        "evaluation_content_hash": content_hash(x_eval, y_eval, evaluate_ids),
    }
    path.write_text(json.dumps(payload))
    return digest(split)


def prepared_fold():
    return {
        "X_train": pd.DataFrame({"a": np.arange(100), "b": np.arange(100) * 2}),
        "y_train": pd.Series(np.tile([0, 1], 50)),
        "X_test": pd.DataFrame(
            {"a": np.arange(100, 120), "b": np.arange(100, 120) * 2}
        ),
        "y_test": pd.Series(np.tile([0, 1], 10)),
        "n_train": 100,
        "n_test": 20,
        "loader": "prepared-fixture",
    }


def bind_protocol(protocol_payload, tmp_path, monkeypatch, prepared_fold):
    from fedotllm.agents.evolve.research.protocol import load_protocol
    from fedotllm.agents.evolve.research import data

    monkeypatch.setattr(data, "_load_official_fold", lambda descriptor: prepared_fold)
    import sys
    from types import ModuleType
    from fedotllm.agents.evolve.execution.checkout import source_fingerprint

    source = tmp_path / "prepared-fedot-source"
    module_path = source / "fedot" / "api" / "main.py"
    module_path.parent.mkdir(parents=True)
    module_path.write_text("# controlled FEDOT boundary source\n")
    module = ModuleType("fedot.api.main")
    module.__file__ = str(module_path)
    monkeypatch.setitem(sys.modules, "fedot.api.main", module)
    protocol_payload["source_hash"] = source_fingerprint(source)
    for raw in protocol_payload["datasets"]:
        from fedotllm.agents.evolve.evaluation.quality_registry import QualityDataset

        descriptor = QualityDataset(**raw["descriptor"])
        path = tmp_path / f"{raw['dataset_id']}.json"
        raw["split_digest"] = make_manifest(
            path, descriptor, prepared_fold, raw["role"]
        )
        raw["manifest_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    path = tmp_path / "study.json"
    path.write_text(json.dumps(protocol_payload))
    protocol = load_protocol(path)
    return protocol, next(b for b in protocol.datasets if b.role == "dev")
