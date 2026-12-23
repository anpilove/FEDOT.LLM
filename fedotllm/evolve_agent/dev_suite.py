"""DEV sanity benchmark suite for EvolveAgent: strictly disjoint from TabArena-v0.1.

Supports three task suites:
- ``openml``: 6 clean IID real-world OpenML datasets already cached offline in
  ``~/scikit_learn_data/openml``, verified against ``TABARENA_DENYLIST`` (all
  51 TabArena-v0.1 Lite & Full datasets) for 0% overlap. (``electricity`` was
  intentionally excluded due to temporal autocorrelation leakage.)
- ``synthetic``: deterministic procedural NumPy/Pandas fallback for CI/unit
  tests or machines without a local OpenML cache.
- ``domain``: custom team-specific CSV/Parquet datasets loaded from a directory
  containing ``manifest.json`` (for ``--mode domain`` specialization).

Also provides Stage 0 contract/edge-case smoke tasks for fast pre-screening.
"""
import hashlib
import json
import os
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# Complete 51-dataset denylist from TabArena-v0.1 (Lite & Full share the same 51 tasks) + aliases.
TABARENA_DENYLIST: frozenset[str] = frozenset(
    name.lower()
    for name in (
        "airfoil_self_noise",
        "anneal",
        "APSFailure",
        "Bank_Customer_Churn",
        "blood-transfusion-service-center",
        "coil2000_insurance_policies",
        "credit-g",
        "customer_satisfaction_in_airline",
        "Diabetes130US",
        "E-CommereShippingData",
        "Food_Delivery_Time",
        "hazelnut-spread-contaminant-detection",
        "heloc",
        "houses",
        "california_housing",
        "in_vehicle_coupon_recommendation",
        "kddcup09_appetency",
        "maternal_health_risk",
        "MIC",
        "online_shoppers_intention",
        "polish_companies_bankruptcy",
        "QSAR-TID-11",
        "SDSS17",
        "splice",
        "superconductivity",
        "Amazon_employee_access",
        "Another-Dataset-on-used-Fiat-500",
        "bank-marketing",
        "Bioresponse",
        "churn",
        "concrete_compressive_strength",
        "credit_card_clients_default",
        "diabetes",
        "diamonds",
        "Fitness_Club",
        "GiveMeSomeCredit",
        "healthcare_insurance_expenses",
        "hiva_agnostic",
        "HR_Analytics_Job_Change_of_Data_Scientists",
        "Is-this-a-good-customer",
        "Marketing_Campaign",
        "miami_housing",
        "NATICUSdroid",
        "physiochemical_protein",
        "qsar-biodeg",
        "QSAR_fish_toxicity",
        "seismic-bumps",
        "students_dropout_and_academic_success",
        "taiwanese_bankruptcy_prediction",
        "website_phishing",
        "wine_quality",
        "jm1",
    )
)

OPENML_SPECS: dict[str, dict[str, Any]] = {
    "spambase": {
        "data_id": 44,
        "task": "binary",
        "metric_name": "roc_auc",
        "higher_is_better": True,
        "max_rows": None,
    },
    "kr-vs-kp": {
        "data_id": 3,
        "task": "binary",
        "metric_name": "roc_auc",
        "higher_is_better": True,
        "max_rows": None,
    },
    "pendigits": {
        "data_id": 32,
        "task": "multiclass",
        "metric_name": "log_loss",
        "higher_is_better": False,
        "max_rows": None,
    },
    "cmc": {
        "data_id": 23,
        "task": "multiclass",
        "metric_name": "log_loss",
        "higher_is_better": False,
        "max_rows": None,
    },
    "abalone": {
        "data_id": 44956,
        "task": "regression",
        "metric_name": "rmse",
        "higher_is_better": False,
        "max_rows": None,
    },
    "Moneyball": {
        "data_id": 41021,
        "task": "regression",
        "metric_name": "rmse",
        "higher_is_better": False,
        "max_rows": None,
    },
}

OPENML_FAST_TASKS = ("spambase", "cmc", "abalone")
OPENML_FULL_TASKS = ("spambase", "kr-vs-kp", "pendigits", "cmc", "abalone", "Moneyball")

# Realistic, non-ceiling, slot-aligned 8-task DEV-v2 suite (3 binary, 3 multiclass, 2 regression).
# Size span 1.2K..58.3K rows, 5..800 features, mixed categoricals + real NaNs.
# Verified 0% overlap with TabArena-v0.1, local_smoke_holdout, sealed_mvp_1h, and DEV-v1.
OPENML_V2_SPECS: dict[str, dict[str, Any]] = {
    "adult": {
        "data_id": 1590,
        "task": "binary",
        "metric_name": "roc_auc",
        "higher_is_better": True,
        "max_rows": None,
        "has_categorical": True,
        "has_missing": True,
    },
    "jasmine": {
        "data_id": 41143,
        "task": "binary",
        "metric_name": "roc_auc",
        "higher_is_better": True,
        "max_rows": None,
        "has_categorical": True,
        "has_missing": False,
    },
    "MagicTelescope": {
        "data_id": 1120,
        "task": "binary",
        "metric_name": "roc_auc",
        "higher_is_better": True,
        "max_rows": None,
        "has_categorical": False,
        "has_missing": False,
    },
    "steel-plates-fault": {
        "data_id": 40982,
        "task": "multiclass",
        "metric_name": "log_loss",
        "higher_is_better": False,
        "max_rows": None,
        "has_categorical": False,
        "has_missing": False,
    },
    "fabert": {
        "data_id": 41164,
        "task": "multiclass",
        "metric_name": "log_loss",
        "higher_is_better": False,
        "max_rows": None,
        "has_categorical": False,
        "has_missing": False,
    },
    "volkert": {
        "data_id": 41166,
        "task": "multiclass",
        "metric_name": "log_loss",
        "higher_is_better": False,
        "max_rows": None,
        "has_categorical": False,
        "has_missing": False,
    },
    "socmob": {
        "data_id": 44987,
        "task": "regression",
        "metric_name": "rmse",
        "higher_is_better": False,
        "max_rows": None,
        "has_categorical": True,
        "has_missing": False,
    },
    "Ailerons": {
        "data_id": 44137,
        "task": "regression",
        "metric_name": "rmse",
        "higher_is_better": False,
        "max_rows": None,
        "has_categorical": False,
        "has_missing": False,
    },
}

OPENML_V2_FAST_TASKS = ("jasmine", "steel-plates-fault", "socmob", "Ailerons")
OPENML_V2_FULL_TASKS = (
    "adult",
    "jasmine",
    "MagicTelescope",
    "steel-plates-fault",
    "fabert",
    "volkert",
    "socmob",
    "Ailerons",
)

# Strictly held-out local OpenML verification suite:
# 0% overlap with TABARENA_DENYLIST and 0% overlap with OPENML_SPECS (DEV).
OPENML_HOLDOUT_SPECS: dict[str, dict[str, Any]] = {
    "credit-approval": {
        "data_id": 29,
        "task": "binary",
        "metric_name": "roc_auc",
        "higher_is_better": True,
        "max_rows": None,
    },
    "kc1": {
        "data_id": 1067,
        "task": "binary",
        "metric_name": "roc_auc",
        "higher_is_better": True,
        "max_rows": None,
    },
    "vehicle": {
        "data_id": 54,
        "task": "multiclass",
        "metric_name": "log_loss",
        "higher_is_better": False,
        "max_rows": None,
    },
    "mfeat-fourier": {
        "data_id": 14,
        "task": "multiclass",
        "metric_name": "log_loss",
        "higher_is_better": False,
        "max_rows": None,
    },
    "energy_efficiency": {
        "data_id": 44960,
        "task": "regression",
        "metric_name": "rmse",
        "higher_is_better": False,
        "max_rows": None,
    },
    "forest_fires": {
        "data_id": 44962,
        "task": "regression",
        "metric_name": "rmse",
        "higher_is_better": False,
        "max_rows": None,
    },
}

OPENML_HOLDOUT_TASKS = (
    "credit-approval",
    "kc1",
    "vehicle",
    "mfeat-fourier",
    "energy_efficiency",
    "forest_fires",
)

HOLDOUT_DENYLIST: frozenset[str] = frozenset(name.lower() for name in OPENML_HOLDOUT_TASKS)

SYNTHETIC_FAST_TASKS = ("binary_mixed", "multiclass_mixed", "regression_nonlinear")
SYNTHETIC_FULL_TASKS = (
    "binary_mixed",
    "binary_imbalanced",
    "multiclass_mixed",
    "regression_nonlinear",
    "regression_highdim",
)
SYNTHETIC_HOLDOUT_TASKS = (
    "holdout_binary_shifted",
    "holdout_multiclass_unbalanced",
    "holdout_regression_interactions",
)

TASK_ORDER = SYNTHETIC_FULL_TASKS
FAST_TASKS = ("binary_mixed", "regression_nonlinear")


def assert_not_tabarena(dataset_name: str) -> None:
    if dataset_name.strip().lower() in TABARENA_DENYLIST:
        raise ValueError(
            f"Refusing to load TabArena held-out dataset {dataset_name!r} inside DEV suite"
        )


def _normalize_dataset_key(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(name).lower())


def validate_dataset_registry(registry_path: Path | None = None) -> dict[str, Any]:
    """Verify 0% overlap across dev, exposed_ref, and sealed_mvp_1h tiers."""
    path = (
        Path(registry_path)
        if registry_path is not None
        else Path(__file__).resolve().parents[2] / "dataset_registry.json"
    )
    data = json.loads(path.read_text(encoding="utf-8"))
    tiers = data.get("tiers") or {}
    checked_tiers = ("dev", "dev_v2", "exposed_ref", "sealed_mvp_1h")
    counts: dict[str, int] = {}
    seen_norm: dict[str, tuple[str, str]] = {}
    seen_family: dict[str, tuple[str, str]] = {}
    seen_did: dict[str, tuple[str, str]] = {}
    collisions: list[str] = []

    for tier in checked_tiers:
        if tier not in tiers:
            continue
        entries = (tiers.get(tier) or {}).get("datasets") or []
        counts[tier] = len(entries)
        for entry in entries:
            ds_name = str(entry.get("dataset_name") or "")
            norm = _normalize_dataset_key(ds_name)
            family = str(entry.get("source_family_id") or "").strip().lower()
            did = entry.get("openml_did")

            if norm:
                prev = seen_norm.get(norm)
                if prev is not None and prev[0] != tier:
                    collisions.append(f"name '{ds_name}' ({tier}) collides with '{prev[1]}' ({prev[0]})")
                else:
                    seen_norm[norm] = (tier, ds_name)
            if family:
                prev = seen_family.get(family)
                if prev is not None and prev[0] != tier:
                    collisions.append(f"source_family_id '{family}' ({tier}) collides with {prev[0]}:{prev[1]}")
                else:
                    seen_family[family] = (tier, ds_name)
            if did is not None:
                did_key = str(did).strip()
                prev = seen_did.get(did_key)
                if prev is not None and prev[0] != tier:
                    collisions.append(f"openml_did '{did_key}' ({tier}:{ds_name}) collides with {prev[0]}:{prev[1]}")
                else:
                    seen_did[did_key] = (tier, ds_name)

    if collisions:
        raise ValueError(
            "dataset_registry.json tier overlap detected: " + "; ".join(collisions[:10])
        )
    return {"valid": True, "registry_path": str(path), "counts": counts}


def _resolve_openml_home(data_home: Path | None = None) -> Path:
    if data_home is not None:
        return Path(data_home)
    env_home = os.environ.get("SCIKIT_LEARN_DATA")
    if env_home:
        return Path(env_home)
    return Path.home() / "scikit_learn_data"


def openml_cache_available(data_home: Path | None = None) -> bool:
    """Return True if all 6 disjoint IID OpenML DEV datasets are cached locally (offline)."""
    base = _resolve_openml_home(data_home)
    meta_dir = base / "openml" / "openml.org" / "api" / "v1" / "json" / "data"
    if not meta_dir.is_dir():
        return False
    return all((meta_dir / f"{spec['data_id']}.gz").is_file() for spec in OPENML_SPECS.values())


def openml_holdout_cache_available(data_home: Path | None = None) -> bool:
    """Return True if all 6 disjoint OpenML holdout datasets are cached locally (offline)."""
    base = _resolve_openml_home(data_home)
    meta_dir = base / "openml" / "openml.org" / "api" / "v1" / "json" / "data"
    if not meta_dir.is_dir():
        return False
    return all(
        (meta_dir / f"{spec['data_id']}.gz").is_file() for spec in OPENML_HOLDOUT_SPECS.values()
    )


def openml_v2_cache_available(data_home: Path | None = None) -> bool:
    """Return True if all 8 disjoint OpenML DEV-v2 datasets are cached locally (offline)."""
    base = _resolve_openml_home(data_home)
    meta_dir = base / "openml" / "openml.org" / "api" / "v1" / "json" / "data"
    if not meta_dir.is_dir():
        return False
    return all((meta_dir / f"{spec['data_id']}.gz").is_file() for spec in OPENML_V2_SPECS.values())


def resolve_suite(requested: str = "auto", *, data_home: Path | None = None) -> str:
    if requested == "auto":
        return "openml" if openml_cache_available(data_home=data_home) else "synthetic"
    if requested in ("openml", "openml_v2", "synthetic", "domain"):
        return requested
    raise ValueError(
        f"Unknown DEV suite: {requested!r}; expected 'auto', 'openml', 'openml_v2', 'synthetic', or 'domain'"
    )


def resolve_holdout_suite(requested: str = "auto", *, data_home: Path | None = None) -> str:
    if requested == "auto":
        return (
            "openml_holdout"
            if openml_holdout_cache_available(data_home=data_home)
            else "synthetic_holdout"
        )
    if requested in ("openml_holdout", "synthetic_holdout"):
        return requested
    raise ValueError(
        f"Unknown holdout suite: {requested!r}; expected 'auto', 'openml_holdout', or 'synthetic_holdout'"
    )


def list_holdout_tasks(suite: str = "auto", *, data_home: Path | None = None) -> list[str]:
    resolved = resolve_holdout_suite(suite, data_home=data_home)
    if resolved == "openml_holdout":
        return list(OPENML_HOLDOUT_TASKS)
    return list(SYNTHETIC_HOLDOUT_TASKS)


def dev_suite_fingerprint(
    suite: str,
    mode: str,
    *,
    max_rows_override: int | None = None,
    dataset_dir: Path | None = None,
) -> str:
    """Deterministic fingerprint of task specs to invalidate stale cached baselines."""
    names = (
        list_holdout_tasks(suite)
        if suite in ("openml_holdout", "synthetic_holdout")
        else list_tasks(mode, suite=suite, dataset_dir=dataset_dir)
    )
    items: list[dict[str, Any]] = []
    for name in names:
        spec = OPENML_SPECS.get(name) or OPENML_V2_SPECS.get(name) or OPENML_HOLDOUT_SPECS.get(name)
        if spec is not None:
            items.append(
                {
                    "name": name,
                    "data_id": spec["data_id"],
                    "task": spec["task"],
                    "max_rows": max_rows_override if max_rows_override is not None else spec.get("max_rows"),
                }
            )
        else:
            items.append({"name": name, "max_rows": max_rows_override})
    payload = json.dumps({"suite": suite, "mode": mode, "tasks": items}, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def list_tasks(
    mode: str = "full",
    *,
    suite: str = "synthetic",
    dataset_dir: Path | None = None,
) -> list[str]:
    if suite == "domain":
        if dataset_dir is None:
            raise ValueError("dataset_dir is required for suite='domain'")
        manifest = json.loads((Path(dataset_dir) / "manifest.json").read_text(encoding="utf-8"))
        names = [str(entry["name"]) for entry in manifest.get("datasets", [])]
        if not names:
            raise ValueError("manifest.json contains no datasets")
        return names[:3] if mode == "fast" else names
    if suite == "openml":
        if mode == "fast":
            return list(OPENML_FAST_TASKS)
        if mode == "full":
            return list(OPENML_FULL_TASKS)
    elif suite == "openml_v2":
        if mode == "fast":
            return list(OPENML_V2_FAST_TASKS)
        if mode == "full":
            return list(OPENML_V2_FULL_TASKS)
    elif suite == "synthetic":
        if mode == "fast":
            return list(SYNTHETIC_FAST_TASKS)
        if mode == "full":
            return list(SYNTHETIC_FULL_TASKS)
    else:
        raise ValueError(f"Unknown DEV suite: {suite!r}")
    raise ValueError(f"Unknown DEV mode: {mode!r}")


def relative_gain_pct(stock_val: float, cand_val: float, higher_is_better: bool) -> float:
    denom = max(abs(stock_val), 1e-12)
    if higher_is_better:
        return 100.0 * (cand_val - stock_val) / denom
    return 100.0 * (stock_val - cand_val) / denom


def _is_categorical_dtype(dtype: Any) -> bool:
    return (
        isinstance(dtype, pd.CategoricalDtype)
        or pd.api.types.is_object_dtype(dtype)
        or pd.api.types.is_string_dtype(dtype)
        or pd.api.types.is_bool_dtype(dtype)
    )


def _df_to_payload(df: pd.DataFrame) -> dict[str, Any]:
    """Serialize DataFrame columns and dtypes losslessly to JSON-safe dicts."""
    columns = [str(col) for col in df.columns]
    dtypes: dict[str, str] = {}
    data: dict[str, list[Any]] = {}
    for col in df.columns:
        key = str(col)
        col_dtype = df[col].dtype
        raw_vals = df[col].tolist()
        if pd.api.types.is_object_dtype(col_dtype) and any(v is None for v in raw_vals):
            dtypes[key] = "obj_none"
            data[key] = [
                None if v is None else (None if pd.isna(v) else str(v))
                for v in raw_vals
            ]
        elif _is_categorical_dtype(col_dtype):
            dtypes[key] = "str"
            data[key] = [None if pd.isna(v) else str(v) for v in raw_vals]
        else:
            dtypes[key] = "float"
            data[key] = [None if pd.isna(v) else float(v) for v in raw_vals]
    return {"columns": columns, "dtypes": dtypes, "data": data}


def payload_to_df(payload: dict[str, Any], index: list[int] | None = None) -> pd.DataFrame:
    """Reconstruct a DataFrame with float64 numeric columns, object categoricals, and obj_none."""
    series_map = {}
    for col in payload["columns"]:
        vals = payload["data"][col]
        col_type = payload["dtypes"][col]
        if col_type == "obj_none":
            series_map[col] = pd.Series(
                [None if v is None else str(v) for v in vals], dtype=object
            )
        elif col_type == "str":
            series_map[col] = pd.Series(
                [np.nan if v is None else str(v) for v in vals], dtype=object
            )
        else:
            series_map[col] = pd.Series(
                [np.nan if v is None else float(v) for v in vals], dtype="float64"
            )
    df = pd.DataFrame(series_map)
    if index is not None:
        df.index = index
    return df


def _build_task_dict(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    train_y: list[Any],
    test_y: list[Any],
    *,
    name: str,
    task: str,
    higher_is_better: bool,
    metric_name: str,
    classes: list[Any] | None = None,
    input_format: str = "dataframe",
) -> dict[str, Any]:
    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)
    return {
        "name": name,
        "task": task,
        "metric_name": metric_name,
        "higher_is_better": higher_is_better,
        "classes": classes,
        "input_format": input_format,
        "train_x": _df_to_payload(train_df),
        "train_y": train_y,
        "test_x": _df_to_payload(test_df),
        "test_y": test_y,
        "row_ids": list(range(len(test_df))),
        "n_train": len(train_df),
        "n_test": len(test_df),
        "n_features": len(train_df.columns),
    }


def _load_openml_task(
    name: str,
    *,
    specs: dict[str, dict[str, Any]] | None = None,
    data_home: Path | None = None,
    split_seed: int = 42,
    max_rows_override: int | None = None,
) -> dict[str, Any]:
    assert_not_tabarena(name)
    spec_map = specs if specs is not None else OPENML_SPECS
    spec = spec_map[name]
    from sklearn.datasets import fetch_openml

    resolved_home = _resolve_openml_home(data_home)
    kwargs: dict[str, Any] = {
        "data_id": spec["data_id"],
        "as_frame": True,
        "parser": "auto",
        "data_home": str(resolved_home),
    }
    bunch = fetch_openml(**kwargs)
    actual_name = str(bunch.details.get("name", name))
    assert_not_tabarena(actual_name)

    X: pd.DataFrame = bunch.data.copy()
    y_raw: pd.Series = bunch.target.copy()
    valid_mask = ~y_raw.isna()
    X = X.loc[valid_mask].reset_index(drop=True)
    y_raw = y_raw.loc[valid_mask].reset_index(drop=True)

    task = spec["task"]
    if task == "regression":
        y_vals = y_raw.astype(float)
        stratify = None
        classes = None
    else:
        y_vals = y_raw.astype(str)
        classes = sorted(y_vals.unique().tolist())
        stratify = y_vals

    max_rows = max_rows_override if max_rows_override is not None else spec.get("max_rows")
    if max_rows is not None and len(X) > max_rows:
        X, _, y_vals, _ = train_test_split(
            X,
            y_vals,
            train_size=max_rows,
            stratify=stratify,
            random_state=split_seed,
        )
        X = X.reset_index(drop=True)
        y_vals = y_vals.reset_index(drop=True)
        stratify = y_vals if task != "regression" else None

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y_vals,
        test_size=0.25,
        stratify=stratify,
        random_state=split_seed,
    )
    train_y = y_train.astype(float).tolist() if task == "regression" else y_train.astype(str).tolist()
    test_y = y_test.astype(float).tolist() if task == "regression" else y_test.astype(str).tolist()

    return _build_task_dict(
        X_train,
        X_test,
        train_y,
        test_y,
        name=name,
        task=task,
        higher_is_better=spec["higher_is_better"],
        metric_name=spec["metric_name"],
        classes=classes,
    )


def load_custom_tasks(dataset_dir: Path, *, split_seed: int = 42) -> dict[str, dict[str, Any]]:
    """Load team-specific tabular datasets for ``--mode domain``.

    Expected ``<dataset_dir>/manifest.json`` schema::

        {
          "datasets": [
            {"name": "churn_q1", "file": "churn.csv", "target": "is_churn", "task": "binary"}
          ]
        }
    """
    base = Path(dataset_dir).resolve(strict=True)
    manifest = json.loads((base / "manifest.json").read_text(encoding="utf-8"))
    loaded: dict[str, dict[str, Any]] = {}
    for entry in manifest.get("datasets", []):
        name = str(entry["name"])
        task = str(entry["task"])
        target_col = str(entry["target"])
        file_path = base / str(entry["file"])
        if file_path.suffix.lower() == ".parquet":
            df = pd.read_parquet(file_path)
        else:
            df = pd.read_csv(file_path)
        df = df.dropna(subset=[target_col]).reset_index(drop=True)
        X = df.drop(columns=[target_col])
        y_raw = df[target_col]
        if task == "regression":
            y_vals = y_raw.astype(float)
            metric_name, higher_is_better, classes, stratify = "rmse", False, None, None
        elif task == "binary":
            y_vals = y_raw.astype(str)
            classes = sorted(y_vals.unique().tolist())
            metric_name, higher_is_better, stratify = "roc_auc", True, y_vals
        elif task == "multiclass":
            y_vals = y_raw.astype(str)
            classes = sorted(y_vals.unique().tolist())
            metric_name, higher_is_better, stratify = "log_loss", False, y_vals
        else:
            raise ValueError(f"Unsupported custom task type {task!r} for {name!r}")

        test_size = float(entry.get("test_size", 0.25))
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_vals, test_size=test_size, stratify=stratify, random_state=split_seed
        )
        train_y = y_train.astype(float).tolist() if task == "regression" else y_train.astype(str).tolist()
        test_y = y_test.astype(float).tolist() if task == "regression" else y_test.astype(str).tolist()
        loaded[name] = _build_task_dict(
            X_train,
            X_test,
            train_y,
            test_y,
            name=name,
            task=task,
            higher_is_better=higher_is_better,
            metric_name=metric_name,
            classes=classes,
        )
    return loaded


def _inject_missing(rng: np.random.Generator, df: pd.DataFrame, rate: float) -> pd.DataFrame:
    out = df.copy()
    n_rows = len(out)
    for col in out.columns:
        mask = rng.random(n_rows) < rate
        if mask.any():
            out.loc[mask, col] = np.nan
    return out


def _make_binary_mixed(seed: int = 101) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    n_total, n_train = 2400, 1600
    x = rng.normal(0.0, 1.0, size=(n_total, 14))
    x[:, 10] = 0.7 * x[:, 0] + 0.3 * x[:, 1] + rng.normal(0, 0.25, n_total)
    x[:, 11] = -0.6 * x[:, 2] + rng.normal(0, 0.4, n_total)

    cat_a = rng.choice(["alpha", "beta", "gamma", "delta"], size=n_total, p=[0.35, 0.3, 0.2, 0.15])
    cat_b = rng.choice(["low", "mid", "high"], size=n_total, p=[0.4, 0.4, 0.2])
    cat_c = rng.choice([f"grp_{i}" for i in range(8)], size=n_total)
    cat_noise = rng.choice(["n0", "n1", "n2", "n3"], size=n_total)

    cat_a_eff = np.select(
        [cat_a == "alpha", cat_a == "beta", cat_a == "gamma"], [1.1, -0.8, 0.35], default=-0.5
    )
    cat_b_eff = np.select([cat_b == "low", cat_b == "mid"], [-0.7, 0.1], default=0.9)
    xor_term = ((x[:, 0] > 0) ^ (x[:, 1] > 0)).astype(float) * 1.4 - 0.7
    logit = (
        1.1 * np.sin(1.3 * x[:, 0]) * x[:, 2]
        + 0.8 * (x[:, 3] ** 2 - 1.0)
        + xor_term
        + 0.7 * x[:, 4] * (cat_b == "high")
        + cat_a_eff
        + cat_b_eff
        + 0.45 * x[:, 5]
        + rng.normal(0, 0.45, n_total)
    )
    probs = 1.0 / (1.0 + np.exp(-logit))
    y = (rng.random(n_total) < probs).astype(int).tolist()

    data = {f"num_{i}": x[:, i] for i in range(14)}
    data["cat_a"] = cat_a
    data["cat_b"] = cat_b
    data["cat_c"] = cat_c
    data["cat_noise"] = cat_noise
    df = _inject_missing(rng, pd.DataFrame(data), rate=0.05)
    return _build_task_dict(
        df.iloc[:n_train],
        df.iloc[n_train:],
        y[:n_train],
        y[n_train:],
        name="binary_mixed",
        task="binary",
        higher_is_better=True,
        metric_name="roc_auc",
        classes=[0, 1],
    )


def _make_binary_imbalanced(seed: int = 202) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    n_total, n_train = 2800, 2000
    x = rng.normal(0.0, 1.0, size=(n_total, 24))
    x[:, 6] = np.exp(0.5 * x[:, 0])
    x[:, 7] = 0.8 * x[:, 1] - 0.4 * x[:, 2] + rng.normal(0, 0.3, n_total)
    x[:, 8] = x[:, 3] * x[:, 4] + rng.normal(0, 0.25, n_total)

    signal = (
        1.25 * x[:, 0]
        - 0.9 * x[:, 1]
        + 0.85 * np.tanh(x[:, 2] * x[:, 3])
        + 0.65 * np.maximum(0.0, x[:, 4] - 0.4)
        - 0.55 * np.abs(x[:, 5])
        + rng.normal(0, 0.5, n_total)
    )
    logit = signal - 1.95
    probs = 1.0 / (1.0 + np.exp(-logit))
    y = (rng.random(n_total) < probs).astype(int).tolist()

    df = pd.DataFrame({f"f_{i:02d}": x[:, i] for i in range(24)})
    return _build_task_dict(
        df.iloc[:n_train],
        df.iloc[n_train:],
        y[:n_train],
        y[n_train:],
        name="binary_imbalanced",
        task="binary",
        higher_is_better=True,
        metric_name="roc_auc",
        classes=[0, 1],
    )


def _make_multiclass_mixed(seed: int = 303) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    n_total, n_train = 2400, 1600
    x = rng.normal(0.0, 1.0, size=(n_total, 14))
    cat_region = rng.choice(["north", "south", "east", "west"], size=n_total)
    cat_tier = rng.choice(["t1", "t2", "t3"], size=n_total, p=[0.5, 0.3, 0.2])
    cat_tag = rng.choice([f"tag_{i}" for i in range(6)], size=n_total)

    r_num = np.select(
        [cat_region == "north", cat_region == "south", cat_region == "east"],
        [1.0, -1.0, 0.4],
        default=-0.4,
    )
    t_num = np.select([cat_tier == "t1", cat_tier == "t2"], [-0.6, 0.2], default=0.9)

    logits = np.column_stack(
        [
            1.4 * x[:, 0] + 0.8 * x[:, 1] * r_num + 0.5 * x[:, 2],
            -1.2 * x[:, 0] + 1.1 * np.sin(x[:, 3]) + 0.9 * t_num,
            0.9 * (x[:, 2] ** 2 - 1.0) - 0.8 * x[:, 4] + 0.6 * r_num,
            1.1 * np.maximum(0.0, x[:, 5]) - 1.0 * x[:, 1] + 0.7 * (cat_tier == "t3"),
            -0.7 * x[:, 3] + 0.9 * x[:, 4] * x[:, 5] - 0.6 * t_num,
        ]
    )
    logits += rng.normal(0.0, 0.35, size=logits.shape)
    exp_l = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs = exp_l / exp_l.sum(axis=1, keepdims=True)
    classes = ["c0", "c1", "c2", "c3", "c4"]
    y = [classes[int(rng.choice(5, p=p))] for p in probs]

    data = {f"num_{i}": x[:, i] for i in range(14)}
    data["region"] = cat_region
    data["tier"] = cat_tier
    data["tag"] = cat_tag
    df = _inject_missing(rng, pd.DataFrame(data), rate=0.04)
    return _build_task_dict(
        df.iloc[:n_train],
        df.iloc[n_train:],
        y[:n_train],
        y[n_train:],
        name="multiclass_mixed",
        task="multiclass",
        higher_is_better=False,
        metric_name="log_loss",
        classes=classes,
    )


def _make_regression_nonlinear(seed: int = 404) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    n_total, n_train = 2400, 1600
    x = rng.normal(0.0, 1.0, size=(n_total, 12))
    cat_seg = rng.choice(["s1", "s2", "s3", "s4"], size=n_total)
    cat_mode = rng.choice(["fast", "std", "deep"], size=n_total, p=[0.4, 0.4, 0.2])
    cat_noise = rng.choice(["k0", "k1", "k2"], size=n_total)

    seg_off = np.select(
        [cat_seg == "s1", cat_seg == "s2", cat_seg == "s3"], [1.8, -1.2, 0.5], default=-0.6
    )
    mode_scale = np.select([cat_mode == "fast", cat_mode == "std"], [0.7, 1.1], default=1.6)
    base = (
        2.5 * np.sin(1.4 * x[:, 0])
        + 1.6 * x[:, 1] * x[:, 2]
        + 0.9 * (x[:, 3] ** 2)
        + 1.3 * np.maximum(0.0, x[:, 4]) * mode_scale
        + seg_off
        + 0.8 * x[:, 5]
        + rng.normal(0.0, 0.55, n_total)
    )
    y = (base + 0.22 * np.exp(np.clip(0.5 * base, -3.0, 3.0))).astype(float).tolist()

    data = {f"num_{i}": x[:, i] for i in range(12)}
    data["seg"] = cat_seg
    data["mode"] = cat_mode
    data["noise_cat"] = cat_noise
    df = _inject_missing(rng, pd.DataFrame(data), rate=0.05)
    return _build_task_dict(
        df.iloc[:n_train],
        df.iloc[n_train:],
        y[:n_train],
        y[n_train:],
        name="regression_nonlinear",
        task="regression",
        higher_is_better=False,
        metric_name="rmse",
        classes=None,
    )


def _make_regression_highdim(seed: int = 505) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    n_total, n_train, n_features = 1600, 1000, 80
    latents = rng.normal(0.0, 1.0, size=(n_total, 10))
    proj = rng.normal(0.0, 0.35, size=(10, n_features))
    x = latents @ proj + rng.normal(0.0, 0.65, size=(n_total, n_features))

    y = (
        2.2 * latents[:, 0]
        - 1.8 * latents[:, 1]
        + 1.4 * np.tanh(latents[:, 2] * latents[:, 3])
        + 1.1 * (x[:, 0] ** 2 - 1.0)
        + 0.9 * np.sin(x[:, 12])
        - 0.75 * x[:, 27]
        + rng.normal(0.0, 0.45, n_total)
    ).astype(float).tolist()

    df = pd.DataFrame({f"hd_{i:02d}": x[:, i] for i in range(n_features)})
    return _build_task_dict(
        df.iloc[:n_train],
        df.iloc[n_train:],
        y[:n_train],
        y[n_train:],
        name="regression_highdim",
        task="regression",
        higher_is_better=False,
        metric_name="rmse",
        classes=None,
    )


_SYNTHETIC_GENERATORS = {
    "binary_mixed": _make_binary_mixed,
    "binary_imbalanced": _make_binary_imbalanced,
    "multiclass_mixed": _make_multiclass_mixed,
    "regression_nonlinear": _make_regression_nonlinear,
    "regression_highdim": _make_regression_highdim,
}


def _make_holdout_binary_shifted(seed: int = 1601) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    n_total, n_train = 1400, 1000
    x = rng.normal(0.0, 1.0, size=(n_total, 14))
    cat_a = rng.choice(["r0", "r1", "r2", "r3"], size=n_total)
    cat_b = rng.choice(["tier_low", "tier_mid", "tier_high"], size=n_total)
    logits = (
        1.5 * np.sin(x[:, 0] * x[:, 1])
        - 1.1 * np.abs(x[:, 2])
        + 0.9 * (x[:, 3] > 0.3).astype(float) * x[:, 4]
        + np.where(cat_a == "r0", 0.9, -0.3)
        + np.where(cat_b == "tier_high", 0.7, 0.0)
        + rng.normal(0.0, 0.7, n_total)
    )
    y = (logits > np.median(logits)).astype(int).tolist()
    df = pd.DataFrame({f"hb_{i}": x[:, i] for i in range(14)})
    df["region"] = cat_a
    df["tier"] = cat_b
    df = _inject_missing(rng, df, rate=0.04)
    return _build_task_dict(
        df.iloc[:n_train],
        df.iloc[n_train:],
        y[:n_train],
        y[n_train:],
        name="holdout_binary_shifted",
        task="binary",
        higher_is_better=True,
        metric_name="roc_auc",
        classes=[0, 1],
    )


def _make_holdout_multiclass_unbalanced(seed: int = 1602) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    n_total, n_train = 1500, 1050
    x = rng.normal(0.0, 1.0, size=(n_total, 12))
    cat = rng.choice(["m0", "m1", "m2", "m3"], size=n_total)
    s0 = 1.4 * x[:, 0] + 0.8 * x[:, 1] ** 2 + np.where(cat == "m0", 0.9, 0.0)
    s1 = -1.3 * x[:, 0] + 1.2 * x[:, 2] + np.where(cat == "m1", 0.8, 0.0)
    s2 = 1.1 * np.cos(x[:, 3]) - 0.9 * x[:, 4] + np.where(cat == "m2", 0.8, 0.0)
    s3 = 0.8 * x[:, 5] * x[:, 6] - 0.5 + np.where(cat == "m3", 0.9, 0.0)
    scores = np.column_stack([s0, s1, s2, s3]) + rng.normal(0.0, 0.55, (n_total, 4))
    classes = ["h0", "h1", "h2", "h3"]
    y = [classes[int(c)] for c in scores.argmax(axis=1)]
    df = pd.DataFrame({f"hm_{i}": x[:, i] for i in range(12)})
    df["cat_m"] = cat
    df = _inject_missing(rng, df, rate=0.04)
    return _build_task_dict(
        df.iloc[:n_train],
        df.iloc[n_train:],
        y[:n_train],
        y[n_train:],
        name="holdout_multiclass_unbalanced",
        task="multiclass",
        higher_is_better=False,
        metric_name="log_loss",
        classes=classes,
    )


def _make_holdout_regression_interactions(seed: int = 1603) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    n_total, n_train = 1400, 1000
    x = rng.normal(0.0, 1.0, size=(n_total, 12))
    grp = rng.choice(["g0", "g1", "g2"], size=n_total)
    g_val = np.select([grp == "g0", grp == "g1"], [1.4, -0.9], default=0.3)
    y = (
        2.1 * np.cos(x[:, 0])
        + 1.7 * x[:, 1] * np.maximum(0.0, x[:, 2])
        - 1.2 * (x[:, 3] ** 2)
        + g_val * (1.0 + 0.5 * x[:, 4])
        + rng.normal(0.0, 0.5, n_total)
    ).astype(float).tolist()
    df = pd.DataFrame({f"hr_{i}": x[:, i] for i in range(12)})
    df["grp"] = grp
    df = _inject_missing(rng, df, rate=0.05)
    return _build_task_dict(
        df.iloc[:n_train],
        df.iloc[n_train:],
        y[:n_train],
        y[n_train:],
        name="holdout_regression_interactions",
        task="regression",
        higher_is_better=False,
        metric_name="rmse",
        classes=None,
    )


_SYNTHETIC_HOLDOUT_GENERATORS = {
    "holdout_binary_shifted": _make_holdout_binary_shifted,
    "holdout_multiclass_unbalanced": _make_holdout_multiclass_unbalanced,
    "holdout_regression_interactions": _make_holdout_regression_interactions,
}


def generate_task(
    name: str,
    *,
    data_home: Path | None = None,
    dataset_dir: Path | None = None,
    max_rows_override: int | None = None,
) -> dict[str, Any]:
    if dataset_dir is not None:
        custom = load_custom_tasks(dataset_dir)
        if name in custom:
            return custom[name]
    assert_not_tabarena(name)
    if name in OPENML_SPECS:
        return _load_openml_task(
            name,
            specs=OPENML_SPECS,
            data_home=data_home,
            max_rows_override=max_rows_override,
        )
    if name in OPENML_V2_SPECS:
        return _load_openml_task(
            name,
            specs=OPENML_V2_SPECS,
            data_home=data_home,
            max_rows_override=max_rows_override,
        )
    if name in _SYNTHETIC_GENERATORS:
        return _SYNTHETIC_GENERATORS[name]()
    raise ValueError(f"Unknown DEV task: {name!r}")


def generate_holdout_task(
    name: str,
    *,
    data_home: Path | None = None,
    max_rows_override: int | None = None,
) -> dict[str, Any]:
    """Load a strictly held-out task (never used in DEV prompts or Phase 1/2/3)."""
    assert_not_tabarena(name)
    if name in OPENML_SPECS or name in OPENML_V2_SPECS:
        raise ValueError(f"Refusing to load DEV dataset {name!r} as holdout")
    if name in OPENML_HOLDOUT_SPECS:
        return _load_openml_task(
            name,
            specs=OPENML_HOLDOUT_SPECS,
            data_home=data_home,
            max_rows_override=max_rows_override,
        )
    if name in _SYNTHETIC_HOLDOUT_GENERATORS:
        return _SYNTHETIC_HOLDOUT_GENERATORS[name]()
    raise ValueError(f"Unknown holdout task: {name!r}")


def generate_optimizer_smoke_case(seed: int = 808) -> dict[str, Any]:
    """Small synthetic binary task strictly for direct optimizer mechanics smoke tests."""
    rng = np.random.default_rng(seed)
    n_tr, n_te = 180, 60
    n_total = n_tr + n_te
    x = rng.normal(0.0, 1.0, size=(n_total, 8))
    logits = 1.6 * x[:, 0] - 1.2 * x[:, 1] + 0.9 * x[:, 2] * x[:, 3] + rng.normal(0.0, 0.4, n_total)
    y = (logits > 0.0).astype(int).tolist()
    df = pd.DataFrame({f"opt_{i}": x[:, i] for i in range(8)})
    return _build_task_dict(
        df.iloc[:n_tr],
        df.iloc[n_tr:],
        y[:n_tr],
        y[n_tr:],
        name="smoke_optimizer_evolution",
        task="binary",
        higher_is_better=True,
        metric_name="roc_auc",
        classes=[0, 1],
    )


def generate_contract_cases() -> list[dict[str, Any]]:
    """Stage 0 fast edge-case smoke tests catching crashes before full DEV."""
    rng = np.random.default_rng(777)

    n_tr, n_te = 240, 80
    x_tr = rng.normal(0, 1, size=(n_tr, 6))
    x_te = rng.normal(0, 1, size=(n_te, 6))
    df_tr = pd.DataFrame({f"n{i}": x_tr[:, i] for i in range(6)})
    df_tr["cat"] = rng.choice(["a", "b", "c"], size=n_tr)
    df_te = pd.DataFrame({f"n{i}": x_te[:, i] for i in range(6)})
    df_te["cat"] = rng.choice(["a", "b", "c", "UNSEEN_CAT_XYZ"], size=n_te)
    df_te.loc[df_te.index[:8], "n0"] = np.nan
    y_tr = ((x_tr[:, 0] + x_tr[:, 1] + (df_tr["cat"] == "a").astype(float)) > 0.2).astype(int).tolist()
    y_te = ((x_te[:, 0] + x_te[:, 1] + (df_te["cat"] == "a").astype(float)) > 0.2).astype(int).tolist()
    case1 = _build_task_dict(
        df_tr,
        df_te,
        y_tr,
        y_te,
        name="contract_df_unseen_cat_test_nan",
        task="binary",
        higher_is_better=True,
        metric_name="roc_auc",
        classes=[0, 1],
    )

    x2 = rng.normal(0, 1, size=(320, 8))
    logits2 = np.column_stack([x2[:, 0], -x2[:, 0], x2[:, 1], -x2[:, 1]]) + rng.normal(0, 0.2, (320, 4))
    y2 = [f"k{int(c)}" for c in logits2.argmax(axis=1)]
    df2 = pd.DataFrame({f"f{i}": x2[:, i] for i in range(8)})
    case2 = _build_task_dict(
        df2.iloc[:240],
        df2.iloc[240:],
        y2[:240],
        y2[240:],
        name="contract_numpy_multiclass",
        task="multiclass",
        higher_is_better=False,
        metric_name="log_loss",
        classes=["k0", "k1", "k2", "k3"],
        input_format="numpy",
    )

    x3 = rng.normal(0, 1, size=(320, 6))
    df3 = pd.DataFrame({f"r{i}": x3[:, i] for i in range(6)})
    df3["grp"] = rng.choice(["g1", "g2", "g3"], size=320)
    y3 = (2.0 * x3[:, 0] - x3[:, 1] + (df3["grp"] == "g1").astype(float) + rng.normal(0, 0.2, 320)).tolist()
    df3 = _inject_missing(rng, df3, rate=0.06)
    case3 = _build_task_dict(
        df3.iloc[:240],
        df3.iloc[240:],
        y3[:240],
        y3[240:],
        name="contract_df_regression_mixed",
        task="regression",
        higher_is_better=False,
        metric_name="rmse",
        classes=None,
    )

    return [case1, case2, case3]


def generate_stress_cases() -> list[dict[str, Any]]:
    """Non-blocking synthetic reliability & budget stress diagnostics (0% TabArena overlap)."""
    rng = np.random.default_rng(909)

    # Case 1: binary DataFrame with numeric column in train, and object column with
    # both unparseable string AND Python None at predict() — exercises the real
    # predict-time fallback conversion path (astype ValueError -> elementwise conversion).
    n_tr1, n_te1 = 240, 80
    x_tr1 = rng.normal(0.0, 1.0, size=(n_tr1, 6))
    x_te1 = rng.normal(0.0, 1.0, size=(n_te1, 6))
    tr_num = rng.choice([1.25, 2.50, 3.75, 5.00], size=n_tr1).astype(float)
    te_str_vals: list[Any] = rng.choice(["1.25", "2.50", "3.75", "5.00"], size=n_te1).tolist()
    none_idx = rng.choice(n_te1, size=max(2, int(round(0.15 * n_te1))), replace=False)
    for idx in none_idx:
        te_str_vals[int(idx)] = None
    # Ensure at least 2 unparseable string entries trigger elementwise conversion at predict()
    for idx in range(n_te1):
        if te_str_vals[idx] is not None:
            te_str_vals[idx] = ">20"
            break
    df_tr1 = pd.DataFrame({f"num_{i}": x_tr1[:, i] for i in range(6)})
    df_tr1["mixed_num_str"] = pd.Series(tr_num, dtype="float64")
    df_te1 = pd.DataFrame({f"num_{i}": x_te1[:, i] for i in range(6)})
    df_te1["mixed_num_str"] = pd.Series(te_str_vals, dtype=object)
    te_num = np.array(
        [0.0 if (v is None or v == ">20") else float(v) for v in te_str_vals], dtype=float
    )
    y_tr1 = ((x_tr1[:, 0] - 0.8 * x_tr1[:, 1] + 0.3 * tr_num) > 0.7).astype(int).tolist()
    y_te1 = ((x_te1[:, 0] - 0.8 * x_te1[:, 1] + 0.3 * te_num) > 0.7).astype(int).tolist()
    case1 = _build_task_dict(
        df_tr1,
        df_te1,
        y_tr1,
        y_te1,
        name="stress_mixed_object_none_predict",
        task="binary",
        higher_is_better=True,
        metric_name="roc_auc",
        classes=[0, 1],
    )
    # Train column stays float64; test column preserves object dtype with None & unparseable str.
    case1["test_x"]["dtypes"]["mixed_num_str"] = "obj_none"
    case1["test_x"]["data"]["mixed_num_str"] = [
        None if v is None else str(v) for v in te_str_vals
    ]

    # Case 2: wide collinear/near-constant multiclass matrix with rare class and tight wall budget.
    n_tr2, n_te2 = 500, 150
    n_total2 = n_tr2 + n_te2
    n_features2 = 160
    latents = rng.normal(0.0, 1.0, size=(n_total2, 8))
    proj = rng.normal(0.0, 0.5, size=(8, n_features2))
    x2 = latents @ proj + rng.normal(0.0, 0.05, size=(n_total2, n_features2))
    # Inject exact collinear clones and near-constant columns.
    for col in range(10, 40):
        x2[:, col] = x2[:, col - 10] * 1.0001
    for col in range(145, 160):
        x2[:, col] = 1.0 + rng.normal(0.0, 1e-6, size=n_total2)
    df2 = _inject_missing(
        rng,
        pd.DataFrame({f"c_{i:03d}": x2[:, i] for i in range(n_features2)}),
        rate=0.05,
    )
    score = latents[:, 0] + 0.7 * latents[:, 1]
    q_rare = float(np.quantile(score, 0.96))
    q_mid1 = float(np.quantile(score, 0.33))
    q_mid2 = float(np.quantile(score, 0.66))
    y2 = []
    for val in score:
        if val >= q_rare:
            y2.append("cls_rare")
        elif val >= q_mid2:
            y2.append("cls_c")
        elif val >= q_mid1:
            y2.append("cls_b")
        else:
            y2.append("cls_a")
    case2 = _build_task_dict(
        df2.iloc[:n_tr2],
        df2.iloc[n_tr2:],
        y2[:n_tr2],
        y2[n_tr2:],
        name="stress_highdim_collinear_budget",
        task="multiclass",
        higher_is_better=False,
        metric_name="log_loss",
        classes=["cls_a", "cls_b", "cls_c", "cls_rare"],
    )
    case2["max_wall_seconds"] = 30.0

    return [case1, case2]
