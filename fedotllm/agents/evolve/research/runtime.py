"""Fingerprint the Python and ML distribution versions observed by a native worker."""

import platform
from importlib import metadata

from .protocol import canonical_digest


def runtime_description():
    packages = {}
    for name in (
        "fedot",
        "thegolem",
        "numpy",
        "scipy",
        "pandas",
        "scikit-learn",
        "statsmodels",
        "xgboost",
        "catboost",
        "lightgbm",
        "giotto-ph",
        "joblib",
        "hyperopt",
        "threadpoolctl",
    ):
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    return {
        "schema": "research-python-distributions-v1",
        "implementation": platform.python_implementation(),
        "python": platform.python_version(),
        "system": platform.system(),
        "architecture": platform.machine(),
        "packages": packages,
    }


def verify_runtime(expected_hash):
    actual = canonical_digest(runtime_description())
    if actual != expected_hash:
        raise ValueError(
            f"native worker environment mismatch: expected {expected_hash}, observed {actual}"
        )
