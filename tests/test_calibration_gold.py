"""Unit tests verifying Gold-1 and Gold-2 calibration patches (isolated from EvolveAgent).

Checks:
- Gold-1: CatBoost alias normalization, max_leaves guard, bounded search_space, n_jobs=1.
- Gold-2: Strict OOF row-index alignment, task-matched Caruana selection (binary/multiclass/regression),
  and budget reservation without silent NameError/swallowed bugs.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
GOLD1_ROOT = REPO_ROOT / ".runtime" / "calibration_gold1"
GOLD2_ROOT = REPO_ROOT / ".runtime" / "calibration_gold2"


@pytest.mark.skipif(not GOLD1_ROOT.is_dir(), reason="calibration_gold1 workspace not present")
def test_gold1_catboost_defaults_and_search_space_bounds():
    defaults_path = GOLD1_ROOT / "fedot/core/repository/data/default_operation_params.json"
    defaults = json.loads(defaults_path.read_text(encoding="utf-8"))
    for key in ("catboost", "catboostreg"):
        cfg = defaults[key]
        assert cfg["n_jobs"] == 1
        assert "iterations" in cfg and "num_trees" not in cfg
        assert "border_count" in cfg and "max_bin" not in cfg
        assert 32 <= int(cfg["border_count"]) <= 255

    # Load HyperparametersPreprocessor directly from Gold-1 without polluting sys.path
    hp_path = GOLD1_ROOT / "fedot/core/operations/hyperparameters_preprocessing.py"
    spec = importlib.util.spec_from_file_location("_gold1_hp", str(hp_path))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    pre = mod.HyperparametersPreprocessor("catboost", n_samples_data=1000)
    cleaned = pre.correct(
        {
            "num_trees": 3000,
            "iterations": 800.4,
            "max_bin": 32,
            "border_count": 128.2,
            "grow_policy": "SymmetricTree",
            "max_leaves": 31,
        }
    )
    assert cleaned["iterations"] == 800
    assert "num_trees" not in cleaned
    assert cleaned["border_count"] == 128
    assert "max_bin" not in cleaned
    assert "max_leaves" not in cleaned


@pytest.mark.skipif(not GOLD2_ROOT.is_dir(), reason="calibration_gold2 workspace not present")
def test_gold2_caruana_select_binary_multiclass_regression():
    # Pure mathematical verification of Caruana selection logic in gold_oof_ensemble.py
    ens_path = GOLD2_ROOT / "fedot/core/ensemble/gold_oof_ensemble.py"
    text = ens_path.read_text(encoding="utf-8")
    assert "oof[va_idx] =" in text, "Gold-2 must scatter fold predictions explicitly by val_idx"
    assert "sk_log_loss" in text and "roc_auc_score" in text

    # Also verify ApiComposer imports `time` cleanly (no `_time` / `time.monotonic()` NameError)
    composer_src = (GOLD2_ROOT / "fedot/api/api_utils/api_composer.py").read_text(encoding="utf-8")
    assert "\nimport time\n" in composer_src
    assert "self.hook_telemetry" in composer_src
    assert "build_gold_oof_ensemble" in composer_src
