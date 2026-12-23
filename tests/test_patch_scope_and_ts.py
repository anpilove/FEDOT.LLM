"""Unit & integration tests for patch-scope routing and Stage 0 ts_forecasting smoke."""
from pathlib import Path
import sys

import pytest

from fedotllm.evolve_agent.dev_suite import OPENML_V2_SPECS
from fedotllm.evolve_agent.evaluator import DevEvaluator
from fedotllm.evolve_agent.scope import (
    classify_patch_scope,
    scan_fedot_reverse_imports,
    select_tasks_for_scope,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
STOCK_FEDOT = REPO_ROOT / ".runtime" / "FEDOT_stock_v1_clean"
FEDOT_WORKER_PY = REPO_ROOT / ".runtime" / "worker" / "bin" / "python"


def test_classify_patch_scope_all_modes():
    ts = classify_patch_scope(["fedot/core/pipelines/ts_wrappers.py"])
    assert ts["scope"] == "ts_only"
    assert ts["run_ts_smoke"] is True
    assert ts["run_tabular_eval"] is False
    assert ts["smoke_domains"] == ["ts_forecasting"]
    assert ts["eval_task_types"] == ["ts_forecasting"]

    clf = classify_patch_scope(["fedot/core/operations/evaluation/classification.py"])
    assert clf["scope"] == "classification_only"
    assert clf["run_ts_smoke"] is False
    assert clf["run_tabular_eval"] is True
    assert clf["eval_task_types"] == ["binary", "multiclass"]

    reg = classify_patch_scope(["fedot/core/operations/evaluation/regression.py"])
    assert reg["scope"] == "regression_only"
    assert reg["run_ts_smoke"] is False
    assert reg["run_tabular_eval"] is True
    assert reg["eval_task_types"] == ["regression"]

    tab = classify_patch_scope(
        [
            "fedot/core/operations/evaluation/classification.py",
            "fedot/core/operations/evaluation/regression.py",
        ]
    )
    assert tab["scope"] == "tabular_only"
    assert tab["run_ts_smoke"] is False
    assert tab["run_tabular_eval"] is True

    core = classify_patch_scope(["fedot/api/api_utils/api_composer.py"])
    assert core["scope"] == "core_shared"
    assert core["run_ts_smoke"] is True
    assert core["run_tabular_eval"] is True
    assert core["smoke_domains"] == ["tabular", "ts_forecasting"]

    mixed = classify_patch_scope(
        [
            "fedot/core/pipelines/ts_wrappers.py",
            "fedot/core/operations/evaluation/classification.py",
        ]
    )
    assert mixed["scope"] == "core_shared"
    assert mixed["run_ts_smoke"] is True
    assert mixed["run_tabular_eval"] is True


def test_select_tasks_for_scope_filters_relevant_domains():
    specs = {
        "adult": {"task": "binary"},
        "steel": {"task": "multiclass"},
        "socmob": {"task": "regression"},
    }
    clf_scope = classify_patch_scope(["fedot/core/operations/evaluation/classification.py"])
    assert select_tasks_for_scope(specs, clf_scope) == ["adult", "steel"]

    reg_scope = classify_patch_scope(["fedot/core/operations/evaluation/regression.py"])
    assert select_tasks_for_scope(specs, reg_scope) == ["socmob"]

    core_scope = classify_patch_scope(["fedot/core/pipelines/tuning/search_space.py"])
    assert select_tasks_for_scope(specs, core_scope) == ["adult", "steel", "socmob"]

    cat = classify_patch_scope(["fedot/preprocessing/categorical.py"])
    assert cat["scope"] == "categorical_only"
    assert cat["required_dataset_traits"] == {"has_categorical": True}
    assert cat["run_ts_smoke"] is False
    assert select_tasks_for_scope(OPENML_V2_SPECS, cat) == ["adult", "jasmine", "socmob"]

    ts_scope = classify_patch_scope(["fedot/core/pipelines/ts_wrappers.py"])
    assert select_tasks_for_scope(specs, ts_scope) == []


def test_repo_ast_reverse_import_narrows_new_helper_module(tmp_path):
    repo = tmp_path / "fedot_repo"
    (repo / "fedot" / "core" / "operations" / "evaluation").mkdir(parents=True)
    (repo / "fedot" / "custom_helpers").mkdir(parents=True)
    (repo / "fedot" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "fedot" / "custom_helpers" / "ts_helper.py").write_text(
        "def smooth(x): return x\n", encoding="utf-8"
    )
    (repo / "fedot" / "core" / "operations" / "evaluation" / "time_series.py").write_text(
        "from fedot.custom_helpers.ts_helper import smooth\n", encoding="utf-8"
    )
    deps = scan_fedot_reverse_imports(repo, ["fedot/custom_helpers/ts_helper.py"])
    assert deps == ["fedot/core/operations/evaluation/time_series.py"]

    info = classify_patch_scope(["fedot/custom_helpers/ts_helper.py"], fedot_root=repo)
    assert info["scope"] == "ts_only"
    assert info["run_ts_smoke"] is True
    assert info["run_tabular_eval"] is False


def test_stage0_routes_ts_smoke_by_patch_scope(tmp_path, monkeypatch):
    stock = tmp_path / "stock"
    (stock / "fedot").mkdir(parents=True)
    (stock / "fedot" / "__init__.py").write_text("", encoding="utf-8")
    ev = DevEvaluator(tmp_path / "run", stock, Path(sys.executable), cpus=2, suite="synthetic")

    tabular_calls = []
    ts_calls = []

    def fake_eval_single(case, *a, **kw):
        tabular_calls.append(case["name"])
        return {
            "name": case["name"],
            "task": case["task"],
            "metric": 0.95 if case["task"] == "binary" else 0.1,
            "wall_seconds": 0.1,
            "error": None,
            "hook_telemetry": {},
            "stderr_tail": "",
        }

    def fake_ts_smoke(*a, **kw):
        ts_calls.append(kw.get("changed_paths"))
        return {
            "passed": True,
            "task": "ts_forecasting",
            "rmse": 0.42,
            "y_std": 2.1,
            "wall_seconds": 1.2,
            "pipeline": "lagged -> ridge",
            "hook_error_count": 0,
            "error": None,
        }

    monkeypatch.setattr(ev, "_eval_single_task", fake_eval_single)
    monkeypatch.setattr(ev, "run_ts_forecasting_smoke", fake_ts_smoke)

    # 1. Classification-only patch -> tabular smoke runs, TS smoke skipped
    res_clf = ev.run_contract_smoke(
        stock,
        changed_paths=["fedot/core/operations/evaluation/classification.py"],
        verify_alignment=False,
    )
    assert res_clf["passed"] is True
    assert res_clf["patch_scope"]["scope"] == "classification_only"
    assert res_clf["ts_smoke"] is None
    assert len(tabular_calls) > 0 and len(ts_calls) == 0

    # 2. Core shared patch -> BOTH tabular and TS smoke run
    tabular_calls.clear()
    res_core = ev.run_contract_smoke(
        stock,
        changed_paths=["fedot/api/api_utils/api_composer.py"],
        verify_alignment=False,
    )
    assert res_core["passed"] is True
    assert res_core["patch_scope"]["scope"] == "core_shared"
    assert res_core["ts_smoke"]["passed"] is True
    assert len(tabular_calls) > 0 and len(ts_calls) == 1

    # 3. TS-only patch -> ONLY TS smoke runs; cascade skips tabular eval cleanly
    tabular_calls.clear()
    ts_calls.clear()
    casc = ev.evaluate_cascade(
        stock,
        changed_paths=["fedot/core/pipelines/ts_wrappers.py"],
    )
    assert casc["stage_reached"] == "ts_only_smoke_passed"
    assert casc["stage0"]["passed"] is True
    assert casc["fast_eval"] is None
    assert len(tabular_calls) == 0 and len(ts_calls) == 1


@pytest.mark.skipif(
    not (STOCK_FEDOT.is_dir() and FEDOT_WORKER_PY.is_file()),
    reason="Local stock FEDOT tree or worker venv not present",
)
def test_live_ts_forecasting_smoke_on_stock_fedot(tmp_path):
    ev = DevEvaluator(tmp_path / "run", STOCK_FEDOT, FEDOT_WORKER_PY, cpus=2, suite="synthetic")
    res = ev.run_ts_forecasting_smoke(STOCK_FEDOT, time_limit=20, watchdog=90)
    assert res["passed"] is True, f"Stock TS smoke failed: {res}"
    assert res["rmse"] is not None and res["rmse"] < 2.5 * float(res["y_std"])
    assert res["hook_error_count"] == 0
