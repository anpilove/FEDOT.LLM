"""Isolated regression tests for the 4 TabArena-Lite stock FEDOT blockers.

These are standalone engineering regression tests (decoupled from EvolveAgent).
They NEVER modify `.runtime/FEDOT`; instead they copy stock FEDOT into a
temporary directory, apply `patches/missing4_fedot_fixes.patch`, and run
isolated checks against stock vs patched sources in subprocesses.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
STOCK_FEDOT = REPO_ROOT / ".runtime" / "FEDOT"
WORKER_PYTHON = REPO_ROOT / ".runtime" / "worker" / "bin" / "python"
PATCH_FILE = REPO_ROOT / "patches" / "missing4_fedot_fixes.patch"


def _run_worker(fedot_path: Path, code: str, timeout: int = 30) -> dict:
    py = str(WORKER_PYTHON) if WORKER_PYTHON.exists() else sys.executable
    env = dict(os.environ)
    env["PYTHONPATH"] = str(fedot_path) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run(
        [py, "-c", code],
        cwd=str(fedot_path),
        capture_output=True,
        text=True,
        timeout=timeout,
        env=env,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"Worker failed (rc={proc.returncode}) for {fedot_path}:\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    lines = [line for line in proc.stdout.strip().splitlines() if line.strip()]
    return json.loads(lines[-1])


@pytest.fixture(scope="session")
def patched_fedot_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    if not STOCK_FEDOT.exists():
        pytest.skip("Stock .runtime/FEDOT is not present")
    if not PATCH_FILE.exists():
        pytest.fail(f"Missing patch file: {PATCH_FILE}")
    dst = tmp_path_factory.mktemp("fedot_missing4_patched") / "FEDOT"
    shutil.copytree(STOCK_FEDOT / "fedot", dst / "fedot")
    proc = subprocess.run(
        ["patch", "-p1", "--batch", "--forward", "-i", str(PATCH_FILE)],
        cwd=str(dst),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"Failed to apply patch:\n{proc.stdout}\n{proc.stderr}"
    return dst


def test_patch_applies_cleanly_without_touching_stock_fedot(patched_fedot_dir: Path) -> None:
    assert (patched_fedot_dir / "fedot" / "preprocessing" / "data_types.py").exists()
    proc = subprocess.run(
        ["git", "-C", str(STOCK_FEDOT), "status", "--short"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout.strip() == "", f"Stock .runtime/FEDOT must remain unmodified, got:\n{proc.stdout}"


def test_hr_analytics_predict_none_in_mixed_numeric_column(patched_fedot_dir: Path) -> None:
    code = """
import json
import numpy as np
import pandas as pd
from fedot.preprocessing.data_types import (
    TableTypesCorrector,
    _process_predict_column_values_one_by_one,
)
from fedot.core.data.data import InputData
from fedot.core.repository.dataset_types import DataTypesEnum
from fedot.core.repository.tasks import Task, TaskTypesEnum

direct_err = None
direct_val = None
try:
    direct_val = _process_predict_column_values_one_by_one(None, float)
except Exception as exc:
    direct_err = f"{type(exc).__name__}: {exc}"

train_vals = [str(i) for i in range(1, 20)] + [">20", None, "6", "10", "15"]
train_df = pd.DataFrame({
    "experience": pd.Series(train_vals * 2, dtype="object"),
    "num": np.linspace(0.0, 1.0, len(train_vals) * 2),
})
y = pd.Series([0, 1] * len(train_vals), name="target")
test_df = pd.DataFrame({
    "experience": pd.Series([">20", None, "7", "1,5", pd.NA, "bad"], dtype="object"),
    "num": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
})

corrector = TableTypesCorrector()
inp_tr = InputData.from_dataframe(train_df, y, task=Task(TaskTypesEnum.classification), data_type=DataTypesEnum.table)
corrector.convert_data_for_fit(inp_tr)

inp_te = InputData.from_dataframe(test_df, None, task=Task(TaskTypesEnum.classification), data_type=DataTypesEnum.table)
predict_err = None
converted = None
try:
    corrector.convert_data_for_predict(inp_te)
    col0 = pd.to_numeric(pd.Series(inp_te.features[:, 0]), errors="coerce")
    converted = [None if pd.isna(v) else float(v) for v in col0.tolist()]
except Exception as exc:
    predict_err = f"{type(exc).__name__}: {exc}"

print(json.dumps({
    "direct_err": direct_err,
    "direct_is_nan": bool(direct_val is not None and pd.isna(direct_val)),
    "predict_err": predict_err,
    "converted": converted,
}))
"""
    stock_res = _run_worker(STOCK_FEDOT, code)
    assert stock_res["direct_err"] is not None and stock_res["direct_err"].startswith("TypeError:")
    assert stock_res["predict_err"] is not None and stock_res["predict_err"].startswith("TypeError:")

    patched_res = _run_worker(patched_fedot_dir, code)
    assert patched_res["direct_err"] is None
    assert patched_res["direct_is_nan"] is True
    assert patched_res["predict_err"] is None
    assert patched_res["converted"] == [None, None, 7.0, 1.5, None, None]


def test_fast_ica_default_cap_timeout_propagation_and_pca_fallback(patched_fedot_dir: Path) -> None:
    code = """
import json
import time
import numpy as np
from sklearn.decomposition import PCA
from fedot.core.data.data import InputData
from fedot.core.repository.dataset_types import DataTypesEnum
from fedot.core.repository.tasks import Task, TaskTypesEnum
from fedot.preprocessing.preprocessing import DataPreprocessor
from fedot.core.operations.operation_parameters import OperationParameters
from fedot.core.operations.evaluation.operation_implementations.data_operations.sklearn_transformations import (
    FastICAImplementation,
)

rng = np.random.default_rng(0)
# 1. Rank-deficient wide matrix (like anneal after OHE: 84 cols with 9 zero-var cols)
X_wide = rng.binomial(1, 0.25, size=(160, 84)).astype(np.float32)
X_wide[:, :9] = 0.0
y_wide = rng.integers(0, 5, size=160)
inp_wide = DataPreprocessor().obligatory_prepare_for_fit(
    InputData.from_numpy(X_wide, y_wide, task=Task(TaskTypesEnum.classification))
)

ica_wide = FastICAImplementation(OperationParameters(whiten="unit-variance"))
t0 = time.perf_counter()
ica_wide.fit(inp_wide)
wide_s = time.perf_counter() - t0
out_wide = ica_wide.transform(inp_wide)

# 2. Small matrix (n_samples < 20)
X_small = rng.normal(size=(12, 15)).astype(np.float32)
inp_small = DataPreprocessor().obligatory_prepare_for_fit(
    InputData.from_numpy(X_small, np.arange(12) % 2, task=Task(TaskTypesEnum.classification))
)
ica_small = FastICAImplementation(OperationParameters(whiten="unit-variance"))
ica_small.fit(inp_small)
out_small = ica_small.transform(inp_small)

# 3. TimeoutError must NOT be swallowed by ComponentAnalysisImplementation.fit
ica_timeout = FastICAImplementation(OperationParameters(whiten="unit-variance"))
class _TimeoutStub:
    def set_params(self, **kwargs): return self
    def fit(self, X): raise TimeoutError("synthetic timeout")
ica_timeout.pca = _TimeoutStub()
timeout_propagated = False
try:
    ica_timeout.fit(inp_wide)
except TimeoutError:
    timeout_propagated = True

# 4. Non-timeout failure falls back to bounded PCA(n_components=20), not unconstrained PCA()
ica_fallback = FastICAImplementation(OperationParameters(whiten="unit-variance"))
class _NanFailStub:
    def set_params(self, **kwargs): return self
    def fit(self, X): raise ValueError("array must not contain infs or NaNs")
ica_fallback.pca = _NanFailStub()
ica_fallback.fit(inp_wide)
fallback_is_pca = isinstance(ica_fallback.pca, PCA)
fallback_n_components = getattr(ica_fallback.pca, "n_components", None)

# 5. Downstream lgbm (enable_categorical=True) works after fast_ica reduces 84 -> 20 cols
from fedot.core.pipelines.pipeline_builder import PipelineBuilder
pipe_ica_lgbm = PipelineBuilder().add_node("fast_ica").add_node("lgbm").build()
pipe_ica_lgbm.fit(inp_wide, n_jobs=1)
ica_lgbm_pred = pipe_ica_lgbm.predict(inp_wide)

print(json.dumps({
    "wide_s": round(wide_s, 3),
    "wide_out_cols": int(out_wide.predict.shape[1]),
    "small_out_cols": int(out_small.predict.shape[1]),
    "timeout_propagated": timeout_propagated,
    "fallback_is_pca": fallback_is_pca,
    "fallback_n_components": fallback_n_components,
    "ica_lgbm_ok": bool(ica_lgbm_pred.predict.shape[0] == 160),
}))
"""
    res = _run_worker(patched_fedot_dir, code, timeout=25)
    assert res["wide_out_cols"] == 20
    assert res["wide_s"] < 5.0
    assert res["small_out_cols"] == 12
    assert res["timeout_propagated"] is True
    assert res["fallback_is_pca"] is True
    assert res["fallback_n_components"] == 20
    assert res["ica_lgbm_ok"] is True


def test_boostings_propagate_n_jobs_instead_of_dropping(patched_fedot_dir: Path) -> None:
    code = """
import json
from fedot.core.pipelines.pipeline_builder import PipelineBuilder
from fedot.core.operations.operation_parameters import OperationParameters
from fedot.core.operations.evaluation.operation_implementations.models.boostings_implementations import (
    FedotCatBoostClassificationImplementation,
    FedotCatBoostRegressionImplementation,
    FedotLightGBMClassificationImplementation,
    FedotLightGBMRegressionImplementation,
    FedotXGBoostClassificationImplementation,
    FedotXGBoostRegressionImplementation,
)

out = {}
specs = [
    ("xgb_cls", "xgboost", FedotXGBoostClassificationImplementation, "n_jobs"),
    ("xgb_reg", "xgboostreg", FedotXGBoostRegressionImplementation, "n_jobs"),
    ("lgbm_cls", "lgbm", FedotLightGBMClassificationImplementation, "n_jobs"),
    ("lgbm_reg", "lgbmreg", FedotLightGBMRegressionImplementation, "n_jobs"),
    ("cb_cls", "catboost", FedotCatBoostClassificationImplementation, "thread_count"),
    ("cb_reg", "catboostreg", FedotCatBoostRegressionImplementation, "thread_count"),
]
for key, op, cls, param_name in specs:
    pipe = PipelineBuilder().add_node(op).build()
    pipe.replace_n_jobs_in_nodes(1)
    impl = cls(OperationParameters(**pipe.root_node.parameters))
    out[key] = impl.model.get_params().get(param_name)
print(json.dumps(out))
"""
    stock = _run_worker(STOCK_FEDOT, code)
    assert stock["xgb_cls"] is None
    assert stock["xgb_reg"] is None
    assert stock["lgbm_cls"] is None
    assert stock["lgbm_reg"] is None

    patched = _run_worker(patched_fedot_dir, code)
    assert patched == {
        "xgb_cls": 1,
        "xgb_reg": 1,
        "lgbm_cls": 1,
        "lgbm_reg": 1,
        "cb_cls": 1,
        "cb_reg": 1,
    }


def test_pipeline_time_limit_and_objective_eval_deadline(patched_fedot_dir: Path) -> None:
    code = """
import json
import time
from datetime import timedelta
import numpy as np
from golem.core.optimisers.objective.objective import Objective
from fedot.core.composer.gp_composer.gp_composer import GPComposer
from fedot.core.data.data import InputData
from fedot.core.optimisers.objective.data_objective_eval import PipelineObjectiveEvaluate
from fedot.core.pipelines.pipeline_builder import PipelineBuilder
from fedot.core.repository.metrics_repository import ClassificationMetricsEnum, MetricsRepository
from fedot.core.repository.tasks import Task, TaskTypesEnum

roc_metric = {ClassificationMetricsEnum.ROCAUC: MetricsRepository.get_metric(ClassificationMetricsEnum.ROCAUC)}

rng = np.random.default_rng(7)
X = rng.normal(size=(60, 4))
y = (X[:, 0] > 0).astype(int)
inp_tr = InputData.from_numpy(X[:40], y[:40], task=Task(TaskTypesEnum.classification))
inp_te = InputData.from_numpy(X[40:], y[40:], task=Task(TaskTypesEnum.classification))

# 1. Pipeline._fit_with_time_limit rejects <=0s cleanly
pipe_zero = PipelineBuilder().add_node("logit").build()
zero_raised = False
try:
    pipe_zero.fit(inp_tr, time_constraint=timedelta(seconds=0), n_jobs=1)
except TimeoutError:
    zero_raised = True

# 2. Expired eval_deadline prevents any fold from starting
fits_expired = 0
def producer_two_folds():
    yield (inp_tr, inp_te)
    yield (inp_tr, inp_te)

class CountingEval(PipelineObjectiveEvaluate):
    def prepare_graph(self, graph, train_data, fold_id=None, n_jobs=-1, time_constraint=None):
        global fits_expired
        fits_expired += 1
        return super().prepare_graph(graph, train_data, fold_id, n_jobs, time_constraint=time_constraint)

ev_expired = CountingEval(
    objective=Objective(roc_metric),
    data_producer=producer_two_folds,
    eval_n_jobs=1,
    eval_deadline=time.monotonic() - 1.0,
)
fit_res_expired = ev_expired.evaluate(PipelineBuilder().add_node("logit").build())

# 3. Fold 1 timeout after fold 0 success must NOT return partial valid fitness
fold_calls = 0
class SecondFoldTimeoutEval(PipelineObjectiveEvaluate):
    def prepare_graph(self, graph, train_data, fold_id=None, n_jobs=-1, time_constraint=None):
        global fold_calls
        fold_calls += 1
        if fold_id == 1:
            raise TimeoutError("fold 1 timed out")
        return super().prepare_graph(graph, train_data, fold_id, n_jobs, time_constraint=time_constraint)

ev_partial = SecondFoldTimeoutEval(
    objective=Objective(roc_metric),
    data_producer=producer_two_folds,
    eval_n_jobs=1,
    time_constraint=timedelta(seconds=5),
)
fit_res_partial = ev_partial.evaluate(PipelineBuilder().add_node("logit").build())

# 4. Normal 2-fold eval with generous deadline succeeds and applies threadpool_limits
ev_ok = PipelineObjectiveEvaluate(
    objective=Objective(roc_metric),
    data_producer=producer_two_folds,
    eval_n_jobs=1,
    time_constraint=timedelta(seconds=10),
    eval_deadline=time.monotonic() + 30.0,
)
fit_res_ok = ev_ok.evaluate(PipelineBuilder().add_node("logit").build())

print(json.dumps({
    "zero_raised": zero_raised,
    "fits_expired": fits_expired,
    "expired_valid": bool(fit_res_expired.valid),
    "fold_calls_partial": fold_calls,
    "partial_valid": bool(fit_res_partial.valid),
    "ok_valid": bool(fit_res_ok.valid),
}))
"""
    res = _run_worker(patched_fedot_dir, code, timeout=25)
    assert res == {
        "zero_raised": True,
        "fits_expired": 0,
        "expired_valid": False,
        "fold_calls_partial": 2,
        "partial_valid": False,
        "ok_valid": True,
    }


def test_gp_composer_derives_deadline_and_per_fold_cap(patched_fedot_dir: Path) -> None:
    code = """
import json
import time
from datetime import timedelta
import numpy as np
from fedot.core.composer.composer_builder import ComposerBuilder
from fedot.core.data.data import InputData
from fedot.core.pipelines.pipeline_builder import PipelineBuilder
from fedot.core.pipelines.pipeline_composer_requirements import PipelineComposerRequirements
from fedot.core.repository.metrics_repository import ClassificationMetricsEnum
from fedot.core.repository.tasks import Task, TaskTypesEnum
import fedot.core.composer.gp_composer.gp_composer as gpc_mod

captured = {}
orig_cls = gpc_mod.PipelineObjectiveEvaluate
class SpyEval(orig_cls):
    def __init__(self, *args, **kwargs):
        captured["time_constraint"] = kwargs.get("time_constraint")
        captured["eval_deadline"] = kwargs.get("eval_deadline")
        captured["eval_n_jobs"] = kwargs.get("eval_n_jobs")
        super().__init__(*args, **kwargs)
gpc_mod.PipelineObjectiveEvaluate = SpyEval

rng = np.random.default_rng(1)
X = rng.normal(size=(80, 4))
y = (X[:, 0] > 0).astype(int)
inp = InputData.from_numpy(X, y, task=Task(TaskTypesEnum.classification))

reqs = PipelineComposerRequirements(
    primary=["logit", "scaling"],
    secondary=["logit"],
    timeout=timedelta(minutes=45),
    cv_folds=5,
    max_graph_fit_time=None,
    n_jobs=8,
    parallelization_mode="populational",
)
composer = (
    ComposerBuilder(task=Task(TaskTypesEnum.classification))
    .with_requirements(reqs)
    .with_initial_pipelines([PipelineBuilder().add_node("logit").build()])
    .with_metrics([ClassificationMetricsEnum.ROCAUC])
    .build()
)
# Stub optimizer.optimise so no actual training runs
composer.optimizer.optimise = lambda obj_fn: [composer.optimizer.graph_generation_params.adapter.adapt(PipelineBuilder().add_node("logit").build())]
t_before = time.monotonic()
composer.compose_pipeline(data=inp)
t_after = time.monotonic()

tc = captured["time_constraint"]
dl = captured["eval_deadline"]
print(json.dumps({
    "time_constraint_s": None if tc is None else round(tc.total_seconds(), 1),
    "deadline_offset_s": None if dl is None else round(dl - t_before, 1),
    "eval_n_jobs": captured["eval_n_jobs"],
}))
"""
    res = _run_worker(patched_fedot_dir, code, timeout=25)
    # 45 min = 2700s, 5 folds -> 2700 / (5 * 2) = 270s per fold
    assert res["time_constraint_s"] == 270.0
    assert 2690.0 <= res["deadline_offset_s"] <= 2710.0
    assert res["eval_n_jobs"] == 1


def test_cache_dir_creation_wal_mode_and_tmpdir_isolation(patched_fedot_dir: Path) -> None:
    code = """
import json
import os
import tempfile
from pathlib import Path
from fedot.core.utils import default_fedot_data_dir
from fedot.core.caching.operations_cache_db import OperationsCacheDB
from fedot.core.caching.preprocessing_cache_db import PreprocessingCacheDB

with tempfile.TemporaryDirectory() as tmp:
    os.environ["TMPDIR"] = tmp
    os.environ.pop("FEDOT_DATA_DIR", None)
    via_tmp = default_fedot_data_dir()

    explicit = os.path.join(tmp, "explicit_fedot")
    os.environ["FEDOT_DATA_DIR"] = explicit
    via_explicit = default_fedot_data_dir()

    missing_cache = os.path.join(tmp, "nested", "nonexistent_cache")
    op_err = None
    op_wal = None
    op_busy = None
    try:
        op_db = OperationsCacheDB(cache_dir=missing_cache)
        with op_db.connect() as conn:
            op_wal = conn.execute("PRAGMA journal_mode;").fetchone()[0]
            op_busy = conn.execute("PRAGMA busy_timeout;").fetchone()[0]
    except Exception as exc:
        op_err = f"{type(exc).__name__}: {exc}"

    prep_err = None
    prep_wal = None
    try:
        prep_db = PreprocessingCacheDB(cache_dir=os.path.join(tmp, "nested2", "prep_cache"))
        with prep_db.connect() as conn:
            prep_wal = conn.execute("PRAGMA journal_mode;").fetchone()[0]
    except Exception as exc:
        prep_err = f"{type(exc).__name__}: {exc}"

    print(json.dumps({
        "via_tmp_under_tmp": str(Path(via_tmp).resolve()).startswith(str(Path(tmp).resolve())),
        "via_explicit_matches": str(Path(via_explicit).resolve()) == str(Path(explicit).resolve()),
        "op_err": op_err,
        "op_wal": str(op_wal).lower() if op_wal else None,
        "op_busy": op_busy,
        "prep_err": prep_err,
        "prep_wal": str(prep_wal).lower() if prep_wal else None,
    }))
"""
    stock = _run_worker(STOCK_FEDOT, code)
    assert stock["op_err"] is not None and "FileNotFoundError" in stock["op_err"]

    patched = _run_worker(patched_fedot_dir, code)
    assert patched == {
        "via_tmp_under_tmp": True,
        "via_explicit_matches": True,
        "op_err": None,
        "op_wal": "wal",
        "op_busy": 15000,
        "prep_err": None,
        "prep_wal": "wal",
    }
