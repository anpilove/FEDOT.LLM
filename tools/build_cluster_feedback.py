#!/usr/bin/env python3
"""Build a leak-free Long-Budget Anonymous X-Ray & Error Feedback markdown report.

Reads ONLY clean DEV evaluations (`dev_calibration/*_c8.json` and
`candidate_results/goal-node-*-dev/*_c8.json`) from research-cluster, adds a fast
local single-model default reference (`lgbm` / `catboost` / `rf`) on the same
clean full-size DEV splits, anonymizes all dataset names, and validates the output
with `scan_messages_for_leakage()` so ZERO held-out benchmark tokens or solution
hints ever reach EvolveAgent.
"""
from __future__ import annotations

import argparse
import io
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tarfile
import tempfile
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

CLUSTER_HOST_DEFAULT = "anpilov.kirill2@research-cluster-anpilov-2ekirill2"
REMOTE_RUN_DEFAULT = "/home/anpilov.kirill2/evolvebench/runs/20261221-cluster-night"
REAL_HOME = "/Users/kirillanpilov"
TSH_BIN = "/usr/local/bin/tsh"

# Strictly anonymous labels matching OPENML_FULL_TASKS order per task type
ANON_MAP = {
    "spambase": ("dev_binary_1", "binary", "roc_auc", True),
    "kr-vs-kp": ("dev_binary_2", "binary", "roc_auc", True),
    "pendigits": ("dev_multiclass_1", "multiclass", "log_loss", False),
    "cmc": ("dev_multiclass_2", "multiclass", "log_loss", False),
    "abalone": ("dev_regression_1", "regression", "rmse", False),
    "Moneyball": ("dev_regression_2", "regression", "rmse", False),
}

ANON_MAP_V2 = {
    "adult": ("dev_v2_binary_1", "binary", "roc_auc", True),
    "jasmine": ("dev_v2_binary_2", "binary", "roc_auc", True),
    "MagicTelescope": ("dev_v2_binary_3", "binary", "roc_auc", True),
    "steel-plates-fault": ("dev_v2_multiclass_1", "multiclass", "log_loss", False),
    "fabert": ("dev_v2_multiclass_2", "multiclass", "log_loss", False),
    "volkert": ("dev_v2_multiclass_3", "multiclass", "log_loss", False),
    "socmob": ("dev_v2_regression_1", "regression", "rmse", False),
    "Ailerons": ("dev_v2_regression_2", "regression", "rmse", False),
}

_SINGLE_MODEL_SNIPPET = r'''
import json, sys, time
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import log_loss, mean_squared_error, roc_auc_score

req = json.loads(open(sys.argv[1]).read())
fedot_src = req["fedot_source"]
sys.path.insert(0, fedot_src)

import golem.core.paths as gp
import fedot.core.utils as fu
gp.default_data_dir = lambda: str(req["work_dir"] + "/golem")
fu.default_fedot_data_dir = lambda: str(req["work_dir"] + "/fedot")

from fedot.core.data.data import InputData
from fedot.core.pipelines.node import PipelineNode
from fedot.core.pipelines.pipeline import Pipeline
from fedot.core.repository.dataset_types import DataTypesEnum
from fedot.core.repository.tasks import Task, TaskTypesEnum

def _to_df(p):
    m = {}
    for col in p["columns"]:
        vals = p["data"][col]
        dt = p["dtypes"][col]
        if dt in ("obj_none", "str"):
            m[col] = pd.Series([np.nan if v is None else str(v) for v in vals], dtype=object)
        else:
            m[col] = pd.Series([np.nan if v is None else float(v) for v in vals], dtype="float64")
    return pd.DataFrame(m)

out = {}
for td in req["tasks"]:
    name = td["name"]
    tkind = td["task"]
    X_tr = _to_df(td["train_x"])
    X_te = _to_df(td["test_x"])
    if tkind == "regression":
        y_tr = np.asarray(td["train_y"], dtype=float)
        y_te = np.asarray(td["test_y"], dtype=float)
        ft = Task(TaskTypesEnum.regression)
        models = ("lgbmreg", "catboostreg", "rfr")
    else:
        le = LabelEncoder().fit(np.asarray(td["train_y"]))
        y_tr = le.transform(np.asarray(td["train_y"]))
        y_te = le.transform(np.asarray(td["test_y"]))
        ft = Task(TaskTypesEnum.classification)
        models = ("lgbm", "catboost", "rf")

    inp_tr = InputData.from_dataframe(X_tr, pd.Series(y_tr), task=ft, data_type=DataTypesEnum.table)
    inp_te = InputData.from_dataframe(X_te, pd.Series(np.zeros(len(X_te))), task=ft, data_type=DataTypesEnum.table)
    row = {}
    for m in models:
        t0 = time.monotonic()
        try:
            pipe = Pipeline(PipelineNode(m))
            pipe.fit(inp_tr)
            if tkind == "regression":
                pred = np.asarray(pipe.predict(inp_te).predict, dtype=float).reshape(-1)
                val = float(np.sqrt(mean_squared_error(y_te, pred)))
            elif tkind == "binary":
                p = np.asarray(pipe.predict(inp_te, output_mode="full_probs").predict, dtype=float)
                pos = p[:, 1] if p.ndim == 2 and p.shape[1] == 2 else p.reshape(-1)
                val = float(roc_auc_score(y_te, np.clip(pos, 0.0, 1.0)))
            else:
                p = np.asarray(pipe.predict(inp_te, output_mode="full_probs").predict, dtype=float)
                p = np.clip(p, 1e-7, 1.0 - 1e-7)
                p = p / p.sum(axis=1, keepdims=True)
                val = float(log_loss(y_te, p, labels=list(range(len(le.classes_)))))
            row[m] = {"metric": round(val, 6), "fit_s": round(time.monotonic() - t0, 2)}
        except Exception as exc:
            row[m] = {"error": f"{type(exc).__name__}: {str(exc)[:100]}"}
    out[name] = row

print(json.dumps(out))
'''


def _ensure_home_openml() -> None:
    cur_home = Path(os.environ.get("HOME", ""))
    if not (cur_home / "scikit_learn_data" / "openml").is_dir():
        real_home = Path(REAL_HOME)
        if (real_home / "scikit_learn_data" / "openml").is_dir():
            os.environ["HOME"] = str(real_home)


def _pull_cluster_dev_snapshot(snapshot_dir: Path, host: str, remote_run: str) -> None:
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    remote_cmd = (
        f"cd '{remote_run}' && tar -czf - "
        "$(ls dev_calibration/*_b180_*_c8.json dev_calibration/*_b300_*_c8.json dev_calibration/*_b900_*_c8.json "
        "candidate_results/goal-node-*-dev/*_c8.json 2>/dev/null)"
    )
    env = dict(os.environ, HOME=REAL_HOME)
    last_err = ""
    for attempt in range(1, 4):
        res = subprocess.run(
            [TSH_BIN, "ssh", host, remote_cmd],
            env=env,
            capture_output=True,
            timeout=90,
        )
        if res.returncode == 0 and res.stdout:
            with tarfile.open(fileobj=io.BytesIO(res.stdout), mode="r:gz") as tf:
                tf.extractall(snapshot_dir, filter="data")
            return
        last_err = (res.stderr or b"").decode("utf-8", errors="replace")[-300:]
    raise RuntimeError(f"Failed to pull DEV snapshot from cluster: {last_err}")


def _compute_single_model_refs(
    fedot_root: Path,
    python_exec: Path,
    *,
    suite: str = "openml",
) -> dict[str, Any]:
    from fedotllm.evolve_agent.dev_suite import generate_task

    anon_map = ANON_MAP_V2 if suite == "openml_v2" else ANON_MAP
    max_rows = 2000 if suite == "openml_v2" else None
    tasks = [generate_task(name, max_rows_override=max_rows) for name in anon_map]
    with tempfile.TemporaryDirectory(prefix="single_ref_") as tmp:
        w = Path(tmp)
        (w / "golem").mkdir()
        (w / "fedot").mkdir()
        req = w / "req.json"
        req.write_text(
            json.dumps({"fedot_source": str(fedot_root), "work_dir": str(w), "tasks": tasks}),
            encoding="utf-8",
        )
        script = w / "run.py"
        script.write_text(_SINGLE_MODEL_SNIPPET, encoding="utf-8")
        env = {
            "PATH": "/usr/bin:/bin:/usr/local/bin",
            "HOME": str(w),
            "TMPDIR": str(w),
            "PYTHONPATH": str(fedot_root),
            "CUDA_VISIBLE_DEVICES": "",
            "OMP_NUM_THREADS": "4",
            "OPENBLAS_NUM_THREADS": "4",
        }
        proc = subprocess.run(
            [str(python_exec), str(script), str(req)],
            env=env,
            capture_output=True,
            text=True,
            timeout=240,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Single-model ref failed: {proc.stderr[-800:]}")
        for line in reversed(proc.stdout.splitlines()):
            line = line.strip()
            if line.startswith("{") and line.endswith("}"):
                return json.loads(line)
        raise RuntimeError(f"No JSON from single-model ref: {proc.stdout[-500:]}")


def _rel_gain(stock_val: float, cand_val: float, higher_is_better: bool) -> float:
    denom = max(abs(stock_val), 1e-12)
    return 100.0 * (cand_val - stock_val) / denom if higher_is_better else 100.0 * (stock_val - cand_val) / denom


def _anonymize_error(err: str, anon_map: dict[str, tuple[str, str, str, bool]] = ANON_MAP) -> str:
    txt = str(err or "")
    for raw_name, (anon_name, _, _, _) in anon_map.items():
        txt = txt.replace(raw_name, anon_name)
    return txt


def _load_stock_v2_rows(source_dir: Path) -> dict[tuple[str, int, int], dict[str, Any]]:
    stock: dict[tuple[str, int, int], dict[str, Any]] = {}
    root = Path(source_dir)
    if not root.is_dir():
        return stock
    for fp in sorted(root.rglob("*_c8.json")):
        parts_low = fp.as_posix().lower()
        # Strictly exclude calibration gold/antigold controls from agent feedback
        if "gold" in parts_low or "antigold" in parts_low or "r2-node0004" in parts_low:
            continue
        if "stock" not in parts_low:
            continue
        try:
            d = json.loads(fp.read_text(encoding="utf-8"))
        except Exception:
            continue
        ds = str(d.get("dataset") or "")
        if ds not in ANON_MAP_V2:
            continue
        key = (ds, int(d.get("budget_s") or 0), int(d.get("seed") or 42))
        prev = stock.get(key)
        # Prefer complete valid runs over errors/incomplete
        if prev is None or (prev.get("metric") is None and d.get("metric") is not None):
            stock[key] = d
    return stock


def build_report_v2(
    source_dir: Path,
    single_refs: dict[str, Any],
    *,
    include_agent_dir_prefixes: tuple[str, ...] = (),
) -> str:
    """Build strictly anonymous, leak-free stock DEV-v2 X-ray report for EvolveAgent."""
    from fedotllm.evolve_agent.provider import scan_messages_for_leakage

    stock = _load_stock_v2_rows(source_dir)
    has_1h = any(b == 3600 for (_, b, _) in stock)
    lines = [
        "## Long-Budget 8-CPU Empirical X-Ray (Anonymous Real-World DEV-v2 Suite, Full Rows)",
        "The measurements below come from **stock FEDOT** running on **8 CPU, full-row** real-world tabular datasets (anonymous IDs only; no solution is prescribed). Diagnose bottlenecks directly from the telemetry and source code.",
        "",
        "### 1. Stock FEDOT Performance, Stage Times, Evolution & HPO Health (seed 42)",
    ]
    if has_1h:
        lines.append(
            "| Task | Metric | 900s | 3600s | 900->3600 Δ | Init(s) | Compose(s) | Tune(s) | Gens(best) | HPO valid/total | Final Pipeline | Fast Default Single Models (<=2k cap) |"
        )
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|")
    else:
        lines.append(
            "| Task | Metric | 900s | Init(s) | Compose(s) | Tune(s) | Gens | HPO valid/total | Final Pipeline | Fast Default Single Models (<=2k cap) |"
        )
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---|---|")

    hpo_error_agg: dict[str, int] = {}
    evo_zero_tasks: list[str] = []
    hpo_low_tasks: list[str] = []

    for ds_name, (anon, tkind, metric_name, hib) in ANON_MAP_V2.items():
        d900 = stock.get((ds_name, 900, 42))
        d3600 = stock.get((ds_name, 3600, 42))
        best = d3600 if (d3600 and d3600.get("metric") is not None) else d900

        m900 = f"{d900['metric']:.5f}" if (d900 and d900.get("metric") is not None) else ("ERR" if d900 else "—")
        m3600 = f"{d3600['metric']:.5f}" if (d3600 and d3600.get("metric") is not None) else ("ERR" if d3600 else "—")
        delta_s = "—"
        if d900 and d3600 and d900.get("metric") is not None and d3600.get("metric") is not None:
            delta_s = f"{_rel_gain(float(d900['metric']), float(d3600['metric']), hib):+.2f}%"

        st = (best.get("stage_times") or {}) if best else {}
        init_s = f"{st['initial_assumption_s']:.1f}" if isinstance(st.get("initial_assumption_s"), (int, float)) else "—"
        comp_s = f"{st['composing_s']:.1f}" if isinstance(st.get("composing_s"), (int, float)) else "—"
        tune_s = f"{st['tuning_s']:.1f}" if isinstance(st.get("tuning_s"), (int, float)) else "—"
        evo = (best.get("evolution") or {}) if best else {}
        gens = evo.get("generations_after_initial")
        if gens is None:
            gens = evo.get("generations_total")
        if best and (not evo.get("evolution_actually_ran")):
            evo_zero_tasks.append(anon)
        gens_s = str(gens) if gens is not None else "—"

        hpo_d = (best.get("hpo") or {}) if best else {}
        hv = int(hpo_d.get("hpo_valid_evals") or 0)
        hi = int(hpo_d.get("hpo_invalid_evals") or 0)
        ht = int(hpo_d.get("hpo_evals") or (hv + hi))
        denom = max(hv + hi, ht)
        if best and denom >= 5 and hv / max(denom, 1) < 0.5:
            hpo_low_tasks.append(f"{anon} ({hv}/{denom})")
        hpo_s = f"{hv}/{denom}" if best else "—"

        for row_d in (d900, d3600):
            if not row_d:
                continue
            for sample in ((row_d.get("hpo") or {}).get("hpo_error_samples") or []):
                if isinstance(sample, dict) and sample.get("error"):
                    err_txt = _anonymize_error(str(sample["error"]), ANON_MAP_V2)[:200]
                    hpo_error_agg[err_txt] = hpo_error_agg.get(err_txt, 0) + int(sample.get("count") or 1)

        pipe_s = str((best or {}).get("pipeline", "") or "")[:72].replace("|", "/")
        ref_parts = []
        for m, info in (single_refs.get(ds_name) or {}).items():
            if "metric" in info:
                ref_parts.append(f"{m}={info['metric']:.4f} ({info['fit_s']:.1f}s)")
        refs_s = "; ".join(ref_parts) or "—"

        if has_1h:
            lines.append(
                f"| {anon} ({tkind}) | {metric_name} | {m900} | {m3600} | {delta_s} | {init_s} | {comp_s} | {tune_s} | {gens_s} | {hpo_s} | `{pipe_s}` | {refs_s} |"
            )
        else:
            lines.append(
                f"| {anon} ({tkind}) | {metric_name} | {m900} | {init_s} | {comp_s} | {tune_s} | {gens_s} | {hpo_s} | `{pipe_s}` | {refs_s} |"
            )

    lines.extend(["", "### 2. Key Empirical Bottlenecks Observed in Stock FEDOT"])
    if evo_zero_tasks:
        lines.append(
            f"- **Evolution skipped / 0 generations:** `{', '.join(evo_zero_tasks)}` failed to complete post-initial evolutionary generations within the budget."
        )
    if hpo_low_tasks:
        lines.append(
            f"- **Severe HPO invalidity (<50% valid trials):** `{', '.join(hpo_low_tasks)}` wasted most tuning evaluations on failed/invalid trials."
        )
    if hpo_error_agg:
        lines.append("- **Top HPO exception samples captured inside real 8-CPU stock pipelines:**")
        for err_txt, cnt in sorted(hpo_error_agg.items(), key=lambda kv: kv[1], reverse=True)[:6]:
            lines.append(f"  - `{err_txt}` (x{cnt})")
    if not evo_zero_tasks and not hpo_low_tasks and not hpo_error_agg:
        lines.append("- Inspect stage times, final pipeline diversity, and HPO/ensembling architecture directly in `fedot/`.")

    # Optionally include ONLY explicitly allowlisted own-agent runs (never calibration gold controls)
    agent_rows: list[str] = []
    if include_agent_dir_prefixes and Path(source_dir).is_dir():
        for cdir in sorted(Path(source_dir).iterdir()):
            if not cdir.is_dir():
                continue
            low = cdir.name.lower()
            if "gold" in low or "antigold" in low or "stock" in low or "r2-node0004" in low:
                continue
            if not any(low.startswith(p.lower()) for p in include_agent_dir_prefixes):
                continue
            for b in (900, 3600):
                gains = []
                errs = 0
                hv_tot = ht_tot = 0
                for fp in sorted(cdir.glob(f"*_b{b}_*_c8.json")):
                    c = json.loads(fp.read_text(encoding="utf-8"))
                    s = stock.get((c.get("dataset"), b, int(c.get("seed") or 42)))
                    if c.get("error") or c.get("metric") is None:
                        errs += 1
                        continue
                    if s and s.get("metric") is not None:
                        gains.append(_rel_gain(float(s["metric"]), float(c["metric"]), bool(s["higher_is_better"])))
                        ch = c.get("hpo") or {}
                        hv = int(ch.get("hpo_valid_evals") or 0)
                        hi = int(ch.get("hpo_invalid_evals") or 0)
                        hv_tot += hv
                        ht_tot += hv + hi
                if gains or errs:
                    mean_s = f"{sum(gains)/len(gains):+.2f}%" if gains else "—"
                    med_s = f"{statistics.median(gains):+.2f}%" if gains else "—"
                    agent_rows.append(
                        f"| `{cdir.name}` | {b}s | {len(gains)} | {errs} | {mean_s} | {med_s} | {hv_tot}/{ht_tot} |"
                    )
    if agent_rows:
        lines.extend(
            [
                "",
                "### 3. Prior Own-Agent Evaluated Patches (Same Hardware, Anonymous DEV-v2)",
                "| Candidate | Budget | Paired N | Errors | Mean Δ | Median Δ | HPO valid/total |",
                "|---|---:|---:|---:|---:|---:|---:|",
                *agent_rows,
            ]
        )

    lines.extend(
        [
            "",
            "### Open Engineering Questions (No Preset Solution)",
            "- Reproducing HPO failures inside a real `Fedot.fit` or `TunerBuilder.tune` call (not isolated single-model tests) and eliminating wasted/invalid trials.",
            "- Increasing model/pipeline diversity, genuine out-of-fold validation integrity, and post-hoc ensembling / calibration under realistic 900s–3600s budgets.",
            "- Protecting initial-assumption, evolution, tuning, and ensembling stages from budget starvation or single-model collapse.",
            "- Always verify `unfit()`, `pd.DataFrame` + `np.ndarray`, unseen categories + NaN, and strict `oof[val_idx]` row alignment before submitting.",
        ]
    )

    text = "\n".join(lines) + "\n"
    scan_messages_for_leakage([{"role": "user", "content": text}])
    return text


def build_report(snapshot_dir: Path, single_refs: dict[str, Any]) -> str:
    from fedotllm.evolve_agent.provider import scan_messages_for_leakage

    stock_dir = snapshot_dir / "dev_calibration"
    stock: dict[tuple[str, int, int], dict[str, Any]] = {}
    for fp in sorted(stock_dir.glob("*_c8.json")):
        d = json.loads(fp.read_text(encoding="utf-8"))
        if d.get("metric") is not None and d.get("error") is None:
            stock[(d["dataset"], int(d["budget_s"]), int(d["seed"]))] = d

    lines = [
        "## Long-Budget 8-CPU Empirical X-Ray (Strict Anonymous DEV Suite, Full Rows)",
        "The observations below come from **8-CPU, full-row** runs at `180s / 300s / 900s` (distinct from the short local `35s` smoke gate above). No solution is prescribed — diagnose the root causes directly from the evidence.",
        "",
        "### 1. Stock FEDOT Trajectory (`180s -> 300s -> 900s`, seed 42) vs Fast Default Single Models",
        "| Task | Metric | 180s | 300s | 900s | 300->900 Δ | Gens(900s) | HPO valid(900s) | Final Pipeline (900s) | Fast Single-Model Default Refs |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    degraded_count = 0
    for ds_name, (anon, tkind, metric_name, hib) in ANON_MAP.items():
        d180 = stock.get((ds_name, 180, 42))
        d300 = stock.get((ds_name, 300, 42))
        d900 = stock.get((ds_name, 900, 42))
        m180 = f"{d180['metric']:.5f}" if d180 else "—"
        m300 = f"{d300['metric']:.5f}" if d300 else "—"
        m900 = f"{d900['metric']:.5f}" if d900 else "—"
        delta_s = "—"
        if d300 and d900:
            dg = _rel_gain(float(d300["metric"]), float(d900["metric"]), hib)
            if dg < 0:
                degraded_count += 1
            delta_s = f"{dg:+.2f}%"
        gens = (d900.get("evolution") or {}).get("generations_after_initial") if d900 else "—"
        hpo_d = (d900.get("hpo") or {}) if d900 else {}
        hpo_s = f"{hpo_d.get('hpo_valid_evals')}/{hpo_d.get('hpo_evals')}" if hpo_d else "—"
        pipe_s = str(d900.get("pipeline", ""))[:65].replace("|", "/") if d900 else "—"
        ref_parts = []
        for m, info in (single_refs.get(ds_name) or {}).items():
            if "metric" in info:
                ref_parts.append(f"{m}={info['metric']:.4f} ({info['fit_s']:.1f}s)")
        lines.append(
            f"| {anon} ({tkind}) | {metric_name} | {m180} | {m300} | {m900} | {delta_s} | {gens} | {hpo_s} | `{pipe_s}` | {'; '.join(ref_parts)} |"
        )

    lines.extend(
        [
            "",
            f"- **Key empirical anomaly:** Increasing budget from `300s` to `900s` **degraded** final holdout quality on **{degraded_count}/6** tasks, and several `900s` runs collapsed to a single simple estimator (`[rf]`, `[rfr]`, `[xgboost]`, or `[catboost, resample]`), sometimes trailing a single fast default model fitted in seconds.",
            "- **HPO failure rate in real 8-CPU pipelines:** Stock `dev_binary_1` (`900s s42`: `1/796` valid) and `dev_multiclass_1` (`900s s42`: `1/508` valid) still waste >99% of HPO evaluations whenever `catboost` is tuned inside a real pipeline.",
            "",
            "### 2. Observed 8-CPU Runtime & Error Diagnostics From Prior Round-1 Patches",
            "| Patch ID | 180s mean/IQM | 300s mean/IQM | 900s mean/IQM | Failures | HPO valid (900s vs stock) |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )

    sample_errors: list[str] = []
    cand_root = snapshot_dir / "candidate_results"
    if cand_root.is_dir():
        for cdir in sorted(cand_root.iterdir()):
            if not cdir.is_dir():
                continue
            by_b: dict[int, list[dict[str, Any]]] = {}
            fails_total = 0
            for fp in sorted(cdir.glob("*_c8.json")):
                c = json.loads(fp.read_text(encoding="utf-8"))
                by_b.setdefault(int(c["budget_s"]), []).append(c)
                if c.get("error"):
                    fails_total += 1
                    err_lines = _anonymize_error(str(c["error"])).strip().splitlines()
                    last_line = err_lines[-1][:180] if err_lines else "unknown"
                    tag = f"{cdir.name}/{ANON_MAP.get(c['dataset'], (c['dataset'],))[0]} ({c['budget_s']}s): `{last_line}`"
                    if len(sample_errors) < 6 and tag not in sample_errors:
                        sample_errors.append(tag)

            cells = {}
            hpo900 = "—"
            for b in (180, 300, 900):
                gains = []
                ch_v = ch_t = sh_v = sh_t = 0
                for c in by_b.get(b, []):
                    s = stock.get((c["dataset"], b, int(c["seed"])))
                    if c.get("metric") is None or c.get("error") or s is None:
                        continue
                    gains.append(_rel_gain(float(s["metric"]), float(c["metric"]), bool(s["higher_is_better"])))
                    ch, sh = c.get("hpo") or {}, s.get("hpo") or {}
                    ch_v += int(ch.get("hpo_valid_evals") or 0)
                    ch_t += int(ch.get("hpo_valid_evals") or 0) + int(ch.get("hpo_invalid_evals") or 0)
                    sh_v += int(sh.get("hpo_valid_evals") or 0)
                    sh_t += int(sh.get("hpo_valid_evals") or 0) + int(sh.get("hpo_invalid_evals") or 0)
                if gains:
                    sg = sorted(gains)
                    k = len(sg) // 4
                    iqm = sum(sg[k : len(sg) - k]) / len(sg[k : len(sg) - k]) if len(sg) >= 4 else statistics.median(sg)
                    cells[b] = f"{sum(gains)/len(gains):+.2f}% / {iqm:+.2f}%"
                    if b == 900:
                        hpo900 = f"{ch_v}/{ch_t} (stock {sh_v}/{sh_t})"
                else:
                    cells[b] = "pending"
            label = cdir.name.replace("goal-", "r1-")
            lines.append(f"| `{label}` | {cells[180]} | {cells[300]} | {cells[900]} | {fails_total} | {hpo900} |")

    if sample_errors:
        lines.extend(["", "#### Representative Unhandled Runtime Errors Seen at 8 CPU"])
        for e in sample_errors:
            lines.append(f"- {e}")

    lines.extend(
        [
            "",
            "### 3. Distilled Evidence From Round-1 (Do Not Repeat Failed Mechanisms)",
            "- Editing `search_space.py` alone (`r1-node-0001-dev`) did **NOT** fix CatBoost HPO invalidity in real pipelines (`dev_binary_1 900s`: still `1/1011` valid) and hit `BrokenProcessPool` serialization crashes.",
            "- A post-history ensemble that rarely activates (`r1-node-0002-dev`) yielded `10/12` ties (`0.00%`) across `180s/300s/900s`.",
            "- Rebalancing compose/tune timeout using only the initial-assumption cost (`r1-node-0017-dev`) helped at `180s/300s` (`+2.43% / +4.11%`) by unlocking evolution on `dev_multiclass_1`, but reversed at `900s` (`-0.96%`) by dumping extra budget into a broken HPO loop (`1312/5221` valid).",
            "- Bound-based early-stopping CV (`r1-node-0018-dev`) had `0` wins and `2` losses at `180s` and `300s`.",
            "- **Open scientific problems worth solving cleanly in Round 2:** (a) find the *remaining* root cause making CatBoost HPO fail >99% inside real pipelines (reproduce with an actual `Fedot.fit` or `TunerBuilder.tune` call in `run_python`, not just isolated `CatBoostClassifier`), (b) prevent evolution from collapsing to weak single models or degrading from `300s -> 900s` (e.g., genuine always-active diversity/ensembling, validation integrity, preventing harmful `resample` wrapping of boosting), (c) eliminate `loky` `BrokenProcessPool` serialization fragility, and (d) improve calibration/regularization/defaults with verified L0 A/B evidence.",
        ]
    )

    text = "\n".join(lines) + "\n"
    scan_messages_for_leakage([{"role": "user", "content": text}])
    return text


def main() -> int:
    _ensure_home_openml()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=["openml", "openml_v2"], default="openml")
    parser.add_argument("--source-dir", type=Path, default=None, help="Directory with pulled *_c8.json stock results (for openml_v2)")
    parser.add_argument("--include-agent-prefix", action="append", default=[], help="Allowlisted own-agent dir prefixes to summarize (never gold/antigold)")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "runs/goal-20261221-round2/cluster_long_xray.md")
    parser.add_argument("--snapshot-dir", type=Path, default=REPO_ROOT / "runs/goal-20261221-round2/cluster_dev_snapshot")
    parser.add_argument("--fedot-root", type=Path, default=REPO_ROOT / ".runtime/FEDOT_stock_v1_clean")
    parser.add_argument("--python-executable", type=Path, default=REPO_ROOT / ".runtime/worker/bin/python")
    parser.add_argument("--skip-pull", action="store_true")
    parser.add_argument("--skip-single-refs", action="store_true")
    args = parser.parse_args()

    if args.suite == "openml_v2":
        src = args.source_dir or args.snapshot_dir
        single_refs = (
            {}
            if args.skip_single_refs
            else _compute_single_model_refs(
                args.fedot_root.resolve(),
                args.python_executable.absolute(),
                suite="openml_v2",
            )
        )
        md = build_report_v2(
            src,
            single_refs,
            include_agent_dir_prefixes=tuple(args.include_agent_prefix or ()),
        )
    else:
        if not args.skip_pull:
            _pull_cluster_dev_snapshot(args.snapshot_dir, CLUSTER_HOST_DEFAULT, REMOTE_RUN_DEFAULT)
        single_refs = (
            {}
            if args.skip_single_refs
            else _compute_single_model_refs(
                args.fedot_root.resolve(),
                args.python_executable.absolute(),
                suite="openml",
            )
        )
        md = build_report(args.snapshot_dir, single_refs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(md, encoding="utf-8")
    print(f"WROTE_XRAY {args.out} ({len(md)} chars)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
