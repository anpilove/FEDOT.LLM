"""Unit tests for Stage 0 wiring dead-code gate and autonomous multi-round CampaignController."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

from fedotllm.evolve_agent.campaign import (
    AutonomousCampaign,
    CampaignConfig,
    assert_no_leakage,
    compose_orthogonal_stack,
    evaluate_paired_promotion,
    load_forbidden_dataset_names,
    render_anonymized_round_feedback,
    select_orthogonal_candidates,
)
from fedotllm.evolve_agent.wiring_gate import parse_added_python_lines, run_wiring_activation_probe


def test_parse_added_python_lines_ignores_imports_and_docstrings(tmp_path: Path):
    fedot_dir = tmp_path / "fedot" / "core"
    fedot_dir.mkdir(parents=True)
    target = fedot_dir / "helper.py"
    target.write_text(
        '"""Module doc."""\n'
        "import math\n"
        "\n"
        "def compute(x):\n"
        '    """Fn doc."""\n'
        "    y = x + 1\n"
        "    return y * 2\n",
        encoding="utf-8",
    )
    diff = (
        "--- /dev/null\n"
        "+++ b/fedot/core/helper.py\n"
        "@@ -0,0 +1,7 @@\n"
        '+"""Module doc."""\n'
        "+import math\n"
        "+\n"
        "+def compute(x):\n"
        '+    """Fn doc."""\n'
        "+    y = x + 1\n"
        "+    return y * 2\n"
    )
    parsed = parse_added_python_lines(diff, candidate_root=tmp_path)
    assert parsed["new_files"] == ["fedot/core/helper.py"]
    # Only lines 6 and 7 are executable body statements
    assert parsed["added_executable_lines"] == {"fedot/core/helper.py": [6, 7]}
    assert parsed["total_added_executable_lines"] == 2


def test_wiring_gate_blocks_unwired_new_module(tmp_path: Path):
    """Simulate a minimal fake fedot tree where a new module is added but never imported by Fedot.fit()."""
    api_dir = tmp_path / "fedot" / "api"
    core_dir = tmp_path / "fedot" / "core"
    api_dir.mkdir(parents=True)
    core_dir.mkdir(parents=True)
    (tmp_path / "fedot" / "__init__.py").write_text("", encoding="utf-8")
    (api_dir / "__init__.py").write_text("", encoding="utf-8")
    (api_dir / "main.py").write_text(
        "import numpy as np\n"
        "class _Pipe:\n"
        "    def unfit(self): pass\n"
        "class Fedot:\n"
        "    def __init__(self, **kw): self.current_pipeline = _Pipe()\n"
        "    def fit(self, features, target): return self.current_pipeline\n"
        "    def predict_proba(self, features): return np.full((len(features), 3), 1.0/3.0)\n",
        encoding="utf-8",
    )
    (core_dir / "dead_mod.py").write_text(
        "def unused_helper(x):\n    return x + 42\n",
        encoding="utf-8",
    )
    diff = (
        "--- /dev/null\n"
        "+++ b/fedot/core/dead_mod.py\n"
        "@@ -0,0 +1,2 @@\n"
        "+def unused_helper(x):\n"
        "+    return x + 42\n"
    )
    res = run_wiring_activation_probe(tmp_path, diff, Path(sys.executable), timeout_s=5, watchdog_s=30)
    assert res["passed"] is False
    assert "fedot/core/dead_mod.py" in res["unimported_new_files"]
    assert "Unwired new module" in str(res["error"])


def test_wiring_gate_passes_wired_code(tmp_path: Path):
    api_dir = tmp_path / "fedot" / "api"
    core_dir = tmp_path / "fedot" / "core"
    api_dir.mkdir(parents=True)
    core_dir.mkdir(parents=True)
    (tmp_path / "fedot" / "__init__.py").write_text("", encoding="utf-8")
    (api_dir / "__init__.py").write_text("", encoding="utf-8")
    (core_dir / "active_mod.py").write_text(
        "def active_helper(n):\n    return n + 1\n",
        encoding="utf-8",
    )
    (api_dir / "main.py").write_text(
        "import numpy as np\n"
        "from fedot.core.active_mod import active_helper\n"
        "class _Pipe:\n"
        "    def unfit(self): pass\n"
        "class Fedot:\n"
        "    def __init__(self, **kw): self.current_pipeline = _Pipe()\n"
        "    def fit(self, features, target):\n"
        "        _ = active_helper(len(features))\n"
        "        return self.current_pipeline\n"
        "    def predict_proba(self, features): return np.full((len(features), 3), 1.0/3.0)\n",
        encoding="utf-8",
    )
    diff = (
        "--- /dev/null\n"
        "+++ b/fedot/core/active_mod.py\n"
        "@@ -0,0 +1,2 @@\n"
        "+def active_helper(n):\n"
        "+    return n + 1\n"
    )
    res = run_wiring_activation_probe(tmp_path, diff, Path(sys.executable), timeout_s=5, watchdog_s=30)
    assert res["passed"] is True
    assert res["executed_added_lines"] >= 1
    assert res["unimported_new_files"] == []


def test_select_and_compose_orthogonal_stack(tmp_path: Path):
    base = tmp_path / "base_fedot"
    (base / "fedot").mkdir(parents=True)
    (base / "fedot" / "a.py").write_text("X = 1\n", encoding="utf-8")
    (base / "fedot" / "b.py").write_text("Y = 1\n", encoding="utf-8")

    nodes_dir = tmp_path / "nodes"
    for nid, fname, diff in [
        ("node-0001", "fedot/a.py", "--- a/fedot/a.py\n+++ b/fedot/a.py\n@@ -1 +1 @@\n-X = 1\n+X = 2\n"),
        ("node-0002", "fedot/a.py", "--- a/fedot/a.py\n+++ b/fedot/a.py\n@@ -1 +1 @@\n-X = 1\n+X = 3\n"),
        ("node-0003", "fedot/b.py", "--- a/fedot/b.py\n+++ b/fedot/b.py\n@@ -1 +1 @@\n-Y = 1\n+Y = 9\n"),
    ]:
        (nodes_dir / nid).mkdir(parents=True)
        (nodes_dir / nid / "patch.diff").write_text(diff, encoding="utf-8")

    arch = tmp_path / "archive.json"
    arch.write_text(
        json.dumps(
            {
                "nodes": [
                    {"node_id": "node-0001", "status": "evaluated_fast", "stage0_pass": True, "auditor_verdict": "PASS", "changed_paths": ["fedot/a.py"], "title": "A1", "fast_eval": {"mean_relative_gain_pct": 1.2}},
                    {"node_id": "node-0002", "status": "evaluated_fast", "stage0_pass": True, "auditor_verdict": "PASS", "changed_paths": ["fedot/a.py"], "title": "A2 overlap", "fast_eval": {"mean_relative_gain_pct": 0.5}},
                    {"node_id": "node-0003", "status": "evaluated_fast", "stage0_pass": True, "auditor_verdict": "PASS", "changed_paths": ["fedot/b.py"], "title": "B1", "fast_eval": {"mean_relative_gain_pct": 0.8}},
                ]
            }
        ),
        encoding="utf-8",
    )
    selected = select_orthogonal_candidates(arch, nodes_dir, max_layers=3)
    assert [c["node_id"] for c in selected] == ["node-0001", "node-0003"]

    composed = compose_orthogonal_stack(base, selected, tmp_path / "stacked")
    assert len(composed["applied_layers"]) == 2
    assert (tmp_path / "stacked" / "fedot" / "a.py").read_text() == "X = 2\n"
    assert (tmp_path / "stacked" / "fedot" / "b.py").read_text() == "Y = 9\n"


def test_paired_promotion_and_leakage_guard(tmp_path: Path):
    base = {
        "t1": {"task": "binary", "metric": 0.90, "higher_is_better": True},
        "t2": {"task": "multiclass", "metric": 1.00, "higher_is_better": False},
        "t3": {"task": "regression", "metric": 10.0, "higher_is_better": False},
        "t4": {"task": "binary", "metric": 0.85, "higher_is_better": True},
    }
    good = {
        "t1": {"task": "binary", "metric": 0.91, "higher_is_better": True, "wall_seconds": 3500},
        "t2": {"task": "multiclass", "metric": 0.85, "higher_is_better": False, "wall_seconds": 3500},
        "t3": {"task": "regression", "metric": 9.8, "higher_is_better": False, "wall_seconds": 3500},
        "t4": {"task": "binary", "metric": 0.85, "higher_is_better": True, "wall_seconds": 3500},
    }
    v_ok = evaluate_paired_promotion(base, good)
    assert v_ok["decision"] == "PROMOTE"
    assert v_ok["errors"] == 0 and v_ok["mean_gain_pct"] > 3.0

    bad = dict(good)
    bad["t2"] = {"task": "multiclass", "metric": 1.50, "higher_is_better": False, "wall_seconds": 3500}
    v_bad = evaluate_paired_promotion(base, bad)
    assert v_bad["decision"] == "REJECT"
    assert "worst_task" in v_bad["reason"]

    # Leakage guard catches TabArena / sealed names
    reg = tmp_path / "dataset_registry.json"
    reg.write_text(
        json.dumps({"tiers": {"sealed_exam": {"datasets": [{"dataset_name": "secret_hospital_2026"}]}}}),
        encoding="utf-8",
    )
    forb = load_forbidden_dataset_names(reg)
    assert assert_no_leakage("Used secret_hospital_2026 score", forb) == ["secret_hospital_2026"]
    assert assert_no_leakage("Used TabArena leaderboard", forb) == ["tabarena"]
    fb = render_anonymized_round_feedback(1, [{"node_id": "node-0001", "title": "OOF ensemble"}], v_ok, forbidden_names=forb)
    assert "PROMOTE" in fb


def test_autonomous_campaign_promotes_and_stops_on_plateau(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "dataset_registry.json").write_text(json.dumps({"tiers": {}}), encoding="utf-8")

    init_fedot = tmp_path / "init_fedot"
    (init_fedot / "fedot").mkdir(parents=True)
    (init_fedot / "fedot" / "mod.py").write_text("VAL = 1\n", encoding="utf-8")

    def fake_round(round_idx: int, round_dir: Path, champ_root: Path, ctx: Path, harness: Path):
        (round_dir / "nodes" / "node-0001").mkdir(parents=True)
        cur = (champ_root / "fedot" / "mod.py").read_text().strip()
        nxt = f"VAL = {round_idx + 1}"
        (round_dir / "nodes" / "node-0001" / "patch.diff").write_text(
            f"--- a/fedot/mod.py\n+++ b/fedot/mod.py\n@@ -1 +1 @@\n-{cur}\n+{nxt}\n",
            encoding="utf-8",
        )
        (round_dir / "archive.json").write_text(
            json.dumps(
                {
                    "nodes": [
                        {
                            "node_id": "node-0001",
                            "status": "evaluated_fast",
                            "stage0_pass": True,
                            "auditor_verdict": "PASS",
                            "changed_paths": ["fedot/mod.py"],
                            "title": f"Upgrade R{round_idx}",
                            "fast_eval": {"mean_relative_gain_pct": 1.0},
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )
        return {"returncode": 0, "result_exists": True, "cost_usd": 0.20}

    def fake_eval(round_idx: int, champ_root: Path, stack_dir: Path):
        base = {"t1": {"task": "binary", "metric": 0.80, "higher_is_better": True}}
        # Round 1 wins (+5%), Round 2 & 3 tie (0%) -> plateau stop!
        cand_m = 0.84 if round_idx == 1 else 0.80
        cand = {"t1": {"task": "binary", "metric": cand_m, "higher_is_better": True, "wall_seconds": 3600}}
        return base, cand

    cfg = CampaignConfig(
        campaign_dir=tmp_path / "camp",
        initial_fedot_root=init_fedot,
        repo_root=repo,
        max_rounds=5,
        max_stale_rounds=2,
        max_campaign_cost_usd=10.0,
    )
    camp = AutonomousCampaign(cfg, round_runner=fake_round, paired_evaluator=fake_eval)
    state = camp.run()

    assert state["status"] == "stopped_plateau"
    assert state["completed_rounds"] == 3
    assert len(state["champion_history"]) == 2  # r0 + promoted r1
    assert (Path(state["current_champion_root"]) / "fedot" / "mod.py").read_text() == "VAL = 2\n"
    assert abs(state["total_cost_usd"] - 0.60) < 1e-6
