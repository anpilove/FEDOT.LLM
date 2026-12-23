"""Unit and integration tests for fedotllm.evolve_agent (Research-First AIDE + AlphaEvolve)."""
import io
import json
from pathlib import Path
import sys
from unittest import mock
import urllib.error

import pytest

from fedotllm.evolve_agent.agent import (
    NICHES,
    SPRINT_TOOLS,
    EvolveOrchestrator,
    _chat_with_length_recovery,
    _compact_messages,
    build_system_prompt,
)
from fedotllm.evolve_agent.archive import SolutionArchive
from fedotllm.evolve_agent.coding_baseline import CODING_BASELINE_TOOLS, CodingAgentBaseline
from fedotllm.evolve_agent.dev_suite import (
    HOLDOUT_DENYLIST,
    OPENML_FULL_TASKS,
    OPENML_HOLDOUT_TASKS,
    TABARENA_DENYLIST,
    assert_not_tabarena,
    dev_suite_fingerprint,
    generate_contract_cases,
    generate_holdout_task,
    generate_stress_cases,
    generate_task,
    list_holdout_tasks,
    list_tasks,
    load_custom_tasks,
    openml_cache_available,
    openml_holdout_cache_available,
    payload_to_df,
    relative_gain_pct,
)
from fedotllm.evolve_agent.evaluator import (
    CACHE_SCHEMA_VERSION,
    DevEvaluator,
    anonymize_eval_report,
    is_valid_baseline_cache,
)
from fedotllm.evolve_agent.literature import read_arxiv_paper, search_arxiv
from fedotllm.evolve_agent.profiler import is_valid_profile_cache, render_profile_report
from fedotllm.evolve_agent.provider import OpenRouterClient
from fedotllm.evolve_agent.telemetry import extract_history_telemetry, extract_model_telemetry
from fedotllm.evolve_agent.workspace import FedotWorkspace


def _make_fake_fedot_tree(root: Path) -> Path:
    (root / "fedot" / "api").mkdir(parents=True, exist_ok=True)
    (root / "fedot" / "__init__.py").write_text('__version__ = "0.7.5"\n', encoding="utf-8")
    (root / "fedot" / "api" / "__init__.py").write_text("", encoding="utf-8")
    (root / "fedot" / "api" / "main.py").write_text(
        "def run_algo():\n    return 1\n", encoding="utf-8"
    )
    (root / "setup.py").write_text("from setuptools import setup\nsetup(name='fedot')\n", encoding="utf-8")
    return root


def _make_fake_golem_tree(root: Path) -> Path:
    (root / "core").mkdir(parents=True, exist_ok=True)
    (root / "core" / "evo.py").write_text("def evolve():\n    return 'golem'\n", encoding="utf-8")
    return root


def test_tabarena_denylist_and_electricity_removed():
    assert len(TABARENA_DENYLIST) >= 51
    assert "electricity" not in OPENML_FULL_TASKS
    for forbidden in ("diamonds", "credit-g", "airfoil_self_noise", "houses", "hiva_agnostic"):
        with pytest.raises(ValueError, match="TabArena"):
            assert_not_tabarena(forbidden)
    for name in OPENML_FULL_TASKS:
        assert name.lower() not in TABARENA_DENYLIST


@pytest.mark.skipif(not openml_cache_available(), reason="Local OpenML cache not present")
def test_openml_clean_iid_suite_loads_offline():
    assert list_tasks("fast", suite="openml") == ["spambase", "cmc", "abalone"]
    assert list_tasks("full", suite="openml") == [
        "spambase",
        "kr-vs-kp",
        "pendigits",
        "cmc",
        "abalone",
        "Moneyball",
    ]
    for name in OPENML_FULL_TASKS:
        t = generate_task(name)
        df_tr = payload_to_df(t["train_x"])
        df_te = payload_to_df(t["test_x"], index=t["row_ids"])
        assert len(df_tr) == t["n_train"] > 500
        assert len(df_te) == t["n_test"] > 200
        assert list(df_tr.columns) == list(df_te.columns)


def test_domain_custom_tasks_loader(tmp_path):
    csv_path = tmp_path / "risk.csv"
    lines = ["f1,f2,cat,target"] + [
        f"{i * 0.1},{i % 5},{'a' if i % 2 == 0 else 'b'},{i % 2}" for i in range(40)
    ]
    csv_path.write_text("\n".join(lines), encoding="utf-8")
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {"datasets": [{"name": "bank_risk", "file": "risk.csv", "target": "target", "task": "binary"}]}
        ),
        encoding="utf-8",
    )
    loaded = load_custom_tasks(tmp_path)
    assert "bank_risk" in loaded
    assert loaded["bank_risk"]["n_train"] == 30
    assert loaded["bank_risk"]["n_test"] == 10


def test_literature_firewall_and_parsing(tmp_path):
    with pytest.raises(ValueError, match="Firewall"):
        search_arxiv("TabArena leaderboard results", mode="general")
    with pytest.raises(ValueError, match="Firewall"):
        search_arxiv("best model for bank-marketing", mode="general")

    fake_xml = b"""<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom">
      <entry>
        <id>http://arxiv.org/abs/2407.04491v1</id>
        <title>Better by Default: Strong Pre-Tuned MLPs</title>
        <summary>Modern tabular ML defaults and ensembling.</summary>
        <published>2024-07-05T00:00:00Z</published>
        <author><name>David Holzmuller</name></author>
      </entry>
      <entry>
        <id>http://arxiv.org/abs/2506.16791v1</id>
        <title>TabArena: A Living Benchmark</title>
        <summary>Should be filtered in general mode.</summary>
        <published>2025-06-20T00:00:00Z</published>
      </entry>
    </feed>"""

    with mock.patch("fedotllm.evolve_agent.literature._http_get", return_value=fake_xml):
        res_gen = search_arxiv("tabular ensembling", max_results=5, mode="general")
        assert res_gen["count"] == 1
        assert res_gen["papers"][0]["arxiv_id"] == "2407.04491v1"
        res_dom = search_arxiv("TabArena ensembling", max_results=5, mode="domain")
        assert res_dom["count"] == 2

    fake_html = b"<html><body><h1>Intro</h1><p>" + (b"Detailed method explanation. " * 20) + b"</p></body></html>"
    with mock.patch("fedotllm.evolve_agent.literature._http_get", side_effect=[fake_xml, fake_html]):
        paper = read_arxiv_paper("2407.04491", cache_dir=tmp_path / "papers", mode="general")
    assert paper["source"] == "arxiv_html"
    assert "Detailed method explanation" in paper["content"]
    assert (tmp_path / "papers" / "2407.04491.json").is_file()


def test_synthetic_suite_and_stage0_contracts():
    assert len(list_tasks("fast", suite="synthetic")) == 3
    assert len(list_tasks("full", suite="synthetic")) == 5
    contracts = generate_contract_cases()
    assert len(contracts) == 3
    assert contracts[1]["input_format"] == "numpy"
    assert relative_gain_pct(0.80, 0.84, True) == pytest.approx(5.0)
    assert relative_gain_pct(1.00, 0.90, False) == pytest.approx(10.0)


def test_workspace_edit_search_revert_overlay_and_export(tmp_path):
    stock = _make_fake_fedot_tree(tmp_path / "stock")
    golem = _make_fake_golem_tree(tmp_path / "golem")
    ws = FedotWorkspace(stock, tmp_path / "work", golem_root=golem)

    assert "fedot/api/main.py" in ws.list_files()["files"]
    assert "golem/core/evo.py" in ws.list_files(scope="golem")["files"]
    assert "def evolve" in ws.read_file("golem/core/evo.py", scope="golem")["content"]

    with pytest.raises(ValueError, match="SyntaxError"):
        ws.edit_file("fedot/api/main.py", "return 1", "return (")

    ws.edit_file("fedot/api/main.py", "return 1", "return 42")
    ws.create_file("fedot/api/helper.py", "VALUE = 7\n")
    changed = ws.changed_files()
    assert set(changed) == {"fedot/api/main.py", "fedot/api/helper.py"}
    export_dir = ws.export_overlay(tmp_path / "export", changed, {"tag": "v1"})
    assert (export_dir / "fedot_source" / "fedot" / "api" / "helper.py").is_file()
    ws.revert_file("fedot/api/main.py")
    ws.revert_file("fedot/api/helper.py")
    assert ws.changed_files() == {}


def test_archive_ladder_margin_novelty_and_scratchpad(tmp_path):
    archive = SolutionArchive(tmp_path / "run", min_improvement_margin=0.5)

    # +0.3% does NOT pass Ladder initial threshold (>0.5%)
    n0 = archive.record(
        parent_id="stock",
        title="Tiny gain",
        hypothesis="h0",
        changed_files={"fedot/a.py": "x=0"},
        patch_diff="",
        reflection="too small",
        niche="other",
        stage0_pass=True,
        stage_reached="full_evaluated",
        full_eval={"eval_id": "e0", "mode": "full", "all_valid": True, "mean_relative_gain_pct": 0.3, "min_task_gain_pct": 0.1, "mean_runtime_ratio": 1.0, "wins": 2, "ties": 4, "losses": 0, "failures": 0},
    )
    assert n0["is_best"] is False
    assert archive.best_node_id is None

    # +3.4% promotes to best
    n1 = archive.record(
        parent_id="stock",
        title="Clean ensemble",
        hypothesis="h1",
        prediction="beats stock across types",
        papers_used=["2407.04491"],
        changed_files={"fedot/a.py": "x=2"},
        patch_diff="-old_important_line_alpha = compute_value(1)\n+new_ensemble_logic_beta = blend(x)\n+extra_line_gamma_12345 = normalize(y)\n+extra_line_delta_67890 = clip(z)\n",
        reflection="broad win",
        niche="ensembling",
        stage0_pass=True,
        stage_reached="full_evaluated",
        full_eval={"eval_id": "e1", "mode": "full", "all_valid": True, "mean_relative_gain_pct": 3.4, "min_task_gain_pct": -0.5, "by_task_type": {"binary": 3.0, "multiclass": 4.0, "regression": 3.2}, "mean_runtime_ratio": 1.05, "wins": 5, "ties": 1, "losses": 0, "failures": 0},
    )
    assert n1["is_best"] is True
    assert archive.best_node_id == "node-0002"
    assert "2407.04491" in archive.read_scratchpad()

    # +3.6% (+0.2% over best) rejected by Ladder +0.5% margin
    n2 = archive.record(
        parent_id="node-0002",
        title="Noise bump",
        hypothesis="h2",
        changed_files={"fedot/a.py": "x=3"},
        patch_diff="",
        reflection="tiny bump",
        niche="ensembling",
        stage0_pass=True,
        stage_reached="full_evaluated",
        full_eval={"eval_id": "e2", "mode": "full", "all_valid": True, "mean_relative_gain_pct": 3.6, "min_task_gain_pct": 0.0, "mean_runtime_ratio": 1.0, "wins": 5, "ties": 1, "losses": 0, "failures": 0},
    )
    assert n2["is_best"] is False
    assert archive.best_node_id == "node-0002"

    # +4.0% (+0.6% over best) DOES beat best
    n3 = archive.record(
        parent_id="node-0002",
        title="Real jump",
        hypothesis="h3",
        changed_files={"fedot/a.py": "x=4"},
        patch_diff="",
        reflection="clear win",
        niche="ensembling",
        stage0_pass=True,
        stage_reached="full_evaluated",
        full_eval={"eval_id": "e3", "mode": "full", "all_valid": True, "mean_relative_gain_pct": 4.0, "min_task_gain_pct": 0.2, "mean_runtime_ratio": 1.02, "wins": 6, "ties": 0, "losses": 0, "failures": 0},
    )
    assert n3["is_best"] is True
    assert archive.best_node_id == "node-0004"

    # Single-task outlier (+3.83% mean, negative median, 2W/1T/3L) MUST be rejected!
    n_outlier = archive.record(
        parent_id="stock",
        title="Outlier spike",
        hypothesis="h_out",
        changed_files={"fedot/a.py": "x=99"},
        patch_diff="",
        reflection="single task spike",
        niche="other",
        stage0_pass=True,
        stage_reached="full_evaluated",
        full_eval={
            "eval_id": "e_out",
            "mode": "full",
            "all_valid": True,
            "mean_relative_gain_pct": 3.83,
            "median_relative_gain_pct": -0.2,
            "min_task_gain_pct": -1.5,
            "mean_runtime_ratio": 1.0,
            "wins": 2,
            "ties": 1,
            "losses": 3,
            "failures": 0,
        },
    )
    assert n_outlier["is_best"] is False
    assert n_outlier["is_niche_elite"] is False
    assert archive.best_node_id == "node-0004"

    # Constant-tweak-only detection
    ct = archive.check_diff_novelty("node-0002", "-learning_rate = 0.05\n+learning_rate = 0.08\n")
    assert ct["is_constant_tweak_only"] is True
    assert ct["ok"] is False

    # Anti-cycling detection (re-introducing deleted ancestor line)
    cyc_diff = (
        "+old_important_line_alpha = compute_value(1)\n"
        "+another_brand_new_line_111 = foo()\n"
        "+another_brand_new_line_222 = bar()\n"
    )
    cyc = archive.check_diff_novelty("node-0002", cyc_diff)
    assert cyc["is_cyclic"] is True
    assert cyc["ok"] is False


def test_anonymize_eval_report_strips_dataset_names():
    report = {
        "eval_id": "eval-0001",
        "mean_relative_gain_pct": 2.5,
        "by_task_type": {"binary": 2.0, "multiclass": 3.0},
        "search_skipped_tasks": ["spambase", "cmc"],
        "tasks": {
            "spambase": {"name": "spambase", "task": "binary", "stock_metric": 0.9, "candidate_metric": 0.92},
            "cmc": {"name": "cmc", "task": "multiclass", "stock_metric": 1.1, "candidate_metric": 0.95},
        },
    }
    anon = anonymize_eval_report(report)
    assert anon["anonymized"] is True
    assert "spambase" not in json.dumps(anon)
    assert "cmc" not in json.dumps(anon)
    assert set(anon["tasks"]) == {"task_binary_1", "task_multiclass_1"}
    assert anon["search_skipped_tasks"] == ["task_binary_1", "task_multiclass_1"]
    assert anon["by_task_type"] == {"binary": 2.0, "multiclass": 3.0}


def test_provider_preserves_reasoning_and_length_recovery(tmp_path):
    client = OpenRouterClient("sk-test-123", reasoning_effort="high", trace_dir=tmp_path / "trace")
    ok_resp = {
        "id": "gen-1",
        "model": "z-ai/glm-5.3-flash",
        "choices": [
            {
                "finish_reason": "stop",
                "message": {
                    "role": "assistant",
                    "content": "done",
                    "reasoning_details": [{"type": "thinking", "text": "..."}],
                },
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "cost": 0.001},
    }

    class FakeResp:
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False
        def read(self):
            return json.dumps(ok_resp).encode()

    err = urllib.error.HTTPError(client.URL, 429, "rate limit", {}, io.BytesIO(b"busy"))
    with mock.patch("urllib.request.urlopen", side_effect=[err, FakeResp()]), mock.patch("time.sleep"):
        out = client.chat([{"role": "user", "content": "hi"}])

    assert out["message"]["reasoning_details"] == [{"type": "thinking", "text": "..."}]

    calls = []

    def fake_chat(messages, tools=None, *, reasoning_effort=None, tool_choice="auto"):
        calls.append(reasoning_effort)
        if len(calls) == 1:
            return {"finish_reason": "length", "content": None, "tool_calls": [], "message": {"role": "assistant", "content": None}}
        return {"finish_reason": "tool_calls", "content": None, "tool_calls": [{"id": "1"}], "message": {"role": "assistant", "content": None, "tool_calls": [{"id": "1"}]}}

    with mock.patch.object(client, "chat", side_effect=fake_chat):
        recovered = _chat_with_length_recovery(client, [{"role": "user", "content": "go"}], [])
    assert calls == [None, "low"]
    assert len(recovered["tool_calls"]) == 1


def test_orchestrator_research_first_end_to_end(tmp_path):
    stock = _make_fake_fedot_tree(tmp_path / "stock")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    ws = FedotWorkspace(stock, run_dir / "workspace")
    ev = DevEvaluator(run_dir, stock, Path(sys.executable), cpus=4, suite="synthetic")
    archive = SolutionArchive(run_dir)
    client = OpenRouterClient("sk-test")

    fake_profile = {
        "suite": "synthetic",
        "cpus": 4,
        "profile_seconds": 20,
        "tasks": [
            {
                "name": "binary_mixed",
                "task": "binary",
                "metric_name": "roc_auc",
                "metric": 0.80,
                "n_train": 1600,
                "n_test": 800,
                "n_features": 18,
                "time_limit": 20,
                "stage_times": {"initial_assumption_s": 2.0, "composing_s": 12.0, "tuning_s": 5.0, "total_fit_s": 19.0, "predict_s": 0.1},
                "concurrency": {"peak_threads": 16, "peak_child_procs": 4},
                "swallowed_exceptions_count": 2,
                "swallowed_exceptions_sample": ["ValueError: empty features"],
                "evolution": {"selected_preset": "best_quality", "was_optimised": True, "was_tuned": True, "generations_count": 3, "evaluated_individuals": 15, "valid_individuals": 12, "unique_pipelines": 8, "internal_cv_fitness": -0.82, "top_pipelines": []},
                "final_pipeline": "rf",
                "hotspots": [],
            }
        ],
    }

    fake_search = {"query": "tabular AutoML ensemble", "count": 1, "papers": [{"arxiv_id": "2407.04491", "title": "RealMLP", "published": "2024-07-05", "authors": ["Holzmuller"], "abstract": "...", "url": "..."}]}

    responses = iter([
        # Phase 2 Turn 1: live arXiv search
        {
            "finish_reason": "tool_calls",
            "content": None,
            "cost": 0.001,
            "tool_calls": [{"id": "r1", "type": "function", "function": {"name": "search_arxiv", "arguments": json.dumps({"query": "tabular AutoML ensemble"})}}],
            "message": {"role": "assistant", "content": None, "tool_calls": [{"id": "r1", "type": "function", "function": {"name": "search_arxiv", "arguments": "{}"}}]},
        },
        # Phase 2 Turn 2: propose literature-backed hypothesis
        {
            "finish_reason": "tool_calls",
            "content": None,
            "cost": 0.001,
            "tool_calls": [{"id": "p1", "type": "function", "function": {"name": "propose_hypotheses", "arguments": json.dumps({"hypotheses": [{"niche": "ensembling", "title": "OOF ensemble", "hypothesis": "Blend top pipelines", "prediction": "+3% across types", "papers_used": ["2407.04491"], "expected_mechanism": "Weighted average"}]})}}],
            "message": {"role": "assistant", "content": None, "tool_calls": [{"id": "p1", "type": "function", "function": {"name": "propose_hypotheses", "arguments": "{}"}}]},
        },
        # Sprint 1 DRAFT: edit -> submit (triggers bug in mock)
        {
            "finish_reason": "tool_calls",
            "content": None,
            "cost": 0.001,
            "tool_calls": [{"id": "d1", "type": "function", "function": {"name": "edit_file", "arguments": json.dumps({"path": "fedot/api/main.py", "old_text": "return 1", "new_text": "return -1"})}}],
            "message": {"role": "assistant", "content": None, "tool_calls": [{"id": "d1", "type": "function", "function": {"name": "edit_file", "arguments": "{}"}}]},
        },
        {
            "finish_reason": "tool_calls",
            "content": None,
            "cost": 0.001,
            "tool_calls": [{"id": "d2", "type": "function", "function": {"name": "submit_candidate", "arguments": json.dumps({"title": "OOF ensemble", "hypothesis": "Blend", "prediction": "+3%", "papers_used": ["2407.04491"], "reflection": "Draft"})}}],
            "message": {"role": "assistant", "content": None, "tool_calls": [{"id": "d2", "type": "function", "function": {"name": "submit_candidate", "arguments": "{}"}}]},
        },
        # Sprint 2 DEBUG: fix -> submit (passes cascade + anonymized)
        {
            "finish_reason": "tool_calls",
            "content": None,
            "cost": 0.001,
            "tool_calls": [{"id": "f1", "type": "function", "function": {"name": "edit_file", "arguments": json.dumps({"path": "fedot/api/main.py", "old_text": "return -1", "new_text": "return 99"})}}],
            "message": {"role": "assistant", "content": None, "tool_calls": [{"id": "f1", "type": "function", "function": {"name": "edit_file", "arguments": "{}"}}]},
        },
        {
            "finish_reason": "tool_calls",
            "content": None,
            "cost": 0.001,
            "tool_calls": [{"id": "f2", "type": "function", "function": {"name": "submit_candidate", "arguments": json.dumps({"title": "Fix OOF ensemble", "hypothesis": "Blend fixed", "prediction": "+3%", "papers_used": ["2407.04491"], "reflection": "Fixed crash"})}}],
            "message": {"role": "assistant", "content": None, "tool_calls": [{"id": "f2", "type": "function", "function": {"name": "submit_candidate", "arguments": "{}"}}]},
        },
    ])

    def fake_cascade(cand_root, **_kw):
        code = (Path(cand_root) / "fedot/api/main.py").read_text()
        if "return -1" in code:
            return {"stage_reached": "stage0_failed", "stage0": {"passed": False, "cases": {}, "error": "ValueError: negative return"}, "fast_eval": None, "full_eval": None, "traceback": "ValueError: negative return"}
        return {
            "stage_reached": "full_evaluated",
            "stage0": {"passed": True, "cases": {}, "error": None},
            "fast_eval": {"eval_id": "eval-0001", "mode": "fast", "all_valid": True, "mean_relative_gain_pct": 4.0, "mean_runtime_ratio": 1.0, "wins": 3, "ties": 0, "losses": 0, "failures": 0, "tasks": {"spambase": {"task": "binary"}}},
            "full_eval": {"eval_id": "eval-0002", "mode": "full", "all_valid": True, "mean_relative_gain_pct": 4.5, "min_task_gain_pct": 1.0, "by_task_type": {"binary": 4.0, "multiclass": 5.0, "regression": 4.5}, "mean_runtime_ratio": 1.02, "wins": 5, "ties": 0, "losses": 0, "failures": 0, "tasks": {"spambase": {"task": "binary"}, "cmc": {"task": "multiclass"}}},
            "traceback": None,
        }

    def fake_smoke(cand_root, **_kw):
        code = (Path(cand_root) / "fedot/api/main.py").read_text()
        if "return -1" in code:
            return {"passed": False, "cases": {}, "error": "ValueError: negative return"}
        return {"passed": True, "cases": {}, "error": None}

    orch = EvolveOrchestrator(
        run_dir=run_dir,
        workspace=ws,
        evaluator=ev,
        archive=archive,
        client=client,
        mode="general",
        num_drafts=1,
        max_iterations=2,
        sprint_steps=4,
        planner_steps=4,
    )
    with mock.patch("fedotllm.evolve_agent.agent.profile_stock", return_value=fake_profile), mock.patch(
        "fedotllm.evolve_agent.agent.search_arxiv", return_value=fake_search
    ), mock.patch.object(ev, "get_or_run_stock_baseline", return_value={"tasks": {}}), mock.patch.object(
        ev, "run_contract_smoke", side_effect=fake_smoke
    ), mock.patch.object(
        ev, "evaluate_cascade", side_effect=fake_cascade
    ), mock.patch.object(client, "chat", side_effect=lambda *a, **kw: next(responses)):
        result = orch.run()

    assert result["status"] == "completed"
    assert result["mode"] == "general"
    assert result["best_node_id"] == "node-0002"
    # Verify dataset names were anonymized inside the archived eval
    assert "spambase" not in (run_dir / "nodes/node-0002/full_eval.json").read_text()
    assert "task_binary_1" in (run_dir / "nodes/node-0002/full_eval.json").read_text()
    assert (run_dir / "meta_scratchpad.md").is_file()
    assert (run_dir / "report.md").is_file()


def test_compact_messages_never_splits_tool_group():
    msgs = [{"role": "user", "content": "goal"}]
    for i in range(20):
        msgs.append({"role": "assistant", "content": None, "tool_calls": [{"id": f"c{i}"}]})
        msgs.append({"role": "tool", "tool_call_id": f"c{i}", "content": "{}"})
    compacted = _compact_messages(msgs, "summary", "stock", [], keep_tail=5)
    assert compacted[2]["role"] != "tool"


def test_optimization_strategy_niche_and_evolve_agent_naming(tmp_path):
    assert NICHES[0] == "optimization_strategy"
    prompt = build_system_prompt(8, 45, 90, mode="general")
    assert "EvolveAgent" in prompt
    assert "EvolveAgent v2" not in prompt
    assert "optimization_strategy" in prompt
    assert "run_regressions" not in prompt

    sprint_tool_names = {t["function"]["name"] for t in SPRINT_TOOLS}
    assert "run_regressions" not in sprint_tool_names
    assert "run_python" in sprint_tool_names

    # MVP mode disables live arXiv tools and caps debug depth
    stock = _make_fake_fedot_tree(tmp_path / "stock")
    run_dir = tmp_path / "mvp_run"
    run_dir.mkdir()
    ws = FedotWorkspace(stock, run_dir / "workspace")
    ev = DevEvaluator(run_dir, stock, Path(sys.executable), cpus=4, suite="synthetic")
    orch = EvolveOrchestrator(
        run_dir=run_dir,
        workspace=ws,
        evaluator=ev,
        archive=SolutionArchive(run_dir),
        client=OpenRouterClient("sk-test"),
        mvp_mode=True,
    )
    assert orch.enable_arxiv is False
    assert orch.max_debug_depth == 1
    assert "search_arxiv" not in {t["function"]["name"] for t in orch._planner_tools()}
    assert "search_arxiv" not in {t["function"]["name"] for t in orch._sprint_tools()}


def test_stress_cases_preserve_none_and_are_non_blocking(tmp_path):
    cases = generate_stress_cases()
    assert [c["name"] for c in cases] == [
        "stress_mixed_object_none_predict",
        "stress_highdim_collinear_budget",
    ]
    for case in cases:
        assert case["name"].lower() not in TABARENA_DENYLIST

    df_te = payload_to_df(cases[0]["test_x"])
    assert df_te["mixed_num_str"].dtype == object
    assert any(v is None for v in df_te["mixed_num_str"].tolist())
    assert cases[1]["max_wall_seconds"] == 30.0

    stock = _make_fake_fedot_tree(tmp_path / "stock")
    ev = DevEvaluator(tmp_path / "run", stock, Path(sys.executable), cpus=4, suite="synthetic")

    def fake_eval(task_data, fedot_source, time_limit, **kwargs):
        if task_data["name"].startswith("stress_"):
            return {
                "name": task_data["name"],
                "task": task_data["task"],
                "metric": None,
                "wall_seconds": 35.0,
                "error": "TypeError: float() argument must be a string or a real number, not 'NoneType'",
            }
        return {
            "name": task_data["name"],
            "task": task_data["task"],
            "metric": 0.9,
            "wall_seconds": 2.0,
            "error": None,
        }

    with mock.patch.object(ev, "_eval_single_task", side_effect=fake_eval):
        out = ev.run_contract_smoke(stock, include_stress=True)

    assert out["passed"] is True
    assert out["error"] is None
    assert out["stress_diagnostics"]["passed_count"] == 0
    assert out["stress_diagnostics"]["total"] == 2
    assert out["stress_diagnostics"]["cases"]["stress_highdim_collinear_budget"]["budget_ok"] is False

    # Profile report must NOT leak Track R stress diagnostics into EvolveAgent,
    # and MUST render caller-separated tuner/composer observability cleanly.
    report = render_profile_report(
        {
            "suite": "openml",
            "cpus": 4,
            "profile_seconds": 90,
            "tasks": [
                {
                    "name": "cmc",
                    "task": "multiclass",
                    "metric_name": "log_loss",
                    "metric": 0.95,
                    "n_train": 1000,
                    "n_test": 400,
                    "n_features": 9,
                    "time_limit": 90,
                    "stage_times": {"initial_assumption_s": 1.0, "composing_s": 50.0, "tuning_s": 0.4, "total_fit_s": 51.4, "predict_s": 0.1},
                    "concurrency": {"peak_threads": 4, "peak_child_procs": 4},
                    "swallowed_exceptions_count": 6,
                    "swallowed_exceptions_sample": [],
                    "composer_evals": {"total": 2, "valid": 2, "invalid": 0, "top_errors": []},
                    "tuner_evals": {
                        "total": 3,
                        "valid": 1,
                        "invalid": 2,
                        "top_errors": ["CatBoostError: only one of the parameters border_count, max_bin (x6)"],
                    },
                    "evolution": {"selected_preset": "best_quality", "was_optimised": True, "was_tuned": True, "generations_total": 3, "generations_after_initial": 2, "valid_offspring_count": 8, "novel_valid_offspring_count": 6, "unique_pipelines": 10, "internal_cv_fitness": 0.92, "top_pipelines": []},
                    "hpo": {"hpo_ran": True, "was_tuned": True, "tuning_s": 0.4, "hpo_evals": 3},
                    "final_pipeline": "catboost",
                    "hotspots": [],
                }
            ],
            "stress_diagnostics": out["stress_diagnostics"],
        }
    )
    assert "stress_mixed_object_none_predict" not in report
    assert "tuner_evals=1/3 valid" in report
    assert "CatBoostError: only one of the parameters border_count, max_bin" in report
    assert "cmc" not in report


def test_workspace_preserves_crlf_and_minimal_diff(tmp_path):
    stock = _make_fake_fedot_tree(tmp_path / "stock")
    crlf_file = stock / "fedot" / "api" / "crlf_mod.py"
    crlf_file.write_bytes(b"a = 1\r\nb = 2\r\nc = 3\r\n")
    ws = FedotWorkspace(stock, tmp_path / "work")

    ws.edit_file("fedot/api/crlf_mod.py", "b = 2", "b = 99")
    raw_after = (ws.candidate_root / "fedot" / "api" / "crlf_mod.py").read_bytes()
    assert raw_after == b"a = 1\r\nb = 99\r\nc = 3\r\n"

    diff_text = ws.diff()
    removed = [l for l in diff_text.splitlines() if l.startswith("-") and not l.startswith("---")]
    added = [l for l in diff_text.splitlines() if l.startswith("+") and not l.startswith("+++")]
    assert removed == ["-b = 2"]
    assert added == ["+b = 99"]


def test_noop_improve_sprint_skips_cascade_and_search_arxiv_logged(tmp_path):
    stock = _make_fake_fedot_tree(tmp_path / "stock")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    ws = FedotWorkspace(stock, run_dir / "workspace")
    ev = DevEvaluator(run_dir, stock, Path(sys.executable), cpus=4, suite="synthetic")
    archive = SolutionArchive(run_dir)
    client = OpenRouterClient("sk-test")

    n1 = archive.record(
        parent_id="stock",
        title="Base win",
        hypothesis="h1",
        changed_files={"fedot/api/main.py": "def run_algo():\n    return 42\n"},
        patch_diff="-    return 1\n+    return 42\n",
        reflection="ok",
        niche="optimization_strategy",
        stage0_pass=True,
        stage_reached="full_evaluated",
        full_eval={"eval_id": "e1", "mode": "full", "all_valid": True, "mean_relative_gain_pct": 3.0, "min_task_gain_pct": 0.0, "mean_runtime_ratio": 1.0, "wins": 5, "ties": 0, "losses": 0, "failures": 0},
    )
    orch = EvolveOrchestrator(
        run_dir=run_dir,
        workspace=ws,
        evaluator=ev,
        archive=archive,
        client=client,
        sprint_steps=4,
    )
    fake_search = {"query": "q", "count": 1, "papers": [{"arxiv_id": "2407.04491", "title": "RealMLP"}]}
    with mock.patch("fedotllm.evolve_agent.agent.search_arxiv", return_value=fake_search):
        orch._execute_shared_tool("search_arxiv", {"query": "q"})
    assert any("2407.04491" in p for p in orch.papers_consulted)

    # Simulate an improve sprint that returns no edits beyond parent
    no_edit_resp = {
        "finish_reason": "stop",
        "content": "thinking",
        "tool_calls": [],
        "message": {"role": "assistant", "content": "thinking"},
    }
    with mock.patch.object(client, "chat", return_value=no_edit_resp), mock.patch.object(
        ev, "evaluate_cascade", side_effect=AssertionError("Should not run cascade on no-op diff")
    ):
        rec = orch._run_sprint(
            {
                "operator": "improve",
                "parent_id": n1["node_id"],
                "niche": "optimization_strategy",
                "title": "Noop improve",
                "hypothesis": "h",
                "prediction": "p",
                "papers_used": [],
                "debug_depth": 0,
                "brief": "try improving",
            },
            "profile",
        )
    assert rec["stage_reached"] == "no_changes"


def test_telemetry_distinguishes_initial_population_from_valid_offspring():
    class _Fit:
        def __init__(self, valid, value):
            self.valid = valid
            self.value = value

    class _Op:
        def __init__(self, type_, parents):
            self.type_ = type_
            self.parent_individuals = parents

    class _Ind:
        def __init__(self, uid, graph, valid, value, op=None, native_gen=0):
            self.uid = uid
            self.graph = graph
            self.fitness = _Fit(valid, value)
            self.parent_operator = op
            self.parents = list(op.parent_individuals) if op else []
            self.native_generation = native_gen

    class _Hist:
        def __init__(self, gens):
            self.generations = gens

    g0_a = _Ind("u0", "rf", True, -0.80, op=None, native_gen=0)
    g0_b = _Ind("u1", "logit", True, -0.75, op=None, native_gen=0)

    # Only generation 0: evolution_actually_ran must be False!
    tel_gen0 = extract_history_telemetry(_Hist([[g0_a, g0_b]]))
    assert tel_gen0["generations_total"] == 1
    assert tel_gen0["generations_after_initial"] == 0
    assert tel_gen0["valid_offspring_count"] == 0
    assert tel_gen0["evolution_actually_ran"] is False

    # Generation 1: elitism carry-over of g0_a, 1 invalid mutation, 1 duplicate-graph valid mutation, 1 novel valid crossover
    g1_inv = _Ind("u2", "bad_pipe", False, None, op=_Op("mutation", [g0_a]), native_gen=1)
    g1_dup = _Ind("u3", "rf", True, -0.81, op=_Op("mutation", [g0_a]), native_gen=1)
    g1_nov = _Ind("u4", "catboost(scaling)", True, -0.86, op=_Op("crossover", [g0_a, g0_b]), native_gen=1)

    tel_gen1 = extract_history_telemetry(_Hist([[g0_a, g0_b], [g0_a, g1_inv, g1_dup, g1_nov]]))
    assert tel_gen1["generations_total"] == 2
    assert tel_gen1["generations_after_initial"] == 1
    assert tel_gen1["initial_population_size"] == 2
    assert tel_gen1["offspring_candidates_total"] == 3
    assert tel_gen1["valid_offspring_count"] == 2
    assert tel_gen1["novel_valid_offspring_count"] == 1
    assert tel_gen1["offspring_by_operator"] == {"crossover": 1, "mutation": 2}
    assert tel_gen1["evolution_actually_ran"] is True

    class _FakeModel:
        params = {"preset": "best_quality"}
        history = _Hist([[g0_a, g0_b], [g0_a, g1_nov]])
        api_composer = type("C", (), {"was_optimised": True, "was_tuned": True})()

    full_tel = extract_model_telemetry(
        _FakeModel(),
        stage_times={"initial_assumption_s": 1.2, "composing_s": 40.0, "tuning_s": 25.0},
        hpo_evals=18,
        total_fit_s=66.2,
        predict_s=0.1,
    )
    assert full_tel["evolution"]["selected_preset"] == "best_quality"
    assert full_tel["evolution"]["evolution_actually_ran"] is True
    assert full_tel["hpo"]["hpo_ran"] is True
    assert full_tel["hpo"]["hpo_evals"] == 18


def test_cache_schema_invalidation_rejects_stale_v1_cache(tmp_path):
    stock = _make_fake_fedot_tree(tmp_path / "stock")
    ev = DevEvaluator(tmp_path / "run", stock, Path(sys.executable), cpus=4, fast_seconds=20, suite="synthetic")
    fp = dev_suite_fingerprint("synthetic", "fast")
    expected_tasks = list_tasks("fast", suite="synthetic")

    # Stale v1 cache (missing cache_schema_version, fingerprints, evolution/hpo)
    stale_v1 = {
        "suite": "synthetic",
        "mode": "fast",
        "cpus": 4,
        "time_limit": 20,
        "seed": 42,
        "tasks": {name: {"metric": 0.8} for name in expected_tasks},
    }
    assert not is_valid_baseline_cache(
        stale_v1,
        expected_suite="synthetic",
        expected_mode="fast",
        expected_cpus=4,
        expected_time_limit=20,
        expected_seed=42,
        expected_stock_fp=ev.stock_fingerprint,
        expected_suite_fp=fp,
        expected_tasks=expected_tasks,
    )

    valid_v2 = {
        "cache_schema_version": CACHE_SCHEMA_VERSION,
        "stock_fingerprint": ev.stock_fingerprint,
        "suite_fingerprint": fp,
        "suite": "synthetic",
        "mode": "fast",
        "cpus": 4,
        "time_limit": 20,
        "seed": 42,
        "tasks": {name: {"metric": 0.8, "evolution": {}, "hpo": {}} for name in expected_tasks},
    }
    assert is_valid_baseline_cache(
        valid_v2,
        expected_suite="synthetic",
        expected_mode="fast",
        expected_cpus=4,
        expected_time_limit=20,
        expected_seed=42,
        expected_stock_fp=ev.stock_fingerprint,
        expected_suite_fp=fp,
        expected_tasks=expected_tasks,
    )
    # Wrong stock fingerprint invalidates cache
    assert not is_valid_baseline_cache(
        valid_v2,
        expected_suite="synthetic",
        expected_mode="fast",
        expected_cpus=4,
        expected_time_limit=20,
        expected_seed=42,
        expected_stock_fp="different_fp",
        expected_suite_fp=fp,
        expected_tasks=expected_tasks,
    )
    assert not is_valid_profile_cache(
        {"suite": "synthetic", "cpus": 4, "profile_seconds": 45, "tasks": []},
        expected_suite="synthetic",
        expected_cpus=4,
        expected_seconds=45,
        expected_seed=42,
        expected_stock_fp=ev.stock_fingerprint,
        expected_suite_fp=fp,
    )


def test_holdout_suite_disjoint_from_dev_and_tabarena():
    dev_lower = {x.lower() for x in OPENML_FULL_TASKS}
    holdout_lower = {x.lower() for x in OPENML_HOLDOUT_TASKS}
    assert dev_lower.isdisjoint(holdout_lower)
    assert holdout_lower.isdisjoint(TABARENA_DENYLIST)
    assert holdout_lower == set(HOLDOUT_DENYLIST)

    with pytest.raises(ValueError, match="DEV dataset"):
        generate_holdout_task("spambase")
    with pytest.raises(ValueError, match="Firewall"):
        search_arxiv("benchmarks on energy_efficiency dataset", mode="general")

    synth_holdout = list_holdout_tasks("synthetic_holdout")
    assert len(synth_holdout) == 3
    for name in synth_holdout:
        t = generate_holdout_task(name)
        assert t["n_train"] >= 900 and t["n_test"] >= 300

    if openml_holdout_cache_available():
        for name in OPENML_HOLDOUT_TASKS:
            t = generate_holdout_task(name)
            assert t["n_train"] > 300 and t["n_test"] > 100


def test_coding_agent_baseline_end_to_end_and_separated_holdout(tmp_path):
    tool_names = {t["function"]["name"] for t in CODING_BASELINE_TOOLS}
    assert "search_arxiv" not in tool_names
    assert "read_arxiv_paper" not in tool_names
    assert "propose_hypotheses" not in tool_names
    assert "run_regressions" not in tool_names
    assert {"run_smoke", "run_dev_eval", "finish"}.issubset(tool_names)

    stock = _make_fake_fedot_tree(tmp_path / "stock")
    run_dir = tmp_path / "baseline_run"
    run_dir.mkdir()
    ws = FedotWorkspace(stock, run_dir / "workspace")
    ev = DevEvaluator(run_dir, stock, Path(sys.executable), cpus=4, suite="synthetic")
    client = OpenRouterClient("sk-test")

    responses = iter([
        {
            "finish_reason": "tool_calls",
            "content": None,
            "cost": 0.001,
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "edit_file", "arguments": json.dumps({"path": "fedot/api/main.py", "old_text": "return 1", "new_text": "return 77"})}}],
            "message": {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "edit_file", "arguments": "{}"}}]},
        },
        {
            "finish_reason": "tool_calls",
            "content": None,
            "cost": 0.001,
            "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "run_dev_eval", "arguments": json.dumps({"mode": "full"})}}],
            "message": {"role": "assistant", "content": None, "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "run_dev_eval", "arguments": "{}"}}]},
        },
        {
            "finish_reason": "tool_calls",
            "content": None,
            "cost": 0.001,
            "tool_calls": [{"id": "c3", "type": "function", "function": {"name": "finish", "arguments": json.dumps({"summary": "Done"})}}],
            "message": {"role": "assistant", "content": None, "tool_calls": [{"id": "c3", "type": "function", "function": {"name": "finish", "arguments": "{}"}}]},
        },
    ])

    fake_full = {
        "eval_id": "eval-0001",
        "kind": "quality",
        "mode": "full",
        "all_valid": True,
        "mean_relative_gain_pct": 2.8,
        "min_task_gain_pct": 0.4,
        "mean_runtime_ratio": 1.01,
        "wins": 4,
        "ties": 1,
        "losses": 0,
        "failures": 0,
        "tasks": {"binary_mixed": {"task": "binary"}},
    }
    fake_holdout = {
        "eval_id": "eval-0002",
        "kind": "independent_holdout",
        "suite": "synthetic_holdout",
        "time_limit": 60,
        "all_valid": True,
        "mean_relative_gain_pct": 1.9,
        "mean_gain_on_evolved_tasks_pct": 1.9,
        "min_task_gain_pct": 0.2,
        "wins": 2,
        "ties": 1,
        "losses": 0,
        "failures": 0,
        "stock_evolution_ran_count": 3,
        "candidate_evolution_ran_count": 3,
        "tasks": {"h1": {}, "h2": {}, "h3": {}},
        "unverified": ["TabArena-Lite 3600s"],
    }

    baseline = CodingAgentBaseline(
        run_dir=run_dir,
        workspace=ws,
        evaluator=ev,
        client=client,
        mode="general",
        max_steps=6,
        run_holdout=True,
    )
    with mock.patch.object(ev, "run_contract_smoke", return_value={"kind": "smoke", "is_quality_metric": False, "passed": True, "cases": {}, "error": None}), mock.patch.object(
        ev, "evaluate_candidate", return_value=fake_full
    ), mock.patch.object(
        ev, "evaluate_holdout", return_value=fake_holdout
    ) as mock_holdout, mock.patch.object(
        client, "chat", side_effect=lambda *a, **kw: next(responses)
    ):
        res = baseline.run()

    assert res["agent_type"] == "coding_baseline"
    assert res["best_full_gain_pct"] == 2.8
    assert res["holdout_eval_summary"]["mean_relative_gain_pct"] == 1.9
    assert mock_holdout.call_count == 1
    assert (run_dir / "best_candidate" / "fedot_source" / "fedot" / "api" / "main.py").is_file()
    assert (run_dir / "report.md").is_file()


def test_validate_dataset_registry_real_and_collision(tmp_path):
    from fedotllm.evolve_agent.dev_suite import validate_dataset_registry

    repo_root = Path(__file__).resolve().parents[1]
    res = validate_dataset_registry(repo_root / "dataset_registry.json")
    assert res["valid"] is True
    assert res["counts"]["dev"] == 6
    assert res["counts"]["sealed_mvp_1h"] == 18

    bad_reg = tmp_path / "bad_registry.json"
    bad_reg.write_text(
        json.dumps(
            {
                "tiers": {
                    "dev": {"datasets": [{"dataset_name": "Foo_Bar", "source_family_id": "fam_a", "openml_did": 1}]},
                    "exposed_ref": {"datasets": []},
                    "sealed_mvp_1h": {"datasets": [{"dataset_name": "foo-bar", "source_family_id": "fam_b", "openml_did": 2}]},
                }
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="overlap"):
        validate_dataset_registry(bad_reg)


def test_literature_short_name_word_boundary_firewall():
    for short_ds in ("anneal", "heloc", "jm1", "churn"):
        with pytest.raises(ValueError, match="Firewall"):
            search_arxiv(f"classification on {short_ds} dataset", mode="general")

    fake_xml = b"""<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom"></feed>"""
    with mock.patch("fedotllm.evolve_agent.literature._http_get", return_value=fake_xml):
        assert search_arxiv("simulated annealing optimization", mode="general")["count"] == 0
        assert search_arxiv("dynamic programming ensembling", mode="general")["count"] == 0


def test_prompt_leakage_scanner_blocks_and_allows():
    from fedotllm.evolve_agent.provider import scan_messages_for_leakage

    # Safe prompt passes
    scan_messages_for_leakage([{"role": "user", "content": "Improve OOF ensembling with simulated annealing."}])

    for forbidden in (
        "Inspect sealed_mvp_1h tasks",
        "Check TabArena results",
        "Read runs/tabarena-lite-stock-cpu8-baseline/summary.json",
        "Tune specifically for HR_Analytics_Job_Change_of_Data_Scientists",
    ):
        with pytest.raises(ValueError, match="leakage guard"):
            scan_messages_for_leakage([{"role": "user", "content": forbidden}])


def test_code_auditor_pass_block_and_fallback():
    from fedotllm.evolve_agent.auditor import CodeAuditor

    client = OpenRouterClient("sk-test", model="qwen/qwen3.8-flash")
    auditor = CodeAuditor(client)

    with mock.patch.object(
        client,
        "chat",
        return_value={"content": '```json\n{"verdict":"PASS","reasons":["clean"],"risk_flags":[],"edge_case_checks":["NaN"]}\n```'},
    ):
        r_pass = auditor.audit_patch(
            title="OOF blending",
            hypothesis="blend",
            expected_mechanism="weighted average",
            patch_diff="+x = 1",
            changed_paths=["fedot/a.py"],
        )
    assert r_pass["verdict"] == "PASS"
    assert r_pass["passed"] is True
    assert r_pass["fallback"] is False

    with mock.patch.object(
        client,
        "chat",
        return_value={"content": '{"verdict":"BLOCK","reasons":["in-sample leakage"],"risk_flags":["leak"],"edge_case_checks":[]}'},
    ):
        r_block = auditor.audit_patch(
            title="Leaky stack",
            hypothesis="stack",
            expected_mechanism="stacking",
            patch_diff="+fit_predict()",
            changed_paths=["fedot/b.py"],
        )
    assert r_block["verdict"] == "BLOCK"
    assert r_block["passed"] is False
    assert "in-sample leakage" in r_block["reasons"]

    # Fail-closed: malformed JSON after retry MUST return AUDIT_ERROR (passed=False), NEVER PASS!
    with mock.patch.object(client, "chat", return_value={"content": "not valid json at all"}) as mock_chat:
        r_fb = auditor.audit_patch(
            title="Fallback",
            hypothesis="h",
            expected_mechanism="m",
            patch_diff="+y=2",
            changed_paths=["fedot/c.py"],
        )
    assert mock_chat.call_count == 2
    assert r_fb["verdict"] == "AUDIT_ERROR"
    assert r_fb["passed"] is False
    assert r_fb["fallback"] is True

    # Retry recovers if second attempt returns valid JSON
    with mock.patch.object(
        client,
        "chat",
        side_effect=[
            {"content": "thinking out loud..."},
            {"content": '{"verdict":"PASS","reasons":["ok"],"risk_flags":[],"edge_case_checks":[]}'},
        ],
    ):
        r_retry = auditor.audit_patch(
            title="RetryOK",
            hypothesis="h",
            expected_mechanism="m",
            patch_diff="+z=3",
            changed_paths=["fedot/d.py"],
        )
    assert r_retry["verdict"] == "PASS"
    assert r_retry["passed"] is True
    assert r_retry["fallback"] is False
    assert r_retry["attempts"] == 2


def test_stock_tree_fingerprint_includes_json_and_archive_rejects_audit_error(tmp_path):
    from fedotllm.evolve_agent.dev_suite import OPENML_V2_FULL_TASKS, validate_dataset_registry
    from fedotllm.evolve_agent.evaluator import stock_tree_fingerprint

    fedot_dir = tmp_path / "fedot" / "core" / "repository" / "data"
    fedot_dir.mkdir(parents=True)
    (tmp_path / "fedot" / "__init__.py").write_text("# init\n", encoding="utf-8")
    cfg = fedot_dir / "default_operation_params.json"
    cfg.write_text('{"catboost": {"n_jobs": -1}}\n', encoding="utf-8")
    fp1 = stock_tree_fingerprint(tmp_path)
    cfg.write_text('{"catboost": {"n_jobs": 1}}\n', encoding="utf-8")
    fp2 = stock_tree_fingerprint(tmp_path)
    assert fp1 != fp2, "stock_tree_fingerprint MUST detect changes in *.json config files"

    # Archive must reject AUDIT_ERROR and fallback=True nodes from best/elites/portfolio
    arch = SolutionArchive(tmp_path / "arch")
    good_eval = {
        "all_valid": True,
        "mean_relative_gain_pct": 2.5,
        "median_relative_gain_pct": 2.0,
        "iqm_relative_gain_pct": 2.0,
        "l1o_min_mean_gain_pct": 1.5,
        "min_task_gain_pct": 0.5,
        "mean_runtime_ratio": 1.0,
        "wins": 5,
        "ties": 1,
        "losses": 0,
    }
    err_node = arch.record(
        parent_id="stock",
        title="Audit error node",
        hypothesis="h",
        changed_files={"fedot/a.py": "x=1"},
        patch_diff="+x=1",
        reflection="r",
        niche="hpo",
        stage0_pass=True,
        stage_reached="full_evaluated",
        full_eval=good_eval,
        auditor_report={"verdict": "AUDIT_ERROR", "passed": False, "fallback": True},
    )
    assert err_node["is_best"] is False
    assert arch.top_k_portfolio(5, allow_fast_fallback=True) == []
    assert arch.winning_niches(allow_fast_fallback=True) == []

    legacy_fb = arch.record(
        parent_id="stock",
        title="Legacy fallback PASS",
        hypothesis="h",
        changed_files={"fedot/b.py": "x=2"},
        patch_diff="+x=2",
        reflection="r",
        niche="hpo",
        stage0_pass=True,
        stage_reached="full_evaluated",
        full_eval=good_eval,
        auditor_report={"verdict": "PASS", "fallback": True},
    )
    assert legacy_fb["is_best"] is False
    assert arch.top_k_portfolio(5, allow_fast_fallback=True) == []

    # DEV-v2 registry zero-overlap check
    reg = validate_dataset_registry()
    assert reg["valid"] is True
    assert reg["counts"].get("dev_v2") == 8
    assert len(OPENML_V2_FULL_TASKS) == 8


def test_compute_robust_stats_exact():
    from fedotllm.evolve_agent.evaluator import compute_robust_stats

    empty = compute_robust_stats([])
    assert empty["iqm_relative_gain_pct"] is None
    assert empty["l1o_all_positive"] is False

    # Sorted: [-2, 1, 2, 3, 4, 20] -> k=6//4=1 -> trimmed [1,2,3,4] -> IQM=2.5
    st = compute_robust_stats([20.0, -2.0, 3.0, 1.0, 4.0, 2.0])
    assert st["iqm_relative_gain_pct"] == pytest.approx(2.5)
    assert st["median_relative_gain_pct"] == pytest.approx(2.5)
    # Leave out 20 -> (28 - 20) / 5 = 1.6 > 0
    assert st["l1o_min_mean_gain_pct"] == pytest.approx(1.6)
    assert st["l1o_all_positive"] is True
    assert st["q10_task_gain_pct"] == pytest.approx(-0.5)

    # Single outlier spike makes L1O negative
    spiky = compute_robust_stats([30.0, -1.0, -1.0, -1.0, -1.0, -1.0])
    assert spiky["mean_relative_gain_pct"] > 0
    assert spiky["iqm_relative_gain_pct"] < 0
    assert spiky["l1o_min_mean_gain_pct"] < 0
    assert spiky["l1o_all_positive"] is False


def test_archive_portfolio_auditor_block_and_baseline_margin(tmp_path):
    arch = SolutionArchive(tmp_path / "arch", min_improvement_margin=0.5)
    blocked = arch.record(
        parent_id="stock",
        title="Blocked patch",
        hypothesis="h",
        changed_files={"fedot/a.py": "x=1"},
        patch_diff="+x=1",
        reflection="blocked",
        niche="ensembling",
        stage0_pass=True,
        stage_reached="auditor_blocked",
        auditor_report={"verdict": "BLOCK", "reasons": ["leakage"]},
    )
    assert blocked["auditor_verdict"] == "BLOCK"
    assert blocked["status"] == "bug"
    assert arch.top_k_portfolio(5) == []

    for i, (niche, iqm, diff) in enumerate(
        [("ensembling", 3.0, "+a"), ("calibration", 2.0, "+b"), ("preprocessing", 1.5, "+c")],
        start=1,
    ):
        arch.record(
            parent_id="stock",
            title=f"Cand {i}",
            hypothesis=f"h{i}",
            changed_files={"fedot/x.py": f"v={i}"},
            patch_diff=diff,
            reflection="ok",
            niche=niche,
            stage0_pass=True,
            stage_reached="full_evaluated",
            auditor_report={"verdict": "PASS"},
            full_eval={
                "eval_id": f"e{i}",
                "mode": "full",
                "all_valid": True,
                "mean_relative_gain_pct": iqm,
                "median_relative_gain_pct": iqm,
                "iqm_relative_gain_pct": iqm,
                "l1o_min_mean_gain_pct": iqm * 0.8,
                "l1o_all_positive": True,
                "min_task_gain_pct": 0.1,
                "mean_runtime_ratio": 1.02,
                "wins": 5,
                "ties": 1,
                "losses": 0,
                "failures": 0,
            },
        )
    pf = arch.top_k_portfolio(2)
    assert len(pf) == 2
    assert pf[0]["niche"] == "ensembling"
    assert pf[1]["niche"] == "calibration"

    # Symmetric margin in CodingAgentBaseline
    stock = _make_fake_fedot_tree(tmp_path / "stock")
    ws = FedotWorkspace(stock, tmp_path / "ws")
    ev = DevEvaluator(tmp_path / "cb", stock, Path(sys.executable), suite="synthetic", cpus=2)
    client = OpenRouterClient("sk-test")
    cb = CodingAgentBaseline(
        run_dir=tmp_path / "cb", workspace=ws, evaluator=ev, client=client, min_improvement_margin=0.5
    )
    ws.edit_file("fedot/api/main.py", "return 1", "return 2")
    cb._maybe_update_best(
        {
            "all_valid": True,
            "mean_relative_gain_pct": 0.3,
            "median_relative_gain_pct": 0.3,
            "iqm_relative_gain_pct": 0.3,
            "l1o_min_mean_gain_pct": 0.2,
            "min_task_gain_pct": 0.1,
            "mean_runtime_ratio": 1.0,
            "wins": 4,
            "ties": 2,
            "losses": 0,
        },
        True,
    )
    assert cb.best_snapshot is None  # below min_improvement_margin=0.5


def test_multiwave_orchestrator_portfolio_and_hook(tmp_path):
    from fedotllm.evolve_agent.auditor import CodeAuditor

    stock = _make_fake_fedot_tree(tmp_path / "stock")
    run_dir = tmp_path / "run_mw"
    ws = FedotWorkspace(stock, run_dir / "workspace")
    ev = DevEvaluator(run_dir, stock, Path(sys.executable), suite="synthetic", cpus=2, fast_seconds=5, full_seconds=5)
    arch = SolutionArchive(run_dir, min_improvement_margin=0.5)
    client = OpenRouterClient("sk-test", model="z-ai/glm-5.3-flash")
    aud = CodeAuditor(OpenRouterClient("sk-test", model="qwen/qwen3.8-flash"))

    wave_calls: list[tuple[int, int]] = []
    call_idx = [0]

    def _fake_chat(messages, tools=None, **kw):
        call_idx[0] += 1
        user_text = str(messages[-1].get("content") or "")
        if "Research Wave 1/" in user_text:
            return {
                "finish_reason": "tool_calls",
                "content": None,
                "tool_calls": [{"id": f"p{call_idx[0]}", "type": "function", "function": {"name": "propose_hypotheses", "arguments": json.dumps({"hypotheses": [{"niche": "ensembling", "title": "Wave1 Hyp", "hypothesis": "h1", "prediction": "p1", "expected_mechanism": "m1"}]})}}],
                "message": {"role": "assistant", "content": None, "tool_calls": [{"id": f"p{call_idx[0]}", "type": "function", "function": {"name": "propose_hypotheses", "arguments": "{}"}}]},
            }
        if "Research Wave 2/" in user_text:
            return {
                "finish_reason": "tool_calls",
                "content": None,
                "tool_calls": [{"id": f"p{call_idx[0]}", "type": "function", "function": {"name": "propose_hypotheses", "arguments": json.dumps({"hypotheses": [{"niche": "calibration", "title": "Wave2 Hyp", "hypothesis": "h2", "prediction": "p2", "expected_mechanism": "m2"}]})}}],
                "message": {"role": "assistant", "content": None, "tool_calls": [{"id": f"p{call_idx[0]}", "type": "function", "function": {"name": "propose_hypotheses", "arguments": "{}"}}]},
            }
        if "Sprint Assignment:" in user_text:
            val = 2 if "Wave1 Hyp" in user_text else 3
            return {
                "finish_reason": "tool_calls",
                "content": None,
                "tool_calls": [{"id": f"e{call_idx[0]}", "type": "function", "function": {"name": "edit_file", "arguments": json.dumps({"path": "fedot/api/main.py", "old_text": "return 1", "new_text": f"return {val}"})}}],
                "message": {"role": "assistant", "content": None, "tool_calls": [{"id": f"e{call_idx[0]}", "type": "function", "function": {"name": "edit_file", "arguments": "{}"}}]},
            }
        return {
            "finish_reason": "tool_calls",
            "content": None,
            "tool_calls": [{"id": f"s{call_idx[0]}", "type": "function", "function": {"name": "submit_candidate", "arguments": json.dumps({"title": "Submitted", "hypothesis": "h", "prediction": "p", "reflection": "good"})}}],
            "message": {"role": "assistant", "content": None, "tool_calls": [{"id": f"s{call_idx[0]}", "type": "function", "function": {"name": "submit_candidate", "arguments": "{}"}}]},
        }

    eval_num = [0]

    def _fake_cascade(*a, **kw):
        eval_num[0] += 1
        gain = 1.5 + eval_num[0] * 0.7
        return {
            "stage_reached": "full_evaluated",
            "stage0": {"passed": True, "error": None},
            "fast_eval": {"eval_id": f"f{eval_num[0]}", "mode": "fast", "all_valid": True, "mean_relative_gain_pct": gain, "tasks": {}},
            "full_eval": {
                "eval_id": f"u{eval_num[0]}",
                "mode": "full",
                "all_valid": True,
                "mean_relative_gain_pct": gain,
                "median_relative_gain_pct": gain,
                "iqm_relative_gain_pct": gain,
                "l1o_min_mean_gain_pct": gain * 0.9,
                "l1o_all_positive": True,
                "min_task_gain_pct": 0.2,
                "mean_runtime_ratio": 1.0,
                "wins": 5,
                "ties": 1,
                "losses": 0,
                "failures": 0,
                "tasks": {"t1": {"task": "binary"}},
            },
            "traceback": None,
        }

    orch = EvolveOrchestrator(
        run_dir=run_dir,
        workspace=ws,
        evaluator=ev,
        archive=arch,
        client=client,
        num_drafts=1,
        num_waves=2,
        max_iterations=2,
        sprint_steps=4,
        planner_steps=2,
        auditor=aud,
        enable_arxiv=False,
        on_wave_complete=lambda w, exp: wave_calls.append((w, len(exp))),
    )
    with mock.patch.object(orch, "_phase1_profile_and_baseline", return_value=({}, "prof")), mock.patch.object(
        ev, "run_contract_smoke", return_value={"passed": True, "error": None}
    ), mock.patch.object(
        ev, "evaluate_cascade", side_effect=_fake_cascade
    ), mock.patch.object(
        aud, "audit_patch", return_value={"verdict": "PASS", "reasons": [], "risk_flags": [], "edge_case_checks": []}
    ), mock.patch.object(
        client, "chat", side_effect=_fake_chat
    ):
        res = orch.run()

    assert res["status"] == "completed"
    assert wave_calls == [(1, 1), (2, 2)]
    assert len(res["portfolio_candidates"]) == 2
    assert (run_dir / "portfolio" / "index.json").is_file()


def test_orchestrator_on_sprint_complete_and_export_node(tmp_path):
    from fedotllm.evolve_agent.auditor import CodeAuditor

    stock = _make_fake_fedot_tree(tmp_path / "stock")
    run_dir = tmp_path / "run_sc"
    ws = FedotWorkspace(stock, run_dir / "workspace")
    ev = DevEvaluator(run_dir, stock, Path(sys.executable), suite="synthetic", cpus=2, fast_seconds=5, full_seconds=5)
    arch = SolutionArchive(run_dir, min_improvement_margin=0.5)
    client = OpenRouterClient("sk-test", model="z-ai/glm-5.3-flash")
    aud = CodeAuditor(OpenRouterClient("sk-test", model="qwen/qwen3.8-flash"))

    sprint_nodes: list[str] = []
    call_idx = [0]

    def _fake_chat(messages, tools=None, **kw):
        call_idx[0] += 1
        user_text = str(messages[-1].get("content") or "")
        if "Research Wave 1/" in user_text:
            return {
                "finish_reason": "tool_calls",
                "content": None,
                "tool_calls": [{"id": f"p{call_idx[0]}", "type": "function", "function": {"name": "propose_hypotheses", "arguments": json.dumps({"hypotheses": [{"niche": "ensembling", "title": "Single Hyp", "hypothesis": "h1", "prediction": "p1", "expected_mechanism": "m1"}]})}}],
                "message": {"role": "assistant", "content": None, "tool_calls": [{"id": f"p{call_idx[0]}", "type": "function", "function": {"name": "propose_hypotheses", "arguments": "{}"}}]},
            }
        if "Sprint Assignment:" in user_text:
            return {
                "finish_reason": "tool_calls",
                "content": None,
                "tool_calls": [{"id": f"e{call_idx[0]}", "type": "function", "function": {"name": "edit_file", "arguments": json.dumps({"path": "fedot/api/main.py", "old_text": "return 1", "new_text": "return 9"})}}],
                "message": {"role": "assistant", "content": None, "tool_calls": [{"id": f"e{call_idx[0]}", "type": "function", "function": {"name": "edit_file", "arguments": "{}"}}]},
            }
        return {
            "finish_reason": "tool_calls",
            "content": None,
            "tool_calls": [{"id": f"s{call_idx[0]}", "type": "function", "function": {"name": "submit_candidate", "arguments": json.dumps({"title": "Single Hyp", "hypothesis": "h1", "prediction": "p1", "reflection": "ok"})}}],
            "message": {"role": "assistant", "content": None, "tool_calls": [{"id": f"s{call_idx[0]}", "type": "function", "function": {"name": "submit_candidate", "arguments": "{}"}}]},
        }

    fake_cascade = {
        "stage_reached": "full_evaluated",
        "stage0": {"passed": True, "error": None},
        "fast_eval": {"eval_id": "f1", "mode": "fast", "all_valid": True, "mean_relative_gain_pct": 2.0, "tasks": {}},
        "full_eval": {
            "eval_id": "u1",
            "mode": "full",
            "all_valid": True,
            "mean_relative_gain_pct": 2.5,
            "median_relative_gain_pct": 2.5,
            "iqm_relative_gain_pct": 2.5,
            "l1o_min_mean_gain_pct": 2.0,
            "l1o_all_positive": True,
            "min_task_gain_pct": 0.5,
            "mean_runtime_ratio": 1.0,
            "wins": 5,
            "ties": 1,
            "losses": 0,
            "failures": 0,
            "tasks": {"t1": {"task": "binary"}},
        },
        "traceback": None,
    }

    orch = EvolveOrchestrator(
        run_dir=run_dir,
        workspace=ws,
        evaluator=ev,
        archive=arch,
        client=client,
        num_drafts=1,
        num_waves=1,
        max_iterations=1,
        sprint_steps=4,
        planner_steps=2,
        auditor=aud,
        enable_arxiv=False,
        on_sprint_complete=lambda node: sprint_nodes.append(node["node_id"]),
    )
    with mock.patch.object(orch, "_phase1_profile_and_baseline", return_value=({}, "prof")), mock.patch.object(
        ev, "run_contract_smoke", return_value={"passed": True, "error": None}
    ), mock.patch.object(
        ev, "evaluate_cascade", return_value=fake_cascade
    ), mock.patch.object(
        aud, "audit_patch", return_value={"verdict": "PASS", "reasons": [], "risk_flags": [], "edge_case_checks": []}
    ), mock.patch.object(
        client, "chat", side_effect=_fake_chat
    ):
        orch.run()

    assert sprint_nodes == ["node-0001"]
    exported_src = orch.export_node("node-0001", tmp_path / "one_export")
    assert (exported_src / "fedot" / "api" / "main.py").is_file()
    assert "return 9" in (exported_src / "fedot" / "api" / "main.py").read_text(encoding="utf-8")


def test_extra_profile_text_appends_and_blocks_leakage(tmp_path):
    stock = _make_fake_fedot_tree(tmp_path / "stock")
    run_dir = tmp_path / "run_ep"
    ws = FedotWorkspace(stock, run_dir / "workspace")
    ev = DevEvaluator(run_dir, stock, Path(sys.executable), suite="synthetic", cpus=2)
    arch = SolutionArchive(run_dir)
    client = OpenRouterClient("sk-test")

    orch_clean = EvolveOrchestrator(
        run_dir=run_dir,
        workspace=ws,
        evaluator=ev,
        archive=arch,
        client=client,
        extra_profile_text="## Long-Budget Empirical X-Ray\ndev_binary_1 regressed 300s->900s",
    )
    with mock.patch("fedotllm.evolve_agent.agent.profile_stock", return_value={"suite": "synthetic", "cpus": 2, "profile_seconds": 60, "tasks": []}), mock.patch.object(
        ev, "get_or_run_stock_baseline", return_value={"tasks": {}}
    ):
        _, txt = orch_clean._phase1_profile_and_baseline()
    assert "Long-Budget Empirical X-Ray" in txt

    orch_leak = EvolveOrchestrator(
        run_dir=run_dir,
        workspace=ws,
        evaluator=ev,
        archive=arch,
        client=client,
        extra_profile_text="Check TabArena leaderboard results",
    )
    with mock.patch("fedotllm.evolve_agent.agent.profile_stock", return_value={"suite": "synthetic", "cpus": 2, "profile_seconds": 60, "tasks": []}), mock.patch.object(
        ev, "get_or_run_stock_baseline", return_value={"tasks": {}}
    ):
        with pytest.raises(ValueError, match="leakage guard"):
            orch_leak._phase1_profile_and_baseline()


def test_fast_only_gate_portfolio_and_combine_fallback(tmp_path):
    stock = _make_fake_fedot_tree(tmp_path / "stock")
    run_dir = tmp_path / "run_fast"
    ws = FedotWorkspace(stock, run_dir / "workspace")
    ev = DevEvaluator(run_dir, stock, Path(sys.executable), suite="synthetic", cpus=2)
    arch = SolutionArchive(run_dir)
    client = OpenRouterClient("sk-test")

    # Node 1: positive fast gain (search_budget)
    arch.record(
        parent_id="stock",
        title="Adaptive budget",
        hypothesis="Run evolution instead of skipping",
        changed_files={"fedot/api/main.py": "def run_algo(): return 2\n"},
        patch_diff="+return 2\n",
        reflection="positive fast",
        niche="search_budget",
        stage0_pass=True,
        stage_reached="fast_evaluated",
        fast_eval={
            "all_valid": True,
            "mean_relative_gain_pct": 4.2,
            "median_relative_gain_pct": 1.6,
            "iqm_relative_gain_pct": 1.6,
            "min_task_gain_pct": 1.5,
            "mean_runtime_ratio": 1.0,
            "stock_hpo_valid_evals": 18,
            "candidate_hpo_valid_evals": 74,
        },
        auditor_report={"verdict": "PASS"},
    )
    # Node 2: flat fast metric (-0.01%) with strong HPO recovery (35 vs 18)
    arch.record(
        parent_id="stock",
        title="CatBoost alias fix",
        hypothesis="Fix alias conflict",
        changed_files={"fedot/api/main.py": "def run_algo(): return 3\n"},
        patch_diff="+return 3\n",
        reflection="hpo fixed",
        niche="hpo_aliases",
        stage0_pass=True,
        stage_reached="fast_evaluated",
        fast_eval={
            "all_valid": True,
            "mean_relative_gain_pct": -0.01,
            "median_relative_gain_pct": 0.0,
            "iqm_relative_gain_pct": 0.0,
            "min_task_gain_pct": -0.03,
            "mean_runtime_ratio": 1.15,
            "stock_hpo_valid_evals": 18,
            "candidate_hpo_valid_evals": 35,
        },
        auditor_report={"verdict": "PASS"},
    )
    # Node 3: blocked by L0 auditor — must NEVER be selected
    arch.record(
        parent_id="stock",
        title="Buggy gain",
        hypothesis="Bad patch",
        changed_files={"fedot/api/main.py": "def run_algo(): return 99\n"},
        patch_diff="+return 99\n",
        reflection="blocked",
        niche="ensembling",
        stage0_pass=True,
        stage_reached="fast_evaluated",
        fast_eval={
            "all_valid": True,
            "mean_relative_gain_pct": 10.0,
            "median_relative_gain_pct": 10.0,
            "iqm_relative_gain_pct": 10.0,
            "min_task_gain_pct": 10.0,
            "mean_runtime_ratio": 1.0,
        },
        auditor_report={"verdict": "BLOCK"},
    )

    assert arch.top_k_portfolio(5, allow_fast_fallback=False) == []
    selected = arch.top_k_portfolio(5, allow_fast_fallback=True)
    assert [n["node_id"] for n in selected] == ["node-0001", "node-0002"]

    assert arch.winning_niches(allow_fast_fallback=False) == []
    winners = arch.winning_niches(allow_fast_fallback=True)
    assert [n["node_id"] for n in winners] == ["node-0001", "node-0002"]

    orch = EvolveOrchestrator(
        run_dir=run_dir,
        workspace=ws,
        evaluator=ev,
        archive=arch,
        client=client,
        fast_only_gate=True,
        mvp_mode=False,
    )
    assignment = orch._select_next_sprint([], set())
    assert assignment["operator"] == "combine"
    assert "fast DEV +4.20%" in assignment["brief"]
    assert "fast DEV -0.01%" in assignment["brief"]


def test_cluster_night_runner_compare_and_autogate(tmp_path):
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "cluster_night_runner",
        Path(__file__).resolve().parents[1] / "tools" / "cluster_night_runner.py",
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)

    run_root = tmp_path / "cnr"
    stock_dir = run_root / "dev_calibration"
    cand_dir = run_root / "candidate_results" / "cand-a-dev"
    stock_dir.mkdir(parents=True)
    cand_dir.mkdir(parents=True)
    fake_fedot = _make_fake_fedot_tree(tmp_path / "fedot_clean")

    # Seed 6 paired 300s tasks where candidate loses ~1% with no HPO/evo gain
    for i in range(6):
        ds = f"ds{i}"
        (stock_dir / f"{ds}_b300_s42_c8.json").write_text(
            json.dumps({
                "dataset": ds, "seed": 42, "budget_s": 300, "metric": 0.90,
                "higher_is_better": True, "error": None,
                "hpo": {"hpo_valid_evals": 10},
                "evolution": {"evolution_actually_ran": True},
            }),
            encoding="utf-8",
        )
        (cand_dir / f"{ds}_b300_s42_c8.json").write_text(
            json.dumps({
                "dataset": ds, "seed": 42, "budget_s": 300, "metric": 0.89,
                "higher_is_better": True, "error": None,
                "hpo": {"hpo_valid_evals": 10},
                "evolution": {"evolution_actually_ran": True},
            }),
            encoding="utf-8",
        )

    runner = mod.ClusterRunner.__new__(mod.ClusterRunner)
    runner.run_root = run_root
    cmp300 = runner._compare_candidate_budget_vs_stock(cand_dir, 300)
    assert cmp300["n_paired"] == 6
    assert cmp300["n_errors"] == 0
    assert cmp300["mean_gain_pct"] < -1.0
    assert cmp300["cand_hpo_valid"] == cmp300["stock_hpo_valid"]
    assert cmp300["cand_evo_ran"] == cmp300["stock_evo_ran"]

    # Also check 900s auto-skip path inside drain_candidate_queue
    runner.queue_dir = run_root / "candidate_queue"
    runner.queue_running = runner.queue_dir / "running"
    runner.queue_done = runner.queue_dir / "done"
    runner.queue_failed = runner.queue_dir / "failed"
    runner.queue_skipped = runner.queue_dir / "skipped"
    runner.candidate_results = run_root / "candidate_results"
    for d in (runner.queue_dir, runner.queue_running, runner.queue_done, runner.queue_failed, runner.queue_skipped):
        d.mkdir(parents=True, exist_ok=True)
    (cand_dir / "early_pruned.json").write_text(json.dumps(cmp300), encoding="utf-8")
    (runner.queue_dir / "03_cand-a-ta8.json").write_text(
        json.dumps({"job_id": "cand-a-ta8", "kind": "tabarena_lite", "fedot_source": str(fake_fedot)}),
        encoding="utf-8",
    )
    runner.should_stop = lambda: False
    runner.set_phase = lambda _p: None
    runner.drain_candidate_queue({})
    assert (runner.queue_skipped / "03_cand-a-ta8.json").is_file()
    assert not (runner.queue_done / "03_cand-a-ta8.json").exists()


def test_sync_experiment_board_offline_and_issue_markdown(tmp_path):
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "sync_experiment_board",
        Path(__file__).resolve().parents[1] / "tools" / "sync_experiment_board.py",
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)

    runs_dir = tmp_path / "runs"
    arch_dir = runs_dir / "goal-20261221-round2" / "evolve_campaign"
    node_dir = arch_dir / "nodes" / "node-0013"
    node_dir.mkdir(parents=True)
    (node_dir / "patch.diff").write_text("--- a\n+++ b\n", encoding="utf-8")
    (arch_dir / "archive.json").write_text(
        json.dumps({
            "nodes": [{
                "node_id": "node-0013",
                "operator": "improve",
                "niche": "hpo",
                "title": "Fix CatBoost alias conflict",
                "hypothesis": "Remove duplicate alias keys",
                "papers_used": ["FLAML (Wang et al. 2021)"],
                "auditor_verdict": "PASS",
                "stage_reached": "fast_evaluated",
                "fast_eval": {
                    "mean_relative_gain_pct": -0.01,
                    "iqm_relative_gain_pct": 0.0,
                    "candidate_hpo_valid_evals": 35,
                    "candidate_hpo_total_evals": 35,
                    "stock_hpo_valid_evals": 18,
                },
            }]
        }),
        encoding="utf-8",
    )
    fake_cluster = {
        "fetched_online": True,
        "status": {"pid": 123, "current_phase": "queue:r2-node-0013-dev", "elapsed_hours": 0.5, "remaining_hours": 8.5},
        "queue": {"r2-node-0013-dev": {"bucket": "running", "file": "00_a0_r2-node-0013-dev.json"}},
        "candidates": {
            "r2-node-0013-dev": {
                "early_pruned": False,
                "has_tabarena_summary": False,
                "budgets": {
                    "900": {
                        "ok": 12, "total": 12, "errors": 0, "n_paired": 12,
                        "wins": 7, "ties": 3, "losses": 2,
                        "mean_pct": 1.25, "med_pct": 0.80, "iqm_pct": 0.90, "l1o_pct": 0.70,
                        "cand_hpo_valid": 400, "cand_hpo_total": 400,
                        "stock_hpo_valid": 50, "stock_hpo_total": 500,
                    }
                },
            }
        },
    }
    board = mod.build_board_data(runs_dir, fake_cluster)
    assert len(board["rows"]) == 1
    assert board["rows"][0]["board_status"] == "PROMISING_900s"
    md = mod.render_board_markdown(board)
    assert "Fix CatBoost alias conflict" in md
    assert "PROMISING_900s" in md
    issue_md = mod.render_issue_markdown(board, "r2:node-0013")
    assert "# [EvolveAgent R2] Fix CatBoost alias conflict" in issue_md
    assert "400/400" in issue_md


def test_read_arxiv_paper_blocks_benchmark_in_html_body(tmp_path):
    xml = (
        b'<feed xmlns="http://www.w3.org/2005/Atom">'
        b'<entry><id>http://arxiv.org/abs/2606.99999</id>'
        b'<title>Clean Feature Engineering Paper</title>'
        b'<summary>Describes fold-isolated target encoding and feature crosses.</summary>'
        b'<published>2026-06-01T00:00:00Z</published></entry></feed>'
    )
    html = (
        b"<html><body><main><p>" + (b"General tabular method description. " * 20)
        + b" Evaluated on TabArena benchmark suite.</p></main></body></html>"
    )
    with mock.patch("fedotllm.evolve_agent.literature._http_get", side_effect=[xml, html]):
        with pytest.raises(ValueError, match="held-out benchmark"):
            read_arxiv_paper("2606.99999", cache_dir=tmp_path, mode="general")


def test_profile_stock_selects_openml_v2_tasks(tmp_path):
    from fedotllm.evolve_agent.profiler import profile_stock

    stock = _make_fake_fedot_tree(tmp_path / "stock")
    run_dir = tmp_path / "run_v2"
    ev = DevEvaluator(run_dir, stock, Path(sys.executable), suite="openml_v2", cpus=2, fast_seconds=10, full_seconds=15)
    called_tasks: list[str] = []

    def _fake_prof(_ev, task_name, _sec):
        called_tasks.append(task_name)
        return {"name": task_name, "task": "binary", "metric": 0.9, "stage_times": {}, "evolution": {}, "hpo": {}}

    with mock.patch("fedotllm.evolve_agent.profiler._profile_single_task", side_effect=_fake_prof):
        prof = profile_stock(ev, force_refresh=True)

    assert called_tasks == ["jasmine", "steel-plates-fault", "socmob"]
    assert prof["suite"] == "openml_v2"


def test_contract_smoke_blocks_hook_errors_tracebacks_and_misalignment(tmp_path):
    stock = _make_fake_fedot_tree(tmp_path / "stock")
    ev = DevEvaluator(tmp_path / "run_s0", stock, Path(sys.executable), suite="synthetic", cpus=2)

    # 1. Non-zero nested hook_error_count must fail Stage 0
    with mock.patch.object(
        ev,
        "_eval_single_task",
        return_value={
            "name": "c",
            "task": "binary",
            "metric": 0.95,
            "wall_seconds": 1.0,
            "hook_telemetry": {"catboost": {"hook_error_count": 2}},
            "stderr_tail": "",
            "error": None,
        },
    ):
        out_hook = ev.run_contract_smoke(stock, changed_paths=["fedot/api/main.py"])
    assert out_hook["passed"] is False
    assert out_hook["hook_error_count"] == 2
    assert "hook_error_count" in (out_hook["error"] or "")

    # 2. Swallowed NameError traceback referencing modified file must fail Stage 0
    tb = (
        "Traceback (most recent call last):\n"
        '  File "/tmp/cand/fedot/api/api_utils/api_composer.py", line 155, in compose\n'
        "    t0 = time.monotonic()\n"
        "NameError: name 'time' is not defined\n"
    )
    with mock.patch.object(
        ev,
        "_eval_single_task",
        return_value={
            "name": "c",
            "task": "binary",
            "metric": 0.95,
            "wall_seconds": 1.0,
            "hook_telemetry": {},
            "stderr_tail": tb,
            "error": None,
        },
    ):
        out_tb = ev.run_contract_smoke(stock, changed_paths=["fedot/api/api_utils/api_composer.py"])
    assert out_tb["passed"] is False
    assert "api_composer.py" in (out_tb["error"] or "")

    # 3. Low AUC on trivial linearly separable sanity task catches OOF row misalignment
    def _fake_align(task_data, *_a, **_kw):
        m = 0.51 if task_data["name"] == "sanity_align_binary" else 0.92
        return {"name": task_data["name"], "task": task_data["task"], "metric": m, "wall_seconds": 1.0, "hook_telemetry": {}, "stderr_tail": "", "error": None}

    with mock.patch.object(ev, "_eval_single_task", side_effect=_fake_align):
        out_align = ev.run_contract_smoke(stock, changed_paths=["fedot/core/ensemble/oof.py"])
    assert out_align["passed"] is False
    assert out_align["alignment_sanity"]["passed"] is False
    assert "AUC too low" in (out_align["error"] or "")


def test_auditor_prompt_checks_oof_alignment_and_lifecycle():
    from fedotllm.evolve_agent.auditor import _AUDITOR_SYSTEM_PROMPT

    assert "oof[val_idx]" in _AUDITOR_SYSTEM_PROMPT
    assert "unfit()" in _AUDITOR_SYSTEM_PROMPT
    assert "import time as _time" in _AUDITOR_SYSTEM_PROMPT


def test_build_cluster_feedback_v2_anonymizes_and_excludes_gold(tmp_path):
    import importlib.util

    path = Path(__file__).resolve().parents[1] / "tools" / "build_cluster_feedback.py"
    spec = importlib.util.spec_from_file_location("_bcf", str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    st_dir = tmp_path / "candidate_results" / "h200-stock-v1-clean-s42-900s"
    st_dir.mkdir(parents=True)
    (st_dir / "adult_b900_s42_c8.json").write_text(
        json.dumps({
            "dataset": "adult",
            "budget_s": 900,
            "seed": 42,
            "metric": 0.927,
            "higher_is_better": True,
            "stage_times": {"initial_assumption_s": 12.0, "composing_s": 400.0, "tuning_s": 250.0},
            "evolution": {"evolution_actually_ran": True, "generations_after_initial": 4},
            "hpo": {
                "hpo_valid_evals": 1,
                "hpo_invalid_evals": 100,
                "hpo_evals": 101,
                "hpo_error_samples": [{"error": "CatBoostError: adult alias clash", "count": 100}],
            },
            "pipeline": "catboost",
        }),
        encoding="utf-8",
    )
    gold_dir = tmp_path / "candidate_results" / "h200-gold2-oof-s42"
    gold_dir.mkdir(parents=True)
    (gold_dir / "adult_b900_s42_c8.json").write_text(
        json.dumps({"dataset": "adult", "budget_s": 900, "seed": 42, "metric": 0.999, "higher_is_better": True}),
        encoding="utf-8",
    )

    md = mod.build_report_v2(tmp_path, {"adult": {"lgbm": {"metric": 0.921, "fit_s": 1.2}}})
    assert "dev_v2_binary_1" in md
    assert "adult" not in md.lower()
    assert "gold" not in md.lower()
    assert "0.999" not in md
    assert "CatBoostError: dev_v2_binary_1 alias clash" in md


def test_h200_queue_helper_paired_report(tmp_path):
    import importlib.util

    path = Path(__file__).resolve().parents[1] / "tools" / "h200_queue_helper.py"
    spec = importlib.util.spec_from_file_location("_h2h", str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    cr = tmp_path / "candidate_results"
    for jid, b, s, metrics in (
        ("h200-stock-v1-clean-s42-900s", 900, 42, {"adult": 0.90, "jasmine": 0.80, "MagicTelescope": 0.92, "socmob": 20.0}),
        ("h200-stock-v1-clean-s42-1h", 3600, 42, {"adult": 0.91, "jasmine": 0.82, "MagicTelescope": 0.93, "socmob": 18.0}),
        ("h200-stock-v1-clean-s43-1h", 3600, 43, {"adult": 0.912, "jasmine": 0.818, "MagicTelescope": 0.931, "socmob": 18.2}),
        ("h200-evolve-r3-node0006-s42", 900, 42, {"adult": 0.909, "jasmine": 0.808, "MagicTelescope": 0.915, "socmob": 19.0}),
        ("h200-evolve-r3-node0006-s42", 3600, 42, {"adult": 0.92, "jasmine": 0.83, "MagicTelescope": 0.925, "socmob": 17.0}),
    ):
        d = cr / jid
        d.mkdir(parents=True, exist_ok=True)
        for ds, m in metrics.items():
            hib = ds != "socmob"
            (d / f"{ds}_b{b}_s{s}_c8.json").write_text(
                json.dumps({"dataset": ds, "budget_s": b, "seed": s, "metric": m, "higher_is_better": hib, "hpo": {"hpo_valid_evals": 10, "hpo_invalid_evals": 0}, "hook_telemetry": {}}),
                encoding="utf-8",
            )

    summary, md = mod.build_paired_report(tmp_path)
    assert summary["aa_noise_3600"]["n_paired"] == 4
    assert summary["aa_noise_3600"]["rms_pct"] > 0.0
    assert summary["budget_agreement_900_vs_3600"]["h200-evolve-r3-node0006-s42"]["n_shared"] == 4
    assert "Spearman ρ" in md
    assert "h200-evolve-r3-node0006-s42" in md



