"""Tests for gated Harness Self-Improvement (HarnessMemory) & Custom Optimization Strategy hooks."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from fedotllm.evolve_agent.auditor import CodeAuditor
from fedotllm.evolve_agent.harness_memory import (
    FEDOT_OPTIMIZATION_STRATEGY_MAP,
    MAX_ACTIVE_SKILL_CARDS,
    HarnessMemory,
)


def test_harness_memory_mines_archive_and_rolls_back(tmp_path: Path):
    hm = HarnessMemory(tmp_path)
    assert hm.state["version"] == 0

    nodes_v1 = [
        {
            "node_id": "node-0001",
            "niche": "ensembling",
            "stage0_pass": True,
            "auditor_verdict": "BLOCK",
            "auditor_report": {
                "reasons": ["Shuffled CV fold predictions concatenated with np.vstack instead of oof[val_idx]"],
                "risk_flags": ["oof_alignment"],
            },
            "traceback": "OOF row-alignment mismatch",
        },
        {
            "node_id": "node-0002",
            "niche": "search_budget",
            "stage0_pass": True,
            "auditor_verdict": "PASS",
            "traceback": "5400s wall-clock timeout overrun without max_pipeline_fit_time",
        },
    ]
    res1 = hm.distill_from_archive(nodes_v1, source_tag="round1")
    assert res1["changed"] is True
    assert res1["version"] == 1
    assert (tmp_path / "harness_state.json").is_file()
    assert (tmp_path / "harness_history" / "v0001.json").is_file()

    prompt = hm.render_prompt_block()
    assert "oof_row_alignment" in prompt
    assert "wall_clock_safety_cap" in prompt
    addenda = hm.render_auditor_addenda()
    assert any("oof[val_idx]" in a for a in addenda)
    assert any("max_pipeline_fit_time" in a for a in addenda)

    # Evolve to v2 and verify clean rollback back to v1
    hm.distill_from_archive(
        [
            {
                "node_id": "node-0003",
                "niche": "optimization_strategy",
                "stage0_pass": False,
                "traceback": "ts_forecasting smoke failed after core edit",
            }
        ],
        source_tag="round2",
    )
    assert hm.state["version"] == 2
    assert "ts_forecasting_safety" in hm.render_prompt_block()

    hm.rollback(1)
    assert hm.state["version"] == 1
    assert "ts_forecasting_safety" not in hm.render_prompt_block()


def test_harness_memory_verdict_ignores_calibration_controls(tmp_path: Path):
    """Protocol controls (Gold-1/Gold-2/Anti-Gold) MUST NEVER be ingested into harness memory."""
    hm = HarnessMemory(tmp_path)
    verdict_only_controls = {
        "hosts": [
            {
                "host_id": "wb-h200",
                "present": True,
                "candidates": [
                    {"job_id": "h200-gold2-oof-s42", "is_control": True, "total_errors": 1, "total_hook_errors": 0, "verdict": "REJECT"},
                    {"job_id": "h200-antigold-r2-node0004-s42", "is_control": False, "total_errors": 3, "total_hook_errors": 0, "verdict": "REJECT"},
                ],
                "controls": [
                    {"job_id": "h200-gold2-oof-s42", "is_control": True, "total_errors": 1, "verdict": "REJECT"},
                ],
            }
        ]
    }
    out = hm.ingest_mvp_verdict(verdict_only_controls, source_tag="controls_only")
    assert out["changed"] is False
    assert out["timeout_rejections"] == 0
    assert hm.state["version"] == 0


def test_harness_memory_blocks_benchmark_leakage(tmp_path: Path):
    hm = HarnessMemory(tmp_path)
    with pytest.raises(ValueError, match="leakage"):
        hm._upsert_skill_card(
            card_id="bad_card",
            category="integrity",
            trigger="sealed_mvp_1h",
            guardrail="Never mention TabArena",
        )


def test_harness_memory_bounds_active_cards_against_prompt_bloat(tmp_path: Path):
    hm = HarnessMemory(tmp_path)
    for i in range(MAX_ACTIVE_SKILL_CARDS + 4):
        hm._upsert_skill_card(
            card_id=f"card_{i:02d}",
            category="reliability",
            trigger=f"trigger {i}",
            guardrail=f"guardrail {i}",
            evidence_delta=i + 1,
        )
    active = [c for c in hm.state["skill_cards"] if c["status"] == "active"]
    retired = [c for c in hm.state["skill_cards"] if c["status"] == "retired"]
    assert len(active) == MAX_ACTIVE_SKILL_CARDS
    assert len(retired) == 4


def test_auditor_appends_extra_checks_additively():
    captured: list[list[dict]] = []

    class _DummyClient:
        model = "dummy-auditor"
        total_cost = 0.0

        def chat(self, messages, **_kw):
            captured.append(messages)
            return {"content": json.dumps({"verdict": "PASS", "reasons": [], "risk_flags": [], "edge_case_checks": []})}

    aud = CodeAuditor(_DummyClient())  # type: ignore[arg-type]
    rep = aud.audit_patch(
        title="Custom optimizer",
        hypothesis="Time-aware GP selection",
        expected_mechanism="Cap per-pipeline fit time",
        patch_diff="--- a/fedot/core/composer/gp_composer/gp_composer.py",
        changed_paths=["fedot/core/composer/gp_composer/gp_composer.py"],
        extra_checks=["Block any patch missing max_pipeline_fit_time cap."],
    )
    assert rep["verdict"] == "PASS"
    sys_msg = captured[0][0]["content"]
    assert "7. Unbounded wall-clock" in sys_msg
    assert "8. Block any patch missing max_pipeline_fit_time cap." in sys_msg


def test_optimization_strategy_map_references_real_fedot_files():
    assert "fedot/core/composer/composer_builder.py" in FEDOT_OPTIMIZATION_STRATEGY_MAP
    assert "fedot/core/composer/gp_composer/gp_composer.py" in FEDOT_OPTIMIZATION_STRATEGY_MAP
    assert "max_pipeline_fit_time" in FEDOT_OPTIMIZATION_STRATEGY_MAP


def test_search_scientific_web_reconstructs_abstract_and_enforces_firewall(monkeypatch):
    from fedotllm.evolve_agent import literature

    fake_payload = {
        "results": [
            {
                "id": "https://openalex.org/W111",
                "doi": "https://doi.org/10.1000/blocked",
                "display_name": "TabArena leaderboard analysis",
                "publication_date": "2026-01-10",
                "cited_by_count": 50,
                "primary_location": {"source": {"display_name": "NeurIPS"}, "landing_page_url": "https://example.org/1"},
                "authorships": [{"author": {"display_name": "Alice"}}],
                "abstract_inverted_index": {"TabArena": [0], "benchmark": [1]},
            },
            {
                "id": "https://openalex.org/W222",
                "doi": "https://doi.org/10.3390/app16147033",
                "display_name": "LLM-MetaAS: Policy Routing for AutoML",
                "publication_date": "2026-07-20",
                "cited_by_count": 12,
                "primary_location": {"source": {"display_name": "Applied Sciences"}, "landing_page_url": "https://doi.org/10.3390/app16147033"},
                "locations": [{"landing_page_url": "https://arxiv.org/abs/2607.12345"}],
                "authorships": [{"author": {"display_name": "Bob"}}],
                "abstract_inverted_index": {"Routing": [0], "AutoML": [1], "strategies": [2]},
            },
        ]
    }
    monkeypatch.setattr(literature, "_http_get", lambda _url, timeout=15: json.dumps(fake_payload).encode("utf-8"))

    # Query referencing held-out benchmark must be blocked
    with pytest.raises(ValueError, match="Firewall blocked"):
        literature.search_scientific_web("BeyondArena tabular benchmark", mode="general")

    # Clean query filters out TabArena work and reconstructs inverted-index abstract + arXiv ID
    res = literature.search_scientific_web("AutoML optimization strategy", from_year=2024, sort_by="recent", mode="general")
    assert res["source"] == "openalex"
    assert res["count"] == 1
    p = res["papers"][0]
    assert p["title"] == "LLM-MetaAS: Policy Routing for AutoML"
    assert p["abstract"] == "Routing AutoML strategies"
    assert p["arxiv_id"] == "2607.12345"
    assert p["venue"] == "Applied Sciences"


def test_automl_radar_deduplicates_and_filters_leakage(tmp_path: Path, monkeypatch):
    from fedotllm.evolve_agent import radar as radar_mod

    monkeypatch.setattr(
        radar_mod,
        "search_arxiv",
        lambda q, **_kw: {
            "papers": [
                {
                    "arxiv_id": "2612.00123",
                    "title": "TabArena secret benchmark",
                    "published": "2026-12-20",
                    "abstract": "TabArena details",
                    "url": "https://arxiv.org/abs/2612.00123",
                },
                {
                    "arxiv_id": "2612.00456",
                    "title": "Adaptive Evolutionary AutoML",
                    "published": "2026-12-21",
                    "abstract": "New evolutionary budget allocation strategy.",
                    "url": "https://arxiv.org/abs/2612.00456",
                },
            ]
        },
    )
    monkeypatch.setattr(
        radar_mod,
        "search_scientific_web",
        lambda q, **_kw: {"papers": []},
    )
    monkeypatch.setattr(
        radar_mod,
        "fetch_github_latest_release",
        lambda repo, **_kw: {
            "id": f"gh:{repo}@v1.2.3",
            "kind": "release",
            "source": "github",
            "repo": repo,
            "tag": "v1.2.3",
            "title": f"{repo} v1.2.3",
            "published": "2026-12-19",
            "summary": "Faster histogram binning",
            "url": f"https://github.com/{repo}/releases/tag/v1.2.3",
        },
    )

    rad = radar_mod.AutoMLRadar(tmp_path)
    out1 = rad.scan(queries=("tabular AutoML",), repos=("catboost/catboost",), days_back=30)
    assert out1["new_items_count"] == 2
    digest = rad.render_prompt_block()
    assert "Adaptive Evolutionary AutoML" in digest
    assert "catboost/catboost v1.2.3" in digest
    assert "TabArena" not in digest

    # Second scan with identical items must report 0 new items (deduplicated)
    out2 = rad.scan(queries=("tabular AutoML",), repos=("catboost/catboost",), days_back=30)
    assert out2["new_items_count"] == 0


