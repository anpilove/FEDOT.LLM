"""Tests for MVP resilience fixes: OpenRouter 403 failover, sprint isolation,
dev_worker cache safety, auditor wall-clock rule, and strict mvp_verdict gate.
"""
from __future__ import annotations

import io
import json
from pathlib import Path
import sys
import urllib.error

import pytest

from fedotllm.evolve_agent.agent import EvolveOrchestrator, build_system_prompt
from fedotllm.evolve_agent.archive import SolutionArchive
from fedotllm.evolve_agent.auditor import _AUDITOR_SYSTEM_PROMPT
from fedotllm.evolve_agent.provider import OpenRouterClient

TOOLS_DIR = Path(__file__).resolve().parents[1] / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))
import mvp_verdict  # noqa: E402


class _FakeHTTPResp:
    def __init__(self, payload: dict):
        self._data = json.dumps(payload).encode("utf-8")

    def read(self, *_args, **_kwargs):
        return self._data

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False


def test_openrouter_403_upstream_alibaba_failover(monkeypatch):
    """HTTP 403 from Alibaba content filter should auto-ignore Alibaba and retry."""
    client = OpenRouterClient(api_key="sk-test-secret", model="deepseek/deepseek-v4.1-flash")
    seen_bodies: list[dict] = []

    def fake_urlopen(req, timeout=180):
        body = json.loads(req.data.decode("utf-8"))
        seen_bodies.append(body)
        if len(seen_bodies) == 1:
            err_payload = json.dumps(
                {
                    "error": {
                        "message": "Upstream error from Alibaba: Output data may contain inappropriate content.",
                        "code": 403,
                        "metadata": {
                            "provider_name": "Alibaba",
                            "provider_error_code": "data_inspection_failed",
                        },
                    }
                }
            ).encode("utf-8")
            raise urllib.error.HTTPError(
                req.full_url, 403, "Forbidden", {}, io.BytesIO(err_payload)
            )
        return _FakeHTTPResp(
            {
                "model": "deepseek/deepseek-v4.1-flash",
                "provider": "DeepInfra",
                "choices": [{"finish_reason": "stop", "message": {"content": "ok"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "cost": 0.001},
            }
        )

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    monkeypatch.setattr("time.sleep", lambda _s: None)

    resp = client.chat([{"role": "user", "content": "hello"}])
    assert resp["content"] == "ok"
    assert len(seen_bodies) == 2
    assert "Alibaba" not in (seen_bodies[0].get("provider") or {}).get("ignore", [])
    assert "Alibaba" in (seen_bodies[1].get("provider") or {}).get("ignore", [])
    assert "Alibaba" in client._ignored_providers


def test_openrouter_403_auth_error_fails_immediately(monkeypatch):
    """Genuine client 403 auth errors must fail immediately without bogus provider.ignore."""
    client = OpenRouterClient(api_key="sk-bad-key", model="deepseek/deepseek-v4.1-flash")
    calls = 0

    def fake_urlopen(req, timeout=180):
        nonlocal calls
        calls += 1
        err_payload = json.dumps({"error": {"message": "Invalid API key", "code": 403}}).encode("utf-8")
        raise urllib.error.HTTPError(req.full_url, 403, "Forbidden", {}, io.BytesIO(err_payload))

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    with pytest.raises(RuntimeError, match="OpenRouter HTTP 403"):
        client.chat([{"role": "user", "content": "hello"}])
    assert calls == 1
    assert client._ignored_providers == []


def test_archive_api_error_not_treated_as_bug(tmp_path: Path):
    """Sprint API outage should be logged as api_error and NOT queued for debug sprints."""
    archive = SolutionArchive(tmp_path)
    rec = archive.record(
        parent_id="stock",
        title="Draft X",
        hypothesis="H",
        changed_files={},
        patch_diff="",
        reflection="Upstream 403",
        stage0_pass=False,
        stage_reached="api_error",
        traceback="RuntimeError: OpenRouter HTTP 403",
    )
    assert rec["status"] == "api_error"
    assert archive.buggy_nodes() == []


def test_sprint_safe_catches_api_exception(tmp_path: Path):
    """_run_sprint_safe isolates sprint exceptions so multi-draft runs do not crash."""
    agent = EvolveOrchestrator.__new__(EvolveOrchestrator)
    agent.archive = SolutionArchive(tmp_path)

    def _boom(_assignment, _profile_text):
        raise RuntimeError("OpenRouter HTTP 403: upstream")

    agent._run_sprint = _boom  # type: ignore[method-assign]
    rec = agent._run_sprint_safe(
        {
            "parent_id": "stock",
            "title": "Flaky Draft",
            "hypothesis": "Improve HPO",
            "niche": "optimization_strategy",
            "operator": "draft",
            "debug_depth": 0,
        },
        "profile",
    )
    assert rec["status"] == "api_error"
    assert rec["stage_reached"] == "api_error"
    assert "OpenRouter HTTP 403" in (rec["traceback"] or "")


def test_auditor_and_system_prompt_include_wall_clock_guard():
    assert "wall-clock" in _AUDITOR_SYSTEM_PROMPT.lower() or "timeout overrun" in _AUDITOR_SYSTEM_PROMPT.lower()
    prompt = build_system_prompt(cpus=8, fast_seconds=45, full_seconds=90)
    assert "max_pipeline_fit_time" in prompt
    assert "ts_forecasting" in prompt


def test_dev_worker_disables_sqlite_caches_by_default():
    worker_src = (Path(__file__).resolve().parents[1] / "fedotllm" / "evolve_agent" / "dev_worker.py").read_text(
        encoding="utf-8"
    )
    assert '"use_operations_cache": False' in worker_src
    assert '"use_predictions_cache": False' in worker_src
    assert worker_src.index('"use_operations_cache": False') < worker_src.index("fedot_kwargs.update(fedot_overrides)")


def test_mvp_verdict_classification_rules():
    # Reject on any runtime/timeout error even if pooled gain looks high
    v, reason = mvp_verdict.classify_verdict(
        per_seed={
            42: {"stats": {"n": 7, "mean": 2.0, "iqm": 0.5, "l1o_min": 0.2}},
            43: {"stats": {"n": 8, "mean": 6.5, "iqm": 0.7, "l1o_min": 3.4}},
        },
        pooled={"n": 15, "mean": 4.4, "median": 0.3, "iqm": 0.6, "l1o_min": 1.8},
        total_errors=1,
        total_hook_errors=0,
    )
    assert v == "REJECT"
    assert "errors=1" in reason

    # Promote on >=2 seeds, 0 errors, 0 hook errors, positive mean & IQM, stable L1O
    v2, _ = mvp_verdict.classify_verdict(
        per_seed={
            42: {"stats": {"n": 7, "mean": 3.1, "iqm": 0.8, "l1o_min": 0.9}},
            43: {"stats": {"n": 8, "mean": 2.4, "iqm": 0.6, "l1o_min": 0.5}},
        },
        pooled={"n": 15, "mean": 2.7, "median": 0.4, "iqm": 0.7, "l1o_min": 0.6},
        total_errors=0,
        total_hook_errors=0,
    )
    assert v2 == "PROMOTE_CANDIDATE"

    # Single-seed positive -> PROMISING_NEEDS_SEEDS (not promoted yet)
    v3, _ = mvp_verdict.classify_verdict(
        per_seed={42: {"stats": {"n": 8, "mean": 3.52, "iqm": 0.90, "l1o_min": 1.00}}},
        pooled={"n": 8, "mean": 3.52, "median": 0.13, "iqm": 0.90, "l1o_min": 1.00},
        total_errors=0,
        total_hook_errors=0,
    )
    assert v3 == "PROMISING_NEEDS_SEEDS"

    # Calibration controls stay separated from autonomous EvolveAgent candidates
    assert mvp_verdict.is_calibration_control("h200-gold2-oof-s42") is True
    assert mvp_verdict.is_calibration_control("h200-antigold-r2-node0004-s42") is True
    assert mvp_verdict.is_calibration_control("sel-evolve-r2-node0005-3seed-1h") is False
