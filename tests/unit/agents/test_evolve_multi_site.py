from dataclasses import asdict

import pytest

from fedotllm.agents.evolve.discovery.context import context_from_lead
from fedotllm.agents.evolve.discovery.selection import (
    SiteProposal,
    _accept_pick,
    _unique,
)
from fedotllm.agents.evolve.storage.checkpoint import checkpoint_leads, save_checkpoint


@pytest.fixture
def checkout(tmp_path):
    (tmp_path / "fedot").mkdir()
    (tmp_path / "fedot/a.py").write_text("def fit():\n    return 1\n")
    (tmp_path / "fedot/b.py").write_text("def predict():\n    return 2\n")
    return tmp_path


def proposal(**overrides):
    return SiteProposal(
        **{
            "file_path": "fedot/a.py",
            "change_line": 2,
            "mechanism": "Coordinate fitted state and prediction",
            "proposed_change": "Change producer and consumer together",
            "expected_metric_effect": "Preserve consistent predictions",
            "sites": [
                {"file_path": "fedot/b.py", "change_line": 2, "role": "consumer"}
            ],
            **overrides,
        }
    )


def test_companion_survives_selection_context_and_checkpoint(checkout):
    lead = _accept_pick(
        proposal(hypothesis_kind="correctness"), {"fedot/a.py", "fedot/b.py"}, checkout
    )
    assert lead is not None
    assert [(site.file_path, site.line) for site in lead.sites] == [("fedot/b.py", 2)]
    assert "fedot/b.py:2" in context_from_lead(lead, checkout)
    assert "return 2" in context_from_lead(lead, checkout)
    assert _unique([lead, lead])[0] == lead
    save_checkpoint(
        checkout, stage="scout", run_id="test", selected_leads=[asdict(lead)]
    )
    assert checkpoint_leads(checkout) == [lead]


@pytest.mark.parametrize(
    "path,line", [("fedot/b.py", 99), ("../outside.py", 1), ("fedot/missing.py", 1)]
)
def test_invalid_companion_rejects_whole_proposal(checkout, path, line):
    parsed = proposal(sites=[{"file_path": path, "change_line": line}])
    assert _accept_pick(parsed, {"fedot/a.py", path}, checkout) is None


def test_unopened_companion_rejects_whole_proposal(checkout):
    assert _accept_pick(proposal(), {"fedot/a.py"}, checkout) is None


def test_companion_symlink_cannot_escape(checkout):
    outside = checkout.parent / "outside.py"
    outside.write_text("secret = 1\n")
    (checkout / "fedot/b.py").unlink()
    (checkout / "fedot/b.py").symlink_to(outside)
    assert _accept_pick(proposal(), {"fedot/a.py", "fedot/b.py"}, checkout) is None


def test_missing_module_feedback_names_unique_nearby_source(checkout):
    from fedotllm.agents.evolve.discovery.research_tools import snippet_failure_context
    from fedotllm.agents.evolve.types import SnippetResult

    (checkout / "fedot/operations_repository.py").write_text("class Operations: pass\n")
    result = SnippetResult(
        "runtime_error",
        "import fedot.operations",
        stderr="ModuleNotFoundError: No module named 'fedot.operations'",
    )
    feedback = snippet_failure_context(checkout, result)
    assert "fedot/operations_repository.py" in feedback
    (checkout / "fedot/operations_other.py").write_text("class Other: pass\n")
    assert "unique matching runtime file" not in snippet_failure_context(
        checkout, result
    )


@pytest.mark.parametrize("line,expected_runs", [(2, 0), (1, 1)])
def test_scout_cooldown_only_blocks_requested_site(
    checkout, monkeypatch, line, expected_runs
):
    from unittest.mock import MagicMock
    from fedotllm.agents.evolve.discovery import selection
    from fedotllm.agents.evolve.types import MatchSite, SnippetResult

    inference = MagicMock()
    inference.create.side_effect = [
        SiteProposal(
            status="run", file_path="fedot/a.py", line=line, run_code="import fedot"
        ),
        SiteProposal(status="skip"),
    ]
    runner = MagicMock(return_value=SnippetResult("ok", "import fedot"))
    monkeypatch.setattr(
        "fedotllm.agents.evolve.execution.run_code.run_fedot_snippet", runner
    )
    selection._llm_pick(
        inference,
        checkout,
        [MatchSite("execution", "fedot/a.py", 2)],
        max_picks=1,
        max_actions=3,
        excluded_sites={("fedot/a.py", 2)},
    )
    assert runner.call_count == expected_runs


@pytest.mark.parametrize("limit,accepted", [(1, False), (2, True)])
def test_coordinated_patch_honors_explicit_edit_limit(checkout, limit, accepted):
    from unittest.mock import MagicMock
    from fedotllm.agents.evolve.agents.propose import PatchProposal, propose_patch

    inference = MagicMock()
    inference.create.return_value = PatchProposal(
        file_path="fedot/a.py",
        edits=[
            {"file_path": "fedot/a.py", "old_code": "return 1", "new_code": "return 3"},
            {"file_path": "fedot/b.py", "old_code": "return 2", "new_code": "return 4"},
        ],
    )
    errors = []
    candidate = propose_patch(
        inference=inference,
        context="Coordinated proposal sites: a and b",
        max_edits=limit,
        checkout=checkout,
        errors=errors,
    )
    assert (candidate is not None) == accepted
    if accepted:
        assert len(candidate.edits) == 2
    else:
        assert errors == ["edit_limit_exceeded:2>1"]


@pytest.mark.parametrize(
    "sites,valid",
    [
        ([{"file_path": "fedot/a.py", "line": n} for n in range(1, 6)], True),
        ([{"file_path": "fedot/a.py", "line": n} for n in range(1, 7)], False),
        ([{"file_path": "fedot/a.py", "line": 1}, {"line": 2}], False),
    ],
)
def test_checkpoint_never_restores_partial_companion_claim(checkout, sites, valid):
    raw = {"channel": "llm", "file_path": "fedot/a.py", "line": 2, "sites": sites}
    save_checkpoint(checkout, stage="scout", run_id="test", selected_leads=[raw])
    restored = checkpoint_leads(checkout)
    assert bool(restored) == valid
    if valid:
        assert len(restored[0].sites) == 5


def test_in_root_companion_symlink_does_not_alias_another_location(checkout):
    (checkout / "fedot/b.py").unlink()
    (checkout / "fedot/b.py").symlink_to(checkout / "fedot/a.py")
    assert _accept_pick(proposal(), {"fedot/a.py", "fedot/b.py"}, checkout) is None


@pytest.mark.parametrize("count", [1, 5])
def test_long_companions_preserve_primary_causal_context(checkout, count):
    from fedotllm.agents.evolve.types import HypothesisSite, MatchSite

    sites = []
    for index in range(count):
        path = f"fedot/companion_{index}.py"
        (checkout / path).write_text(
            "def companion():\n"
            + ("    # " + "x" * 100 + "\n") * 200
            + "    return 2\n"
        )
        sites.append(HypothesisSite(path, 100, "consumer"))
    lead = MatchSite(
        "llm",
        "fedot/a.py",
        2,
        why="PRIMARY_CLAIM",
        mechanism="PRIMARY_MECHANISM",
        proposed_change="PRIMARY_CHANGE",
        sites=tuple(sites),
    )
    context = context_from_lead(lead, checkout, max_chars=6000)
    assert len(context) <= 6000
    for required in [
        "PRIMARY_CLAIM",
        "PRIMARY_MECHANISM",
        "PRIMARY_CHANGE",
        "return 1",
    ]:
        assert required in context
    for site in sites:
        assert f"{site.file_path}:{site.line}" in context
    assert context.index("return 1") < context.index("Companion source")
