import json

import pytest

from fedotllm.agents.evolve.benchmark.known_mechanisms import load_known_mechanisms
from fedotllm.agents.evolve.discovery.selection import (
    CatalogPlan,
    SiteProposal,
    _llm_pick,
    _matches_confirmed_defect_proposal,
)
from fedotllm.agents.evolve.storage.findings import append_finding
from fedotllm.agents.evolve.storage.replay import (
    recent_completed_hypotheses_from_findings,
)
from fedotllm.agents.evolve.types import MatchSite


def test_legacy_defect_matcher_recognizes_registry_controls_without_blocking_their_files():
    registry = load_known_mechanisms()
    assert len(registry) == 7
    different = SiteProposal(
        why="cluster workers race to write a shared state file",
        mechanism="concurrent saves may leave a partially written transformer snapshot",
        proposed_change="atomically replace the snapshot on disk after writing it",
    )
    for case in registry:
        proposal = SiteProposal(
            why=case["mechanism"],
            mechanism=case["mechanism"],
            proposed_change=case["proposed_change"],
        )
        assert _matches_confirmed_defect_proposal(
            proposal, case["file_path"], registry
        ), case["case_id"]
        assert not _matches_confirmed_defect_proposal(
            different, case["file_path"], registry
        ), case["case_id"]


def test_scout_keeps_unrelated_history_and_withholds_benchmark_copies_in_every_prompt(
    tmp_path,
):
    benchmark = load_known_mechanisms()[0]
    path = benchmark["file_path"]
    target = tmp_path / path
    target.parent.mkdir(parents=True)
    target.write_text("def rank(x):\n    return x\n")
    alternative = "two independent invocations accidentally reuse a fitted transformer"
    memory = dict(
        file_path=path, mechanism=alternative, proposed_change="isolate fitted state"
    )
    alias = dict(
        file_path=path,
        mechanism="historical description of the private case",
        proposed_change="fit",
    )
    prior = [
        benchmark,
        {"file_path": path, "proposed_change": benchmark["proposed_change"]},
        {"mechanism": benchmark["mechanism"]},
        {"file_path": path, "mechanism": "Observed issue: " + benchmark["mechanism"]},
        dict(
            alias, contract_id=benchmark["contract_id"], history_kind="confirmed_defect"
        ),
        alias,
        memory,
    ]
    prompts = []

    class Inference:
        def create(self, prompt, schema):
            prompts.append(prompt)
            if schema is CatalogPlan:
                return CatalogPlan(
                    selected_indices=[0], rationale="inspect executed function"
                )
            return SiteProposal(status="skip", why="insufficient runtime evidence")

    _llm_pick(
        Inference(),
        tmp_path,
        [MatchSite("execution", path, 1, "executed callable")],
        prior_hypotheses=prior,
        present_full_catalog=True,
        max_actions=2,
    )
    assert len(prompts) == 2
    for prompt in prompts:
        assert alternative in prompt
        for secret in (
            "known_benchmark_defect",
            benchmark["contract_id"],
            benchmark["case_id"],
            benchmark["mechanism"],
            benchmark["proposed_change"],
            alias["mechanism"],
        ):
            assert secret not in prompt


@pytest.mark.parametrize("match", ["contract", "case", "text", "other"])
def test_novelty_uses_known_benchmark_identity_from_any_channel(tmp_path, match):
    benchmark = load_known_mechanisms()[0]
    lead = dict(
        channel="execution",
        file_path=benchmark["file_path"],
        mechanism="two independent invocations accidentally reuse a fitted transformer",
    )
    if match == "contract":
        lead["evidence"] = ["observed contract id: " + benchmark["contract_id"]]
    elif match == "case":
        lead["case_id"] = benchmark["case_id"]
    elif match == "text":
        lead["mechanism"] = benchmark["mechanism"]
    path = tmp_path / "findings.jsonl"
    append_finding(
        path,
        run_number=1,
        run_id="r",
        source_commit="commit",
        source_hash="source",
        workspace=tmp_path,
        row=dict(
            candidate="patch",
            lead=lead,
            fedot_test_status="passed",
            reproduction=dict(
                stock="failed_as_predicted", patched="resolved", code="check()"
            ),
        ),
    )
    novelty = json.loads(path.read_text())["novelty"]
    assert novelty["confirmed_defect"] is True
    assert novelty["category"] == (
        "new_unique" if match == "other" else "known_contract_check"
    )
    if match != "other":
        assert novelty["defect_id"] == "public_contract:" + benchmark["contract_id"]


@pytest.mark.parametrize("identity", ["contract_id", "case_id"])
def test_recent_memory_preserves_hidden_contract_provenance(tmp_path, identity):
    case = load_known_mechanisms()[0]
    shared = dict(run_id="run", run_number=1, source_hash="source")
    lead = dict(file_path=case["file_path"], mechanism="independently phrased", line=3)
    if identity == "case_id":
        lead["case_id"] = case["case_id"]
    else:
        lead["evidence"] = ["observed contract id: " + case["contract_id"]]
    rows = [
        dict(
            shared,
            record_type="run",
            event="run_start",
            campaign_config={"score_protocol_hash": "score"},
        ),
        dict(shared, record_type="finding", score_protocol_hash="score", lead=lead),
        dict(shared, record_type="run", event="run_end", immutable_source=True),
    ]
    path = tmp_path / "findings.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in rows))
    recent = recent_completed_hypotheses_from_findings(
        path, source_hash="source", score_protocol_hash="score"
    )
    assert recent[0][identity] == case[identity]
