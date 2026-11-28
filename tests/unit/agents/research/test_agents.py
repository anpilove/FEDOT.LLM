"""Behavioral tests for model-facing research agents."""

import json
from dataclasses import replace

import pytest

from fedotllm.configs.schema import LLMConfig
from fedotllm.llm import AIInference
from fedotllm.agents.evolve.research.protocol import DevEvidence, ResearchProposal


@pytest.fixture
def proposal():
    return ResearchProposal(
        "study",
        "proposal",
        "a" * 64,
        "b" * 64,
        "candidate order matters",
        "ordering changes early choices",
        "rank candidates",
        "higher quality",
        ("classification",),
        "no effect on held-out development tasks",
        "obs",
        ("condition",),
        "noise",
        ("one", "two"),
        {
            "file_path": "fedot/search.py",
            "line": 1,
            "source_text": "x = 1\n",
            "source_hash": "b" * 64,
        },
    )


@pytest.fixture
def dev_evidence():
    return DevEvidence("study", "proposal", "a" * 64, (), (), "r1", (), "c" * 64)


def scripted_client(response):
    client = AIInference(
        LLMConfig(
            api_key="test", provider="openrouter", model_name="z-ai/glm-5.3-flash"
        )
    )
    messages = []

    def complete(prompt):
        messages.append(prompt)
        return json.dumps(response)

    client._complete = complete
    return client, messages


def test_discovery_recovers_invalid_open_inside_navigation_budget(
    tmp_path, dev_evidence
):
    from fedotllm.agents.evolve.research.agents import discover_site

    (tmp_path / "fedot").mkdir()
    (tmp_path / "fedot/module.py").write_text("value = 0\n")
    client, prompts = scripted_client({})
    steps = iter(
        [
            {"action": "open", "file_path": "fedot/missing.py", "line": 1},
            {"action": "open", "file_path": "fedot/module.py", "line": 1},
        ]
    )

    def complete(prompt):
        prompts.append(prompt)
        return json.dumps(next(steps))

    client._complete = complete
    path, line, trace = discover_site(client, tmp_path, dev_evidence, [], 2)
    assert (path, line) == ("fedot/module.py", 1)
    assert trace[0]["error"] == "invalid_runtime_site"
    assert "invalid_runtime_site" in str(prompts[1])
    assert len(prompts) == 2


def test_analyze_dev_binds_model_diagnosis_to_checked_evidence(proposal, dev_evidence):
    from fedotllm.agents.evolve.research.agents import analyze_dev

    client, messages = scripted_client(
        dict(
            outcome="uncertain",
            observations=["mixed"],
            counterevidence=["limited sample"],
            next_check="repeat with second revision",
        )
    )
    diagnosis = analyze_dev(inference=client, proposal=proposal, evidence=dev_evidence)
    assert (diagnosis.study_id, diagnosis.proposal_id, diagnosis.revision_id) == (
        "study",
        "proposal",
        "r1",
    )
    assert diagnosis.evidence_digest == dev_evidence.hash
    assert diagnosis.outcome == "uncertain"
    assert len(messages) == 1


def test_analyze_dev_rejects_foreign_evidence_before_model_call(proposal, dev_evidence):
    from fedotllm.agents.evolve.research.agents import analyze_dev

    client, messages = scripted_client({})
    with pytest.raises(ValueError, match="origin"):
        analyze_dev(
            inference=client,
            proposal=proposal,
            evidence=replace(dev_evidence, study_id="foreign"),
        )
    assert messages == []


def test_collect_source_context_binds_exact_runtime_site(tmp_path):
    from fedotllm.agents.evolve.research.agents import collect_source_context
    from fedotllm.agents.evolve.execution.checkout import source_fingerprint

    source = tmp_path / "source"
    (source / "fedot").mkdir(parents=True)
    (source / "fedot/search.py").write_text(
        "header = 1\ndef rank(candidates):\n    return candidates\n"
    )
    site = json.loads(collect_source_context(source, "fedot/search.py", line=2))
    assert site["related_sites"] == []
    assert site["opened_site"] == dict(
        file_path="fedot/search.py",
        line=2,
        source_text="header = 1\ndef rank(candidates):\n    return candidates\n",
        source_hash=source_fingerprint(source),
    )


def test_collect_source_context_rejects_symlinks_and_nonruntime(tmp_path):
    from fedotllm.agents.evolve.research.agents import collect_source_context

    source = tmp_path / "source"
    (source / "fedot").mkdir(parents=True)
    (source / "secret.py").write_text("secret")
    (source / "fedot/link.py").symlink_to(source / "secret.py")
    with pytest.raises(ValueError):
        collect_source_context(source, "fedot/link.py", line=1)
    with pytest.raises(ValueError):
        collect_source_context(source, "secret.py", line=1)


def test_planner_requires_checked_baseline_before_model_call(tmp_path):
    from fedotllm.agents.evolve.research.agents import (
        collect_source_context,
        propose_research,
    )

    source = tmp_path / "source"
    (source / "fedot").mkdir(parents=True)
    (source / "fedot/search.py").write_text("value = 1\n")
    evidence = DevEvidence("study", None, "a" * 64, (), (), None, (), "c" * 64)
    client, messages = scripted_client({})
    with pytest.raises(ValueError, match="baseline"):
        propose_research(
            inference=client,
            source_context=collect_source_context(source, "fedot/search.py", line=1),
            evidence=evidence,
        )
    assert messages == []


def test_builder_rejects_unknown_revision_before_creating_checkout(
    tmp_path, proposal, dev_evidence
):
    from fedotllm.agents.evolve.research.agents import build_revision

    client, messages = scripted_client({})
    workspace = tmp_path / "work"
    with pytest.raises(ValueError, match="revision"):
        build_revision(
            source=tmp_path / "source",
            workspace=workspace,
            proposal=proposal,
            revision_id="r3",
            inference=client,
            evidence=dev_evidence,
        )
    assert not workspace.exists()
    assert not messages


def test_second_revision_requires_matching_first_diagnosis_before_model_call(
    tmp_path, proposal, dev_evidence
):
    from fedotllm.agents.evolve.research.agents import build_revision

    client, messages = scripted_client({})
    workspace = tmp_path / "work"
    with pytest.raises(ValueError, match="diagnosis"):
        build_revision(
            source=tmp_path / "source",
            workspace=workspace,
            proposal=proposal,
            revision_id="r2",
            inference=client,
            evidence=dev_evidence,
        )
    assert not workspace.exists()
    assert not messages


@pytest.mark.parametrize("real_pytest", [False, True])
def test_real_fixer_applies_single_runtime_intervention(
    tmp_path, identity_factory, monkeypatch, real_pytest
):
    from fedotllm.agents.evolve.research import agents
    from fedotllm.agents.evolve.execution.checkout import source_fingerprint
    from fedotllm.agents.evolve.research.protocol import FrozenSourceSite, Receipt
    from fedotllm.agents.evolve.types import TestResult

    source = tmp_path / "source"
    (source / "fedot").mkdir(parents=True)
    (source / "fedot/__init__.py").write_text("")
    (source / "test/unit").mkdir(parents=True)
    (source / "test/unit/test_rank.py").write_text(
        "from fedot.search import rank\n\ndef test_rank_preserves_members():\n    assert sorted(rank([2, 1])) == [1, 2]\n"
    )
    original = "def rank(candidates):\n    return candidates\n"
    (source / "fedot/search.py").write_text(original)
    source_hash = source_fingerprint(source)
    identity = identity_factory(
        proposal_id=None,
        revision_id="r0",
        stage="profile_development",
        source_hash=source_hash,
        checkout_hash=source_hash,
    )
    receipt = Receipt(
        identity,
        tmp_path / "result",
        "d" * 64,
        tmp_path / "log",
        "e" * 64,
        0.7,
        True,
        True,
        1,
        0.0,
        True,
        "classification",
        "roc_auc",
    )
    evidence = DevEvidence(
        identity.study_id,
        "proposal",
        identity.protocol_hash,
        (),
        (receipt,),
        None,
        (),
        "c" * 64,
    )
    site = FrozenSourceSite("fedot/search.py", 1, original, source_hash)
    proposal = ResearchProposal(
        identity.study_id,
        "proposal",
        identity.protocol_hash,
        source_hash,
        "ordering matters",
        "early rank changes candidates",
        "sort candidates",
        "better result",
        ("classification",),
        "no measurable difference",
        observation="order depends on input",
        conditions=("comparable candidates",),
        alternative="noise",
        revision_intents=("ascending order", "descending order"),
        opened_site=site,
    )
    response = dict(
        file_path="fedot/search.py",
        old_code=original,
        new_code="def rank(candidates):\n    return sorted(candidates)\n",
        edits=[],
        proposed_test_edits=[],
        rationale="choose consistent order",
        contract="rank returns candidates",
        behavior_probe="from fedot.search import rank\nprint('EVOLVE_OBSERVATION=' + str(rank([2,1])))",
        status="patch",
        run_code="",
        query="",
        symbol="",
        line=1,
    )
    client, messages = scripted_client(response)
    if not real_pytest:
        monkeypatch.setattr(
            agents, "measure_fedot_tests", lambda checkout: TestResult("passed", 0)
        )
    revision = agents.build_revision(
        source=source,
        workspace=tmp_path / "work",
        proposal=proposal,
        revision_id="r1",
        inference=client,
        evidence=evidence,
    )
    assert (revision.checkout / "fedot/search.py").read_text() == response["new_code"]
    assert (source / "fedot/search.py").read_text() == original
    assert revision.patch_hash and revision.checkout_hash != source_hash
    assert list((tmp_path / "work").rglob("candidate.json"))
    assert len(messages) == 1


@pytest.mark.parametrize(
    "target",
    [
        "other-file",
        "sibling-function",
        "new-sibling",
        "sibling-method",
        "opened-method",
    ],
)
def test_real_fixer_respects_the_frozen_source_site(
    tmp_path, identity_factory, monkeypatch, target
):
    from fedotllm.agents.evolve.research import agents
    from fedotllm.agents.evolve.execution.checkout import source_fingerprint
    from fedotllm.agents.evolve.research.protocol import FrozenSourceSite, Receipt
    from fedotllm.agents.evolve.types import TestResult

    source = tmp_path / "source"
    (source / "fedot/core").mkdir(parents=True)
    search = "def rank(candidates):\n    return candidates\n"
    metric = "def score(y_true, y_pred):\n    return 0.5\n"
    line = 1
    if target == "sibling-function":
        search += "\n" + metric
    elif target in {"sibling-method", "opened-method"}:
        search = (
            "class Search:\n    @staticmethod\n    async def rank(candidates):\n"
            "        return candidates\n\n    def score(self):\n        return 0.5\n"
        )
        line = 2
    (source / "fedot/search.py").write_text(search)
    (source / "fedot/core/metrics.py").write_text(metric)
    source_hash = source_fingerprint(source)
    identity = identity_factory(
        proposal_id=None,
        revision_id="r0",
        stage="profile_development",
        source_hash=source_hash,
        checkout_hash=source_hash,
    )
    receipt = Receipt(
        identity,
        tmp_path / "result",
        "d" * 64,
        tmp_path / "log",
        "e" * 64,
        0.7,
        True,
        True,
        1,
        0.0,
        True,
        "classification",
        "roc_auc",
    )
    evidence = DevEvidence(
        identity.study_id,
        "proposal",
        identity.protocol_hash,
        (),
        (receipt,),
        None,
        (),
        "c" * 64,
    )
    proposal = ResearchProposal(
        identity.study_id,
        "proposal",
        identity.protocol_hash,
        source_hash,
        "input order changes candidates",
        "early ranking changes search",
        "sort candidates",
        "improve quality",
        ("classification",),
        "no measurable effect",
        "candidate ordering varies",
        ("comparable inputs",),
        "randomness explains the difference",
        ("ascending order", "stable tie handling"),
        FrozenSourceSite(
            "fedot/search.py",
            line,
            "".join(search.splitlines(True)[line - 1 :]),
            source_hash,
        ),
    )
    response = dict(
        file_path="fedot/core/metrics.py",
        old_code=metric,
        new_code="def score(y_true, y_pred):\n    return 1.0\n",
        edits=[],
        proposed_test_edits=[],
        rationale="change evaluation metric",
        contract="score measures classifier quality",
        behavior_probe=(
            "from fedot.core.metrics import score\n"
            "print('EVOLVE_OBSERVATION=' + str(score([0], [0])))"
        ),
        status="patch",
        run_code="",
        query="",
        symbol="",
        line=1,
    )
    if target != "other-file":
        response["file_path"] = "fedot/search.py"
    if target == "sibling-method":
        response.update(old_code="return 0.5", new_code="return 1.0")
    elif target == "opened-method":
        response.update(
            old_code="return candidates", new_code="return sorted(candidates)"
        )
    elif target == "new-sibling":
        response.update(old_code=search, new_code=search + "\n" + metric)
    client, messages = scripted_client(response)
    measured_checkouts = []
    probe_calls = []

    def measure(checkout):
        measured_checkouts.append(checkout)
        return TestResult("passed", 0)

    monkeypatch.setattr(agents, "measure_fedot_tests", measure)
    monkeypatch.setattr(
        agents,
        "compare_behavior_probe",
        lambda *args: probe_calls.append(args) or {"status": "changed"},
    )

    def build():
        return agents.build_revision(
            source=source,
            workspace=tmp_path / "work",
            proposal=proposal,
            revision_id="r1",
            inference=client,
            evidence=evidence,
        )

    if target == "opened-method":
        revision = build()
        patched = (revision.checkout / "fedot/search.py").read_text()
        assert patched == search.replace(
            "return candidates", "return sorted(candidates)"
        )
        assert (source / "fedot/search.py").read_text() == search
        return
    with pytest.raises(ValueError, match="opened source site"):
        build()
    assert (source / "fedot/core/metrics.py").read_text() == metric
    assert len(messages) == 1
    assert measured_checkouts == [source]
    assert probe_calls == []


@pytest.mark.parametrize(
    "model_name,fallback",
    [
        ("other/model", ""),
        ("z-ai/glm-5.3-flash", "other/model"),
    ],
)
def test_analyzer_rejects_wrong_model_or_fallback_before_call(
    proposal, dev_evidence, model_name, fallback
):
    from fedotllm.agents.evolve.research.agents import analyze_dev

    client, messages = scripted_client({})
    client.config.model_name = model_name
    client.config.fallback_models = fallback
    with pytest.raises(ValueError, match="model contract"):
        analyze_dev(inference=client, proposal=proposal, evidence=dev_evidence)
    assert not messages


def test_collect_source_context_rejects_symlinked_checkout(tmp_path):
    from fedotllm.agents.evolve.research.agents import collect_source_context

    source = tmp_path / "actual"
    (source / "fedot").mkdir(parents=True)
    (source / "fedot/search.py").write_text("value = 1\n")
    alias = tmp_path / "alias"
    alias.symlink_to(source, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        collect_source_context(alias, "fedot/search.py", line=1)


def test_planner_binds_model_response_to_checked_source_and_evidence(
    tmp_path, identity_factory
):
    from fedotllm.agents.evolve.research.agents import (
        collect_source_context,
        propose_research,
    )
    from fedotllm.agents.evolve.execution.checkout import source_fingerprint
    from fedotllm.agents.evolve.research.protocol import Receipt

    source = tmp_path / "source"
    (source / "fedot").mkdir(parents=True)
    (source / "fedot/search.py").write_text("value = 1\n")
    source_hash = source_fingerprint(source)
    i = identity_factory(
        proposal_id=None,
        revision_id="r0",
        stage="profile_development",
        source_hash=source_hash,
        checkout_hash=source_hash,
    )
    receipt = Receipt(
        i,
        tmp_path / "result",
        "d" * 64,
        tmp_path / "log",
        "e" * 64,
        0.7,
        True,
        True,
        1,
        0.0,
        True,
        "classification",
        "roc_auc",
    )
    evidence = DevEvidence(
        i.study_id, None, i.protocol_hash, (), (receipt,), None, (), "c" * 64
    )
    response = dict(
        observation="ordering varies",
        hypothesis="order affects search",
        mechanism="earlier candidates differ",
        conditions=["comparable candidates"],
        intervention="order candidates",
        expected_effect="quality changes",
        alternative="randomness",
        falsification="no change",
        scope_recommendation=["classification"],
        revision_intents=["ascending", "descending"],
    )
    client, messages = scripted_client(response)
    result = propose_research(
        inference=client,
        source_context=collect_source_context(source, "fedot/search.py", line=1),
        evidence=evidence,
    )
    assert result.study_id == i.study_id and result.protocol_hash == i.protocol_hash
    assert result.opened_site.source_hash == source_hash
    assert result.alternative == "randomness" and result.revision_intents == (
        "ascending",
        "descending",
    )
    assert len(messages) == 1


def test_second_fixer_sees_matching_diagnosis_and_builds_distinct_revision(
    tmp_path, identity_factory, monkeypatch
):
    from fedotllm.agents.evolve.research import agents
    from fedotllm.agents.evolve.execution.checkout import source_fingerprint
    from fedotllm.agents.evolve.research.protocol import (
        FrozenSourceSite,
        Receipt,
        DevDiagnosis,
    )
    from fedotllm.agents.evolve.types import TestResult

    source = tmp_path / "source"
    (source / "fedot").mkdir(parents=True)
    (source / "fedot/__init__.py").write_text("")
    original = "def rank(candidates):\n    return candidates\n"
    (source / "fedot/search.py").write_text(original)
    source_hash = source_fingerprint(source)
    i = identity_factory(
        proposal_id=None,
        revision_id="r0",
        stage="profile_development",
        source_hash=source_hash,
        checkout_hash=source_hash,
    )
    receipt = Receipt(
        i,
        tmp_path / "result",
        "d" * 64,
        tmp_path / "log",
        "e" * 64,
        0.7,
        True,
        True,
        1,
        0.0,
        True,
        "classification",
        "roc_auc",
    )
    initial = DevEvidence(
        i.study_id, "proposal", i.protocol_hash, (), (receipt,), None, (), "c" * 64
    )
    proposal = ResearchProposal(
        i.study_id,
        "proposal",
        i.protocol_hash,
        source_hash,
        "order matters",
        "early choices change",
        "order candidates",
        "quality changes",
        ("classification",),
        "no change",
        "input varies",
        ("comparable candidates",),
        "randomness",
        ("ascending", "descending"),
        FrozenSourceSite("fedot/search.py", 1, original, source_hash),
    )

    def response(new_code):
        return dict(
            file_path="fedot/search.py",
            old_code=original,
            new_code=new_code,
            edits=[],
            proposed_test_edits=[],
            rationale="test ranking",
            contract="returns list",
            behavior_probe="from fedot.search import rank\nprint('EVOLVE_OBSERVATION=' + str(rank([2,1])))",
            status="patch",
            run_code="",
            query="",
            symbol="",
            line=1,
        )

    monkeypatch.setattr(
        agents, "measure_fedot_tests", lambda _: TestResult("passed", 0)
    )
    first, _ = scripted_client(
        response("def rank(candidates):\n    return sorted(candidates)\n")
    )
    r1 = agents.build_revision(
        source=source,
        workspace=tmp_path / "work",
        proposal=proposal,
        revision_id="r1",
        inference=first,
        evidence=initial,
    )
    e1 = replace(initial, active_revision_id="r1")
    diagnosis = DevDiagnosis(
        i.study_id,
        "proposal",
        i.protocol_hash,
        "r1",
        e1.hash,
        "uncertain",
        ("distinct observation",),
        ("counter evidence",),
        "try reverse ordering",
    )
    second, messages = scripted_client(
        response("def rank(candidates):\n    return sorted(candidates, reverse=True)\n")
    )
    r2 = agents.build_revision(
        source=source,
        workspace=tmp_path / "work",
        proposal=proposal,
        revision_id="r2",
        inference=second,
        evidence=e1,
        diagnosis=diagnosis,
    )
    assert r1.patch_hash != r2.patch_hash
    assert "distinct observation" in str(messages) and "try reverse ordering" in str(
        messages
    )
    foreign = replace(diagnosis, evidence_digest="f" * 64)
    denied, denied_messages = scripted_client({})
    with pytest.raises(ValueError, match="diagnosis"):
        agents.build_revision(
            source=source,
            workspace=tmp_path / "other",
            proposal=proposal,
            revision_id="r2",
            inference=denied,
            evidence=e1,
            diagnosis=foreign,
        )
    assert denied_messages == []


def test_model_contexts_exclude_opposite_checked_final_outcomes(
    tmp_path, protocol_payload, monkeypatch
):
    from fedotllm.agents.evolve.research import agents, evidence as evidence_module
    from fedotllm.agents.evolve.research.evidence import EvidenceStore
    from fedotllm.agents.evolve.research.protocol import DevDiagnosis
    from fedotllm.agents.evolve.research.runner import stock_control_revision
    from fedotllm.agents.evolve.types import TestResult
    from tests.unit.agents.research.data_utils import bind_protocol, prepared_fold
    from tests.unit.agents.research.test_evidence import write_worker_result
    from tests.unit.agents.research.test_runner import runner_case

    protocol_payload["datasets"] = [
        row for row in protocol_payload["datasets"] if row["dataset_id"].endswith("-0")
    ]
    protocol, _ = bind_protocol(
        protocol_payload, tmp_path, monkeypatch, prepared_fold()
    )
    protocol, source = runner_case((protocol, None), tmp_path)
    source_context = agents.collect_source_context(source, "fedot/module.py", line=1)

    def store_with_profile(name):
        store = EvidenceStore(
            tmp_path / f"workspace-{name}",
            protocol,
            control_root=tmp_path / f"control-{name}",
        )
        binding = next(row for row in protocol.datasets if row.role == "dev")
        identity, paths = write_worker_result(
            store,
            stock_control_revision(protocol, source),
            binding,
            protocol.seeds[0],
            "stock",
            stage="profile_development",
        )
        store.record_side(identity, paths["worker_result_path"])
        return store, evidence_module.export_dev_evidence(store, protocol)

    store_a, baseline_a = store_with_profile("positive")
    store_b, baseline_b = store_with_profile("negative")
    assert evidence_module.project_dev_evidence(
        baseline_a
    ) == evidence_module.project_dev_evidence(baseline_b)

    proposal_response = dict(
        observation="candidate order varies",
        hypothesis="early search choices change the resulting pipeline",
        mechanism="a stable rank order changes which candidates are evaluated first",
        conditions=["the candidate set is unchanged"],
        intervention="make candidate ordering deterministic",
        expected_effect="improve quality on the development roster",
        alternative="the measured difference is sampling noise",
        falsification="the intervention leaves ordering and quality unchanged",
        scope_recommendation=["classification"],
        revision_intents=["ascending stable order", "reverse tie break"],
    )
    planner_before, planner_before_messages = scripted_client(proposal_response)
    proposal = agents.propose_research(
        inference=planner_before,
        source_context=source_context,
        evidence=baseline_a,
    )

    def patch_response(value):
        return dict(
            file_path="fedot/module.py",
            old_code="value = 0\n",
            new_code=f"value = {value}\n",
            edits=[],
            proposed_test_edits=[],
            rationale="change one opened runtime site",
            contract="module value remains defined",
            behavior_probe="from fedot.module import value\nprint('EVOLVE_OBSERVATION=' + str(value))",
            status="patch",
            run_code="",
            query="",
            symbol="",
            line=1,
        )

    def record_revision(store, workspace, evidence, new_value):
        client, messages = scripted_client(patch_response(new_value))
        revision = agents.build_revision(
            source=source,
            workspace=workspace,
            proposal=proposal,
            revision_id="r1",
            inference=client,
            evidence=evidence,
        )
        store.record_revision(revision)
        return revision, messages

    monkeypatch.setattr(
        agents, "measure_fedot_tests", lambda checkout: TestResult("passed", 0)
    )
    monkeypatch.setattr(
        agents, "compare_behavior_probe", lambda *args: {"status": "changed"}
    )
    revisions, workspaces, fixer_before = {}, {}, {}
    for name, store, baseline in (
        ("positive", store_a, baseline_a),
        ("negative", store_b, baseline_b),
    ):
        store.record_proposal(proposal)
        checked_baseline = evidence_module.export_dev_evidence(store, protocol)
        assert checked_baseline.proposal_id == proposal.proposal_id
        workspace = tmp_path / f"build-{name}"
        revision, messages = record_revision(
            store, workspace, checked_baseline, new_value=1
        )
        revisions[name], workspaces[name], fixer_before[name] = (
            revision,
            workspace,
            messages,
        )

    assert fixer_before["positive"] == fixer_before["negative"]

    for name, store in (("positive", store_a), ("negative", store_b)):
        revision = revisions[name]
        for binding in (row for row in protocol.datasets if row.role == "dev"):
            for seed in protocol.seeds:
                for side in ("stock", "patch"):
                    identity, paths = write_worker_result(
                        store, revision, binding, seed, side, score=0.7
                    )
                    store.record_side(identity, paths["worker_result_path"])
        dev = evidence_module.export_dev_evidence(store, protocol, revision_id="r1")
        diagnosis = DevDiagnosis(
            protocol.study_id,
            proposal.proposal_id,
            protocol.hash,
            "r1",
            dev.hash,
            "uncertain",
            ("the quality difference is unclear",),
            ("only one runtime intervention is available",),
            "check the reverse tie order",
        )
        store.record_dev_outcome("r1", diagnosis=diagnosis)
        store.seal_dev_memory()
        for binding in (row for row in protocol.datasets if row.role == "selection"):
            for seed in protocol.seeds:
                for side in ("stock", "patch"):
                    identity, paths = write_worker_result(
                        store, revision, binding, seed, side, score=0.7
                    )
                    store.record_side(identity, paths["worker_result_path"])
        frozen = store.freeze("r1", selection_digest=store.selection_digest())
        store.reserve_final(frozen)
        scores = (
            {"stock": 0.6, "patch": 0.9}
            if name == "positive"
            else {"stock": 0.9, "patch": 0.1}
        )
        for binding in (row for row in protocol.datasets if row.role == "final"):
            for seed in protocol.seeds:
                for side in ("stock", "patch"):
                    identity, paths = write_worker_result(
                        store,
                        revision,
                        binding,
                        seed,
                        side,
                        score=scores[side],
                    )
                    store.record_side(identity, paths["worker_result_path"])

    final_a = store_a.load_pairs("final", "r1")
    final_b = store_b.load_pairs("final", "r1")
    assert all(pair.patch.metric > pair.stock.metric for pair in final_a)
    assert all(pair.patch.metric < pair.stock.metric for pair in final_b)
    assert store_a.load_exposed() is not None and store_b.load_exposed() is not None
    final_artifacts = {
        str(receipt.result_path)
        for store in (store_a, store_b)
        for receipt in store.checked_receipts("final", protocol.hash, "r1")
    } | {
        str(receipt.worker_log_path)
        for store in (store_a, store_b)
        for receipt in store.checked_receipts("final", protocol.hash, "r1")
    }

    # These scripted calls intentionally probe the prompt boundary after both
    # checked stores hold FINAL outcomes. The production coordinator never
    # calls a model after selection/exposure.
    planner_after = []
    for store, baseline in ((store_a, baseline_a), (store_b, baseline_b)):
        client, messages = scripted_client(proposal_response)
        agents.propose_research(
            inference=client,
            source_context=source_context,
            evidence=baseline,
        )
        planner_after.append(messages)
    assert planner_after[0] == planner_after[1] == planner_before_messages

    fixer_after = []
    for name, store in (("positive", store_a), ("negative", store_b)):
        evidence, diagnosis = (
            store.load_diagnosed_evidence("r1"),
            store.load_diagnosis("r1"),
        )
        client, messages = scripted_client(patch_response(2))
        agents.build_revision(
            source=source,
            workspace=workspaces[name],
            proposal=proposal,
            revision_id="r2",
            inference=client,
            evidence=evidence,
            diagnosis=diagnosis,
        )
        fixer_after.append(messages)
    assert fixer_after[0] == fixer_after[1]
    for captured in (*planner_after, *fixer_after):
        prompt_text = str(captured)
        assert not any(path in prompt_text for path in final_artifacts)


@pytest.mark.parametrize(
    "mode", ["read", "unopened", "source_changed", "context_changed"]
)
def test_fit_predict_revision_reads_settings_before_seven_edits(
    tmp_path, proposal, identity_factory, monkeypatch, mode
):
    from fedotllm.agents.evolve.research import agents
    from fedotllm.agents.evolve.research.evidence import _revision
    from fedotllm.agents.evolve.research.protocol import Receipt
    from fedotllm.agents.evolve.types import TestResult

    source = tmp_path / "source"
    (source / "fedot").mkdir(parents=True)
    model = "fedot/model.py"
    settings = "fedot/settings.json"
    helper = "fedot/helpers.py"
    training = (
        "from statistics import mean\n\nclass Center:\n"
        "    def fit(self, rows):\n        self.centers = None\n"
        "    def predict(self, row, settings):\n        return list(row)\n"
    )
    (source / model).write_text(training)
    (source / helper).write_text("method = 'original'\n")
    (source / settings).write_text(json.dumps({f"center_{i}": False for i in range(5)}))
    context = json.loads(
        agents.collect_source_context(source, model, line=4, related_files=[helper])
    )
    digest = context["opened_site"]["source_hash"]
    proposal = replace(proposal, source_hash=digest, **context)
    assert ResearchProposal(**proposal.to_dict()) == proposal
    identity = identity_factory(
        proposal_id=None,
        revision_id="r0",
        stage="profile_development",
        source_hash=digest,
        checkout_hash=digest,
    )
    proposal = replace(
        proposal, study_id=identity.study_id, protocol_hash=identity.protocol_hash
    )
    receipt = Receipt(
        identity,
        tmp_path / "result",
        "d" * 64,
        tmp_path / "log",
        "e" * 64,
        0.7,
        True,
        True,
        1,
        0.0,
        True,
        "classification",
        "roc_auc",
    )
    evidence = DevEvidence(
        proposal.study_id,
        proposal.proposal_id,
        proposal.protocol_hash,
        (),
        (receipt,),
        None,
        (),
        "c" * 64,
    )
    edits = [
        (
            model,
            "self.centers = None",
            "columns = zip(*rows)\n        self.centers = [mean(values) for values in columns]",
        ),
        (
            model,
            "return list(row)",
            "return [value - self.centers[i] if settings[f'center_{i}'] else value for i, value in enumerate(row)]",
        ),
        *((settings, f'"center_{i}": false', f'"center_{i}": true') for i in range(5)),
    ]
    response = dict(
        status="patch",
        file_path=model,
        edits=[
            dict(file_path=path, old_code=old, new_code=new) for path, old, new in edits
        ],
        rationale="center using training statistics",
        contract="fit before predict",
        behavior_probe="print('EVOLVE_OBSERVATION=1')",
    )
    client, prompts = scripted_client({})

    def complete(prompt):
        prompts.append(prompt)
        if mode == "read" and len(prompts) == 1:
            return json.dumps(
                dict(response, status="read", file_path=settings, line=1, edits=[])
            )
        return json.dumps(response)

    client._complete = complete
    monkeypatch.setattr(
        agents, "measure_fedot_tests", lambda _: TestResult("passed", 0)
    )
    monkeypatch.setattr(
        agents, "compare_behavior_probe", lambda *args: {"status": "changed"}
    )
    if mode == "source_changed":
        (source / helper).write_text("method = 'changed'\n")
    if mode == "context_changed":
        proposal = replace(
            proposal,
            related_sites=(replace(proposal.related_sites[0], source_text="forged"),),
        )

    def build():
        return agents.build_revision(
            source=source,
            workspace=tmp_path / "workspace",
            proposal=proposal,
            revision_id="r1",
            inference=client,
            evidence=evidence,
        )

    if mode != "read":
        with pytest.raises(
            ValueError, match="opened source site|source fingerprint mismatch"
        ):
            build()
        if mode == "unopened":
            checkout = tmp_path / "workspace/experiments" / proposal.proposal_id / "r1"
            assert (checkout / model).read_text() == training
        else:
            assert not prompts
        return
    revision = build()
    assert (
        training.splitlines()[0] in prompts[0][0]["content"]
        and "original" in prompts[0][0]["content"]
    )
    assert '"center_4": false' in prompts[1][0]["content"]
    assert _revision(revision.to_dict()) == revision
    assert revision.opened_files == (model, helper, settings)
    assert len(revision.candidate.edits) == 7
    enabled = json.loads((revision.checkout / settings).read_text())
    namespace = {}
    exec((revision.checkout / model).read_text(), namespace)
    center = namespace["Center"]()
    center.fit([[2, 4, 6, 8, 10], [6, 8, 10, 12, 14]])
    assert center.predict([7, 7, 7, 7, 7], enabled) == [3, 1, -1, -3, -5]


@pytest.mark.parametrize("invalid", [False, True])
def test_multisite_fit_and_predict_keep_hash_inside_strings(tmp_path, invalid):
    from fedotllm.agents.evolve.agents.propose import propose_patch
    from fedotllm.agents.evolve.execution.patch import apply_patch

    path = "fedot/labels.py"
    (tmp_path / "fedot").mkdir()
    target = tmp_path / path
    original = (
        "def fit():\n    return {'#old': 1}\n"
        "def predict(model):\n    return model['#old']\n"
    )
    target.write_text(original)
    edits = [
        dict(
            file_path=path, old_code="return {'#old': 1}", new_code="return {'#new': 2}"
        ),
        dict(
            file_path=path,
            old_code="return model['#old']",
            new_code="return model['#new']",
        ),
    ]
    if invalid:
        edits.append(dict(file_path=path, old_code="", new_code="return 9"))
    client, _ = scripted_client(dict(status="patch", file_path=path, edits=edits))
    candidate = propose_patch(
        inference=client, context=original, checkout=tmp_path, max_edits=None
    )
    if invalid:
        assert candidate is None
        assert target.read_text() == original
        return
    assert len(candidate.edits) == 2
    assert apply_patch(tmp_path, candidate)
    namespace = {}
    exec(target.read_text(), namespace)
    assert namespace["predict"](namespace["fit"]()) == 2


def test_scout_can_open_code_before_any_dataset_or_dev_measurement(tmp_path):
    from fedotllm.agents.evolve.research.agents import discover_site

    (tmp_path / "fedot").mkdir()
    (tmp_path / "fedot/search.py").write_text("def search():\n    return []\n")
    client, prompts = scripted_client(
        {"action": "open", "file_path": "fedot/search.py", "line": 1}
    )
    path, line, trace = discover_site(client, tmp_path, None, [], 1)
    assert (path, line) == ("fedot/search.py", 1)
    rendered = json.dumps(prompts[0])
    assert "not_measured" in rendered
    assert "No dataset roster has been selected" in rendered


def test_preliminary_hypothesis_is_bound_to_code_and_never_claims_measurement(tmp_path):
    from fedotllm.agents.evolve.research import agents

    (tmp_path / "fedot").mkdir()
    (tmp_path / "fedot/search.py").write_text("def search():\n    return []\n")
    response = dict(
        observation="code observation",
        hypothesis="test hypothesis",
        mechanism="test mechanism",
        conditions=["test condition"],
        intervention="test intervention",
        expected_effect="predicted effect",
        alternative="noise",
        falsification="no effect",
        scope_recommendation=["classification"],
        revision_intents=["implement", "refine"],
        implementation_cost="one module",
        validation_cost="paired short searches",
    )
    client, prompts = scripted_client(response)
    context = agents.collect_source_context(tmp_path, "fedot/search.py", line=1)
    result = agents.propose_unmeasured(
        inference=client, source_context=context, prior_hypotheses=[]
    )
    assert result["status"] == "not_measured"
    assert result["hypothesis"]["mechanism"] == "test mechanism"
    assert result["source_hash"]
    assert result["source_context"] == json.loads(context)
    assert "No measurements" in json.dumps(prompts[0])


def test_code_discovery_saves_hypotheses_and_refuses_blind_paid_replay(
    tmp_path, monkeypatch
):
    from fedotllm.agents.evolve.research.development_run import discover_hypotheses

    (tmp_path / "source/fedot").mkdir(parents=True)
    (tmp_path / "source/fedot/search.py").write_text("def search():\n    return []\n")
    proposal = dict(
        observation="observation",
        hypothesis="quality hypothesis",
        mechanism="mechanism",
        conditions=["condition"],
        intervention="intervention",
        expected_effect="quality gain prediction",
        alternative="noise",
        falsification="no gain",
        scope_recommendation=["classification"],
        revision_intents=["implement", "refine"],
        implementation_cost="one file",
        validation_cost="paired fits",
    )
    client, prompts = _discovery_transport(
        monkeypatch,
        [dict(action="open", file_path="fedot/search.py", line=1), proposal],
    )
    output = tmp_path / "discovery"
    report = discover_hypotheses(
        source=tmp_path / "source",
        workspace=output,
        inference=client,
        count=1,
        max_queries=4,
        max_cost_usd=1,
        memory_root=tmp_path / "memory",
    )
    assert report["status"] == "not_measured" and report["saved"] == 1
    assert (
        json.loads((output / "hypothesis-1.json").read_text())["hypothesis"] == proposal
    )
    assert (output / "model-responses.jsonl").is_file()
    with pytest.raises(FileExistsError):
        discover_hypotheses(
            source=tmp_path / "source",
            workspace=output,
            inference=client,
            count=1,
            max_queries=4,
            max_cost_usd=1,
            memory_root=tmp_path / "memory",
        )


def test_hypothesis_memory_survives_new_instance_and_rejects_exact_reworded_case(
    tmp_path,
):
    from fedotllm.agents.evolve.storage.hypothesis import HypothesisMemory

    record = {
        "status": "not_measured",
        "source_hash": "a" * 64,
        "source_context": {"opened_site": {"file_path": "fedot/encoder.py", "line": 1}},
        "hypothesis": {
            "hypothesis": "fix encoding",
            "mechanism": "Stable category codes",
            "intervention": "Do not mutate trained classes",
        },
    }
    first = HypothesisMemory(tmp_path / "memory")
    identity, inserted = first.remember(record)
    assert inserted
    record["source_hash"] = "b" * 64
    record["hypothesis"]["mechanism"] = " stable   CATEGORY codes "
    second = HypothesisMemory(tmp_path / "memory")
    assert second.remember(record) == (identity, False)
    context = second.context()
    assert len(context) == 1 and context[0]["id"] == identity
    assert context[0]["mechanism"] == "Stable category codes"
    assert "source_context" not in context[0]
    second.record_dev_review(
        identity,
        {
            "scope": "mechanism",
            "status": "refuted",
            "reason": "premise absent in source",
        },
    )
    assert (
        HypothesisMemory(tmp_path / "memory").context()[0]["dev_review"]["status"]
        == "refuted"
    )
    with pytest.raises(ValueError, match="FINAL"):
        second.record_dev_review(
            identity,
            {"scope": "final", "status": "supported", "reason": "closed result"},
        )
    with pytest.raises(ValueError, match="unmeasured"):
        second.remember(record | {"status": "confirmed_final"})


def test_scout_does_not_count_semantic_repeat_as_new_hypothesis(tmp_path, monkeypatch):
    from fedotllm.agents.evolve.storage.hypothesis import HypothesisMemory
    from fedotllm.agents.evolve.research import agents
    from fedotllm.agents.evolve.research.development_run import discover_hypotheses

    source = tmp_path / "source"
    (source / "fedot").mkdir(parents=True)
    (source / "fedot/search.py").write_text("def search():\n    return []\n")
    context = json.loads(
        agents.collect_source_context(source, "fedot/search.py", line=1)
    )
    original = dict(
        observation="observed code",
        hypothesis="stable codes",
        mechanism="preserve trained mappings",
        conditions=["condition"],
        intervention="freeze classes",
        expected_effect="quality",
        alternative="noise",
        falsification="no gain",
        scope_recommendation=["classification"],
        revision_intents=["implement", "refine"],
        implementation_cost="one file",
        validation_cost="paired fits",
    )
    memory = HypothesisMemory(tmp_path / "memory")
    identity, _ = memory.remember(
        {
            "status": "not_measured",
            "source_hash": context["opened_site"]["source_hash"],
            "source_context": context,
            "hypothesis": original,
        }
    )
    duplicate = original | {
        "mechanism": "keep fitted IDs stable",
        "intervention": "do not reorder class IDs",
    }
    novel = original | {
        "mechanism": "different causal mechanism",
        "intervention": "different code change",
    }
    open_site = dict(action="open", file_path="fedot/search.py", line=1)
    client, _ = _discovery_transport(
        monkeypatch,
        [
            open_site,
            duplicate,
            {"decision": "duplicate", "duplicate_of": identity, "reason": "same cause"},
            open_site,
            novel,
            {"decision": "novel", "duplicate_of": None, "reason": "different cause"},
        ],
    )
    output = tmp_path / "run"
    report = discover_hypotheses(
        source=source,
        workspace=output,
        inference=client,
        count=1,
        max_queries=8,
        max_cost_usd=1,
        memory_root=tmp_path / "memory",
    )
    assert (
        report["hypotheses"][0]["hypothesis"]["mechanism"]
        == "different causal mechanism"
    )
    assert (output / "duplicate-1.json").is_file()
    assert len(HypothesisMemory(tmp_path / "memory").context()) == 2


def _discovery_transport(monkeypatch, answers):
    from types import SimpleNamespace
    from fedotllm import llm

    client = AIInference(
        LLMConfig(
            api_key="test", provider="openrouter", model_name="z-ai/glm-5.3-flash"
        )
    )
    prompts = []
    iterator = None if callable(answers) else iter(answers)

    def transport(messages, params):
        prompts.append(messages)
        item = answers(messages) if callable(answers) else next(iterator)
        if isinstance(item, BaseException):
            raise item
        return SimpleNamespace(
            id=f"response-{len(prompts)}",
            usage={"cost": 0.000001},
            _hidden_params={},
            choices=[
                SimpleNamespace(message=SimpleNamespace(content=json.dumps(item)))
            ],
        )

    monkeypatch.setattr(llm, "completion_with_timeout", transport)
    return client, prompts


def _discovery_case(tmp_path):
    from fedotllm.agents.evolve.research import agents

    source = tmp_path / "source"
    (source / "fedot").mkdir(parents=True)
    (source / "fedot/search.py").write_text("def search():\n    return []\n")
    context = json.loads(
        agents.collect_source_context(source, "fedot/search.py", line=1)
    )
    proposal = dict(
        observation="observation",
        hypothesis="quality hypothesis",
        mechanism="mechanism",
        conditions=["condition"],
        intervention="intervention",
        expected_effect="quality prediction",
        alternative="noise",
        falsification="no gain",
        scope_recommendation=["classification"],
        revision_intents=["implement", "refine"],
        implementation_cost="coordinated code",
        validation_cost="paired fits",
    )
    return (
        source,
        context,
        proposal,
        dict(action="open", file_path="fedot/search.py", line=1),
    )


def _broad_direction():
    return {
        "direction": "change the search decision procedure",
        "procedure": "pipeline_search",
        "mechanism": "adapt resource allocation using observed candidate learning progress",
        "code_queries": ["search candidate evaluation"],
        "validation_strategy": "equal-budget paired quality",
    }


def _scope_review(decision="mechanism_level"):
    return {
        "decision": decision,
        "is_only_contract_repair": False,
        "causal_reason": "changes the search selection procedure"
        if decision == "mechanism_level"
        else "only a local row or value correction",
        "code_targets": [{"file_path": "fedot/search.py", "line": 1}],
    }


def test_broad_discovery_rejects_local_scope_remembers_it_and_accepts_one_file_mechanism(
    tmp_path, monkeypatch
):
    from fedotllm.agents.evolve.research.development_run import discover_hypotheses
    from fedotllm.agents.evolve.storage.hypothesis import HypothesisMemory

    source, context, proposal, opened = _discovery_case(tmp_path)
    seed = proposal | {
        "hypothesis": "PRIVATE_ANCHOR_OLD_NAN_PATCH",
        "mechanism": "old NaN local repair",
        "intervention": "old scalar substitution",
    }
    memory = HypothesisMemory(tmp_path / "memory")
    memory.remember(
        {
            "status": "not_measured",
            "source_hash": context["opened_site"]["source_hash"],
            "source_context": context,
            "hypothesis": seed,
        }
    )
    local = proposal | {
        "hypothesis": "local row mask correction",
        "mechanism": "align one stored snapshot",
        "intervention": "apply a missing mask",
    }
    mechanism = proposal | {
        "hypothesis": "adaptive search allocation",
        "mechanism": "allocate search effort according to candidate learning progress",
        "intervention": "change the resource allocation and selection procedure",
    }
    novel = {
        "decision": "novel",
        "duplicate_of": None,
        "reason": "different causal idea",
    }
    proposed = 0

    def answer(messages):
        nonlocal proposed
        text = str(messages)
        if "BroadResearchDirection" in text:
            return _broad_direction()
        if "NavigationStep" in text:
            return opened
        if "PreliminaryHypothesisResponse" in text:
            proposed += 1
            return local if proposed == 1 else mechanism
        if "BroadScopeReview" in text:
            return _scope_review("local" if proposed == 1 else "mechanism_level")
        if "HypothesisNoveltyResponse" in text:
            return novel
        raise AssertionError("unexpected model stage")

    client, prompts = _discovery_transport(monkeypatch, answer)
    result = discover_hypotheses(
        source=source,
        workspace=tmp_path / "run",
        inference=client,
        count=1,
        max_queries=15,
        max_cost_usd=2,
        memory_root=tmp_path / "memory",
        scope="broad",
    )
    assert result["saved"] == 1 and result["hypotheses"][0]["hypothesis"] == mechanism
    assert (tmp_path / "run/rejected-for-broad-1.json").is_file()
    cards = memory.context()
    assert len(cards) == 3 and cards[1]["scope_review"]["decision"] == "local"
    assert "PRIVATE_ANCHOR_OLD_NAN_PATCH" not in str(prompts[0])
    assert "PRIVATE_ANCHOR_OLD_NAN_PATCH" in str(prompts[4])
    assert result["hypotheses"][0]["source_context"]["related_sites"] == []
    planned = json.loads((tmp_path / "run/attempt-1-plan.json").read_text())["inputs"]
    assert (
        planned["initial_plan"] == _broad_direction() and "planning_summary" in planned
    )
    assert "PRIVATE_ANCHOR_OLD_NAN_PATCH" not in json.dumps(planned["planning_summary"])


def test_broad_scope_paid_review_reopens_without_repayment(tmp_path, monkeypatch):
    from fedotllm.agents.evolve.research import budget, development_run

    source, _, proposal, opened = _discovery_case(tmp_path)
    client, prompts = _discovery_transport(
        monkeypatch, [_broad_direction(), opened, proposal, _scope_review()]
    )
    original = budget.BudgetLedger.publish_provider_response
    interrupted = False

    def publish(self, *args, **kwargs):
        nonlocal interrupted
        original(self, *args, **kwargs)
        if len(prompts) == 4 and not interrupted:
            interrupted = True
            raise KeyboardInterrupt("after paid independent scope review")

    monkeypatch.setattr(budget.BudgetLedger, "publish_provider_response", publish)
    args = dict(
        source=source,
        workspace=tmp_path / "run",
        inference=client,
        count=1,
        max_queries=6,
        max_cost_usd=2,
        memory_root=tmp_path / "memory",
        scope="broad",
    )
    with pytest.raises(KeyboardInterrupt):
        development_run.discover_hypotheses(**args)
    result = development_run.discover_hypotheses(**args, resume=True)
    assert (
        len(prompts) == 4
        and result["budget"]["spent"]["requests"] == 4
        and result["saved"] == 1
    )
    assert result["hypotheses"][0]["scope_review"]["decision"] == "mechanism_level"


def test_discovery_canonicalizes_observed_opened_module_repeated_in_related(tmp_path):
    from fedotllm.agents.evolve.research import agents

    source = tmp_path / "source"
    primary = "fedot/core/operations/evaluation/operation_implementations/models/boostings_implementations.py"
    related = "fedot/core/operations/evaluation/operation_implementations/implementation_interfaces.py"
    for path in (primary, related):
        target = source / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("value = 1\n" * 40)
    client, _ = scripted_client(
        {
            "action": "open",
            "file_path": primary,
            "line": 34,
            "related_files": [primary, related, related],
        }
    )
    path, line, trace = agents.discover_site(client, source, None, [], 1)
    assert trace[-1]["related_files"] == [related]
    context = json.loads(
        agents.collect_source_context(
            source, path, line=line, related_files=[primary, related, related]
        )
    )
    assert [site["file_path"] for site in context["related_sites"]] == [related]
    from fedotllm.agents.evolve.research.protocol import FrozenSourceSite

    FrozenSourceSite(**context["opened_site"]).related(context["related_sites"])


def test_discovery_reopens_paid_raw_response_after_interruption(tmp_path, monkeypatch):
    from fedotllm.agents.evolve.research import budget
    from fedotllm.agents.evolve.research.development_run import discover_hypotheses

    source, _, proposal, opened = _discovery_case(tmp_path)
    client, prompts = _discovery_transport(
        monkeypatch, [_broad_direction(), opened, proposal, _scope_review()]
    )
    original = budget.BudgetLedger.publish_provider_response
    interrupted = False

    def publish(self, *args, **kwargs):
        nonlocal interrupted
        original(self, *args, **kwargs)
        if not interrupted:
            interrupted = True
            raise KeyboardInterrupt("after durable provider response")

    monkeypatch.setattr(budget.BudgetLedger, "publish_provider_response", publish)
    args = dict(
        source=source,
        workspace=tmp_path / "run",
        inference=client,
        count=1,
        max_queries=5,
        max_cost_usd=1,
        memory_root=tmp_path / "memory",
        scope="broad",
    )
    with pytest.raises(KeyboardInterrupt):
        discover_hypotheses(**args)
    result = discover_hypotheses(**args, resume=True)
    assert len(prompts) == 4
    assert result["saved"] == 1 and result["budget"]["spent"]["requests"] == 4
    assert "model families" in str(prompts)
    with pytest.raises(ValueError, match="binding"):
        discover_hypotheses(**(args | {"scope": "quality"}), resume=True)
    assert len(prompts) == 4


def test_discovery_unknown_attempt_blocks_resume_without_retry(tmp_path, monkeypatch):
    from fedotllm.agents.evolve.research.budget import ProviderAttemptUnknown
    from fedotllm.agents.evolve.research.development_run import discover_hypotheses

    source, _, _, _ = _discovery_case(tmp_path)
    client, prompts = _discovery_transport(
        monkeypatch, [RuntimeError("provider connection lost")]
    )
    args = dict(
        source=source,
        workspace=tmp_path / "run",
        inference=client,
        count=1,
        max_queries=4,
        max_cost_usd=1,
    )
    with pytest.raises(ProviderAttemptUnknown):
        discover_hypotheses(**args)
    with pytest.raises(ProviderAttemptUnknown):
        discover_hypotheses(**args, resume=True)
    assert len(prompts) == 1
    state = json.loads((tmp_path / "run/ledger/state.json").read_text())
    assert state["reserved"]["requests"] == 1 and state["spent"]["requests"] == 0


def test_discovery_checks_semantic_duplicates_in_oldest_memory_page(
    tmp_path, monkeypatch
):
    from fedotllm.agents.evolve.storage.hypothesis import HypothesisMemory
    from fedotllm.agents.evolve.research.development_run import discover_hypotheses

    source, context, proposal, opened = _discovery_case(tmp_path)
    memory = HypothesisMemory(tmp_path / "memory")
    identity, _ = memory.remember(
        {
            "status": "not_measured",
            "source_hash": context["opened_site"]["source_hash"],
            "source_context": context,
            "hypothesis": proposal,
        }
    )
    for i in range(50):
        memory.remember(
            {
                "status": "not_measured",
                "source_hash": context["opened_site"]["source_hash"],
                "source_context": context,
                "hypothesis": proposal
                | {"mechanism": f"unrelated{i}", "intervention": f"other{i}"},
            }
        )
    duplicate = proposal | {
        "mechanism": "paraphrase of first cause",
        "intervention": "alternative first fix",
    }
    novel = proposal | {
        "mechanism": "new global mechanism",
        "intervention": "new global intervention",
    }
    client, prompts = _discovery_transport(
        monkeypatch,
        [
            opened,
            duplicate,
            {
                "decision": "duplicate",
                "duplicate_of": identity,
                "reason": "same first cause",
            },
            opened,
            novel,
            {"decision": "novel", "duplicate_of": None, "reason": "different"},
            {"decision": "novel", "duplicate_of": None, "reason": "different"},
        ],
    )
    result = discover_hypotheses(
        source=source,
        workspace=tmp_path / "run",
        inference=client,
        count=1,
        max_queries=10,
        max_cost_usd=1,
        memory_root=tmp_path / "memory",
    )
    assert result["hypotheses"][0]["hypothesis"]["mechanism"] == "new global mechanism"
    assert (tmp_path / "run/duplicate-1.json").is_file()
    assert len(prompts) == 7


def test_discovery_resumes_partial_portfolio_without_repaying_accepted_slot(
    tmp_path, monkeypatch
):
    from fedotllm.agents.evolve.research import development_run

    source, _, first, opened = _discovery_case(tmp_path)
    second = first | {
        "mechanism": "second cause",
        "intervention": "second intervention",
    }
    client, prompts = _discovery_transport(
        monkeypatch,
        [
            opened,
            first,
            opened,
            second,
            {"decision": "novel", "duplicate_of": None, "reason": "different cause"},
        ],
    )
    write = development_run.write_json_atomic
    interrupted = False

    def publish(path, value):
        nonlocal interrupted
        write(path, value)
        if path.name == "progress.json" and value["saved"] == 1 and not interrupted:
            interrupted = True
            raise KeyboardInterrupt("between portfolio slots")

    monkeypatch.setattr(development_run, "write_json_atomic", publish)
    args = dict(
        source=source,
        workspace=tmp_path / "run",
        inference=client,
        count=2,
        max_queries=8,
        max_cost_usd=1,
        memory_root=tmp_path / "memory",
    )
    with pytest.raises(KeyboardInterrupt):
        development_run.discover_hypotheses(**args)
    assert len(prompts) == 2
    report = development_run.discover_hypotheses(**args, resume=True)
    assert report["saved"] == 2 and report["budget"]["spent"]["requests"] == 5
    assert len(prompts) == 5
    assert development_run.discover_hypotheses(**args, resume=True) == report
    assert len(prompts) == 5


def test_shared_memory_refuses_parallel_discovery_before_provider_call(
    tmp_path, monkeypatch
):
    from fedotllm.agents.evolve.research.budget import ControllerBusy, controller_lock
    from fedotllm.agents.evolve.research.development_run import discover_hypotheses

    source, _, proposal, opened = _discovery_case(tmp_path)
    client, prompts = _discovery_transport(monkeypatch, [opened, proposal])
    args = dict(
        source=source,
        workspace=tmp_path / "run",
        inference=client,
        count=1,
        max_queries=4,
        max_cost_usd=1,
        memory_root=tmp_path / "memory",
    )
    with controller_lock(tmp_path / "memory/discovery-controller"):
        with pytest.raises(ControllerBusy):
            discover_hypotheses(**args)
    assert prompts == []
    assert discover_hypotheses(**args, resume=True)["saved"] == 1


@pytest.mark.parametrize("interrupt_at", ["raw", "outcome", "memory"])
def test_discovery_resume_refuses_unreviewed_memory_appended_during_interruption(
    tmp_path, monkeypatch, interrupt_at
):
    from fedotllm.agents.evolve.research import budget, development_run
    from fedotllm.agents.evolve.storage.hypothesis import HypothesisMemory

    source, context, proposal, opened = _discovery_case(tmp_path)
    client, prompts = _discovery_transport(monkeypatch, [opened, proposal])
    publish_raw = budget.BudgetLedger.publish_provider_response
    publish_json = development_run.write_json_atomic
    remember = HypothesisMemory.remember
    interrupted = False

    def raw(self, *args, **kwargs):
        nonlocal interrupted
        publish_raw(self, *args, **kwargs)
        if interrupt_at == "raw" and not interrupted:
            interrupted = True
            raise KeyboardInterrupt("after paid raw response")

    def write(path, value):
        nonlocal interrupted
        publish_json(path, value)
        if (
            interrupt_at == "outcome"
            and path.name == "attempt-1-outcome.json"
            and not interrupted
        ):
            interrupted = True
            raise KeyboardInterrupt("after checked outcome")

    def save(self, record):
        nonlocal interrupted
        result = remember(self, record)
        if interrupt_at == "memory" and not interrupted:
            interrupted = True
            raise KeyboardInterrupt("after own idempotent publication")
        return result

    monkeypatch.setattr(budget.BudgetLedger, "publish_provider_response", raw)
    monkeypatch.setattr(development_run, "write_json_atomic", write)
    monkeypatch.setattr(HypothesisMemory, "remember", save)
    args = dict(
        source=source,
        workspace=tmp_path / "run",
        inference=client,
        count=1,
        max_queries=5,
        max_cost_usd=1,
        memory_root=tmp_path / "memory",
    )
    with pytest.raises(KeyboardInterrupt):
        development_run.discover_hypotheses(**args)
    before = len(prompts)
    other = proposal | {
        "mechanism": "paraphrase published by another Scout",
        "intervention": "same intervention expressed differently",
    }
    HypothesisMemory(tmp_path / "memory").remember(
        {
            "status": "not_measured",
            "source_hash": context["opened_site"]["source_hash"],
            "source_context": context,
            "hypothesis": other,
            "run_ref": "other-run",
            "discovery_attempt": 1,
        }
    )
    with pytest.raises(ValueError, match="unreviewed"):
        development_run.discover_hypotheses(**args, resume=True)
    assert len(prompts) == before
    assert not (tmp_path / "run/hypothesis-1.json").exists()
    assert len(HypothesisMemory(tmp_path / "memory").context()) == (
        2 if interrupt_at == "memory" else 1
    )


def test_discovery_resume_accepts_only_its_own_crash_publication_without_repaying(
    tmp_path, monkeypatch
):
    from fedotllm.agents.evolve.research.development_run import discover_hypotheses
    from fedotllm.agents.evolve.storage.hypothesis import HypothesisMemory

    source, _, proposal, opened = _discovery_case(tmp_path)
    client, prompts = _discovery_transport(monkeypatch, [opened, proposal])
    remember = HypothesisMemory.remember
    interrupted = False

    def publish(self, record):
        nonlocal interrupted
        result = remember(self, record)
        if not interrupted:
            interrupted = True
            raise KeyboardInterrupt("after own memory publication")
        return result

    monkeypatch.setattr(HypothesisMemory, "remember", publish)
    args = dict(
        source=source,
        workspace=tmp_path / "run",
        inference=client,
        count=1,
        max_queries=5,
        max_cost_usd=1,
        memory_root=tmp_path / "memory",
    )
    with pytest.raises(KeyboardInterrupt):
        discover_hypotheses(**args)
    result = discover_hypotheses(**args, resume=True)
    assert result["saved"] == 1 and result["budget"]["spent"]["requests"] == 2
    assert (
        len(prompts) == 2 and len(HypothesisMemory(tmp_path / "memory").context()) == 1
    )


def test_discovery_keeps_portfolio_after_navigation_exhausts_correction_turns(
    tmp_path, monkeypatch
):
    from fedotllm.agents.evolve.research.development_run import discover_hypotheses

    source, _, proposal, opened = _discovery_case(tmp_path)
    invalid = opened | {"file_path": "fedot/missing.py"}
    client, prompts = _discovery_transport(
        monkeypatch, [invalid] * 4 + [opened, proposal]
    )
    result = discover_hypotheses(
        source=source,
        workspace=tmp_path / "run",
        inference=client,
        count=1,
        max_queries=10,
        max_cost_usd=2,
    )
    assert result["saved"] == 1 and result["budget"]["spent"]["requests"] == 6
    assert (tmp_path / "run/navigation-rejected-1.json").is_file()
    assert len(prompts) == 6


def test_broad_api_defaults_to_shared_memory_and_does_not_count_repeated_mechanism(
    tmp_path, monkeypatch
):
    from fedotllm.agents.evolve.research.development_run import discover_hypotheses
    from fedotllm.agents.evolve.storage.hypothesis import HypothesisMemory

    source, _, first, opened = _discovery_case(tmp_path)
    duplicate = first | {
        "mechanism": "same causal mechanism in other words",
        "intervention": "equivalent change expressed differently",
    }
    second = first | {
        "mechanism": "a distinct learning procedure",
        "intervention": "a distinct candidate selection rule",
    }
    first_id = HypothesisMemory._identity(
        {"status": "not_measured", "hypothesis": first}
    )
    client, prompts = _discovery_transport(
        monkeypatch,
        [
            _broad_direction(),
            opened,
            first,
            _scope_review(),
            _broad_direction(),
            opened,
            duplicate,
            _scope_review(),
            {
                "decision": "duplicate",
                "duplicate_of": first_id,
                "reason": "same first mechanism",
            },
            _broad_direction(),
            opened,
            second,
            _scope_review(),
            {
                "decision": "novel",
                "duplicate_of": None,
                "reason": "different procedure",
            },
        ],
    )
    args = dict(
        source=source,
        workspace=tmp_path / "run",
        inference=client,
        count=2,
        max_queries=20,
        max_cost_usd=2,
        scope="broad",
    )
    result = discover_hypotheses(**args)
    assert [row["hypothesis"]["mechanism"] for row in result["hypotheses"]] == [
        first["mechanism"],
        second["mechanism"],
    ]
    assert (tmp_path / "run/duplicate-2.json").is_file()
    cards = HypothesisMemory(tmp_path / "hypothesis-memory").context()
    assert len(cards) == 2 and cards[0]["id"] == first_id
    assert result["budget"]["spent"]["requests"] == 14 and len(prompts) == 14
    binding = json.loads((tmp_path / "run/discovery.json").read_text())["protocol"][
        "binding"
    ]
    assert binding["memory_root"] == str(tmp_path / "hypothesis-memory")
    assert discover_hypotheses(**args, resume=True) == result
    assert len(prompts) == 14


def test_broad_planning_summary_keeps_qualified_global_mechanisms_and_duplicate_feedback(
    tmp_path,
):
    from fedotllm.agents.evolve.research.agents import broad_history_summary

    global_card = {
        "id": "a" * 64,
        "file_path": "fedot/search.py",
        "hypothesis": "GLOBAL_TITLE",
        "mechanism": "GLOBAL_CAUSE " + "complete causal detail " * 60,
        "intervention": "GLOBAL_INTERVENTION " + "coordinated change " * 60,
        "scope_review": {
            "decision": "mechanism_level",
            "causal_reason": "procedure change",
            "code_targets": [],
        },
        "dev_review": {
            "scope": "mechanism",
            "status": "deprioritized",
            "reason": "later found only contract repair " + "review detail " * 60,
        },
    }
    legacy = {
        "id": "b" * 64,
        "file_path": "fedot/encoder.py",
        "hypothesis": "OLD_LOCAL_RAW_NAN_PROSE" * 100,
        "mechanism": "OLD_LOCAL_RAW_DTYPE_PROSE" * 100,
        "intervention": "OLD_LOCAL_RAW_MASK_PROSE" * 100,
        "discovery_scope": "broad",
    }
    local = legacy | {
        "id": "c" * 64,
        "scope_review": {
            "decision": "local",
            "causal_reason": "local repair",
            "code_targets": [],
        },
    }
    rejections = [
        {
            "scope_review": {
                "decision": "mechanism_level",
                "causal_reason": "procedure change",
            },
            "novelty_reviews": [
                {
                    "decision": "duplicate",
                    "duplicate_of": global_card["id"],
                    "reason": "same accepted global mechanism",
                },
                {
                    "decision": "uncertain",
                    "duplicate_of": None,
                    "reason": "not clearly distinct from previous direction",
                },
            ],
        }
    ]
    summary = broad_history_summary([[global_card, legacy, local]], rejections)
    cards = summary["qualified_global_mechanisms"]
    assert (
        len(cards) == 1
        and cards[0]["id"] == global_card["id"]
        and cards[0]["title"] == "GLOBAL_TITLE"
    )
    assert (
        cards[0]["mechanism"].startswith("GLOBAL_CAUSE")
        and len(cards[0]["mechanism"]) <= 400
    )
    assert (
        cards[0]["intervention"].startswith("GLOBAL_INTERVENTION")
        and len(cards[0]["intervention"]) <= 300
    )
    assert summary["recent_novelty_rejections"] == rejections[0]["novelty_reviews"]
    assert "OLD_LOCAL_RAW" not in json.dumps(summary)
    assert cards[0]["latest_review"]["scope"] == "mechanism"
    assert cards[0]["latest_review"]["status"] == "deprioritized"
    assert len(cards[0]["latest_review"]["reason"]) <= 300
    assert global_card["scope_review"]["decision"] == "mechanism_level"
    from fedotllm.agents.evolve.storage.hypothesis import HypothesisMemory

    memory = HypothesisMemory(tmp_path / "memory")
    original_scope = {
        "decision": "mechanism_level",
        "causal_reason": "original verdict",
        "code_targets": [{"file_path": "fedot/search.py", "line": 1}],
    }
    identity, _ = memory.remember(
        {
            "status": "not_measured",
            "source_hash": "d" * 64,
            "source_context": {
                "opened_site": {"file_path": "fedot/search.py", "line": 1}
            },
            "hypothesis": {
                key: global_card[key]
                for key in ("hypothesis", "mechanism", "intervention")
            },
            "scope_review": original_scope,
        }
    )
    memory.record_dev_review(
        identity,
        {
            "scope": "mechanism",
            "status": "refuted",
            "reason": "later source audit refuted the premise",
        },
    )
    reopened = broad_history_summary(memory.context_pages(), [])[
        "qualified_global_mechanisms"
    ][0]
    assert reopened["latest_review"]["status"] == "refuted"
    first_row = json.loads(memory.path.read_text().splitlines()[0])
    assert first_row["record"]["scope_review"] == original_scope
    assert "is_only_contract_repair" not in first_row["record"]["scope_review"]


@pytest.mark.parametrize(
    "repair_flag,expected_decision", [(True, "local"), (None, "uncertain")]
)
def test_broad_vetoes_contract_repair_even_when_scope_model_calls_it_mechanism(
    tmp_path, monkeypatch, repair_flag, expected_decision
):
    from fedotllm.agents.evolve.research.development_run import discover_hypotheses

    source, _, proposal, opened = _discovery_case(tmp_path)
    (source / "fedot/search.py").write_text(
        "def boosting_mutation(nodes, operation_ids):\n    return [n for n in nodes if str(n) in operation_ids]\n\ndef search(candidates):\n    return candidates[0]\n"
    )
    repair = proposal | {
        "hypothesis": "correct intended boosting wiring",
        "mechanism": "restore existing intended mutation contract",
        "intervention": "compare node.operation.operation_type to operation IDs instead of str(node) so intended boosting wiring actually runs",
    }
    policy = proposal | {
        "hypothesis": "alternative candidate allocation",
        "mechanism": "change learning budget allocation policy",
        "intervention": "introduce a distinct progress-dependent candidate allocation procedure",
    }
    proposed = 0

    def answer(messages):
        nonlocal proposed
        text = str(messages)
        if "BroadResearchDirection" in text:
            return _broad_direction()
        if "NavigationStep" in text:
            return opened
        if "PreliminaryHypothesisResponse" in text:
            proposed += 1
            return repair if proposed == 1 else policy
        if "BroadScopeReview" in text:
            review = _scope_review()
            if "is_only_contract_repair" in text:
                review["is_only_contract_repair"] = (
                    repair_flag if proposed == 1 else False
                )
                if proposed > 1:
                    review["code_targets"] = [
                        {"file_path": "fedot/search.py", "line": 4}
                    ]
            else:
                review.pop("is_only_contract_repair", None)
            return review
        if "HypothesisNoveltyResponse" in text:
            return {
                "decision": "novel",
                "duplicate_of": None,
                "reason": "distinct candidate mechanism",
            }
        raise AssertionError("unexpected model stage")

    client, _ = _discovery_transport(monkeypatch, answer)
    result = discover_hypotheses(
        source=source,
        workspace=tmp_path / "run",
        inference=client,
        count=1,
        max_queries=15,
        max_cost_usd=2,
        memory_root=tmp_path / "memory",
        scope="broad",
    )
    assert result["hypotheses"][0]["hypothesis"] == policy
    rejected = json.loads((tmp_path / "run/rejected-for-broad-1.json").read_text())
    assert rejected["scope_review"]["decision"] == expected_decision
    assert rejected["scope_review"]["is_only_contract_repair"] is repair_flag
    assert result["hypotheses"][0]["source_context"]["related_sites"] == []


def test_discovery_passes_retrieved_literature_to_hypothesis(tmp_path, monkeypatch):
    from fedotllm.agents.evolve.research.development_run import discover_hypotheses
    from fedotllm.agents.evolve.discovery import literature

    source, _, proposal, opened = _discovery_case(tmp_path)
    monkeypatch.setattr(
        literature,
        "search_papers",
        lambda query: "abstract only https://arxiv.org/abs/2401.12345",
    )
    monkeypatch.setattr(
        literature,
        "read_paper",
        lambda query: "READ_METHOD_MARKER https://arxiv.org/html/2401.12345",
    )
    client, prompts = _discovery_transport(
        monkeypatch,
        [
            {"action": "paper_search", "query": "pipeline search"},
            {"action": "paper_read", "query": "https://arxiv.org/abs/2401.12345"},
            opened,
            proposal,
        ],
    )
    result = discover_hypotheses(
        source=source,
        workspace=tmp_path / "run",
        inference=client,
        count=1,
        max_queries=8,
        max_cost_usd=2,
    )
    assert result["saved"] == 1
    assert "READ_METHOD_MARKER" in str(prompts[-1])
    assert "abstract only" in str(prompts[-1])
    assert "READ_METHOD_MARKER" in json.dumps(result["hypotheses"][0]["navigation"])
