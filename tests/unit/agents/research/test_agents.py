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
