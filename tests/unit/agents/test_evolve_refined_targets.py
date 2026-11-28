"""Refining localization must preserve the public claim and all acceptance gates."""

from __future__ import annotations

import json
import sys
from dataclasses import asdict

import pytest

from fedotllm.agents.evolve.agents import verifier
from fedotllm.agents.evolve.discovery.targets import (
    apply_verified_target,
    resolve_verification_target,
)
from fedotllm.agents.evolve.execution import run_code
from fedotllm.agents.evolve.types import MatchSite, VerificationResult


@pytest.fixture
def source(tmp_path):
    root = tmp_path / "source"
    (root / "fedot").mkdir(parents=True)
    (root / "fedot/__init__.py").write_text("")
    (root / "fedot/a.py").write_text(
        "class Output:\n"
        "    def save(self):\n"
        '        """Return rows in their original order."""\n'
        "        return [2, 1]\n"
        "\n"
        "def unrelated():\n"
        "    return 0\n"
    )
    (root / "fedot/b.py").write_text("def other():\n    return 1\n")
    return root


def lead():
    return MatchSite(
        "execution",
        "fedot/a.py",
        7,
        why="Output export must preserve row order",
        hypothesis_kind="correctness",
    )


def test_refinement_preserves_identity_and_revalidates_source(source):
    refined, target = resolve_verification_target(
        source, lead(), file_path="fedot/a.py", line=4
    )
    assert refined.line == 4 and refined.why == lead().why
    assert target["symbol"] == "Output.save" and target["original_line"] == 7
    result = VerificationResult("verified_bug", resolved_target=target)
    assert apply_verified_target(source, lead(), result) == refined
    (source / "fedot/a.py").write_text(
        (source / "fedot/a.py").read_text() + "\n# changed\n"
    )
    with pytest.raises(ValueError, match="source changed"):
        apply_verified_target(source, lead(), result)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"file_path": "fedot/b.py", "line": 2},
        {"file_path": "../outside.py", "line": 2},
        {"line": 100},
        {"line": 5},
        {"line": 4, "symbol": "unrelated"},
    ],
)
def test_invalid_refinement_fails_closed(source, kwargs):
    with pytest.raises(ValueError):
        resolve_verification_target(source, lead(), **kwargs)


def test_trace_uses_actual_refined_method_in_child_process(source, monkeypatch):
    monkeypatch.setattr(run_code, "fedot_python", lambda root: sys.executable)
    code = "from fedot.a import Output\nassert Output().save() == [1, 2], 'row order'"
    for line, expected in [(7, False), (4, True)]:
        _, target = resolve_verification_target(source, lead(), line=line)
        result = run_code.run_fedot_snippet(
            source,
            code,
            trace_target={
                "file_path": target["file_path"],
                "symbol": target["symbol"],
            },
        )
        assert result.status == "runtime_error" and result.target_reached is expected


@pytest.mark.parametrize("audit_verdict", ["supported", "inconclusive", "unsupported"])
def test_real_verifier_refines_trace_and_audit_but_keeps_original_claim(
    source, tmp_path, monkeypatch, audit_verdict
):
    monkeypatch.setattr(run_code, "fedot_python", lambda root: sys.executable)
    monkeypatch.setattr(verifier, "docs_runtime", lambda *a: "")
    monkeypatch.setattr(verifier, "callers_runtime", lambda *a: "")

    class Inference:
        def create(self, prompt, schema):
            if schema is verifier.ContractSupportAudit:
                assert "Output.save" in prompt
                assert (
                    "Original public suspicion: Output export must preserve row order"
                    in prompt
                )
                assert "same public behavior" in prompt
                return schema(
                    verdict=audit_verdict, reason="disclosed regression fixture"
                )
            return schema(
                action="verify_bug",
                file_path="fedot/a.py",
                line=4,
                claim="Output.save reverses rows",
                reproduction_code="from fedot.a import Output\nassert Output().save() == [1, 2], 'row order'",
            )

    work = tmp_path / "verification"
    work.mkdir()
    result = verifier.verify_lead(
        source,
        lead(),
        inference=Inference(),
        workspace=work,
        max_model_calls=1,
        correctness_only=True,
    )
    assert (
        result.status
        == {
            "supported": "verified_bug",
            "inconclusive": "inconclusive",
            "unsupported": "rejected",
        }[audit_verdict]
    )
    if audit_verdict == "supported":
        assert result.stock_probe.target_reached is True
        assert result.resolved_target["symbol"] == "Output.save"
        saved = json.loads((work / "verifications/a-7/verification.json").read_text())
        assert saved["resolved_target"] == result.resolved_target
        assert saved["resolved_target"]["original_line"] == lead().line


def test_unreached_refined_target_never_reaches_contract_audit(source, monkeypatch):
    monkeypatch.setattr(run_code, "fedot_python", lambda root: sys.executable)

    class Inference:
        def create(self, prompt, schema):
            assert schema is not verifier.ContractSupportAudit
            return schema(
                action="verify_bug",
                file_path="fedot/a.py",
                line=4,
                reproduction_code="from fedot.a import Output\nassert False, 'setup failed'\nOutput().save()",
            )

    result = verifier.verify_lead(
        source, lead(), inference=Inference(), max_model_calls=1, correctness_only=True
    )
    assert not result.proceed and result.status != "verified_bug"


def test_resume_preserves_validated_target(source, tmp_path):
    from fedotllm.agents.evolve.storage.replay import load_resume_branch

    refined, target = resolve_verification_target(source, lead(), line=4)
    rows = [
        {
            "event": "verification",
            "hypothesis_id": "h",
            "lead": asdict(refined),
            **asdict(
                VerificationResult(
                    "verified_bug",
                    reproduction_code="assert False",
                    resolved_target=target,
                )
            ),
        },
        {
            "event": "decision",
            "candidate": "c",
            "hypothesis_id": "h",
            "lead": asdict(refined),
        },
    ]
    (tmp_path / "journal.jsonl").write_text("\n".join(map(json.dumps, rows)))
    branch = load_resume_branch(tmp_path, candidate_id="c")
    assert branch["verification"].resolved_target == target
    assert (
        apply_verified_target(source, branch["lead"], branch["verification"]) == refined
    )


@pytest.mark.parametrize("symbol", ["Output.save", "save", "fedot.a.Output.save"])
def test_enclosing_symbol_accepts_unambiguous_names(source, symbol):
    _, target = resolve_verification_target(source, lead(), line=4, symbol=symbol)
    assert target["symbol"] == "Output.save"


@pytest.mark.parametrize("symbol", ["Other.save", "fedot.b.Output.save"])
def test_enclosing_symbol_rejects_wrong_owner_or_module(source, symbol):
    with pytest.raises(ValueError, match="disagree"):
        resolve_verification_target(source, lead(), line=4, symbol=symbol)


@pytest.mark.parametrize(
    "code",
    [
        "from fedot.a import Output\nassert True",
        "from fedot.a import Output\nOutput(unknown=True)\nassert Output().save() == [1, 2]",
        "from fedot.a import Output\nassert 0 == 1\nOutput().save()",
    ],
)
def test_unreached_probe_gets_only_one_correction(source, monkeypatch, code):
    monkeypatch.setattr(run_code, "fedot_python", lambda root: sys.executable)
    prompts = []

    class Inference:
        def create(self, prompt, schema):
            assert schema is not verifier.ContractSupportAudit
            prompts.append(prompt)
            return schema(
                action="verify_bug",
                file_path="fedot/a.py",
                line=4,
                reproduction_code=code,
            )

    result = verifier.verify_lead(
        source, lead(), inference=Inference(), max_model_calls=1, correctness_only=True
    )
    assert result.status == "inconclusive"
    assert len(prompts) == 2
    assert "extra correction turn has been reserved" in prompts[1]
    assert "extra correction turn has been reserved" not in result.observed


def test_healthy_reached_target_is_still_disproof(source, monkeypatch):
    monkeypatch.setattr(run_code, "fedot_python", lambda root: sys.executable)

    class Inference:
        def create(self, prompt, schema):
            return schema(
                action="verify_bug",
                file_path="fedot/a.py",
                line=4,
                reproduction_code="from fedot.a import Output\nassert Output().save() == [2, 1]",
            )

    result = verifier.verify_lead(
        source, lead(), inference=Inference(), max_model_calls=1, correctness_only=True
    )
    assert result.status == "rejected"


@pytest.mark.parametrize(
    "code,symbol",
    [
        ("from fedot.a import Output\nassert Output().save() == [1, 2]\n(", ""),
        ("assert 0 == 1", ""),
        ("from fedot.a import Output\nassert Output().save() == [1, 2]", "Other.save"),
    ],
)
def test_invalid_probe_correction_has_shared_bound(source, code, symbol):
    prompts = []

    class Inference:
        def create(self, prompt, schema):
            prompts.append(prompt)
            return schema(
                action="verify_bug",
                file_path="fedot/a.py",
                line=4,
                symbol=symbol,
                reproduction_code=code,
            )

    result = verifier.verify_lead(
        source, lead(), inference=Inference(), max_model_calls=1, correctness_only=True
    )
    assert result.status == "inconclusive"
    assert len(prompts) == 2


def test_setup_failure_diagnostic_precedes_private_api_rejection():
    from fedotllm.agents.evolve.types import SnippetResult

    proposal = verifier.VerificationProposal(
        action="verify_bug",
        file_path="fedot/a.py",
        reproduction_code="from fedot.operation_implementations import Missing\nassert Missing",
    )
    accepted, detail = verifier._grounded_public_exception(
        proposal,
        SnippetResult(
            status="runtime_error",
            code=proposal.reproduction_code,
            stderr="ImportError: cannot import name 'Missing'",
            exit_code=1,
        ),
    )
    assert not accepted and "setup failure" in detail and "Missing" in detail
