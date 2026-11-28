"""Public CLI, real candidate/evidence/budget flow, synthetic model and worker I/O."""

import json
from collections import Counter
from pathlib import Path

import pytest

from fedotllm.agents.evolve.__main__ import main
from fedotllm.agents.evolve.evaluation import fedot_quality
from fedotllm.agents.evolve.research import agents
from fedotllm.agents.evolve.research.budget import BudgetLedger
from fedotllm.agents.evolve.research.evidence import EvidenceStore


@pytest.mark.parametrize(
    "reject_both", [False, True], ids=["zero-delta", "zero-eligible"]
)
def test_cli_study_selects_and_confirms_or_rejects_portfolio(
    study, scripted_provider, reject_both, monkeypatch, capsys
):
    protocol = study["protocol"]
    workspace, control_root = study["workspace"], study["control_root"]
    # The standard preset and AIInference still construct the transport request.
    # Keep test configuration independent of private dotenv files on the host.
    monkeypatch.setenv("FEDOTLLM_LLM_API_KEY", "fixture")
    monkeypatch.setenv("FEDOTLLM_REPO_PATH", str(study["source"]))
    monkeypatch.delenv("FEDOTLLM_LLM_FALLBACK", raising=False)
    monkeypatch.setattr("dotenv.load_dotenv", lambda: False)
    monkeypatch.setattr("fedotllm.configs.loader.load_dotenv", lambda: False)
    external_worker = fedot_quality.run_worker
    measured = []

    def record_worker(command, **kwargs):
        outcome = external_worker(command, **kwargs)
        path = Path(command[command.index("--out") + 1])
        result = json.loads(path.read_bytes())
        identity = result["evaluation_identity"]
        measured.append((identity["stage"], result["worker_invocation_id"]))
        if (
            reject_both
            and identity["stage"] == "selection"
            and identity["side"] == "patch"
        ):
            result["score"] -= 0.1
            path.write_text(json.dumps(result))
        return outcome

    monkeypatch.setattr(fedot_quality, "run_worker", record_worker)
    shared = [
        "--protocol",
        str(protocol.origin_path),
        "--workspace",
        str(workspace),
        "--control-root",
        str(control_root),
    ]
    start = [
        "run",
        *shared,
        "--apply",
        "--max-parallel-pairs",
        "1",
        "--fedot",
        str(study["source"]),
        "--file",
        study["file_path"],
        "--line",
        str(study["line"]),
    ]
    if not reject_both:
        capture = agents.capture_structured_create

        def interrupt(*args, **kwargs):
            result = capture(*args, **kwargs)
            if kwargs["stage"] == "research_diagnosis":
                raise RuntimeError("interrupted after paid diagnosis")
            return result

        with monkeypatch.context() as scoped:
            scoped.setattr(agents, "capture_structured_create", interrupt)
            assert main(start) == 4
        assert "interrupted after paid diagnosis" in capsys.readouterr().err
        assert len(scripted_provider) == 3
        assert Counter(stage for stage, _ in measured) == {
            "calibration": 42,
            "profile_development": 3,
            "dev": 6,
        }
        assert main(["status", *shared]) == 0
        status = json.loads(capsys.readouterr().out)
        assert status["phase"] == "development"
        assert status["profile"]["max_parallel_pairs"] == 1
        assert status["final_exposed"] is False
        assert status["accounting"]["spent"]["requests"] == 3
        assert len(status["portfolio"]["proposals"]) == 1
        assert main(["resume", *shared, "--apply"]) == 0
        exit_code = 0
    else:
        exit_code = main(start)
    output = capsys.readouterr()
    assert exit_code == (4 if reject_both else 0), output.err
    decision = json.loads(output.out)
    assert (
        decision["mode"] == "engineering" and decision["protocol_hash"] == protocol.hash
    )
    store = EvidenceStore.open_readonly(workspace, protocol, control_root=control_root)
    ledger = BudgetLedger(control_root / "ledger", protocol)
    paid = ledger.snapshot()
    stages = Counter(stage for stage, _ in measured)
    expected = {"calibration": 42, "profile_development": 3, "dev": 12, "selection": 12}
    if reject_both:
        assert decision["status"] == "not_evaluated" and decision["revision_id"] is None
        assert store.load_frozen() is None and store.load_exposed() is None
    else:
        expected["final"] = 6
        assert decision["status"] == "inconclusive" and decision["revision_id"] == "r1"
        assert (
            decision["proof_digest"]
            and store.load_exposed().revision.revision_id == "r1"
        )
    assert stages == expected
    assert (
        len({invocation for _, invocation in measured})
        == paid["spent"]["sides"]
        == sum(expected.values())
    )
    assert len(scripted_provider) == paid["spent"]["requests"] == 5
    assert [row["coverage"] for row in store.dev_journal()] == ["complete", "complete"]
    assert store.load_revision("r1").patch_hash != store.load_revision("r2").patch_hash

    assert main(["status", *shared]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["phase"] == "completed"
    assert status["final_exposed"] is (not reject_both)
    assert status["frozen_revision"] == decision["revision_id"]
    assert status["proposal_id"] == (
        None if reject_both else store.load_revision("r1").proposal_id
    )

    def unexpected_client(_presets):
        pytest.fail("sealed DEV opened an inference client")

    monkeypatch.setattr(
        "fedotllm.agents.evolve.__main__._stage_inferences", unexpected_client
    )
    assert main(["resume", *shared, "--apply"]) == exit_code
    assert json.loads(capsys.readouterr().out) == decision
    assert ledger.snapshot() == paid
    assert len(measured) == sum(expected.values()) and len(scripted_provider) == 5


def test_public_report_preserves_missing_checks_before_any_paid_attempt(study, capsys):
    protocol = study["protocol"]
    EvidenceStore(study["workspace"], protocol, control_root=study["control_root"])
    rc = main(
        [
            "research",
            "report",
            "--protocol",
            str(protocol.origin_path),
            "--workspace",
            str(study["workspace"]),
            "--control-root",
            str(study["control_root"]),
        ]
    )
    response = capsys.readouterr()
    assert rc == 0, response.err
    report = json.loads(response.out)
    calibration = next(m for m in report["matrices"] if m["stage"] == "calibration")
    assert all(
        cell["state"] == "missing"
        for dataset in calibration["datasets"]
        for cell in dataset["seeds"]
    )
    assert report["decision"] is None
    assert report["final_exposed"] is False
    assert not (study["control_root"] / "ledger").exists()
