import json

import pytest

from fedotllm.agents.evolve.__main__ import _build_parser, main


def test_campaign_exposes_explicit_procedure_snapshot_arguments():
    args = _build_parser().parse_args(
        [
            "run",
            "--procedure-library",
            "/tmp/library",
            "--procedure-snapshot",
            "a" * 64,
        ]
    )
    assert str(args.procedure_library) == "/tmp/library"
    assert args.procedure_snapshot == "a" * 64


def test_collect_is_offline_and_incomplete_is_not_success(tmp_path, capsys):
    assert main(["procedures", "collect", "--workspace", str(tmp_path)]) == 2
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "not_evaluated"


def test_validation_requires_explicit_budget_before_constructing_clients(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(
        "fedotllm.agents.evolve.__main__._stage_inferences",
        lambda *_: pytest.fail("must reject before loading clients"),
    )
    with pytest.raises(SystemExit) as error:
        main(
            [
                "procedures",
                "validate",
                "--library",
                str(tmp_path),
                "--proposal",
                "a" * 64,
                "--cases",
                str(tmp_path / "cases.json"),
                "--workspace",
                str(tmp_path / "run"),
            ]
        )
    assert error.value.code == 2


def test_approval_cannot_accept_user_supplied_pass_flag(tmp_path):
    with pytest.raises(SystemExit) as error:
        main(
            [
                "procedures",
                "approve",
                "--library",
                str(tmp_path),
                "--proposal",
                "a" * 64,
                "--validated",
                "true",
            ]
        )
    assert error.value.code == 2


def test_revoke_requires_actual_validation_evidence(tmp_path):
    with pytest.raises(SystemExit) as error:
        main(
            [
                "procedures",
                "revoke",
                "--library",
                str(tmp_path),
                "--proposal",
                "a" * 64,
                "--reason",
                "apply_failed",
            ]
        )
    assert error.value.code == 2
