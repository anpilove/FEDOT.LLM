"""Keep FINAL outcomes outside historical context returned to search models."""

import copy
import json
from pathlib import Path

import pytest

from fedotllm.agents.evolve.storage.replay import (
    confirmed_hypotheses_from_findings,
    patch_feedback_from_findings,
    recent_completed_hypotheses_from_findings,
    recent_completed_semantic_sites_from_findings,
    recent_completed_sites_from_findings,
)


SCOPE = {"source_hash": "frozen-source", "evaluation_protocol_hash": "dev-protocol"}
CONFIRMED = [
    {
        "file_path": "fedot/core/data/merge.py",
        "line": 12,
        "mechanism": "parent rows are joined by position",
        "proposed_change": "align rows by their unique index",
        "history_kind": "confirmed_defect",
    }
]


def _finding() -> dict:
    return {
        "record_type": "finding",
        "event": "finding",
        "run_id": "technical-run",
        "candidate_id": "proposal",
        "patch_hash": "patch",
        **SCOPE,
        "stage": "dev",
        "outcome": "correctness_keep",
        "lead": {
            key: value for key, value in CONFIRMED[0].items() if key != "history_kind"
        },
        "reproduction": {
            "status": "verified_bug",
            "stock": "failed_as_predicted",
            "patched": "resolved",
            "code": "assert merge_preserves_row_ids()",
        },
        "tests": {"status": "passed", "exit_code": 0, "gate_passed": True},
        "dev": {
            "reason": "regression",
            "target_delta": -0.1,
            "regression_deltas": {"dev-task": -0.1},
            "patched": {},
        },
        "edits": [
            {
                "file_path": "fedot/core/data/merge.py",
                "old_code": "join_by_position()",
                "new_code": "join_by_index()",
            }
        ],
    }


def _write(path: Path, rows: list) -> None:
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")


def _feedback(path: Path, **scope) -> str:
    return patch_feedback_from_findings(path, patch_hash="patch", **(SCOPE | scope))


@pytest.mark.parametrize("outcome", ["final_keep", "final_drop", "semantic_duplicate"])
def test_final_rejudge_cannot_replace_dev_feedback_or_confirmed_defect(
    tmp_path, outcome
):
    path = tmp_path / "findings.jsonl"
    finding = _finding()
    _write(path, [finding])
    original_feedback = _feedback(path)
    assert "reason=regression" in original_feedback
    assert confirmed_hypotheses_from_findings(path) == CONFIRMED

    # Even a FINAL row carrying copied technical fields and plausible metadata
    # cannot introduce, replace or withdraw model context.
    final = copy.deepcopy(finding)
    final.update(record_type="rejudge", event="final_outcome", outcome=outcome)
    final["dev"] = {
        "reason": "SECRET_FINAL_REASON",
        "target_delta": 9876,
        "regression_deltas": {"SECRET_FINAL_DATASET": 1234},
    }
    final["edits"][0]["new_code"] = "SECRET_FINAL_EDIT"
    final["lead"]["mechanism"] = "SECRET_FINAL_MECHANISM"
    final["feedback"] = "SECRET_FINAL_FEEDBACK"
    for rows in ([finding, final], [final, finding], [final, finding, final]):
        _write(path, rows)
        assert _feedback(path) == original_feedback
        assert confirmed_hypotheses_from_findings(path) == CONFIRMED


def test_legacy_rejudge_without_final_event_cannot_supply_technical_context(tmp_path):
    path = tmp_path / "findings.jsonl"
    correction = _finding()
    correction.update(record_type="rejudge", event="rejudge")
    _write(path, [correction])

    assert _feedback(path) == ""
    assert confirmed_hypotheses_from_findings(path) == []


@pytest.mark.parametrize(
    "final_marker",
    [
        {"event": "final_outcome"},
        {"stage": "final"},
        {"dev": {"stage": "final", "reason": "SECRET_FINAL_REASON"}},
    ],
)
def test_final_finding_is_not_a_technical_source(tmp_path, final_marker):
    path = tmp_path / "findings.jsonl"
    final = _finding() | final_marker
    _write(path, [final])

    assert _feedback(path) == ""
    assert confirmed_hypotheses_from_findings(path) == []


@pytest.mark.parametrize(
    "outcome",
    [
        "rejected",
        "quality_keep_dev",
        "confirmed_fix_metric_neutral",
        "final_drop",
    ],
)
def test_technical_confirmation_does_not_depend_on_selection_outcome(tmp_path, outcome):
    path = tmp_path / "findings.jsonl"
    _write(path, [_finding() | {"outcome": outcome}])

    assert confirmed_hypotheses_from_findings(path) == CONFIRMED


@pytest.mark.parametrize(
    "outcome",
    [
        "correctness_keep",
        "final_keep",
        "confirmed_fix_metric_neutral",
        "functional_recovery",
        "maintenance_keep",
        "confirmed_small_metric_keep",
    ],
)
def test_success_label_without_reproduced_defect_is_not_confirmation(tmp_path, outcome):
    path = tmp_path / "findings.jsonl"
    finding = _finding() | {"outcome": outcome}
    finding.pop("reproduction")
    _write(path, [finding])

    assert confirmed_hypotheses_from_findings(path) == []


@pytest.mark.parametrize(
    "reproduction",
    [
        {},
        None,
        [],
        {"stock": "failed_as_predicted", "patched": "still_fails"},
        {"stock": "not_reproduced", "patched": "resolved"},
        {
            "status": "inconclusive",
            "stock": "failed_as_predicted",
            "patched": "resolved",
        },
        {"status": [], "stock": "failed_as_predicted", "patched": "resolved"},
    ],
)
def test_incomplete_reproduction_cannot_confirm_a_defect(tmp_path, reproduction):
    path = tmp_path / "findings.jsonl"
    _write(path, [_finding() | {"reproduction": reproduction}])

    assert confirmed_hypotheses_from_findings(path) == []


@pytest.mark.parametrize(
    "tests",
    [
        {},
        None,
        [],
        {"gate_passed": True},
        {"status": "passed", "exit_code": 0},
        {"status": "passed", "exit_code": 0, "gate_passed": False},
        {"status": "passed", "exit_code": 0, "gate_passed": "true"},
        {"status": [], "gate_passed": True},
        {"status": "passed", "exit_code": [], "gate_passed": True},
        {"status": "passed", "exit_code": 1, "gate_passed": True},
        {"status": "test_failures", "exit_code": 2, "gate_passed": True},
        {"status": "timeout", "gate_passed": True},
        {"status": "infrastructure_error", "gate_passed": True},
        {"status": "passed", "exit_code": 0, "gate_passed": True, "completed": False},
        {"baseline_status": "timeout", "patched_status": "passed", "gate_passed": True},
        {"baseline_status": [], "patched_status": "passed", "gate_passed": True},
        {
            "baseline_status": "passed",
            "patched_status": "test_failures",
            "gate_passed": True,
            "baseline_failed_nodes": [],
            "patched_failed_nodes": ["test_new_failure"],
        },
        {
            "baseline_status": "passed",
            "patched_status": "passed",
            "gate_passed": True,
            "baseline_failed_nodes": [],
            "patched_failed_nodes": ["test_new_failure"],
        },
    ],
)
def test_unfinished_or_noncomparable_tests_cannot_confirm_a_defect(tmp_path, tests):
    path = tmp_path / "findings.jsonl"
    _write(path, [_finding() | {"tests": tests}])

    assert confirmed_hypotheses_from_findings(path) == []


def test_legacy_completed_comparison_with_common_baseline_failure_is_confirmed(
    tmp_path,
):
    path = tmp_path / "findings.jsonl"
    finding = _finding() | {
        "outcome": "confirmed_fix_metric_neutral",
        "tests": {
            "baseline_status": "test_failures",
            "patched_status": "test_failures",
            "baseline_failed_nodes": ["test_known_failure"],
            "patched_failed_nodes": ["test_known_failure"],
            "gate_passed": True,
        },
    }
    _write(path, [finding])

    assert confirmed_hypotheses_from_findings(path) == CONFIRMED


@pytest.mark.parametrize(
    "changed",
    [
        {"source_hash": "other-source"},
        {"evaluation_protocol_hash": "other-protocol"},
        {"patch_hash": "other-patch"},
    ],
)
def test_feedback_requires_matching_source_protocol_and_patch(tmp_path, changed):
    path = tmp_path / "findings.jsonl"
    finding = _finding()
    _write(path, [finding])
    original = _feedback(path)
    incompatible = copy.deepcopy(finding) | changed
    incompatible["dev"]["reason"] = "INCOMPATIBLE_REASON"
    _write(path, [finding, incompatible])
    assert _feedback(path) == original
    _write(path, [incompatible])
    assert _feedback(path) == ""


def test_final_edit_cannot_fill_missing_edits_in_safe_dev_feedback(tmp_path):
    path = tmp_path / "findings.jsonl"
    finding = _finding()
    finding.pop("edits")
    final = _finding() | {"record_type": "rejudge", "event": "final_outcome"}
    final["edits"][0]["new_code"] = "SECRET_FINAL_EDIT"
    _write(path, [final, finding])

    assert "SECRET_FINAL_EDIT" not in _feedback(path)
    assert "reason=regression" in _feedback(path)


@pytest.mark.parametrize(
    "outcome", ["final_keep", "final_drop", "SECRET_FINAL_VERDICT"]
)
def test_feedback_does_not_echo_selection_labels_from_technical_finding(
    tmp_path, outcome
):
    path = tmp_path / "findings.jsonl"
    _write(path, [_finding() | {"outcome": outcome}])

    feedback = _feedback(path)
    assert outcome not in feedback
    assert "reason=regression" in feedback
    assert "dev-task" in feedback
    assert "join_by_index()" in feedback


def test_probe_only_feedback_survives_final_and_retains_repair_advice(tmp_path):
    path = tmp_path / "findings.jsonl"
    finding = _finding() | {
        "behavior_probe": {"status": "invalid", "code": "print(1)"},
        "dev": {
            "reason": "behavior_probe_invalid",
            "patched": None,
            "target_delta": None,
        },
    }
    _write(path, [finding])
    original = _feedback(path)
    final = _finding() | {
        "record_type": "rejudge",
        "event": "final_outcome",
        "outcome": "final_drop",
    }
    _write(path, [finding, final])

    assert _feedback(path) == original
    assert "before metric evaluation" in original
    assert "keep these source edits" in original


def test_nonobject_and_damaged_records_do_not_break_feedback_projection(tmp_path):
    path = tmp_path / "findings.jsonl"
    _write(path, [_finding(), [], None, "damaged"])
    with path.open("a", encoding="utf-8") as stream:
        stream.write("invalid json\n")

    assert "reason=regression" in _feedback(path)
    assert confirmed_hypotheses_from_findings(path) == CONFIRMED


@pytest.mark.parametrize(
    ("projection", "expected", "empty"),
    [
        (
            recent_completed_hypotheses_from_findings,
            [
                {
                    "file_path": "fedot/core/data/merge.py",
                    "line": 12,
                    "mechanism": "parent rows are joined by position",
                    "proposed_change": "align rows by their unique index",
                }
            ],
            [],
        ),
        (
            recent_completed_sites_from_findings,
            {("fedot/core/data/merge.py", 12)},
            set(),
        ),
        (
            recent_completed_semantic_sites_from_findings,
            {"fedot/core/data/merge.py:12"},
            set(),
        ),
    ],
)
@pytest.mark.parametrize(
    "final_marker",
    [
        {"event": "final_outcome"},
        {"stage": "final"},
        {"dev": {"stage": "final"}},
        {"record_type": "rejudge", "event": "final_outcome"},
    ],
)
def test_final_finding_cannot_enter_scout_history_or_cooldown(
    tmp_path, projection, expected, empty, final_marker
):
    path = tmp_path / "findings.jsonl"
    start = {
        "record_type": "run",
        "event": "run_start",
        "run_number": 1,
        "run_id": "technical-run",
        "source_hash": SCOPE["source_hash"],
        "campaign_config": {
            "evaluation_protocol_hash": SCOPE["evaluation_protocol_hash"]
        },
    }
    end = {
        "record_type": "run",
        "event": "run_end",
        "run_id": "technical-run",
        "immutable_source": True,
    }
    finding = _finding()
    final = _finding() | final_marker
    final["lead"] = {
        "file_path": "SECRET_FINAL_LOCATION.py",
        "line": 999,
        "mechanism": "SECRET_FINAL_MECHANISM",
        "proposed_change": "SECRET_FINAL_CHANGE",
        "evidence": ["catalog semantic site: SECRET_FINAL_SEMANTIC_SITE"],
    }

    _write(path, [start, final, end])
    assert projection(path, **SCOPE) == empty
    for rows in ([finding, final], [final, finding], [final, finding, final]):
        _write(path, [start, *rows, end])
        assert projection(path, **SCOPE) == expected
