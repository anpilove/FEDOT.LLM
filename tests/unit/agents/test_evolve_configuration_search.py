"""Generic configuration exploration must stay within its measured DEV scope."""

import json
from dataclasses import asdict

import pytest

from fedotllm.agents.evolve.commands import configuration_search as search
from fedotllm.agents.evolve.types import ScoreResult, TestResult as FedotTestResult


@pytest.mark.parametrize(
    "parameter,expected",
    [
        ("reg_lambda", [2.0, 10.0]),
        ("learning_rate", [0.15, 0.6]),
        ("max_depth", [4]),
    ],
)
def test_xgboost_unset_defaults_use_underlying_estimator_baseline(parameter, expected):
    stock = {
        "task": ScoreResult(
            "task",
            "ok",
            0.8,
            dataflow=(
                {
                    "operation": "xgboost",
                    "params": {parameter: None},
                    "supported_parameters": [parameter],
                    "estimator_defaults": {parameter: None},
                },
            ),
        )
    }
    variants = search.propose_parameter_variants({"task": ("xgboost",)}, stock)
    assert [variant.value for variant in variants] == expected
    assert all(variant.current_value is None for variant in variants)


def test_estimator_fallbacks_do_not_override_explicit_or_other_model_defaults():
    assert [
        v
        for v, _ in search.generic_values(
            "learning_rate", 0.1, classification=True, operation="xgboost"
        )
    ] == [0.05, 0.2]
    assert [
        v
        for v, _ in search.generic_values(
            "max_depth", None, classification=True, operation="rf"
        )
    ] == [8]
    assert [
        v
        for v, _ in search.generic_values(
            "reg_lambda", None, classification=True, operation="lgbm"
        )
    ] == [0.01, 0.1]


def test_parameter_breadth_precedes_second_scales_and_history():
    first = search.ParameterVariant("rf", "min_samples_leaf", 2, 1, "generic")
    second = search.ParameterVariant("rf", "min_samples_leaf", 4, 1, "generic")
    split = search.ParameterVariant("rf", "min_samples_split", 4, 2, "generic")
    historical = search.ParameterVariant(
        "rf", "min_samples_leaf", 3, 1, "execution-guided refinement"
    )
    assert search.spread_first_parameter_values([historical, first, second, split]) == [
        first,
        split,
        second,
        historical,
    ]


def run_search(tmp_path, stock, **kwargs):
    return search.search_configuration_variants(
        tmp_path / "source",
        tmp_path / "workspace",
        run_id="test",
        source_hash="source",
        stock=stock,
        operation_hints={"lift": ("rf",), "protect": ("lgbm",)},
        problem_by_task={},
        lift_ids=("lift",),
        protect_ids=("protect",),
        baseline_tests=FedotTestResult("passed", 0),
        **kwargs,
    )


@pytest.mark.parametrize("status", ["missing", "timeout", "invalid", "crash"])
def test_unobserved_surface_is_infrastructure_not_empty_search(tmp_path, status):
    stock = {} if status == "missing" else {"lift": ScoreResult("lift", status, 0.0)}
    result = run_search(tmp_path, stock)
    assert result.decision.infrastructure_error
    assert result.decision.reason.startswith("configuration_stock_unmeasured")
    assert not result.trials


def test_measured_empty_surface_remains_empty_search(tmp_path):
    result = run_search(
        tmp_path, {task: ScoreResult(task, "ok", 0.8) for task in ("lift", "protect")}
    )
    assert not result.decision.infrastructure_error
    assert result.decision.reason == "no_configuration_keep"


def test_protect_only_operation_cannot_enter_variant_queue(tmp_path, monkeypatch):
    def flow(operation):
        return (
            {
                "operation": operation,
                "params": {"min_samples_leaf": 1},
                "supported_parameters": ["min_samples_leaf"],
            },
        )

    stock = {
        task: ScoreResult(task, "ok", 0.8, dataflow=flow(operation))
        for task, operation in (("lift", "rf"), ("protect", "lgbm"))
    }
    observed = []
    monkeypatch.setattr(
        search,
        "candidate_for_variant",
        lambda source, variant: observed.append(variant),
    )
    historical = search.ParameterVariant("lgbm", "min_samples_leaf", 4, 1, "generic")
    run_search(
        tmp_path,
        stock,
        prior_trials=[
            {
                "stage": "quick_dev",
                "variant": asdict(historical),
                "quick_decision": {
                    "target_delta": 0.005,
                    "reason": "target_delta below threshold",
                },
            }
        ],
    )
    assert observed
    assert {variant.operation for variant in observed} == {"rf"}


def test_live_near_miss_does_not_displace_untried_parameter(tmp_path, monkeypatch):
    from fedotllm.agents.evolve.evaluation import judge
    from fedotllm.agents.evolve.evaluation.compare import compare_pack

    monkeypatch.setattr(judge, "verdict", compare_pack)
    from fedotllm.agents.evolve.execution import checkout, patch

    first = search.ParameterVariant("rf", "min_samples_leaf", 4, 1, "generic")
    split = search.ParameterVariant("rf", "min_samples_split", 4, 2, "generic")
    monkeypatch.setattr(
        search, "propose_parameter_variants", lambda *a, **k: [first, split]
    )
    monkeypatch.setattr(
        checkout, "create_experiment_checkout", lambda *a, **k: tmp_path
    )
    monkeypatch.setattr(checkout, "discard_experiment_checkout", lambda *a, **k: None)
    monkeypatch.setattr(patch, "apply_patch", lambda *a, **k: True)
    from fedotllm.agents.evolve.types import PatchCandidate

    monkeypatch.setattr(
        search,
        "candidate_for_variant",
        lambda source, variant: PatchCandidate(
            candidate_id=variant.parameter + str(variant.value),
            file_path="defaults.json",
            old_code="old",
            new_code=json.dumps(asdict(variant)),
            rationale=variant.rationale,
        ),
    )
    monkeypatch.setattr(
        judge,
        "measure_patched",
        lambda task_ids, **kwargs: {
            task: ScoreResult(task, "ok", 0.805) for task in task_ids
        },
    )
    stock = {
        "lift": ScoreResult(
            "lift",
            "ok",
            0.8,
            dataflow=(
                {
                    "operation": "rf",
                    "params": {"min_samples_leaf": 1},
                },
            ),
        )
    }
    outcome = run_search(tmp_path, stock, max_trials=2)
    assert [row["variant"]["parameter"] for row in outcome.trials] == [
        "min_samples_leaf",
        "min_samples_split",
    ]


@pytest.mark.parametrize("second_score", [0.84, 0.81, None])
def test_best_dev_winner_and_infrastructure_cleanup(
    tmp_path, monkeypatch, second_score
):
    from fedotllm.agents.evolve.evaluation import judge
    from fedotllm.agents.evolve.controller import campaign
    from fedotllm.agents.evolve.execution.checkout import discard_experiment_checkout

    source = tmp_path / "source"
    defaults = source / search.DEFAULTS_FILE
    defaults.parent.mkdir(parents=True)
    defaults.write_text(json.dumps({"rf": {"n_jobs": 1}}, indent=2) + "\n")
    stock = {
        "rf": ScoreResult(
            "rf",
            "ok",
            0.8,
            dataflow=(
                {
                    "operation": "rf",
                    "params": {"min_samples_leaf": 1},
                },
            ),
        )
    }

    def measure(task_ids, *, checkout, **kwargs):
        value = json.loads((checkout / search.DEFAULTS_FILE).read_text())["rf"][
            "min_samples_leaf"
        ]
        score = 0.82 if value == 2 else second_score
        return {
            task: ScoreResult(
                task, "ok" if score is not None else "timeout", score or 0
            )
            for task in task_ids
        }

    monkeypatch.setattr(judge, "measure_patched", measure)
    monkeypatch.setattr(judge, "measure_stock", lambda task_ids, **kw: stock)
    monkeypatch.setattr(
        judge, "measure_fedot_tests", lambda *a, **kw: FedotTestResult("passed", 0)
    )
    monkeypatch.setattr(
        campaign, "compare_behavior_probe", lambda *a, **kw: {"status": "changed"}
    )
    workspace = tmp_path / "workspace"
    outcome = search.search_configuration_variants(
        source,
        workspace,
        run_id="best",
        source_hash="source",
        stock=stock,
        operation_hints={"rf": ("rf",)},
        problem_by_task={},
        lift_ids=("rf",),
        protect_ids=("rf",),
        baseline_tests=FedotTestResult("passed", 0),
        max_trials=2,
    )
    remaining = list((workspace / "experiments" / "best").glob("*"))
    if second_score is None:
        assert outcome.decision.infrastructure_error
        assert outcome.candidate is None
        assert not remaining
    else:
        assert outcome.decision.target_delta == pytest.approx(
            max(0.82, second_score) - 0.8
        )
        assert remaining == [outcome.experiment]
        assert len(outcome.trials) == 2
        discard_experiment_checkout(
            outcome.experiment, workspace=workspace, source=source
        )


def test_benchmark_patch_survives_cleanup_and_git_apply(tmp_path, monkeypatch):
    import subprocess
    from fedotllm.agents.evolve.benchmark import runner
    from fedotllm.agents.evolve.types import Decision

    source, experiment, workspace = (
        tmp_path / name for name in ("source", "experiment", "workspace")
    )
    for root in (source, experiment):
        path = root / search.DEFAULTS_FILE
        path.parent.mkdir(parents=True)
        path.write_text(
            json.dumps(
                {"rf": {"min_samples_leaf": 1 if root == source else 2}}, indent=2
            )
            + "\n"
        )
    workspace.mkdir()
    candidate = search.candidate_for_variant(
        source, search.ParameterVariant("rf", "min_samples_leaf", 2, 1, "generic")
    )
    monkeypatch.setattr(
        search,
        "search_configuration_variants",
        lambda *a, **kw: search.ConfigurationSearchOutcome(
            candidate=candidate,
            experiment=experiment,
            decision=Decision(True, "keep", 0.02),
            tests=FedotTestResult("passed", 0),
            behavior_probe={"status": "changed"},
            trials=[
                {
                    "candidate": candidate.candidate_id,
                    "stage": "dev_keep",
                    "variant": {"value": 2},
                    "quick_decision": {"keep": True},
                }
            ],
        ),
    )
    monkeypatch.setattr(runner, "measure_stock", lambda *a, **kw: {})
    monkeypatch.setattr(runner, "measure_patched", lambda *a, **kw: {})
    monkeypatch.setattr(
        runner, "measure_fedot_tests", lambda *a, **kw: FedotTestResult("passed", 0)
    )
    monkeypatch.setattr(
        runner, "verdict", lambda *a, **kw: Decision(True, "keep", 0.02)
    )
    import shutil

    monkeypatch.setattr(
        runner, "discard_experiment_checkout", lambda tree, **kw: shutil.rmtree(tree)
    )
    result = runner.benchmark_configuration_search(source, workspace)
    assert not experiment.exists()
    from pathlib import Path

    patch_path = Path(result["dev_candidate_patch"])
    assert patch_path.is_file()
    checked = subprocess.run(
        ["git", "apply", "--check", str(patch_path)],
        cwd=source,
        capture_output=True,
        text=True,
    )
    assert checked.returncode == 0, checked.stderr


def test_measured_bundle_is_deferred_but_not_discarded():
    leaf = search.ParameterVariant("rf", "min_samples_leaf", 2, 1, "generic")
    split = search.ParameterVariant("rf", "min_samples_split", 4, 2, "generic")
    bundle = search.ParameterBundle("rf", (leaf, split), "combined")
    fresh = search.ParameterVariant("rf", "max_depth", 8, None, "generic")
    history = [
        {"stage": "quick_dev", "variant": asdict(part)} for part in (leaf, split)
    ]
    assert search.spread_first_parameter_values([bundle, fresh], history) == [
        fresh,
        bundle,
    ]
    history[1]["stage"] = "dedup"
    assert search.spread_first_parameter_values([bundle, fresh], history) == [
        bundle,
        fresh,
    ]
