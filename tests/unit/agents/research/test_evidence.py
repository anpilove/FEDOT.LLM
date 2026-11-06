import pytest

from fedotllm.agents.evolve.research.protocol import Receipt


def test_receipt_requires_explicit_metric_valid(identity_factory, tmp_path):
    fields = dict(
        identity=identity_factory(),
        result_path=tmp_path / "result.json",
        result_sha256="a" * 64,
        worker_log_path=tmp_path / "worker.log",
        worker_log_sha256="b" * 64,
        metric=0.7,
        problem="classification",
        metric_name="roc_auc",
        search_ran=True,
        was_tuned=True,
        worker_seconds=5,
        queue_seconds=0,
    )
    with pytest.raises(TypeError):
        Receipt(**fields)


@pytest.mark.parametrize("value", [None, 0, 1, "true"])
def test_receipt_rejects_non_boolean_metric_valid(identity_factory, tmp_path, value):
    with pytest.raises(ValueError, match="metric_valid"):
        Receipt(
            identity=identity_factory(),
            result_path=tmp_path / "result.json",
            result_sha256="a" * 64,
            worker_log_path=tmp_path / "worker.log",
            worker_log_sha256="b" * 64,
            metric=0.7,
            metric_valid=value,
            problem="classification",
            metric_name="roc_auc",
            search_ran=True,
            was_tuned=True,
            worker_seconds=5,
            queue_seconds=0,
        )


def test_receipt_requires_metric_units(identity_factory, tmp_path):
    with pytest.raises(TypeError):
        Receipt(
            identity=identity_factory(),
            result_path=tmp_path / "result",
            result_sha256="a" * 64,
            worker_log_path=tmp_path / "log",
            worker_log_sha256="b" * 64,
            metric=0.7,
            metric_valid=True,
            search_ran=True,
            was_tuned=True,
            worker_seconds=1,
            queue_seconds=0,
        )


def test_model_projection_excludes_artifact_paths_and_includes_metric_units(
    identity_factory, tmp_path
):
    from fedotllm.agents.evolve.research.evidence import project_dev_evidence
    from fedotllm.agents.evolve.research.protocol import DevEvidence, PairedObservation

    def receipt(side, metric):
        return Receipt(
            identity=identity_factory(side=side),
            result_path=tmp_path / "secret-result",
            result_sha256="a" * 64,
            worker_log_path=tmp_path / "secret-log",
            worker_log_sha256="b" * 64,
            metric=metric,
            metric_valid=True,
            problem="classification",
            metric_name="roc_auc",
            search_ran=True,
            was_tuned=True,
            worker_seconds=10,
            queue_seconds=2,
        )

    stock, patch = receipt("stock", 0.7), receipt("patch", 0.8)
    evidence = DevEvidence(
        study_id=stock.identity.study_id,
        proposal_id="p1",
        protocol_hash=stock.identity.protocol_hash,
        train_profile=(),
        baseline_results=(),
        active_revision_id="r1",
        observations=(PairedObservation(stock, patch),),
        memory_digest="c" * 64,
    )
    result = project_dev_evidence(evidence)
    assert str(tmp_path) not in str(result)
    assert result["observations"][0]["metric_name"] == "roc_auc"
    assert result["observations"][0]["stock"]["metric"] == 0.7
    assert result["observations"][0]["patch"]["metric"] == 0.8


def test_pair_rejects_different_metric_units(identity_factory, tmp_path):
    from dataclasses import replace
    from fedotllm.agents.evolve.research.protocol import PairedObservation

    stock = Receipt(
        identity=identity_factory(),
        result_path=tmp_path / "result",
        result_sha256="a" * 64,
        worker_log_path=tmp_path / "log",
        worker_log_sha256="b" * 64,
        metric=0.7,
        metric_valid=True,
        problem="classification",
        metric_name="roc_auc",
        search_ran=True,
        was_tuned=True,
        worker_seconds=1,
        queue_seconds=0,
    )
    patch = replace(stock, identity=identity_factory(side="patch"), metric_name="rmse")
    with pytest.raises(ValueError, match="metric"):
        PairedObservation(stock, patch)
