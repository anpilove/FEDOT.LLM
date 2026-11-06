"""Checked research evidence and the explicit model-facing DEV projection."""

from .protocol import DevEvidence


def project_dev_evidence(evidence: DevEvidence) -> dict:
    """Project typed DEV evidence without exposing physical artifacts or logs."""
    if not isinstance(evidence, DevEvidence):
        raise ValueError("model projection requires typed DEV evidence")

    def side(receipt):
        return {
            "metric": receipt.metric,
            "metric_valid": receipt.metric_valid,
            "status": receipt.status,
            "search_ran": receipt.search_ran,
            "was_tuned": receipt.was_tuned,
            "worker_seconds": receipt.worker_seconds,
            "queue_seconds": receipt.queue_seconds,
        }

    def location(receipt):
        identity = receipt.identity
        return {
            "dataset_id": identity.dataset_id,
            "group_id": identity.group_id,
            "seed": identity.seed,
            "problem": receipt.problem,
            "metric_name": receipt.metric_name,
        }

    return {
        "study_id": evidence.study_id,
        "proposal_id": evidence.proposal_id,
        "protocol_hash": evidence.protocol_hash,
        "revision_id": evidence.active_revision_id,
        "memory_digest": evidence.memory_digest,
        "train_profile": [
            {
                name: getattr(profile, name)
                for name in (
                    "dataset_id",
                    "n_train",
                    "n_features",
                    "n_classes",
                    "missing_fraction",
                    "categorical_features",
                    "constant_features",
                    "forecast_horizon",
                )
            }
            for profile in evidence.train_profile
        ],
        "baseline_results": [location(r) | side(r) for r in evidence.baseline_results],
        "observations": [
            location(pair.stock)
            | {
                "stock": side(pair.stock),
                "patch": side(pair.patch),
                "delta": pair.patch.metric - pair.stock.metric
                if pair.stock.metric_valid
                and pair.patch.metric_valid
                and pair.stock.metric is not None
                and pair.patch.metric is not None
                else None,
            }
            for pair in evidence.observations
        ],
    }
