"""Pure statistical calculations for the research protocol."""

import math
from fractions import Fraction

from .protocol import AnalysisPolicy, Assessment


def tail_pvalue(n: int, successes: int) -> float:
    """Exact upper binomial tail for fair, independent binary trials."""
    if (
        type(n) is not int
        or type(successes) is not int
        or n <= 0
        or not 0 <= successes <= n
    ):
        raise ValueError("invalid sign-test counts")
    return sum(math.comb(n, k) for k in range(successes, n + 1)) / (2**n)


def _finite_number(value):
    if type(value) is int:
        return True
    return type(value) is float and math.isfinite(value)


def _finite_assessment_number(value):
    if not _finite_number(value):
        return False
    if type(value) is int:
        try:
            return math.isfinite(float(value))
        except OverflowError:
            return False
    return True


def _as_fraction(value):
    if type(value) is int:
        return Fraction(value)
    if type(value) is float and math.isfinite(value):
        return Fraction.from_float(value)
    raise ValueError("hard loss comparison requires finite numeric values")


def assess_effects(
    policy: AnalysisPolicy, group_deltas: tuple[float, ...], *, guards_cleared: bool
) -> Assessment:
    """Assess independent group effects using the frozen v1 policy."""
    if not isinstance(policy, AnalysisPolicy):
        raise TypeError("policy must be an AnalysisPolicy")
    if type(guards_cleared) is not bool:
        raise TypeError("guards_cleared must be a bool")
    deltas = tuple(group_deltas)
    if not deltas or any(not _finite_assessment_number(value) for value in deltas):
        return Assessment(
            signal="invalid",
            guards_cleared=guards_cleared,
            reason="empty or nonfinite group deltas",
        )

    n = len(deltas)
    gain = tail_pvalue(n, sum(d > policy.gain_margin + policy.tol for d in deltas))
    harm = tail_pvalue(
        n, sum(d < -policy.equivalence_margin - policy.tol for d in deltas)
    )
    lower = tail_pvalue(
        n, sum(d > -policy.equivalence_margin + policy.tol for d in deltas)
    )
    upper = tail_pvalue(
        n, sum(d < policy.equivalence_margin - policy.tol for d in deltas)
    )
    if harm <= policy.test_alpha:
        signal = "harm"
    elif guards_cleared and gain <= policy.test_alpha:
        signal = "gain"
    elif guards_cleared and lower <= policy.test_alpha and upper <= policy.test_alpha:
        signal = "equivalent"
    else:
        signal = "inconclusive"
    return Assessment(
        signal=signal,
        group_deltas=deltas,
        gain_pvalue=gain,
        harm_pvalue=harm,
        equiv_lower_pvalue=lower,
        equiv_upper_pvalue=upper,
        guards_cleared=guards_cleared,
    )


def _exceeds_loss(delta, limit, stock, patch):
    # Preserve integer endpoints exactly; large integer losses need not fit in
    # a float for this guard comparison to be exact.
    if not all(_finite_number(value) for value in (limit, stock, patch)):
        return True
    if type(delta) not in (int, float) or (type(delta) is float and math.isnan(delta)):
        return True
    if delta >= 0:
        return False
    exact_loss = abs(_as_fraction(patch) - _as_fraction(stock))
    return exact_loss > _as_fraction(limit)


def paired_effect(protocol, binding, stock, patch, *, reverse=False):
    delta = patch - stock
    if reverse == binding.descriptor.higher_is_better:
        delta = -delta
    limit = protocol.policy.max_pair_loss
    if binding.purpose == "guard":
        limit = next(
            rule.max_loss
            for rule in protocol.policy.guards
            if (rule.problem, rule.metric)
            == (binding.descriptor.problem, binding.descriptor.metric)
        )
    return delta, limit, _exceeds_loss(delta, limit, stock, patch)


class _InvalidMeasurement(ValueError):
    """All planned identities were present but a metric was unusable."""


def measurement_issue(protocol, receipt, *, matched_stock=None):
    if receipt.status != "ok":
        if receipt.failure_kind in {
            "watchdog_timeout",
            "worker_signal",
            "worker_exit",
            "worker_memory_error",
            "storage_error",
            "fedot_dependency_missing",
        }:
            return "infrastructure_failure"
        if (
            receipt.identity.side == "patch"
            and receipt.identity.revision_id != "r0"
            and matched_stock is not None
            and measurement_issue(protocol, matched_stock) is None
            and receipt.failure_kind
            in {
                "fedot_import_error",
                "fedot_fit_error",
                "scoring_error",
                "fedot_profile_incompatible",
            }
        ):
            return "implementation_failure"
        return "invalid_measurement"
    if not receipt.metric_valid or not _finite_number(receipt.metric):
        return "invalid_measurement"
    if protocol.profile.require_search_ran and not receipt.search_ran:
        return "search_not_attested"
    if protocol.profile.with_tuning and not receipt.was_tuned:
        return "tuning_not_attested"
    if receipt.metric_name == "roc_auc" and not 0 <= receipt.metric <= 1:
        return "metric_out_of_range"
    if receipt.metric_name in {"rmse", "mae"} and receipt.metric < 0:
        return "metric_out_of_range"
    return None


def primary_native_execution_observed(protocol, observations, *, targets=None):
    primary = {
        binding.dataset_id
        for binding in protocol.datasets
        if binding.purpose == "primary"
    }
    hits = {
        (line.file_path, line.line)
        for row in observations
        if row.patch.identity.dataset_id in primary
        and measurement_issue(protocol, row.patch) is None
        for line in row.patch.native_trace or ()
        if line.hits
    }
    if targets is None:
        return bool(hits)
    return (
        bool(targets)
        and {(target.file_path, target.line) for target in targets} <= hits
    )


def _matrix(protocol, observations, *, reverse=False):
    """Validate one complete role/revision matrix and derive group effects."""
    import hashlib
    from .protocol import PairedObservation, StudyProtocol

    if not isinstance(protocol, StudyProtocol) or not observations:
        raise ValueError("empty or invalid matrix")
    if any(not isinstance(row, PairedObservation) for row in observations):
        raise ValueError("matrix requires paired observations")
    first = observations[0].stock.identity
    role, revision = first.role, first.revision_id
    if role == "calibration":
        if revision != "r0":
            raise ValueError("calibration requires stock control")
    elif not protocol.accepts_revision(revision):
        raise ValueError("matrix requires an applied revision")
    bindings = {b.dataset_id: b for b in protocol.datasets if b.role == role}
    expected = {(key, seed) for key in bindings for seed in protocol.seeds}
    seen = set()
    deltas = {}
    guards_cleared = True
    revision_identity = None
    invalid = set()
    for row in observations:
        identity = row.stock.identity
        binding = bindings.get(identity.dataset_id)
        key = (identity.dataset_id, identity.seed)
        if binding is None or key not in expected or key in seen:
            raise ValueError("missing, duplicate or foreign matrix cell")
        seen.add(key)
        if (
            identity.study_id != protocol.study_id
            or identity.protocol_hash != protocol.hash
            or identity.role != role
            or identity.revision_id != revision
            or identity.group_id != binding.group_id
            or identity.split_digest != binding.split_digest
            or identity.source_hash != protocol.source_hash
            or identity.environment_hash != protocol.environment_hash
            or identity.profile_hash != protocol.profile.hash
            or identity.stage != role
            or identity.fidelity != ("smoke" if protocol.profile.is_smoke else "full")
        ):
            raise ValueError("foreign matrix identity")
        signature = (
            identity.proposal_id,
            identity.patch_hash,
            row.patch.identity.checkout_hash,
        )
        if revision_identity is None:
            revision_identity = signature
        if (
            signature != revision_identity
            or row.stock.identity.checkout_hash != protocol.source_hash
        ):
            raise ValueError("inconsistent revision identity")
        if role == "calibration":
            control_hash = hashlib.sha256(
                ("stock-control:" + protocol.source_hash).encode()
            ).hexdigest()
            if (
                identity.proposal_id is not None
                or identity.patch_hash != control_hash
                or row.patch.identity.checkout_hash != protocol.source_hash
            ):
                raise ValueError("invalid stock-control identity")
        elif not identity.proposal_id:
            raise ValueError("applied revision requires proposal")
        if any(
            (r.problem, r.metric_name)
            != (binding.descriptor.problem, binding.descriptor.metric)
            for r in (row.stock, row.patch)
        ):
            raise ValueError("foreign matrix metric")
        issues = {
            measurement_issue(protocol, row.stock),
            measurement_issue(protocol, row.patch, matched_stock=row.stock),
        }
        issues.discard(None)
        if issues:
            invalid.update(issues)
            continue
        delta, _, loss = paired_effect(
            protocol, binding, row.stock.metric, row.patch.metric, reverse=reverse
        )
        if binding.purpose == "primary":
            deltas.setdefault(binding.group_id, []).append(delta)
        guards_cleared = guards_cleared and not loss
    if seen != expected:
        raise ValueError("incomplete matrix")
    if invalid:
        raise _InvalidMeasurement(", ".join(sorted(invalid)))
    if not deltas:
        raise ValueError("matrix has no primary groups")
    return tuple(
        math.fsum(deltas[group]) / len(deltas[group]) for group in sorted(deltas)
    ), guards_cleared


def assess_batch(protocol, observations):
    try:
        deltas, guards = _matrix(protocol, observations)
    except _InvalidMeasurement as error:
        if protocol.schema_version >= 2:
            return Assessment(signal="invalid", reason=str(error))
        return Assessment(signal="invalid", reason="invalid or incomplete matrix")
    except (OverflowError, ValueError, TypeError):
        return Assessment(signal="invalid", reason="invalid or incomplete matrix")
    return assess_effects(protocol.policy, deltas, guards_cleared=guards)


def calibrate_null(protocol, observations):
    from .protocol import CalibrationReceipt, PairedObservation, canonical_digest

    if (
        not observations
        or not isinstance(observations[0], PairedObservation)
        or observations[0].stock.identity.role != "calibration"
    ):
        raise ValueError("calibration requires calibration observations")
    forward_deltas, forward_guards = _matrix(protocol, observations)
    reverse_deltas, reverse_guards = _matrix(protocol, observations, reverse=True)
    forward = assess_effects(
        protocol.policy, forward_deltas, guards_cleared=forward_guards
    )
    reverse = assess_effects(
        protocol.policy, reverse_deltas, guards_cleared=reverse_guards
    )
    if forward.signal != "equivalent" or reverse.signal != "equivalent":
        raise ValueError("calibration requires equivalence in both directions")
    rows = sorted((row.stock.hash, row.patch.hash) for row in observations)
    return CalibrationReceipt(
        study_id=protocol.study_id,
        protocol_hash=protocol.hash,
        profile_hash=protocol.profile.hash,
        policy_hash=protocol.policy.hash,
        observations_digest=canonical_digest({"pairs": rows}),
        forward=forward,
        reverse=reverse,
    )


def rank_revisions(protocol, observations, *, role, eligible_revisions=None):
    """Apply the same complete-matrix scoring rule to DEV and selection."""
    by_revision = {}
    for row in observations:
        if not hasattr(row, "stock"):
            return ()
        identity = row.stock.identity
        if identity.role != role or not protocol.accepts_revision(identity.revision_id):
            return ()
        by_revision.setdefault(identity.revision_id, []).append(row)
    scores = []
    for revision, rows in by_revision.items():
        try:
            deltas, guards = _matrix(protocol, rows)
        except _InvalidMeasurement:
            if protocol.schema_version >= 2:
                continue
            return ()
        except (OverflowError, ValueError, TypeError):
            return ()
        if guards and (eligible_revisions is None or revision in eligible_revisions):
            scores.append((revision, math.fsum(deltas) / len(deltas)))
    return tuple(key for key, _ in sorted(scores, key=lambda item: (-item[1], item[0])))


def select_revision(protocol, observations, *, eligible_revisions=None):
    ranked = rank_revisions(
        protocol, observations, role="selection", eligible_revisions=eligible_revisions
    )
    return ranked[0] if ranked else None


def confirm_revision(protocol, frozen, calibration, observations):
    """Decide from fresh store-checked proof; typed records are not self-authenticating."""
    from .protocol import (
        CalibrationReceipt,
        FrozenRevision,
        ResearchDecision,
        canonical_digest,
    )

    def decision(status, reason="", proof_digest=None):
        return ResearchDecision(
            status=status,
            mode=protocol.mode,
            study_id=protocol.study_id,
            protocol_hash=protocol.hash,
            revision_id=frozen.revision.revision_id
            if isinstance(frozen, FrozenRevision)
            else None,
            reason=reason,
            proof_digest=proof_digest,
            work_kind=protocol.work_kind,
        )

    if not isinstance(frozen, FrozenRevision) or not isinstance(
        calibration, CalibrationReceipt
    ):
        return decision("not_evaluated", "missing frozen revision or calibration")
    revision = frozen.revision
    if (
        revision.study_id != protocol.study_id
        or revision.protocol_hash != protocol.hash
        or revision.source_hash != protocol.source_hash
        or revision.kind != "patch"
        or calibration.study_id != protocol.study_id
        or calibration.protocol_hash != protocol.hash
        or calibration.profile_hash != protocol.profile.hash
        or calibration.policy_hash != protocol.policy.hash
    ):
        return decision("not_evaluated", "foreign protocol, revision or calibration")
    calibration_groups = {
        b.group_id
        for b in protocol.datasets
        if b.role == "calibration" and b.purpose == "primary"
    }
    if not calibration_groups or len(calibration.forward.group_deltas) != len(
        calibration_groups
    ):
        return decision("not_evaluated", "calibration group count mismatch")
    for result in (calibration.forward, calibration.reverse):
        if (
            result.signal != "equivalent"
            or not result.guards_cleared
            or assess_effects(protocol.policy, result.group_deltas, guards_cleared=True)
            != result
        ):
            return decision("not_evaluated", "invalid calibration assessment")
    if calibration.reverse.group_deltas != tuple(
        -d for d in calibration.forward.group_deltas
    ):
        return decision("not_evaluated", "calibration directions disagree")
    try:
        deltas, guards = _matrix(protocol, observations)
        for row in observations:
            identity = row.stock.identity
            if (
                identity.role != "final"
                or identity.revision_id != revision.revision_id
                or identity.proposal_id != revision.proposal_id
                or identity.patch_hash != revision.patch_hash
                or row.patch.identity.checkout_hash != revision.checkout_hash
                or any(
                    side.exposure_token != frozen.exposure_token
                    for side in (row.stock, row.patch)
                )
            ):
                raise ValueError("FINAL evidence does not match frozen exposure")
    except _InvalidMeasurement as error:
        if protocol.schema_version >= 2:
            return decision("not_evaluated", str(error))
        return decision("not_evaluated", "invalid or incomplete FINAL evidence")
    except (OverflowError, ValueError, TypeError):
        return decision("not_evaluated", "invalid or incomplete FINAL evidence")
    assessment = assess_effects(protocol.policy, deltas, guards_cleared=guards)
    proof = canonical_digest(
        {
            "protocol_hash": protocol.hash,
            "frozen_hash": frozen.hash,
            "calibration_hash": calibration.hash,
            "pairs": sorted((row.stock.hash, row.patch.hash) for row in observations),
        }
    )
    status = {
        "harm": "regressed",
        "equivalent": "no_effect",
        "inconclusive": "inconclusive",
        "invalid": "not_evaluated",
    }.get(assessment.signal)
    if protocol.schema_version >= 2 and not guards:
        return decision("regressed", "a pair exceeded its approved loss limit", proof)
    if assessment.signal == "gain":
        if (
            protocol.can_confirm
            and protocol.schema_version >= 2
            and not primary_native_execution_observed(
                protocol, observations, targets=frozen.mechanism_targets or ()
            )
        ):
            return decision(
                "inconclusive",
                "declared mechanism targets were not all observed on FINAL primary datasets",
                proof,
            )
        status = "confirmed" if protocol.can_confirm else "inconclusive"
        if status == "confirmed" and protocol.work_kind == "fix":
            status = "confirmed_fix"
    return decision(status, proof_digest=proof)
