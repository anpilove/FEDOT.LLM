from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import math

import pytest

from fedotllm.agents.evolve.research.analysis import assess_effects, tail_pvalue


@pytest.mark.parametrize(
    "n,successes,expected", [(10, 9, 11 / 1024), (10, 8, 56 / 1024), (7, 7, 1 / 128)]
)
def test_exact_tail(n, successes, expected):
    assert tail_pvalue(n, successes) == expected


@pytest.mark.parametrize("n,successes", [(0, 0), (-1, 0), (10, -1), (10, 11)])
def test_tail_rejects_invalid_counts(n, successes):
    with pytest.raises(ValueError):
        tail_pvalue(n, successes)


@pytest.mark.parametrize(
    "deltas,signal",
    [
        ((0.02,) * 9 + (0.0,), "gain"),
        ((0.02,) * 8 + (0.0,) * 2, "inconclusive"),
        ((0.0,) * 10, "equivalent"),
        ((0.004,) * 10, "equivalent"),
        ((0.005,) * 10, "inconclusive"),
        ((0.009,) * 10, "inconclusive"),
        ((-0.01,) * 9 + (0.0,), "harm"),
    ],
)
def test_fixed_sample_assessment(policy, deltas, signal):
    assert assess_effects(policy, deltas, guards_cleared=True).signal == signal


def test_ties_stay_in_denominator(policy):
    result = assess_effects(policy, (0.02,) * 9 + (0.01,), guards_cleared=True)
    assert result.gain_pvalue == 11 / 1024
    assert result.group_deltas == (0.02,) * 9 + (0.01,)


def test_insufficient_power_and_multiplicity(policy):
    assert (
        assess_effects(policy, (0.02,) * 6, guards_cleared=True).signal
        == "inconclusive"
    )
    assert assess_effects(policy, (0.02,) * 7, guards_cleared=True).signal == "gain"
    assert (
        assess_effects(replace(policy, M=2), (0.02,) * 7, guards_cleared=True).signal
        == "inconclusive"
    )


@pytest.mark.parametrize(
    "deltas", [(), (float("nan"),), (float("inf"),), (float("-inf"),)]
)
def test_nonfinite_or_empty_is_invalid(policy, deltas):
    assert assess_effects(policy, deltas, guards_cleared=True).signal == "invalid"


def test_assess_effects_rejects_unrepresentable_integer_without_overflow(policy):
    assert assess_effects(policy, (10**400,), guards_cleared=True).signal == "invalid"


@pytest.mark.parametrize("deltas", [(0.02,) * 10, (0.0,) * 10])
def test_guards_block_gain_and_equivalence(policy, deltas):
    assert assess_effects(policy, deltas, guards_cleared=False).signal == "inconclusive"


def test_harm_is_reported_even_if_guards_fail(policy):
    assert assess_effects(policy, (-0.01,) * 10, guards_cleared=False).signal == "harm"


@pytest.mark.parametrize(
    "delta", [0.01, 0.01 + 1e-12, 0.005, 0.005 - 1e-12, -0.005, -0.005 + 1e-12]
)
def test_tolerance_boundaries_do_not_count_as_success(policy, delta):
    result = assess_effects(policy, (delta,) * 10, guards_cleared=True)
    if delta >= 0.01:
        assert result.gain_pvalue == 1.0
    elif delta > 0:
        assert result.equiv_upper_pvalue == 1.0
    else:
        assert result.equiv_lower_pvalue == 1.0


def test_parallel_assessments_preserve_immutable_inputs(policy):
    deltas = (0.02,) * 9 + (0.0,)
    original_policy = replace(policy)
    with ThreadPoolExecutor(max_workers=12) as pool:
        results = list(
            pool.map(
                lambda _: assess_effects(policy, deltas, guards_cleared=True),
                range(108),
            )
        )
    assert len(results) == 108
    assert all(
        result.signal == "gain" and result.group_deltas == deltas for result in results
    )
    assert policy == original_policy
    assert deltas == (0.02,) * 9 + (0.0,)


@pytest.fixture
def matrix_factory(protocol_file, identity_factory, tmp_path):
    from fedotllm.agents.evolve.research.protocol import (
        PairedObservation,
        Receipt,
        load_protocol,
    )
    import hashlib

    protocol = load_protocol(protocol_file)

    def make(role, revision="r1", delta=0.0):
        rows = []
        for binding in protocol.datasets:
            if binding.role != role:
                continue
            for seed in protocol.seeds:
                patch_hash = (
                    hashlib.sha256(
                        ("stock-control:" + protocol.source_hash).encode()
                    ).hexdigest()
                    if revision == "r0"
                    else "d" * 64
                )
                fields = dict(
                    binding=binding,
                    seed=seed,
                    revision_id=revision,
                    proposal_id=None if revision == "r0" else "p1",
                    patch_hash=patch_hash,
                    stage=role,
                )

                def side(name, metric):
                    identity = identity_factory(
                        side=name,
                        checkout_hash=(
                            protocol.source_hash
                            if name == "stock" or revision == "r0"
                            else "e" * 64
                        ),
                        **fields,
                    )
                    return Receipt(
                        identity=identity,
                        result_path=tmp_path / (name + "-result"),
                        result_sha256="f" * 64,
                        worker_log_path=tmp_path / (name + "-log"),
                        worker_log_sha256="f" * 64,
                        metric=metric,
                        search_ran=True,
                        was_tuned=True,
                        worker_seconds=1,
                        queue_seconds=0,
                        metric_valid=True,
                        problem="classification",
                        metric_name="roc_auc",
                    )

                rows.append(
                    PairedObservation(side("stock", 0.5), side("patch", 0.5 + delta))
                )
        return tuple(rows)

    return protocol, make


def test_matrix_averages_three_seeds_without_inflating_groups(matrix_factory):
    from fedotllm.agents.evolve.research.analysis import assess_batch

    protocol, make = matrix_factory
    rows = make("calibration", "r0")
    first = rows[0]
    rows = (replace(first, patch=replace(first.patch, metric=0.53)),) + rows[1:]
    assessment = assess_batch(protocol, rows)
    assert len(assessment.group_deltas) == 10
    assert assessment.group_deltas[0] == pytest.approx(0.01)
    assert assessment.group_deltas[1:] == (0.0,) * 9


@pytest.mark.parametrize(
    "mutation",
    [
        "missing",
        "duplicate",
        "seed",
        "profile",
        "source",
        "unit",
        "flag",
        "invalid",
        "range",
        "role",
        "revision",
    ],
)
def test_matrix_rejects_incomplete_or_foreign_rows(matrix_factory, mutation):
    from fedotllm.agents.evolve.research.analysis import assess_batch

    protocol, make = matrix_factory
    rows = list(make("calibration", "r0"))
    row = rows[0]
    if mutation == "missing":
        rows.pop()
    elif mutation == "duplicate":
        rows[-1] = row
    elif mutation in {"seed", "profile", "source", "role", "revision"}:
        updates = {
            "seed": {"seed": 99},
            "profile": {"profile_hash": "1" * 64},
            "source": {"source_hash": "1" * 64},
            "role": {"role": "dev"},
            "revision": {"revision_id": "r1"},
        }[mutation]
        rows[0] = replace(
            row,
            stock=replace(row.stock, identity=replace(row.stock.identity, **updates)),
            patch=replace(row.patch, identity=replace(row.patch.identity, **updates)),
        )
    else:
        updates = {
            "unit": {"metric_name": "accuracy"},
            "flag": {"search_ran": False},
            "invalid": {"metric_valid": False},
            "range": {"metric": 1.1},
        }[mutation]
        rows[0] = replace(
            row,
            stock=replace(row.stock, **updates),
            patch=replace(row.patch, **updates),
        )
    assert assess_batch(protocol, tuple(rows)).signal == "invalid"


def test_calibration_requires_both_equivalence_directions(matrix_factory):
    from fedotllm.agents.evolve.research.analysis import calibrate_null

    protocol, make = matrix_factory
    receipt = calibrate_null(protocol, make("calibration", "r0"))
    assert receipt.forward.signal == receipt.reverse.signal == "equivalent"
    assert receipt.protocol_hash == protocol.hash
    with pytest.raises(ValueError):
        calibrate_null(protocol, make("calibration", "r0", 0.02))
    with pytest.raises(ValueError):
        calibrate_null(protocol, make("calibration", "r1"))


def test_selection_chooses_best_complete_revision_and_breaks_ties(matrix_factory):
    from fedotllm.agents.evolve.research.analysis import select_revision

    protocol, make = matrix_factory
    r1, r2 = make("selection", "r1", 0.01), make("selection", "r2", 0.02)
    assert select_revision(protocol, r1 + r2) == "r2"
    assert select_revision(protocol, r1 + make("selection", "r2", 0.01)) == "r1"
    assert select_revision(protocol, r1 + r2[:-1]) is None


def test_pair_loss_blocks_even_when_group_mean_is_positive(matrix_factory):
    from fedotllm.agents.evolve.research.analysis import assess_batch

    protocol, make = matrix_factory
    rows = list(make("calibration", "r0", 0.02))
    rows[0] = replace(rows[0], patch=replace(rows[0].patch, metric=0.49))
    result = assess_batch(protocol, tuple(rows))
    assert result.signal == "inconclusive"
    assert not result.guards_cleared


def test_guard_uses_own_metric_direction_and_units(matrix_factory):
    from fedotllm.agents.evolve.research.analysis import assess_batch
    from fedotllm.agents.evolve.research.protocol import GuardPolicy

    protocol, make = matrix_factory
    bindings = []
    changed = set()
    for binding in protocol.datasets:
        if binding.role not in changed:
            changed.add(binding.role)
            descriptor = replace(
                binding.descriptor,
                problem="regression",
                metric="rmse",
                higher_is_better=False,
            )
            binding = replace(binding, purpose="guard", descriptor=descriptor)
        bindings.append(binding)
    protocol2 = replace(
        protocol,
        datasets=tuple(bindings),
        policy=replace(
            protocol.policy, guards=(GuardPolicy("regression", "rmse", 0.1),)
        ),
    )
    rows = []
    for row in make("calibration", "r0"):
        guard = row.stock.identity.dataset_id == bindings[0].dataset_id

        def update(receipt, metric):
            return replace(
                receipt,
                identity=replace(receipt.identity, protocol_hash=protocol2.hash),
                problem="regression" if guard else "classification",
                metric_name="rmse" if guard else "roc_auc",
                metric=metric if guard else receipt.metric,
            )

        rows.append(
            replace(row, stock=update(row.stock, 10.0), patch=update(row.patch, 10.2))
        )
    result = assess_batch(protocol2, tuple(rows))
    assert result.signal == "inconclusive"
    assert result.guards_cleared is False
    rows = [
        replace(row, patch=replace(row.patch, metric=10.05))
        if row.stock.problem == "regression"
        else row
        for row in rows
    ]
    assert assess_batch(protocol2, tuple(rows)).signal == "equivalent"


def test_legacy_aa_payload_cannot_issue_receipt(matrix_factory):
    from fedotllm.agents.evolve.research.analysis import calibrate_null

    protocol, _ = matrix_factory
    with pytest.raises(ValueError):
        calibrate_null(protocol, ({"metric": "legacy Arctic A/A"},))


@pytest.mark.parametrize(
    "side,updates",
    [
        ("stock", {"was_tuned": False}),
        ("patch", {"metric_valid": False, "status": "failed", "was_tuned": None}),
    ],
)
def test_matrix_requires_observed_success_flags(matrix_factory, side, updates):
    from fedotllm.agents.evolve.research.analysis import assess_batch

    protocol, make = matrix_factory
    rows = list(make("calibration", "r0"))
    rows[0] = replace(rows[0], **{side: replace(getattr(rows[0], side), **updates)})
    assert assess_batch(protocol, tuple(rows)).signal == "invalid"


def test_selection_accepts_single_complete_revision(matrix_factory):
    from fedotllm.agents.evolve.research.analysis import select_revision

    protocol, make = matrix_factory
    rows = make("selection", "r1", 0.02)
    assert select_revision(protocol, rows) == "r1"
    assert select_revision(protocol, rows[:-1]) is None
    assert select_revision(protocol, rows + make("selection", "r0")) is None


@pytest.fixture
def confirmation_factory(matrix_factory, tmp_path):
    from fedotllm.agents.evolve.research.analysis import calibrate_null
    from fedotllm.agents.evolve.research.protocol import (
        FrozenCandidate,
        FrozenRevision,
        Revision,
    )
    from fedotllm.agents.evolve.types import PatchEdit

    base, make = matrix_factory

    def setup(mode="research", delta=0.02, work_kind=None):
        protocol = replace(base, mode=mode, work_kind=work_kind)

        def bind(rows, token=None):
            result = []
            for row in rows:

                def side(receipt):
                    return replace(
                        receipt,
                        identity=replace(receipt.identity, protocol_hash=protocol.hash),
                        exposure_token=token,
                    )

                result.append(
                    replace(row, stock=side(row.stock), patch=side(row.patch))
                )
            return tuple(result)

        calibration = calibrate_null(protocol, bind(make("calibration", "r0")))
        candidate = FrozenCandidate(
            "r1", edits=(PatchEdit("fedot/x.py", "old", "new"),)
        )
        revision = Revision(
            protocol.study_id,
            "p1",
            "r1",
            protocol.hash,
            protocol.source_hash,
            "d" * 64,
            "e" * 64,
            tmp_path / "patch",
            tmp_path / "source",
            "patch",
            candidate,
        )
        frozen = FrozenRevision(revision, "f" * 64, "a" * 64, "token-1")
        rows = bind(make("final", "r1", delta), "token-1")
        return protocol, frozen, calibration, rows

    return setup


def test_confirmation_statuses_and_engineering_gate(confirmation_factory):
    from fedotllm.agents.evolve.research.analysis import confirm_revision

    protocol, frozen, calibration, rows = confirmation_factory()
    assert confirm_revision(protocol, frozen, calibration, rows).status == "confirmed"
    for delta, expected in [
        (-0.01, "regressed"),
        (0.0, "no_effect"),
        (0.009, "inconclusive"),
    ]:
        p, f, c, r = confirmation_factory(delta=delta)
        assert confirm_revision(p, f, c, r).status == expected
    p, f, c, r = confirmation_factory(mode="engineering")
    assert confirm_revision(p, f, c, r).status != "confirmed"


def test_confirmed_fix_is_separate_from_research_success(confirmation_factory):
    from fedotllm.agents.evolve.research.analysis import confirm_revision

    protocol, frozen, calibration, rows = confirmation_factory(work_kind="fix")
    result = confirm_revision(protocol, frozen, calibration, rows)
    assert result.status == "confirmed_fix"
    assert result.to_dict()["work_kind"] == "fix"
    protocol, frozen, calibration, rows = confirmation_factory(work_kind="research")
    result = confirm_revision(protocol, frozen, calibration, rows)
    assert result.status == "confirmed"
    assert result.to_dict()["work_kind"] == "research"


@pytest.mark.parametrize(
    "case",
    [
        "unattested",
        "foreign_token",
        "missing",
        "foreign_frozen",
        "foreign_calibration",
        "invalid_calibration",
        "checkout",
    ],
)
def test_confirmation_rejects_missing_or_foreign_proof(confirmation_factory, case):
    from fedotllm.agents.evolve.research.analysis import confirm_revision

    protocol, frozen, calibration, rows = confirmation_factory()
    if case == "unattested":
        rows = tuple(
            replace(
                row,
                stock=replace(row.stock, exposure_token=None),
                patch=replace(row.patch, exposure_token=None),
            )
            for row in rows
        )
    elif case == "foreign_token":
        rows = (
            replace(
                rows[0],
                patch=replace(rows[0].patch, exposure_token="another-workspace"),
            ),
        ) + rows[1:]
    elif case == "missing":
        rows = rows[:-1]
    elif case == "foreign_frozen":
        frozen = replace(frozen, revision=replace(frozen.revision, patch_hash="1" * 64))
    elif case == "foreign_calibration":
        calibration = replace(calibration, policy_hash="1" * 64)
    elif case == "invalid_calibration":
        calibration = replace(
            calibration, reverse=replace(calibration.reverse, signal="inconclusive")
        )
    else:
        rows = (
            replace(
                rows[0],
                patch=replace(
                    rows[0].patch,
                    identity=replace(rows[0].patch.identity, checkout_hash="1" * 64),
                ),
            ),
        ) + rows[1:]
    assert (
        confirm_revision(protocol, frozen, calibration, rows).status == "not_evaluated"
    )


def test_confirmation_rejects_calibration_with_wrong_group_count(confirmation_factory):
    from fedotllm.agents.evolve.research.analysis import confirm_revision

    protocol, frozen, calibration, rows = confirmation_factory()
    short = assess_effects(protocol.policy, (0.0,) * 9, guards_cleared=True)
    calibration = replace(calibration, forward=short, reverse=short)
    assert (
        confirm_revision(protocol, frozen, calibration, rows).status == "not_evaluated"
    )


@pytest.mark.parametrize(
    "delta,limit,stock,patch,exceeds",
    [
        (-0.125, 0.005, 1e15, 1e15 + 0.125, True),
        (-float("inf"), 0.005, -1.7e308, 1.7e308, True),
        (-0.005, 0.005, 0.0, 0.005, False),
        (
            -math.nextafter(0.005, math.inf),
            0.005,
            0.0,
            math.nextafter(0.005, math.inf),
            True,
        ),
    ],
)
def test_hard_loss_limit_compares_float_endpoints_without_scale_slack(
    delta, limit, stock, patch, exceeds
):
    from fedotllm.agents.evolve.research.analysis import _exceeds_loss

    assert _exceeds_loss(delta, limit, stock, patch) is exceeds


@pytest.mark.parametrize(
    "delta,limit,stock,patch",
    [
        (-1, 0.005, 10**16, 10**16 + 1),
        (-(2 * 10**308), 0.005, -(10**308), 10**308),
    ],
)
def test_hard_loss_limit_preserves_exact_integer_endpoints(delta, limit, stock, patch):
    from fedotllm.agents.evolve.research.analysis import _exceeds_loss

    assert _exceeds_loss(delta, limit, stock, patch) is True


@pytest.mark.parametrize(
    "delta,limit,stock,patch",
    [
        (True, 0.005, 0.0, 1.0),
        (-1.0, True, 0.0, 1.0),
        (-1.0, 0.005, float("nan"), 1.0),
        (-1.0, 0.005, 0.0, float("inf")),
    ],
)
def test_hard_loss_limit_rejects_boolean_or_nonfinite_numbers(
    delta, limit, stock, patch
):
    from fedotllm.agents.evolve.research.analysis import _exceeds_loss

    assert _exceeds_loss(delta, limit, stock, patch) is True


@pytest.mark.parametrize(
    "stock_metric,patch_metric,cleared", [(0.005, 0.0, True), (0.006, 0.0, False)]
)
def test_primary_hard_loss_limit_does_not_use_statistical_tolerance(
    matrix_factory, stock_metric, patch_metric, cleared
):
    from fedotllm.agents.evolve.research.analysis import assess_batch

    base, make = matrix_factory
    protocol = replace(base, policy=replace(base.policy, tol=0.002))
    rows = []
    for row in make("calibration", "r0"):

        def bind(receipt):
            return replace(
                receipt, identity=replace(receipt.identity, protocol_hash=protocol.hash)
            )

        rows.append(replace(row, stock=bind(row.stock), patch=bind(row.patch)))
    rows[0] = replace(
        rows[0],
        stock=replace(rows[0].stock, metric=stock_metric),
        patch=replace(rows[0].patch, metric=patch_metric),
    )
    assert assess_batch(protocol, tuple(rows)).guards_cleared is cleared


@pytest.mark.parametrize(
    "stock_metric,patch_metric,cleared",
    [
        (0.0, 0.005, True),
        (0.0, 0.006, False),
        (1e15, 1e15 + 0.125, False),
        (-1.7e308, 1.7e308, False),
        (10**16, 10**16 + 1, False),
    ],
)
def test_guard_hard_loss_limit_does_not_use_statistical_tolerance(
    matrix_factory, stock_metric, patch_metric, cleared
):
    from fedotllm.agents.evolve.research.analysis import assess_batch
    from fedotllm.agents.evolve.research.protocol import GuardPolicy

    base, make = matrix_factory
    changed = set()
    bindings = []
    for binding in base.datasets:
        if binding.role not in changed:
            changed.add(binding.role)
            binding = replace(
                binding,
                purpose="guard",
                descriptor=replace(
                    binding.descriptor,
                    problem="regression",
                    metric="rmse",
                    higher_is_better=False,
                ),
            )
        bindings.append(binding)
    protocol = replace(
        base,
        datasets=tuple(bindings),
        policy=replace(
            base.policy, tol=0.002, guards=(GuardPolicy("regression", "rmse", 0.005),)
        ),
    )
    rows = []
    for row in make("calibration", "r0"):
        guard = row.stock.identity.dataset_id == bindings[0].dataset_id

        def bind(receipt, metric):
            return replace(
                receipt,
                identity=replace(receipt.identity, protocol_hash=protocol.hash),
                problem="regression" if guard else receipt.problem,
                metric_name="rmse" if guard else receipt.metric_name,
                metric=metric if guard else receipt.metric,
            )

        rows.append(
            replace(
                row,
                stock=bind(row.stock, stock_metric),
                patch=bind(row.patch, patch_metric),
            )
        )
    assert assess_batch(protocol, tuple(rows)).guards_cleared is cleared


def test_selection_uses_lexical_tie_for_permuted_seed_effects(matrix_factory):
    from fedotllm.agents.evolve.research.analysis import select_revision

    protocol, make = matrix_factory

    def set_effects(rows, effects):
        return tuple(
            replace(
                row,
                stock=replace(row.stock, metric=0.0),
                patch=replace(row.patch, metric=effects[i % 3]),
            )
            for i, row in enumerate(rows)
        )

    r1 = set_effects(make("selection", "r1"), (0.3, 0.2, 0.1))
    r2 = set_effects(make("selection", "r2"), (0.1, 0.2, 0.3))
    assert select_revision(protocol, r1 + r2) == "r1"


def test_selection_uses_lexical_tie_for_permuted_group_effects(matrix_factory):
    from fedotllm.agents.evolve.research.analysis import select_revision

    base, make = matrix_factory
    original = next(b for b in base.datasets if b.role == "selection")
    descriptor = replace(
        original.descriptor,
        task_id="third-selection",
        openml_task=98765,
        openml_data=98766,
    )
    third = replace(
        original,
        dataset_id="third-selection",
        group_id="third-selection",
        source_id="third-selection",
        split_digest="1" * 64,
        descriptor=descriptor,
    )
    protocol = replace(base, datasets=base.datasets + (third,))

    def rows_for(revision, effects):
        rows = list(make("selection", revision))
        for row in rows[:3]:

            def new_identity(receipt):
                return replace(
                    receipt,
                    identity=replace(
                        receipt.identity,
                        dataset_id=third.dataset_id,
                        group_id=third.group_id,
                        split_digest=third.split_digest,
                    ),
                )

            rows.append(
                replace(
                    row, stock=new_identity(row.stock), patch=new_identity(row.patch)
                )
            )
        groups = {
            name: effects[i]
            for i, name in enumerate(sorted({r.stock.identity.group_id for r in rows}))
        }
        result = []
        for row in rows:

            def update(receipt, metric):
                return replace(
                    receipt,
                    identity=replace(receipt.identity, protocol_hash=protocol.hash),
                    metric=metric,
                )

            result.append(
                replace(
                    row,
                    stock=update(row.stock, 0.0),
                    patch=update(row.patch, groups[row.stock.identity.group_id]),
                )
            )
        return tuple(result)

    assert (
        select_revision(
            protocol, rows_for("r1", (0.3, 0.2, 0.1)) + rows_for("r2", (0.1, 0.2, 0.3))
        )
        == "r1"
    )


def rebind_compact_matrix(protocol, rows):
    return tuple(
        replace(
            row,
            **{
                name: replace(
                    side,
                    identity=replace(
                        side.identity,
                        protocol_hash=protocol.hash,
                        profile_hash=protocol.profile.hash,
                    ),
                )
                for name, side in (("stock", row.stock), ("patch", row.patch))
            },
        )
        for row in rows
        if row.stock.identity.seed == 42
    )


def test_unusable_selection_matrix_does_not_mask_measured_candidate(
    matrix_factory, tmp_path
):
    import json
    from fedotllm.agents.evolve.research.analysis import select_revision
    from fedotllm.agents.evolve.research.protocol import load_protocol
    from tests.unit.agents.research.test_protocol import compact_profile

    base, make = matrix_factory
    raw = compact_profile(base.to_dict())
    path = tmp_path / "compact-selection.json"
    path.write_text(json.dumps(raw))
    protocol = load_protocol(path)
    good = rebind_compact_matrix(protocol, make("selection", "r1", 0.04))
    bad = rebind_compact_matrix(protocol, make("selection", "r2", 0.06))
    failed = replace(
        bad[0],
        patch=replace(bad[0].patch, status="crash", metric=None, metric_valid=False),
    )
    assert select_revision(protocol, good + (failed,) + bad[1:]) == "r1"
    assert select_revision(protocol, good + (failed,)) is None


def test_compact_final_gain_requires_observed_changed_line(
    confirmation_factory, tmp_path
):
    import json
    from fedotllm.agents.evolve.research.analysis import confirm_revision
    from fedotllm.agents.evolve.research.protocol import (
        NativeLineCount,
        NativeLineTarget,
        load_protocol,
    )
    from tests.unit.agents.research.test_protocol import compact_profile

    legacy, frozen, calibration, rows = confirmation_factory()
    path = tmp_path / "compact-confirm.json"
    path.write_text(json.dumps(compact_profile(legacy.to_dict())))
    protocol = load_protocol(path)
    frozen = replace(
        frozen, revision=replace(frozen.revision, protocol_hash=protocol.hash)
    )
    calibration = replace(
        calibration,
        protocol_hash=protocol.hash,
        profile_hash=protocol.profile.hash,
        policy_hash=protocol.policy.hash,
    )
    from fedotllm.agents.evolve.research.analysis import assess_effects

    equivalent = assess_effects(protocol.policy, (0.0,) * 10, guards_cleared=True)
    calibration = replace(calibration, forward=equivalent, reverse=equivalent)
    rows = rebind_compact_matrix(protocol, rows)
    assert (
        confirm_revision(protocol, frozen, calibration, rows).status == "inconclusive"
    )
    patch = replace(rows[0].patch, native_trace=(NativeLineCount("fedot/x.py", 5, 1),))
    observed = (replace(rows[0], patch=patch), *rows[1:])
    assert (
        confirm_revision(protocol, frozen, calibration, observed).status
        == "inconclusive"
    )

    frozen = replace(
        frozen,
        mechanism_targets=(
            NativeLineTarget("fedot/x.py", 5),
            NativeLineTarget("fedot/x.py", 6),
        ),
    )
    assert (
        confirm_revision(protocol, frozen, calibration, observed).status
        == "inconclusive"
    )
    patch = replace(
        patch, native_trace=(*patch.native_trace, NativeLineCount("fedot/x.py", 6, 1))
    )
    observed = (replace(rows[0], patch=patch), *rows[1:])
    assert (
        confirm_revision(protocol, frozen, calibration, observed).status == "confirmed"
    )


@pytest.mark.parametrize(
    "role, revision_id, stock_fails, expected",
    [
        ("calibration", "r0", False, "invalid_measurement"),
        ("selection", "r1", True, "invalid_measurement"),
        ("selection", "r1", False, "implementation_failure"),
    ],
)
def test_patch_fit_failure_requires_a_healthy_stock_and_a_real_patch(
    matrix_factory, tmp_path, role, revision_id, stock_fails, expected
):
    import json
    from fedotllm.agents.evolve.research.analysis import assess_batch
    from fedotllm.agents.evolve.research.protocol import load_protocol
    from tests.unit.agents.research.test_protocol import compact_profile

    base, make = matrix_factory
    path = tmp_path / "compact.json"
    path.write_text(json.dumps(compact_profile(base.to_dict())))
    protocol = load_protocol(path)
    rows = rebind_compact_matrix(protocol, make(role, revision_id))
    first, *rest = rows
    flags = dict(
        status="crash", metric=None, metric_valid=False, failure_kind="fedot_fit_error"
    )
    first = replace(
        first,
        stock=replace(first.stock, **flags) if stock_fails else first.stock,
        patch=replace(first.patch, **flags),
    )
    assert assess_batch(protocol, (first, *rest)).reason == expected
