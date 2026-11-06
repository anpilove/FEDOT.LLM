from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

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
