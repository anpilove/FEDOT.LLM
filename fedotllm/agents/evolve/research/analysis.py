"""Pure statistical calculations for the research protocol."""

import math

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


def assess_effects(
    policy: AnalysisPolicy, group_deltas: tuple[float, ...], *, guards_cleared: bool
) -> Assessment:
    """Assess independent group effects using the frozen v1 policy."""
    if not isinstance(policy, AnalysisPolicy):
        raise TypeError("policy must be an AnalysisPolicy")
    if type(guards_cleared) is not bool:
        raise TypeError("guards_cleared must be a bool")
    deltas = tuple(group_deltas)
    if not deltas or any(
        type(value) not in (int, float) or not math.isfinite(value) for value in deltas
    ):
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
