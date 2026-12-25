"""Shared inequality statistics.

This is the only Gini implementation in the repo; import it rather than
writing another. Which function to use depends on whether the input can be
negative:

* counts, incomes, earnings, resources (never negative): ``gini``
* payoffs (can be negative): ``gini_or_none`` plus ``mean_abs_difference``
"""

from typing import Iterable, Optional

# Negatives smaller than this are float residue (e.g. income minus itself).
_NEGATIVE_TOLERANCE = 1e-9


def gini(values: Iterable[float]) -> float:
    """
    Gini coefficient of non-negative values.

    0 = perfect equality; the maximum for n values is (n - 1) / n. Returns
    0.0 for empty input or when all values are zero.

    Raises:
        ValueError: if any value is negative. Gini divides by the total, so
            with mixed signs it is unbounded and can even be negative.
    """
    vals = sorted(float(v) for v in values)
    if vals and vals[0] < -_NEGATIVE_TOLERANCE:
        raise ValueError(
            f"Gini is undefined for negative values (min={vals[0]}); "
            "use gini_or_none / mean_abs_difference for signed data"
        )
    vals = [max(0.0, v) for v in vals]
    n = len(vals)
    total = sum(vals)
    if total == 0:
        return 0.0
    gini_sum = sum((2 * (i + 1) - n - 1) * v for i, v in enumerate(vals))
    return max(0.0, gini_sum / (n * total))


def gini_or_none(values: Iterable[float]) -> Optional[float]:
    """Gini coefficient, or None when a negative value makes it undefined."""
    vals = list(values)
    if any(v < -_NEGATIVE_TOLERANCE for v in vals):
        return None
    return gini(vals)


def mean_abs_difference(values: Iterable[float]) -> float:
    """
    Mean absolute difference |x_i - x_j| over all n^2 ordered pairs.

    A spread measure in the units of the input. Unlike Gini it is defined for
    negative values and unaffected by adding a constant to every value. For
    non-negative input it equals ``2 * mean * gini``. Returns 0.0 for empty
    input.
    """
    vals = sorted(float(v) for v in values)
    n = len(vals)
    if n == 0:
        return 0.0
    # Each gap between sorted neighbours is crossed by i * (n - i) pairs. Summing
    # gaps, not signed values, avoids cancellation when values are large.
    gaps = sum(i * (n - i) * (vals[i] - vals[i - 1]) for i in range(1, n))
    return 2.0 * gaps / (n * n)
