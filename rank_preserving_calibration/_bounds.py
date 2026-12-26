"""Bound the Brier effect of changing predictions using only class totals."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

from ._types import CalibrationError
from ._validation import validate_probs, validate_row_weights, validate_target_shares

if TYPE_CHECKING:
    from numpy.typing import ArrayLike


def brier_gain_bounds(
    baseline: ArrayLike,
    candidate: ArrayLike,
    target_shares: ArrayLike,
    *,
    row_weights: ArrayLike | None = None,
) -> tuple[float, float]:
    """Bound baseline minus candidate mean Brier loss given exact margins.

    The Brier loss sums squared errors across classes without dividing by two.
    The interval spans all joint tables of rows and classes with the supplied
    margins, including fractional cell counts. A positive lower endpoint
    certifies improvement even without knowing the subgroup outcomes. Near
    zero, allow for floating point error. Two sparse transportation programs
    are solved, each with one variable per matrix entry.

    Args:
        baseline: Initial probability matrix of shape (N, J).
        candidate: Proposed probabilities of the same shape.
        target_shares: Exact outcome shares of the evaluated population.
        row_weights: Optional positive population counts or weights per row.

    Returns:
        Minimum and maximum possible weighted average Brier gain.

    Raises:
        CalibrationError: For invalid inputs or a failed optimization.
    """
    P = validate_probs(baseline, name="baseline")
    Q = validate_probs(candidate, name="candidate")
    n, j = P.shape
    if P.shape != Q.shape or any(
        not np.allclose(mat.sum(1), 1, rtol=0, atol=1e-7) for mat in (P, Q)
    ):
        raise CalibrationError("Expected matching shapes and probability rows")
    shares = validate_target_shares(target_shares, j)
    weights = validate_row_weights(row_weights, n)
    mass = np.ones(n) if weights is None else weights / weights.max()
    mass /= mass.sum()
    margins = sparse.vstack(
        [
            sparse.kron(sparse.eye(n), np.ones((1, j))),
            sparse.kron(np.ones((1, n)), sparse.eye(j)),
        ],
        format="csc",
    )

    def minimum(cost: np.ndarray) -> float:
        result = linprog(
            cost.ravel(), A_eq=margins, b_eq=np.r_[mass, shares], method="highs"
        )
        if not result.success:
            raise CalibrationError(f"Cannot bound Brier gain: {result.message}")
        # Repair any dual infeasibility from solver tolerances. With fixed
        # class prices, these are the largest feasible row prices.
        prices = result.eqlin.marginals[n:]
        dual = mass @ np.min(cost - prices, axis=1) + shares @ prices
        if not np.isfinite(dual) or abs(result.fun - dual) > 1e-7:
            raise CalibrationError("Could not certify transportation optimum")
        return float(dual)

    constant = float(mass @ ((P - Q) * (P + Q)).sum(1))
    costs = 2 * (Q - P)
    return constant + minimum(costs), constant - minimum(-costs)
