"""Maximize the fraction of every within-class probability gap retained."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np

from ._conic import solve_qp
from ._types import CalibrationError
from ._validation import validate_probs, validate_row_weights, validate_target_shares

if TYPE_CHECKING:
    from numpy.typing import ArrayLike


@dataclass(frozen=True, slots=True)
class GapResult:
    """Marginal adjustment with a common lower bound on gap retention.

    Attributes:
        probs: Adjusted probability matrix.
        retention: Largest feasible fraction in [0, 1] of every strict input gap.
    """

    probs: np.ndarray
    retention: float


def _check_gaps(P: np.ndarray, Q: np.ndarray, retention: float) -> None:
    """Check adjacent score blocks, including the least favorable tied rows."""
    for p, q in zip(P.T, Q.T, strict=True):
        order = np.argsort(p)
        levels, starts = np.unique(p[order], return_index=True)
        lower = np.minimum.reduceat(q[order], starts)
        upper = np.maximum.reduceat(q[order], starts)
        gaps = lower[1:] - upper[:-1]
        if np.any(gaps <= 0) or np.any(gaps < retention * np.diff(levels) - 1e-8):
            raise CalibrationError("Cannot certify strict score gaps at this precision")


def preserve_gaps(
    probs: ArrayLike,
    target_shares: ArrayLike,
    *,
    row_weights: ArrayLike | None = None,
    reference: ArrayLike | None = None,
    objective: Literal["closest", "minimax"] = "closest",
) -> GapResult:
    """Match shares while retaining the largest common fraction of all gaps.

    The default affine adjustment preserves input ties. With a reference,
    the default minimizes weighted squared movement at the same optimal
    retention. This second step may separate original ties. Neither method
    promises a better prediction score. Output probabilities can be zero.

    Args:
        probs: Row probabilities, shape (N, J).
        target_shares: Desired class shares summing to one.
        row_weights: Optional positive population weights for the rows.
        reference: Optional probability matrix of the same shape, e.g. IPF.
        objective: With a reference, choose "closest" for squared distance
            or "minimax" for the smallest worst-case excess Brier loss over
            every allocation consistent with the exact target shares.
            Minimax requires a reference. It need not lower realized loss.

    Returns:
        Adjusted probabilities and the optimal retention capped at one.

    Raises:
        CalibrationError: For invalid inputs, an impossible strict order or
            failure to certify the numerical solution.
    """
    if objective not in ("closest", "minimax"):
        raise CalibrationError("objective must be 'closest' or 'minimax'")
    if objective == "minimax" and reference is None:
        raise CalibrationError("minimax requires a reference matrix")
    P = validate_probs(probs)
    n, j = P.shape
    target = validate_target_shares(target_shares, j)
    weights = validate_row_weights(row_weights, n)
    if weights is not None:
        weights = weights / weights.max()
        if not weights.min() > 0:
            raise CalibrationError("Weights have excessive dynamic range")
    if not np.allclose(P.sum(axis=1), 1, rtol=0, atol=1e-12):
        raise CalibrationError("Probability rows must sum to one")

    # Every feasible column must cover r times its gaps above the minimum.
    # The remaining class mass can be distributed equally across all rows.
    offsets = P - P.min(axis=0)
    cost = np.average(offsets, axis=0, weights=weights)
    if np.any((target == 0) & (offsets.max(axis=0) > 0)):
        raise CalibrationError("Zero target forces a varying column to become constant")
    binding = cost > target
    retention = float(np.min(target[binding] / cost[binding], initial=1.0))
    if reference is None:
        # A binding gap can put the largest entry one rounding step above one.
        Q = np.minimum(
            retention * offsets + np.maximum(target - retention * cost, 0), 1
        )
    else:
        R = validate_probs(reference, name="reference")
        if R.shape != P.shape or not np.allclose(R.sum(1), 1, rtol=0, atol=1e-9):
            raise CalibrationError("Invalid reference shape or row sums")
        Q, _ = solve_qp(
            R,
            P,
            target,
            lam=None,
            row_weights=weights,
            ties="weak",
            tol=1e-10,
            verbose=False,
            gap_fraction=retention,
            minimax=objective == "minimax",
        )
    if not np.allclose(Q.sum(1), 1, rtol=0, atol=1e-8) or not np.allclose(
        np.average(Q, axis=0, weights=weights), target, rtol=0, atol=1e-8
    ):
        raise CalibrationError("Could not certify probability margins")
    _check_gaps(P, Q, retention)
    return GapResult(Q, retention)
