"""Weighted Iterative Proportional Fitting (Sinkhorn scaling)."""

from __future__ import annotations

import numpy as np

from ._validation import normalized_weights


def solve_ipf(
    probs: np.ndarray,
    target_shares: np.ndarray,
    *,
    row_weights: np.ndarray | None = None,
    max_iters: int = 1000,
    tol: float = 1e-10,
) -> tuple[np.ndarray, np.ndarray, int, bool]:
    """Compute weighted IPF / Sinkhorn scaling matching ``target_shares``.

    Finds positive column multipliers ``b`` so that
    ``Q[i, j] = b[j] * probs[i, j] / sum_k b[k] * probs[i, k]`` satisfies
    ``(w / W) @ Q == target_shares``. Exact zeros in ``probs`` are preserved.

    Args:
        probs: Non-negative probability matrix of shape ``(N, J)``.
        target_shares: Target class shares of shape ``(J,)`` summing to ``1.0``.
        row_weights: Optional positive row weights of shape ``(N,)``.
        max_iters: Maximum Sinkhorn iterations.
        tol: Convergence tolerance on relative iterate change and max marginal
            share error.

    Returns:
        Tuple ``(Q, multipliers, iterations, converged)`` where ``multipliers``
        are normalized to unit geometric mean over classes with positive target
        shares.
    """
    N, J = probs.shape
    w_share = normalized_weights(row_weights, N)
    Q = probs.astype(np.float64, copy=True)

    # Zero-target classes get zero mass immediately.
    zero_target = target_shares == 0.0
    if np.any(zero_target):
        Q[:, zero_target] = 0.0

    # Normalize initial rows cleanly.
    row_sums = Q.sum(axis=1, keepdims=True)
    Q = np.divide(Q, np.maximum(row_sums, 1e-300))

    b = np.ones(J, dtype=np.float64)
    b[zero_target] = 0.0
    pos_target = ~zero_target
    converged = False
    iteration = 0

    for iteration in range(1, max_iters + 1):  # noqa: B007
        Q_prev = Q
        col_shares = w_share @ Q
        scale = np.ones(J, dtype=np.float64)
        pos_col = pos_target & (col_shares > 1e-300)
        scale[pos_col] = target_shares[pos_col] / col_shares[pos_col]
        scale[zero_target] = 0.0
        b = b * scale
        Q = Q * scale[None, :]

        row_sums = Q.sum(axis=1, keepdims=True)
        Q = np.divide(Q, np.maximum(row_sums, 1e-300))

        rel_change = float(
            np.linalg.norm(Q - Q_prev) / (np.linalg.norm(Q_prev) + 1e-15)
        )
        marg_err = float(np.max(np.abs(w_share @ Q - target_shares)))
        if rel_change < tol and marg_err < tol:
            converged = True
            break

    pos_b = b[pos_target & (b > 0)]
    if pos_b.size > 0:
        gmean = float(np.exp(np.mean(np.log(pos_b))))
        b_norm = np.where(pos_target, b / gmean, 0.0)
    else:
        b_norm = b

    return Q, b_norm, iteration, converged
