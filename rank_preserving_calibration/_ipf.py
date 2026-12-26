"""Weighted Iterative Proportional Fitting (Sinkhorn scaling)."""

from __future__ import annotations

import numpy as np
from scipy.optimize import root
from scipy.special import softmax

from ._types import CalibrationError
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
        max_iters: Maximum scaling iterations before solving the remaining
            margin equations in log multipliers.
        tol: Convergence tolerance on relative iterate change and max marginal
            share error.

    Returns:
        Tuple ``(Q, multipliers, iterations, converged)`` where ``multipliers``
        are normalized to unit geometric mean over classes with positive target
        shares.

    Raises:
        CalibrationError: If any row or required class has no supported mass.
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

    pos_target = ~zero_target
    if np.any(row_sums == 0) or np.any(~np.any(Q[:, pos_target] > 0, axis=0)):
        raise CalibrationError("IPF cannot match these margins on the input support")
    log_b = np.zeros(J)
    converged = False
    iteration = 0

    for iteration in range(1, max_iters + 1):  # noqa: B007
        Q_prev = Q
        col_shares = w_share @ Q
        scale = np.ones(J, dtype=np.float64)
        pos_col = pos_target & (col_shares > 1e-300)
        scale[pos_col] = target_shares[pos_col] / col_shares[pos_col]
        scale[zero_target] = 0.0
        log_b[pos_target] += np.log(scale[pos_target])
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

    if not converged and np.count_nonzero(pos_target) > 1:
        # Almost deterministic rows can stall alternating scaling. Fix the
        # final active log multiplier to zero to remove scale indeterminacy.
        with np.errstate(divide="ignore"):
            logits = np.log(probs[:, pos_target])
        t = target_shares[pos_target]

        def residual(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            q = softmax(logits + np.r_[z, 0.0], axis=1)
            mu = w_share @ q
            jac = np.diag(mu) - q.T @ (w_share[:, None] * q)
            return (mu - t)[:-1], jac[:-1, :-1]

        warm = log_b[pos_target]
        fit = root(residual, warm[:-1] - warm[-1], jac=True, method="hybr", tol=tol)
        iteration += int(fit.nfev)
        log_b[pos_target] = np.r_[fit.x, 0.0]

    # Reconstruct from the published multipliers. A solver status alone
    # cannot certify the requested margins or finite multipliers.
    b_norm = np.zeros(J)
    active = log_b[pos_target]
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        b_norm[pos_target] = np.exp(active - active.mean())
        Q = probs * b_norm
        Q /= Q.sum(axis=1, keepdims=True)
    converged = bool(
        np.all(np.isfinite(Q))
        and np.all(b_norm[pos_target] > 0)
        and np.max(abs(w_share @ Q - target_shares)) <= tol
    )
    return Q, b_norm, iteration, converged
