"""Divergence, weak-order rank, and proper-scoring metrics."""

from __future__ import annotations

import numpy as np

from ._types import ReversalExample


def kl_div(
    Q: np.ndarray,
    R: np.ndarray,
    row_weights: np.ndarray | None = None,
    eps: float = 1e-300,
) -> float:
    """Compute mean weighted KL divergence ``sum_i (w_i/W) sum_j Q_ij log(Q_ij/R_ij)``.

    Uses the convention ``0 * log(0 / r) = 0``.

    Args:
        Q: Probability matrix of shape ``(N, J)``.
        R: Reference probability matrix of shape ``(N, J)``.
        row_weights: Optional positive row weights of shape ``(N,)``.
        eps: Positive threshold below which entries contribute zero.

    Returns:
        Non-negative mean KL divergence scalar.
    """
    mask = Q > eps  # noqa: SIM300
    kl = np.zeros_like(Q, dtype=np.float64)
    kl[mask] = Q[mask] * (
        np.log(np.maximum(Q[mask], eps)) - np.log(np.maximum(R[mask], eps))
    )
    row_kl = np.sum(kl, axis=1)
    if row_weights is not None:
        return float(np.average(row_kl, weights=row_weights))
    return float(np.mean(row_kl))


def weak_rank_violation(Q: np.ndarray, A: np.ndarray, *, ties: str = "weak") -> float:
    """Maximum within-class rank violation against anchor ``A``.

    Args:
        Q: Calibrated probability matrix of shape ``(N, J)``.
        A: Anchor score matrix of shape ``(N, J)``.
        ties: ``"weak"`` checks ``max_{A_i1 < A_i2} (Q_i1 - Q_i2)_+``;
            ``"stable"`` checks violations along the stable row-index sort.

    Returns:
        Maximum non-negative violation across all columns.
    """
    max_viol = 0.0
    for j in range(Q.shape[1]):
        if ties == "stable":
            q_sorted = Q[np.argsort(A[:, j], kind="mergesort"), j]
            if q_sorted.size > 1:
                prefix_max = np.maximum.accumulate(q_sorted)
                viol = float(np.max(np.maximum(0.0, prefix_max[:-1] - q_sorted[1:])))
                max_viol = max(max_viol, viol)
            continue

        _, inv = np.unique(A[:, j], return_inverse=True)
        K = int(inv.max()) + 1
        if K <= 1:
            continue
        q_col = Q[:, j]
        b_max = np.full(K, -np.inf)
        b_min = np.full(K, np.inf)
        np.maximum.at(b_max, inv, q_col)
        np.minimum.at(b_min, inv, q_col)
        prefix_max = np.maximum.accumulate(b_max)
        viol = float(np.max(np.maximum(0.0, prefix_max[:-1] - b_min[1:])))
        max_viol = max(max_viol, viol)
    return max_viol


def weak_rank_l1(Q: np.ndarray, A: np.ndarray, *, ties: str = "weak") -> float:
    """Total L1 weak-order hinge violation across all columns.

    Args:
        Q: Calibrated probability matrix of shape ``(N, J)``.
        A: Anchor score matrix of shape ``(N, J)``.
        ties: ``"weak"`` sums adjacent tie-block violations
            ``(max(B_k) - min(B_{k+1}))_+``; ``"stable"`` sums adjacent
            decreases along the stable sort.

    Returns:
        Non-negative total L1 violation.
    """
    N, J = Q.shape
    total = 0.0
    for j in range(J):
        if ties == "stable":
            q_sorted = Q[np.argsort(A[:, j], kind="mergesort"), j]
            if q_sorted.size > 1:
                total += float(np.maximum(0.0, q_sorted[:-1] - q_sorted[1:]).sum())
            continue

        _, inv = np.unique(A[:, j], return_inverse=True)
        K = int(inv.max()) + 1
        if K <= 1:
            continue
        if K == N:
            q_sorted = Q[np.argsort(A[:, j], kind="mergesort"), j]
            total += float(np.maximum(0.0, q_sorted[:-1] - q_sorted[1:]).sum())
            continue
        q_col = Q[:, j]
        b_max = np.full(K, -np.inf)
        b_min = np.full(K, np.inf)
        np.maximum.at(b_max, inv, q_col)
        np.minimum.at(b_min, inv, q_col)
        total += float(np.maximum(0.0, b_max[:-1] - b_min[1:]).sum())
    return total


def _bit_add(tree: np.ndarray, idx: int, delta: int) -> None:
    n = tree.size - 1
    while idx <= n:
        tree[idx] += delta
        idx += idx & -idx


def _bit_sum(tree: np.ndarray, idx: int) -> int:
    total = 0
    while idx > 0:
        total += int(tree[idx])
        idx -= idx & -idx
    return total


def count_rank_reversals(
    Q: np.ndarray, A: np.ndarray, *, tol: float = 1e-6
) -> tuple[int, int, float]:
    """Count exact within-class weak-order reversals in ``O(N J log N)`` time.

    A pair ``(i1, i2)`` in column ``j`` is reversed when ``A[i1, j] < A[i2, j]``
    yet ``Q[i1, j] > Q[i2, j] + tol``.

    Args:
        Q: Calibrated probability matrix of shape ``(N, J)``.
        A: Anchor score matrix of shape ``(N, J)``.
        tol: Numerical slack ignoring solver noise on flat segments.

    Returns:
        Tuple ``(n_reversed, n_total, preservation_pct)``.
    """
    n_reversed = 0
    n_total = 0
    for j in range(Q.shape[1]):
        a_col = A[:, j]
        q_col = Q[:, j]
        order = np.argsort(a_col, kind="mergesort")
        a_sorted = a_col[order]
        q_sorted = q_col[order]

        # Group equal anchor values into contiguous blocks.
        boundaries = np.flatnonzero(np.diff(a_sorted) > 0) + 1
        starts = np.r_[0, boundaries]
        ends = np.r_[boundaries, a_sorted.size]
        if starts.size <= 1:
            continue

        # Coordinate-compress q and q + tol together for exact Fenwick queries.
        thresholds = q_sorted + tol
        coords = np.unique(np.concatenate([q_sorted, thresholds]))
        # Ranks are fixed for the column. Only the counts change between tie groups.
        query_ranks = np.searchsorted(coords, thresholds, side="right")
        insert_ranks = np.searchsorted(coords, q_sorted, side="left") + 1
        tree = np.zeros(coords.size + 1, dtype=np.int64)
        inserted = 0

        for s, e in zip(starts, ends, strict=True):
            block_len = int(e - s)
            if inserted > 0:
                n_total += inserted * block_len
                # Count previously inserted values strictly greater than q + tol.
                for r in query_ranks[s:e]:
                    n_reversed += inserted - _bit_sum(tree, int(r))
            for r in insert_ranks[s:e]:
                _bit_add(tree, int(r), 1)
            inserted += block_len

    if n_total == 0:
        return 0, 0, 100.0
    preservation_pct = 100.0 * (n_total - n_reversed) / n_total
    return n_reversed, n_total, float(preservation_pct)


def find_worst_reversals(
    Q: np.ndarray, A: np.ndarray, *, top_k: int = 5, tol: float = 1e-6
) -> list[ReversalExample]:
    """Find up to ``top_k`` largest within-class reversals in ``O(N J log N)``.

    Args:
        Q: Calibrated probability matrix of shape ``(N, J)``.
        A: Anchor score matrix of shape ``(N, J)``.
        top_k: Maximum number of reversal examples to return.
        tol: Minimum reversal magnitude ``q_lower - q_higher`` to report.

    Returns:
        List of :class:`ReversalExample` sorted by ``gap`` descending.
    """
    if top_k <= 0:
        return []
    candidates: list[ReversalExample] = []
    for j in range(Q.shape[1]):
        a_col = A[:, j]
        q_col = Q[:, j]
        order = np.argsort(a_col, kind="mergesort")
        a_sorted = a_col[order]
        boundaries = np.flatnonzero(np.diff(a_sorted) > 0) + 1
        starts = np.r_[0, boundaries]
        ends = np.r_[boundaries, a_sorted.size]
        if starts.size <= 1:
            continue

        # Track the highest Q seen in all strictly lower anchor blocks.
        best_lower_idx = -1
        best_lower_q = -np.inf
        for s, e in zip(starts, ends, strict=True):
            block_rows = order[s:e]
            if best_lower_idx >= 0:
                for row_idx in block_rows:
                    r_int = int(row_idx)
                    gap = best_lower_q - float(q_col[r_int])
                    if gap > tol:
                        candidates.append(
                            ReversalExample(
                                class_idx=j,
                                higher_idx=r_int,
                                lower_idx=best_lower_idx,
                                p_higher=float(a_col[r_int]),
                                p_lower=float(a_col[best_lower_idx]),
                                q_higher=float(q_col[r_int]),
                                q_lower=best_lower_q,
                                gap=gap,
                            )
                        )
            block_q = q_col[block_rows]
            arg = int(np.argmax(block_q))
            if float(block_q[arg]) > best_lower_q:
                best_lower_q = float(block_q[arg])
                best_lower_idx = int(block_rows[arg])

    candidates.sort(key=lambda ex: ex.gap, reverse=True)
    return candidates[:top_k]


def brier_score(
    Q: np.ndarray, y: np.ndarray, row_weights: np.ndarray | None = None
) -> float:
    """Compute multiclass Brier score ``sum_j (Q_ij - 1{y_i = j})^2``.

    Args:
        Q: Probability matrix of shape ``(N, J)``.
        y: Integer class labels of shape ``(N,)`` in ``{0, ..., J-1}``.
        row_weights: Optional positive row weights of shape ``(N,)``.

    Returns:
        Mean (or weighted mean) multiclass Brier score.
    """
    Y = np.eye(Q.shape[1], dtype=np.float64)[y]
    row_brier = np.sum((Q - Y) ** 2, axis=1)
    if row_weights is not None:
        return float(np.average(row_brier, weights=row_weights))
    return float(np.mean(row_brier))


def nll_score(
    Q: np.ndarray,
    y: np.ndarray,
    row_weights: np.ndarray | None = None,
    eps: float = 1e-12,
) -> float:
    """Compute multiclass negative log-likelihood (log loss).

    Args:
        Q: Probability matrix of shape ``(N, J)``.
        y: Integer class labels of shape ``(N,)`` in ``{0, ..., J-1}``.
        row_weights: Optional positive row weights of shape ``(N,)``.
        eps: Clipping floor for probabilities.

    Returns:
        Mean (or weighted mean) negative log-likelihood.
    """
    Q_safe = np.clip(Q, eps, 1.0)
    Q_safe = Q_safe / Q_safe.sum(axis=1, keepdims=True)
    row_nll = -np.log(Q_safe[np.arange(Q.shape[0]), y])
    if row_weights is not None:
        return float(np.average(row_nll, weights=row_weights))
    return float(np.mean(row_nll))
