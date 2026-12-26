"""Exact sparse conic solvers (KL exponential cone and Euclidean QP) via Clarabel."""

from __future__ import annotations

import clarabel
import numpy as np
import scipy.sparse as sp

from ._types import CalibrationError
from ._validation import normalized_weights


def _build_rank_blocks(
    anchor: np.ndarray,
    *,
    base_vars: int,
    ties: str,
    soft: bool,
) -> tuple[list[sp.csr_matrix], list[np.ndarray], int, int, int]:
    """Assemble sparse linear weak-order (or stable-sort) rank constraints.

    Variables are laid out as ``[base_vars | u (n_u) | v (n_v)]`` where ``u``
    are monotone tie-block boundaries and ``v >= 0`` are hinge slacks (present
    only when ``soft=True``). Every constraint row is written in ``A x <= 0``
    form so Clarabel's ``NonnegativeConeT`` enforces ``A x + s = 0, s >= 0``.

    Args:
        anchor: Score matrix of shape ``(N, J)`` fixing within-column order.
        base_vars: Number of leading solver variables before ``(u, v)``.
        ties: ``"weak"`` for permutation-invariant block-boundary constraints,
            or ``"stable"`` for legacy row-index tie ordering.
        soft: If True, relax each rank inequality with a non-negative slack.

    Returns:
        Tuple ``(blocks, b_parts, n_u, n_v, n_nonneg)``.
    """
    N, J = anchor.shape
    if N <= 1:
        return [], [], 0, 0, 0

    has_ties = ties == "weak" and any(
        len(np.unique(anchor[:, j])) < N for j in range(J)
    )

    if has_ties:
        ineq_q: list[int] = []
        ineq_u: list[int] = []
        ineq_sq: list[float] = []
        ineq_su: list[float] = []
        u_lo: list[int] = []
        u_hi: list[int] = []
        n_u = 0

        for j in range(J):
            _, inv = np.unique(anchor[:, j], return_inverse=True)
            K = int(inv.max()) + 1
            if K <= 1:
                continue
            for i in range(N):
                k_blk = int(inv[i])
                q_idx = i * J + j
                if k_blk < K - 1:
                    ineq_q.append(q_idx)
                    ineq_u.append(n_u + k_blk)
                    ineq_sq.append(1.0)
                    ineq_su.append(-1.0)
                if k_blk > 0:
                    ineq_q.append(q_idx)
                    ineq_u.append(n_u + k_blk - 1)
                    ineq_sq.append(-1.0)
                    ineq_su.append(1.0)
            for k_blk in range(K - 2):
                u_lo.append(n_u + k_blk)
                u_hi.append(n_u + k_blk + 1)
            n_u += K - 1

        n_ineq = len(ineq_q)
        n_mono = len(u_lo)
        n_v = n_ineq if soft else 0
        n_var = base_vars + n_u + n_v
        blocks: list[sp.csr_matrix] = []
        b_parts: list[np.ndarray] = []

        if n_ineq > 0:
            r_idx = np.arange(n_ineq)
            u_cols = base_vars + np.array(ineq_u, dtype=int)
            if soft:
                blocks.append(
                    sp.csr_matrix(
                        (
                            np.r_[ineq_sq, ineq_su, -np.ones(n_ineq)],
                            (
                                np.r_[r_idx, r_idx, r_idx],
                                np.r_[ineq_q, u_cols, base_vars + n_u + r_idx],
                            ),
                        ),
                        shape=(n_ineq, n_var),
                    )
                )
            else:
                blocks.append(
                    sp.csr_matrix(
                        (
                            np.r_[ineq_sq, ineq_su],
                            (np.r_[r_idx, r_idx], np.r_[ineq_q, u_cols]),
                        ),
                        shape=(n_ineq, n_var),
                    )
                )
            b_parts.append(np.zeros(n_ineq))

        if n_mono > 0:
            rm = np.arange(n_mono)
            blocks.append(
                sp.csr_matrix(
                    (
                        np.r_[np.ones(n_mono), -np.ones(n_mono)],
                        (
                            np.r_[rm, rm],
                            np.r_[
                                base_vars + np.array(u_lo, dtype=int),
                                base_vars + np.array(u_hi, dtype=int),
                            ],
                        ),
                    ),
                    shape=(n_mono, n_var),
                )
            )
            b_parts.append(np.zeros(n_mono))

        if soft and n_v > 0:
            rv = np.arange(n_v)
            blocks.append(
                sp.csr_matrix(
                    (-np.ones(n_v), (rv, base_vars + n_u + rv)),
                    shape=(n_v, n_var),
                )
            )
            b_parts.append(np.zeros(n_v))

        return blocks, b_parts, n_u, n_v, n_ineq + n_mono + n_v

    # Distinct scores per column (or legacy stable tie ordering).
    m = J * (N - 1)
    n_v = m if soft else 0
    n_var = base_vars + n_v
    orders = [np.argsort(anchor[:, j], kind="mergesort") for j in range(J)]
    lower = np.concatenate([orders[j][:-1] * J + j for j in range(J)])
    upper = np.concatenate([orders[j][1:] * J + j for j in range(J)])
    h = np.arange(m)

    blocks = []
    b_parts = []
    if soft:
        blocks.append(
            sp.csr_matrix(
                (
                    np.r_[np.ones(m), -np.ones(m), -np.ones(m)],
                    (np.r_[h, h, h], np.r_[lower, upper, base_vars + h]),
                ),
                shape=(m, n_var),
            )
        )
        blocks.append(
            sp.csr_matrix((-np.ones(m), (h, base_vars + h)), shape=(m, n_var))
        )
        b_parts.extend([np.zeros(m), np.zeros(m)])
        n_nonneg = 2 * m
    else:
        blocks.append(
            sp.csr_matrix(
                (np.r_[np.ones(m), -np.ones(m)], (np.r_[h, h], np.r_[lower, upper])),
                shape=(m, n_var),
            )
        )
        b_parts.append(np.zeros(m))
        n_nonneg = m

    return blocks, b_parts, 0, n_v, n_nonneg


def _clarabel_settings(tol: float, verbose: bool) -> object:
    settings = clarabel.DefaultSettings()  # type: ignore[attr-defined]
    settings.verbose = bool(verbose)
    settings.tol_gap_abs = tol
    settings.tol_gap_rel = tol
    settings.tol_feas = tol
    settings.reduced_tol_gap_abs = 100.0 * tol
    settings.reduced_tol_gap_rel = 100.0 * tol
    settings.reduced_tol_feas = 100.0 * tol
    return settings


def _solve_kl_once(
    reference: np.ndarray,
    anchor: np.ndarray,
    target_shares: np.ndarray,
    *,
    lam: float | None,
    row_weights: np.ndarray | None,
    ties: str,
    tol: float,
    verbose: bool,
    order_scale: float = 1.0,
) -> tuple[np.ndarray, str, int]:
    """Solve the weighted KL exponential-cone program at one tolerance."""
    N, J = reference.shape
    n = N * J
    r = reference.reshape(-1)
    zero_r = np.flatnonzero(r == 0)
    pos_r = np.flatnonzero(r > 0)

    # Mean-1 row weights keep the KL term O(N), matching the O(N) hinge sum so
    # rank_penalty has identical scale across N and raw vs normalized weights.
    w_share = normalized_weights(row_weights, N)
    w_mean1 = w_share * N
    M_mean1 = target_shares * N
    w_rep = np.repeat(w_mean1, J)

    soft = lam is not None
    rank_blocks, rank_b, n_u, n_v, n_nonneg = _build_rank_blocks(
        anchor, base_vars=2 * n, ties=ties, soft=soft
    )
    n_var = 2 * n + n_u + n_v

    blocks: list[sp.csr_matrix] = []
    b_parts: list[np.ndarray] = []

    # Zero cone: simplex row sums, weighted column sums, and q = t = 0 where r = 0.
    k = np.arange(n)
    blocks.append(sp.csr_matrix((np.ones(n), (k // J, k)), shape=(N, n_var)))
    b_parts.append(np.ones(N))
    blocks.append(sp.csr_matrix((w_rep, (k % J, k)), shape=(J, n_var)))
    b_parts.append(M_mean1)
    z = zero_r.size
    if z > 0:
        blocks.append(
            sp.csr_matrix(
                (np.ones(2 * z), (np.arange(2 * z), np.r_[zero_r, n + zero_r])),
                shape=(2 * z, n_var),
            )
        )
        b_parts.append(np.zeros(2 * z))
    n_zero = N + J + 2 * z

    if order_scale != 1.0:
        # Near-deterministic scores put many active order constraints close
        # to zero. Rescale their residuals on retry. Every
        # right-hand side here is zero, so the feasible set is unchanged.
        rank_blocks = [order_scale * block for block in rank_blocks]
    blocks.extend(rank_blocks)
    b_parts.extend(rank_b)

    # Exponential cones: (-t_ij, q_ij, 1) in K_exp for every positive r_ij.
    e = pos_r.size
    rows = 3 * np.arange(e)
    blocks.append(
        sp.csr_matrix(
            (
                np.r_[np.ones(e), -np.ones(e)],
                (np.r_[rows, rows + 1], np.r_[n + pos_r, pos_r]),
            ),
            shape=(3 * e, n_var),
        )
    )
    b_exp = np.zeros(3 * e)
    b_exp[2::3] = 1.0
    b_parts.append(b_exp)

    A_mat = sp.vstack(blocks, format="csc")
    b_vec = np.concatenate(b_parts)

    log_r = np.zeros(n)
    log_r[pos_r] = np.log(r[pos_r])
    c = np.zeros(n_var)
    c[:n] = -w_rep * log_r
    c[n : 2 * n] = w_rep
    if soft and n_v > 0:
        c[2 * n + n_u :] = float(lam)  # type: ignore[arg-type]

    cones: list[object] = [clarabel.ZeroConeT(n_zero)]  # type: ignore[attr-defined]
    if n_nonneg > 0:
        cones.append(clarabel.NonnegativeConeT(n_nonneg))  # type: ignore[attr-defined]
    cones.extend([clarabel.ExponentialConeT()] * e)  # type: ignore[attr-defined]

    solver = clarabel.DefaultSolver(  # type: ignore[attr-defined]
        sp.csc_matrix((n_var, n_var)),
        c,
        A_mat,
        b_vec,
        cones,
        _clarabel_settings(tol, verbose),
    )
    sol = solver.solve()
    Q = np.clip(np.asarray(sol.x[:n], dtype=float), 0.0, 1.0).reshape(N, J)
    Q[reference == 0] = 0
    return Q, str(sol.status), int(getattr(sol, "iterations", 0) or 0)


def solve_kl(
    reference: np.ndarray,
    anchor: np.ndarray,
    target_shares: np.ndarray,
    *,
    lam: float | None,
    row_weights: np.ndarray | None,
    ties: str,
    tol: float,
    verbose: bool,
) -> tuple[np.ndarray, int, float]:
    """Solve the weighted KL conic program, relaxing solver tolerance if needed.

    Args:
        reference: Reference probability matrix ``R`` of shape ``(N, J)``.
        anchor: Ranking anchor matrix ``A`` of shape ``(N, J)``.
        target_shares: Target class shares summing to ``1.0``.
        lam: Soft rank penalty, or ``None`` for strict weak-order enforcement.
        row_weights: Optional positive row weights of shape ``(N,)``.
        ties: ``"weak"`` or ``"stable"``.
        tol: Target interior-point tolerance.
        verbose: Whether to print Clarabel solver logs.

    Returns:
        Tuple ``(Q, iterations, achieved_tol)``.

    Raises:
        CalibrationError: If Clarabel fails to converge down to ``1e4 * tol``.
    """
    status = ""
    reduced = None
    # If both endpoints stall, bisect the log scale. Small changes in
    # the input can change where the interior-point solver stalls.
    attempts = (
        (tol, 1.0),
        (tol, 1e4),
        (tol, 1e2),
        (tol, 1e3),
        (tol, 1e1),
        (100 * tol, 1e4),
        (1e4 * tol, 1e4),
    )
    for index, (attempt, scale) in enumerate(attempts):
        Q, status, iterations = _solve_kl_once(
            reference,
            anchor,
            target_shares,
            lam=lam,
            row_weights=row_weights,
            ties=ties,
            tol=attempt,
            verbose=verbose,
            order_scale=scale,
        )
        if status == "Solved":
            return Q, iterations, attempt
        # A small constraint residual can dominate the objective at large
        # penalties. Retry in basis points before accepting reduced accuracy.
        if index == 0 and status == "AlmostSolved":
            reduced = Q, iterations, attempt
        elif reduced is not None:
            return reduced
        elif status == "AlmostSolved":
            return Q, iterations, attempt
    raise CalibrationError(
        f"KL solver returned status {status!r} down to tolerance {1e4 * tol:.0e}. "
        "Check that reference is positive wherever target_shares requires mass."
    )


def solve_qp(
    reference: np.ndarray,
    anchor: np.ndarray,
    target_shares: np.ndarray,
    *,
    lam: float | None,
    row_weights: np.ndarray | None,
    ties: str,
    tol: float,
    verbose: bool,
    gap_fraction: float = 0.0,
    minimax: bool = False,
) -> tuple[np.ndarray, int]:
    """Solve the weighted Euclidean QP projection via Clarabel.

    Minimizes ``0.5 * sum_{i,j} w_mean1[i] * (Q_ij - R_ij)^2 (+ lam * sum v_r)``
    over the weighted transportation polytope with optional rank constraints.

    Args:
        reference: Reference probability matrix ``R`` of shape ``(N, J)``.
        anchor: Ranking anchor matrix ``A`` of shape ``(N, J)``.
        target_shares: Target class shares summing to ``1.0``.
        lam: ``None`` for strict rank preservation, ``0.0`` for unconstrained
            Euclidean projection, or positive float for soft rank penalty.
        row_weights: Optional positive row weights of shape ``(N,)``.
        ties: ``"weak"`` or ``"stable"``.
        tol: Target interior-point tolerance.
        verbose: Whether to print Clarabel solver logs.
        gap_fraction: Minimum retained fraction of each strict anchor gap.
        minimax: Minimize worst possible Brier cost over the given margins.

    Returns:
        Tuple ``(Q, iterations)``.

    Raises:
        CalibrationError: If Clarabel fails to solve the QP.
    """
    N, J = reference.shape
    n = N * J
    w_share = normalized_weights(row_weights, N)
    w_mean1 = w_share * N
    M_mean1 = target_shares * N
    w_rep = np.repeat(w_mean1, J)

    base = n + N + J if minimax else n
    unconstrained = lam is not None and lam == 0.0
    if unconstrained:
        rank_blocks: list[sp.csr_matrix] = []
        rank_b: list[np.ndarray] = []
        n_u = 0
        n_v = 0
        n_rank_nonneg = 0
    else:
        rank_blocks, rank_b, n_u, n_v, n_rank_nonneg = _build_rank_blocks(
            anchor, base_vars=base, ties=ties, soft=(lam is not None)
        )
        # Impose the same order on Q - r * anchor, including across tie blocks.
        if gap_fraction:
            for block, rhs in zip(rank_blocks, rank_b, strict=True):
                rhs += block[:, :n] @ (gap_fraction * anchor.ravel())
    n_var = base + n_u + n_v

    k = np.arange(n)
    blocks: list[sp.csr_matrix] = [
        sp.csr_matrix((np.ones(n), (k // J, k)), shape=(N, n_var)),
        sp.csr_matrix((w_rep, (k % J, k)), shape=(J, n_var)),
    ]
    b_parts: list[np.ndarray] = [np.ones(N), M_mean1]
    n_zero = N + J

    # Non-negativity Q >= 0 written as -Q <= 0, plus rank inequalities.
    blocks.append(sp.csr_matrix((-np.ones(n), (k, k)), shape=(n, n_var)))
    b_parts.append(np.zeros(n))
    blocks.extend(rank_blocks)
    b_parts.extend(rank_b)
    n_nonneg = n + n_rank_nonneg

    if minimax:
        # Dual of max_X <B-Q, X> over tables with the known margins.
        # One row and one class price suffice: Q_ij + u_i + v_j >= B_ij.
        cols = np.r_[k, n + k // J, n + N + k % J]
        blocks.append(
            sp.csr_matrix((-np.ones(3 * n), (np.tile(k, 3), cols)), shape=(n, n_var))
        )
        b_parts.append(-reference.ravel())
        n_nonneg += n

    A_mat = sp.vstack(blocks, format="csc")
    b_vec = np.concatenate(b_parts)

    # Objective: 0.5 * x^T P x + q^T x.
    P_diag = np.zeros(n_var)
    P_diag[:n] = w_rep
    P_mat = sp.diags(P_diag, format="csc")

    q_vec = np.zeros(n_var)
    if minimax:
        q_vec[n:base] = np.r_[w_mean1, M_mean1]
    else:
        q_vec[:n] = -w_rep * reference.reshape(-1)
    if lam is not None and lam > 0.0 and n_v > 0:
        q_vec[base + n_u :] = float(lam)

    cones = [
        clarabel.ZeroConeT(n_zero),  # type: ignore[attr-defined]
        clarabel.NonnegativeConeT(n_nonneg),  # type: ignore[attr-defined]
    ]
    status = ""
    for attempt in (tol, 100.0 * tol, 1e4 * tol):
        solver = clarabel.DefaultSolver(  # type: ignore[attr-defined]
            P_mat, q_vec, A_mat, b_vec, cones, _clarabel_settings(attempt, verbose)
        )
        sol = solver.solve()
        status = str(sol.status)
        if status in ("Solved", "AlmostSolved"):
            Q = np.clip(np.asarray(sol.x[:n], dtype=float), 0.0, 1.0).reshape(N, J)
            if minimax:
                # Reprice rows at the returned Q. The resulting feasible
                # transport dual bounds the cost independently of solver status.
                v = np.asarray(sol.x[n + N : base])
                u = (reference - Q - v).max(axis=1)
                upper = w_share @ (0.5 * (Q**2).sum(1) + u) + target_shares @ v
                if not abs(upper - sol.obj_val_dual / N) <= 1e-7:
                    continue
            return Q, int(getattr(sol, "iterations", 0) or 0)

    raise CalibrationError(
        f"Euclidean QP solver returned status {status!r} down to tolerance "
        f"{1e4 * tol:.0e}."
    )
