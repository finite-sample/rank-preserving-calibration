"""Tests for calibrate(): KL, Euclidean QP, IPF, ties, row_weights, and oracles."""

from __future__ import annotations

import cvxpy as cp
import numpy as np
import pytest

import rank_preserving_calibration as rpc
from rank_preserving_calibration import CalibrationError, calibrate


def _shifted_problem(
    n_rows: int = 20, n_classes: int = 4, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    P = rng.dirichlet(np.ones(n_classes), size=n_rows)
    shift = np.linspace(1.6, 0.5, n_classes)
    target_shares = P.mean(axis=0) * shift
    target_shares /= target_shares.sum()
    return P, target_shares


def _cvxpy_kl_oracle(
    R: np.ndarray,
    A: np.ndarray,
    target_shares: np.ndarray,
    *,
    lam: float | None = None,
    row_weights: np.ndarray | None = None,
) -> np.ndarray:
    N, J = R.shape
    w = np.ones(N) if row_weights is None else np.asarray(row_weights, dtype=float)
    w_share = w / w.sum()
    w_mean1 = w_share * N

    Q = cp.Variable((N, J), nonneg=True)
    cons: list = [
        cp.sum(Q, axis=1) == 1.0,
        w_share @ Q == target_shares,
    ]
    slacks = []
    for j in range(J):
        _, inv = np.unique(A[:, j], return_inverse=True)
        K = int(inv.max()) + 1
        if K <= 1:
            continue
        if K == N:
            order = np.argsort(A[:, j], kind="mergesort")
            if lam is None:
                cons.append(Q[order[:-1], j] <= Q[order[1:], j])
            else:
                v = cp.Variable(N - 1, nonneg=True)
                cons.append(Q[order[:-1], j] - Q[order[1:], j] <= v)
                slacks.append(cp.sum(v))
        else:
            u = cp.Variable(K - 1)
            if K > 2:
                cons.append(u[:-1] <= u[1:])
            for i in range(N):
                kb = int(inv[i])
                if kb < K - 1:
                    if lam is None:
                        cons.append(Q[i, j] <= u[kb])
                    else:
                        v = cp.Variable(nonneg=True)
                        cons.append(Q[i, j] - u[kb] <= v)
                        slacks.append(v)
                if kb > 0:
                    if lam is None:
                        cons.append(u[kb - 1] <= Q[i, j])
                    else:
                        v = cp.Variable(nonneg=True)
                        cons.append(u[kb - 1] - Q[i, j] <= v)
                        slacks.append(v)

    kl_term = cp.sum(cp.multiply(w_mean1[:, None], cp.kl_div(Q, R)))
    obj = kl_term if lam is None else kl_term + lam * sum(slacks)
    prob = cp.Problem(cp.Minimize(obj), cons)
    prob.solve(solver=cp.CLARABEL, tol_gap_abs=1e-10, tol_gap_rel=1e-10, tol_feas=1e-10)
    assert Q.value is not None
    return np.asarray(Q.value, dtype=float)


class TestCalibrateKL:
    def test_strict_kl_matches_cvxpy_oracle(self):
        P, targets = _shifted_problem(n_rows=18, n_classes=3, seed=1)
        res = calibrate(P, targets)
        expected = _cvxpy_kl_oracle(P, P, targets, lam=None)

        assert res.converged
        assert res.max_row_error < 1e-7
        assert res.max_marginal_error < 1e-7
        assert res.max_rank_violation < 1e-6
        assert res.rank_preservation_pct == 100.0
        np.testing.assert_allclose(res.probs, expected, atol=1e-5)

    def test_soft_kl_matches_cvxpy_oracle(self):
        P, targets = _shifted_problem(n_rows=18, n_classes=3, seed=2)
        res = calibrate(P, targets, rank_penalty=1.5)
        expected = _cvxpy_kl_oracle(P, P, targets, lam=1.5)

        assert res.converged
        assert res.max_row_error < 1e-7
        assert res.max_marginal_error < 1e-7
        np.testing.assert_allclose(res.probs, expected, atol=1e-5)

    def test_inf_rank_penalty_matches_none(self):
        P, targets = _shifted_problem(n_rows=12, n_classes=3, seed=3)
        res_none = calibrate(P, targets, rank_penalty=None)
        res_inf = calibrate(P, targets, rank_penalty=float("inf"))
        np.testing.assert_allclose(res_none.probs, res_inf.probs, atol=1e-6)

    def test_zero_rank_penalty_is_ipf(self):
        P, targets = _shifted_problem(n_rows=20, n_classes=4, seed=4)
        res_zero = calibrate(P, targets, rank_penalty=0.0)
        diag = rpc.diagnose(P, targets)

        assert res_zero.converged
        np.testing.assert_allclose(res_zero.probs, diag.ipf_probs, atol=1e-7)

    def test_anchor_reference_decoupling(self):
        P, targets = _shifted_problem(n_rows=16, n_classes=3, seed=5)
        R = rpc.apply_temperature(P, 2.0)
        res = calibrate(P, targets, reference=R, anchor=P, rank_penalty=1.0)
        expected = _cvxpy_kl_oracle(R, P, targets, lam=1.0)

        assert res.converged
        np.testing.assert_allclose(res.probs, expected, atol=1e-5)

    def test_zero_target_and_zero_reference_entries(self):
        P = np.array(
            [
                [0.8, 0.2, 0.0],
                [0.5, 0.3, 0.2],
                [0.2, 0.5, 0.3],
                [0.1, 0.4, 0.5],
            ]
        )
        targets = np.array([0.4, 0.4, 0.2])
        res = calibrate(P, targets)
        assert res.converged
        assert res.probs[0, 2] < 1e-8
        assert res.max_rank_violation < 1e-6

        # Zero target class under IPF
        res_ipf = calibrate(P, np.array([0.6, 0.4, 0.0]), rank_penalty=0.0)
        assert res_ipf.converged
        np.testing.assert_allclose(res_ipf.probs[:, 2], 0.0, atol=1e-12)

    def test_infeasible_zero_reference_raises(self):
        # High-ranked anchor entry has R == 0 while target needs positive mass.
        P = np.array([[0.1, 0.9], [0.5, 0.5], [0.9, 0.1]])
        R = np.array([[0.1, 0.9], [0.5, 0.5], [0.0, 1.0]])
        with pytest.raises(CalibrationError):
            calibrate(P, np.array([0.5, 0.5]), reference=R, anchor=P)


class TestTiesAndRowWeights:
    def test_weak_ties_permutation_invariant_and_beats_stable(self):
        rng = np.random.default_rng(10)
        P = np.round(rng.dirichlet(np.ones(4), size=24), 1)
        P = np.maximum(P, 0.05)
        P /= P.sum(axis=1, keepdims=True)
        targets = np.array([0.45, 0.25, 0.20, 0.10])

        res_weak = calibrate(P, targets, ties="weak")
        res_stable = calibrate(P, targets, ties="stable")
        assert res_weak.converged
        assert res_stable.converged
        assert res_weak.kl_divergence <= res_stable.kl_divergence + 1e-6

        perm = rng.permutation(len(P))
        res_perm = calibrate(P[perm], targets, ties="weak")
        inv_perm = np.argsort(perm)
        np.testing.assert_allclose(res_weak.probs, res_perm.probs[inv_perm], atol=1e-5)

        # Soft with ties matches oracle
        res_soft = calibrate(P, targets, rank_penalty=1.0, ties="weak")
        expected = _cvxpy_kl_oracle(P, P, targets, lam=1.0)
        np.testing.assert_allclose(res_soft.probs, expected, atol=1e-4)

        # Stable soft with ties runs cleanly
        res_st_soft = calibrate(P, targets, rank_penalty=1.0, ties="stable")
        assert res_st_soft.converged

    def test_constant_column_and_single_row(self):
        P = np.array([[0.5, 0.3, 0.2], [0.5, 0.2, 0.3], [0.5, 0.1, 0.4]])
        res = calibrate(P, np.array([0.4, 0.3, 0.3]))
        assert res.converged
        assert res.max_rank_violation < 1e-6

        res1 = calibrate(np.array([[0.7, 0.3]]), np.array([0.2, 0.8]))
        assert res1.converged
        np.testing.assert_allclose(res1.probs, [[0.2, 0.8]], atol=1e-7)

    def test_weighted_kl_matches_replicated_rows(self):
        rng = np.random.default_rng(123)
        P = rng.dirichlet(np.ones(4), size=12)
        counts = np.array([1, 3, 2, 5, 1, 4, 2, 1, 3, 2, 6, 2], dtype=float)
        targets = np.array([0.35, 0.25, 0.25, 0.15])

        P_rep = np.repeat(P, counts.astype(int), axis=0)
        res_w = calibrate(P, targets, row_weights=counts)
        res_rep = calibrate(P_rep, targets)

        assert res_w.converged
        assert res_rep.converged
        assert np.isclose(res_w.kl_divergence, res_rep.kl_divergence, rtol=1e-4)
        starts = np.cumsum(np.r_[0, counts[:-1].astype(int)])
        np.testing.assert_allclose(res_w.probs, res_rep.probs[starts], atol=1e-5)

        # Weighted soft matches CVXPY oracle
        res_w_soft = calibrate(P, targets, rank_penalty=1.5, row_weights=counts)
        expected = _cvxpy_kl_oracle(P, P, targets, lam=1.5, row_weights=counts)
        np.testing.assert_allclose(res_w_soft.probs, expected, atol=1e-5)

    def test_weight_scale_invariance(self):
        P, targets = _shifted_problem(n_rows=14, n_classes=4, seed=9)
        rng = np.random.default_rng(9)
        shares = rng.dirichlet(np.ones(14))
        counts = shares * 100_000.0

        for rp in (None, 0.0, 1.5):
            r_s = calibrate(P, targets, rank_penalty=rp, row_weights=shares)
            r_c = calibrate(P, targets, rank_penalty=rp, row_weights=counts)
            assert r_s.converged
            assert r_c.converged
            np.testing.assert_allclose(r_s.probs, r_c.probs, atol=1e-5)
            assert np.isclose(r_s.kl_divergence, r_c.kl_divergence, rtol=1e-4)


class TestCalibrateEuclidean:
    def test_euclidean_strict_soft_unconstrained_and_weighted(self):
        P, targets = _shifted_problem(n_rows=15, n_classes=3, seed=21)
        w = np.linspace(1.0, 5.0, 15)

        res_strict = calibrate(P, targets, loss="euclidean", row_weights=w)
        assert res_strict.converged
        assert res_strict.max_rank_violation < 1e-6
        assert res_strict.max_marginal_error < 1e-6

        res_soft = calibrate(
            P, targets, rank_penalty=1.0, loss="euclidean", row_weights=w
        )
        assert res_soft.converged
        assert res_soft.max_marginal_error < 1e-6

        res_unc = calibrate(
            P, targets, rank_penalty=0.0, loss="euclidean", row_weights=w
        )
        assert res_unc.converged
        assert res_unc.max_marginal_error < 1e-6

        # Ties with Euclidean QP
        P_ties = np.round(P, 1)
        P_ties = np.maximum(P_ties, 0.05)
        P_ties /= P_ties.sum(axis=1, keepdims=True)
        res_t = calibrate(P_ties, targets, loss="euclidean", ties="weak")
        assert res_t.converged
        assert res_t.max_rank_violation < 1e-6


class TestSolverFallbacksAndErrors:
    def test_strict_kl_fallback_and_failure(self, monkeypatch):
        import rank_preserving_calibration.api as api_mod

        P, targets = _shifted_problem(n_rows=10, n_classes=3, seed=31)
        real_solve = api_mod.solve_kl

        def bad_solve(*args, **kwargs):
            Q, iters, achieved = real_solve(*args, **kwargs)
            Q = Q.copy()
            Q[0] *= 1.01
            return Q, iters, achieved

        monkeypatch.setattr(api_mod, "solve_kl", bad_solve)
        with pytest.raises(CalibrationError, match="could not certify"):
            calibrate(P, targets)

    def test_kl_and_qp_solver_failure_raises(self, monkeypatch):
        import clarabel

        P, targets = _shifted_problem(n_rows=8, n_classes=3, seed=32)

        class FakeSol:
            status = "MaxIterations"
            x = np.zeros(500)
            iterations = 1

        class FakeSolver:
            def __init__(self, *args, **kwargs):
                pass

            def solve(self):
                return FakeSol()

        monkeypatch.setattr(clarabel, "DefaultSolver", FakeSolver)
        with pytest.raises(CalibrationError, match="KL solver returned status"):
            calibrate(P, targets, rank_penalty=1.0)
        with pytest.raises(CalibrationError, match="Euclidean QP solver returned"):
            calibrate(P, targets, loss="euclidean")
