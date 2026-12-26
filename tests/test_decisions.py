"""Test the contracts users need when the true allocation is unknown."""

from itertools import permutations
from types import SimpleNamespace

import cvxpy as cp
import numpy as np
import pytest

import rank_preserving_calibration as rpc
from rank_preserving_calibration import CalibrationError


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_minimax_against_every_label_assignment(seed):
    # Integer margins let us enumerate the transportation vertices without
    # using either the library's constraint builder or its dual certificate.
    rng = np.random.default_rng(seed)
    A = rng.dirichlet(np.ones(3), 4)
    if seed % 2:
        A[1] = A[0]
    weights = np.array([1, 2, 1, 1])
    shares = np.array([0.4, 0.4, 0.2])
    B = rpc.diagnose(A, shares, row_weights=weights).ipf_probs
    adjusted = rpc.preserve_gaps(
        A, shares, row_weights=weights, reference=B, objective="minimax"
    )
    r = adjusted.retention
    Q = cp.Variable(A.shape, nonneg=True)
    t = cp.Variable()
    conditions = [cp.sum(Q, axis=1) == 1, weights @ Q == shares * weights.sum()]
    for col in range(3):
        hi, lo = np.where(A[:, None, col] > A[None, :, col])
        conditions.append(Q[hi, col] - Q[lo, col] >= r * (A[hi, col] - A[lo, col]))
    idx = np.repeat(np.arange(len(A)), weights)
    for labels in sorted(set(permutations([0, 0, 1, 1, 2]))):
        y = np.eye(3)[list(labels)]
        cost = cp.sum_squares(Q[idx] - y) - np.square(B[idx] - y).sum()
        conditions.append(cost <= len(labels) * t)
    optimum = cp.Problem(cp.Minimize(t), conditions).solve(solver="CLARABEL")
    worst, _ = rpc.brier_gain_bounds(B, adjusted.probs, shares, row_weights=weights)
    assert -worst == pytest.approx(optimum, abs=1e-7)
    np.testing.assert_allclose(adjusted.probs, Q.value, atol=1e-4)
    perm = [2, 0, 3, 1]
    other = rpc.preserve_gaps(
        A[perm],
        shares,
        row_weights=13 * weights[perm],
        reference=B[perm],
        objective="minimax",
    )
    np.testing.assert_allclose(other.probs, adjusted.probs[perm], atol=5e-6)


def test_cost_and_resolution():
    p = np.random.default_rng(28).dirichlet([1, 1, 1], 5)
    shares = [0.5, 0.2, 0.3]
    b = rpc.diagnose(p, shares).ipf_probs
    close = rpc.preserve_gaps(p, shares, reference=b)
    safe = rpc.preserve_gaps(p, shares, reference=b, objective="minimax")
    assert close.retention == safe.retention
    assert rpc.brier_gain_bounds(b, safe.probs, shares)[0] > (
        rpc.brier_gain_bounds(b, close.probs, shares)[0] + 0.009
    )
    flat = rpc.evaluate(np.tile(shares, (5, 1)), p, shares)
    assert flat.pairs == rpc.RankCounts(kept=0, tied=30, reversed=0)
    assert flat.rank_preservation_pct == 100
    assert rpc.evaluate(safe.probs, p, shares, tol=0).pairs.kept == 30


def test_unusable_inputs():
    p = np.array([[0.5, 0.5], [0.2, 0.8]])
    t = [0.5, 0.5]
    with pytest.raises(CalibrationError, match="objective"):
        rpc.preserve_gaps(p, t, objective="other")
    with pytest.raises(CalibrationError, match="requires"):
        rpc.preserve_gaps(p, t, objective="minimax")
    with pytest.raises(CalibrationError, match="reference"):
        rpc.preserve_gaps(p, t, reference=p[:1])
    with pytest.raises(CalibrationError, match="reference"):
        rpc.calibrate(p, t, reference=2 * p)
    with pytest.raises(CalibrationError, match="tol"):
        rpc.evaluate(p, p, t, tol=-0.1)
    with pytest.raises(CalibrationError, match="dynamic range"):
        rpc.preserve_gaps(p, t, row_weights=[1e-250, 1e250])
    no_support = [[1, 0], [1, 0]]
    with pytest.raises(CalibrationError, match="IPF"):
        rpc.diagnose(no_support, t)
    with pytest.raises(CalibrationError, match="IPF"):
        rpc.calibrate(no_support, t, rank_penalty=0)
    ev = rpc.evaluate(np.eye(2), np.eye(2)[::-1], t, y=[1, 0])
    assert np.isinf(ev.kl_divergence)
    assert np.isinf(ev.nll)


@pytest.mark.parametrize("success", [False, True])
def test_bad_transport_certificate(monkeypatch, success):
    from rank_preserving_calibration import _bounds

    result = SimpleNamespace(
        success=success,
        message="failed",
        fun=1,
        eqlin=SimpleNamespace(marginals=np.zeros(4)),
    )
    monkeypatch.setattr(_bounds, "linprog", lambda *args, **kwargs: result)
    with pytest.raises(CalibrationError, match=r"bound|certify"):
        rpc.brier_gain_bounds(np.eye(2), np.eye(2), [0.5, 0.5])


def test_solver_output_must_be_certified(monkeypatch):
    from rank_preserving_calibration import _gaps, api

    p = np.eye(2)
    shares = [0.5, 0.5]

    def bad_fit(*args, **kwargs):
        return np.full((2, 2), 0.5), 1

    monkeypatch.setattr(_gaps, "solve_qp", bad_fit)
    with pytest.raises(CalibrationError, match="strict score"):
        rpc.preserve_gaps(p, shares, reference=p)
    with pytest.raises(CalibrationError, match="margins"):
        rpc.preserve_gaps(p, [0.3, 0.7], reference=p)
    monkeypatch.setattr(api, "solve_qp", bad_fit)
    with pytest.raises(CalibrationError, match="certify"):
        rpc.calibrate(p, [0.3, 0.7], loss="euclidean")
    with pytest.raises(CalibrationError, match="Uncertified"):
        rpc.pareto(p, [0.3, 0.7], loss="euclidean", lambdas=[0])


def test_nearly_deterministic_ipf_preserves_odds():
    # With equal binary margins both diagonals must be equal. The cross
    # product ratio fixes that diagonal without using any optimizer.
    p = np.array([[0.99999, 0.00001], [0.00003, 0.99997]])
    odds = np.sqrt(p[0, 0] * p[1, 1] / (p[0, 1] * p[1, 0]))
    expected = np.array([[odds, 1], [1, odds]]) / (1 + odds)
    result = rpc.diagnose(p, [0.5, 0.5], tol=1e-11)
    np.testing.assert_allclose(result.ipf_probs, expected, rtol=0, atol=1e-11)
    scaled = p * result.multipliers
    np.testing.assert_allclose(
        scaled / scaled.sum(1, keepdims=True), expected, atol=1e-11
    )


def test_incompatible_joint_support():
    # Every row and column has support, but row 1 requires half the mass
    # to go to class 1, exceeding the target.
    p = np.array([[1.0, 0.0], [0.4, 0.6]])
    with pytest.raises(CalibrationError, match="IPF"):
        rpc.diagnose(p, [0.2, 0.8])
    with pytest.raises(CalibrationError, match="IPF"):
        rpc.calibrate(p, [0.2, 0.8], rank_penalty=0)


@pytest.mark.parametrize("error", ["order", "margin"])
def test_solver_retry_cannot_relax_public_guarantee(monkeypatch, error):
    from rank_preserving_calibration import api

    p = np.array([[0.6, 0.4], [0.4, 0.6]])
    # The first fit matches both margins but reverses both comparisons.
    q = np.array([[0.49999, 0.50001], [0.50001, 0.49999]])
    if error == "margin":
        q = p + np.array([0.00002, -0.00002])

    def relaxed_fit(*args, **kwargs):
        return q, 1, 1e-5

    monkeypatch.setattr(api, "solve_kl", relaxed_fit)
    with pytest.raises(CalibrationError, match="could not certify"):
        rpc.calibrate(p, [0.5, 0.5])


@pytest.mark.parametrize("retry_status", ["Solved", "InsufficientProgress"])
def test_soft_fit_retries_reduced_accuracy_before_accepting(monkeypatch, retry_status):
    from rank_preserving_calibration import _conic

    p = np.array([[0.6, 0.4], [0.4, 0.6]])

    calls = []
    reduced = p + np.array([[-1e-8, 1e-8], [1e-8, -1e-8]])

    def solve(*args, order_scale, **kwargs):
        calls.append(order_scale)
        if order_scale != 1.0:
            return p, retry_status, 10
        return reduced, "AlmostSolved", 5

    monkeypatch.setattr(_conic, "_solve_kl_once", solve)
    # The input itself matches the margins with zero KL and zero penalty.
    fit = rpc.calibrate(p, [0.5, 0.5], rank_penalty=1000)
    assert calls == [1.0, 1e4]
    expected = p if retry_status == "Solved" else reduced
    np.testing.assert_array_equal(fit.probs, expected)


def test_hard_fit_on_refitted_digits():
    # Split 11 of the repeated example stalled in both probability units
    # and basis points. A constant table witnesses feasibility.
    from sklearn.datasets import load_digits
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from threadpoolctl import threadpool_limits

    X, y = load_digits(return_X_y=True)
    train, pool = train_test_split(
        np.arange(len(y)), test_size=0.5, stratify=y, random_state=11
    )
    rng = np.random.default_rng(11)
    counts = np.array([50] * 3 + [12] * 7)
    rows = np.concatenate(
        [
            rng.choice(np.flatnonzero(y[pool] == j), n, replace=False)
            for j, n in enumerate(counts)
        ]
    )
    with threadpool_limits(limits=1):
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        model.fit(X[train], y[train])
        p = model.predict_proba(X[pool])[rows]
    target = counts / counts.sum()
    result = rpc.calibrate(p, target)
    q = result.probs
    np.testing.assert_allclose(q.mean(0), target, atol=1e-6, rtol=0)
    np.testing.assert_allclose(q.sum(1), 1, atol=1e-6, rtol=0)
    i, k = np.triu_indices(len(rows), 1)
    assert np.max((q[k] - q[i]) * np.sign(p[i] - p[k])) <= 1e-6
