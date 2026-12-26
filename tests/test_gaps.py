"""Check the closed form and secondary optimization against all-pairs programs."""

from itertools import permutations

import cvxpy as cp
import numpy as np
import pytest

import rank_preserving_calibration as rpc
from rank_preserving_calibration import CalibrationError, preserve_gaps


@pytest.mark.parametrize("seed", range(8))
def test_independent_oracle(seed):
    rng = np.random.default_rng(seed)
    p = rng.dirichlet(np.ones(4), size=7)
    if seed % 2:
        p[1] = p[0]
    weights = rng.dirichlet(np.ones(len(p)))
    shares = rng.dirichlet(np.ones(4))
    ref = rng.dirichlet(np.ones(4), size=len(p))
    q = cp.Variable(p.shape, nonneg=True)
    r = cp.Variable()
    constraints = [cp.sum(q, axis=1) == 1, weights @ q == shares, r <= 1, r >= 0]
    for j in range(p.shape[1]):
        hi, lo = np.where(p[:, j, None] > p[:, j])
        constraints.append(q[hi, j] - q[lo, j] >= r * (p[hi, j] - p[lo, j]))
    lp = cp.Problem(cp.Maximize(r), constraints)
    optimum = lp.solve(solver="CLARABEL")
    result = preserve_gaps(p, shares, row_weights=weights)
    assert result.retention == pytest.approx(optimum, abs=1e-7)
    np.testing.assert_allclose(weights @ result.probs, shares, atol=1e-12)
    np.testing.assert_allclose(
        np.diff(result.probs, axis=0), result.retention * np.diff(p, axis=0), atol=1e-12
    )
    loss = weights @ cp.sum(cp.square(q - ref), axis=1)
    problem = cp.Problem(cp.Minimize(loss), [*constraints, r == result.retention])
    best = problem.solve(solver="CLARABEL")
    adjusted = preserve_gaps(p, shares, row_weights=weights, reference=ref)
    actual = weights @ np.sum((adjusted.probs - ref) ** 2, axis=1)
    assert actual == pytest.approx(best, abs=1e-7)
    assert actual <= weights @ np.sum((result.probs - ref) ** 2, axis=1) + 1e-7


def test_boundary_and_identity():
    p = np.array([[0.2, 0.6, 0.2], [0.2, 0.3, 0.5]])
    np.testing.assert_allclose(preserve_gaps(p, p.mean(0)).probs, p)
    result = preserve_gaps(p, [0, 0.5, 0.5])
    assert result.retention == 1
    np.testing.assert_allclose(result.probs[:, 0], 0)
    with pytest.raises(CalibrationError, match="Zero target"):
        preserve_gaps(p, [0.5, 0, 0.5])
    with pytest.raises(CalibrationError, match="sum"):
        preserve_gaps(p * 2, [0.1, 0.2, 0.7])


def test_bounds_against_enumeration():

    rng = np.random.default_rng(100)
    p, q = rng.dirichlet(np.ones(3), size=(2, 3))
    weights = [2, 1, 1]
    bounds = rpc.brier_gain_bounds(p, q, [0.5, 0.25, 0.25], row_weights=weights)
    gains = []
    for labels in set(permutations([0, 0, 1, 2])):
        truth = np.eye(3)[list(labels)]
        losses = [
            ((mat.repeat(weights, axis=0) - truth) ** 2).sum(1).mean() for mat in (p, q)
        ]
        gains.append(losses[0] - losses[1])
    np.testing.assert_allclose(bounds, [min(gains), max(gains)], atol=1e-10)


def test_adjusted_baseline_can_be_truth():
    p = np.array([[0.6, 0.1, 0.3], [0.2, 0.2, 0.6]])
    q = p[::-1]
    low, high = rpc.brier_gain_bounds(p, q, p.mean(0))
    assert low < 0 < high
    with pytest.raises(CalibrationError, match="shapes"):
        rpc.brier_gain_bounds(p, q[:1], p.mean(0))


def test_affine_gap_result_at_unit_boundary_can_be_scored():
    a = np.array([0.7, 0.07, 0.93])
    p = np.column_stack((a, 1 - a))
    target = [0.68, 0.32]
    fit = preserve_gaps(p, target)
    assert fit.probs.max() <= 1
    np.testing.assert_allclose(fit.probs.mean(0), target, atol=1e-12, rtol=0)
    ev = rpc.evaluate(fit.probs, p, target, y=[0, 1, 0])
    assert np.isfinite(ev.kl_divergence)
    assert ev.nll is not None
    assert ev.nll >= 0
