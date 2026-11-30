"""Property-based tests verifying mathematical invariants across random inputs."""

from __future__ import annotations

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from rank_preserving_calibration import calibrate, diagnose


@st.composite
def _problem(draw):
    N = draw(st.integers(min_value=3, max_value=14))
    J = draw(st.integers(min_value=2, max_value=5))
    seed = draw(st.integers(min_value=0, max_value=10_000))
    rng = np.random.default_rng(seed)
    P = rng.dirichlet(np.ones(J), size=N)
    targets = rng.dirichlet(np.full(J, 2.0))
    weighted = draw(st.booleans())
    w = rng.uniform(0.5, 10.0, size=N) if weighted else None
    return P, targets, w


@given(data=_problem())
@settings(max_examples=25, deadline=None)
def test_strict_kl_invariants(data):
    P, targets, w = data
    res = calibrate(P, targets, row_weights=w)
    assert res.converged
    assert res.max_row_error < 1e-6
    assert res.max_marginal_error < 1e-6
    assert res.max_rank_violation < 1e-5
    assert res.rank_preservation_pct == 100.0
    assert np.all(res.probs >= 0.0)


@given(data=_problem())
@settings(max_examples=25, deadline=None)
def test_soft_kl_and_diagnose_invariants(data):
    P, targets, w = data
    diag = diagnose(P, targets, row_weights=w)
    res = calibrate(P, targets, rank_penalty=1.0, row_weights=w)
    assert res.converged
    assert res.max_marginal_error < 1e-6
    assert res.l1_rank_violation <= diag.l1_rank_violation + 1e-4
