"""Tests for diagnose(), pareto(), evaluate(), temperature scaling, and validation."""

from __future__ import annotations

import numpy as np
import pytest

from rank_preserving_calibration import (
    CalibrationError,
    apply_temperature,
    calibrate,
    diagnose,
    evaluate,
    fit_temperature,
    pareto,
)
from rank_preserving_calibration._metrics import (
    find_worst_reversals,
    rank_counts,
)


def _brute_force_reversals(
    Q: np.ndarray, A: np.ndarray, tol: float = 1e-6
) -> tuple[int, int, float]:
    n_rev = 0
    n_tot = 0
    for j in range(Q.shape[1]):
        ai = A[:, j][:, None]
        aj = A[:, j][None, :]
        strict = ai < aj
        n_tot += int(strict.sum())
        qi = Q[:, j][:, None]
        qj = Q[:, j][None, :]
        n_rev += int((strict & (qi > qj + tol)).sum())
    pct = 100.0 if n_tot == 0 else 100.0 * (n_tot - n_rev) / n_tot
    return n_rev, n_tot, pct


@pytest.mark.parametrize("tol", [0.0, 1e-6, 0.125])
def test_rank_reversals_with_ties_and_threshold_equality(tol):
    A = np.array([[2, 1], [1, 1], [1, 1], [3, 1], [2, 1]])
    Q = np.array([[0.5, 0.5], [0.625, 0.375], [0.75, 0.25], [0.5, 0.5], [0.25, 0.75]])
    counts = rank_counts(Q, A, tol=tol)
    assert (counts.reversed, counts.total, counts.weak_pct) == _brute_force_reversals(
        Q, A, tol
    )
    assert counts.kept == _brute_force_reversals(Q, -A, tol)[0]


def test_worst_reversal_ties_and_threshold():
    A = np.array([[2, 1], [1, 1], [1, 1], [3, 1], [2, 1], [4, 1]])
    Q = np.array([[0.5], [0.75], [0.75], [0.5], [0.875], [0.75]])
    Q = np.column_stack((Q, 1 - Q))
    examples = find_worst_reversals(Q, A, tol=0.125)
    assert [(e.higher_idx, e.lower_idx, e.gap) for e in examples] == [
        (3, 4, 0.375),
        (0, 1, 0.25),
    ]
    assert find_worst_reversals(Q, A, tol=0.125, top_k=1) == examples[:1]


def test_equal_gaps_keep_first_row_at_cutoff():
    A = np.array([[1], [2], [2], [3]])
    Q = np.array([[0.75], [0.25], [0.25], [0.25]])
    examples = find_worst_reversals(Q, A, top_k=2)
    assert [(e.higher_idx, e.lower_idx) for e in examples] == [(1, 0), (2, 0)]


class TestDiagnose:
    def test_binary_has_zero_reversals(self):
        rng = np.random.default_rng(0)
        P = rng.dirichlet([1.0, 1.0], size=40)
        diag = diagnose(P, [0.8, 0.2])
        assert diag.n_reversed_pairs == 0
        assert diag.rank_preservation_pct == 100.0
        assert diag.max_rank_violation < 1e-10
        assert diag.worst_reversals == []

    def test_three_class_reversal_and_exact_fenwick_count(self):
        # Worked example from the paper + extra rows with ties.
        P = np.array(
            [
                [0.51, 0.48, 0.01],
                [0.49, 0.02, 0.49],
                [0.49, 0.20, 0.31],
                [0.20, 0.70, 0.10],
                [0.10, 0.10, 0.80],
            ]
        )
        targets = np.array([0.10, 0.80, 0.10])
        diag = diagnose(P, targets, top_k=3)

        bf_rev, _, bf_pct = _brute_force_reversals(diag.ipf_probs, P, tol=1e-6)
        assert diag.n_reversed_pairs == bf_rev
        assert diag.n_reversed_pairs > 0
        assert np.isclose(diag.rank_preservation_pct, bf_pct)
        assert 0.0 < diag.l1_shift <= 2.0
        assert len(diag.worst_reversals) <= 3
        assert diag.worst_reversals[0].gap == pytest.approx(
            diag.max_rank_violation, abs=1e-6
        )
        # Verify Proposition 1(b): pairwise odds ratios strictly preserved by IPF.
        Q = diag.ipf_probs
        ratio_p = P[:, 0] / P[:, 2]
        ratio_q = Q[:, 0] / Q[:, 2]
        assert np.allclose(ratio_q / ratio_p, ratio_q[0] / ratio_p[0], rtol=1e-6)

        # top_k=0 returns empty list
        assert diagnose(P, targets, top_k=0).worst_reversals == []

    def test_constant_matrix_diagnose(self):
        P = np.full((5, 3), 1.0 / 3.0)
        diag = diagnose(P, [0.5, 0.3, 0.2])
        assert diag.n_reversed_pairs == 0
        assert diag.rank_preservation_pct == 100.0
        assert diag.worst_reversals == []

    def test_zero_row_ipf_edge(self):
        P = np.array([[0.5, 0.5, 0.0], [0.2, 0.8, 0.0], [0.7, 0.3, 0.0]])
        diag = diagnose(P, [0.4, 0.6, 0.0])
        np.testing.assert_allclose(diag.ipf_probs[:, 2], 0.0)
        assert diag.multipliers[2] == 0.0


class TestPareto:
    def test_default_pareto_is_monotone(self):
        rng = np.random.default_rng(11)
        P = rng.dirichlet(np.ones(3), size=16)
        targets = np.array([0.15, 0.60, 0.25])
        frontier = pareto(P, targets, lambdas=[0.0, 0.5, 2.0, 10.0, float("inf")])

        assert frontier.lambdas == [0.0, 0.5, 2.0, 10.0, float("inf")]
        assert len(frontier.probs) == 5
        assert np.all(np.diff(frontier.kl_divergences) >= -1e-5)
        assert np.all(np.diff(frontier.l1_rank_violations) <= 1e-5)
        assert frontier.max_rank_violations[-1] < 1e-6

    def test_default_grid_and_weighted_pareto(self):
        rng = np.random.default_rng(12)
        P = rng.dirichlet(np.ones(3), size=10)
        w = rng.uniform(5.0, 50.0, size=10)
        targets = np.array([0.2, 0.5, 0.3])
        frontier = pareto(P, targets, row_weights=w)
        assert frontier.lambdas[0] == 0.0
        assert np.isinf(frontier.lambdas[-1])
        assert np.all(np.diff(frontier.kl_divergences) >= -1e-5)


class TestTemperatureAndEvaluate:
    def test_fit_and_apply_temperature_recovers_overconfidence(self):
        rng = np.random.default_rng(42)
        true_p = rng.dirichlet([0.8, 0.8, 0.8], size=400)
        y = np.array([rng.choice(3, p=row) for row in true_p], dtype=int)
        # Sharpen probabilities by power 2.5 (overconfident -> optimal tau ~ 2.5).
        overconf = true_p**2.5
        overconf /= overconf.sum(axis=1, keepdims=True)

        tau = fit_temperature(overconf, y)
        assert 1.8 < tau < 3.5

        scaled = apply_temperature(overconf, tau)
        ev_raw = evaluate(overconf, overconf, overconf.mean(axis=0), y=y)
        ev_scaled = evaluate(scaled, overconf, scaled.mean(axis=0), y=y)
        assert ev_raw.nll is not None
        assert ev_scaled.nll is not None
        assert ev_scaled.nll < ev_raw.nll

    def test_evaluate_with_and_without_labels_and_weights(self):
        rng = np.random.default_rng(7)
        P = rng.dirichlet(np.ones(3), size=20)
        y = rng.integers(0, 3, size=20)
        w = rng.uniform(1.0, 10.0, size=20)
        targets = np.array([0.5, 0.3, 0.2])

        res = calibrate(P, targets, rank_penalty=1.0, row_weights=w)
        ev_no_y = evaluate(res.probs, P, targets, row_weights=w)
        assert ev_no_y.brier is None
        assert ev_no_y.nll is None
        assert ev_no_y.max_row_error < 1e-6
        assert ev_no_y.max_marginal_error < 1e-6

        ev_y = evaluate(res.probs, P, targets, row_weights=w, y=y)
        assert ev_y.brier is not None
        assert ev_y.nll is not None
        assert 0.0 <= ev_y.brier <= 2.0
        assert ev_y.nll >= 0.0


class TestValidationErrors:
    def test_probs_validation(self):
        with pytest.raises(CalibrationError, match="2D array"):
            calibrate([0.5, 0.5], [0.5, 0.5])
        with pytest.raises(CalibrationError, match="empty"):
            calibrate(np.empty((0, 3)), [0.5, 0.3, 0.2])
        with pytest.raises(CalibrationError, match="at least 2 columns"):
            calibrate([[1.0], [1.0]], [1.0])
        with pytest.raises(CalibrationError, match="finite"):
            calibrate([[np.nan, 0.5], [0.5, 0.5]], [0.5, 0.5])
        with pytest.raises(CalibrationError, match="non-negative"):
            calibrate([[-0.1, 1.1], [0.5, 0.5]], [0.5, 0.5])

    def test_target_shares_validation(self):
        P = np.array([[0.6, 0.4], [0.3, 0.7]])
        with pytest.raises(CalibrationError, match="1D array"):
            calibrate(P, [[0.5, 0.5]])
        with pytest.raises(CalibrationError, match="finite"):
            calibrate(P, [np.nan, 0.5])
        with pytest.raises(CalibrationError, match="non-negative"):
            calibrate(P, [-0.1, 1.1])
        with pytest.raises(CalibrationError, match=r"sum to 1\.0"):
            calibrate(P, [1.2, 0.8])

    def test_row_weights_and_optional_matrices_validation(self):
        P = np.array([[0.6, 0.4], [0.3, 0.7]])
        t = [0.5, 0.5]
        with pytest.raises(CalibrationError, match="1D array"):
            calibrate(P, t, row_weights=[1.0])
        with pytest.raises(CalibrationError, match="finite"):
            calibrate(P, t, row_weights=[1.0, np.inf])
        with pytest.raises(CalibrationError, match="strictly positive"):
            calibrate(P, t, row_weights=[1.0, 0.0])

        with pytest.raises(CalibrationError, match="shape"):
            calibrate(P, t, reference=[[0.5, 0.5, 0.0]])
        with pytest.raises(CalibrationError, match="finite"):
            calibrate(P, t, anchor=[[np.nan, 0.5], [0.5, 0.5]])
        with pytest.raises(CalibrationError, match="non-negative"):
            calibrate(P, t, reference=[[-0.1, 1.1], [0.5, 0.5]])

    def test_parameter_and_helper_validation(self):
        P = np.array([[0.6, 0.4], [0.3, 0.7]])
        t = [0.5, 0.5]
        with pytest.raises(CalibrationError, match="ties"):
            calibrate(P, t, ties="bad")  # type: ignore[arg-type]
        with pytest.raises(CalibrationError, match="loss"):
            calibrate(P, t, loss="bad")  # type: ignore[arg-type]
        with pytest.raises(CalibrationError, match="tol"):
            calibrate(P, t, tol=0.0)
        with pytest.raises(CalibrationError, match="rank_penalty"):
            calibrate(P, t, rank_penalty=-1.0)
        with pytest.raises(CalibrationError, match="tol"):
            diagnose(P, t, tol=-1.0)
        with pytest.raises(CalibrationError, match="at least one"):
            pareto(P, t, lambdas=[])
        with pytest.raises(CalibrationError, match="non-negative"):
            pareto(P, t, lambdas=[-0.5, 1.0])
        with pytest.raises(CalibrationError, match="shape"):
            evaluate(np.ones((3, 2)) / 2.0, P, t)

        with pytest.raises(CalibrationError, match="temperature"):
            apply_temperature(P, 0.0)
        with pytest.raises(CalibrationError, match="1D integer"):
            fit_temperature(P, [0])
        with pytest.raises(CalibrationError, match="integer"):
            fit_temperature(P, [0.0, 1.0])
        with pytest.raises(CalibrationError, match="lie in"):
            fit_temperature(P, [0, 2])
        with pytest.raises(CalibrationError, match="bounds"):
            fit_temperature(P, [0, 1], bounds=(2.0, 1.0))


def test_temperature_preserves_support_and_tiny_probabilities():
    p = np.array([[1, 0], [1, 1e-20]])
    softened = apply_temperature(p, 20)
    np.testing.assert_allclose(softened, [[1, 0], [10 / 11, 1 / 11]], atol=0)
    np.testing.assert_array_equal(apply_temperature([[0.6, 0.4]], 1e-320), [[1, 0]])
    with pytest.raises(CalibrationError, match="zero probability"):
        fit_temperature(p, [1, 0])
    # Four identical forecasts. The optimum matches the 3:1 observed odds.
    tau = fit_temperature([[0.9, 0.1, 0]] * 4, [0, 0, 0, 1])
    assert tau == pytest.approx(2, abs=1e-5)
    with pytest.raises(CalibrationError, match="bounds"):
        fit_temperature(p, [0, 1], bounds=(1,))  # type: ignore[arg-type]


@pytest.mark.parametrize("row", [[1.5, 0], [0.5, 0.4], [1.0000001, 0]])
def test_malformed_rows_can_be_audited_but_not_scored(row):
    p = [[0.5, 0.5]]
    shares = p[0]
    audit = evaluate([row], p, shares)
    assert audit.max_row_error == pytest.approx(abs(sum(row) - 1))
    assert np.isnan(audit.kl_divergence)
    with pytest.raises(CalibrationError, match="calibrated"):
        evaluate([row], p, shares, y=[0])


def test_diagnose_validates_example_count_before_finding_reversals():
    for k in (-1, 0.5, True):
        with pytest.raises(CalibrationError, match="top_k"):
            diagnose([[0.5, 0.5]], [0.5, 0.5], top_k=k)  # type: ignore[arg-type]
    assert not diagnose([[0.5, 0.5]], [0.5, 0.5], top_k=0).worst_reversals


def test_weak_ties_charge_each_crossing_but_report_one_drop_per_boundary():
    p = np.array([[0.1, 0.9]] * 2 + [[0.9, 0.1]] * 2)
    fit = calibrate(
        p, [0.5, 0.5], reference=p[::-1], rank_penalty=0.2, loss="euclidean"
    )
    # By symmetry x = Q[0,0] minimizes 4(x - .9)^2 + .2 * 4 * (2x - 1)_+.
    assert fit.probs[0, 0] == pytest.approx(0.7, abs=1e-6)
    assert fit.l1_rank_violation == pytest.approx(2 * (0.7 - 0.3), abs=1e-6)


def test_converged_near_deterministic_fit_can_be_scored():
    rng = np.random.default_rng(4)
    n = int(rng.integers(4, 30))
    scores = rng.normal(size=(n, 3)) * rng.choice([1, 5, 20, 60])
    exp = np.exp(scores - scores.max(axis=1, keepdims=True))
    p = exp / exp.sum(axis=1, keepdims=True)
    y = p.argmax(axis=1)
    target = 0.9 * np.bincount(y, minlength=3) / n + 0.1 / 3
    fit = calibrate(p, target)
    assert fit.converged
    scores = evaluate(fit.probs, p, target, y=y)
    assert scores.nll is not None
    assert scores.nll >= 0
    assert scores.kl_divergence == pytest.approx(fit.kl_divergence)
