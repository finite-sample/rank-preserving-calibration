"""Scalar temperature scaling for decoupled KL calibration."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp, softmax

from ._types import CalibrationError
from ._validation import validate_labels, validate_probs

if TYPE_CHECKING:
    from numpy.typing import ArrayLike


def _centered_logs(probs: np.ndarray) -> np.ndarray:
    # Center before division so even a tiny temperature leaves a finite maximum.
    with np.errstate(divide="ignore"):
        logs = np.log(probs)
    return logs - logs.max(axis=1, keepdims=True)


def apply_temperature(probs: ArrayLike, temperature: float) -> np.ndarray:
    """Rescale predicted probabilities by a positive scalar temperature.

    Computes ``softmax(log(probs) / temperature)`` row-wise. Temperatures
    greater than 1 soften overconfident predictions; values below 1 sharpen
    underconfident predictions. Zero probabilities stay zero.

    Args:
        probs: Input probability matrix of shape ``(N, J)``.
        temperature: Strictly positive scalar temperature.

    Returns:
        Temperature-scaled probability matrix of shape ``(N, J)``.

    Raises:
        CalibrationError: If ``probs`` is invalid or ``temperature <= 0``.
    """
    P = validate_probs(probs)
    if not np.isfinite(temperature) or temperature <= 0:
        raise CalibrationError(
            f"temperature must be finite and strictly positive, got {temperature}"
        )
    with np.errstate(over="ignore"):
        return softmax(_centered_logs(P) / float(temperature), axis=1)


def fit_temperature(
    probs: ArrayLike,
    y: ArrayLike,
    *,
    bounds: tuple[float, float] = (0.05, 20.0),
) -> float:
    """Fit a scalar temperature minimizing multiclass negative log-likelihood.

    Use this on a source validation split to obtain ``reference =
    apply_temperature(probs_test, tau)`` while keeping ``anchor = probs_test``
    in :func:`~rank_preserving_calibration.calibrate`.

    Args:
        probs: Validation probability matrix of shape ``(N, J)``.
        y: Integer class labels of shape ``(N,)`` in ``{0, ..., J - 1}``.
        bounds: Lower and upper search bounds ``(low, high)`` with
            ``0 < low < high``.

    Returns:
        Optimal scalar temperature ``tau > 0``.

    Raises:
        CalibrationError: If ``probs``, ``y``, or ``bounds`` are invalid,
            or an observed class has zero probability at every temperature.
    """
    P = validate_probs(probs)
    y_arr = validate_labels(y, P.shape[0], P.shape[1])
    try:
        lo, hi = map(float, bounds)
    except (TypeError, ValueError) as exc:
        raise CalibrationError("bounds must contain two numbers") from exc
    if not (np.isfinite(lo) and np.isfinite(hi) and 0 < lo < hi):
        raise CalibrationError(f"bounds must satisfy 0 < low < high, got {bounds}")

    log_p = _centered_logs(P)
    observed = log_p[np.arange(len(P)), y_arr]
    if not np.isfinite(observed).all():
        raise CalibrationError("An observed class has zero probability")

    def objective(tau: float) -> float:
        with np.errstate(over="ignore"):
            normalizer = np.asarray(logsumexp(log_p / tau, axis=1))
            return float(np.mean(normalizer - observed / tau))

    res = minimize_scalar(objective, bounds=(lo, hi), method="bounded")
    if not res.success or not np.isfinite(res.fun):
        raise CalibrationError("No finite temperature fit within bounds")
    return float(res.x)
