"""Input validation for probability matrices, target shares, and weights."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ._types import CalibrationError

if TYPE_CHECKING:
    from numpy.typing import ArrayLike


def validate_probs(probs: ArrayLike, *, name: str = "probs") -> np.ndarray:
    """Validate a 2D non-negative probability matrix of shape ``(N, J)``.

    Args:
        probs: Input array-like of predicted probabilities.
        name: Argument name used in error messages.

    Returns:
        Validated float64 array of shape ``(N, J)`` with ``N >= 1`` and
        ``J >= 2``.

    Raises:
        CalibrationError: If the array has the wrong dimensionality, is empty,
            has fewer than 2 classes, or contains non-finite or negative entries.
    """
    arr = np.asarray(probs, dtype=np.float64)
    if arr.ndim != 2:
        raise CalibrationError(f"{name} must be a 2D array of shape (N, J)")
    if arr.size == 0:
        raise CalibrationError(f"{name} cannot be empty")
    if arr.shape[1] < 2:
        raise CalibrationError(f"{name} must have at least 2 columns (classes)")
    if not np.isfinite(arr).all():
        raise CalibrationError(f"{name} must contain only finite values")
    if np.any(arr < 0):
        raise CalibrationError(f"{name} must contain non-negative values")
    if name == "probs" and not np.allclose(arr.sum(axis=1), 1, rtol=0, atol=1e-6):
        raise CalibrationError("probs rows must sum to one")
    return arr


def validate_row_weights(
    row_weights: ArrayLike | None, n_rows: int
) -> np.ndarray | None:
    """Validate optional strictly positive row weights of length ``n_rows``.

    Args:
        row_weights: Optional 1D array-like of positive cell counts or survey
            weights.
        n_rows: Expected number of rows ``N``.

    Returns:
        Float64 array of shape ``(N,)`` or ``None``.

    Raises:
        CalibrationError: If ``row_weights`` has the wrong shape or contains
            non-finite or non-positive values.
    """
    if row_weights is None:
        return None
    w = np.asarray(row_weights, dtype=np.float64)
    if w.ndim != 1 or w.size != n_rows:
        raise CalibrationError(f"row_weights must be a 1D array of length {n_rows}")
    if not np.isfinite(w).all():
        raise CalibrationError("row_weights must contain only finite values")
    if np.any(w <= 0):
        raise CalibrationError("row_weights must be strictly positive")
    return w


def validate_target_shares(target_shares: ArrayLike, n_classes: int) -> np.ndarray:
    """Validate target class shares summing to ``1.0``.

    Args:
        target_shares: 1D array-like of length ``J`` giving target class
            proportions summing to ``1.0``.
        n_classes: Expected number of classes ``J``.

    Returns:
        Float64 array of shape ``(J,)`` summing to ``1.0``.

    Raises:
        CalibrationError: If ``target_shares`` is malformed or does not sum
            to ``1.0``.
    """
    t = np.asarray(target_shares, dtype=np.float64)
    if t.ndim != 1 or t.size != n_classes:
        raise CalibrationError(
            f"target_shares must be a 1D array of length {n_classes}"
        )
    if not np.isfinite(t).all():
        raise CalibrationError("target_shares must contain only finite values")
    if np.any(t < 0):
        raise CalibrationError("target_shares must be non-negative")

    t_sum = float(t.sum())
    if not np.isclose(t_sum, 1.0, rtol=1e-6, atol=1e-8):
        raise CalibrationError(
            f"target_shares must sum to 1.0 (got {t_sum:.6g}). "
            "If you have counts, pass counts / counts.sum()."
        )
    return t / t_sum


def validate_optional_matrix(
    mat: ArrayLike | None,
    default: np.ndarray,
    *,
    name: str,
    non_negative: bool = False,
) -> np.ndarray:
    """Validate an optional matrix matching ``default.shape``.

    Args:
        mat: Optional 2D array-like, or ``None`` to copy ``default``.
        default: Default matrix supplying the expected shape and fallback.
        name: Argument name for error messages.
        non_negative: If True, reject negative entries.

    Returns:
        Float64 array of shape ``default.shape``.

    Raises:
        CalibrationError: If shape, finiteness, or sign checks fail.
    """
    if mat is None:
        return default.copy()
    arr = np.asarray(mat, dtype=np.float64)
    if arr.shape != default.shape:
        raise CalibrationError(f"{name} must have shape {default.shape}")
    if not np.isfinite(arr).all():
        raise CalibrationError(f"{name} must contain only finite values")
    if non_negative and np.any(arr < 0):
        raise CalibrationError(f"{name} must contain non-negative values")
    if non_negative and not np.allclose(arr.sum(axis=1), 1, rtol=0, atol=1e-6):
        raise CalibrationError(f"{name} rows must sum to one")
    return arr


def validate_labels(y: ArrayLike, n_rows: int, n_classes: int) -> np.ndarray:
    """Validate 1D integer class labels in ``{0, ..., n_classes - 1}``.

    Args:
        y: 1D array-like of integer class indices.
        n_rows: Expected number of rows ``N``.
        n_classes: Number of classes ``J``.

    Returns:
        Validated 1D integer numpy array.

    Raises:
        CalibrationError: If ``y`` has wrong shape, non-integer dtype, or
            out-of-range labels.
    """
    y_arr = np.asarray(y)
    if y_arr.ndim != 1 or y_arr.size != n_rows:
        raise CalibrationError(f"y must be a 1D integer array of length {n_rows}")
    if not np.issubdtype(y_arr.dtype, np.integer):
        raise CalibrationError("y must contain integer class indices")
    if np.any(y_arr < 0) or np.any(y_arr >= n_classes):
        raise CalibrationError(f"y values must lie in [0, {n_classes - 1}]")
    return y_arr


def normalized_weights(row_weights: np.ndarray | None, n_rows: int) -> np.ndarray:
    """Return probability weights ``w / sum(w)`` summing to ``1.0``.

    Args:
        row_weights: Optional validated positive row weights of shape ``(N,)``.
        n_rows: Number of rows ``N``.

    Returns:
        Float64 array of shape ``(N,)`` summing to ``1.0``.
    """
    if row_weights is None:
        return np.full(n_rows, 1.0 / n_rows, dtype=np.float64)
    return row_weights / float(row_weights.sum())
