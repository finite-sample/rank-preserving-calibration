"""Rank-preserving marginal calibration for multiclass probabilities.

Quick start
-----------
>>> import numpy as np
>>> import rank_preserving_calibration as rpc
>>> rng = np.random.default_rng(42)
>>> probs = rng.dirichlet(np.ones(4), size=50)
>>> target_shares = np.array([0.40, 0.25, 0.20, 0.15])
>>> diag = rpc.diagnose(probs, target_shares)
>>> diag.max_rank_violation >= 0.0
True
>>> strict = rpc.calibrate(probs, target_shares)
>>> bool(strict.converged and strict.max_rank_violation < 1e-6)
True
>>> soft = rpc.calibrate(probs, target_shares, rank_penalty=1.0)
>>> bool(soft.converged and soft.max_marginal_error < 1e-6)
True
"""

from importlib.metadata import PackageNotFoundError, version

from ._bounds import brier_gain_bounds
from ._gaps import GapResult, preserve_gaps
from ._temperature import apply_temperature, fit_temperature
from ._types import (
    CalibrationError,
    CalibrationResult,
    DiagnosisResult,
    EvaluationResult,
    ParetoResult,
    RankCounts,
    ReversalExample,
)
from .api import calibrate, diagnose, evaluate, pareto

try:
    __version__ = version("rank_preserving_calibration")
except PackageNotFoundError:  # pragma: no cover
    __version__ = "unknown"

__author__ = "Gaurav Sood"
__email__ = ""

__all__ = [
    "CalibrationError",
    "CalibrationResult",
    "DiagnosisResult",
    "EvaluationResult",
    "GapResult",
    "ParetoResult",
    "RankCounts",
    "ReversalExample",
    "apply_temperature",
    "brier_gain_bounds",
    "calibrate",
    "diagnose",
    "evaluate",
    "fit_temperature",
    "pareto",
    "preserve_gaps",
]
