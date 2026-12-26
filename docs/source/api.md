# API Reference

Complete reference for the public API of `rank_preserving_calibration`.

## Core Functions

```{eval-rst}
.. autofunction:: rank_preserving_calibration.diagnose
.. autofunction:: rank_preserving_calibration.calibrate
.. autofunction:: rank_preserving_calibration.preserve_gaps
.. autofunction:: rank_preserving_calibration.brier_gain_bounds
.. autofunction:: rank_preserving_calibration.pareto
.. autofunction:: rank_preserving_calibration.evaluate
```

## Temperature Scaling Helpers

```{eval-rst}
.. autofunction:: rank_preserving_calibration.fit_temperature
.. autofunction:: rank_preserving_calibration.apply_temperature
```

## Result Types and Exceptions

```{eval-rst}
.. autoclass:: rank_preserving_calibration.CalibrationResult
   :members:
.. autoclass:: rank_preserving_calibration.RankCounts
   :members:
.. autoclass:: rank_preserving_calibration.GapResult
   :members:
.. autoclass:: rank_preserving_calibration.DiagnosisResult
   :members:
.. autoclass:: rank_preserving_calibration.ReversalExample
   :members:
.. autoclass:: rank_preserving_calibration.ParetoResult
   :members:
.. autoclass:: rank_preserving_calibration.EvaluationResult
   :members:
.. autoexception:: rank_preserving_calibration.CalibrationError
```
