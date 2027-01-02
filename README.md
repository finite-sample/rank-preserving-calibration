# Rank-Preserving Marginal Calibration for Multiclass Probabilities

[![CI](https://github.com/finite-sample/rank-preserving-calibration/actions/workflows/ci.yml/badge.svg)](https://github.com/finite-sample/rank-preserving-calibration/actions/workflows/ci.yml)
[![PyPI version](https://img.shields.io/pypi/v/rank-preserving-calibration.svg)](https://pypi.org/project/rank-preserving-calibration/)
[![Documentation](https://img.shields.io/badge/docs-github.io-blue)](https://finite-sample.github.io/rank-preserving-calibration/)
[![Python versions](https://img.shields.io/pypi/pyversions/rank-preserving-calibration.svg)](https://pypi.org/project/rank-preserving-calibration/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Adjust a table of probabilities to known class shares. Check which comparisons change, keep important differences between groups, and bound the prediction cost even when individual labels are unavailable.

## Installation

```bash
python -m pip install --upgrade rank-preserving-calibration
```

Requires Python 3.14 or later. Pip installs NumPy, SciPy and Clarabel automatically.

## Which problem are you solving?

Suppose you know the overall shares married, divorced, never married and in other categories. You need those shares by education, but your model was fit to a different population. Many subgroup tables match the same overall figures. Standard iterative proportional fitting (IPF) can move a group from above another group to below it for a particular outcome.

* **Estimate subgroup shares.** Start with IPF and validate on populations with known breakdowns. Reversals can correct mistakes.
* **Forbid reversals.** The default `calibrate` allows distinct groups to become tied. Check whether ties would change the decision.
* **Keep groups distinct.** `preserve_gaps` finds the largest common fraction of every original probability difference that can survive adjustment, capped at one. The default preserves input ties too. Supply `reference=ipf.probs` to minimize squared distance to IPF at the same guarantee. This can separate original ties. A zero target forces every entry in that column to zero, so a varying column then makes strict preservation impossible.
* **Check prediction risk without labels.** `brier_gain_bounds` gives the worst and best change in mean Brier loss consistent with the exact totals. Compare against a named baseline. An interval crossing zero means that the totals alone cannot determine the winner.

```python
import rank_preserving_calibration as rpc

p = [[0.50, 0.30, 0.20], [0.30, 0.20, 0.50]]
target = [0.05, 0.35, 0.60]
result = rpc.preserve_gaps(p, target)
print(result.retention)  # 0.5
print(result.probs)
# [[0.1   0.375 0.525]
#  [0.    0.325 0.675]]
print([round(x, 5) for x in rpc.brier_gain_bounds(p, result.probs, target)])
# [0.13875, 0.30375]
```

The first column must average 0.05. Its widest possible gap is 0.10, half the original 0.20. All three columns attain that fraction. The Brier gain is positive for every underlying probability table consistent with those shares. A zero prediction can incur infinite log loss, so the Brier guarantee is specific to that score.

## Protecting a ranking when subgroup labels are hidden

Suppose you have to publish a table that respects all the original strict comparisons. You can choose which cost to minimize at the maximum feasible separation.

* The affine adjustment is fast and also preserves the original ties.
* The closest adjustment minimizes weighted squared movement from a reference, such as IPF.
* The minimax adjustment minimizes the largest possible increase in Brier loss relative to that reference. It needs exact totals. It can have higher error on the actual data.

```python
import numpy as np

import rank_preserving_calibration as rpc

scores = np.random.default_rng(28).dirichlet([1, 1, 1], 5)
shares = [0.5, 0.2, 0.3]
baseline = rpc.diagnose(scores, shares).ipf_probs
for goal in ("closest", "minimax"):
    fit = rpc.preserve_gaps(scores, shares, reference=baseline, objective=goal)
    low, high = rpc.brier_gain_bounds(baseline, fit.probs, shares)
    print(goal, round(fit.retention, 3), round(-low, 4))
# closest 0.722 0.08
# minimax 0.722 0.0709
```

Both keep at least 72.2% of each original strict gap. The worst possible Brier increase falls from 0.0800 to 0.0709. These bounds consider all subgroup tables consistent with the margins. They are not sampling intervals. Use the same `row_weights` throughout when rows represent groups of different sizes.

For every workflow, check `rpc.evaluate(fit.probs, scores, shares).pairs`. It separates `kept`, `tied` and `reversed` pairs and excludes originally tied pairs. The older percentage credits ties. A table that gives everyone identical probabilities can score 100% on that metric. Evaluate the rounded output too if users will see rounded scores. The default comparison tolerance is one millionth of a probability unit.

## Input checks and numerical accuracy

Pass finite, nonnegative probabilities with each row summing to one. Keep the class order consistent across inputs. A zero reference probability is a structural zero for KL. IPF cannot put positive mass on a class that has no support. If iterative scaling stalls, the package solves the same margin equations using log multipliers and checks the reconstructed probabilities. It raises `CalibrationError` if it cannot verify a match.

For `calibrate`, check `converged` and `max_marginal_error` before using a fit. Share errors are fractions. Multiply by total weight to obtain count errors. A zero assigned to an observed class gives infinite log loss. For predictions rounded for publication, use `evaluate` again on the values users will see.

### Working with rounded scores

`preserve_gaps` checks that input rows sum to one within `1e-12` and reference rows within `1e-9`. Ordinary `float32` scores can miss those tolerances. Prefer the original full-precision probabilities. Converting rounded scores to `float64` alone cannot recover lost precision.

If the discrepancy is rounding error, you can divide each row by its sum. This changes the gaps and can split ties or reverse close comparisons. Check the order in each column before accepting the normalized table as the new input.

```python
import numpy as np
from scipy.stats import rankdata

rounded = np.array([[0.5, 0.3, 0.2], [0.3, 0.2, 0.5]], dtype=np.float32)
raw = rounded.astype(np.float64)
clean = raw / raw.sum(axis=1, keepdims=True)
if not np.array_equal(rankdata(raw, axis=0), rankdata(clean, axis=0)):
    raise ValueError("Normalization changed a ranking or tie")
fit = rpc.preserve_gaps(clean, target)
print(round(fit.retention, 3))  # 0.5
```

If a strict difference is too small to represent after adjustment, `preserve_gaps` raises `CalibrationError`. Use `calibrate` only if ties are acceptable. For large tables, try the default affine adjustment first. Supplying a reference requires a constrained optimization that can take much longer.

## Quick Start

Run the examples in order. Pass target class shares that sum to `1.0`. If you have counts, use `counts / counts.sum()`.

```python
import numpy as np

import rank_preserving_calibration as rpc

rng = np.random.default_rng(42)
probs = rng.dirichlet(np.ones(4), size=200)
target_shares = np.array([0.45, 0.25, 0.20, 0.10])

# 1. Diagnose whether IPF reverses within-class ranks on your table
diag = rpc.diagnose(probs, target_shares)
print(diag.pairs)
print(f"Largest reversal {diag.max_rank_violation:.3f}")

# 2. Calibrate with one continuous dial: rank_penalty
strict = rpc.calibrate(probs, target_shares)  # strict weak-order KL
soft = rpc.calibrate(probs, target_shares, rank_penalty=1.0)  # soft KL (lambda=1)
ipf = rpc.calibrate(probs, target_shares, rank_penalty=0.0)  # unconstrained IPF

assert strict.converged and strict.max_rank_violation < 1e-6
assert soft.converged and soft.max_marginal_error < 1e-6

# 3. Trace movement from the reference against order violations
frontier = rpc.pareto(probs, target_shares)
```

### Weighted Poststratification and Survey Cells

When rows represent MRP poststratification cells, demographic strata, or surname groups with population counts `cell_counts` (or survey weights), pass `row_weights`. Target shares remain proportions summing to `1.0`:

```python
cell_counts = rng.integers(10, 500, size=len(probs)).astype(float)
weighted = rpc.calibrate(
    probs,
    target_shares,
    row_weights=cell_counts,
    rank_penalty=1.0,
)
```

A soft penalty charges the size of downward steps in each sorted column when scores are distinct. It can reduce their sum while reversing more pairs. With weak ties anywhere in the input ranking, each row pays for crossing a group boundary. The reported `l1_rank_violation` counts only the largest drop per adjacent group pair.

### Decoupled Temperature Scaling (`Temp + KL soft`)

Temperature scaling keeps zero probabilities at zero. If an observed validation class has probability zero, no temperature can give finite log loss and `fit_temperature` raises `CalibrationError`.

When a base classifier is overconfident and a source validation split `(probs_val, y_val)` is available, temperature-scale the KL reference while anchoring ranks to the original scores:

```python
# Simulate labels from less confident probabilities and hold out half the rows.
label_probs = np.sqrt(probs)
label_probs /= label_probs.sum(axis=1, keepdims=True)
labels = np.array([rng.choice(4, p=row) for row in label_probs])
probs_val, probs_test = np.split(probs, 2)
y_val, y_test = np.split(labels, 2)

tau = rpc.fit_temperature(probs_val, y_val)
res = rpc.calibrate(
    probs_test,
    target_shares,
    reference=rpc.apply_temperature(probs_test, tau),
    anchor=probs_test,
    rank_penalty=1.0,
)

# Audit against held-out labels
report = rpc.evaluate(res.probs, probs_test, target_shares, y=y_test)
print(
    f"Brier={report.brier:.3f}, NLL={report.nll:.3f}, Rank={report.rank_preservation_pct:.1f}%"
)
```

## Public API

| Function / Type | Purpose |
|---|---|
| `diagnose(probs, target_shares, *, row_weights, top_k)` | Run IPF and inspect shift magnitude, reversed pairs, and worst reversals |
| `calibrate(probs, target_shares, *, rank_penalty, row_weights, reference, anchor, ties, loss)` | KL with no reversals but possible ties (`None`), soft KL (`float`), IPF (`0.0`), or Euclidean QP (`loss="euclidean"`) |
| `preserve_gaps(probs, target_shares, *, row_weights, reference, objective)` | Keep strict gaps with an affine, closest or minimax adjustment |
| `brier_gain_bounds(baseline, candidate, target_shares, *, row_weights)` | Bound the prediction gain over all possible tables with known margins |
| `pareto(probs, target_shares, *, lambdas, ...)` | Compare divergence and rank violations across penalties from zero to hard order |
| `fit_temperature(probs, y)` / `apply_temperature(probs, temperature)` | Fit and apply scalar temperature scaling for decoupled `reference` probabilities |
| `evaluate(calibrated, probs, target_shares, *, row_weights, y)` | Audit simplex feasibility, marginal error, KL divergence, rank violations, Brier, and NLL |

## Paper and Citation

See the working paper [*Rank-Preserving Marginal Calibration for Multiclass Probabilities*](https://gsood.com/research/papers/multiclass-rank-calibration.pdf) and the [worked example on Digits, Iris and Wine](https://finite-sample.github.io/rank-preserving-calibration/examples/plot_label_shift.html).
