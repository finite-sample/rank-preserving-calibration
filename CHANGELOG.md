# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [1.2.0] - 2027-01-02

- Require Python 3.14 or later. Python 3.13 users can stay on 1.1.0.
- Require NumPy 2.3.2 and SciPy 1.16.1 or later.

## [1.1.0] - 2026-12-26

### Added

- Match exact shares and preserve the largest feasible fraction of all strict gaps with `preserve_gaps`. Optionally minimize squared movement or worst-case Brier cost at that fraction.
- Bound the Brier gain from any proposed adjustment using `brier_gain_bounds`.
- Check `result.pairs` on diagnosis, calibration and evaluation results for strict comparisons kept, newly tied and reversed.

### Changed

- Temperature scaling keeps zeros and no longer floors tiny probabilities. Fitting raises `CalibrationError` when an observed class has zero probability.
- Evaluation rejects label scoring on malformed rows. Without labels it still reports feasibility and rank diagnostics and returns NaN for undefined KL. Diagnosis requires a nonnegative integer for `top_k`.
- Document the difference between per-row penalties and reported drops when anchor scores tie.
- KL fits retry reduced-accuracy solutions with rescaled order constraints. If both probability units and basis points stall, the solver tries intermediate powers of ten before relaxing its stopping tolerance. Both conic solvers and the closed-form gap adjustment restrict numerical output to the unit interval before checking margins and order.
- Hard fits must meet the same one-in-a-million margin and order tolerances even when the solver retries. Earlier versions could accept larger reversals.
- The worked example shows all 20 paired runs per experiment on Digits, Iris and Wine. It separates the size and count of reversals, includes a downloadable table and runs interactive plots without Pillow.
- IPF retries difficult tables by solving for log multipliers and reports failure when it cannot match the margins. Invalid input probability rows raise `CalibrationError`.
- Evaluation reports infinite log loss for an observed outcome assigned zero probability and infinite KL for positive mass outside the reference support. Old scores used clipping.

## [1.0.2] - 2026-12-20

### Changed

- Batch rank lookups by column to speed up reversal counting when scores have few ties.
- Find the worst reversals with running maxima and keep only the requested examples per class.
  On 10,000 rows with four classes and distinct scores, median `diagnose()` time fell
  from 448 to 189 ms across six paired trials. All diagnostic outputs matched 1.0.1 exactly.

## [1.0.1] - 2026-12-19

### Changed

- The PyPI summary says what the package does: adjust multiclass
  probabilities to match known class totals without reversing rankings
  within a class. The project links add the changelog.

No code changed; every function returns what it did in 1.0.0.

## [1.0.0] - 2026-11-29

Clean Jobs-to-be-Done API redesign centered on weak-order KL exponential-cone
calibration, weighted poststratification cells, and scale-free target shares.

### Changed
- Replaced the 41-symbol pre-1.0 namespace with 12 public exports:
  `diagnose`, `calibrate`, `pareto`, `evaluate`, `fit_temperature`,
  `apply_temperature`, `CalibrationResult`, `DiagnosisResult`,
  `ReversalExample`, `ParetoResult`, `EvaluationResult`, and `CalibrationError`.
- `calibrate(probs, target_shares, ...)` now defaults to KL divergence
  (`loss="kl"`), permutation-invariant weak-order tie constraints
  (`ties="weak"`), and strict rank preservation (`rank_penalty=None`), with
  `rank_penalty=0.0` for IPF, positive `rank_penalty` for soft KL, and
  `loss="euclidean"` for the exact Clarabel QP.
- Target marginals are now always specified as `target_shares` summing to `1.0`,
  and `max_marginal_error` and `kl_divergence` are reported on a scale-free
  per-unit basis.
- Added first-class `row_weights` support (MRP cell counts or survey weights)
  across `diagnose`, `calibrate`, `pareto`, and `evaluate`.
- Added `diagnose()` with exact $O(NJ \log N)$ reversal counting and top-$k$
  worst-reversal reporting, plus `fit_temperature()` / `apply_temperature()`
  for anchor-reference-decoupled calibration.

### Removed
- Removed `calibrate_dykstra`, `calibrate_qp`, `calibrate_kl`,
  `calibrate_kl_soft`, `calibrate_kl_pareto`, `calibrate_ipf`,
  `calibrate_soft`, `calibrate_two_stage`, `calibrate_ovr_isotonic`, internal
  proximal helpers, and fragmented metric functions in favor of the unified
  v1.0 API.

## [0.12.0] - 2026-11-23

Exact weak-order tie handling in the KL solvers and direct hard-constraint
conic solves for `calibrate_kl`.

### Changed
- `calibrate_kl`, `calibrate_kl_soft`, and `calibrate_kl_pareto` now default to
  `ties="weak"`, encoding exact weak-order constraints between distinct score
  blocks via monotone block-boundary variables instead of imposing arbitrary
  inequalities inside tied score groups (which caused over-constrained solves
  and higher KL on discrete-score classifiers like Random Forests). Pass
  `ties="stable"` for the previous row-order tie convention.
- `calibrate_kl` solves the hard weak-order constraint directly in Clarabel
  instead of relying solely on an exact-penalty loop up to `lam = 1e5`, and
  scales feasibility/rank certification tolerances with the requested `tol` so
  peaked inputs converge on the first solve.

### Fixed
- Fixed false `CalibrationError` rejections on discrete-score and peaked
  multiclass matrices (e.g., Random Forests on 10-class `digits`) where
  arbitrary intra-tie constraints or hardcoded `1e-8` certification tolerances
  rejected valid optimal solutions.
- Fixed `calibrate_kl_pareto` to record the exact L1 rank-violation functional
  consistent with the penalized objective.

## [0.11.1] - 2026-11-21

`calibrate_dykstra(..., ties="group")` now pools equal scores with NumPy
reductions. A [reproducible three-class example](https://github.com/finite-sample/rank-preserving-calibration/pull/70)
with 2,000 rows converged in two iterations. The median time for the full
call fell from 7.20 ms to 0.81 ms across seven paired runs. The number of
iterations depends on the scores and the requested column totals. The default
sparse quadratic-program solver uses a separate implementation.

## [0.11.0] - 2026-10-17

Three hand-rolled pieces are replaced. Dykstra, the Euclidean slack
projection, two-stage and the OvR baseline use scipy's isotonic regression;
the nearly-isotonic prox is an exact O(n) algorithm; and `calibrate_soft` is a
quadratic program instead of an ADMM. Answers are unchanged or more accurate,
and every affected path is faster. Read Removed before upgrading.

### Changed
- `calibrate_soft` is one quadratic program solved by Clarabel, as
  `calibrate_qp` is, instead of an ADMM. At N = 300 and 1000 the ADMM stopped at
  its iteration cap up to 2e-2 above the optimum; the QP solves every case
  tested, matches an independent solver, and is 25-90x faster (0.29 s against
  11.9 s at N = 1000). `tol` is now the solver tolerance (default 1e-10), and
  the result reports `objective` in place of `objective_values` and
  `final_change`.
- `prox_near_isotonic` is exact: dynamic programming along the chain in
  O(n), as Johnson's (2013) fused-lasso algorithm with the clip interval
  [-lam, 0]. It replaces an inner ADMM, is 16x faster at n = 1000, and
  matches an independent solver.
- Isotonic regression is `scipy.optimize.isotonic_regression`, in place of
  three pure-Python copies, one of which had mishandled weights in 0.9. The
  KL slack projection keeps its own log-weight pooling, because its weights
  underflow as plain floats, and `prox_kl_near_isotonic` is still an
  iterative ADMM. Dykstra is 32x faster (100 iterations at N = 2000: 0.05 s against
  1.60 s) with outputs unchanged to 1e-15. `scipy>=1.12` is now required.
- The package description and keywords no longer mention ADMM.

### Fixed
- `project_near_isotonic_euclidean` with non-uniform `weights` and a
  `sum_target` shifted every entry equally, which is optimal only for uniform
  weights; it now raises. No solver passes weights, so none was affected.

### Removed
- `calibrate_soft`'s `rho` and `max_iters`, which no longer apply.
- `calibrate_dykstra(rtol=...)`, a merge tolerance in the old pure-Python PAV
  that scipy's has no equivalent for; its default, 0, is what every path used.
- `prox_near_isotonic`'s ADMM settings (`rho`, `max_iters`, `abstol`,
  `reltol`, `return_info`), and `return_info` on
  `prox_near_isotonic_with_sum`.

## [0.10.0] - 2026-10-16

Every solver is now tested against one that shares no code with it (cvxpy,
scipy, scikit-learn or IPF). That found `calibrate_kl`, `calibrate_kl_soft`,
`calibrate_soft`, `calibrate_ovr_isotonic` and `ties="group"` returning wrong
answers. Several functions that duplicated others or did nothing are removed;
read Removed before upgrading.

### Fixed
- `ties="group"` returned garbage from `calibrate_dykstra`. The weighted
  isotonic step expanded each pooled block by its weight instead of its
  element count, writing past the end of the output. It now matches an
  independent QP solution.
- `calibrate_ovr_isotonic` was off by up to 0.31 whenever scores tied, from the
  same weighted isotonic bug. It now matches scikit-learn's
  `IsotonicRegression` exactly. Labels outside `[0, J)`, or not real numbers,
  now raise; they produced NaN or were silently cast.
- `calibrate_kl` stopped short of the optimum it claimed: on a 30-row problem
  its KL was 1.5443 against a true constrained optimum of 1.5345. It is now
  solved exactly as an exponential-cone program (Clarabel). It solves the
  rank-penalised program at a weight certified large enough to leave no
  violations, because posing the isotonic constraints directly stalls the
  interior-point solver.
- `calibrate_kl_soft` never converged, and above λ ≈ 10 a larger penalty gave
  more rank violation (#37). It is now the same exponential-cone program, exact
  at every λ, so `calibrate_kl_pareto` traces a monotone frontier.
- The KL solvers judge convergence on the returned matrix (row and column
  errors at most 1e-7), not on the solver's status, so a stall retried at a
  looser tolerance cannot report constraints it misses.
- `calibrate_soft` stopped far from its optimum whenever `lam_r > 0`: its rank
  step was ten subgradient iterations. At `lam_r = 1` it reported convergence
  at an objective of 0.548 against a true 0.290. Its ADMM variant also
  weighted the marginal penalty by `lam_m / N`. It is now one ADMM with the
  exact proximal operator of the rank penalty, stops on primal and dual
  residuals, and matches an independent solver to 1e-7.
- `calibrate_ipf` reported `converged=True` when its columns missed `M`.
  Convergence now means the returned matrix's column error is below `tol`.
- `nearly` with any mode other than `"epsilon"` was silently treated as strict
  isotonic; it now raises.
- `calibrate_kl_pareto` returned an empty frontier on malformed input instead
  of raising.
- Rank-violation diagnostics sorted tied scores with an unstable sort while
  the constraints used a stable one, so ties could read as violations. With
  the new certificate that made `calibrate_kl` reject feasible problems with
  tied scores. Every diagnostic now uses the stable order.
- `project_near_kl_isotonic` returned a feasible point that was not the KL
  projection whenever `eps_slack > 0`: it pooled without the weights the slack
  substitution introduces. It now matches an independent solver. Combining
  `sum_target` with non-uniform weights, which rescaling cannot make exact,
  now raises.
- `classwise_ece` returned the sum of the per-class ECEs instead of their mean,
  so it was too large by a factor of the number of classes. It now follows
  Kull et al. (2019), eq. 4.
- `auc_deltas` broke ties between scores by row order, so the AUC of a
  calibrated column with flat runs depended on how the rows happened to be
  sorted. Tied scores now share their average rank, as in the standard
  Mann-Whitney AUC.
- `informativeness_ratio` warned about an empty mean when every column's
  ratio was infinite, that is, each original column was flat and its
  calibrated column was not; `mean_column_ratio` is now NaN in that case.
- Every docstring example runs and records its output, and the docs build runs
  them again. The quick start's targets did not sum to the number of rows, so
  it could not converge; several examples used targets the input already met.

### Changed
- `calibrate_soft` is slower: its rank step is an exact prox, itself solved
  iteratively, about 1.5 s at N=30.
- The KL solvers preserve rank to solver precision (violations at most 1e-8),
  not exactly; `calibrate_qp` still drives them to zero.
- The row-simplex projection is vectorized in numpy, about 5x faster than the
  Numba version was and 80x faster than the old pure-Python fallback.
- The documentation's changelog page includes this file instead of a stale
  copy that ended at 0.8.0.

### Removed
- `calibrate_admm`, `ADMMResult` and `calibrate(method="admm")` (#39). Its
  returned matrix was always `calibrate_dykstra`'s, recomputed from `P`, and
  its `nearly={"mode": "lambda"}` option never reached the output. Penalized
  rank violations are `calibrate_soft`.
- `calibrate_soft_admm`, merged into `calibrate_soft`.
- Positional `rho`, `max_iters`, `tol` and `verbose` in `calibrate_soft`; they
  are keyword-only, so old positional calls fail loudly rather than being
  misread now that `rho` comes first.
- The `max_iters` and `eps` arguments of the KL solvers, which no longer
  iterate.
- The `[performance]` extra, Numba, the `use_jit` argument, and two compiled
  helpers nothing called.
- `nll` and `brier`. They duplicated `sklearn.metrics.log_loss` and
  `sklearn.metrics.brier_score_loss(..., scale_by_half=False)`, which give the
  same numbers.
- `classwise_ece(balanced=...)`. It weighted bins, not classes, so it did not
  do what it said.

## [0.9.1] - 2026-10-14

### Fixed
- `calibrate_dykstra`'s final polishing step ignored the caller's `row_atol`
  and `col_atol` and used its own defaults, so it could stop short of the
  tolerances the caller asked for.

### Changed
- Package metadata: project URLs now point at the hyphenated repository name,
  the license is declared as an SPDX expression, and the package ships a
  `py.typed` marker.
- The documentation examples are scripts run by sphinx-gallery on every docs
  build, replacing four notebooks that did not run. The installation page no
  longer lists `[examples]`, `[testing]` and `[all]` extras, which never
  existed; the one extra is `[performance]`.

## [0.9.0] - 2026-07-31

An audit against an independent convex solver. The core mathematics held; four
things around it did not, and the practical ceiling that stopped the package being
usable at scale is gone.

### Added
- **`calibrate()`** — the recommended entry point, dispatching on `method`
  (`"auto"`, `"qp"`, `"dykstra"`, `"admm"`). Existing functions are unchanged.
- **`calibrate_qp()`** — solves the projection exactly as a sparse quadratic program
  via Clarabel. Faster than alternating projections at **every** size measured: 4x at
  `N=10`, 13x at `N=25`, 2230x at `N=50`, and it reaches sizes the projection method
  cannot (`N=1600` in 1.4 s; `N=400` previously did not converge in 60,000 iterations).

  The lesson is about the algorithm class, not the problem. Dykstra and OSQP are both
  first-order and these constraint sets meet at a shallow angle; OSQP is *worse* than
  Dykstra here, returning 592 rank violations at `N=400` while reporting that it ran.
  An interior-point method is indifferent to that geometry.

  Its solver tolerance defaults to `1e-10`, tighter than Clarabel's own: at the looser
  default the result carries small isotonic violations — 204 at `N=400`, 1655 at
  `N=1600`, each between 1e-9 and 1e-7. Rank preservation is this package's guarantee,
  and one that holds only to 1e-7 is a different guarantee. Tightening costs 0.24 s
  against 0.19 s.
- **`is_feasible()`** — an exported feasibility predicate with *absolute* tolerances.

### Fixed
- **Every feasibility check silently ignored its stated tolerance.**
  `np.allclose(x, target, atol=...)` keeps `rtol=1e-5` unless told otherwise, so a
  stated `atol=1e-12` on row sums behaved as `1e-5`, and the column check — measured
  against `M_j`, which grows with `N` — became *looser* as the problem got larger.
  `converged=True` was returned with `max_row_error=1.0e-05`.
- **The ADMM `Q`-update was misderived.** It pulled every *element* toward the row and
  column targets, when those target the row and column *sums*. Each row was driven
  toward `J*(1 + M_j)/2` instead of 1, for any `rho`, so `calibrate_admm` failed on
  problems as small as `N=25`. Replaced with the exact minimiser, which closes in the
  row sums, column sums and grand total — no linear system, still `O(NJ)`, verified
  against a direct solve to 4.5e-14.
- **`calibrate_admm` could return a rank-violating matrix silently.** When its final
  projection failed it caught the error, warned only at `verbose=True` (default
  `False`), and returned its raw iterate — 27 rank violations on a 25-row problem, with
  an objective *below* the true optimum because the point was infeasible. It now
  raises, and the projection gets a budget proportional to `N` rather than a flat 1500.
- **The documented behavior on infeasible targets was wrong.** The README promised
  convergence to "the closest point satisfying both sets of constraints"; no such point
  exists when the sets are disjoint, and the code raises. Feasibility requires
  `sum(M) == N` exactly — the warning fired only above 10% of `N`, so a 2% mismatch
  warned about nothing and then failed hard. It now fires at floating-point slack and
  says how to fix it.

### Changed
- **`calibrate_ovr_isotonic` is documented as the baseline it is.** Its row
  normalization inverts **57%** of adjacent within-class pairs on columns that are
  perfectly isotonic beforehand — it does not preserve rank, despite living in a
  package named for it. Tied scores are now pooled before interpolation, so the result
  no longer depends on row order.
- Convergence tolerances are absolute and achievable (`1e-8`). Alternating projections
  end each sweep on a column projection, which perturbs the row sums, so no finite
  iterate satisfies both constraint sets exactly.
- `README.md` and `docs/source/theory.md` record the measured iteration scaling, the
  interior-point finding, and the exact-feasibility rule — including that when
  `sum(M) == N` the intersection is *never* empty, since `Q[i,j] = M[j]/N` always
  satisfies it, so failure is conditioning rather than infeasibility.

### Dependencies
- Added `scipy` and `clarabel` (Apache-2.0, ~2.5 MB). The `dykstra` path remains
  numpy-only.

## [0.7.1] - 2024-12-21

### Changed
- **Removed tqdm dependency**
  - Eliminated optional import patterns for cleaner dependency management
  - Removed `progress_bar` parameter from `calibrate_dykstra` and `calibrate_admm` functions
  - Updated examples and documentation to remove progress bar references

- **Enhanced docstrings**
  - Converted all docstrings to Google style format for consistency
  - Added comprehensive examples, args, and returns documentation
  - Improved API documentation across all public functions

- **Python modernization**
  - Refactored input validation to use Python 3.11+ match statements
  - Updated validation patterns for better readability and maintainability

### Removed
- **Breaking Change**: `progress_bar` parameter no longer supported
- Removed tqdm from both performance and dev dependency groups

## [0.7.0] - 2024-12-13

### Added
- **Performance optimizations with Numba JIT compilation**
  - JIT-compiled versions of performance-critical functions (`project_row_simplex`, `isotonic_regression`)
  - 1.5-3x speedup on moderate-sized problems when Numba is available
  - Graceful fallback to pure Python when Numba is not installed
  - New `use_jit` parameter for `calibrate_dykstra` and `calibrate_admm` (defaults to True)

- **Progress bar support for long-running calibrations**
  - Optional tqdm progress bars via `progress_bar` parameter
  - Works with both Dykstra and ADMM algorithms
  - Graceful fallback when tqdm is not installed

- **Modern Python 3.11+ features**
  - Added `slots=True` to dataclasses for better memory efficiency
  - Use pathlib instead of os.path for file operations
  - Updated to use importlib.metadata for version handling

### Changed
- **Dependency management improvements**
  - Added optional performance dependencies: `numba>=0.56`, `tqdm>=4.65`
  - Configured deptry for proper dependency tracking
  - Updated dev dependency groups to include performance deps

- **Code quality enhancements**
  - Fixed all linting issues for consistent code formatting
  - Improved numerical tolerance handling in tests
  - Enhanced error messages and validation

### Fixed
- Improved numerical stability in edge cases
- Better handling of optional dependencies with proper fallbacks
- Fixed test tolerances to account for expected JIT floating-point differences

## [0.6.0] - Previous Release
- Basic rank-preserving calibration functionality
- Dykstra's alternating projections algorithm
- ADMM optimization algorithm
- Nearly isotonic constraints (epsilon-slack and lambda-penalty)
- Comprehensive test suite and documentation
