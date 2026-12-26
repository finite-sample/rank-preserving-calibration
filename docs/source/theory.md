# Mathematical Theory

This page summarizes the optimization problem and theoretical results developed
in *Rank-Preserving Marginal Calibration for Multiclass Probabilities*.

## Weighted Marginal-Matching Polytope

Let $P \in (0, 1)^{N \times J}$ be a matrix of predicted class probabilities
whose rows lie on the probability simplex
$\Delta^{J-1} = \{q \in \mathbb{R}_+^J : \sum_{j=1}^J q_j = 1\}$, let
$w \in \mathbb{R}_{++}^N$ be positive row weights (with $W = \sum_i w_i$;
unweighted tables set $w = \mathbf{1}_N$), and let $\pi \in \Delta^{J-1}$ be
known target class shares (`target_shares`). Define the weighted transportation
polytope

$$\mathcal{C}_w(\pi) = \left\{ Q \in \mathbb{R}_+^{N \times J} : Q\mathbf{1}_J = \mathbf{1}_N,\; \sum_{i=1}^N \frac{w_i}{W} Q_{ij} = \pi_j \;\; \forall j \right\}.$$

Because every row sums to one, the problem is completely invariant to scaling
$w$ by a positive constant: only relative weights $w_i / W$ and target shares
$\pi_j$ enter the constraints.

## Why IPF Reverses Ranks for $J \ge 3$

Minimizing weighted KL divergence over $\mathcal{C}_w(\pi)$ without rank
constraints yields Iterative Proportional Fitting (IPF / Sinkhorn scaling):

$$Q^{\mathrm{IPF}}_{ij} = \frac{b_j P_{ij}}{\sum_{k=1}^J b_k P_{ik}},$$

where $b_1, \dots, b_J > 0$ are chosen so $\sum_i (w_i / W) Q^{\mathrm{IPF}}_{ij} = \pi_j$.

* **Binary preservation ($J = 2$):** $Q^{\mathrm{IPF}}_{i1}$ is strictly
  increasing in $P_{i1}$, so no within-class rankings ever flip.
* **Pairwise odds-ratio invariance ($J \ge 2$):** For any pair of classes
  $(j, k)$, the denominator cancels, so $Q^{\mathrm{IPF}}_{ij} / Q^{\mathrm{IPF}}_{ik}$
  preserves the exact ordering of $P_{ij} / P_{ik}$.
* **Exact reversal condition ($J \ge 3$):** A pair with $P_{i_1 j} > P_{i_2 j}$
  inverts to $Q^{\mathrm{IPF}}_{i_1 j} < Q^{\mathrm{IPF}}_{i_2 j}$ if and only
  if $\frac{\sum_k b_k P_{i_1 k}}{\sum_k b_k P_{i_2 k}} > \frac{P_{i_1 j}}{P_{i_2 j}}$,
  which enters solely through third-class denominator shifts.
* **When the target ranking changes.** Under pure label shift the class
  proportions change but the distribution of features within each class
  stays fixed. If the source probabilities are the true posterior, multiplying
  by target-to-source prior ratios and renormalizing gives the target posterior.
  With three or more classes this can reverse a pair, in which case keeping
  its original order rules out the target posterior. Some shifts reverse no
  pairs. Fitting IPF multipliers to a finite batch need not recover the
  population prior ratios even when the target proportions are known.

## Weak-Order Block-Boundary Constraints

Within class $j$, $Q$ preserves the **weak order** of an anchor matrix
$A \in \mathbb{R}^{N \times J}$ (default $A = P$) if

$$A_{i_1 j} < A_{i_2 j} \;\Longrightarrow\; Q_{i_1 j} \le Q_{i_2 j}.$$

Tied anchor scores ($A_{i_1 j} = A_{i_2 j}$) impose no ordering constraint
between $Q_{i_1 j}$ and $Q_{i_2 j}$. Partitioning column $j$ into strictly
ordered tie blocks $B_{j,1} \prec \cdots \prec B_{j,K_j}$, exact weak-order
preservation is represented with $O(N)$ linear inequalities using monotone
boundary variables $u_{j,1} \le \cdots \le u_{j,K_j-1}$:

$$Q_{ij} \le u_{j,k} \quad (\forall i \in B_{j,k},\; k < K_j), \qquad u_{j,k-1} \le Q_{ij} \quad (\forall i \in B_{j,k},\; k > 1).$$

This representation (`ties="weak"`, default) is invariant to row permutations
and yields strictly lower divergence than stable row-index tie sorting
(`ties="stable"`) exactly when the weak-order optimum violates a stable-sort constraint.

## Soft $\lambda$-Pareto Frontier and KL vs. Euclidean Geometry

Normalizing row weights to mean one ($\tilde{w}_i = N w_i / W$) so the penalty
scale is invariant to raw counts vs. shares, `calibrate(..., rank_penalty=lam)`
solves the convex exponential-cone program

$$\min_{Q \in \mathcal{C}_w(\pi),\; u,\; v \ge 0} \; \sum_{i=1}^N \tilde{w}_i \sum_{j=1}^J Q_{ij} \log\!\frac{Q_{ij}}{R_{ij}} + \lambda \sum_r v_r,$$

where $v_r \ge 0$ are hinge slacks relaxing the weak-order inequalities.

* **Multiplicative KL updates:** At any interior optimum,
  $Q^\star_{ij} = R_{ij} \exp(-\nu_i - \mu_j - \gamma_{ij})$, preserving
  strict positivity on the open simplex and recovering weighted IPF at
  $\lambda = 0$.
* **Additive Euclidean updates (`loss="euclidean"`):** Minimizing squared
  distance yields $Q^\star_{ij} = \max(0, R_{ij} - \nu_i - \mu_j - \gamma_{ij})$,
  which clips small probabilities to zero and distorts log-odds.
### What the penalty buys

For exact KL solutions, raising $\lambda$ cannot increase the total slack
charged or decrease KL divergence. This follows by writing the optimality
inequality at each of two penalties and adding them. The same argument
applies to squared distance for Euclidean fits. Neither argument controls
the number of reversed pairs, the number of new ties or prediction loss.

With distinct anchor scores, each slack is a downward step between adjacent
rows sorted by score. The sum equals `l1_rank_violation`. Stable ordering
also uses adjacent rows after breaking ties by row index.

With weak ordering and a tie anywhere in the anchor, all columns use the
ordered boundaries above. Every row pays its own distance past a boundary.
The diagnostic instead adds the largest downward step at each adjacent
block pair. For example, if a lower block has adjusted scores $(0.7, 0.7)$
and the next block has $(0.3, 0.3)$, a boundary at $0.5$ charges four
crossings of $0.2$. The diagnostic reports one drop of $0.4$. Monotonicity
applies to the charged sum. Use held-out labels to compare predictive loss.

Choosing a temperature-scaled reference changes the probabilities the fit
tries to stay close to. Hard order still protects the original ranking up
to ties when the original probabilities are the anchor. Soft fits may
reverse pairs. Whether the change improves predictions is an empirical question.

## Keeping strict gaps

Write $m_j=\min_i P_{ij}$ and $c_j=\sum_i w_i(P_{ij}-m_j)/W$.
Retaining fraction $r$ of each gap implies $Q_{ij}\ge r(P_{ij}-m_j)$
by comparison with a minimum row. Thus $r c_j\le\pi_j$.
The largest feasible fraction up to one is
$r^*=\min(1,\min_{j:c_j>0}\pi_j/c_j)$, with an empty inner minimum
interpreted as infinity. The formula
$Q_{ij}=r^*(P_{ij}-m_j)+\pi_j-r^*c_j$ attains the bound.
The residual is nonnegative and the weighted column means are correct.
Since each original row sums to one, every adjusted row also sums to one.

With a reference, the quadratic solver minimizes squared movement from
that reference subject to the same margins and weak order on
$Q-r^*P$ using the original anchor. Every strict input gap survives
when $r^*>0$. A guarantee in exact arithmetic can disappear under rounding.

## What the totals say about Brier loss

Let $X_{ij}$ be the unknown joint mass of row $i$ and class $j$.
Its row sums are $w_i/W$ and its column sums are the known shares.
For baseline $P$ and candidate $Q$, the gain is

$$
\sum_i (w_i/W)(\|P_i\|^2-\|Q_i\|^2) + 2\sum_{ij} X_{ij}(Q_{ij}-P_{ij}).
$$

Minimizing and maximizing this linear expression over all nonnegative
tables with the stated margins gives sharp bounds. These require exact
shares for the population scored. Sampling uncertainty in the shares
is outside the interval.

## Minimizing the worst Brier cost of a strict adjustment

Write $B$ for the reference, $a=w/W$ and $X$ for a possible joint
distribution with margins $a$ and $\pi$. At the sharp retention above,
the minimax objective is the maximum of the candidate's excess Brier loss
over $B$. By transportation duality, minimize

$$
\frac12\sum_i a_i\|Q_i\|^2 + a^\top u + \pi^\top v
\quad\text{subject to}\quad u_i + v_j + Q_{ij} \ge B_{ij}.
$$

The usual probability, margin and gap constraints also apply. The prices
$u,v$ are unrestricted. The objective omits a constant and divides the
excess loss by two. Strict convexity in $Q$ makes the adjusted probabilities
unique, although the prices need not be unique. This uses one extra variable
per row and class, and one extra inequality per probability. The closest
adjustment and minimax adjustment have the same gap guarantee. They optimize
different costs. Neither can uniformly beat a distinct feasible reference
because that reference may itself be the truth.
