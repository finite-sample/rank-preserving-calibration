"""
Diagnosing and Controlling Rank Reversals Under Label Shift
===========================================================

A multiclass classifier trained where digits are about equally common is deployed
where digits 0, 1, and 2 are about four times as common as digits 3 through 9, and
the target shares are known. Standard Iterative Proportional Fitting (IPF)
matches the target shares exactly but can reverse within-class
rankings. Weak-order KL calibration trades off KL divergence against rank
preservation continuously across ``rank_penalty``.
"""

# %%
# Train a classifier and construct a shifted target population
# ------------------------------------------------------------
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.datasets import load_digits
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

import rank_preserving_calibration as rpc

X, y = load_digits(return_X_y=True)
X_train_full, X_pool, y_train_full, y_pool = train_test_split(
    X, y, test_size=0.5, stratify=y, random_state=0
)
X_train, X_val, y_train, y_val = train_test_split(
    X_train_full, y_train_full, test_size=0.25, stratify=y_train_full, random_state=0
)

model = HistGradientBoostingClassifier(max_iter=80, random_state=0)
with threadpool_limits(limits=1):
    model.fit(X_train, y_train)
    probs_val = model.predict_proba(X_val)

rng = np.random.default_rng(0)
counts = np.where(np.arange(10) <= 2, 50, 12)
deploy = np.concatenate(
    [
        rng.choice(np.flatnonzero(y_pool == k), n, replace=False)
        for k, n in enumerate(counts)
    ]
)
X_test, y_test = X_pool[deploy], y_pool[deploy]
with threadpool_limits(limits=1):
    probs_test = model.predict_proba(X_test)
target_shares = counts / counts.sum()

# %%
# Step 1: Diagnose IPF reversals before choosing a constraint
# -----------------------------------------------------------
diag = rpc.diagnose(probs_test, target_shares, top_k=3)
print(
    f"L1 shift={diag.l1_shift:.3f}, IPF left {diag.rank_preservation_pct:.1f}% "
    f"of pairs unreversed ({diag.n_reversed_pairs} reversed, "
    f"max gap={diag.max_rank_violation:.3f})"
)

# %%
# Step 2: Compare IPF, soft KL, strict KL, and decoupled Temp + KL soft
# ---------------------------------------------------------------------
tau = rpc.fit_temperature(probs_val, y_val)
probs_temp = rpc.apply_temperature(probs_test, tau)

methods = {
    "Original": probs_test,
    "IPF": rpc.calibrate(probs_test, target_shares, rank_penalty=0.0).probs,
    "KL soft (lam=1)": rpc.calibrate(probs_test, target_shares, rank_penalty=1.0).probs,
    "KL strict": rpc.calibrate(probs_test, target_shares).probs,
    "Temp + IPF": rpc.calibrate(
        probs_test, target_shares, reference=probs_temp, rank_penalty=0.0
    ).probs,
    "Temp + KL soft": rpc.calibrate(
        probs_test,
        target_shares,
        reference=probs_temp,
        anchor=probs_test,
        rank_penalty=1.0,
    ).probs,
}

print(
    f"\n{'Method':<18} {'Brier':>7} {'NLL':>7} {'Kept':>8} "
    f"{'Tied':>8} {'Flipped':>8} {'MaxMargErr':>11}"
)
for name, Q in methods.items():
    ev = rpc.evaluate(Q, probs_test, target_shares, y=y_test)
    if name == "KL strict" and ev.pairs.reversed:
        raise RuntimeError("Hard order left reversed pairs")
    if name != "Original" and max(ev.max_row_error, ev.max_marginal_error) > 1e-6:
        raise RuntimeError(f"{name} missed the probability margins")
    print(
        f"{name:<18} {ev.brier:7.3f} {ev.nll:7.3f} "
        f"{ev.pairs.kept:8d} {ev.pairs.tied:8d} {ev.pairs.reversed:8d} "
        f"{ev.max_marginal_error:11.2e}"
    )

# %%
# How does the penalty change the size and count of reversals?
settings = [0, 0.25, 0.5, 1, 2, 5, 10, 20, 50, 100, float("inf")]
frontier = rpc.pareto(probs_test, target_shares, lambdas=settings)
labels = [f"{value:g}" if np.isfinite(value) else "Hard" for value in frontier.lambdas]
reports = [rpc.evaluate(q, probs_test, target_shares, y=y_test) for q in frontier.probs]

# Check the chart against all pairs directly. Each digit has distinct scores
# in this example, so adjacent drops also have a simple independent check.
i, k = np.triu_indices(len(y_test), 1)
direction = np.sign(probs_test[i] - probs_test[k])
truth = np.eye(len(target_shares))[y_test]
losses = []
for q, report, penalty in zip(
    frontier.probs, reports, frontier.l1_rank_violations, strict=True
):
    loss = ((q - truth) ** 2).sum(axis=1)
    losses.append(loss)
    reversed_pairs = ((q[k] - q[i]) * direction > 1e-6).sum()
    if reversed_pairs != report.pairs.reversed or not np.isclose(
        loss.mean(), report.brier
    ):
        raise RuntimeError("Pair count or Brier loss disagrees with direct calculation")
    if np.all(direction):
        ordered = np.take_along_axis(q, probs_test.argsort(axis=0), axis=0)
        drops = np.maximum(-np.diff(ordered, axis=0), 0).sum()
        if not np.isclose(drops, penalty):
            raise RuntimeError("Order penalty disagrees with the sorted probabilities")

gain = 1000 * (losses[0] - losses[-1])
largest = gain.argsort()[-2:][::-1]
print(f"\n{reports[0].pairs.total:,} initially distinct comparisons")
print("Hard fit versus IPF, Brier gain per 1,000")
print(f"Mean gain {gain.mean():.3f} across {len(gain)} images")
print("Two largest contributions to that mean")
for row in largest:
    print(
        f"  Image {row}, digit {y_test[row]}, contribution {gain[row] / len(gain):.3f}"
    )
print(f"Mean gain on the other images {np.delete(gain, largest).mean():.3f}")

panels = [
    ("Sum of adjacent drops", frontier.l1_rank_violations, ".4f"),
    ("Reversed pairs", [r.pairs.reversed for r in reports], ",d"),
    ("Brier loss per 1,000 images", [1000 * r.brier for r in reports], ".3f"),
]
fig = make_subplots(
    rows=len(panels),
    cols=1,
    vertical_spacing=0.15,
    subplot_titles=[name for name, _, _ in panels],
)
for row, (name, values, fmt) in enumerate(panels, start=1):
    fig.add_trace(
        go.Scatter(
            x=labels,
            y=values,
            mode="markers",
            cliponaxis=False,
            marker={
                "size": 10,
                "color": ["#006d77"] * (len(labels) - 1) + ["#a13b1c"],
            },
            customdata=[[r.pairs.kept, r.pairs.tied] for r in reports],
            hovertemplate=(
                "Setting %{x}<br>" + name + " %{y:" + fmt + "}"
                "<br>Kept %{customdata[0]:,d}<br>Tied %{customdata[1]:,d}"
                "<extra></extra>"
            ),
            showlegend=False,
        ),
        row=row,
        col=1,
    )
    fig.update_xaxes(
        type="category",
        tickmode="array",
        tickvals=labels,
        showgrid=False,
        row=row,
        col=1,
    )
    fig.update_yaxes(
        rangemode="tozero" if row < 3 else "normal",
        zeroline=False,
        row=row,
        col=1,
    )
fig.update_xaxes(title_text="Penalty setting", row=3, col=1)
fig.update_layout(
    template="plotly_white",
    margin={"l": 48, "r": 22, "t": 38, "b": 60},
    height=680,
)
if __name__ == "__main__":
    fig.show()
