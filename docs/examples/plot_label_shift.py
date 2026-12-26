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
# Step 3: Plot the lambda-Pareto frontier
# ---------------------------------------
frontier = rpc.pareto(
    probs_test,
    target_shares,
    lambdas=[0.0, 0.25, 0.5, 1.0, 2.0, 5.0, float("inf")],
)
briers = [
    rpc.evaluate(Q, probs_test, target_shares, y=y_test).brier for Q in frontier.probs
]

fig = make_subplots(
    rows=2,
    cols=1,
    vertical_spacing=0.24,
    subplot_titles=("Prediction error and order", "Average probability by digit"),
)
fig.add_trace(
    go.Scatter(
        x=frontier.rank_preservation_pcts,
        y=briers,
        mode="lines+markers",
        text=[f"Penalty {value:g}" for value in frontier.lambdas],
        hovertemplate="%{text}<br>%{x:.3f}% without reversal"
        "<br>Brier %{y:.4f}<extra></extra>",
        marker={"color": "#006d77", "size": 9},
        showlegend=False,
    ),
    row=1,
    col=1,
)
fig.update_xaxes(title_text="Pairs without reversal (%)", row=1, col=1)
fig.update_yaxes(title_text="Brier loss", row=1, col=1)
digits = list(range(10))
for name, color in [("Original", "#a5b6c8"), ("Temp + KL soft", "#006d77")]:
    fig.add_trace(
        go.Bar(x=digits, y=methods[name].mean(axis=0), name=name, marker_color=color),
        row=2,
        col=1,
    )
fig.add_trace(
    go.Scatter(
        x=digits,
        y=target_shares,
        name="Target share",
        mode="markers",
        marker={
            "symbol": "line-ew",
            "size": 12,
            "line": {"width": 3, "color": "#a13b1c"},
        },
    ),
    row=2,
    col=1,
)
fig.update_xaxes(title_text="Digit", dtick=1, row=2, col=1)
fig.update_yaxes(title_text="Share", tickformat=".0%", row=2, col=1)
fig.update_layout(
    template="plotly_white",
    legend={"orientation": "h", "y": -0.15},
    margin={"l": 55, "r": 25, "t": 42, "b": 100},
    height=680,
)
if __name__ == "__main__":
    fig.show()
