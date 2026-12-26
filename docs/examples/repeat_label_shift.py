"""Rebuild the comparison table with the locked documentation environment.

From the checkout, run
    uv run --frozen --group docs python docs/examples/repeat_label_shift.py
The original Digits batch is a worked example, excluded from summaries.
"""

import csv
from pathlib import Path

import numpy as np
from sklearn.datasets import load_digits, load_iris, load_wine
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import rank_preserving_calibration as rpc

TABLE = Path(__file__).with_name("label_shift_runs.csv")
SETTINGS = {"IPF": 0, "1": 1, "5": 5, "Hard": None}
DIGIT_COUNTS = [50] * 3 + [12] * 7


def fixed_model():
    """Recover the original example, including the separate validation set."""
    X, y = load_digits(return_X_y=True)
    X_train, X_pool, y_train, y_pool = train_test_split(
        X, y, test_size=0.5, stratify=y, random_state=0
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.25, stratify=y_train, random_state=0
    )
    model = HistGradientBoostingClassifier(max_iter=80, random_state=0)
    model.fit(X_train, y_train)
    return model.predict_proba(X_pool), y_pool, model.predict_proba(X_val), y_val


def draw(scores, labels, counts, seed):
    """Draw without replacement within each class, never across data splits."""
    rng = np.random.default_rng(seed)
    idx = np.concatenate(
        [
            rng.choice(np.flatnonzero(labels == j), count, replace=False)
            for j, count in enumerate(counts)
        ]
    )
    return scores[idx], labels[idx]


def batches():
    """Keep the fixed-model experiment separate from the refitted models."""
    scores, labels, _, _ = fixed_model()
    for seed in range(21):
        yield "Digits fixed", seed, draw(scores, labels, DIGIT_COUNTS, seed)

    for name, loader, counts in [
        ("Digits", load_digits, DIGIT_COUNTS),
        ("Iris", load_iris, [20, 5, 5]),
        ("Wine", load_wine, [20, 5, 5]),
    ]:
        X, y = loader(return_X_y=True)
        for seed in range(1, 21):
            train, pool = train_test_split(
                np.arange(len(y)), test_size=0.5, stratify=y, random_state=seed
            )
            model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
            model.fit(X[train], y[train])
            scores = model.predict_proba(X[pool])
            yield name, seed, draw(scores, y[pool], counts, seed)


def measure(name, seed, scores, labels):
    """Compare the four fits on exactly the same rows and known class totals."""
    n, classes = scores.shape
    truth = np.eye(classes)[labels]
    shares = truth.mean(axis=0)
    i, k = np.triu_indices(n, 1)
    direction = np.sign(scores[i] - scores[k])
    for setting, penalty in SETTINGS.items():
        fit = rpc.calibrate(scores, shares, rank_penalty=penalty)
        q = fit.probs
        loss = np.square(q - truth).sum(1).mean()
        if setting == "IPF":
            baseline = loss
        # Enumerating pairs here is cheap and independent of the rank counter.
        movement = direction * (q[i] - q[k])
        kept = np.count_nonzero(movement > 1e-6)
        flipped = np.count_nonzero(movement < -1e-6)
        pairs = fit.pairs
        if (
            not fit.converged
            or max(fit.max_row_error, fit.max_marginal_error) > 1e-6
            or (pairs.kept, pairs.reversed) != (kept, flipped)
            or pairs.total != np.count_nonzero(direction)
            or (setting == "Hard" and flipped)
        ):
            raise RuntimeError(f"Unverified fit at {name}, seed {seed}, {setting}")
        yield {
            "experiment": name,
            "seed": seed,
            "setting": setting,
            "rows": n,
            "brier": loss,
            "cost_per_1000": 1000 * (loss - baseline),
            "adjacent_drop": fit.l1_rank_violation,
            "kept": pairs.kept,
            "tied": pairs.tied,
            "reversed": pairs.reversed,
            "max_row_error": fit.max_row_error,
            "max_margin_error": fit.max_marginal_error,
        }


def main():
    """Only replace the published table after every batch passes validation."""
    temporary = TABLE.with_suffix(".csv.tmp")
    with threadpool_limits(limits=1), temporary.open("w", newline="") as stream:
        writer = None
        for name, seed, (scores, labels) in batches():
            for row in measure(name, seed, scores, labels):
                if writer is None:
                    writer = csv.DictWriter(
                        stream, fieldnames=list(row), lineterminator="\n"
                    )
                    writer.writeheader()
                writer.writerow(row)
            stream.flush()
            print(name, seed, flush=True)
    temporary.replace(TABLE)


if __name__ == "__main__":
    main()
