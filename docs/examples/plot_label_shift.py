"""Show paired outcomes across batches and reproduce the original Digits fit."""

import csv

import numpy as np
import plotly.graph_objects as go
from repeat_label_shift import DIGIT_COUNTS, SETTINGS, TABLE, draw, fixed_model
from threadpoolctl import threadpool_limits

import rank_preserving_calibration as rpc

GROUPS = ["Digits fixed", "Digits", "Iris", "Wine"]
SEEDS = range(1, 21)


def load_results(path):
    """Check the complete paired design before producing any summaries."""
    with path.open() as source:
        rows = list(csv.DictReader(source))
    batches = {(name, seed) for name in GROUPS for seed in SEEDS}
    batches.add(("Digits fixed", 0))
    expected = {(name, seed, key) for name, seed in batches for key in SETTINGS}
    runs = {}
    for row in rows:
        key = row.pop("experiment"), int(row.pop("seed")), row.pop("setting")
        values = {metric: float(value) for metric, value in row.items()}
        if key in runs or not np.isfinite(list(values.values())).all():
            raise ValueError(f"Duplicate or nonfinite run {key}")
        values["pairs"] = sum(values[k] for k in ("kept", "tied", "reversed"))
        runs[key] = values
    if runs.keys() != expected:
        raise ValueError("Missing or unexpected batches or methods")

    for name, seed in batches:
        baseline = runs[name, seed, "IPF"]
        for setting in SETTINGS:
            fit = runs[name, seed, setting]
            counts = [fit[key] for key in ("kept", "tied", "reversed")]
            if (
                fit["rows"] != (234 if name.startswith("Digits") else 30)
                or any(not c.is_integer() for c in counts)
                or fit["pairs"] != baseline["pairs"]
                or min(counts) < 0
                or fit["pairs"] == 0
                or max(fit["max_row_error"], fit["max_margin_error"]) > 1e-6
                or (setting == "Hard" and fit["reversed"] != 0)
                or abs(fit["cost_per_1000"] - 1000 * (fit["brier"] - baseline["brier"]))
                > 1e-8
            ):
                raise ValueError(
                    f"Inconsistent comparison at {name}, {seed}, {setting}"
                )
    return runs


def signed(value):
    """Avoid implying a direction for differences that round to zero."""
    return f"{value:+.2f}" if round(float(value), 2) else "0.00"


def cost_color(value):
    """Use the same precision for color and the two summary columns."""
    if not round(float(value), 2):
        return "#728196"
    return "#006d77" if value < 0 else "#ad451c"


def cost_chart(runs):
    """Give every paired run a point on a common scale, including extremes."""
    fig = go.Figure()
    ticks, labels = [], []
    for group, name in enumerate(GROUPS):
        first = 14 - 4 * group
        heading = "Digits · fixed classifier" if group == 0 else f"{name} · refitted"
        fig.add_annotation(
            x=0,
            xref="paper",
            xanchor="left",
            y=first + 0.76,
            text=f"<b>{heading}</b>",
            bgcolor="white",
            showarrow=False,
            font={"size": 14},
        )
        for offset, setting in enumerate(["1", "5", "Hard"]):
            y = first - offset
            ticks.append(y)
            labels.append("Hard" if setting == "Hard" else f"Penalty {setting}")
            costs = np.array([runs[name, s, setting]["cost_per_1000"] for s in SEEDS])
            fig.add_trace(
                go.Scatter(
                    x=costs,
                    y=y + np.linspace(0.29, -0.29, len(SEEDS)),
                    mode="markers",
                    customdata=list(SEEDS),
                    marker={
                        "color": [cost_color(c) for c in costs],
                        "size": 7,
                        "opacity": 0.72,
                    },
                    hovertemplate=(
                        f"{name} · {setting}<br>Seed %{{customdata}}"
                        "<br>Change %{x:+.5g}<extra></extra>"
                    ),
                )
            )
            for shift, value in [
                (62, signed(np.median(costs))),
                (125, signed(np.mean(costs))),
            ]:
                fig.add_annotation(
                    x=1,
                    xref="paper",
                    xanchor="right",
                    xshift=shift,
                    y=y,
                    text=value,
                    showarrow=False,
                    font={"size": 13},
                )
    for shift, title in [(62, "Median"), (125, "Mean")]:
        fig.add_annotation(
            x=1,
            xref="paper",
            xanchor="right",
            xshift=shift,
            y=14.76,
            text=f"<b>{title}</b>",
            showarrow=False,
        )
    fig.update_layout(
        template="plotly_white",
        showlegend=False,
        height=650,
        updatemenus=[
            {
                "type": "buttons",
                "direction": "right",
                "x": 0,
                "y": 1.10,
                "xanchor": "left",
                "yanchor": "top",
                "buttons": [
                    {
                        "label": "Full range",
                        "method": "relayout",
                        "args": [{"xaxis.autorange": True}],
                    },
                    {
                        "label": "Near zero (±3)",
                        "method": "relayout",
                        "args": [{"xaxis.range": [-3, 3], "xaxis.autorange": False}],
                    },
                ],
            }
        ],
        margin={"t": 54, "r": 136, "b": 55, "l": 74},
        font={"family": "Arial, sans-serif", "color": "#213448"},
        yaxis={
            "tickvals": ticks,
            "ticktext": labels,
            "range": [-0.55, 15.2],
            "showgrid": False,
            "zeroline": False,
            "fixedrange": True,
        },
        xaxis={
            "title": "Brier loss minus IPF, per 1,000",
            "zeroline": True,
            "zerolinecolor": "#546574",
            "zerolinewidth": 1.5,
            "fixedrange": True,
        },
    )
    return fig


def order_chart(runs):
    """Measure the change from 1 to 5 on the same twenty Digits batches."""
    reductions, flips, details = [], [], []
    for seed in SEEDS:
        one = runs["Digits fixed", seed, "1"]
        five = runs["Digits fixed", seed, "5"]
        reductions.append(one["adjacent_drop"] - five["adjacent_drop"])
        flips.append(five["reversed"] - one["reversed"])
        details.append(
            [seed, one["reversed"], five["reversed"], five["tied"] - one["tied"]]
        )
    fig = go.Figure(
        go.Scatter(
            x=reductions,
            y=flips,
            mode="markers",
            marker={
                "size": 10,
                "color": ["#ad451c" if n > 0 else "#006d77" for n in flips],
            },
            customdata=details,
            hovertemplate=(
                "Draw %{customdata[0]}<br>Sum of drops fell by %{x:.3f}"
                "<br>Reversals %{customdata[1]:,d} → %{customdata[2]:,d}"
                "<br>Change in ties %{customdata[3]:+,d}<extra></extra>"
            ),
        )
    )
    fig.update_layout(
        template="plotly_white",
        height=350,
        margin={"t": 20, "b": 55, "l": 78, "r": 18},
        font={"family": "Arial, sans-serif", "color": "#213448"},
        xaxis={
            "title": "Decrease in sum of adjacent drops",
            "rangemode": "tozero",
            "fixedrange": True,
        },
        yaxis={
            "title": "Change in reversed pairs",
            "tickformat": ",d",
            "zeroline": True,
            "zerolinecolor": "#546574",
            "zerolinewidth": 1.5,
            "fixedrange": True,
        },
    )
    return fig


def worked_example(runs):
    """Run the original Digits example, with validation-only temperature fitting."""
    with threadpool_limits(limits=1):
        scores, labels, validation, y_val = fixed_model()
    p, y = draw(scores, labels, DIGIT_COUNTS, 0)
    target = np.bincount(y) / len(y)
    temperature = rpc.fit_temperature(validation, y_val)
    softened = rpc.apply_temperature(p, temperature)
    print("Method           Brier x 1000      Kept     Tied  Reversed")
    losses = {}
    for name, penalty, reference in [
        ("IPF", 0, p),
        ("1", 1, p),
        ("5", 5, p),
        ("Hard", None, p),
        ("Temp + IPF", 0, softened),
        ("Temp + 1", 1, softened),
    ]:
        fit = rpc.calibrate(p, target, reference=reference, rank_penalty=penalty)
        if not fit.converged:
            raise RuntimeError(f"Unverified Digits fit for {name}")
        report = rpc.evaluate(fit.probs, p, target, y=y)
        losses[name] = np.square(fit.probs - np.eye(len(target))[y]).sum(axis=1)
        np.testing.assert_allclose(report.brier, losses[name].mean(), atol=1e-10)
        if name in SETTINGS:
            archived = runs["Digits fixed", 0, name]
            np.testing.assert_allclose(
                report.brier, archived["brier"], atol=1e-5, rtol=0
            )
        pairs = report.pairs
        print(
            f"{name:<16} {1000 * report.brier:>11.3f}  {pairs.kept:>8,}"
            f" {pairs.tied:>8,} {pairs.reversed:>9,}"
        )
    gain = 1000 * (losses["IPF"] - losses["Hard"])
    largest = gain.argsort()[-2:][::-1]
    print(f"\nMean gain from hard order {gain.mean():.3f} per 1,000")
    for row in largest:
        print(f"Image {row}, digit {y[row]}, contribution {gain[row] / len(gain):.3f}")
    print(f"Mean gain on the other images {np.delete(gain, largest).mean():.3f}")


def summarize(runs, stream):
    """Report paired counts for the two soft penalties by experiment."""
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(
        ["Experiment", "Median drop reduction", "More reversals", "More ties"]
    )
    for name in GROUPS:
        changes = []
        for seed in SEEDS:
            one = runs[name, seed, "1"]
            five = runs[name, seed, "5"]
            changes.append(
                [
                    one["adjacent_drop"] - five["adjacent_drop"],
                    five["reversed"] > one["reversed"],
                    five["tied"] > one["tied"],
                ]
            )
        drops, flips, ties = np.array(changes).T
        writer.writerow(
            [name, f"{np.median(drops):.3f}", int(sum(flips)), int(sum(ties))]
        )


def build(runs):
    """Build both charts and run a live comparison on the original sample."""
    worked_example(runs)
    return cost_chart(runs), order_chart(runs)


if __name__ == "__main__":
    for chart in build(load_results(TABLE)):
        chart.show()
