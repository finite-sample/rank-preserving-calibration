# What does preserving order cost?

Suppose you know how often each class occurs in a batch. You want predictions that match those shares. Iterative proportional fitting (IPF) matches the shares but can reverse the order of two scores for a class. How much prediction error would you accept to keep that order?

## Compare the same cases to IPF

Hard order raised prediction error in both Digits experiments on average. Wine showed a small average improvement. On Iris the median change was close to zero, but one large loss pulled the mean up.

Each dot is **one batch**. Its position shows how much the mean Brier loss changes when we add an order constraint to IPF. We sum the squared errors across classes for each case, average over the batch, and multiply by 1,000. Left of zero means the constraint helped. Right means it hurt.

The two soft settings charge a penalty for downward steps. Hard order forbids reversals but allows ties. Each row shows all 20 comparisons. The median is the middle change. The mean gives every batch equal weight and can shift substantially with one large loss. Hover to identify the draw. The slight vertical separation within a row follows the seed number. Gray dots round to zero at two decimal places. Use **Near zero** to inspect crowded points. It hides changes outside ±3 while keeping the summaries for all 20 draws.

```{raw} html
<div style="overflow-x:auto">
<iframe title="Brier loss changes relative to IPF on 20 batches per experiment" src="../_static/digits.html" width="100%" height="670" style="min-width:580px;border:0"></iframe>
</div>
```

The first group holds the Digits classifier fixed and changes which images enter the batch. The next three groups refit logistic regression for each split. These experiments answer different questions. They also share observations across draws, so the dots describe sensitivity to the split and sample. A win count here cannot tell us the probability of a win in a new population.

## Why can a larger penalty reverse more pairs?

Sort the cases by their original probability of a particular class. Add up the downward steps in the adjusted scores, then sum over classes. All input scores within a class are distinct in these batches, so the penalty applies to this sum. With tied input scores the solver can charge several rows at the same boundary. See [how ties change the penalty](../theory.md). A single step can reverse many pairs. For example, 0.20, 0.21, 0.18 and 0.19 have one drop of 0.03 but four reversed pairs.

Each point below compares penalty 5 with penalty 1 on the same fixed-classifier Digits batch. Moving right means the total size of the drops fell. A point **above zero** means more pairs reversed. The comparisons cover every pair of images with distinct original scores within each digit. Adjusted differences within one millionth count as ties.

```{raw} html
<div style="overflow-x:auto">
<iframe title="Decrease in total drops and change in reversal counts from penalty 1 to 5 on Digits" src="../_static/order.html" width="100%" height="370" style="min-width:420px;border:0" loading="lazy"></iframe>
</div>
```

Increasing the penalty reduced the sum of drops in all 20 fixed Digits draws. Reversals nevertheless rose in 12 of those draws, and in all 20 refitted Digits splits. The table shows the median decrease in the sum of drops and the number of batches out of 20 with more reversals or more ties. The sum depends on the number of classes and rows, so compare changes within an experiment.

```{csv-table}
:file: summary.csv
:header-rows: 1
```

## How one batch can give a different impression

Hard order beat IPF in the original Digits example but lost on all 20 other draws from that pool. The original example used seed 0. It is excluded from the 20 draws above. The following table reruns that batch. The last two rows first adjust the confidence of the classifier using a temperature fitted on separate validation images. Compare those two rows to each other to isolate the effect of the penalty.

```{literalinclude} results.txt
:language: text
```

The two largest improvements came from images of the digit 8. Together they accounted for more than the entire mean gain. The last line holds the predictions fixed and scores the other 232 images. This is a check on how much two images influence the average. We selected them after scoring and kept them in the full comparison.

## How the batches were made

All three datasets ship with scikit-learn. Seeds 1 through 20 determine the draws. Each adjustment sees predictions and exact class shares. Individual outcomes determine the batch composition and are used for scoring.

* **Fixed Digits.** A gradient-boosted tree classifier trains on three quarters of the training half. We reserve the other quarter for validation. Each draw samples the same held-out pool without replacement within a batch.
* **Refitted Digits, Iris and Wine.** Each seed determines a new stratified half split. We fit the standardization and logistic regression on the training half only. We draw the batch without replacement from the remaining half.
* **Class totals.** Each Digits batch has 50 examples each of digits 0, 1 and 2 and 12 each of digits 3 through 9, for 234 images. Each Iris or Wine batch has 20, 5 and 5 cases in dataset class order. These are designed changes in class frequency. They do not represent natural prevalence.

## Reproduce the comparisons

{download}`Download all paired results <../../examples/label_shift_runs.csv>` ·
{download}`Run the experiments <../../examples/repeat_label_shift.py>` ·
{download}`Draw the figures <../../examples/plot_label_shift.py>`

From the repository root, regenerate the table and then open both charts.

```bash
uv run --frozen --group docs python docs/examples/repeat_label_shift.py
uv run --frozen --group docs python docs/examples/plot_label_shift.py
```

The documentation build checks the stored comparison table and runs the seed 0 example. The first command above repeats every fit. In the CSV, positive `cost_per_1000` means higher Brier loss than IPF. The pair counts are unweighted and exclude exact ties in the input.
