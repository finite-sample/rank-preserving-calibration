# Which rankings survive a change in digit frequencies?

A classifier trained on roughly equal numbers of each handwritten digit is deployed on 234 images. There are 50 each of digits 0, 1 and 2 and 12 each of the remaining digits. Every adjustment gets those totals. Only the evaluation sees which image belongs to which class.

Compare IPF and soft KL once on the original scores and once after fitting the same temperature on separate validation data. Lower Brier and log loss (NLL) are better. Kept, tied and flipped count initially distinct pairs within each digit. Differences of at most one millionth count as ties in the output, even for the original scores. The percentage without reversals includes these ties. Check the kept count to see how many distinctions survive.

```{literalinclude} results.txt
:language: text
```

The upper chart varies the penalty on the original scores. Hover over a point for its penalty and loss. The lower chart checks the adjusted shares against the known totals. Matching all ten totals cannot establish which method predicts individual labels best.

```{raw} html
<iframe title="Digit prediction loss, ranking and marginal shares" src="../_static/digits.html" width="100%" height="710" style="border:0" loading="lazy"></iframe>
```

## Reproduce the comparison

Run `uv run --group docs python docs/examples/plot_label_shift.py` from the project root. The chart opens in your browser.

{download}`Download the Python example <../../examples/plot_label_shift.py>`

```{literalinclude} ../../examples/plot_label_shift.py
:language: python
```
