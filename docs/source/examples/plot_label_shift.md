# Which rankings survive a change in digit frequencies?

A classifier trained on roughly equal numbers of each handwritten digit is deployed on 234 images. There are 50 each of digits 0, 1 and 2 and 12 each of the remaining digits. Every adjustment gets those totals. Only the evaluation sees which image belongs to which class.

Compare IPF and soft KL once on the original scores and once after fitting the same temperature on separate validation data. Lower Brier and log loss (NLL) are better. Kept, tied and flipped count initially distinct pairs within each digit. Differences of at most one millionth count as ties in the output, even for the original scores. The percentage without reversals includes these ties. Check the kept count to see how many distinctions survive.

```{literalinclude} results.txt
:language: text
```

## Why can a larger penalty reverse more pairs?

For each digit, sort the images by their original scores. The penalty charges for each downward step between neighbors after adjustment. One small step can reverse many pairs. For example, a sequence of four adjusted scores of 0.20, 0.21, 0.18 and 0.19 has one drop of 0.03 but four reversed pairs.

Each column below shows one fit on the same 234 images. The first panel measures the sum of those drops across digits. The second counts reversed pairs among the initially distinct comparisons counted above. The third measures prediction error. Lower is better in each panel. The settings are equally spaced for reading. Zero gives IPF. The last column enforces a hard order and allows ties. Hover to see how many pairs remain distinct.

The penalty directly controls only the first quantity. The reversal count can rise as individual drops shrink. These are descriptive results for one batch. The two largest gains above were selected after scoring to show how sensitive the average is to individual images. The diagnostic holds predictions fixed. Removing those images would change the population and its class shares.

```{raw} html
<iframe title="Digit prediction loss, ranking and marginal shares" src="../_static/digits.html" width="100%" height="710" style="border:0" loading="lazy"></iframe>
```

## Reproduce the comparison

Run `uv run --group docs python docs/examples/plot_label_shift.py` from the project root. The chart opens in your browser.

{download}`Download the Python example <../../examples/plot_label_shift.py>`

```{literalinclude} ../../examples/plot_label_shift.py
:language: python
```
