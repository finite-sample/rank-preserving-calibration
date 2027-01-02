# Installation

## Requirements

* Python 3.14 or higher
* `numpy>=2.3.2`
* `scipy>=1.16.1`
* `clarabel>=0.11.1`

## Install from PyPI

```bash
python -m pip install --upgrade rank-preserving-calibration
```

Or with `uv`:

```bash
uv add rank-preserving-calibration
```

## Development Installation

Clone the repository and sync the development dependencies:

```bash
git clone https://github.com/finite-sample/rank-preserving-calibration.git
cd rank-preserving-calibration
uv sync --group dev --group docs
```

## Verification

```python
import rank_preserving_calibration as rpc

print(rpc.__version__)
```

From a development checkout, run the test suite with the following command.

```bash
uv run pytest
```
