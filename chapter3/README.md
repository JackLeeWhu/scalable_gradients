# Chapter 3: Stochastic adjoint gradient check

**Contributor:** Jingxiang Xu

Start with the [short report](REPORT_SECTION.md). It explains how direct backpropagation and the TorchSDE stochastic adjoint compare on geometric Brownian motion (GBM).

| File | What it contains |
|---|---|
| [REPORT_SECTION.md](REPORT_SECTION.md) | Model, gradient references, results, and interpretation |
| [adjoint_compare.py](adjoint_compare.py) | Reproduction script, including the finite difference check |
| [Gradient comparison](outputs/gradient_comparison.csv) | Per-step losses, gradients, and discrepancies |
| [Full results](outputs/results.json) | Settings, references, and numerical checks |

The experiment uses 256 shared Brownian paths and tests 16, 32, 64, 128, and 256 Euler steps. Discrete Euler sensitivities verify direct backpropagation. The exact GBM solution provides a separate reference for convergence toward the continuous gradient.

## Run

From this directory:

```bash
python3 -m pip install -r requirements.txt
python3 adjoint_compare.py
```

The default run uses seed 5600, float64, and CPU. To choose a smaller comparison, run `python3 adjoint_compare.py --paths 128 --steps 16 32 64`. The script writes to [outputs](outputs/).

The [Chapter 7 numerical studies](../chapter7/7.1/README.md) extend this comparison to additional SDEs and measure runtime and storage for backward.
