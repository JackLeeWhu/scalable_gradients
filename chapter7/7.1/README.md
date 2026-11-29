# 7.1 Numerical gradients

This section compares numerical gradients with analytic references. The same starting values, parameters, and Brownian paths are used within each comparison.

| Experiment | Main figure | Script |
|---|---|---|
| Fixed-step gradient accuracy | [numerical_study.png](outputs/numerical_study.png) | [numerical_study.py](numerical_study.py) |
| Adaptive tolerance and function calls | [adaptive_study.png](outputs/adaptive_study.png) | [adaptive_study.py](adaptive_study.py) |
| CPU time and gradient error | [efficiency_study.png](outputs/efficiency_study.png) | [efficiency_study.py](efficiency_study.py) |
| Forward data saved for backward | [graph_memory_study.png](outputs/graph_memory_study.png) | [graph_memory_study.py](graph_memory_study.py) |
| Supplementary Examples 1 and 3 | [supplement_figure7_style.png](outputs/supplement_figure7_style.png) | [supplement_examples_1_3.py](supplement_examples_1_3.py) |

Start with the fixed-step figure. Its left panel shows adjoint errors across 64 draws. The right panel compares the median error of direct backpropagation and the adjoint. The [results section](../RESULTS.md#2-numerical-gradients-section-71) explains the reference gradients and the limits of the runtime and memory measurements.

## Run

From this directory, after installing the [Chapter 7 dependencies](../requirements.txt):

```bash
python3 numerical_study.py
python3 adaptive_study.py
python3 efficiency_study.py
python3 graph_memory_study.py
python3 supplement_examples_1_3.py
```

Add `--plot-only` to either `numerical_study.py` or `supplement_examples_1_3.py` to redraw
from the archived CSVs, including the original CPU timings.

[Chapter 7 overview](../README.md)
