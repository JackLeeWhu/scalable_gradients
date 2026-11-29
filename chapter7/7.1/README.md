# 7.1 · Numerical gradients

## Question and design

How accurately can we compute the gradient of a quantity obtained by solving an SDE? First use an SDE with an analytic gradient, so each numerical estimate has a reference. Then measure the work needed to obtain that estimate. This extends the [Chapter 3 GBM check](../../chapter3/README.md) to the analytic examples in the paper's supplement.

In Supplementary Example 2, the reported loss is the mean across trajectories of the sum of their terminal coordinates. Each comparison uses the same initial states, parameter values, and Brownian paths for both gradient methods. Direct backpropagation differentiates the solver steps. The stochastic adjoint computes gradients through a backward solve. Each method estimates 10 gradient components in the main experiment, with 16 paths per draw and 64 independent Brownian seeds per step count. [Fixed-step measurements](outputs/numerical_study.csv) · [Paper and supplement](https://proceedings.mlr.press/v108/li20i.html)

## Read the experiments in this order

| Order | Experiment and question | How to read the figure |
|---|---|---|
| 1 | [Fixed-step accuracy](outputs/numerical_study.png) · Does reducing the step size improve the gradient? | The left panel shows how adjoint error varies across seeds at each step count. The right panel compares median gradient MSE for both methods at the same step size. Smaller errors mean closer agreement with the analytic gradient. |
| 2 | [Adaptive tolerance](outputs/adaptive_study.png) · What does a stricter tolerance cost? | Each point shows one run. The horizontal axis counts drift and diffusion evaluations in the forward and backward solves. Tighter absolute tolerances use more evaluations and achieve smaller median gradient RMSE in these runs. |
| 3 | [CPU time and accuracy](outputs/efficiency_study.png) · What accuracy does each tested solver configuration deliver for its runtime? | Each point pairs measured CPU time with gradient RMSE. Euler backpropagation uses 256 steps, and the two Milstein configurations use 64. The comparison is between complete configurations, with their own solver costs and accuracies. |
| 4 | [Graph retention](outputs/graph_memory_study.png) · What stays in memory for the backward pass? | The two panels show saved tensor payload and graph node count immediately after the forward solve. These measurements track the retained differentiation graph. |
| 5 | [Supplementary Examples 1 and 3](outputs/supplement_figure7_style.png) · How do the comparisons look on other analytic SDEs? | The left, middle, and right panels show fixed-step accuracy, adaptive work versus error, and CPU time versus error, respectively. Each row has its own SDE and analytic reference. |

**Takeaway.** Both Milstein gradient estimates improve as the step size shrinks in Example 2. The adjoint has lower median gradient MSE at the tested step sizes. In the CPU comparison it has the lowest median gradient RMSE and the highest median runtime among the tested configurations. The graph-retention experiment shows why it can save stored forward data even when it uses more computation. The [results summary](../RESULTS.md#2-numerical-gradients-section-71) reports the values, the printed-formula corrections, and the measurement scope.

## Run

From this directory, after installing the [Chapter 7 dependencies](../requirements.txt):

```bash
python3 numerical_study.py
python3 adaptive_study.py
python3 efficiency_study.py
python3 graph_memory_study.py
python3 supplement_examples_1_3.py
```

Use the following commands to redraw the repository figures from the archived CSVs while keeping the recorded measurements.

```bash
python3 numerical_study.py --plot-only
python3 supplement_examples_1_3.py --plot-only
```

[Chapter 7 overview](../README.md)
