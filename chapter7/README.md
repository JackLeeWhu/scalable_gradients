# Chapter 7 · Reproducing the numerical experiments

**Contributor** Jingxiang Xu

These experiments follow Sections 7.1–7.3 of Li et al. (2020). They ask, in order, whether the stochastic adjoint computes accurate gradients, whether those gradients can train a latent SDE on synthetic data, and how the resulting approach performs when forecasting real motion from a short observation window. The gradient study uses analytic references, the synthetic study uses simulated reference data, and the motion study uses a held-out test split. [Paper](https://proceedings.mlr.press/v108/li20i.html) · [Complete supplement](https://proceedings.mlr.press/v108/li20i/li20i-supp.pdf)

## Reading order

| Order | Experimental question | Start with | Main finding |
|---|---|---|---|
| [7.1 · Numerical gradients](7.1/README.md) | How close are the numerical gradients to an analytic answer? What does that accuracy cost? | [Fixed-step comparison](7.1/outputs/numerical_study.png) | Finer steps reduce error in the tested SDEs. The adjoint saves substantially less forward data for backward in the graph-retention experiment. |
| [7.2 · Synthetic latent SDEs](7.2/README.md) | Can the trained model reconstruct an observed path and generate new paths with the right distribution? | [GBM reconstruction and sampling](7.2/outputs/latent_gbm_figure.png), then the [Lorenz endpoint distribution](7.2/outputs/lorenz_context1/lorenz_mode_check.png) | The examples reconstruct training paths well. The Lorenz prior generates too few endpoints on the negative side. |
| [7.3 · Motion-capture forecasting](7.3/README.md) | Given the first three frames, how well can the model predict the next 297? | [Corrected full-length baseline forecast](7.3/outputs/mocap_diagnostics/corrected_logvar_full300/mocap_prediction_posterior.png) | The evaluation protocol was reproduced. The local diagnostics improve the forecasts, and the published test MSE of 4.03 remains unmatched. |

The [Chapter 3 GBM check](../chapter3/README.md) is a short introduction to the gradient comparison in 7.1. Section 5 of the paper explains the latent-SDE training objective used in 7.2 and 7.3. The [results summary](RESULTS.md) gives the numerical results, and the [motion-capture audit](7.3/MOCAP_AUDIT.md) documents the detailed investigation of the Table 2 gap.

## Reproduction scope

The synthetic paths use independent random draws. The repository records the solver, training, and evaluation settings used here. Motion-capture runs that change the likelihood, training windows, or prior fitting are identified as diagnostics or extensions where their scores are reported. Use the individual section guides for the comparisons that support each conclusion.

## Run

Install the [dependencies](requirements.txt) from this directory, then follow the relevant section's commands. Each script normally writes its outputs within its own section.

```bash
python3 -m pip install -r requirements.txt
```
