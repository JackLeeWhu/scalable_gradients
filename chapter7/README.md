# Chapter 7: Experiments

**Contributor:** Jingxiang Xu

This directory documents the numerical and latent SDE experiments based on [Li et al. (2020)](https://proceedings.mlr.press/v108/li20i.html) and its [supplement](https://proceedings.mlr.press/v108/li20i/li20i-supp.pdf). Start with the section you want to read. Each section has its code, figures, and results in one place.

| Section | Question | Start here |
|---|---|---|
| [7.1 Numerical gradients](7.1/README.md) | How accurate are the gradients, and what do they cost in time and stored data? | [Fixed-step gradient figure](7.1/outputs/numerical_study.png) |
| [7.2 Synthetic latent SDEs](7.2/README.md) | Can a latent SDE reconstruct and generate GBM and Lorenz paths? | [GBM figure](7.2/outputs/latent_gbm_figure.png) |
| [7.3 Motion forecasting](7.3/README.md) | Can a model forecast 297 frames from three observations? | [Motion capture audit](7.3/MOCAP_AUDIT.md) |

[RESULTS.md](RESULTS.md) collects the methods, numerical results, and limits of each reproduction. The [Chapter 3 GBM check](../chapter3/README.md) introduces the basic gradient comparison.

## Run

Install [requirements.txt](requirements.txt) once from this directory, then follow the instructions in the relevant section. Each run writes its outputs in that section by default.

```bash
python3 -m pip install -r requirements.txt
```
